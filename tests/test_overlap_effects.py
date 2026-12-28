"""通用渲染器端到端：重叠转场、段内 effects、自定义插件、dry-run/cuts 同源与错误路径。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cutlens.analyze import analyze_video
from cutlens.lint import run_lint
from cutlens.recipes import get_recipe
from cutlens.render import (
    PlanError,
    _probe_frames,
    _probe_has_audio,
    dry_run_plan,
    format_dry_run,
    render_plan,
)
from cutlens.video import probe_video
from cutlens.workspace import Workspace

_FFMPEG = shutil.which("ffmpeg")
if not _FFMPEG:
    pytest.skip("本机没有 ffmpeg，跳过渲染器端到端", allow_module_level=True)
FFMPEG: str = _FFMPEG


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    assert proc.returncode == 0, proc.stderr[-800:]


def _make_color_video(
    path: Path,
    color: str,
    *,
    duration: float = 2.0,
    fps: int = 25,
    size: tuple[int, int] = (320, 180),
    audio: bool = True,
    freq: int = 440,
) -> Path:
    w, h = size
    cmd = [
        FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={w}x{h}:r={fps}:d={duration}",
    ]
    if audio:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:sample_rate=44100:duration={duration}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-shortest",
        ]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    _run(cmd)
    return path


def _make_pattern_video(path: Path, *, duration: float = 1.2, fps: int = 25) -> Path:
    _run(
        [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=160x90:r={fps}:d={duration}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
    )
    return path


def _decode(path: Path, w: int, h: int) -> np.ndarray:
    proc = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(path), "-an", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    buf = proc.stdout
    assert len(buf) % (w * h * 3) == 0 and len(buf) > 0
    return np.frombuffer(buf, dtype=np.uint8).reshape(-1, h, w, 3)


def _audio_rms(path: Path) -> float:
    proc = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-f", "f32le", "-ac", "1", "-ar", "8000", "pipe:1"],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    data = np.frombuffer(proc.stdout, dtype=np.float32)
    if data.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("cutlens_fx_e2e")
    ws = Workspace(root / "ws").ensure()
    va = _make_color_video(root / "red.mp4", "red", duration=2.0, size=(320, 180), audio=True, freq=440)
    vb = _make_color_video(root / "blue.mp4", "blue", duration=2.0, size=(320, 180), audio=True, freq=660)
    vc = _make_color_video(root / "lime.mp4", "lime", duration=2.0, size=(320, 180), audio=True, freq=880)
    vd = _make_pattern_video(root / "pattern.mp4", duration=1.2)
    ids = {}
    for key, path in (("a", va), ("b", vb), ("c", vc), ("pattern", vd)):
        ids[key] = analyze_video(ws, path, fps=1.0, embedder_name="hash")
    return SimpleNamespace(root=root, ws=ws, paths={"a": va, "b": vb, "c": vc, "pattern": vd}, ids=ids)


def _overlap_plan(env) -> dict:
    return {
        "video": env.ids["a"],
        "intent": "重叠转场: 叠化 + 滑动",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "红场先缩",
                "transition_after": {"overlap": 0.4, "effect": "dissolve"},
            },
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "video": env.ids["b"],
                "reason": "蓝场中间推进",
                "transition_after": {
                    "overlap": 0.4,
                    "effect": {"type": "slide", "direction": "left", "shadow_strength": 0.4},
                },
            },
            {"start_t": 0.0, "end_t": 1.0, "video": env.ids["c"], "reason": "绿场收尾"},
        ],
    }


def test_overlap_transitions_render_dryrun_parity(tmp_path, env):
    plan = _overlap_plan(env)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "overlap_out.mp4"
    rep = dry_run_plan(env.ws, plan, out, plan_path=plan_file)
    assert rep["ok"] is True, rep["errors"]
    assert rep["fps"] == pytest.approx(25.0)
    assert rep["expected_duration"] == pytest.approx(55 / 25, abs=1e-6)
    assert rep["planned_duration"] == pytest.approx(3.0)
    assert [p["type"] for p in rep["parts"]] == ["seg", "overlap", "seg", "overlap", "seg"]
    assert [p["frames"] for p in rep["parts"]] == [15, 10, 5, 10, 15]
    assert rep["effects"] == []
    ovs = rep["overlaps"]
    assert len(ovs) == 2
    assert ovs[0]["after_segment"] == 1 and ovs[0]["before_segment"] == 2
    assert ovs[0]["overlap"] == 0.4 and ovs[0]["frames"] == 10 and ovs[0]["duration"] == 0.4
    assert ovs[0]["start_t"] == 0.6 and ovs[0]["end_t"] == 1.0
    assert ovs[0]["start_frame"] == 15 and ovs[0]["end_frame"] == 25
    assert ovs[0]["a_src_start"] == 0.6 and ovs[0]["b_src_start"] == 0.0
    assert ovs[0]["effect"]["type"] == "dissolve"
    assert ovs[1]["after_segment"] == 2 and ovs[1]["before_segment"] == 3
    assert ovs[1]["start_t"] == 1.2 and ovs[1]["end_t"] == 1.6
    assert ovs[1]["a_src_start"] == 0.6 and ovs[1]["b_src_start"] == 0.0
    assert ovs[1]["effect"]["type"] == "slide"
    assert ovs[1]["effect"]["params"]["direction"] == "left"
    # 段视图保留原始重叠规格
    assert rep["segments"][0]["overlap_after"]["overlap"] == 0.4
    text = format_dry_run(rep)
    assert "重叠转场：2 处" in text and "重叠 0.4s" in text

    made = render_plan(env.ws, plan, out, plan_path=plan_file)
    assert made == out and out.is_file() and out.stat().st_size > 0
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    # dry-run 与真实 cuts.json 同源
    assert cuts["schema_version"] == 3
    assert cuts["parts"] == rep["parts"]
    assert cuts["seams_out"] == rep["seams_out"]
    assert cuts["seams_planned"] == rep["seams_planned"]
    assert cuts["cuts"] == rep["cuts"]
    assert cuts["cuts_fixed"] == rep["cuts_fixed"]
    assert cuts["cut_stats"] == rep["cut_stats"]
    assert cuts["overlaps"] == rep["overlaps"]
    assert cuts["effects"] == rep["effects"] == []
    assert cuts["frame_mismatches"] == 0
    assert all(c["status"] == "ok" and c["actual"] == c["planned"] for c in cuts["frame_check"])
    assert cuts["duration"] == pytest.approx(2.2, abs=0.06)
    assert _probe_frames(out) == 55
    assert probe_video(out).duration == pytest.approx(2.2, abs=0.06)
    assert _probe_has_audio(out) is True
    assert _audio_rms(out) > 0.03

    frames = _decode(out, 320, 180)
    assert frames.shape[0] == 55
    red = np.array([230, 20, 20], dtype=np.int32)
    blue = np.array([20, 20, 230], dtype=np.int32)

    def near(pix: np.ndarray, color: np.ndarray, tol: int = 55) -> bool:
        return bool(np.abs(pix.astype(np.int32) - color).max() <= tol)

    # 0 段主公区：纯红
    assert near(frames[0, 90, 160], red)
    assert near(frames[14, 90, 160], red)
    # 重叠1 中点（叠化）：红蓝混合，不是任一纯色
    mid = frames[20, 90, 160].astype(np.int32)
    assert 60 < mid[0] < 200 and 60 < mid[2] < 200 and mid[1] < 70
    # 段1 主区间（第25~29帧）：纯蓝
    assert near(frames[27, 90, 160], blue)
    # 重叠2 中点（左滑）：左半是滑出的蓝场、右半是滑入的绿场
    f35 = frames[35]
    left_pix = f35[90, 40].astype(np.int32)
    right_pix = f35[90, 280].astype(np.int32)
    assert left_pix[2] > 170 and left_pix[0] < 80 and left_pix[1] < 90
    assert right_pix[1] > 190 and right_pix[0] < 80 and right_pix[2] < 80
    # 末段：纯绿直到片尾
    green = np.array([20, 245, 20], dtype=np.int32)
    assert near(frames[42, 90, 160], green, tol=70)
    assert near(frames[54, 90, 160], green, tol=70)
    # 重叠缩短了总时长：原 3 段各 1s + 无黑尾 = 3.0s，扣掉 2×0.4s → 2.2s
    assert cuts["duration"] < rep["planned_duration"] - 0.7


def test_shrink_swap_overlap_e2e(tmp_path, env):
    plan = {
        "video": env.ids["a"],
        "intent": "缩卡互换重叠转场",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 0.6,
                "reason": "红场缩卡",
                "transition_after": {
                    "overlap": 0.4,
                    "effect": {"type": "shrink_swap", "shadow_strength": 0.0, "rim_strength": 0.0},
                },
            },
            {"start_t": 0.0, "end_t": 0.6, "video": env.ids["b"], "reason": "蓝场放大接手"},
        ],
    }
    out = tmp_path / "shrink_swap_out.mp4"
    rep = dry_run_plan(env.ws, plan, out)
    assert rep["ok"] is True, rep["errors"]
    assert rep["expected_duration"] == pytest.approx(20 / 25, abs=1e-6)
    assert [p["type"] for p in rep["parts"]] == ["seg", "overlap", "seg"]
    assert [p["frames"] for p in rep["parts"]] == [5, 10, 5]
    assert rep["overlaps"][0]["effect"]["type"] == "shrink_swap"
    assert rep["overlaps"][0]["start_t"] == 0.2 and rep["overlaps"][0]["end_t"] == 0.6

    render_plan(env.ws, plan, out)
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["parts"] == rep["parts"] and cuts["overlaps"] == rep["overlaps"]
    assert cuts["frame_mismatches"] == 0
    assert _probe_frames(out) == 20
    assert _probe_has_audio(out) is True
    frames = _decode(out, 320, 180)
    assert frames.shape[0] == 20
    # 重叠中点（输出帧10）：A 红卡在右、B 蓝卡在左，四角露出暖深色背景（两卡都已缩小）
    mid = frames[10]
    right_card = mid[90, 250].astype(np.int32)
    left_card = mid[90, 70].astype(np.int32)
    assert right_card[0] > 170 and right_card[2] < 90
    assert left_card[2] > 150 and left_card[0] < 90
    assert int(mid[2, 2].max()) < 70 and int(mid[90, 300].max()) < 70
    # 收尾：B 放大到满屏蓝，片头是纯红
    assert frames[0, 90, 160, 0] > 180 and frames[0, 90, 160, 2] < 80
    assert frames[-1, 90, 160, 2] > 170 and frames[-1, 90, 160, 0] < 80


def _write_plugin(dir_path: Path) -> Path:
    p = dir_path / "fx_plugin.py"
    p.write_text(
        "import numpy as np\n"
        "\n"
        "def marker(frame, t, u, ctx):\n"
        "    out = frame.copy()\n"
        "    out[:12, :12] = (250, 20, 230)\n"
        "    return out\n"
        "\n"
        "def bad(frame, t, u, ctx):\n"
        "    return frame.astype(np.float32)\n"
        "\n"
        "def boom(frame, t, u, ctx):\n"
        "    raise RuntimeError('plugin exploded')\n",
        encoding="utf-8",
    )
    return p


def _fx_plan(env, plugin_callable: str = "marker") -> dict:
    return {
        "video": env.ids["pattern"],
        "intent": "段内逐帧效果",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "前半自定义标记，后半心形/圆形聚焦",
                "effects": [
                    {
                        "type": "custom",
                        "start_t": 0.0,
                        "end_t": 0.4,
                        "params": {"module": "fx_plugin.py", "callable": plugin_callable},
                    },
                    {
                        "type": "mask_focus",
                        "start_t": 0.4,
                        "end_t": 1.0,
                        "params": {
                            "shape": "circle",
                            "width": 0.4,
                            "center": [0.5, 0.5],
                            "outside_opacity": 0.08,
                        },
                    },
                ],
            }
        ],
    }


def test_segment_effects_mask_focus_and_custom_plugin_e2e(tmp_path, env):
    _write_plugin(tmp_path)
    plan = _fx_plan(env)
    plan_file = tmp_path / "fx_plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "fx_out.mp4"
    rep = dry_run_plan(env.ws, plan, out, plan_path=plan_file)
    assert rep["ok"] is True, rep["errors"]
    assert rep["expected_duration"] == pytest.approx(1.0, abs=1e-6)
    assert rep["fps"] == pytest.approx(25.0)
    assert [p["type"] for p in rep["parts"]] == ["seg"]
    assert rep["parts"][0]["frames"] == 25
    assert rep["overlaps"] == []
    fx = rep["effects"]
    assert len(fx) == 2
    assert fx[0]["segment"] == 1 and fx[0]["index"] == 1 and fx[0]["frames"] == 10
    assert fx[0]["frame_range"] == [0, 10]
    assert fx[0]["out_start_t"] == 0.0 and fx[0]["out_end_t"] == 0.4
    assert fx[0]["effect"]["type"] == "custom"
    assert fx[0]["effect"]["params"]["callable"] == "marker"
    assert fx[1]["index"] == 2 and fx[1]["frames"] == 15
    assert fx[1]["frame_range"] == [10, 25]
    assert fx[1]["out_start_t"] == 0.4 and fx[1]["out_end_t"] == 1.0
    assert fx[1]["effect"]["type"] == "mask_focus"
    assert len(rep["segments"][0]["effects"]) == 2
    text = format_dry_run(rep)
    assert "段内特效：2 个" in text and "mask_focus" in text and "custom" in text

    render_plan(env.ws, plan, out, plan_path=plan_file)
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["parts"] == rep["parts"]
    assert cuts["effects"] == rep["effects"]
    assert cuts["overlaps"] == []
    assert cuts["seams_out"] == rep["seams_out"] == []
    assert cuts["frame_mismatches"] == 0 and cuts["frame_check"][0]["actual"] == 25
    assert cuts["duration"] == pytest.approx(1.0, abs=0.06)
    assert _probe_frames(out) == 25
    # 无音轨源也产出带静音音轨的成片（concat 需要统一流布局）
    assert _probe_has_audio(out) is True
    assert _audio_rms(out) < 0.01

    out_frames = _decode(out, 160, 90)
    src_frames = _decode(env.paths["pattern"], 160, 90)
    assert out_frames.shape[0] == 25 and src_frames.shape[0] >= 30

    def is_marker(pix: np.ndarray) -> bool:
        p = pix.astype(np.int32)
        return bool(p[0] > 160 and p[2] > 140 and p[1] < 110)

    # 自定义逐帧效果：0.4s 前（帧0..9）左上角是标记色；之后不再写标记
    assert is_marker(out_frames[3, 4, 4])
    assert is_marker(out_frames[9, 4, 4])
    assert not is_marker(out_frames[12, 4, 4])
    # 左上以外的区域与源基本一致（仅重编码误差）
    diff_custom = np.abs(out_frames[3, 40:80, 40:140].astype(np.int32) - src_frames[3, 40:80, 40:140].astype(np.int32))
    assert float(diff_custom.mean()) < 18
    # 标记只出现在前 10 帧：mask_focus 阶段前 12x12 区域回到源画面（没有洋红）
    assert not is_marker(out_frames[20, 4, 4])

    # mask_focus：帧10起生效；帧5尚未生效，四角与源一致
    br = (slice(70, 88), slice(130, 158))
    c5_out = float(out_frames[5][br].mean())
    c5_src = float(src_frames[5][br].mean())
    assert c5_out > 0.55 * c5_src and c5_out < 1.5 * c5_src + 10
    # 帧20：中心聚焦区保留、圈外角落被压到约 8%
    center = (slice(35, 55), slice(70, 90))
    c20_center = float(out_frames[20][center].mean())
    s20_center = float(src_frames[20][center].mean())
    assert 0.6 * s20_center <= c20_center <= 1.35 * s20_center + 8
    c20_corner = float(out_frames[20][br].mean())
    s20_corner = float(src_frames[20][br].mean())
    corner_ratio = c20_corner / max(1.0, s20_corner)
    center_ratio = c20_center / max(1.0, s20_center)
    assert corner_ratio < 0.30, (corner_ratio, c20_corner, s20_corner)
    assert center_ratio > 0.60, (center_ratio, c20_center, s20_center)


def test_fx_segment_with_audio_fade_out_and_black_tail(tmp_path, env):
    _write_plugin(tmp_path)
    plan = {
        "video": env.ids["a"],
        "intent": "带音轨的特效段 + 淡出",
        "fade_out": 0.4,
        "black_tail": 0.0,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "红场带蒙版聚焦并片尾淡出",
                "effects": [
                    {
                        "type": "mask_focus",
                        "start_t": 0.0,
                        "end_t": 1.0,
                        "params": {"shape": "rounded_rect", "width": 0.5, "outside_opacity": 0.2},
                    }
                ],
            }
        ],
    }
    plan_file = tmp_path / "fade_plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "fade_out.mp4"
    rep = dry_run_plan(env.ws, plan, out, plan_path=plan_file)
    assert rep["ok"] is True, rep["errors"]
    render_plan(env.ws, plan, out, plan_path=plan_file)
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["parts"] == rep["parts"] and cuts["effects"] == rep["effects"]
    assert _probe_frames(out) == 25
    assert _probe_has_audio(out) is True
    frames = _decode(out, 320, 180)
    # 前段中心保持红色（圆角矩形内），角落被压暗
    assert frames[5, 90, 160, 0] > 170
    assert float(frames[5, 3, 3].mean()) < 90
    # 片尾 0.4s 渐隐黑：最后一帧接近全黑
    assert float(frames[-1].mean()) < 12
    assert float(frames[8].mean()) > 20
    # 音频淡出后尾段接近静音
    proc = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(out), "-vn", "-af", "astats=metadata=1:reset=0", "-f", "null", "-"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    # 只要音轨存在且可解码；末尾音量用简单解码验证小于开头
    raw = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(out), "-vn", "-f", "f32le", "-ac", "1", "-ar", "44100", "pipe:1"],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0 and raw.returncode == 0
    data = np.frombuffer(raw.stdout, dtype=np.float32)
    head_rms = float(np.sqrt(np.mean(data[: int(0.3 * 44100)].astype(np.float64) ** 2)))
    tail_rms = float(np.sqrt(np.mean(data[-int(0.05 * 44100) :].astype(np.float64) ** 2)))
    assert head_rms > 0.02 and tail_rms < 0.01


def test_custom_plugin_runtime_errors_become_plan_error(tmp_path, env):
    _write_plugin(tmp_path)
    for callable_name, needle in (("bad", "uint8"), ("boom", "plugin exploded")):
        plan = _fx_plan(env, plugin_callable=callable_name)
        plan_file = tmp_path / f"bad_{callable_name}.json"
        plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        out = tmp_path / f"bad_{callable_name}.mp4"
        rep = dry_run_plan(env.ws, plan, out, plan_path=plan_file)
        # dry-run 只做浅校验（文件/模块/可调用存在），不执行帧函数
        assert rep["ok"] is True, rep["errors"]
        with pytest.raises(PlanError) as ei:
            render_plan(env.ws, plan, out, plan_path=plan_file)
        msg = str(ei.value)
        assert needle in msg and "fx_plugin.py" in msg
        assert not out.exists()


def test_overlap_and_effect_validation_errors(tmp_path, env):
    base_seg = {"start_t": 0.0, "end_t": 1.0, "reason": "x"}
    out = tmp_path / "bad.mp4"

    # 最后一段不能重叠
    last_ov = {
        "video": env.ids["a"],
        "segments": [{**base_seg, "transition_after": {"overlap": 0.3, "effect": "dissolve"}}],
    }
    rep = dry_run_plan(env.ws, last_ov, out)
    assert rep["ok"] is False and any("最后一段之后没有下一段" in e for e in rep["errors"])

    # 重叠超过段时长
    too_long = {
        "video": env.ids["a"],
        "segments": [
            {"start_t": 0.0, "end_t": 0.5, "reason": "x", "transition_after": {"overlap": 0.6, "effect": "dissolve"}},
            {"start_t": 0.0, "end_t": 1.0, "reason": "y", "video": env.ids["b"]},
        ],
    }
    rep = dry_run_plan(env.ws, too_long, out)
    assert rep["ok"] is False and any("不够重叠" in e for e in rep["errors"])

    # effects 超出段时长 / 起点越界
    beyond = {
        "video": env.ids["pattern"],
        "segments": [
            {
                **base_seg,
                "end_t": 0.8,
                "effects": [{"type": "mask_focus", "start_t": 0.5, "end_t": 1.2}],
            }
        ],
    }
    rep = dry_run_plan(env.ws, beyond, out)
    assert rep["ok"] is False and any("超出段时长" in e for e in rep["errors"])
    start_over = {
        "video": env.ids["pattern"],
        "segments": [
            {**base_seg, "effects": [{"type": "mask_focus", "start_t": 1.5, "end_t": 1.8}]}
        ],
    }
    rep = dry_run_plan(env.ws, start_over, out)
    assert rep["ok"] is False and any("超出段时长" in e for e in rep["errors"])

    # 段内 effects 可与相邻重叠同时使用（第 11 批：先在段内套效果再合成重叠）
    allowed = {
        "video": env.ids["a"],
        "segments": [
            {**base_seg, "transition_after": {"overlap": 0.3, "effect": "dissolve"}},
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "video": env.ids["b"],
                "reason": "y",
                "effects": [{"type": "mask_focus", "start_t": 0.0, "end_t": 0.5}],
            },
        ],
    }
    rep = dry_run_plan(env.ws, allowed, out)
    assert rep["ok"] is True, rep["errors"]
    assert any(
        e["segment"] == 2 and e["frame_range"][0] == 0 and e["frames"] == 12
        for e in rep["effects"]
    )

    # 吸附与重叠可同时使用：吸附/夹取先作用到 segments 再统一规划
    rep = dry_run_plan(env.ws, _overlap_plan(env), out, snap_beats=True)
    assert rep["ok"] is True, rep["errors"]

    # 自定义插件缺失：dry-run 阶段就能报出
    missing_plugin = {
        "video": env.ids["pattern"],
        "segments": [
            {
                **base_seg,
                "effects": [
                    {"type": "custom", "start_t": 0.0, "end_t": 0.5, "params": {"module": "missing_fx.py"}}
                ],
            }
        ],
    }
    plan_file = tmp_path / "missing_plugin.json"
    plan_file.write_text(json.dumps(missing_plugin, ensure_ascii=False), encoding="utf-8")
    rep = dry_run_plan(env.ws, missing_plugin, out, plan_path=plan_file)
    assert rep["ok"] is False and any("自定义特效模块不存在" in e for e in rep["errors"])
    with pytest.raises(PlanError) as ei:
        render_plan(env.ws, missing_plugin, out, plan_path=plan_file)
    assert "自定义特效模块不存在" in str(ei.value)

    # 规格本身非法：解析阶段直接 PlanError
    bad_spec = {
        "video": env.ids["pattern"],
        "segments": [{"start_t": 0.0, "end_t": 1.0, "reason": "x", "effects": [{"type": "glitter", "start_t": 0}]}],
    }
    with pytest.raises(PlanError) as ei:
        dry_run_plan(env.ws, bad_spec, out)
    assert "未知段内效果类型" in str(ei.value)
    bad_ov = {
        "video": env.ids["a"],
        "segments": [{"start_t": 0.0, "end_t": 1.0, "reason": "x", "transition_after": {"overlap": -1}}],
    }
    with pytest.raises(PlanError) as ei:
        render_plan(env.ws, bad_ov, out)
    assert "transition_after" in str(ei.value)


def test_lint_r9_valid_and_invalid(tmp_path, env):
    _write_plugin(tmp_path)
    recipe = get_recipe("high-energy")

    valid = _fx_plan(env)
    valid_file = tmp_path / "valid_lint.json"
    valid_file.write_text(json.dumps(valid, ensure_ascii=False), encoding="utf-8")
    report = run_lint(valid, recipe, plan_path=valid_file)
    r9 = [f for f in report.findings if f.rule == "R9"]
    assert r9 == [], [f.to_dict() for f in r9]

    valid_ov = _overlap_plan(env)
    rep_ov = run_lint(valid_ov, recipe)
    # 对象形式的重叠转场不能被 R4/R5 当成非法字符串或渐隐黑
    assert not any(f.rule in ("R4", "R5") for f in rep_ov.findings), [f.to_dict() for f in rep_ov.findings]
    assert [f for f in rep_ov.findings if f.rule == "R9"] == []

    invalid = {
        "video": env.ids["pattern"],
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "x",
                "transition_after": {"overlap": 0.4, "effect": "bogus"},
                "effects": [
                    {"type": "mask_focus", "start_t": 0.2, "end_t": 0.5, "params": {"shape": "star"}},
                    {"type": "mask_focus", "start_t": 0.9, "end_t": 1.5},
                    {"type": "custom", "start_t": 0.0, "end_t": 0.2, "params": {"module": "nope.py"}},
                ],
            },
            {"start_t": 0.0, "end_t": 1.0, "reason": "y", "video": env.ids["b"]},
        ],
    }
    plan_file = tmp_path / "bad_lint.json"
    plan_file.write_text(json.dumps(invalid, ensure_ascii=False), encoding="utf-8")
    bad_report = run_lint(invalid, recipe, plan_path=plan_file)
    r9_msgs = [f.message for f in bad_report.findings if f.rule == "R9"]
    assert any("未知转场类型" in m for m in r9_msgs), r9_msgs
    assert any("shape" in m for m in r9_msgs), r9_msgs
    assert any("超出段时长" in m for m in r9_msgs), r9_msgs
    assert any("自定义特效模块不存在" in m for m in r9_msgs), r9_msgs

    # 最后一段重叠 / 重叠合计超过段时长
    last_and_sum = {
        "video": env.ids["a"],
        "segments": [
            {"start_t": 0.0, "end_t": 0.5, "reason": "x", "transition_after": {"overlap": 0.4}},
            {"start_t": 0.0, "end_t": 0.5, "reason": "y", "video": env.ids["b"], "transition_after": {"overlap": 0.3}},
        ],
    }
    rep2 = run_lint(last_and_sum, recipe)
    msgs2 = [f.message for f in rep2.findings if f.rule == "R9"]
    assert any("最后一段之后没有下一段" in m for m in msgs2), msgs2
    assert any("重叠合计" in m for m in msgs2), msgs2

    # full_clip 只抑制节奏规则，不隐藏 R9 错误
    rep_full = run_lint(invalid, recipe, plan_path=plan_file, style="full_clip")
    assert rep_full.errors and any(f.rule == "R9" for f in rep_full.errors)
