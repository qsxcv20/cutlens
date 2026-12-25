"""T25：稳定段 hold 检测（shots --stable）与自定义 fps/范围联系表（sheet --fps/--range）。"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.sheet import (
    _plan_range_times,
    make_range_sheet,
    parse_range_spec,
)
from cutlens.shots import (
    _audio_unstable_times,
    build_shot_table,
    detect_stable_holds,
    format_shot_table_md,
    format_shot_table_summary,
)
from cutlens.workspace import Workspace

runner = CliRunner()


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-600:]


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        pytest.skip("本机没有 ffmpeg")
    return exe


def _make_video(path: Path, filt: str, *, size: str = "160x90", extra_in: list[str] | None = None, extra_out: list[str] | None = None) -> Path:
    cmd = [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", filt]
    if extra_in:
        cmd += extra_in
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    if extra_out:
        cmd += extra_out
    cmd += ["-shortest", str(path)] if extra_in else [str(path)]
    _run(cmd)
    return path


def _make_speech_wav(path: Path, dur: float = 8.0, sr: int = 44100) -> Path:
    """合成口播样音频：0.32s 周期音节（0.20s 发声 / 0.12s 停顿），每音节目音高/幅度不同。"""
    n = int(sr * dur)
    x = np.zeros(n, dtype=np.float32)
    t0, k = 0.0, 0
    while t0 < dur:
        m = int(0.20 * sr)
        i0 = int(t0 * sr)
        seg = min(m, n - i0)
        if seg > 0:
            tt = np.arange(seg) / sr
            f0 = 160.0 + 60.0 * ((k * 7) % 5) / 4.0
            amp = 0.25 + 0.3 * ((k * 3) % 4) / 3.0
            env = np.clip(np.minimum(tt / 0.02, (0.20 - tt) / 0.03), 0.0, 1.0)
            sig = (
                np.sin(2 * np.pi * f0 * tt)
                + np.sin(2 * np.pi * 2 * f0 * tt) / 2
                + np.sin(2 * np.pi * 3 * f0 * tt) / 3
            )
            x[i0 : i0 + seg] += (amp * env * sig)[:seg].astype(np.float32)
        t0 += 0.32
        k += 1
    x = x / max(1.0, float(np.abs(x).max()) / 0.8)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def _unit_vec(angle: float) -> np.ndarray:
    return np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float32)


def _frames(times: list[float]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(t=float(t), path=Path(f"frame_{round(t * 1000):07d}.jpg"))
        for t in times
    ]


# ── hold 检测纯函数 ────────────────────────────────────────────────


def test_detect_still_hold_unit() -> None:
    frames = _frames([float(i) for i in range(10)])
    vecs = np.stack([_unit_vec(0.3)] * 10)
    holds = detect_stable_holds(frames, vecs)
    assert len(holds) == 1
    h = holds[0]
    assert h["index"] == 1 and h["start_t"] == 0.0 and h["end_t"] == 9.0
    assert h["duration"] == 9.0 and h["frames"] == 10
    assert h["kind"] == "still" and h["mean_diff"] == 0.0 and h["max_diff"] == 0.0
    assert h["saved_reads"] == 9
    assert h["rep_frame_t"] == 0.0
    assert h["rep_frame"] == "frame_0000000.jpg"
    assert h["rep_frame_path"].endswith("frame_0000000.jpg")


def test_detect_slow_push_kind_and_threshold() -> None:
    # Δθ=0.2rad → 动量 1-cos=0.01993 ≤0.03：照片流慢推也算 hold，标 slow
    frames = _frames([0.5 * i for i in range(8)])
    vecs = np.stack([_unit_vec(0.2 * i) for i in range(8)])
    holds = detect_stable_holds(frames, vecs)
    assert len(holds) == 1
    h = holds[0]
    assert h["kind"] == "slow"
    assert h["mean_diff"] == pytest.approx(1 - math.cos(0.2), abs=1e-4)
    assert h["max_diff"] == pytest.approx(1 - math.cos(0.2), abs=1e-4)
    assert h["duration"] == 3.5 and h["frames"] == 8 and h["saved_reads"] == 7
    # 参数更严（宁严勿宽）→ 慢推不再算 hold
    assert detect_stable_holds(frames, vecs, max_diff=0.01) == []
    # 时长不足 3s → 不算
    assert detect_stable_holds(_frames([0.0, 1.0, 2.0]), np.stack([_unit_vec(0.0)] * 3)) == []
    # 恰好 3.0s（4 帧）→ 算
    h3 = detect_stable_holds(_frames([0.0, 1.0, 2.0, 3.0]), np.stack([_unit_vec(0.0)] * 4))
    assert len(h3) == 1 and h3[0]["duration"] == 3.0 and h3[0]["saved_reads"] == 3


def test_detect_hold_split_on_motion_jump_and_audio_unstable() -> None:
    # 0..5 静止，6 处跳变（角度+1rad 动量 0.46），6..11 再静止 → 两段 5s hold
    angles = [0.0] * 6 + [1.0] * 6
    frames = _frames([float(i) for i in range(12)])
    vecs = np.stack([_unit_vec(a) for a in angles])
    holds = detect_stable_holds(frames, vecs)
    assert [(h["start_t"], h["end_t"], h["frames"], h["saved_reads"]) for h in holds] == [
        (0.0, 5.0, 6, 5),
        (6.0, 11.0, 6, 5),
    ]
    # 语音样起伏时刻落在 [4,5) 链接内 → 断链：0..4（4s）与 5..9（4s）两段
    still_frames = _frames([float(i) for i in range(10)])
    still_vecs = np.stack([_unit_vec(0.0)] * 10)
    broken = detect_stable_holds(still_frames, still_vecs, unstable_audio_t=[4.2])
    assert [(h["start_t"], h["end_t"], h["frames"], h["saved_reads"]) for h in broken] == [
        (0.0, 4.0, 5, 4),
        (5.0, 9.0, 5, 4),
    ]
    # 起伏时刻不落在任何链接区间（在 4.0 边界上不算 [4,5) 之外？4.0 落在 [4,5) 内）
    # 多个起伏让每段都 <3s → 无 hold
    dense = [round(0.5 * i + 0.1, 3) for i in range(18)]
    assert detect_stable_holds(still_frames, still_vecs, unstable_audio_t=dense) == []


# ── 真实素材：shots --stable ────────────────────────────────────────


@pytest.fixture(scope="module")
def hold_ws(tmp_path_factory: pytest.TempPathFactory) -> dict:
    d = tmp_path_factory.mktemp("hold_ws")
    ff = _ffmpeg()
    slides = d / "slides.mp4"
    _run(
        [
            ff, "-hide_banner", "-loglevel", "error", "-y", "-filter_complex",
            (
                "color=c=blue:s=160x90:r=2:d=4.5[a];color=c=red:s=160x90:r=2:d=4.5[b];"
                "[a][b]concat=n=2:v=1:a=0[v]"
            ),
            "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", str(slides),
        ]
    )
    static = _make_video(d / "static.mp4", "color=c=blue:s=160x90:r=1:d=8")
    speech_wav = _make_speech_wav(d / "speech.wav", 8.0)
    spoken = d / "static_speech.mp4"
    _run(
        [
            ff, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(static), "-i", str(speech_wav),
            "-c:v", "copy", "-c:a", "aac", "-shortest", str(spoken),
        ]
    )
    ws = Workspace(d / "ws").ensure()
    v_slides = analyze_video(ws, slides, fps=2.0, embedder_name="hash")
    v_static = analyze_video(ws, static, fps=1.0, embedder_name="hash")
    v_spoken = analyze_video(ws, spoken, fps=1.0, embedder_name="hash")
    return {
        "dir": d,
        "ws": ws,
        "v_slides": v_slides,
        "v_static": v_static,
        "v_spoken": v_spoken,
        "slides": slides,
        "static": static,
        "spoken": spoken,
    }


def test_shots_stable_detects_slides_holds_and_keeps_defaults(hold_ws: dict) -> None:
    ws: Workspace = hold_ws["ws"]
    vid = hold_ws["v_slides"]
    default = build_shot_table(ws, vid, build_storyboards=False)
    assert "holds" not in default and "stable" not in default
    assert not any("hold" in k for k in default)

    with_stable = build_shot_table(ws, vid, build_storyboards=False, stable=True)
    holds = with_stable["holds"]
    assert len(holds) == 2
    st = with_stable["stable"]
    assert st["hold_count"] == 2
    assert st["saved_reads"] == 16  # 每段 9 帧只读 1 张 → 各省 8，共 16（估算）
    assert st["saved_reads_estimated"] is True
    assert st["frames"] == 18
    assert st["params"]["max_diff"] == 0.03
    assert st["params"]["min_sec"] == 3.0
    assert st["params"]["audio_checked"] is False  # 幻灯片无音轨
    for h in holds:
        assert h["duration"] >= 3.0 and h["kind"] == "still"
        assert h["frames"] == 9 and h["saved_reads"] == 8
        assert Path(h["rep_frame_path"]).is_file()
    assert holds[0]["end_t"] < holds[1]["start_t"]  # 切到红图处断开

    # 不得改变默认切分 / shot index（场记按 index 绑）
    assert with_stable["shots"] == default["shots"]
    assert with_stable["chapters"] == default["chapters"]
    assert with_stable["scene_boundaries_t"] == default["scene_boundaries_t"]
    assert with_stable["duplicate_candidates"] == default["duplicate_candidates"]
    assert with_stable["schema_version"] == 1


def test_shots_stable_summary_and_cli(hold_ws: dict) -> None:
    ws: Workspace = hold_ws["ws"]
    vid = hold_ws["v_slides"]
    table = build_shot_table(ws, vid, build_storyboards=False, stable=True)
    summ = format_shot_table_summary(table)
    assert "稳定段 hold" in summ
    assert "2 段" in summ and "估算省读 16 张" in summ and "估算值" in summ
    assert "- hold#1" in summ and "- hold#2" in summ
    assert "max_diff=0.03 min_sec=3.0" in summ
    md = format_shot_table_md(table)
    assert "## 稳定段 hold（2 段" in md and "估算省读 16 张" in md
    default_summ = format_shot_table_summary(build_shot_table(ws, vid, build_storyboards=False))
    assert "稳定段 hold" not in default_summ

    res = runner.invoke(
        app, ["shots", vid, "-w", str(ws.root), "--stable", "--no-storyboard", "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["stable"]["hold_count"] == 2 and len(data["holds"]) == 2
    res_def = runner.invoke(
        app, ["shots", vid, "-w", str(ws.root), "--no-storyboard", "--json"]
    )
    assert res_def.exit_code == 0
    data_def = json.loads(res_def.stdout)
    assert "holds" not in data_def and "stable" not in data_def
    assert data_def["shots"] == data["shots"]
    res_txt = runner.invoke(
        app, ["shots", vid, "-w", str(ws.root), "--stable", "--no-storyboard", "--summary"]
    )
    assert res_txt.exit_code == 0 and "稳定段 hold" in res_txt.stdout


def test_static_silent_vs_speech_audio_gate(hold_ws: dict) -> None:
    ws: Workspace = hold_ws["ws"]
    # 静帧无音轨 → 1 段 7s hold
    silent = build_shot_table(ws, hold_ws["v_static"], build_storyboards=False, stable=True)
    assert silent["stable"]["params"]["audio_checked"] is False
    assert silent["stable"]["hold_count"] == 1
    assert silent["holds"][0]["duration"] == 7.0
    assert silent["stable"]["saved_reads"] == 7

    # 同一静帧 + 口播样音节音频 → 音频起伏门控断开所有链接，不误并 hold
    ok, unstable = _audio_unstable_times(str(hold_ws["spoken"]))
    assert ok is True and len(unstable) >= 50
    spoken = build_shot_table(ws, hold_ws["v_spoken"], build_storyboards=False, stable=True)
    assert spoken["stable"]["params"]["audio_checked"] is True
    assert spoken["stable"]["hold_count"] == 0
    assert spoken["holds"] == []
    assert spoken["stable"]["saved_reads"] == 0
    # 但镜头切分本身不受影响（静帧仍是 1 镜）
    assert len(spoken["shots"]) == 1


# ── sheet 联系表：纯函数 ────────────────────────────────────────────


def test_parse_range_spec() -> None:
    assert parse_range_spec("0-54") == (0.0, 54.0)
    assert parse_range_spec("10:20") == (10.0, 20.0)
    assert parse_range_spec("5~15.5") == (5.0, 15.5)
    assert parse_range_spec("-20") == (None, 20.0)
    assert parse_range_spec("10-") == (10.0, None)
    for bad in ("abc", "", "-", "1-2-3", "1..2"):
        with pytest.raises(ValueError):
            parse_range_spec(bad)


def test_plan_range_times_and_auto_downsample() -> None:
    # 2s @2fps → 5 个采样点（0,0.5,1,1.5,2）
    times, eff, auto = _plan_range_times(0.0, 2.0, 2.0, 16)
    assert auto is False and eff == 2.0
    assert times == [0.0, 0.5, 1.0, 1.5, 2.0]
    # 5 个点 > cells=4 → 自动降采样：4 格均匀覆盖首尾，有效 fps=(4-1)/2=1.5
    times, eff, auto = _plan_range_times(0.0, 2.0, 2.0, 4)
    assert auto is True and eff == pytest.approx(1.5)
    assert len(times) == 4 and times[0] == 0.0 and times[-1] == 2.0
    assert times[1] == pytest.approx(2.0 / 3.0)
    # 长段 60s @1fps 请求 61 点 → 降为 16 格，有效 fps=15/60=0.25
    times, eff, auto = _plan_range_times(0.0, 60.0, 1.0, 16)
    assert auto is True and len(times) == 16 and eff == pytest.approx(0.25)
    assert times[0] == 0.0 and times[-1] == 60.0
    # 恰好等于 cells 不降采样
    times, eff, auto = _plan_range_times(10.0, 17.5, 2.0, 16)
    assert auto is False and len(times) == 16 and eff == 2.0
    # cells=1 → 取区间中点
    times, _, auto = _plan_range_times(0.0, 1.0, 2.0, 1)
    assert auto is True and times == [0.5]


# ── sheet 联系表：真实生成 + 清单 + CLI ────────────────────────────


@pytest.fixture(scope="module")
def sheet_ws(tmp_path_factory: pytest.TempPathFactory) -> dict:
    d = tmp_path_factory.mktemp("sheet_ws")
    land = _make_video(d / "land.mp4", "testsrc2=s=320x180:r=4:d=4")
    port = _make_video(d / "port.mp4", "testsrc2=s=180x320:r=2:d=4")
    ws = Workspace(d / "ws").ensure()
    v_land = analyze_video(ws, land, fps=1.0, embedder_name="hash")
    v_port = analyze_video(ws, port, fps=1.0, embedder_name="hash")
    return {"dir": d, "ws": ws, "v_land": v_land, "v_port": v_port}


def test_make_range_sheet_defaults_manifest_and_image(sheet_ws: dict) -> None:
    ws: Workspace = sheet_ws["ws"]
    man = make_range_sheet(ws, sheet_ws["v_land"], start_t=0.0, end_t=4.0, fps=2.0)
    # 4s @2fps → 9 个采样点，≤ 默认 16 格 → 不降采样
    assert man["requested_fps"] == 2.0 and man["effective_fps"] == 2.0
    assert man["auto_downsampled"] is False
    assert man["cells"] == 9 and man["cols"] == 4 and man["rows"] == 3
    assert man["cell"] == [480, 270] and man["label_height"] == 30
    assert man["range"] == {"start": 0.0, "end": 4.0}
    assert man["saved_reads"] == 8 and man["saved_reads_estimated"] is True
    assert len(man["frames"]) == 9
    assert [f["t"] for f in man["frames"]] == [i * 0.5 for i in range(9)]
    for f in man["frames"]:
        assert f["source"] in ("index", "grab")
        assert 0.0 <= f["frame_t"] <= 4.0001
    sheet_path = Path(man["sheet"])
    man_path = Path(man["manifest"])
    assert sheet_path.is_file() and man_path.is_file()
    assert man_path.read_text(encoding="utf-8") == json.dumps(man, ensure_ascii=False)
    with Image.open(sheet_path) as im:
        assert im.size == (4 * 480, 3 * 300)
        arr = np.asarray(im.convert("L"), dtype=np.float32)
        assert float(arr.std()) > 5.0  # 有实际画面内容，不是空图
        # 标签区文字存在（底部 30px 行里有亮像素）
        label_strip = arr[2 * 300 + 270 : 3 * 300, :]
        assert float((label_strip > 150).mean()) > 0.005


def test_make_range_sheet_auto_downsample_and_portrait(sheet_ws: dict) -> None:
    ws: Workspace = sheet_ws["ws"]
    # 4s @10fps 请求 41 点 > cells=6 → 自动降为 6 格，有效 fps=(6-1)/4=1.25
    man = make_range_sheet(
        ws, sheet_ws["v_land"], start_t=0.0, end_t=4.0, fps=10.0, cells=6
    )
    assert man["auto_downsampled"] is True
    assert man["cells"] == 6 and man["cols"] == 4 and man["rows"] == 2
    assert man["cells"] <= 6 and man["requested_fps"] == 10.0
    assert man["effective_fps"] == pytest.approx(1.25)
    assert len(man["frames"]) == 6
    assert man["frames"][0]["t"] == 0.0 and man["frames"][-1]["t"] == 4.0
    assert man["saved_reads"] == 5
    with Image.open(man["sheet"]) as im:
        assert im.size == (4 * 480, 2 * 300)

    # 竖屏源：格尺寸 270×480（格宽仍 ≥240）
    man_p = make_range_sheet(
        ws, sheet_ws["v_port"], start_t=0.0, end_t=4.0, fps=2.0, cells=16
    )
    assert man_p["cell"] == [270, 480]
    assert man_p["cells"] == 9 and man_p["cols"] == 4 and man_p["rows"] == 3
    with Image.open(man_p["sheet"]) as im:
        assert im.size == (4 * 270, 3 * (480 + 30))


def test_make_range_sheet_validation(sheet_ws: dict) -> None:
    import re

    ws: Workspace = sheet_ws["ws"]
    vid = sheet_ws["v_land"]
    for a, b, f, c, msg in (
        (0.0, 99.0, 2.0, 16, "超出视频时长"),
        (-1.0, 2.0, 2.0, 16, "越界"),
        (3.0, 2.0, 2.0, 16, "必须大于"),
        (0.0, 2.0, 0.0, 16, "需在 (0, 120]"),
        (0.0, 2.0, 200.0, 16, "需在 (0, 120]"),
        (0.0, 2.0, 2.0, 0, "1–36"),
        (0.0, 2.0, 2.0, 40, "1–36"),
    ):
        with pytest.raises(ValueError, match=re.escape(msg)):
            make_range_sheet(ws, vid, start_t=a, end_t=b, fps=f, cells=c)


def test_cli_sheet_new_mode_and_legacy(sheet_ws: dict, tmp_path: Path) -> None:
    ws = str(sheet_ws["ws"].root)
    vid = sheet_ws["v_land"]
    # 旧默认：--cells 4 不带 --fps/--range → 走旧 make_sheet，JSON 字段不变
    legacy_out = tmp_path / "legacy.jpg"
    res_old = runner.invoke(
        app, ["sheet", vid, "-w", ws, "--cells", "4", "--json", "-o", str(legacy_out)]
    )
    assert res_old.exit_code == 0, res_old.output
    old = json.loads(res_old.stdout)
    assert old["schema_version"] == 1 and old["cells"] == 4
    assert old["sheet"] == str(legacy_out.resolve())
    assert "auto_downsampled" not in old and "frames" not in old
    assert legacy_out.is_file()

    # 新联系表：--range + --fps，2s @2fps 请求 5 点 > cells 4 → 自动降采样
    res = runner.invoke(
        app,
        ["sheet", vid, "-w", ws, "--range", "0-2", "--fps", "2", "--cells", "4", "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["video_id"] == vid
    assert data["range"] == {"start": 0.0, "end": 2.0}
    assert data["requested_fps"] == 2.0
    assert data["effective_fps"] == pytest.approx(1.5)
    assert data["auto_downsampled"] is True
    assert data["cells"] == 4 and data["cols"] == 2 and data["rows"] == 2
    assert len(data["frames"]) == 4 and data["saved_reads"] == 3
    assert data["saved_reads_estimated"] is True
    assert Path(data["sheet"]).is_file() and Path(data["manifest"]).is_file()
    assert data["cols"] * data["cell"][0] >= 4 * 240

    # 只给 --fps（不写 --range）：默认整段 0–4s @0.5fps → 3 点
    res_fps = runner.invoke(app, ["sheet", vid, "-w", ws, "--fps", "0.5", "--json"])
    assert res_fps.exit_code == 0, res_fps.output
    d2 = json.loads(res_fps.stdout)
    assert d2["range"] == {"start": 0.0, "end": 4.0}
    assert d2["auto_downsampled"] is False and d2["effective_fps"] == 0.5
    assert [f["t"] for f in d2["frames"]] == [0.0, 2.0, 4.0]

    # 文本输出摘要
    res_txt = runner.invoke(
        app, ["sheet", vid, "-w", ws, "--range", "0~2", "--fps", "2", "--cells", "4"]
    )
    assert res_txt.exit_code == 0
    assert "拼图：" in res_txt.stdout and "自动降采样：是" in res_txt.stdout
    assert "估算可省读 3 张（估算）" in res_txt.stdout and "清单：" in res_txt.stdout

    # 错误路径：可行动报错 + 非零退出
    for args, expect in (
        (["--range", "0-99", "--fps", "2"], "超出视频时长"),
        (["--range", "abc", "--fps", "2"], "格式无效"),
        (["--range", "3-1", "--fps", "2"], "必须大于"),
        (["--range", "0-2", "--fps", "0"], "需在 (0, 120]"),
        (["--range", "0-2", "--cells", "40"], "1–36"),
        (["--chapters", "--range", "0-2"], "不能与"),
        (["--range", "0-2", "--start", "0"], "二选一"),
    ):
        bad = runner.invoke(app, ["sheet", vid, "-w", ws, *args])
        assert bad.exit_code == 1, args
        assert expect in bad.output, (args, bad.output)