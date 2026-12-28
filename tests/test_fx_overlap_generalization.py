"""第 11 批：段内 effects 与相邻重叠同用、吸附与重叠/特效同用（真实 ffmpeg 端到端）。"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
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
    render_plan,
)
from cutlens.workspace import Workspace

_FFMPEG = shutil.which("ffmpeg")
if not _FFMPEG:
    pytest.skip("本机没有 ffmpeg，跳过渲染器端到端", allow_module_level=True)
FFMPEG: str = _FFMPEG

_MARK_PLUGIN = '''
import numpy as np


def mark_a(frame, t, u, ctx):
    out = frame.copy()
    out[60:80, 230:270] = (255, 255, 0)
    return out


def mark_b(frame, t, u, ctx):
    out = frame.copy()
    out[65:85, 120:150] = (0, 255, 255)
    return out
'''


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
    freq: int = 440,
) -> Path:
    w, h = size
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
            f"color=c={color}:s={w}x{h}:r={fps}:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:sample_rate=44100:duration={duration}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-shortest",
            str(path),
        ]
    )
    return path


def _make_click_wav(
    path: Path, bpm: float = 100.0, dur: float = 6.0, sr: int = 44100
) -> Path:
    n = int(sr * dur)
    x = np.zeros(n, dtype=np.float32)
    ln = int(sr * 0.008)
    j = np.arange(ln, dtype=np.float32)
    click = (
        0.9
        * np.exp(-np.linspace(0, 6, ln)).astype(np.float32)
        * np.sin(2 * np.pi * 1800 * j / sr)
    )
    t = 0.0
    period = 60.0 / bpm
    while t < dur:
        i0 = round(t * sr)
        seg = min(ln, n - i0)
        if seg > 0:
            x[i0 : i0 + seg] += click[:seg]
        t += period
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def _decode(path: Path, w: int, h: int) -> np.ndarray:
    proc = subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-an",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    buf = proc.stdout
    assert len(buf) % (w * h * 3) == 0 and len(buf) > 0
    return np.frombuffer(buf, dtype=np.uint8).reshape(-1, h, w, 3)


def _audio_rms(path: Path) -> float:
    proc = subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vn",
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            "8000",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    data = np.frombuffer(proc.stdout, dtype=np.float32)
    return float(np.sqrt(np.mean(data.astype(np.float64) ** 2))) if data.size else 0.0


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("cutlens_fx_ov_general")
    ws = Workspace(root / "ws").ensure()
    va = _make_color_video(root / "red.mp4", "red", freq=440)
    vb = _make_color_video(root / "blue.mp4", "blue", freq=660)
    vc = _make_color_video(root / "lime.mp4", "lime", freq=880)
    ids = {
        key: analyze_video(ws, path, fps=1.0, embedder_name="hash")
        for key, path in (("a", va), ("b", vb), ("c", vc))
    }
    return SimpleNamespace(root=root, ws=ws, ids=ids)


def _write_plugin(tmp_path: Path) -> None:
    (tmp_path / "fx_markers.py").write_text(_MARK_PLUGIN, encoding="utf-8")


def _block(frame: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    return frame[r0:r1, c0:c1].astype(np.float32).reshape(-1, 3).mean(axis=0)


def test_effects_apply_in_overlap_windows_e2e(tmp_path, env):
    _write_plugin(tmp_path)
    plan = {
        "video": env.ids["a"],
        "intent": "特效+重叠：A 尾/B 头先套效果再合成",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "红场",
                "transition_after": {
                    "overlap": 0.4,
                    "effect": {
                        "type": "wipe",
                        "params": {"direction": "left", "feather": 0.0, "easing": "linear"},
                    },
                },
                "effects": [
                    {
                        "type": "custom",
                        "start_t": 0.6,
                        "end_t": 1.0,
                        "params": {"module": "fx_markers.py", "callable": "mark_a"},
                    }
                ],
            },
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "video": env.ids["b"],
                "reason": "蓝场",
                "effects": [
                    {
                        "type": "mask_focus",
                        "start_t": 0.0,
                        "params": {
                            "shape": "circle",
                            "width": 0.4,
                            "center": [0.5, 0.5],
                            "outside_opacity": 0.08,
                        },
                    },
                    {
                        "type": "custom",
                        "start_t": 0.35,
                        "end_t": 1.0,
                        "params": {"module": "fx_markers.py", "callable": "mark_b"},
                    },
                ],
            },
        ],
    }
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "fx_ov.mp4"

    rep = dry_run_plan(env.ws, plan, out, plan_path=plan_file)
    assert rep["ok"] is True, rep["errors"]
    assert rep["fps"] == pytest.approx(25.0)
    assert rep["expected_duration"] == pytest.approx(1.6, abs=1e-6)
    assert [p["type"] for p in rep["parts"]] == ["seg", "overlap", "seg"]
    assert [p["frames"] for p in rep["parts"]] == [15, 10, 15]
    assert len(rep["overlaps"]) == 1
    ov = rep["overlaps"][0]
    assert (ov["after_segment"], ov["before_segment"]) == (1, 2)
    assert ov["frames"] == 10 and ov["start_frame"] == 15 and ov["end_frame"] == 25
    assert ov["a_src_start"] == 0.6 and ov["b_src_start"] == 0.0

    fx = rep["effects"]
    assert len(fx) == 3
    a_fx, mask_fx, b_fx = fx
    assert a_fx["segment"] == 1 and a_fx["effect"]["type"] == "custom"
    assert a_fx["frame_range"] == [15, 25] and a_fx["frames"] == 10
    assert a_fx["out_start_t"] == pytest.approx(0.6)
    assert a_fx["out_end_t"] == pytest.approx(1.0)
    assert mask_fx["segment"] == 2 and mask_fx["effect"]["type"] == "mask_focus"
    assert mask_fx["frame_range"] == [0, 25] and mask_fx["frames"] == 25
    assert mask_fx["out_start_t"] == pytest.approx(0.6)
    assert mask_fx["out_end_t"] == pytest.approx(1.6)
    assert b_fx["segment"] == 2 and b_fx["effect"]["type"] == "custom"
    assert b_fx["frame_range"] == [9, 25] and b_fx["frames"] == 16
    assert b_fx["out_start_t"] == pytest.approx(0.96)

    render_plan(env.ws, plan, out, plan_path=plan_file)
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    for key in (
        "parts",
        "seams_out",
        "seams_planned",
        "cuts",
        "cut_stats",
        "overlaps",
        "effects",
        "snaps",
        "beats_film",
    ):
        assert cuts[key] == rep[key], key
    assert cuts["frame_mismatches"] == 0
    assert all(
        c["status"] == "ok" and c["actual"] == c["planned"] for c in cuts["frame_check"]
    )
    assert _probe_frames(out) == 40
    assert _probe_has_audio(out) is True
    assert _audio_rms(out) > 0.02

    frames = _decode(out, 320, 180)
    assert frames.shape[0] == 40

    # 段1主区间帧5（段局部帧5 < 15）：mark_a（start_t=0.6 → 局部帧15）未生效，仍为红场
    red_blk = _block(frames[5], 60, 80, 230, 270)
    assert red_blk[0] > 170 and red_blk[1] < 100 and red_blk[2] < 100, red_blk

    # 重叠窗帧20（overlap k=5，u=0.55；wipe 左侧 B、右侧 A）
    # A 尾局部帧=15+5=20 落在 mark_a [15,25) → 右侧出现黄标记
    a_blk = _block(frames[20], 60, 80, 230, 270)
    assert a_blk[0] > 190 and a_blk[1] > 190 and a_blk[2] < 120, a_blk
    # B 头局部帧=5 < 9：mark_b 尚未生效，标记位置保持蓝（蒙版聚焦圈内）
    b_early = _block(frames[20], 65, 85, 120, 150)
    assert b_early[2] > 150 and b_early[1] < 120 and b_early[0] < 120, b_early
    # B 头 mask_focus 在重叠中生效：角落（圈外）被压暗
    corner_ov = _block(frames[20], 5, 20, 5, 25)
    assert float(corner_ov.max()) < 80, corner_ov

    # 重叠末帧帧24（k=9，u=0.95；左侧 B）：B 头局部帧=9 命中 mark_b [9,25) → 青色
    b_late = _block(frames[24], 65, 85, 120, 150)
    assert b_late[1] > 170 and b_late[2] > 170 and b_late[0] < 120, b_late

    # 段2主区间帧32（局部帧=头10 + 主内7 = 17）：mark_b 生效；蒙版中心亮蓝、角落压暗
    b_main = _block(frames[32], 65, 85, 120, 150)
    assert b_main[1] > 170 and b_main[2] > 170 and b_main[0] < 120, b_main
    center = _block(frames[32], 85, 105, 155, 175)
    assert center[2] > 160 and center[0] < 100 and center[1] < 110, center
    corner_main = _block(frames[32], 5, 20, 5, 25)
    assert float(corner_main.max()) < 80, corner_main


def test_middle_segment_effect_spans_both_overlaps_dryrun(tmp_path, env):
    plan = {
        "video": env.ids["a"],
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "s1",
                "transition_after": {"overlap": 0.4, "effect": "dissolve"},
            },
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "video": env.ids["b"],
                "reason": "s2",
                "transition_after": {"overlap": 0.4, "effect": "dissolve"},
                "effects": [{"type": "mask_focus", "start_t": 0.0}],
            },
            {"start_t": 0.0, "end_t": 1.0, "video": env.ids["c"], "reason": "s3"},
        ],
    }
    out = tmp_path / "mid.mp4"
    rep = dry_run_plan(env.ws, plan, out)
    assert rep["ok"] is True, rep["errors"]
    assert [p["frames"] for p in rep["parts"]] == [15, 10, 5, 10, 15]
    assert len(rep["effects"]) == 1
    fx = rep["effects"][0]
    # 中段局部帧：头 10 + 主 5 + 尾 10 = 25；成片位置从重叠1起点 0.6s 到重叠2终点 1.6s
    assert fx["segment"] == 2 and fx["frame_range"] == [0, 25]
    assert fx["out_start_t"] == pytest.approx(0.6)
    assert fx["out_end_t"] == pytest.approx(1.6)


def test_snap_beats_with_overlap_and_effects_e2e(tmp_path, env):
    _write_plugin(tmp_path)
    click = _make_click_wav(tmp_path / "click100.wav", bpm=100.0)
    plan = {
        "video": env.ids["a"],
        "intent": "吸附+重叠+特效",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 0.65,
                "reason": "红场",
                "transition_after": {"overlap": 0.3, "effect": "dissolve"},
                "effects": [
                    {
                        "type": "custom",
                        "start_t": 0.0,
                        "end_t": 0.4,
                        "params": {"module": "fx_markers.py", "callable": "mark_a"},
                    }
                ],
            },
            {
                "start_t": 0.1,
                "end_t": 0.8,
                "video": env.ids["b"],
                "reason": "蓝场",
                "effects": [
                    {
                        "type": "mask_focus",
                        "start_t": 0.0,
                        "params": {"shape": "circle", "width": 0.4, "outside_opacity": 0.08},
                    }
                ],
            },
        ],
    }
    plan_file = tmp_path / "snap_plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "snap_ov.mp4"
    rep = dry_run_plan(
        env.ws, plan, out, plan_path=plan_file, music=click, snap_beats=True
    )
    assert rep["ok"] is True, rep["errors"]
    # 吸附先把段1出点 0.65 吸到 0.6，段2入点 0.1 → 0.05，再统一进入成片规划
    assert rep["segments"][0]["end_t"] == pytest.approx(0.6)
    assert rep["segments"][1]["start_t"] == pytest.approx(0.05)
    snapped = [
        s
        for s in rep["snaps"]
        if s["status"] == "snapped" and s["seg"] == 1 and s["cut"] == "seam_after"
    ]
    assert snapped and snapped[0]["after"] == pytest.approx(0.6)
    assert len(rep["overlaps"]) == 1 and rep["overlaps"][0]["overlap"] == pytest.approx(0.3)
    assert len(rep["effects"]) == 2
    assert [p["type"] for p in rep["parts"]] == ["seg", "overlap", "seg"]
    assert rep["expected_duration"] == pytest.approx(
        sum(p["frames"] for p in rep["parts"]) / rep["fps"], abs=1e-6
    )

    render_plan(
        env.ws,
        plan,
        out,
        plan_path=plan_file,
        music=click,
        snap_beats=True,
        music_replace=True,
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    for key in (
        "parts",
        "seams_out",
        "seams_planned",
        "cuts",
        "cuts_fixed",
        "cut_stats",
        "snaps",
        "beats_film",
        "music_offset",
        "overlaps",
        "effects",
    ):
        assert cuts[key] == rep[key], key
    assert cuts["frame_mismatches"] == 0
    assert _probe_frames(out) == sum(p["frames"] for p in rep["parts"])
    assert _probe_has_audio(out) is True


@pytest.mark.parametrize(
    ("seg1_end", "overlap", "needle"),
    [
        (0.65, 0.58, "不足 1 帧"),
        (0.67, 0.6, "不够重叠"),
    ],
)
def test_snap_beats_invalid_overlap_after_snap_plan_error(
    tmp_path, env, seg1_end, overlap, needle
):
    click = _make_click_wav(tmp_path / "click100.wav", bpm=100.0)
    plan = {
        "video": env.ids["a"],
        "segments": [
            {
                "start_t": 0.0,
                "end_t": seg1_end,
                "reason": "红场",
                "transition_after": {"overlap": overlap, "effect": "dissolve"},
            },
            {"start_t": 0.1, "end_t": 0.8, "video": env.ids["b"], "reason": "蓝场"},
        ],
    }
    out = tmp_path / "bad_snap.mp4"
    # 不吸附时计划本身有效，报错来自吸附后重叠约束不满足
    assert dry_run_plan(env.ws, plan, out)["ok"] is True
    rep = dry_run_plan(env.ws, plan, out, music=click, snap_beats=True)
    assert rep["ok"] is False
    assert any(needle in e for e in rep["errors"]), rep["errors"]
    with pytest.raises(PlanError) as ei:
        render_plan(
            env.ws,
            plan,
            out,
            music=click,
            snap_beats=True,
            music_replace=True,
            music_fade_in=0.0,
            music_fade_out=0.0,
        )
    assert needle in str(ei.value)
    assert not out.exists()


def test_snap_motion_with_overlap_and_effects_e2e(tmp_path, env):
    _write_plugin(tmp_path)
    plan = {
        "video": env.ids["a"],
        "intent": "静止点吸附+重叠+特效",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 0.95,
                "reason": "红场",
                "transition_after": {"overlap": 0.3, "effect": "dissolve"},
                "effects": [
                    {
                        "type": "custom",
                        "start_t": 0.0,
                        "end_t": 0.5,
                        "params": {"module": "fx_markers.py", "callable": "mark_a"},
                    }
                ],
            },
            {
                "start_t": 0.0,
                "end_t": 0.8,
                "video": env.ids["b"],
                "reason": "蓝场",
                "effects": [
                    {
                        "type": "mask_focus",
                        "start_t": 0.0,
                        "params": {"shape": "circle", "width": 0.4, "outside_opacity": 0.08},
                    }
                ],
            },
        ],
    }
    plan_file = tmp_path / "motion_plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "snap_motion.mp4"
    rep = dry_run_plan(env.ws, plan, out, plan_path=plan_file, snap_motion=True)
    assert rep["ok"] is True, rep["errors"]
    # 纯色源静止点 [0,1]：段1出点 0.95 吸到 1.0（入点 0 不变）
    assert rep["segments"][0]["end_t"] == pytest.approx(1.0)
    assert any(s["status"] == "snapped" for s in rep["snaps"])
    assert len(rep["overlaps"]) == 1 and len(rep["effects"]) == 2

    render_plan(env.ws, plan, out, plan_path=plan_file, snap_motion=True)
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    for key in ("parts", "snaps", "seams_out", "cuts", "overlaps", "effects"):
        assert cuts[key] == rep[key], key
    assert cuts["frame_mismatches"] == 0
    assert _probe_frames(out) == sum(p["frames"] for p in rep["parts"])


def test_lint_r9_allows_effects_with_overlap_and_keeps_other_guards(tmp_path, env):
    _write_plugin(tmp_path)
    recipe = get_recipe("high-energy")
    combo = {
        "video": env.ids["a"],
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "s1",
                "transition_after": {"overlap": 0.3, "effect": "dissolve"},
                "effects": [{"type": "mask_focus", "start_t": 0.0, "end_t": 0.5}],
            },
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "video": env.ids["b"],
                "reason": "s2",
                "transition_after": {"overlap": 0.3, "effect": "slide"},
                "effects": [
                    {
                        "type": "custom",
                        "start_t": 0.0,
                        "end_t": 1.0,
                        "params": {"module": "fx_markers.py", "callable": "mark_b"},
                    }
                ],
            },
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "video": env.ids["c"],
                "reason": "s3",
                "effects": [{"type": "mask_focus", "start_t": 0.0, "end_t": 0.5}],
            },
        ],
    }
    combo_file = tmp_path / "combo.json"
    combo_file.write_text(json.dumps(combo, ensure_ascii=False), encoding="utf-8")
    report = run_lint(combo, recipe, plan_path=combo_file)
    r9 = [f.message for f in report.findings if f.rule == "R9"]
    assert r9 == [], r9

    # 重叠不放松 effects 越界校验
    beyond = {
        "video": env.ids["a"],
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "s1",
                "transition_after": {"overlap": 0.3, "effect": "dissolve"},
                "effects": [{"type": "mask_focus", "start_t": 1.5, "end_t": 2.0}],
            },
            {"start_t": 0.0, "end_t": 1.0, "video": env.ids["b"], "reason": "s2"},
        ],
    }
    rep_beyond = run_lint(beyond, recipe)
    msgs_beyond = [f.message for f in rep_beyond.findings if f.rule == "R9"]
    assert any("超出段时长" in m for m in msgs_beyond), msgs_beyond

    # matte+effects、matte+重叠的拒绝规则保持不变
    matte_bad = {
        "video": env.ids["a"],
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "s1",
                "matte": {"target": "left", "background": "#00ff00"},
                "transition_after": {"overlap": 0.3, "effect": "dissolve"},
                "effects": [{"type": "mask_focus", "start_t": 0.0, "end_t": 0.5}],
            },
            {"start_t": 0.0, "end_t": 1.0, "video": env.ids["b"], "reason": "s2"},
        ],
    }
    rep_matte = run_lint(matte_bad, recipe)
    msgs_matte = [f.message for f in rep_matte.findings if f.rule == "R9"]
    assert any("不能同时使用 matte 与 effects" in m for m in msgs_matte), msgs_matte
    assert any("使用 matte，暂不支持同时参与重叠转场" in m for m in msgs_matte), (
        msgs_matte
    )
