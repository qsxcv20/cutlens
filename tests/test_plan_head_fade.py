"""plan 级 fade_in / black_head、时间线整体后移、parts additive 源信息与校验回归。"""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from cutlens.analyze import analyze_video
from cutlens.flowcheck import flow_check
from cutlens.lint import BLACK_MAX_SEC, FADE_MAX_SEC, lint_plan
from cutlens.plansnap import (
    GLOBAL_KEYS,
    diff_plan,
    normalize_plan,
    plan_fingerprint,
)
from cutlens.recipes import get_recipe
from cutlens.render import PlanError, dry_run_plan, render_plan
from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace

FPS = 24
W, H = 320, 240


def _make_bright_video(path: Path, dur: float = 2.0) -> Path:
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=white:s={W}x{H}:r={FPS}:d={dur}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={dur}:sample_rate=44100",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-shortest",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    return path


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("plan_head_fade")
    ws = Workspace(root / "ws").ensure()
    src = _make_bright_video(root / "bright.mp4")
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    return {"root": root, "ws": ws, "vid": vid, "src": src}


def _decode_luma(path: Path) -> np.ndarray:
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[-400:]
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = W * H
    return arr[: len(arr) // n * n].reshape(-1, n).astype(np.float32)


def _decode_audio(path: Path) -> np.ndarray:
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "44100",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[-400:]
    return np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)


def _rms(seg: np.ndarray) -> float:
    return float(np.sqrt(np.mean(seg**2))) if seg.size else 0.0


def test_black_head_pure_black_timeline_shift_and_parts_metadata(env, tmp_path):
    ws, vid = env["ws"], env["vid"]
    plan = {
        "video": vid,
        "black_head": 0.5,
        "black_tail": 0.25,
        "segments": [
            {"start_t": 0.0, "end_t": 0.75, "reason": "a"},
            {"start_t": 0.5, "end_t": 1.5, "reason": "b"},
        ],
    }
    out = tmp_path / "black_head.mp4"
    rep = dry_run_plan(ws, plan, out)
    assert rep["ok"] is True, rep["errors"]
    assert rep["fade_in"] == 0.0 and rep["black_head"] == 0.5
    # 0.5 + 0.75 + 1.0 + 0.25 = 2.5s
    assert rep["expected_duration"] == pytest.approx(2.5, abs=0.01)
    assert [p["type"] for p in rep["parts"]] == ["black", "seg", "seg", "black"]
    assert rep["parts"][0]["pos"] == "head"
    assert rep["parts"][-1]["pos"] == "tail"
    assert rep["parts"][1]["video_id"] == vid
    assert rep["parts"][1]["src_in"] == 0.0
    assert rep["parts"][1]["src_out"] == pytest.approx(0.75, abs=1e-6)
    assert rep["parts"][2]["video_id"] == vid
    assert rep["parts"][2]["src_in"] == pytest.approx(0.5, abs=1e-6)
    assert rep["parts"][2]["src_out"] == pytest.approx(1.5, abs=1e-6)
    # seams 整体后移 black_head；cuts 只列内容硬切，不含片头黑场边界（不再出现 segment:0 / after_type=black）
    assert rep["seams_out"] == [0.5, 1.25, 2.25]
    assert [c["actual_t"] for c in rep["cuts"]] == [1.25, 2.25]
    assert all(
        c["after_type"] != "black" and c["segment"] >= 1 for c in rep["cuts"]
    )
    assert rep["cuts"][0]["after_type"] == "seg"
    assert rep["cuts"][0]["segment"] == 1
    assert rep["cuts"][1]["segment"] == 2

    made = render_plan(ws, plan, out)
    cuts = json.loads(Path(str(made) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["parts"] == rep["parts"]
    assert cuts["seams_out"] == rep["seams_out"]
    assert cuts["fade_in"] == 0.0 and cuts["black_head"] == 0.5
    assert cuts["fade_out"] == 0.0 and cuts["black_tail"] == 0.25
    assert cuts["plan"]["fade_in"] == 0.0
    assert cuts["plan"]["black_head"] == 0.5

    means = _decode_luma(made).mean(axis=1)
    assert len(means) == 60  # 12 + 18 + 24 + 6
    assert float(means[:12].max()) <= 2.0, "black_head 帧必须纯黑"
    assert float(means[12:30].min()) > 200.0, "black_head 之后应恢复原画面"
    assert float(means[-6:].max()) <= 2.0, "black_tail 帧必须纯黑"


def _make_click_wav(
    path: Path, bpm: float = 120.0, dur: float = 12.0, sr: int = 44100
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
        w.writeframes((np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes())
    return path


def test_black_head_snap_beats_rounds_head_frames_and_lands_on_beat(env, tmp_path):
    ws, vid = env["ws"], env["vid"]
    click = _make_click_wav(tmp_path / "click120.wav")
    plan = {
        "video": vid,
        "black_head": 0.25,
        "segments": [
            {"start_t": 0.0, "end_t": 1.2, "reason": "a"},
            {"start_t": 1.2, "end_t": 2.0, "reason": "b"},
        ],
    }
    out = tmp_path / "bh_snap.mp4"
    rep = dry_run_plan(ws, plan, out, music=click, snap_beats=True, out_fps=30.0)
    assert rep["ok"] is True, rep["errors"]
    assert rep["fps"] == 30.0
    head = rep["parts"][0]
    assert head["type"] == "black" and head["pos"] == "head"
    assert head["frames"] == 8, "black_head=0.25@30fps 取整为 8 帧"
    assert head["dur"] == pytest.approx(8 / 30, abs=1e-6)
    assert any(
        s["status"] == "snapped" and s["seg"] == 1 and s["cut"] == "seam_after"
        for s in rep["snaps"]
    ), rep["snaps"]
    cut = rep["cuts"][0]
    assert cut["after_type"] == "seg" and cut["segment"] == 1
    assert cut["actual_t"] == pytest.approx(1.5, abs=1e-3)
    assert cut["nearest_beat_t"] == pytest.approx(1.5, abs=0.01)
    assert abs(cut["beat_err_ms"]) <= 1000.0 / 30.0 / 2.0
    assert all(
        c["after_type"] != "black" and c["segment"] >= 1 for c in rep["cuts"]
    )
    assert not (tmp_path / "bh_snap_parts").exists(), "dry-run 不应创建 _parts 目录"

    made = render_plan(
        ws,
        plan,
        out,
        music=click,
        music_replace=True,
        snap_beats=True,
        out_fps=30.0,
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    cuts = json.loads(Path(str(made) + ".cuts.json").read_text(encoding="utf-8"))
    for key in ("parts", "cuts", "seams_out", "seams_planned", "snaps", "beats_film"):
        assert cuts[key] == rep[key], key
    assert cuts["black_head"] == 0.25
    assert cuts["cuts"][0]["actual_t"] == pytest.approx(1.5, abs=1e-3)
    assert abs(cuts["cuts"][0]["beat_err_ms"]) <= 1000.0 / 30.0 / 2.0
    assert all(
        c["after_type"] != "black" and c["segment"] >= 1 for c in cuts["cuts"]
    )
    assert not (tmp_path / "bh_snap_parts").exists()


def test_fade_in_linear_brightness_and_synced_audio_fade(env, tmp_path):
    ws, vid = env["ws"], env["vid"]
    plan = {
        "video": vid,
        "black_head": 0.25,
        "fade_in": 0.5,
        "segments": [{"start_t": 0.0, "end_t": 1.5, "reason": "a"}],
    }
    out = tmp_path / "fade_in.mp4"
    rep = dry_run_plan(ws, plan, out)
    assert rep["ok"] is True, rep["errors"]
    assert rep["fade_in"] == 0.5 and rep["black_head"] == 0.25
    made = render_plan(ws, plan, out)
    cuts = json.loads(Path(str(made) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["fade_in"] == 0.5 and cuts["black_head"] == 0.25
    assert cuts["plan"]["fade_in"] == 0.5 and cuts["plan"]["black_head"] == 0.25

    means = _decode_luma(made).mean(axis=1)
    head_frames = round(0.25 * FPS)  # 6
    fade_frames = round(0.5 * FPS)  # 12
    assert float(means[:head_frames].max()) <= 2.0
    content = means[head_frames:]
    # 首帧纯黑，随后逐帧线性升至满亮（第 12 帧=0.5s 全亮）
    assert float(content[0]) <= 3.0, f"fade_in 首帧应为纯黑：{content[0]}"
    ramp = content[: fade_frames + 1]
    diffs = np.diff(ramp)
    assert np.all(diffs > 0), f"fade_in 亮度应逐帧上升：{ramp.tolist()}"
    expected = 255.0 * np.arange(fade_frames + 1) / fade_frames
    assert np.max(np.abs(ramp - expected)) <= 8.0, (ramp.tolist(), expected.tolist())
    assert float(content[fade_frames + 2 : fade_frames + 6].min()) > 240.0

    audio = _decode_audio(made)
    sr = 44100
    cs = head_frames / FPS  # 0.25s：内容起点（black_head 之后）
    assert _rms(audio[int(0.02 * sr) : int(0.2 * sr)]) < 1e-4, "black_head 应为静音"
    steady = _rms(audio[int((cs + 0.8) * sr) : int((cs + 1.0) * sr)])
    assert steady > 0.02
    r_lo = _rms(audio[int((cs + 0.04) * sr) : int((cs + 0.12) * sr)])
    r_mid = _rms(audio[int((cs + 0.20) * sr) : int((cs + 0.30) * sr)])
    r_hi = _rms(audio[int((cs + 0.40) * sr) : int((cs + 0.48) * sr)])
    assert r_lo < r_mid < r_hi < steady * 1.15, (r_lo, r_mid, r_hi, steady)
    assert 0.05 < r_lo / steady < 0.45
    assert 0.30 < r_mid / steady < 0.70
    assert 0.70 < r_hi / steady < 1.05


def test_head_fade_combo_overlap_effect_tail_and_flowcheck(env, tmp_path):
    ws, vid = env["ws"], env["vid"]
    effect = {
        "type": "mask_focus",
        "start_t": 0.0,
        "end_t": 0.2,
        "params": {"shape": "circle", "width": 0.5, "outside_opacity": 0.2},
    }
    plan = {
        "video": vid,
        "black_head": 0.25,
        "fade_in": 0.25,
        "black_tail": 0.25,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 0.75,
                "reason": "a",
                "transition_after": {"overlap": 0.25, "effect": "dissolve"},
            },
            {"start_t": 0.5, "end_t": 1.25, "reason": "b", "effects": [effect]},
        ],
    }
    out = tmp_path / "combo.mp4"
    rep = dry_run_plan(ws, plan, out)
    assert rep["ok"] is True, rep["errors"]
    assert [p["type"] for p in rep["parts"]] == [
        "black",
        "seg",
        "overlap",
        "seg",
        "black",
    ]
    assert [p["frames"] for p in rep["parts"]] == [6, 12, 6, 12, 6]
    assert rep["expected_duration"] == pytest.approx(42 / FPS, abs=1e-3)
    parts = rep["parts"]
    assert parts[0]["pos"] == "head" and parts[-1]["pos"] == "tail"
    assert (parts[1]["video_id"], parts[1]["src_in"], parts[1]["src_out"]) == (
        vid,
        0.0,
        0.5,
    )
    assert parts[2]["a_video_id"] == vid
    assert parts[2]["a_src_in"] == pytest.approx(0.5, abs=1e-6)
    assert parts[2]["a_src_out"] == pytest.approx(0.75, abs=1e-6)
    assert parts[2]["b_video_id"] == vid
    assert parts[2]["b_src_in"] == pytest.approx(0.5, abs=1e-6)
    assert parts[2]["b_src_out"] == pytest.approx(0.75, abs=1e-6)
    assert parts[3]["video_id"] == vid
    assert parts[3]["src_in"] == pytest.approx(0.75, abs=1e-6)
    assert parts[3]["src_out"] == pytest.approx(1.25, abs=1e-6)
    # overlap / effects / seams 全部按 black_head 后移
    assert rep["overlaps"][0]["start_t"] == pytest.approx(0.75, abs=1e-3)
    assert rep["overlaps"][0]["end_t"] == pytest.approx(1.0, abs=1e-3)
    assert rep["overlaps"][0]["start_frame"] == 18
    assert rep["effects"][0]["out_start_t"] == pytest.approx(0.75, abs=1e-3)
    assert rep["seams_out"] == [0.25, 0.75, 1.0, 1.5]

    made = render_plan(ws, plan, out)
    cuts = json.loads(Path(str(made) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["parts"] == rep["parts"]
    assert cuts["overlaps"] == rep["overlaps"]
    assert cuts["effects"] == rep["effects"]
    assert cuts["seams_out"] == rep["seams_out"]
    assert cuts["fade_in"] == 0.25 and cuts["black_head"] == 0.25
    means = _decode_luma(made).mean(axis=1)
    assert len(means) == 42
    assert float(means[:6].max()) <= 2.0
    assert float(means[-6:].max()) <= 2.0
    # fade_in=0.25s=6 帧：内容首帧纯黑，逐帧线性升到第 6 帧满亮
    content = means[6:13]
    expected = 255.0 * np.arange(7) / 6.0
    expected[-1] = 255.0
    assert float(content[0]) <= 3.0
    assert np.max(np.abs(content - np.clip(expected, 0, 255))) <= 8.0

    # flowcheck 把片头 black_head/fade_in 当合法开场，不误报 A0/A1
    report = flow_check(made, plan=plan, recipe_name="high-energy")
    codes = [f["rule"] for f in report["findings"]]
    assert "A0" not in codes and "A1" not in codes, report["findings"]


def test_flowcheck_fade_in_covering_first_seam_no_false_jump(env, tmp_path):
    """第一段整段落在 fade_in 窗口内：接缝处声压仍低，不应误报 A1 跳变。"""
    ws, vid = env["ws"], env["vid"]
    plan = {
        "video": vid,
        "black_head": 0.5,
        "fade_in": 0.5,
        "segments": [
            {"start_t": 0.0, "end_t": 0.75, "reason": "short"},
            {"start_t": 0.25, "end_t": 1.25, "reason": "normal"},
        ],
    }
    out = tmp_path / "short_head.mp4"
    made = render_plan(ws, plan, out)
    report = flow_check(made, plan=plan, recipe_name="high-energy")
    codes = [f["rule"] for f in report["findings"]]
    assert "A0" not in codes and "A1" not in codes, report["findings"]


def test_plansnap_fade_in_black_head_normalize_fingerprint_and_diff():
    base = {
        "video": "v",
        "segments": [
            {"start_t": 0.0, "end_t": 2.0, "reason": "a"},
            {"start_t": 2.0, "end_t": 4.0, "reason": "b"},
        ],
    }
    assert "fade_in" in GLOBAL_KEYS and "black_head" in GLOBAL_KEYS
    n0 = normalize_plan(base)
    assert n0["fade_in"] == 0.0 and n0["black_head"] == 0.0
    assert normalize_plan({**base, "fade_in": 0, "black_head": 0}) == n0

    with_head = {**base, "black_head": 0.5, "fade_in": 0.5}
    assert plan_fingerprint(with_head) != plan_fingerprint(base)
    delta = diff_plan(base, with_head)
    assert [c["field"] for c in delta["global"]] == ["fade_in", "black_head"]
    assert delta["modified"] == []
    assert delta["film"]["old_duration"] == 4.0
    assert delta["film"]["new_duration"] == 4.5
    assert delta["film"]["affected_range"] == {"start": 0.0, "end": 4.5}

    only_head = diff_plan(base, {**base, "black_head": 0.5})
    assert [c["field"] for c in only_head["global"]] == ["black_head"]
    assert only_head["film"]["new_duration"] == 4.5
    assert only_head["film"]["affected_range"] == {"start": 0.0, "end": 4.5}

    only_fade = diff_plan(base, {**base, "fade_in": 0.75})
    assert [c["field"] for c in only_fade["global"]] == ["fade_in"]
    assert only_fade["film"]["new_duration"] == 4.0
    assert only_fade["film"]["affected_range"] == {"start": 0.0, "end": 0.75}

    shifted = {**base, "black_head": 0.5, "segments": [dict(s) for s in base["segments"]]}
    shifted["segments"][1]["reason"] = "b2"
    d_shift = diff_plan(base, shifted)
    mod = d_shift["modified"][0]
    assert (mod["film"]["old_start"], mod["film"]["old_end"]) == (2.0, 4.0)
    assert (mod["film"]["new_start"], mod["film"]["new_end"]) == (2.5, 4.5)
    assert d_shift["film"]["new_duration"] == 4.5


def test_transparent_export_rejects_fade_in_and_black_head(env, tmp_path, monkeypatch):
    ws, vid = env["ws"], env["vid"]
    mask = tmp_path / "mask.mp4"
    ffmpeg, _ = require_ffmpeg()
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=white:s={W}x{H}:r={FPS}:d=2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "gray",
            str(mask),
        ],
        check=True,
        capture_output=True,
    )
    monkeypatch.setattr(
        "cutlens.render.find_cached_matte",
        lambda *a, **k: {
            "matte_id": "fake-matte",
            "mask_path": str(mask),
            "source_range": {"start": 0.0, "end": 2.0},
        },
    )

    def plan_of(**extra: object) -> dict:
        p = {
            "video": vid,
            "fade_out": 0,
            "segments": [
                {
                    "start_t": 0.0,
                    "end_t": 1.0,
                    "reason": "cutout",
                    "matte": {"target": "left", "background": "transparent"},
                }
            ],
        }
        p.update(extra)
        return p

    out = tmp_path / "cut.mov"
    base_rep = dry_run_plan(ws, plan_of(), out)
    assert base_rep["ok"] is True, base_rep["errors"]

    rep_fi = dry_run_plan(ws, plan_of(fade_in=0.5), out)
    assert rep_fi["ok"] is False
    assert any("fade_in" in e for e in rep_fi["errors"]), rep_fi["errors"]
    with pytest.raises(PlanError, match="fade_in"):
        render_plan(ws, plan_of(fade_in=0.5), out)

    rep_bh = dry_run_plan(ws, plan_of(black_head=0.5), out)
    assert rep_bh["ok"] is False
    assert any("black_head" in e for e in rep_bh["errors"]), rep_bh["errors"]
    with pytest.raises(PlanError, match="black_head"):
        render_plan(ws, plan_of(black_head=0.5), out)


def test_lint_validates_fade_and_black_head_bounds():
    recipe = get_recipe("high-energy")
    base = {
        "segments": [
            {"start_t": 0.0, "end_t": 2.5, "reason": "a"},
            {"start_t": 2.5, "end_t": 5.0, "reason": "b"},
            {"start_t": 5.0, "end_t": 7.5, "reason": "c"},
        ]
    }
    assert lint_plan({**base, "fade_in": 0.5, "black_head": 0.5}, recipe) == []
    assert (
        lint_plan(
            {**base, "fade_in": FADE_MAX_SEC, "black_head": BLACK_MAX_SEC}, recipe
        )
        == []
    )
    bad_cases = [
        ({"fade_in": -0.1}, "fade_in"),
        ({"fade_in": float("nan")}, "fade_in"),
        ({"fade_in": float("inf")}, "fade_in"),
        ({"fade_in": FADE_MAX_SEC + 0.5}, "fade_in"),
        ({"fade_in": "abc"}, "fade_in"),
        ({"fade_in": True}, "fade_in"),
        ({"black_head": -1}, "black_head"),
        ({"black_head": float("nan")}, "black_head"),
        ({"black_head": BLACK_MAX_SEC + 1}, "black_head"),
        ({"fade_out": -0.2}, "fade_out"),
        ({"black_tail": 9999}, "black_tail"),
    ]
    for patch, field in bad_cases:
        findings = lint_plan({**base, **patch}, recipe)
        r10 = [f for f in findings if f.rule == "R10"]
        assert r10, (patch, [f.to_dict() for f in findings])
        assert all(f.level == "error" for f in r10)
        assert any(field in f.message for f in r10), [f.message for f in r10]


def test_default_zero_head_fields_keep_legacy_behavior(env, tmp_path):
    ws, vid = env["ws"], env["vid"]
    plan = {
        "video": vid,
        "black_tail": 0.25,
        "segments": [{"start_t": 0.0, "end_t": 0.75, "reason": "a"}],
    }
    out = tmp_path / "legacy.mp4"
    rep = dry_run_plan(ws, plan, out)
    assert rep["ok"] is True, rep["errors"]
    assert rep["fade_in"] == 0.0 and rep["black_head"] == 0.0
    assert [p["type"] for p in rep["parts"]] == ["seg", "black"]
    assert rep["parts"][1]["pos"] == "tail"
    assert rep["seams_out"] == [pytest.approx(0.75, abs=1e-3)]
    made = render_plan(ws, plan, out)
    cuts = json.loads(Path(str(made) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["fade_in"] == 0.0 and cuts["black_head"] == 0.0
    assert cuts["plan"]["fade_in"] == 0.0 and cuts["plan"]["black_head"] == 0.0
    assert cuts["parts"] == rep["parts"]
    means = _decode_luma(made).mean(axis=1)
    assert float(means[0]) > 200.0, "无 fade_in 时首帧应直接是原画面"
    assert float(means[-6:].max()) <= 2.0
