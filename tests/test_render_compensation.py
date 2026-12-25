"""帧补偿与真实剪点（T24）：帧数规划 / 编码实测 / cuts v3 / dry-run 同源 / 拍点误差。"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.assets import import_assets
from cutlens.cli import app
from cutlens.render import (
    _build_cut_timeline,
    _build_parts,
    _plan_frame_schedule,
    _probe_frames,
    dry_run_plan,
    render_plan,
)
from cutlens.video import probe_video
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


def _make_video(path: Path, pattern: str, dur: float, rate: str) -> Path:
    ffmpeg = _ffmpeg()
    filt = (
        f"{pattern}:s=320x180:r={rate}:d={dur}"
        if pattern.startswith("color")
        else f"{pattern}=s=320x180:r={rate}:d={dur}"
    )
    _run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", filt,
            "-f", "lavfi", "-i", f"sine=frequency=330:duration={dur}:sample_rate=44100",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2", "-ar", "44100", "-shortest", str(path),
        ]
    )
    return path


def _make_click_wav(path: Path, bpm: float = 120.0, dur: float = 12.0, sr: int = 44100) -> Path:
    n = int(sr * dur)
    x = np.zeros(n, dtype=np.float32)
    ln = int(sr * 0.008)
    j = np.arange(ln, dtype=np.float32)
    click = 0.9 * np.exp(-np.linspace(0, 6, ln)).astype(np.float32) * np.sin(2 * np.pi * 1800 * j / sr)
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


def _make_noise_wav(path: Path, dur: float = 8.0, sr: int = 44100) -> Path:
    rng = np.random.default_rng(5)
    n = int(sr * dur)
    data = (np.clip(rng.normal(0.0, 0.05, n), -1.0, 1.0) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data)
    return path


# ── 纯函数：帧数规划 ────────────────────────────────────────────────


def test_frame_schedule_independent_rounding() -> None:
    durs = [0.75, 0.75, 0.4, 1.5, 0.05, 0.4]
    fps = 29.868
    frames = _plan_frame_schedule(durs, fps, False)
    assert frames == [max(1, round(d * fps)) for d in durs]
    assert frames == [22, 22, 12, 45, 1, 12]
    # 逐段独立取整：请求 1.5s 的第二刀累计为 44 帧，而正确应是 round(1.5*fps)=45 帧 → 漂移 1 帧
    assert sum(frames[:2]) == 44 != round(1.5 * fps)


def test_frame_schedule_compensated_is_cumulative() -> None:
    fps = 29.868
    durs = [0.75, 0.75, 0.4, 1.5, 0.05, 0.4]
    frames = _plan_frame_schedule(durs, fps, True)
    cum = 0.0
    acc = 0
    for d, fr in zip(durs, frames, strict=True):
        cum += d
        acc += fr
        # 每个剪点实际落点 = round(累计请求*fps)/fps
        assert acc == max(acc - fr + 1, round(cum * fps))
        assert abs(acc / fps - cum) <= 0.5 / fps + 1e-9
        assert fr >= 1
    assert sum(frames) == round(sum(durs) * fps) == 115
    # 独立取整的累计漂移在尾部可达 1 帧，补偿后不累积
    indep = _plan_frame_schedule(durs, fps, False)
    drift_indep = max(
        abs(sum(indep[: i + 1]) / fps - sum(durs[: i + 1])) for i in range(len(durs))
    )
    drift_comp = max(
        abs(sum(frames[: i + 1]) / fps - sum(durs[: i + 1])) for i in range(len(durs))
    )
    assert drift_comp <= 0.5 / fps + 1e-9
    assert drift_comp < drift_indep


def test_frame_schedule_23_976_and_short_segment() -> None:
    fps = 23.976
    durs = [0.7, 0.7, 0.7, 0.001]
    frames = _plan_frame_schedule(durs, fps, True)
    assert frames[0] == 17  # round(0.7*23.976)=16.78→17
    assert frames[-1] == 1  # 超短段也至少 1 帧
    acc = 0
    cum = 0.0
    for d, fr in zip(durs, frames, strict=True):
        acc += fr
        cum += d
        if d > 0.01:
            assert acc == round(cum * fps)


def test_build_parts_fields_and_timeline() -> None:
    fps = 29.868
    requested = [("seg", 0.75), ("transition", 0.75), ("seg", 0.4), ("seg", 1.5), ("seg", 0.05), ("black", 0.4)]
    parts = _build_parts(requested, fps, True)
    assert [p["frames"] for p in parts] == [22, 23, 12, 45, 1, 12]
    for p in parts:
        assert p["actual_dur"] == p["dur"]
        assert p["requested_dur"] in (0.75, 0.4, 1.5, 0.05)
        assert abs(p["delta_ms"] - (p["actual_dur"] - p["requested_dur"]) * 1000) < 0.11
        # 单段时长误差上限 1 帧（起点与终点各自取整）；接缝累计偏差 ≤ 半帧在时间轴断言
        assert abs(p["delta_ms"]) <= 1000.0 / fps + 0.11
    beats = {"beats_t": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]}
    tl = _build_cut_timeline(
        requested, parts, fps, music_grid=beats, music_offset=0.0, compensate=True
    )
    assert tl["seams_out"] == [0.737, 1.507, 1.908, 3.415, 3.449]
    assert tl["seams_planned"] == [0.75, 1.5, 1.9, 3.4, 3.45]
    assert len(tl["cuts"]) == 5
    c2 = tl["cuts"][1]
    assert c2["after_type"] == "transition" and c2["segment"] == 1
    assert c2["requested_t"] == 1.5 and c2["actual_t"] == 1.507
    assert c2["nearest_beat_t"] == 1.5 and c2["beat_err_ms"] == 6.6
    assert tl["cuts_fixed"] == 4
    assert tl["cut_stats"]["cuts"] == 5
    assert tl["cut_stats"]["max_abs_delta_ms"] == 15.0
    assert tl["cut_stats"]["max_abs_beat_err_ms"] is not None
    # 关闭补偿：cuts_fixed 归零；无配乐：拍点误差为 None
    tl_off = _build_cut_timeline(requested, parts, fps, compensate=False)
    assert tl_off["cuts_fixed"] == 0
    assert all(c["nearest_beat_t"] is None and c["beat_err_ms"] is None for c in tl_off["cuts"])


# ── 端到端：多源混剪 + 转场 + 黑尾 + BGM 卡点 ────────────────────────


@pytest.fixture(scope="module")
def cost_probe(tmp_path_factory: pytest.TempPathFactory) -> dict:
    d = tmp_path_factory.mktemp("cost_probe")
    a = _make_video(d / "a_29868.mp4", "testsrc2", 6.0, "29.868")
    b = _make_video(d / "b_23976.mp4", "smptebars", 5.0, "24000/1001")
    t = _make_video(d / "trans.mp4", "color=c=red", 1.2, "30")
    bgm = _make_click_wav(d / "bgm120.wav", 120.0, 12.0)
    ws = Workspace(d / "ws").ensure()
    va = analyze_video(ws, a, fps=1.0, embedder_name="hash")
    vb = analyze_video(ws, b, fps=1.0, embedder_name="hash")
    trans_id = import_assets(ws, t, kind="transition")[0].id
    plan = {
        "video": va,
        "intent": "帧补偿端到端",
        "fade_out": 0.0,
        "black_tail": 0.4,
        "segments": [
            {"video": va, "start_t": 0.0, "end_t": 0.75, "reason": "s1", "transition_after": trans_id},
            {"video": va, "start_t": 0.75, "end_t": 1.15, "reason": "s2"},
            {"video": vb, "start_t": 0.20, "end_t": 1.70, "reason": "s3"},
            {"video": va, "start_t": 2.00, "end_t": 2.05, "reason": "超短"},
        ],
    }
    return {"dir": d, "ws": ws, "a": a, "b": b, "bgm": bgm, "plan": plan}


def test_render_compensation_dry_run_and_cuts(cost_probe: dict) -> None:
    ws: Workspace = cost_probe["ws"]
    bgm: Path = cost_probe["bgm"]
    plan = cost_probe["plan"]
    out = cost_probe["dir"] / "film.mp4"

    assert _probe_frames(cost_probe["a"]) == 179
    rep = dry_run_plan(ws, plan, out, music=bgm, snap_beats=True)
    assert rep["ok"] is True, rep["errors"]
    assert rep["fps"] == pytest.approx(29.868, abs=0.001)
    assert rep["fps_compensate"] is True
    assert rep["expected_duration"] == pytest.approx(3.85, abs=0.001)

    render_plan(
        ws, plan, out,
        music=bgm, snap_beats=True, music_fade_in=0.0, music_fade_out=0.0,
    )
    cuts_file = Path(str(out) + ".cuts.json")
    cuts = json.loads(cuts_file.read_text(encoding="utf-8"))
    assert cuts["schema_version"] == 3
    assert cuts["fps"] == pytest.approx(29.868, abs=0.001)
    assert cuts["fps_compensate"] is True
    # dry-run 与 cuts.json 同源
    for key in (
        "parts", "seams_out", "seams_planned", "cuts", "cuts_fixed",
        "cut_stats", "snaps", "beats_film", "music_offset", "music_grid",
    ):
        assert cuts[key] == rep[key], key

    # parts：seg/transition/seg/seg/seg/black，帧数累积对齐且超短段=1帧
    assert [p["type"] for p in cuts["parts"]] == [
        "seg", "transition", "seg", "seg", "seg", "black"
    ]
    assert [p["frames"] for p in cuts["parts"]] == [22, 23, 12, 45, 1, 12]
    assert cuts["seams_out"] == [0.737, 1.507, 1.908, 3.415, 3.449]
    assert cuts["seams_planned"] == [0.75, 1.5, 1.9, 3.4, 3.45]
    assert cuts["cuts_fixed"] == 4
    assert cuts["cut_stats"]["max_abs_delta_ms"] == 15.0
    assert cuts["cut_stats"]["mean_abs_delta_ms"] == 9.0

    # 实测帧数：ffprobe 逐个 part 校验，全部与计划一致；成片总帧数 = Σ计划帧数
    assert cuts["frame_mismatches"] == 0
    assert len(cuts["frame_check"]) == 6
    for i, fc in enumerate(cuts["frame_check"]):
        assert fc["status"] == "ok", fc
        assert fc["planned"] == cuts["parts"][i]["frames"]
        assert fc["actual"] == fc["planned"], "每段编码帧数应精确等于计划"
    film_frames = _probe_frames(out)
    assert film_frames == sum(p["frames"] for p in cuts["parts"]) == 115
    info = probe_video(out)
    assert info.fps == pytest.approx(29.868, abs=0.01)
    assert abs(info.duration - 3.85) < 0.06

    # 逐刀：请求→实剪偏差 ≤ 半帧；拍点误差基于实际剪点（配乐 120BPM 高置信网格）
    half_frame_ms = 1000.0 / 29.868 / 2
    assert len(cuts["cuts"]) == 5
    for i, c in enumerate(cuts["cuts"]):
        assert c["index"] == i + 1
        assert c["requested_t"] == cuts["seams_planned"][i]
        assert c["actual_t"] == cuts["seams_out"][i]
        assert abs(c["delta_ms"]) <= half_frame_ms + 0.11
        assert c["nearest_beat_t"] is not None
        expected_err = (c["actual_t"] - c["nearest_beat_t"]) * 1000.0
        assert abs(c["beat_err_ms"] - expected_err) <= 1.0
    assert cuts["cuts"][1]["comp_fixed"] is True
    assert cuts["cuts"][0]["comp_fixed"] is False
    assert cuts["cut_stats"]["max_abs_beat_err_ms"] == max(
        abs(c["beat_err_ms"]) for c in cuts["cuts"]
    )
    mg = cuts["music_grid"]
    assert mg["bpm"] == pytest.approx(120.0, abs=1.0)
    assert mg["bpm_conf"] == "high" and mg["beat_source"] == "grid"
    assert mg["grid_trusted"] is True and len(mg["beats_t"]) >= 23


def test_dry_run_default_off_for_explicit_fps(cost_probe: dict) -> None:
    ws: Workspace = cost_probe["ws"]
    plan = cost_probe["plan"]
    out = cost_probe["dir"] / "explicit.mp4"
    always = dry_run_plan(ws, plan, out, out_fps=24.0)
    assert always["fps"] == 24.0
    assert always["fps_compensate"] is False
    assert always["cuts_fixed"] == 0
    for p in always["parts"]:
        assert p["frames"] == max(1, round(p["requested_dur"] * 24.0))
    off = dry_run_plan(ws, plan, out, out_fps=24.0, fps_compensate=False)
    assert off["parts"] == always["parts"]
    assert all(p["frames"] == max(1, round(p["requested_dur"] * 24.0)) for p in always["parts"])
    # 显式 fps 也可手动开补偿：29.868 显式帧率原本默认关，--fps-compensate 对应 True
    on = dry_run_plan(ws, plan, out, out_fps=29.868, fps_compensate=True)
    assert on["fps_compensate"] is True
    assert on["cuts_fixed"] == 4
    for c in on["cuts"]:
        assert abs(c["delta_ms"]) <= 1000.0 / 29.868 / 2 + 0.11
    # 未显式给 fps（auto）默认补偿开
    auto = dry_run_plan(ws, plan, out)
    assert auto["fps_compensate"] is True


def test_low_confidence_music_falls_back_without_pretending(cost_probe: dict) -> None:
    ws: Workspace = cost_probe["ws"]
    plan = cost_probe["plan"]
    noise = _make_noise_wav(cost_probe["dir"] / "noise.wav", 8.0)
    rep = dry_run_plan(ws, plan, cost_probe["dir"] / "noise_out.mp4", music=noise)
    assert rep["ok"] is True, rep["errors"]
    mg = rep["music_grid"]
    assert mg["bpm_conf"] == "low"
    assert mg["beat_source"] == "energy_peaks"
    assert mg["grid_trusted"] is False
    assert "LOW_BPM_CONFIDENCE" in mg["warnings"]
    # 未开 snap-beats：不产生 beats_film/snaps，但 cuts 仍记录能量拍最近点（来源诚实标注）
    assert rep["beats_film"] == [] and rep["snaps"] == []
    from cutlens.beats import compute_beats_from_file

    energy_beats = compute_beats_from_file(str(noise))["beats_t"]
    assert mg["beats_t"] == energy_beats
    for c in rep["cuts"]:
        if energy_beats:
            assert c["nearest_beat_t"] is not None


def test_23_976_primary_auto_compensation(tmp_path: Path) -> None:
    src = _make_video(tmp_path / "film23976.mp4", "testsrc2", 3.0, "24000/1001")
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    plan = {
        "video": vid,
        "black_tail": 0.2,
        "segments": [
            {"start_t": 0.0, "end_t": 0.7, "reason": "a"},
            {"start_t": 0.7, "end_t": 1.4, "reason": "b"},
            {"start_t": 1.4, "end_t": 2.1, "reason": "c"},
        ],
    }
    out = tmp_path / "film.mp4"
    rep = dry_run_plan(ws, plan, out)
    assert rep["ok"] is True, rep["errors"]
    assert rep["fps"] == pytest.approx(23.976, abs=0.001)
    assert rep["fps_compensate"] is True
    frames = [p["frames"] for p in rep["parts"]]
    # round(0.7*23.976)=17；累计 round(1.4*fps)=34 → 17；round(2.1*fps)=50 → 16；黑尾 round(2.3*fps)=55 → 5
    assert frames == [17, 17, 16, 5]
    render_plan(ws, plan, out)
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["schema_version"] == 3 and cuts["fps_compensate"] is True
    assert cuts["parts"] == rep["parts"]
    assert cuts["cuts"] == rep["cuts"]
    assert cuts["frame_mismatches"] == 0
    assert [fc["actual"] for fc in cuts["frame_check"]] == frames
    assert _probe_frames(out) == sum(frames) == 55
    # 23.976 下累计对齐：第 2 刀实际落点 = 34 帧，请求 1.4s
    assert cuts["cuts"][1]["actual_t"] == round(34 / 23.976, 3)
    assert abs(cuts["cuts"][1]["delta_ms"]) <= 1000.0 / 23.976 / 2 + 0.11


def test_cli_fps_compensate_flags(cost_probe: dict) -> None:
    ws_dir = str(cost_probe["ws"].root)
    plan_file = cost_probe["dir"] / "plan_cli.json"
    plan_file.write_text(json.dumps(cost_probe["plan"]), encoding="utf-8")
    out = cost_probe["dir"] / "cli_dry.mp4"
    res = runner.invoke(
        app,
        ["render", str(plan_file), "-o", str(out), "-w", ws_dir, "--dry-run", "--json", "--no-fps-compensate"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["fps_compensate"] is False and data["cuts_fixed"] == 0
    res_on = runner.invoke(
        app,
        ["render", str(plan_file), "-o", str(out), "-w", ws_dir, "--dry-run", "--json", "--fps-compensate"],
    )
    assert res_on.exit_code == 0, res_on.output
    data_on = json.loads(res_on.output)
    assert data_on["fps_compensate"] is True
    assert data_on["cuts_fixed"] == 4
    # 纯开关不接受值
    res_bad = runner.invoke(
        app,
        ["render", str(plan_file), "-o", str(out), "-w", ws_dir, "--dry-run", "--fps-compensate", "true"],
    )
    assert res_bad.exit_code != 0
    assert "纯开关" in res_bad.output
