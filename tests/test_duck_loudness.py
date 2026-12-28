"""M61: duck 实际压低深度校准 + --target-lufs 终混响度对齐（真实 ffmpeg e2e）。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.events import EventStore
from cutlens.render import (
    _apply_target_lufs,
    dry_run_plan,
    format_dry_run,
    normalize_target_lufs,
    render_plan,
)
from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="本机没有 ffmpeg"
)

_LUFS_RE = re.compile(r"I:\s*(-?[\d.]+)\s*LUFS")
_TP_RE = re.compile(r"True peak:.*?Peak:\s*(-?[\d.]+)\s*dBFS", re.DOTALL)


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-500:]


def _measure_ebur128(path: Path) -> tuple[float, float]:
    """独立复测（综合响度 LUFS，真峰值 dBTP），不复用被测模块解析。"""
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-vn",
            "-af",
            (
                "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                "ebur128=peak=true:framelog=quiet"
            ),
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-400:]
    lufs_m = _LUFS_RE.findall(proc.stderr)
    tp_m = _TP_RE.findall(proc.stderr)
    assert lufs_m and tp_m, proc.stderr[-400:]
    return float(lufs_m[-1]), float(tp_m[-1])


def _band_lufs(
    path: Path, freq: float, *, ss: float, t: float, width: int = 100
) -> float:
    """只保留 freq 附近窄带后测综合响度（隔离原声/配乐成分）。"""
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-ss",
            f"{ss:.3f}",
            "-t",
            f"{t:.3f}",
            "-i",
            str(path),
            "-vn",
            "-af",
            f"bandpass=f={freq:g}:width_type=h:w={width},ebur128=framelog=quiet",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    matches = _LUFS_RE.findall(proc.stderr)
    assert matches, proc.stderr[-400:]
    return float(matches[-1])


def _make_voice_video(
    path: Path, *, seconds: float = 4.0, gain_db: float = 0.0
) -> Path:
    """人声脉冲：每 2s 周期前 1s 发声、后 1s 静音（440Hz 正弦模拟说话）。"""
    ffmpeg, _ = require_ffmpeg()
    gain_lin = 10.0 ** (gain_db / 20.0)
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=green:s=320x240:d={seconds}:r=10",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}:sample_rate=44100",
            "-af",
            (
                f"volume={gain_lin:.6f}:eval=frame,"
                "volume=0:enable='gte(mod(t,2),1)'"
            ),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-t",
            f"{seconds}",
            str(path),
        ]
    )
    return path


def _make_sine_wav(
    path: Path, *, seconds: float = 4.0, freq: float = 880.0, volume: float = 1.0
) -> Path:
    ffmpeg, _ = require_ffmpeg()
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq:g}:duration={seconds}:sample_rate=44100",
            "-af",
            f"volume={volume:g}",
            "-ac",
            "2",
            "-ar",
            "44100",
            str(path),
        ]
    )
    return path


def _make_spike_bgm(path: Path, *, seconds: float = 3.0) -> Path:
    """稳定低电平 880Hz 正弦 + 1.5s 处的短促高电平脉冲（触发真峰值限幅）。"""
    ffmpeg, _ = require_ffmpeg()
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=880:duration={seconds}:sample_rate=44100",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=1200:duration=0.015:sample_rate=44100",
            "-filter_complex",
            (
                "[0:a]volume=0.8[a];[1:a]volume=8.0,adelay=1500|1500[b];"
                "[a][b]amix=inputs=2:duration=first:normalize=0"
            ),
            "-ac",
            "2",
            "-ar",
            "44100",
            str(path),
        ]
    )
    return path


def _make_click_bgm(path: Path, *, seconds: float = 3.0) -> Path:
    """稀疏点击配乐（8ms/0.5s）：峰值受限后综合响度上限很低，-3 LUFS 不可达。"""
    sr = 44100
    n = int(sr * seconds)
    x = np.zeros(n, dtype=np.float32)
    ln = int(sr * 0.008)
    j = np.arange(ln, dtype=np.float32)
    click = (
        0.9
        * np.exp(-np.linspace(0, 6, ln)).astype(np.float32)
        * np.sin(2 * np.pi * 1800 * j / sr)
    )
    t = 0.0
    while t < seconds:
        i0 = round(t * sr)
        seg = min(ln, n - i0)
        if seg > 0:
            x[i0 : i0 + seg] += click[:seg]
        t += 0.5
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes())
    return path


def _make_silent_video(path: Path, *, seconds: float = 2.0) -> Path:
    ffmpeg, _ = require_ffmpeg()
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=blue:s=320x240:d={seconds}:r=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
    )
    return path


def _plan(video_id: str, end_t: float) -> dict:
    return {
        "video": video_id,
        "intent": "duck/loudness 测试",
        "segments": [{"start_t": 0.0, "end_t": end_t, "reason": "测试段"}],
    }


def _cuts(out: Path) -> dict:
    return json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))


def _events(ws: Workspace, step: str) -> list:
    conn = ws.connect()
    try:
        events = EventStore(conn).fetch()
    finally:
        conn.close()
    return [e for e in events if e.step == step]


@pytest.mark.parametrize("voice_gain_db", [0.0, -12.0])
def test_duck_actual_depth_matches_nominal(tmp_path, voice_gain_db):
    ws = Workspace(tmp_path / "ws").ensure()
    tag = f"{voice_gain_db:+.0f}"
    src = _make_voice_video(tmp_path / f"voice_{tag}.mp4", gain_db=voice_gain_db)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_sine_wav(tmp_path / "bgm.wav", seconds=4.0, freq=880.0)
    plan = _plan(vid, 4.0)

    base_out = tmp_path / f"base_{tag}.mp4"
    render_plan(ws, plan, base_out, music_fade_in=0.0, music_fade_out=0.0)

    ref_out = tmp_path / f"noduck_{tag}.mp4"
    render_plan(
        ws,
        plan,
        ref_out,
        music=bgm,
        music_volume=0.5,
        music_duck=False,
        music_fade_in=0.0,
        music_fade_out=0.0,
    )

    duck_out = tmp_path / f"duck_{tag}.mp4"
    render_plan(
        ws,
        plan,
        duck_out,
        music=bgm,
        music_volume=0.5,
        music_duck=True,
        music_duck_db=10.0,
        music_fade_in=0.0,
        music_fade_out=0.0,
    )

    m = _cuts(duck_out)["music"]
    assert m["duck"] is True and m["duck_requested"] is True
    assert m["duck_db"] == 10.0
    assert m["duck_effective_db"] == pytest.approx(10.0, abs=1.5)

    for ss in (0.25, 2.25):
        ref_loud = _band_lufs(ref_out, 880.0, ss=ss, t=0.65)
        duck_loud = _band_lufs(duck_out, 880.0, ss=ss, t=0.65)
        depth = ref_loud - duck_loud
        assert abs(depth - 10.0) <= 1.5, (
            f"voice_gain={voice_gain_db}dB 说话段 {ss:.2f}s 实际 duck {depth:.2f}dB"
            f" ≠ 标称 10dB（ref {ref_loud} / duck {duck_loud}）"
        )

    for ss in (1.5, 3.5):
        ref_quiet = _band_lufs(ref_out, 880.0, ss=ss, t=0.45)
        duck_quiet = _band_lufs(duck_out, 880.0, ss=ss, t=0.45)
        assert abs(ref_quiet - duck_quiet) <= 0.7, (
            f"静音段 BGM 应回到原增益：{ss:.2f}s ref {ref_quiet} / duck {duck_quiet}"
        )

    base_voice = _band_lufs(base_out, 440.0, ss=0.25, t=0.65)
    duck_voice = _band_lufs(duck_out, 440.0, ss=0.25, t=0.65)
    assert abs(base_voice - duck_voice) <= 0.5, (
        f"duck 不应改动原声轨：base {base_voice} / duck {duck_voice}"
    )

    ev = _events(ws, "render.music")[-1]
    assert ev.detail["duck_db"] == 10.0
    assert ev.detail["duck_effective_db"] == pytest.approx(10.0, abs=1.5)


def test_target_lufs_replace_with_limiter_via_cli(tmp_path):
    ws_dir = tmp_path / "ws"
    ws = Workspace(ws_dir).ensure()
    src = _make_silent_video(tmp_path / "orig.mp4", seconds=3.0)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_spike_bgm(tmp_path / "bgm_spike.wav", seconds=3.0)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(_plan(vid, 3.0)), encoding="utf-8")
    out = tmp_path / "replace_lufs.mp4"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "render",
            str(plan_file),
            "-o",
            str(out),
            "-w",
            str(ws_dir),
            "--music",
            str(bgm),
            "--music-replace",
            "--music-volume",
            "1",
            "--music-duck",
            "--music-fade-in",
            "0",
            "--music-fade-out",
            "0",
            "--target-lufs",
            "-16",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)

    lufs, tp = _measure_ebur128(out)
    assert abs(lufs + 16.0) <= 1.0, f"replace 目标 -16 LUFS 实测 {lufs}"
    assert tp <= -1.0, f"真峰值应 ≤ -1.0 dBTP，实测 {tp}"

    cuts = _cuts(out)
    assert cuts["music"]["duck"] is False, "replace 模式仍跳过 duck"
    assert "music-replace" in str(cuts["music"]["duck_skipped_reason"])
    a = cuts["audio"]
    assert a["target_lufs"] == -16.0
    assert a["measured_lufs_before"] is not None
    assert a["measured_lufs_before"] < -18.0
    assert a["measured_lufs_after"] == pytest.approx(lufs, abs=0.3)
    assert a["true_peak_db"] is not None and a["true_peak_db"] <= -1.0
    assert a["true_peak_db"] == pytest.approx(tp, abs=0.3)
    assert a["limited"] is True and a["passes"] >= 2
    assert a["hit_target"] is True and a["warning"] is None
    assert a["residual_lu"] == pytest.approx(
        a["measured_lufs_after"] - a["target_lufs"], abs=0.01
    )
    assert abs(a["residual_lu"]) <= 1.0
    assert data["audio"] == a
    assert data["target_lufs"] == -16.0
    assert data["true_peak_db"] == a["true_peak_db"]

    ev = _events(ws, "render.loudness")[-1]
    assert ev.detail["target_lufs"] == -16.0
    assert ev.detail["measured_lufs_after"] == a["measured_lufs_after"]
    assert "→" in (ev.message or "")


def test_target_lufs_mix_aligns_and_records(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_voice_video(tmp_path / "orig.mp4", seconds=3.0)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_sine_wav(tmp_path / "bgm.wav", seconds=3.0, freq=880.0)
    out = tmp_path / "mix_lufs.mp4"
    render_plan(
        ws,
        _plan(vid, 3.0),
        out,
        music=bgm,
        music_volume="auto",
        target_lufs=-16,
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    lufs, tp = _measure_ebur128(out)
    assert abs(lufs + 16.0) <= 1.0, f"mix 目标 -16 LUFS 实测 {lufs}"
    assert tp <= -1.0, f"真峰值应 ≤ -1.0 dBTP，实测 {tp}"

    a = _cuts(out)["audio"]
    assert a["enabled"] is True
    assert a["target_lufs"] == -16.0
    assert a["measured_lufs_before"] is not None
    assert a["measured_lufs_after"] == pytest.approx(lufs, abs=0.3)
    assert a["true_peak_db"] == pytest.approx(tp, abs=0.3)
    assert a["skipped_reason"] is None
    assert a["hit_target"] is True and a["warning"] is None
    assert a["residual_lu"] == pytest.approx(
        a["measured_lufs_after"] - a["target_lufs"], abs=0.01
    )
    assert abs(a["residual_lu"]) <= 1.0
    ev = _events(ws, "render.loudness")[-1]
    assert ev.level == "info"
    for key in (
        "target_lufs",
        "measured_lufs_before",
        "measured_lufs_after",
        "true_peak_db",
    ):
        assert ev.detail[key] == a[key], key


def test_target_lufs_unreachable_hit_target_false_and_warns(tmp_path):
    """真峰值限幅导致目标不可达（如 -3 LUFS）时不静默：hit_target=false + warning。"""
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_silent_video(tmp_path / "orig.mp4", seconds=3.0)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_click_bgm(tmp_path / "bgm_click.wav", seconds=3.0)
    out = tmp_path / "unreachable_lufs.mp4"
    render_plan(
        ws,
        _plan(vid, 3.0),
        out,
        music=bgm,
        music_replace=True,
        music_volume=1.0,
        music_fade_in=0.0,
        music_fade_out=0.0,
        target_lufs=-3,
    )
    lufs, tp = _measure_ebur128(out)
    assert tp <= -1.0
    a = _cuts(out)["audio"]
    assert a["target_lufs"] == -3.0
    assert a["measured_lufs_after"] == pytest.approx(lufs, abs=0.3)
    assert a["measured_lufs_after"] < -4.0
    assert a["hit_target"] is False
    assert a["residual_lu"] == pytest.approx(
        a["measured_lufs_after"] + 3.0, abs=0.01
    )
    assert a["residual_lu"] < -1.0
    warn = str(a["warning"])
    assert "未达标" in warn and "真峰值" in warn
    assert a["skipped_reason"] is None

    ev = _events(ws, "render.loudness")[-1]
    assert ev.level == "warn"
    assert ev.detail["hit_target"] is False
    assert ev.detail["warning"] == a["warning"]
    assert "未达标" in (ev.message or "")


def test_target_lufs_off_by_default_and_skips_no_audio(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_voice_video(tmp_path / "orig.mp4", seconds=3.0)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_sine_wav(tmp_path / "bgm.wav", seconds=3.0, freq=880.0)
    out = tmp_path / "no_target.mp4"
    render_plan(
        ws,
        _plan(vid, 3.0),
        out,
        music=bgm,
        music_volume="auto",
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    lufs, _tp = _measure_ebur128(out)
    a = _cuts(out)["audio"]
    assert a["enabled"] is False and a["target_lufs"] is None
    assert a["measured_lufs_before"] is None
    assert a["measured_lufs_after"] is None
    assert a["true_peak_db"] is None
    assert abs(lufs + 16.0) > 2.0, "未传 --target-lufs 不应改变默认响度"
    assert _events(ws, "render.loudness") == []

    silent_src = _make_silent_video(tmp_path / "silent.mp4", seconds=2.0)
    vid2 = analyze_video(ws, silent_src, fps=1.0, embedder_name="hash")
    out2 = tmp_path / "no_audio.mp4"
    render_plan(ws, _plan(vid2, 2.0), out2, target_lufs=-16)
    a2 = _cuts(out2)["audio"]
    assert a2["target_lufs"] == -16.0
    assert a2["measured_lufs_after"] is None
    assert a2["true_peak_db"] is None
    reason = str(a2["skipped_reason"])
    assert ("no_audio" in reason) or ("silent_audio" in reason), reason
    ev = _events(ws, "render.loudness")[-1]
    assert "跳过" in (ev.message or "") and reason.split("（")[0] in (ev.message or "")

    no_stream = _apply_target_lufs(silent_src, -16.0)
    assert no_stream["measured_lufs_before"] is None
    assert no_stream["measured_lufs_after"] is None
    assert "no_audio" in str(no_stream["skipped_reason"])


def test_target_lufs_dry_run_estimate_and_cli_validation(tmp_path):
    ws_dir = tmp_path / "ws"
    ws = Workspace(ws_dir).ensure()
    src = _make_voice_video(tmp_path / "orig.mp4", seconds=3.0)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_sine_wav(tmp_path / "bgm.wav", seconds=3.0, freq=880.0)
    plan = _plan(vid, 3.0)

    rep = dry_run_plan(
        ws,
        plan,
        tmp_path / "dry.mp4",
        music=bgm,
        music_volume="auto",
        target_lufs=-16,
    )
    assert rep["ok"] is True, rep["errors"]
    a = rep["audio"]
    assert a["enabled"] is True and a["estimated"] is True
    assert a["target_lufs"] == -16.0
    assert a["measured_lufs_before"] is not None
    assert a["measured_lufs_after"] == -16.0
    assert a["true_peak_db"] is None
    assert a["hit_target"] is True and a["residual_lu"] == 0.0
    assert a["warning"] is None
    assert rep["target_lufs"] == -16.0
    text = format_dry_run(rep)
    assert "响度目标" in text and "-16" in text
    assert "受真峰值限制可能达不到目标" in text
    assert any("受真峰值限制" in n for n in rep["notes"])

    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "render",
            str(plan_file),
            "-w",
            str(ws_dir),
            "--music",
            str(bgm),
            "--music-volume",
            "auto",
            "--target-lufs",
            "-16",
            "--dry-run",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["target_lufs"] == -16.0
    assert data["audio"]["target_lufs"] == -16.0
    assert data["audio"]["measured_lufs_after"] == -16.0

    for bad in ("abc", "-100", "5"):
        res_bad = runner.invoke(
            app,
            [
                "render",
                str(plan_file),
                "-w",
                str(ws_dir),
                "--target-lufs",
                bad,
                "--dry-run",
                "--json",
            ],
        )
        assert res_bad.exit_code == 2, (bad, res_bad.output)
        err = json.loads(res_bad.stdout)
        assert err["error"]["code"] == "TARGET_LUFS_INVALID", err

    assert normalize_target_lufs(None) is None
    assert normalize_target_lufs("-16") == -16.0
