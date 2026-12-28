"""M9: --music-volume auto（LUFS 自动对齐）+ --music-duck（sidechain 动态压低）真实 ffmpeg e2e。"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.events import EventStore
from cutlens.render import (
    MUSIC_AUTO_GAP_LU,
    MUSIC_AUTO_REPLACE_LUFS,
    MusicOptionError,
    dry_run_plan,
    format_dry_run,
    measure_loudness_lufs,
    normalize_music_duck_db,
    parse_music_volume,
    render_plan,
    resolve_music_duck,
)
from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="本机没有 ffmpeg"
)

_LUFS_RE = re.compile(r"I:\s*(-?[\d.]+)\s*LUFS")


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


def _make_audio(
    path: Path, *, seconds: float = 3.0, freq: float = 880.0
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
            f"sine=frequency={freq}:duration={seconds}:sample_rate=44100",
            "-ac",
            "2",
            "-ar",
            "44100",
            str(path),
        ]
    )
    return path


def _make_video_with_audio(
    path: Path,
    *,
    seconds: float = 2.0,
    freq: float = 440.0,
    mute_from: float | None = None,
) -> Path:
    ffmpeg, _ = require_ffmpeg()
    af = (
        f"volume=0:enable='gte(t,{mute_from:.3f})'"
        if mute_from is not None
        else "volume=1"
    )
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
            f"sine=frequency={freq}:duration={seconds}:sample_rate=44100",
            "-af",
            af,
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


def _make_video_without_audio(path: Path, *, seconds: float = 2.0) -> Path:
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


def _band_lufs(
    path: Path,
    freq: float,
    *,
    ss: float = 0.15,
    t: float = 1.6,
    width: int = 120,
) -> float:
    """只保留以 freq 为中心的窄带，再测综合响度（隔离混音里的原声/配乐成分）。"""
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


def _plan(video_id: str, end_t: float = 2.0) -> dict:
    return {
        "video": video_id,
        "intent": "music auto/duck 测试",
        "segments": [{"start_t": 0.0, "end_t": end_t, "reason": "测试段"}],
    }


def _cuts_music(out: Path) -> dict:
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    return cuts["music"]


def _music_event(ws: Workspace):
    conn = ws.connect()
    try:
        events = EventStore(conn).fetch()
    finally:
        conn.close()
    ev = next(e for e in events if e.step == "render.music")
    assert ev.detail is not None
    return ev


def test_auto_overlay_aligns_bgm_about_8lu_below_original(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_video_with_audio(tmp_path / "orig.mp4", freq=440.0)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_audio(tmp_path / "bgm.wav", seconds=3.0, freq=880.0)
    out = tmp_path / "auto_mix.mp4"
    render_plan(
        ws,
        _plan(vid),
        out,
        music=bgm,
        music_volume="auto",
        music_duck=False,
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    orig_band = _band_lufs(out, 440.0)
    bgm_band = _band_lufs(out, 880.0)
    diff = orig_band - bgm_band
    assert 6.5 <= diff <= 9.5, (
        f"auto 叠加后 BGM 应比原声低约 {MUSIC_AUTO_GAP_LU:g} LU："
        f"原声 {orig_band} / BGM {bgm_band} / 差 {diff}"
    )

    m = _cuts_music(out)
    assert m["volume_mode"] == "auto"
    assert m["duck_requested"] is False and m["duck"] is False
    assert m["original_lufs"] is not None and m["music_lufs"] is not None
    expected_gain = m["original_lufs"] - MUSIC_AUTO_GAP_LU - m["music_lufs"]
    assert m["computed_gain_db"] == pytest.approx(expected_gain, abs=0.05)
    assert m["volume"] == pytest.approx(
        10 ** (float(m["computed_gain_db"]) / 20.0), rel=1e-3
    )

    ev = _music_event(ws)
    for key in ("volume_mode", "computed_gain_db", "original_lufs", "music_lufs"):
        assert ev.detail[key] == m[key]
    assert "auto→" in (ev.message or "") and "dB" in (ev.message or "")


def test_auto_replace_aligns_absolute_target_and_skips_duck(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_video_with_audio(tmp_path / "orig.mp4", freq=440.0)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_audio(tmp_path / "bgm.wav", seconds=3.0, freq=880.0)
    out = tmp_path / "auto_replace.mp4"
    render_plan(
        ws,
        _plan(vid),
        out,
        music=bgm,
        music_volume="auto",
        music_replace=True,
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    lufs = measure_loudness_lufs(out)
    assert lufs is not None
    assert abs(lufs - MUSIC_AUTO_REPLACE_LUFS) <= 1.5, (
        f"replace + auto 应把 BGM 对齐到 {MUSIC_AUTO_REPLACE_LUFS:g} LUFS：实测 {lufs}"
    )
    m = _cuts_music(out)
    assert m["volume_mode"] == "auto" and m["replace"] is True
    assert m["duck_requested"] is True, "auto 默认请求 duck"
    assert m["duck"] is False, "替换模式必须跳过 duck"
    assert "music-replace" in str(m["duck_skipped_reason"])
    assert m["computed_gain_db"] == pytest.approx(
        MUSIC_AUTO_REPLACE_LUFS - float(m["music_lufs"]), abs=0.05
    )


def test_auto_enables_duck_by_default_and_lowers_bgm_on_loud_original(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_video_with_audio(
        tmp_path / "orig_loud_then_silent.mp4", freq=440.0, mute_from=1.0
    )
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_audio(tmp_path / "bgm.wav", seconds=3.0, freq=880.0)
    out = tmp_path / "auto_duck.mp4"
    render_plan(
        ws,
        _plan(vid),
        out,
        music=bgm,
        music_volume="auto",
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    m = _cuts_music(out)
    assert m["volume_mode"] == "auto"
    assert m["duck_requested"] is True and m["duck"] is True
    assert m["duck_db"] == 8.0
    assert m["duck_threshold_db"] is not None

    loud_bgm = _band_lufs(out, 880.0, ss=0.2, t=0.6)
    quiet_bgm = _band_lufs(out, 880.0, ss=1.3, t=0.6)
    assert quiet_bgm - loud_bgm > 3.0, (
        f"duck 开启时响段 BGM 应明显低于静段：loud {loud_bgm} / quiet {quiet_bgm}"
    )
    orig_loud = _band_lufs(out, 440.0, ss=0.2, t=0.6)
    assert 5.5 <= orig_loud - quiet_bgm <= 10.5, (
        f"静段 BGM 回升后应≈原声-{MUSIC_AUTO_GAP_LU:g}LU："
        f"原声 {orig_loud} / quiet BGM {quiet_bgm}"
    )


def test_numeric_volume_default_has_no_duck_explicit_duck_on_works(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_video_with_audio(
        tmp_path / "orig_loud_then_silent.mp4", freq=440.0, mute_from=1.0
    )
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_audio(tmp_path / "bgm.wav", seconds=3.0, freq=880.0)
    plan = _plan(vid)

    off_out = tmp_path / "numeric_no_duck.mp4"
    render_plan(
        ws,
        plan,
        off_out,
        music=bgm,
        music_volume=0.5,
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    m_off = _cuts_music(off_out)
    assert m_off["volume_mode"] == "numeric"
    assert m_off["volume"] == 0.5
    assert m_off["computed_gain_db"] == pytest.approx(
        20.0 * math.log10(0.5), abs=0.02
    )
    assert m_off["original_lufs"] is None and m_off["music_lufs"] is None
    assert m_off["duck_requested"] is False and m_off["duck"] is False
    off_loud = _band_lufs(off_out, 880.0, ss=0.2, t=0.6)
    off_quiet = _band_lufs(off_out, 880.0, ss=1.3, t=0.6)
    assert abs(off_quiet - off_loud) < 1.5, "显式数值默认不 duck，BGM 电平应恒定"

    on_out = tmp_path / "numeric_duck_on.mp4"
    render_plan(
        ws,
        plan,
        on_out,
        music=bgm,
        music_volume=0.5,
        music_duck=True,
        music_duck_db=6.0,
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    m_on = _cuts_music(on_out)
    assert m_on["volume_mode"] == "numeric" and m_on["volume"] == 0.5
    assert m_on["duck_requested"] is True and m_on["duck"] is True
    assert m_on["duck_db"] == 6.0
    assert m_on["original_lufs"] is not None, "显式 duck 需实测原声以定侧链阈值"
    on_loud = _band_lufs(on_out, 880.0, ss=0.2, t=0.6)
    on_quiet = _band_lufs(on_out, 880.0, ss=1.3, t=0.6)
    assert on_quiet - on_loud > 3.0, (
        f"显式 --music-duck 应压低响段 BGM：loud {on_loud} / quiet {on_quiet}"
    )


def test_auto_no_original_audio_falls_back_absolute_and_skips_duck(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_video_without_audio(tmp_path / "no_audio.mp4")
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_audio(tmp_path / "bgm.wav", seconds=3.0, freq=880.0)
    out = tmp_path / "no_orig_auto.mp4"
    render_plan(
        ws,
        _plan(vid),
        out,
        music=bgm,
        music_volume="auto",
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    m = _cuts_music(out)
    assert m["volume_mode"] == "auto"
    assert m["original_lufs"] is None
    assert m["auto_fallback"] and "original" in str(m["auto_fallback"])
    assert m["duck_requested"] is True and m["duck"] is False
    assert "original" in str(m["duck_skipped_reason"])
    assert m["computed_gain_db"] == pytest.approx(
        MUSIC_AUTO_REPLACE_LUFS - float(m["music_lufs"]), abs=0.05
    )
    lufs = measure_loudness_lufs(out)
    assert lufs is not None
    assert abs(lufs - MUSIC_AUTO_REPLACE_LUFS) <= 1.5


def test_auto_bgm_without_audio_falls_back_without_crash(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_video_with_audio(tmp_path / "orig.mp4", freq=440.0)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_video_without_audio(tmp_path / "bgm_no_audio.mp4", seconds=3.0)
    base = tmp_path / "base.mp4"
    render_plan(ws, _plan(vid), base)
    out = tmp_path / "no_audio_bgm.mp4"
    render_plan(
        ws,
        _plan(vid),
        out,
        music=bgm,
        music_volume="auto",
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    m = _cuts_music(out)
    assert m["volume_mode"] == "auto"
    assert m["music_lufs"] is None
    assert m["computed_gain_db"] == 0.0 and m["volume"] == 1.0
    assert "music_no_audio" in str(m["auto_fallback"])
    assert m["duck"] is False and "music_no_audio" in str(m["duck_skipped_reason"])
    base_lufs = measure_loudness_lufs(base)
    out_lufs = measure_loudness_lufs(out)
    assert base_lufs is not None and out_lufs is not None
    assert out_lufs == pytest.approx(base_lufs, abs=1.0)


def test_music_option_validation_api_and_cli(tmp_path):
    runner = CliRunner()
    ws_dir = tmp_path / "ws"
    missing = tmp_path / "missing.json"

    for extra, code in (
        (["--music-volume", "abc"], "MUSIC_VOLUME_INVALID"),
        (["--music-volume=-0.5"], "MUSIC_VOLUME_INVALID"),
        (["--music-volume", "-1"], "MUSIC_VOLUME_INVALID"),
        (["--music-volume", "auto", "--music-duck-db", "31"], "MUSIC_DUCK_DB_INVALID"),
        (["--music-duck-db", "abc"], "MUSIC_DUCK_DB_INVALID"),
        (["--music-duck-db=-1"], "MUSIC_DUCK_DB_INVALID"),
        (["--music-duck-db", "-1"], "MUSIC_DUCK_DB_INVALID"),
    ):
        res = runner.invoke(
            app,
            ["render", str(missing), "-w", str(ws_dir), "--json", *extra],
        )
        assert res.exit_code == 2, (extra, res.exit_code, res.output)
        data = json.loads(res.stdout)
        assert data["ok"] is False, data
        assert data["error"]["code"] == code, data
        assert data["error"]["message"] and data["error"].get("hint")

    res_txt = runner.invoke(
        app,
        ["render", str(missing), "-w", str(ws_dir), "--music-volume", "abc"],
    )
    assert res_txt.exit_code == 2, res_txt.output
    assert "MUSIC_VOLUME_INVALID" in res_txt.output
    res_sw = runner.invoke(
        app,
        ["render", str(missing), "-w", str(ws_dir), "--music-duck", "true"],
    )
    assert res_sw.exit_code == 2, res_sw.output
    assert "纯开关" in res_sw.output

    with pytest.raises(MusicOptionError) as ei:
        parse_music_volume(-0.1)
    assert ei.value.code == "MUSIC_VOLUME_INVALID"
    with pytest.raises(MusicOptionError):
        parse_music_volume("loud")
    with pytest.raises(MusicOptionError):
        parse_music_volume(float("nan"))
    with pytest.raises(MusicOptionError):
        normalize_music_duck_db(31)
    with pytest.raises(MusicOptionError):
        normalize_music_duck_db(-1)
    assert normalize_music_duck_db("8") == 8.0
    assert parse_music_volume("auto") == "auto"
    assert parse_music_volume(None) == 0.5
    assert resolve_music_duck(None, "auto") is True
    assert resolve_music_duck(None, 0.5) is False
    assert resolve_music_duck(True, 0.5) is True
    assert resolve_music_duck(False, "auto") is False

    ws = Workspace(ws_dir)
    with pytest.raises(MusicOptionError):
        render_plan(ws, {}, tmp_path / "x.mp4", music_volume=-1)
    with pytest.raises(MusicOptionError):
        dry_run_plan(ws, {}, tmp_path / "x.mp4", music_volume="loud")
    with pytest.raises(MusicOptionError):
        dry_run_plan(ws, {}, tmp_path / "x.mp4", music_duck_db=31)


def test_dry_run_music_auto_duck_fields_and_summary(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_video_with_audio(tmp_path / "orig.mp4", freq=440.0)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_audio(tmp_path / "bgm.wav", seconds=3.0, freq=880.0)
    plan = _plan(vid)

    rep = dry_run_plan(
        ws,
        plan,
        tmp_path / "dry.mp4",
        music=bgm,
        music_volume="auto",
        music_duck=True,
        music_duck_db=6,
    )
    assert rep["ok"] is True, rep["errors"]
    assert rep["volume_mode"] == "auto"
    assert rep["computed_gain_db"] is not None
    assert rep["original_lufs"] == pytest.approx(
        measure_loudness_lufs(src), abs=0.5
    )
    assert rep["music_lufs"] == pytest.approx(
        measure_loudness_lufs(bgm, duration=float(rep["expected_duration"])),
        abs=0.5,
    )
    assert rep["music_duck"] is True and rep["music_duck_db"] == 6.0
    ma = rep["music_audio"]
    assert ma["duck_requested"] is True and ma["duck"] is True
    assert ma["duck_threshold_db"] is not None
    text = format_dry_run(rep)
    assert "配乐处理" in text and "duck 开启 6dB" in text and "音量 auto" in text

    rep_zero = dry_run_plan(
        ws,
        plan,
        tmp_path / "dry_zero.mp4",
        music=bgm,
        music_volume="auto",
        music_duck_db=0,
    )
    assert rep_zero["music_duck"] is False
    assert "duck_db_zero" in str(rep_zero["music_duck_skipped_reason"])

    rep_rep_dry = dry_run_plan(
        ws,
        plan,
        tmp_path / "dry_replace.mp4",
        music=bgm,
        music_volume="auto",
        music_replace=True,
    )
    assert rep_rep_dry["music_duck"] is False
    assert "music-replace" in str(rep_rep_dry["music_duck_skipped_reason"])
    assert rep_rep_dry["music_audio"]["computed_gain_db"] == pytest.approx(
        MUSIC_AUTO_REPLACE_LUFS - float(rep_rep_dry["music_lufs"]), abs=0.05
    )

    rep_legacy = dry_run_plan(ws, plan, tmp_path / "dry_legacy.mp4", music=bgm)
    assert rep_legacy["volume_mode"] == "numeric"
    assert rep_legacy["computed_gain_db"] == pytest.approx(
        20.0 * math.log10(0.5), abs=0.02
    )
    assert rep_legacy["music_duck"] is False
    assert rep_legacy["music_duck_requested"] is False
    assert "配乐处理" not in format_dry_run(rep_legacy)

    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(plan, ensure_ascii=False), encoding="utf-8"
    )
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "render",
            str(plan_file),
            "-o",
            str(tmp_path / "cli_dry.mp4"),
            "-w",
            str(tmp_path / "ws"),
            "--music",
            str(bgm),
            "--music-volume",
            "auto",
            "--music-duck-db",
            "6",
            "--dry-run",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["volume_mode"] == "auto"
    assert data["computed_gain_db"] is not None
    assert data["original_lufs"] is not None and data["music_lufs"] is not None
    assert data["music_duck"] is True and data["music_duck_db"] == 6.0
    assert data["music_audio"]["duck"] is True

    res_off = runner.invoke(
        app,
        [
            "render",
            str(plan_file),
            "-o",
            str(tmp_path / "cli_dry_off.mp4"),
            "-w",
            str(tmp_path / "ws"),
            "--music",
            str(bgm),
            "--music-volume",
            "auto",
            "--no-music-duck",
            "--dry-run",
            "--json",
        ],
    )
    assert res_off.exit_code == 0, res_off.output
    data_off = json.loads(res_off.stdout)
    assert data_off["music_duck"] is False
    assert data_off["music_duck_requested"] is False

    res_txt = runner.invoke(
        app,
        [
            "render",
            str(plan_file),
            "-o",
            str(tmp_path / "cli_dry_txt.mp4"),
            "-w",
            str(tmp_path / "ws"),
            "--music",
            str(bgm),
            "--music-volume",
            "auto",
            "--dry-run",
        ],
    )
    assert res_txt.exit_code == 0, res_txt.output
    assert "配乐处理" in res_txt.output and "音量 auto" in res_txt.output


def test_cli_render_json_auto_duck_fields(tmp_path):
    ws_dir = tmp_path / "ws"
    ws = Workspace(ws_dir).ensure()
    src = _make_video_with_audio(
        tmp_path / "orig_loud_then_silent.mp4", freq=440.0, mute_from=1.0
    )
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    bgm = _make_audio(tmp_path / "bgm.wav", seconds=3.0, freq=880.0)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(_plan(vid), ensure_ascii=False), encoding="utf-8"
    )
    out = tmp_path / "cli_auto.mp4"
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
            "--music-volume",
            "auto",
            "--music-fade-in",
            "0",
            "--music-fade-out",
            "0",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    for key in ("volume_mode", "computed_gain_db", "original_lufs", "music_lufs"):
        assert key in data, key
    assert data["volume_mode"] == "auto"
    assert data["computed_gain_db"] is not None
    assert data["original_lufs"] is not None and data["music_lufs"] is not None
    m_json = data["music"]
    assert m_json["volume_mode"] == "auto"
    assert m_json["duck"] is True and m_json["duck_db"] == 8.0

    cuts = _cuts_music(out)
    for key in ("volume_mode", "computed_gain_db", "original_lufs", "music_lufs"):
        assert cuts[key] == data[key], key
    assert cuts["duck"] is True
    ev = _music_event(ws)
    for key in ("volume_mode", "computed_gain_db", "original_lufs", "music_lufs"):
        assert ev.detail[key] == cuts[key], key

    out_txt = tmp_path / "cli_auto_txt.mp4"
    res_txt = runner.invoke(
        app,
        [
            "render",
            str(plan_file),
            "-o",
            str(out_txt),
            "-w",
            str(ws_dir),
            "--music",
            str(bgm),
            "--music-volume",
            "auto",
            "--music-fade-in",
            "0",
            "--music-fade-out",
            "0",
        ],
    )
    assert res_txt.exit_code == 0, res_txt.output
    assert "音量 auto→" in res_txt.output and "duck 8dB" in res_txt.output
