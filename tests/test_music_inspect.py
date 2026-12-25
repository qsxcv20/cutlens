"""music inspect：BPM/拍格/置信度/能量段落/响度（本地 DSP）+ CLI 契约。"""

from __future__ import annotations

import itertools
import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cutlens.assets import import_assets
from cutlens.cli import app
from cutlens.music import (
    MusicInspectError,
    format_music_report,
    inspect_music_file,
)
from cutlens.workspace import Workspace

runner = CliRunner()


def _write_int16(path: Path, x: np.ndarray, sr: int = 44100) -> None:
    data = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data)


def _click_track(
    path: Path, bpm: float, *, dur: float = 20.0, sr: int = 44100, offset: float = 0.0
) -> Path:
    n = int(sr * dur)
    x = np.zeros(n, dtype=np.float32)
    period = 60.0 / bpm
    ln = int(sr * 0.008)
    j = np.arange(ln, dtype=np.float32)
    click = (
        0.9 * np.exp(-np.linspace(0.0, 6.0, ln)).astype(np.float32) * np.sin(2 * np.pi * 1800 * j / sr)
    )
    t = offset
    while t < dur:
        i0 = round(t * sr)
        seg = min(ln, n - i0)
        if seg > 0:
            x[i0 : i0 + seg] += click[:seg]
        t += period
    _write_int16(path, x, sr)
    return path


def _section_tone(path: Path, dur: float = 15.0, sr: int = 44100) -> Path:
    """0–4s 强 / 4–8s 中 / 8–15s 弱 的白噪声：能量台阶清晰、无周期 onset（→ 低置信回退）。

    不用纯正弦：短窗能量纹波会被当成周期 onset，给出假的高置信 BPM。
    """
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    amp = np.where(t < 4.0, 0.5, np.where(t < 8.0, 0.12, 0.02))
    rng = np.random.default_rng(3)
    _write_int16(path, (rng.normal(0.0, 1.0, n) * amp).astype(np.float32), sr)
    return path


@pytest.fixture(scope="module")
def click120(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("music120")
    return _click_track(d / "click120.wav", 120.0, dur=20.0)


def test_click_120_bpm_grid(click120: Path) -> None:
    r = inspect_music_file(str(click120))
    assert r["schema_version"] == 1 and r["ok"] is True
    assert r["name"] == "click120.wav"
    assert r["duration"] == pytest.approx(20.0, abs=0.05)
    assert r["bpm_conf"] == "high"
    assert r["beat_source"] == "grid" and r["grid_trusted"] is True
    assert r["bpm"] == pytest.approx(120.0, abs=0.6)
    assert r["grid_t"] == pytest.approx(0.5, abs=0.01)
    assert r["bar_t"] == pytest.approx(2.0, abs=0.03)
    assert r["bpm_conf_score"] >= 0.6
    assert r["beat_count"] >= 38
    # 首拍与真实拍点（0.5s 整数倍）对齐 ±40ms
    near = min(r["first_beat_t"], r["grid_t"] - r["first_beat_t"])
    assert near <= 0.04
    gaps = np.diff(r["beats_t"])
    assert np.all(np.abs(gaps - 0.5) <= 0.01)
    assert "LOW_BPM_CONFIDENCE" not in r["warnings"]


@pytest.mark.parametrize(("bpm", "tol"), [(80.0, 1.0), (180.0, 1.5)])
def test_other_tempos(tmp_path: Path, bpm: float, tol: float) -> None:
    p = _click_track(tmp_path / f"click{int(bpm)}.wav", bpm, dur=10.0)
    r = inspect_music_file(str(p))
    assert r["bpm_conf"] == "high", r
    assert r["beat_source"] == "grid"
    assert r["bpm"] == pytest.approx(bpm, abs=tol)
    assert r["grid_t"] == pytest.approx(60.0 / bpm, abs=0.01)
    gaps = np.diff(r["beats_t"])
    assert np.all(np.abs(gaps - 60.0 / bpm) <= 0.012)


def test_energy_sections_and_loudness(tmp_path: Path) -> None:
    p = _section_tone(tmp_path / "sections.wav")
    r = inspect_music_file(str(p))
    secs = r["energy_sections"]
    levels = [s["level"] for s in secs]
    assert "high" in levels and "mid" in levels and "low" in levels
    assert secs[0]["start"] == 0.0
    assert secs[-1]["end"] == pytest.approx(15.0, abs=0.6)
    for a, b in itertools.pairwise(secs):
        assert b["start"] >= a["end"] - 1e-6
    high_db = max(s["mean_dbfs"] for s in secs if s["level"] == "high")
    mid_db = max(s["mean_dbfs"] for s in secs if s["level"] == "mid")
    low_db = min(s["mean_dbfs"] for s in secs if s["level"] == "low")
    assert high_db > mid_db > low_db
    ld = r["loudness"]
    assert ld["crest_db"] == pytest.approx(ld["peak_dbfs"] - ld["rms_dbfs"], abs=0.11)
    assert ld["rms_dbfs"] < 0.0 and ld["peak_dbfs"] > ld["rms_dbfs"]
    # 噪声无周期 onset：低置信、回退能量拍并告警，不冒充网格拍
    assert r["bpm_conf"] == "low"
    assert r["beat_source"] == "energy_peaks"
    assert r["grid_trusted"] is False
    assert "LOW_BPM_CONFIDENCE" in r["warnings"]
    # 低置信时拍点必须来自能量峰（与 beats 模块同一份算法），而不是 BPM 网格
    from cutlens.beats import compute_beats_from_file

    assert r["beats_t"] == compute_beats_from_file(str(p))["beats_t"]
    assert r["beat_count"] == len(r["beats_t"])


def test_silent_audio_is_flagged(tmp_path: Path) -> None:
    p = tmp_path / "silent.wav"
    _write_int16(p, np.zeros(44100 * 3, dtype=np.float32))
    r = inspect_music_file(str(p))
    assert r["ok"] is True
    assert r["bpm"] is None and r["bpm_conf"] == "none"
    assert r["beats_t"] == [] and r["beat_source"] == "energy_peaks"
    assert "SILENT_AUDIO" in r["warnings"]
    assert r["loudness"]["rms_dbfs"] == -120.0


def test_short_audio_warns(tmp_path: Path) -> None:
    p = _click_track(tmp_path / "short.wav", 120.0, dur=0.5)
    r = inspect_music_file(str(p))
    assert r["ok"] is True
    assert "SHORT_AUDIO" in r["warnings"]
    assert r["bpm_conf"] == "low"
    assert r["beat_source"] == "energy_peaks"


def test_format_report_is_compact(click120: Path) -> None:
    r = inspect_music_file(str(click120))
    text = format_music_report(r)
    assert "BPM" in text and "能量段" in text
    assert "显示 16/" in text  # 默认只列前 16 个拍点，控制上下文
    assert text.count("s、") + text.count("s\n") < 40
    full = format_music_report(r, max_beats=None)
    assert "显示 40/" in full or "显示 39/" in full


def test_cli_json_and_text(click120: Path) -> None:
    res = runner.invoke(app, ["music", "inspect", str(click120), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["ok"] is True
    assert data["beat_source"] == "grid"
    assert data["bpm_conf"] == "high"
    assert isinstance(data["beats_t"], list) and len(data["beats_t"]) >= 38

    res_txt = runner.invoke(app, ["music", "inspect", str(click120)])
    assert res_txt.exit_code == 0, res_txt.output
    assert "BPM" in res_txt.output and "能量段" in res_txt.output
    assert "显示 16/" in res_txt.output
    res_all = runner.invoke(app, ["music", "inspect", str(click120), "--all"])
    assert res_all.exit_code == 0
    assert "显示 16/" not in res_all.output
    assert len(res_all.output) > len(res_txt.output)


def test_cli_missing_and_corrupt(tmp_path: Path) -> None:
    missing = tmp_path / "nope.mp3"
    res = runner.invoke(app, ["music", "inspect", str(missing), "--json"])
    assert res.exit_code == 1
    err = json.loads(res.output)
    assert err["ok"] is False and err["schema_version"] == 1
    assert err["error"]["code"] == "SOURCE_NOT_FOUND"
    assert err["error"]["hint"]

    res_txt = runner.invoke(app, ["music", "inspect", str(missing)])
    assert res_txt.exit_code == 1
    assert "音乐分析失败" in res_txt.output and "提示" in res_txt.output

    bad = tmp_path / "broken.mp3"
    bad.write_text("not an audio file", encoding="utf-8")
    res_bad = runner.invoke(app, ["music", "inspect", str(bad), "--json"])
    assert res_bad.exit_code == 1
    err_bad = json.loads(res_bad.output)
    assert err_bad["ok"] is False
    assert err_bad["error"]["code"] in ("DECODE_FAILED", "NO_AUDIO_STREAM")


def test_asset_id_resolution(tmp_path: Path, click120: Path) -> None:
    ws = Workspace(tmp_path / "ws").ensure()
    assets = import_assets(ws, click120, kind="music")
    assert assets
    res = runner.invoke(
        app, ["music", "inspect", assets[0].id, "-w", str(tmp_path / "ws"), "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["ok"] is True and data["bpm_conf"] == "high"

    res_unknown = runner.invoke(
        app, ["music", "inspect", "deadbeefcafe", "-w", str(tmp_path / "ws"), "--json"]
    )
    assert res_unknown.exit_code == 1
    assert json.loads(res_unknown.output)["error"]["code"] == "SOURCE_NOT_FOUND"


def test_video_without_audio_stream(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    vid = tmp_path / "video_only.mp4"
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=1:r=10",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid),
        ],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert proc.returncode == 0, proc.stderr[-300:]
    with pytest.raises(MusicInspectError) as ei:
        inspect_music_file(str(vid))
    assert ei.value.code == "NO_AUDIO_STREAM"
    assert ei.value.to_dict()["code"] == "NO_AUDIO_STREAM"
