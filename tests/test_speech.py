"""本地语音活动检测（speech）：合成 ffmpeg 音频夹具 + 段边界/合并裁剪/阈值/错误契约。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from cutlens.cli import app
from cutlens.speech import (
    SpeechError,
    analyze_speech,
    detect_speech,
    format_speech_md,
)
from cutlens.workspace import Workspace, make_video_id

runner = CliRunner()


def _ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    return ffmpeg


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-600:]


def _concat_wav(
    out: Path,
    parts: list[tuple[str, float, float]],
    *,
    sr: int = 16000,
) -> Path:
    """按 (类型, 时长秒, 音量/幅度) 拼一段 wav：tone=220Hz 正弦 / nul=静音 / noise=白噪声。"""
    ffmpeg = _ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    graph: list[str] = []
    labels: list[str] = []
    for i, (kind, dur, vol) in enumerate(parts):
        if kind == "nul":
            cmd += [
                "-f",
                "lavfi",
                "-t",
                f"{dur}",
                "-i",
                "anullsrc=r=16000:cl=mono",
            ]
            graph.append(f"[{i}:a]anull[s{i}]")
        elif kind == "noise":
            cmd += [
                "-f",
                "lavfi",
                "-t",
                f"{dur}",
                "-i",
                f"anoisesrc=color=white:amplitude={vol}:sample_rate=16000",
            ]
            graph.append(f"[{i}:a]anull[s{i}]")
        else:
            cmd += [
                "-f",
                "lavfi",
                "-t",
                f"{dur}",
                "-i",
                "sine=frequency=220:sample_rate=16000",
            ]
            graph.append(f"[{i}:a]volume={vol}[s{i}]")
        labels.append(f"[s{i}]")
    graph.append(
        f"{''.join(labels)}concat=n={len(parts)}:v=0:a=1[out]"
    )
    cmd += [
        "-filter_complex",
        ";".join(graph),
        "-map",
        "[out]",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-c:a",
        "pcm_s16le",
        str(out),
    ]
    _run(cmd)
    return out


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _json_out(res, exit_code: int = 0) -> dict:
    assert res.exit_code == exit_code, res.output
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"应只输出一行 JSON：{res.stdout!r}"
    return json.loads(lines[0])


def _assert_tiles(payload: dict) -> None:
    """speech/silence 段必须按时间交替无重叠、覆盖全时长。"""
    segs = sorted(
        payload["speech_segments"] + payload["silence_segments"],
        key=lambda s: (s["start_t"], s["end_t"]),
    )
    cursor = 0.0
    for seg in segs:
        assert seg["start_t"] == pytest.approx(cursor, abs=1e-6)
        assert seg["duration"] == pytest.approx(seg["end_t"] - seg["start_t"], abs=1e-6)
        cursor = seg["end_t"]
    assert cursor == pytest.approx(payload["duration"], abs=1e-6)
    assert payload["total_speech_s"] + payload["total_silence_s"] == pytest.approx(
        payload["duration"], abs=1e-6
    )


@pytest.fixture(scope="module")
def bursts_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """0.5 静音 · 1.0 语音样音 · 0.5 静音 · 1.0 语音样音 · 0.5 静音（共 3.5s）。"""
    d = tmp_path_factory.mktemp("speech_bursts")
    return _concat_wav(
        d / "bursts.wav",
        [("nul", 0.5, 1.0), ("tone", 1.0, 2.0), ("nul", 0.5, 1.0),
         ("tone", 1.0, 2.0), ("nul", 0.5, 1.0)],
    )


@pytest.fixture(scope="module")
def mixed_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """0.3 静音 · 0.6 强音 · 0.4 静音 · 0.6 弱音 · 0.3 静音（共 2.2s）。"""
    d = tmp_path_factory.mktemp("speech_mixed")
    return _concat_wav(
        d / "mixed.wav",
        [("nul", 0.3, 1.0), ("tone", 0.6, 3.0), ("nul", 0.4, 1.0),
         ("tone", 0.6, 0.2), ("nul", 0.3, 1.0)],
    )


@pytest.fixture(scope="module")
def gaps_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """0.4 静 · 0.5 音 · 0.1 短隙 · 0.5 音 · 1.0 静 · 0.08 短促音 · 0.4 静（共 2.98s）。"""
    d = tmp_path_factory.mktemp("speech_gaps")
    return _concat_wav(
        d / "gaps.wav",
        [("nul", 0.4, 1.0), ("tone", 0.5, 2.0), ("nul", 0.1, 1.0),
         ("tone", 0.5, 2.0), ("nul", 1.0, 1.0), ("tone", 0.08, 2.0),
         ("nul", 0.4, 1.0)],
    )


@pytest.fixture(scope="module")
def silent_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("speech_silent")
    return _concat_wav(d / "silent.wav", [("nul", 2.0, 1.0)])


@pytest.fixture(scope="module")
def near_silent_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("speech_near_silent")
    return _concat_wav(d / "near_silent.wav", [("tone", 2.0, 0.0005)])


@pytest.fixture(scope="module")
def sparse_burst_room_tone_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """长房间底噪（~-65 dBFS 白噪）+ 0.3s 响亮语音样音（<2% 帧，p98 仍是底噪）。"""
    d = tmp_path_factory.mktemp("speech_sparse_room")
    return _concat_wav(
        d / "sparse_room.wav",
        [("noise", 10.0, 0.001), ("tone", 0.3, 1.0), ("noise", 10.0, 0.001)],
    )


@pytest.fixture(scope="module")
def sparse_burst_digital_silence_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """30s 数字静音 + 0.4s 响亮语音样音（稀疏醒目标；p98 仍是 -120 dBFS）。"""
    d = tmp_path_factory.mktemp("speech_sparse_digital")
    return _concat_wav(
        d / "sparse_digital.wav",
        [("nul", 15.0, 1.0), ("tone", 0.4, 1.0), ("nul", 15.0, 1.0)],
    )


@pytest.fixture(scope="module")
def quiet_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """整体偏轻的连续语音样信号（约 -35 dBFS，绝对阈值 -28 会被自适应下调后检出）。"""
    d = tmp_path_factory.mktemp("speech_quiet")
    return _concat_wav(d / "quiet.wav", [("tone", 2.0, 0.2)])


@pytest.fixture(scope="module")
def clipped_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("speech_clipped")
    return _concat_wav(d / "clipped.wav", [("tone", 1.0, 20.0)])


@pytest.fixture(scope="module")
def no_audio_mp4(tmp_path_factory: pytest.TempPathFactory) -> Path:
    ffmpeg = _ffmpeg()
    d = tmp_path_factory.mktemp("speech_noaudio")
    out = d / "no_audio.mp4"
    _run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-t", "1.0", "-i", "color=c=blue:s=160x120:r=5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out),
        ]
    )
    return out


@pytest.fixture(scope="module")
def speech_video_mp4(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """带 AAC 音轨的短视频：0.4 静 · 0.8 音 · 0.4 静（共 1.6s）。"""
    ffmpeg = _ffmpeg()
    d = tmp_path_factory.mktemp("speech_video")
    wav = _concat_wav(
        d / "voice.wav",
        [("nul", 0.4, 1.0), ("tone", 0.8, 2.0), ("nul", 0.4, 1.0)],
    )
    out = d / "speech_clip.mp4"
    _run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-t", "1.6", "-i", "color=c=green:s=160x120:r=5",
            "-i", str(wav),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "1", "-ar", "16000", "-shortest", str(out),
        ]
    )
    return out


# ── 核心算法：段边界 / 全时长覆盖 / 参数 ────────────────────────────────


def test_bursts_boundaries_and_totals(tmp_path: Path, bursts_wav: Path) -> None:
    ws = Workspace(tmp_path / "ws").ensure()
    r = analyze_speech(ws, str(bursts_wav))
    assert r["schema_version"] == 1 and r["ok"] is True
    assert r["video_id"] == make_video_id(bursts_wav.resolve())
    assert r["duration"] == pytest.approx(3.5, abs=0.02)
    speech = r["speech_segments"]
    assert len(speech) == 2
    assert speech[0]["start_t"] == pytest.approx(0.5, abs=0.04)
    assert speech[0]["end_t"] == pytest.approx(1.5, abs=0.04)
    assert speech[1]["start_t"] == pytest.approx(2.0, abs=0.04)
    assert speech[1]["end_t"] == pytest.approx(3.0, abs=0.04)
    for s in speech:
        assert set(s) == {"start_t", "end_t", "duration"}
        assert s["duration"] == pytest.approx(s["end_t"] - s["start_t"], abs=0.002)
    sil = r["silence_segments"]
    assert len(sil) == 3
    assert sil[0]["start_t"] == 0.0
    assert sil[0]["end_t"] == pytest.approx(0.5, abs=0.04)
    assert sil[-1]["end_t"] == r["duration"]
    assert r["total_speech_s"] == pytest.approx(2.0, abs=0.08)
    assert r["total_silence_s"] == pytest.approx(1.5, abs=0.08)
    _assert_tiles(r)

    params = r["params"]
    assert params["window"] == 0.02
    assert params["min_speech"] == 0.2
    assert params["min_silence"] == 0.3
    assert params["threshold_db"] == -28.0
    assert params["sr"] == 16000
    assert params["silent_audio"] is False
    assert isinstance(params["effective_threshold_db"], float)
    assert isinstance(params["reference_db"], float)

    audio = r["audio"]
    assert audio["available"] is True
    assert set(audio) == {"available", "rms_dbfs", "peak_dbfs"}
    assert -25.0 < audio["rms_dbfs"] < -10.0
    assert -20.0 < audio["peak_dbfs"] < 0.0


def test_window_and_sr_options(tmp_path: Path, bursts_wav: Path) -> None:
    ws = Workspace(tmp_path / "ws").ensure()
    r = analyze_speech(ws, str(bursts_wav), window=0.05, sr=8000)
    assert r["params"]["window"] == 0.05
    assert r["params"]["sr"] == 8000
    speech = r["speech_segments"]
    assert len(speech) == 2
    assert speech[0]["start_t"] == pytest.approx(0.5, abs=0.06)
    assert speech[0]["end_t"] == pytest.approx(1.5, abs=0.06)
    assert speech[1]["start_t"] == pytest.approx(2.0, abs=0.06)
    _assert_tiles(r)


def test_min_silence_and_min_speech_filtering(tmp_path: Path, gaps_wav: Path) -> None:
    ws = Workspace(tmp_path / "ws").ensure()
    # 默认：0.1s 短隙被并入，0.08s 短促音被丢弃
    base = analyze_speech(ws, str(gaps_wav))
    assert len(base["speech_segments"]) == 1
    assert base["speech_segments"][0]["start_t"] == pytest.approx(0.4, abs=0.03)
    assert base["speech_segments"][0]["end_t"] == pytest.approx(1.5, abs=0.03)
    _assert_tiles(base)

    # 放宽 min-silence：0.1s 间隙保留为静音 → 两段语音
    split = analyze_speech(ws, str(gaps_wav), min_silence=0.05)
    segs = split["speech_segments"]
    assert len(segs) == 2
    assert segs[0]["end_t"] == pytest.approx(0.9, abs=0.03)
    assert segs[1]["start_t"] == pytest.approx(1.0, abs=0.03)
    assert segs[1]["end_t"] == pytest.approx(1.5, abs=0.03)
    # 中间 0.1s 间隙在静音段里
    assert any(
        s["start_t"] == pytest.approx(0.9, abs=0.03)
        and s["end_t"] == pytest.approx(1.0, abs=0.03)
        for s in split["silence_segments"]
    )
    _assert_tiles(split)

    # 放宽 min-speech：0.08s 短促音也保留
    keep_blip = analyze_speech(ws, str(gaps_wav), min_speech=0.05)
    segs2 = keep_blip["speech_segments"]
    assert len(segs2) == 2
    assert segs2[1]["start_t"] == pytest.approx(2.5, abs=0.03)
    assert segs2[1]["end_t"] == pytest.approx(2.58, abs=0.03)
    _assert_tiles(keep_blip)


def test_threshold_option_selects_burst_level(tmp_path: Path, mixed_wav: Path) -> None:
    ws = Workspace(tmp_path / "ws").ensure()
    default = analyze_speech(ws, str(mixed_wav))
    assert len(default["speech_segments"]) == 1, "默认阈值只抓强音"
    assert default["speech_segments"][0]["start_t"] == pytest.approx(0.3, abs=0.03)
    assert default["speech_segments"][0]["end_t"] == pytest.approx(0.9, abs=0.03)

    low = analyze_speech(ws, str(mixed_wav), threshold_db=-40.0)
    assert len(low["speech_segments"]) == 2, "降低阈值后弱音也被检出"
    assert low["speech_segments"][1]["start_t"] == pytest.approx(1.3, abs=0.03)
    assert low["speech_segments"][1]["end_t"] == pytest.approx(1.9, abs=0.03)
    assert low["params"]["threshold_db"] == -40.0
    assert low["params"]["effective_threshold_db"] == -40.0

    high = analyze_speech(ws, str(mixed_wav), threshold_db=-5.0)
    assert high["speech_segments"] == []
    assert high["total_speech_s"] == 0.0
    assert high["silence_segments"] == [
        {"start_t": 0.0, "end_t": high["duration"], "duration": high["duration"]}
    ]
    assert "NO_SPEECH" in high["warnings"]


def test_adaptive_threshold_detects_quiet_audio(tmp_path: Path, quiet_wav: Path) -> None:
    ws = Workspace(tmp_path / "ws").ensure()
    r = analyze_speech(ws, str(quiet_wav))
    assert len(r["speech_segments"]) == 1
    s = r["speech_segments"][0]
    assert s["start_t"] == 0.0
    assert s["end_t"] == pytest.approx(2.0, abs=0.03)
    p = r["params"]
    assert p["reference_db"] < -30.0
    assert p["adaptive_shift_db"] > 0.0
    assert p["effective_threshold_db"] < p["threshold_db"], "整体偏轻时阈值应下调"
    assert r["audio"]["rms_dbfs"] < -30.0


def test_silent_and_near_silent_audio(tmp_path: Path, silent_wav: Path, near_silent_wav: Path) -> None:
    ws = Workspace(tmp_path / "ws").ensure()
    for path in (silent_wav, near_silent_wav):
        r = analyze_speech(ws, str(path))
        assert r["ok"] is True
        assert r["speech_segments"] == []
        assert r["total_speech_s"] == 0.0
        assert r["total_silence_s"] == pytest.approx(r["duration"], abs=1e-6)
        assert r["silence_segments"] == [
            {"start_t": 0.0, "end_t": r["duration"], "duration": r["duration"]}
        ]
        assert "SILENT_AUDIO" in r["warnings"]
        assert r["params"]["silent_audio"] is True
        assert r["audio"]["available"] is True
        assert r["audio"]["rms_dbfs"] <= -50.0
        _assert_tiles(r)


def test_sparse_loud_speech_not_marked_silent_room_tone(
    tmp_path: Path, sparse_burst_room_tone_wav: Path
) -> None:
    ws = Workspace(tmp_path / "ws").ensure()
    r = analyze_speech(ws, str(sparse_burst_room_tone_wav))
    assert r["params"]["silent_audio"] is False, "最响帧高于静音门，不能因 p98 低判静音"
    assert r["params"]["sparse_audio"] is True
    assert "SILENT_AUDIO" not in r["warnings"]
    assert r["params"]["peak_frame_db"] > r["params"]["silence_floor_db"]
    assert r["params"]["reference_db"] > r["params"]["noise_floor_db"]
    speech = r["speech_segments"]
    assert len(speech) == 1, f"应只检出短促响亮段：{speech}"
    assert speech[0]["start_t"] == pytest.approx(10.0, abs=0.04)
    assert speech[0]["end_t"] == pytest.approx(10.3, abs=0.04)
    assert r["total_speech_s"] == pytest.approx(0.3, abs=0.08)
    assert r["total_silence_s"] == pytest.approx(r["duration"] - r["total_speech_s"], abs=0.002)
    _assert_tiles(r)


def test_sparse_loud_speech_not_marked_silent_digital_silence(
    tmp_path: Path, sparse_burst_digital_silence_wav: Path
) -> None:
    ws = Workspace(tmp_path / "ws").ensure()
    r = analyze_speech(ws, str(sparse_burst_digital_silence_wav))
    assert r["params"]["silent_audio"] is False
    assert r["params"]["sparse_audio"] is True
    assert "SILENT_AUDIO" not in r["warnings"]
    speech = r["speech_segments"]
    assert len(speech) == 1, f"数字静音里的短促响亮段应检出：{speech}"
    assert speech[0]["start_t"] == pytest.approx(15.0, abs=0.04)
    assert speech[0]["end_t"] == pytest.approx(15.4, abs=0.04)
    assert r["total_speech_s"] == pytest.approx(0.4, abs=0.08)
    _assert_tiles(r)


def test_sparse_loud_burst_in_numpy_silence() -> None:
    sr = 16000
    tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(sr // 2) / sr)
    pcm = np.concatenate(
        [
            np.zeros(sr * 20, dtype=np.float32),
            tone.astype(np.float32),
            np.zeros(sr * 10, dtype=np.float32),
        ]
    )
    r = detect_speech(pcm, sr)
    assert r["params"]["silent_audio"] is False
    assert r["params"]["sparse_audio"] is True
    assert len(r["speech_segments"]) == 1
    assert r["speech_segments"][0]["start_t"] == pytest.approx(20.0, abs=0.04)
    assert r["speech_segments"][0]["end_t"] == pytest.approx(20.5, abs=0.04)
    _assert_tiles(r)

    # 全数字静音仍是 SILENT_AUDIO + 全静音
    silent = detect_speech(np.zeros(sr * 5, dtype=np.float32), sr)
    assert silent["params"]["silent_audio"] is True
    assert silent["speech_segments"] == []
    assert "SILENT_AUDIO" in silent["warnings"]


def test_clipped_loud_audio(tmp_path: Path, clipped_wav: Path) -> None:
    ws = Workspace(tmp_path / "ws").ensure()
    r = analyze_speech(ws, str(clipped_wav))
    assert len(r["speech_segments"]) == 1
    assert r["speech_segments"][0]["start_t"] == 0.0
    assert r["speech_segments"][0]["end_t"] == pytest.approx(1.0, abs=0.03)
    assert r["audio"]["peak_dbfs"] >= -0.1
    assert "CLIPPED_AUDIO" in r["warnings"]
    _assert_tiles(r)


def test_detect_speech_numpy_edges() -> None:
    zeros = detect_speech(np.zeros(16000, dtype=np.float32), 16000)
    assert zeros["duration"] == 1.0
    assert zeros["speech_segments"] == []
    assert zeros["silence_segments"] == [
        {"start_t": 0.0, "end_t": 1.0, "duration": 1.0}
    ]
    assert "SILENT_AUDIO" in zeros["warnings"]

    # 末尾不足一窗的样本不丢失、不越界
    sr = 16000
    t = np.arange(sr) / sr
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    pcm = np.concatenate([tone[: sr // 4], np.zeros(sr // 2, dtype=np.float32), tone[: sr // 4]])
    pcm = np.concatenate([pcm, np.full(7, 0.001, dtype=np.float32)])  # 7 个采样尾巴
    r = detect_speech(pcm, sr, window=0.02, min_speech=0.1, min_silence=0.2)
    assert r["duration"] == round(pcm.size / sr, 3)
    assert r["params"]["frame_count"] == int(np.ceil(pcm.size / (sr * 0.02)))
    for seg in r["speech_segments"] + r["silence_segments"]:
        assert seg["end_t"] <= r["duration"] + 1e-9
    assert len(r["speech_segments"]) == 2
    _assert_tiles(r)


def test_detect_speech_empty_and_validate() -> None:
    with pytest.raises(SpeechError) as ei:
        detect_speech(np.zeros(0, dtype=np.float32), 16000)
    assert ei.value.code == "SPEECH_NO_AUDIO" and ei.value.exit_code == 1

    bad_cases: list[dict[str, Any]] = [
        {"window": 0.0},
        {"window": -0.02},
        {"window": 0.00001, "sr": 16000},
        {"min_speech": -0.1},
        {"min_silence": -0.1},
        {"sr": 0},
        {"sr": 100},
        {"threshold_db": 1.0},
        {"threshold_db": -200.0},
        {"window": float("nan")},
    ]
    for kw in bad_cases:
        with pytest.raises(SpeechError) as err:
            analyze_speech(Workspace(Path("unused-ws")), "missing.mp4", **kw)
        assert err.value.code == "SPEECH_ARGS"
        assert err.value.exit_code == 2
        assert err.value.hint
        assert err.value.message


def test_format_speech_md_compact(bursts_wav: Path, tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws").ensure()
    r = analyze_speech(ws, str(bursts_wav))
    text = format_speech_md(r)
    assert "语音活动" in text and "语音段" in text and "静音段" in text
    assert "0.500s ~ 1.500s" in text
    assert "本地 DSP" in text and "零 token" in text

    limited = format_speech_md(r, limit=1)
    assert "仅显示前 1 条" in limited and len(limited) < len(text)

    silent_text = format_speech_md(
        {
            "video": "x.wav",
            "duration": 1.0,
            "speech_segments": [],
            "silence_segments": [{"start_t": 0.0, "end_t": 1.0, "duration": 1.0}],
            "total_speech_s": 0.0,
            "total_silence_s": 1.0,
            "params": {"threshold_db": -28.0, "effective_threshold_db": -28.0},
            "audio": {"available": True, "rms_dbfs": -120.0, "peak_dbfs": None},
            "warnings": ["SILENT_AUDIO"],
        }
    )
    assert "未检测到语音活动" in silent_text and "SILENT_AUDIO" in silent_text


# ── CLI 契约：JSON / fields / 文本 / 错误 ───────────────────────────────


def test_cli_json_and_text(tmp_path: Path, bursts_wav: Path) -> None:
    ws = tmp_path / "ws"
    data = _json_out(_invoke(["speech", bursts_wav, "-w", ws, "--json"]))
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["video_id"] and data["video"]
    assert len(data["speech_segments"]) == 2
    assert len(data["silence_segments"]) == 3
    assert data["params"]["window"] == 0.02
    assert data["audio"]["available"] is True
    _assert_tiles(data)

    res = _invoke(["speech", bursts_wav, "-w", ws])
    assert res.exit_code == 0, res.output
    assert "语音活动" in res.output
    assert "语音段" in res.output and "静音段" in res.output
    assert "0.500s ~ 1.500s" in res.output
    assert "2.000s ~ 3.000s" in res.output


def test_cli_options_threshold_window(tmp_path: Path, mixed_wav: Path) -> None:
    ws = tmp_path / "ws"
    base = _json_out(_invoke(["speech", mixed_wav, "-w", ws, "--json"]))
    assert len(base["speech_segments"]) == 1

    low = _json_out(
        _invoke(["speech", mixed_wav, "-w", ws, "--threshold-db", "-40", "--json"])
    )
    assert len(low["speech_segments"]) == 2
    assert low["params"]["threshold_db"] == -40.0

    high = _json_out(
        _invoke(["speech", mixed_wav, "-w", ws, "--threshold-db", "-5", "--json"])
    )
    assert high["speech_segments"] == []

    tuned = _json_out(
        _invoke(
            [
                "speech", mixed_wav, "-w", ws,
                "--window", "0.05", "--sr", "8000",
                "--min-speech", "0.1", "--min-silence", "0.2", "--json",
            ]
        )
    )
    assert tuned["params"]["window"] == 0.05
    assert tuned["params"]["sr"] == 8000
    assert tuned["params"]["min_speech"] == 0.1
    assert tuned["params"]["min_silence"] == 0.2
    assert len(tuned["speech_segments"]) == 1


def test_cli_fields_projection_and_error(tmp_path: Path, bursts_wav: Path) -> None:
    ws = tmp_path / "ws"
    data = _json_out(
        _invoke(
            [
                "speech", bursts_wav, "-w", ws, "--json",
                "--fields", "video_id,speech_segments.start_t,speech_segments.end_t,audio",
            ]
        )
    )
    assert set(data) == {
        "schema_version", "ok", "video_id", "speech_segments", "audio",
    }
    assert set(data["audio"]) == {"available", "rms_dbfs", "peak_dbfs"}
    assert data["speech_segments"] == [
        {"start_t": 0.5, "end_t": 1.5},
        {"start_t": 2.0, "end_t": 3.0},
    ]

    bad = _invoke(
        ["speech", bursts_wav, "-w", ws, "--json", "--fields", "no_such_field"]
    )
    assert bad.exit_code == 2
    err = json.loads(bad.stdout)
    assert err["ok"] is False and err["error"]["code"] == "FIELDS_INVALID"

    # 纯文本忽略 --fields
    res = _invoke(["speech", bursts_wav, "-w", ws, "--fields", "no_such_field"])
    assert res.exit_code == 0, res.output
    assert "语音活动" in res.output


def test_cli_video_id_resolution(tmp_path: Path, speech_video_mp4: Path) -> None:
    ws = tmp_path / "ws"
    analyzed = _json_out(_invoke(["analyze", speech_video_mp4, "-w", ws, "--json"]))
    vid = analyzed["video_id"]

    by_id = _json_out(_invoke(["speech", vid, "-w", ws, "--json"]))
    assert by_id["ok"] is True and by_id["video_id"] == vid
    assert by_id["duration"] == pytest.approx(1.6, abs=0.15)
    assert len(by_id["speech_segments"]) == 1
    seg = by_id["speech_segments"][0]
    assert seg["start_t"] == pytest.approx(0.4, abs=0.1)
    assert seg["end_t"] == pytest.approx(1.2, abs=0.1)
    _assert_tiles(by_id)

    by_path = _json_out(_invoke(["speech", speech_video_mp4, "-w", ws, "--json"]))
    assert by_path["video_id"] == vid
    assert by_path["speech_segments"] == by_id["speech_segments"]


def test_cli_silent_audio(tmp_path: Path, silent_wav: Path) -> None:
    ws = tmp_path / "ws"
    data = _json_out(_invoke(["speech", silent_wav, "-w", ws, "--json"]))
    assert data["ok"] is True
    assert data["speech_segments"] == []
    assert data["total_speech_s"] == 0.0
    assert data["silence_segments"] == [
        {"start_t": 0.0, "end_t": 2.0, "duration": 2.0}
    ]
    assert "SILENT_AUDIO" in data["warnings"]
    assert data["params"]["silent_audio"] is True

    res = _invoke(["speech", silent_wav, "-w", ws])
    assert res.exit_code == 0, res.output
    assert "未检测到语音活动" in res.output and "SILENT_AUDIO" in res.output


def test_cli_no_audio_and_failed(tmp_path: Path, no_audio_mp4: Path) -> None:
    ws = tmp_path / "ws"
    res = _invoke(["speech", no_audio_mp4, "-w", ws, "--json"])
    assert res.exit_code == 1
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["schema_version"] == 1
    assert data["error"]["code"] == "SPEECH_NO_AUDIO"
    assert data["error"]["hint"] and "音轨" in data["error"]["hint"]

    txt = _invoke(["speech", no_audio_mp4, "-w", ws])
    assert txt.exit_code == 1
    assert "语音活动分析失败" in txt.output and "提示" in txt.output

    broken = tmp_path / "broken.mp4"
    broken.write_text("not a media file", encoding="utf-8")
    res_bad = _invoke(["speech", broken, "-w", ws, "--json"])
    assert res_bad.exit_code == 1
    err = json.loads(res_bad.stdout)
    assert err["ok"] is False and err["error"]["code"] == "SPEECH_FAILED"
    assert err["error"]["hint"]
    txt_bad = _invoke(["speech", broken, "-w", ws])
    assert txt_bad.exit_code == 1
    assert "语音活动分析失败" in txt_bad.output


def test_cli_not_found(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    missing = tmp_path / "missing.mp4"
    for target in (str(missing), "deadbeefcafe"):
        res = _invoke(["speech", target, "-w", ws, "--json"])
        assert res.exit_code == 1
        data = json.loads(res.stdout)
        assert data["ok"] is False
        assert data["error"]["code"] == "SPEECH_NOT_FOUND"
        assert data["error"]["hint"]
        txt = _invoke(["speech", target, "-w", ws])
        assert txt.exit_code == 1
        assert "语音活动分析失败" in txt.output and "提示" in txt.output


def test_cli_bad_args_exit_2(tmp_path: Path, bursts_wav: Path) -> None:
    ws = tmp_path / "ws"
    bad_args = [
        ["--window", "0"],
        ["--window", "-0.02"],
        ["--min-speech", "-0.1"],
        ["--min-silence", "-0.1"],
        ["--sr", "0"],
        ["--sr", "100"],
        ["--threshold-db", "5"],
        ["--threshold-db", "-150"],
    ]
    for extra in bad_args:
        res = _invoke(["speech", bursts_wav, "-w", ws, "--json", *extra])
        assert res.exit_code == 2, f"{extra}: {res.output}"
        data = json.loads(res.stdout)
        assert data["ok"] is False
        assert data["error"]["code"] == "SPEECH_ARGS"
        assert data["error"]["hint"], f"{extra} 应有中文提示"
        txt = _invoke(["speech", bursts_wav, "-w", ws, *extra])
        assert txt.exit_code == 2, f"{extra}: {txt.output}"
        assert "语音活动分析失败" in txt.output and "提示" in txt.output
