"""qc --expected-edl 音频核对：逐段同步/内容、静音态、新窗口、黑场尾音与跳过降级。"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.qc import analyze_qc, load_edl
from cutlens.render import render_plan
from cutlens.workspace import Workspace

_FFMPEG = shutil.which("ffmpeg")
if not _FFMPEG:
    pytest.skip("本机没有 ffmpeg", allow_module_level=True)
FFMPEG: str = _FFMPEG
SR = 44100
FPS = 25
runner = CliRunner()


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    assert proc.returncode == 0, proc.stderr[-800:]


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _signal(seed: int, dur: float = 3.0) -> np.ndarray:
    n = round(dur * SR)
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    x = rng.normal(0.0, 0.08, n)
    x *= 0.65 + 0.35 * np.sin(2.0 * np.pi * (1.1 + seed * 0.17) * t + seed)
    return x


def _slice(x: np.ndarray, start: float, dur: float) -> np.ndarray:
    a = round(start * SR)
    return x[a : a + round(dur * SR)].copy()


def _delay(x: np.ndarray, delay_sec: float, dur: float) -> np.ndarray:
    n = round(dur * SR)
    d = round(delay_sec * SR)
    out = np.zeros(n)
    if d < n:
        src = _slice(x, 0.0, dur)
        out[d:] = src[: n - d]
    return out


def _silence(dur: float) -> np.ndarray:
    return np.zeros(round(dur * SR))


def _write_wav(path: Path, x: np.ndarray) -> Path:
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return path


def _make_source(path: Path, color: str, wav: Path, dur: float = 3.0) -> Path:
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
            f"color=c={color}:s=160x90:r={FPS}:d={dur}",
            "-i",
            str(wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "pcm_s16le",
            "-shortest",
            str(path),
        ]
    )
    return path


def _make_film(path: Path, clips: list[tuple[str, float]], audio: np.ndarray) -> Path:
    wav = path.with_suffix(".wav")
    _write_wav(wav, audio)
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y"]
    for color, dur in clips:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=160x90:r={FPS}:d={dur}",
        ]
    cmd += ["-i", str(wav)]
    labels = "".join(f"[{i}:v]" for i in range(len(clips)))
    cmd += [
        "-filter_complex",
        f"{labels}concat=n={len(clips)}:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        f"{len(clips)}:a",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-shortest",
        str(path),
    ]
    _run(cmd)
    return path


def _write_edl(
    path: Path,
    parts: list[dict],
    *,
    duration: float,
    plan: dict | None = None,
    cuts: list[dict] | None = None,
    music: dict | None = None,
) -> Path:
    data = {
        "schema_version": 3,
        "duration": duration,
        "fps": float(FPS),
        "parts": parts,
        "cuts": cuts or [],
        "plan": plan or {"segments": []},
        "music": music,
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _bgm_signal(seed: int = 77, dur: float = 3.0, rms: float = 0.25) -> np.ndarray:
    x = _signal(seed, dur)
    return x * (rms / float(np.sqrt(np.mean(x * x))))


def _quiet_noise(dur: float, dbfs: float = -45.0, seed: int = 123) -> np.ndarray:
    x = np.random.default_rng(seed).normal(0.0, 1.0, round(dur * SR))
    return x * (10.0 ** (dbfs / 20.0) / float(np.sqrt(np.mean(x * x))))


def _pink_noise(dur: float, dbfs: float = -18.0, seed: int = 321) -> np.ndarray:
    x = np.random.default_rng(seed).normal(0.0, 1.0, round(dur * SR))
    kernel = np.ones(12) / 12.0
    y = np.convolve(x, kernel, mode="same")
    return y * (10.0 ** (dbfs / 20.0) / float(np.sqrt(np.mean(y * y))))


def _seg_part(
    dur: float, video_id: str, src_in: float, src_out: float
) -> dict:
    return {
        "type": "seg",
        "dur": dur,
        "requested_dur": dur,
        "actual_dur": dur,
        "frames": round(dur * FPS),
        "video_id": video_id,
        "src_in": src_in,
        "src_out": src_out,
    }


def _black_part(dur: float, pos: str) -> dict:
    return {
        "type": "black",
        "dur": dur,
        "requested_dur": dur,
        "actual_dur": dur,
        "frames": round(dur * FPS),
        "pos": pos,
    }


@pytest.fixture(scope="module")
def audio_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("qc_audio_check")
    ws = Workspace(root / "ws").ensure()
    signals = [_signal(seed) for seed in (11, 22, 33)]
    ids: list[str] = []
    for i, (sig, color) in enumerate(zip(signals, ("red", "lime", "blue"), strict=True)):
        wav = _write_wav(root / f"s{i}.wav", sig)
        src = _make_source(root / f"s{i}.mkv", color, wav)
        ids.append(analyze_video(ws, src, fps=1.0, embedder_name="hash"))
    return SimpleNamespace(root=root, ws=ws, ids=ids, signals=signals)


def _aligned_parts(audio_env) -> tuple[list[dict], dict]:
    ids = audio_env.ids
    parts = [
        _seg_part(1.2, ids[0], 0.0, 1.2),
        _seg_part(1.2, ids[1], 0.0, 1.2),
    ]
    plan = {
        "video": ids[0],
        "segments": [
            {"video": ids[0], "start_t": 0.0, "end_t": 1.2},
            {"video": ids[1], "start_t": 0.0, "end_t": 1.2},
        ],
    }
    return parts, plan


@pytest.fixture(scope="module")
def aligned_case(audio_env):
    parts, plan = _aligned_parts(audio_env)
    s0, s1 = audio_env.signals[0], audio_env.signals[1]
    audio = np.concatenate([_slice(s0, 0.0, 1.2), _slice(s1, 0.0, 1.2)])
    film = _make_film(
        audio_env.root / "aligned.mp4", [("red", 1.2), ("lime", 1.2)], audio
    )
    edl = _write_edl(
        audio_env.root / "aligned.cuts.json",
        parts,
        duration=2.4,
        plan=plan,
        cuts=[
            {
                "index": 1,
                "after_part": 0,
                "after_type": "seg",
                "segment": 1,
                "actual_t": 1.2,
            }
        ],
    )
    return SimpleNamespace(film=film, edl=edl, parts=parts, plan=plan)


@pytest.fixture(scope="module")
def lag_case(audio_env):
    parts, plan = _aligned_parts(audio_env)
    s0, s1 = audio_env.signals[0], audio_env.signals[1]
    audio = np.concatenate(
        [_slice(s0, 0.0, 1.2), _delay(_slice(s1, 0.0, 1.2), 0.1, 1.2)]
    )
    film = _make_film(
        audio_env.root / "lag100.mp4", [("red", 1.2), ("lime", 1.2)], audio
    )
    edl = _write_edl(
        audio_env.root / "lag100.cuts.json",
        parts,
        duration=2.4,
        plan=plan,
        cuts=[
            {
                "index": 1,
                "after_part": 0,
                "after_type": "seg",
                "segment": 1,
                "actual_t": 1.2,
            }
        ],
    )
    return SimpleNamespace(film=film, edl=edl)


@pytest.fixture(scope="module")
def black_tail_case(audio_env):
    ids = audio_env.ids
    s0, s1, s2 = audio_env.signals
    # 片尾黑场 0.4s 有明显音频（约 -35 dBFS），用于黑场尾音核对
    tail = _slice(s2, 0.0, 0.4) * 0.35
    audio = np.concatenate([_slice(s0, 0.0, 1.2), _slice(s1, 0.0, 1.2), tail])
    film = _make_film(
        audio_env.root / "black_tail.mp4",
        [("red", 1.2), ("lime", 1.2), ("black", 0.4)],
        audio,
    )
    parts = [
        _seg_part(1.2, ids[0], 0.0, 1.2),
        _seg_part(1.2, ids[1], 0.0, 1.2),
        _black_part(0.4, "tail"),
    ]
    plan = {
        "video": ids[0],
        "fade_out": 0.4,
        "black_tail": 0.4,
        "segments": [
            {"video": ids[0], "start_t": 0.0, "end_t": 1.2},
            {"video": ids[1], "start_t": 0.0, "end_t": 1.2},
        ],
    }
    return SimpleNamespace(film=film, parts=parts, plan=plan)


# ① 对齐 0ms → audio_check pass


def test_audio_check_aligned_pass(audio_env, aligned_case):
    res = _invoke(
        [
            "qc",
            aligned_case.film,
            "--expected-edl",
            aligned_case.edl,
            "-w",
            audio_env.ws.root,
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    ac = data["audio_check"]
    assert ac["enabled"] is True and ac["status"] == "pass"
    assert ac["tolerance_ms"] == 40.0
    assert ac["max_lag_ms"] is not None and ac["max_lag_ms"] <= 5.0
    assert [s["status"] for s in ac["segments"]] == ["ok", "ok"]
    for seg in ac["segments"]:
        assert abs(seg["lag_ms"]) <= 5.0
        assert seg["corr"] >= 0.9
        assert seg["source_origin"] == "parts"
    assert ac["mismatches"] == [] and ac["skipped"] == 0
    assert data["issues"] == []
    # 文本输出有一行紧凑摘要
    res_txt = _invoke(
        [
            "qc",
            aligned_case.film,
            "--expected-edl",
            aligned_case.edl,
            "-w",
            audio_env.ws.root,
        ]
    )
    assert res_txt.exit_code == 0, res_txt.output
    assert "音频核对 pass" in res_txt.stdout
    assert "QC 通过" in res_txt.stdout


# ② 部分 2 音频滞后 100ms → lag 超限且 lag_ms≈100


def test_audio_check_detects_100ms_lag(audio_env, lag_case):
    res = _invoke(
        [
            "qc",
            lag_case.film,
            "--expected-edl",
            lag_case.edl,
            "-w",
            audio_env.ws.root,
            "--json",
        ]
    )
    assert res.exit_code == 3, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["verdict"] == "fail"
    ac = data["audio_check"]
    assert ac["status"] == "fail"
    segs = {s["part"]: s for s in ac["segments"]}
    assert segs[0]["status"] == "ok"
    assert segs[1]["status"] == "lag"
    assert abs(segs[1]["lag_ms"] - 100.0) <= 5.0
    assert segs[1]["corr"] >= 0.8
    assert abs(ac["max_lag_ms"] - 100.0) <= 5.0
    issues = {i["code"]: i for i in data["issues"]}
    assert issues["AUDIO_LAG"]["severity"] == "error"
    assert issues["AUDIO_LAG"]["data"]["parts"] == [1]
    assert "滞后" in issues["AUDIO_LAG"]["message"]

    # --audio-lag-ms 放宽到 150ms → 容差内记 ok、通过
    res_wide = _invoke(
        [
            "qc",
            lag_case.film,
            "--expected-edl",
            lag_case.edl,
            "-w",
            audio_env.ws.root,
            "--audio-lag-ms",
            "150",
            "--json",
        ]
    )
    assert res_wide.exit_code == 0, res_wide.output
    wide = json.loads(res_wide.stdout)
    assert wide["ok"] is True and wide["verdict"] == "pass"
    assert wide["audio_check"]["tolerance_ms"] == 150.0
    assert wide["audio_check"]["status"] == "pass"
    assert [s["status"] for s in wide["audio_check"]["segments"]] == ["ok", "ok"]


# ③ 部分 2 放错源声音 → mismatch


def test_audio_check_wrong_source_mismatch(audio_env):
    s0, s2 = audio_env.signals[0], audio_env.signals[2]
    audio = np.concatenate([_slice(s0, 0.0, 1.2), _slice(s2, 0.0, 1.2)])
    film = _make_film(
        audio_env.root / "wrong_source.mp4", [("red", 1.2), ("lime", 1.2)], audio
    )
    parts, plan = _aligned_parts(audio_env)
    edl = _write_edl(
        audio_env.root / "wrong_source.cuts.json",
        parts,
        duration=2.4,
        plan=plan,
        cuts=[
            {
                "index": 1,
                "after_part": 0,
                "after_type": "seg",
                "segment": 1,
                "actual_t": 1.2,
            }
        ],
    )
    res = _invoke(
        ["qc", film, "--expected-edl", edl, "-w", audio_env.ws.root, "--json"]
    )
    assert res.exit_code == 3, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["verdict"] == "fail"
    ac = data["audio_check"]
    assert ac["status"] == "fail"
    segs = {s["part"]: s for s in ac["segments"]}
    assert segs[0]["status"] == "ok"
    assert segs[1]["status"] == "mismatch"
    assert segs[1]["corr"] < 0.45
    assert segs[1]["windows_checked"] >= 2
    assert ac["mismatch_corr_threshold"] == 0.45
    assert ac["mismatches"] and ac["mismatches"][0]["part"] == 1
    issues = {i["code"]: i for i in data["issues"]}
    assert "AUDIO_MISMATCH" in issues
    assert issues["AUDIO_MISMATCH"]["severity"] == "error"
    assert issues["AUDIO_MISMATCH"]["data"]["parts"] == [1]


# ④ 静音窗不误报


def test_audio_check_silent_window_not_false_positive(audio_env):
    s0 = audio_env.signals[0]
    audio = np.concatenate([_slice(s0, 0.0, 1.2), _silence(1.2)])
    film = _make_film(
        audio_env.root / "silent_part2.mp4", [("red", 1.2), ("lime", 1.2)], audio
    )
    parts, plan = _aligned_parts(audio_env)
    edl = _write_edl(
        audio_env.root / "silent_part2.cuts.json",
        parts,
        duration=2.4,
        plan=plan,
        cuts=[
            {
                "index": 1,
                "after_part": 0,
                "after_type": "seg",
                "segment": 1,
                "actual_t": 1.2,
            }
        ],
    )
    res = _invoke(
        ["qc", film, "--expected-edl", edl, "-w", audio_env.ws.root, "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    ac = data["audio_check"]
    assert ac["status"] == "pass"
    segs = {s["part"]: s for s in ac["segments"]}
    assert segs[0]["status"] == "ok"
    assert segs[1]["status"] == "skipped" and segs[1]["reason"] == "render_silent"
    assert ac["skipped"] == 1
    assert ac["skipped_reasons"] == {"render_silent": 1}
    codes = {i["code"] for i in data["issues"]}
    assert "AUDIO_MISMATCH" not in codes and "AUDIO_LAG" not in codes
    # 全片静音时整体 skipped 且原因写清，不影响 verdict
    film_all_silent = _make_film(
        audio_env.root / "silent_all.mp4",
        [("red", 1.2), ("lime", 1.2)],
        np.concatenate([_silence(1.2), _silence(1.2)]),
    )
    res2 = _invoke(
        [
            "qc",
            film_all_silent,
            "--expected-edl",
            edl,
            "-w",
            audio_env.ws.root,
            "--json",
        ]
    )
    assert res2.exit_code == 0, res2.output
    d2 = json.loads(res2.stdout)
    # 全静音轨另有既有 AUDIO_QUIET 告警；音频核对本身全 skip 不产生 error/mismatch
    assert d2["ok"] is True
    codes2 = {i["code"] for i in d2["issues"]}
    assert "AUDIO_MISMATCH" not in codes2 and "AUDIO_LAG" not in codes2
    ac2 = d2["audio_check"]
    assert ac2["status"] == "skipped" and ac2["reason"] == "render_silent"
    assert ac2["skipped_reasons"] == {"render_silent": 2}


# ⑤ 新 cuts 字段 + 黑头/黑尾 + fade_in 窗口不误报


def test_audio_check_new_fields_black_head_tail_and_fade_in(audio_env):
    ids = audio_env.ids
    s0, s1 = audio_env.signals[0], audio_env.signals[1]
    clips = [
        ("0x141414", 0.04),
        ("black", 0.36),
        ("0x181818", 0.20),
        ("red", 1.00),
        ("lime", 1.00),
        ("black", 0.40),
    ]
    audio = np.concatenate(
        [_silence(0.4), _slice(s0, 0.0, 1.2), _slice(s1, 0.0, 1.0), _silence(0.4)]
    )
    film = _make_film(audio_env.root / "new_fields.mp4", clips, audio)
    parts = [
        _black_part(0.4, "head"),
        _seg_part(1.2, ids[0], 0.0, 1.2),
        _seg_part(1.0, ids[1], 0.0, 1.0),
        _black_part(0.4, "tail"),
    ]
    plan = {
        "video": ids[0],
        "fade_in": 0.8,
        "black_head": 0.4,
        "fade_out": 0.4,
        "segments": [
            {"video": ids[0], "start_t": 0.0, "end_t": 1.2},
            {"video": ids[1], "start_t": 0.0, "end_t": 1.0},
        ],
    }
    edl = _write_edl(
        audio_env.root / "new_fields.cuts.json",
        parts,
        duration=3.0,
        plan=plan,
        cuts=[
            {
                "index": 1,
                "after_part": 1,
                "after_type": "seg",
                "segment": 2,
                "actual_t": 1.6,
            }
        ],
    )
    spec = load_edl(edl)
    assert spec["fade_in"] == 0.8
    assert spec["black_head"] >= 0.4
    norm = spec["parts"]
    assert norm is not None and len(norm) == 4
    assert norm[0]["type"] == "black" and norm[0]["pos"] == "head"
    assert norm[1]["video_id"] == ids[0]
    assert norm[1]["src_in"] == 0.0 and norm[1]["src_out"] == 1.2
    assert norm[1]["source_origin"] == "parts"
    assert norm[3]["type"] == "black" and norm[3]["pos"] == "tail"
    by_type = {(w["type"], round(w["start"], 2), round(w["end"], 2)) for w in spec["non_cut_windows"]}
    # fade_in 锚定在 black_head 之后的内容时间轴，与片头黑场窗相邻衔接
    assert ("fade_in", 0.4, 1.2) in by_type
    assert ("fade_out", 2.2, 2.6) in by_type
    assert ("black", 0.0, 0.4) in by_type
    assert ("black", 2.6, 3.0) in by_type

    res = _invoke(
        ["qc", film, "--expected-edl", edl, "-w", audio_env.ws.root, "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    codes = {i["code"] for i in data["issues"]}
    assert "UNEXPECTED_CUT" not in codes
    assert "EXPECTED_CUT_MISSING" not in codes
    assert "BLACK_SEGMENT" not in codes
    check = data["cuts"]["check"]
    assert check["missing"] == [] and check["extra"] == []
    assert len(check["matched"]) == 1
    assert abs(check["matched"][0]["actual"] - 1.6) <= 0.06
    reasons = {s["reason"] for s in data["cuts"]["ignored_spikes"]}
    assert "fade_in" in reasons
    ac = data["audio_check"]
    assert ac["enabled"] is True and ac["status"] == "pass"
    segs = {s["part"]: s for s in ac["segments"]}
    assert segs[1]["status"] == "ok" and segs[2]["status"] == "ok"
    # 音窗避开片头 fade_in（black_head 之后）与片尾 fade_out 窗口
    assert segs[1]["window"][0] >= 1.2 - 1e-6
    assert segs[2]["window"][1] <= 2.2 + 1e-6
    black = ac["black"]
    assert black["status"] == "pass"
    assert [w["status"] for w in black["windows"]] == ["ok", "ok"]
    assert all(w["rms_dbfs"] < -50.0 for w in black["windows"])

    # --only-hard-cuts 同样排除 fade_in / 黑场窗口，只保留真实硬切
    res_only = _invoke(
        [
            "qc",
            film,
            "--expected-edl",
            edl,
            "-w",
            audio_env.ws.root,
            "--only-hard-cuts",
            "--json",
        ]
    )
    assert res_only.exit_code == 0, res_only.output
    d_only = json.loads(res_only.stdout)
    assert d_only["ok"] is True
    assert d_only["cuts"]["detected"] == 1
    assert abs(d_only["cuts"]["spikes"][0]["t"] - 1.6) <= 0.06
    assert d_only["cuts"]["ignored"] >= 2


def test_load_edl_parses_overlap_source_fields(audio_env):
    ids = audio_env.ids
    parts = [
        _seg_part(1.2, ids[0], 0.0, 1.2),
        {
            "type": "overlap",
            "dur": 0.2,
            "actual_dur": 0.2,
            "frames": 5,
            "a_video_id": ids[0],
            "a_src_in": 1.2,
            "a_src_out": 1.4,
            "b_video_id": ids[1],
            "b_src_in": 0.0,
            "b_src_out": 0.2,
        },
        _seg_part(1.0, ids[1], 0.2, 1.2),
    ]
    edl = _write_edl(audio_env.root / "overlap_fields.cuts.json", parts, duration=2.4)
    spec = load_edl(edl)
    norm = spec["parts"]
    assert norm is not None
    ov = norm[1]
    assert ov["type"] == "overlap"
    assert ov["a_video_id"] == ids[0]
    assert ov["a_src_in"] == 1.2 and ov["a_src_out"] == 1.4
    assert ov["b_video_id"] == ids[1]
    assert ov["b_src_in"] == 0.0 and ov["b_src_out"] == 0.2
    assert ov["source_origin"] == "parts"
    assert norm[2]["video_id"] == ids[1]
    assert norm[2]["src_in"] == 0.2 and norm[2]["src_out"] == 1.2


def test_overlap_crossfade_part_skipped(audio_env):
    ids = audio_env.ids
    s0, s1, s2 = audio_env.signals
    audio = np.concatenate(
        [_slice(s0, 0.0, 1.2), _slice(s2, 0.0, 0.2), _slice(s1, 0.2, 1.0)]
    )
    film = _make_film(
        audio_env.root / "overlap_part.mp4",
        [("red", 1.2), ("blue", 0.2), ("lime", 1.0)],
        audio,
    )
    parts = [
        _seg_part(1.2, ids[0], 0.0, 1.2),
        {
            "type": "overlap",
            "dur": 0.2,
            "actual_dur": 0.2,
            "frames": 5,
            "a_video_id": ids[0],
            "a_src_in": 1.2,
            "a_src_out": 1.4,
            "b_video_id": ids[1],
            "b_src_in": 0.0,
            "b_src_out": 0.2,
        },
        _seg_part(1.0, ids[1], 0.2, 1.2),
    ]
    plan = {
        "video": ids[0],
        "segments": [
            {
                "video": ids[0],
                "start_t": 0.0,
                "end_t": 1.4,
                "transition_after": {"overlap": 0.2, "effect": "dissolve"},
            },
            {"video": ids[1], "start_t": 0.0, "end_t": 1.2},
        ],
    }
    edl = _write_edl(
        audio_env.root / "overlap_part.cuts.json",
        parts,
        duration=2.4,
        plan=plan,
        cuts=[
            {"index": 1, "after_part": 0, "after_type": "seg", "actual_t": 1.2},
            {"index": 2, "after_part": 1, "after_type": "overlap", "actual_t": 1.4},
        ],
    )
    res = _invoke(
        ["qc", film, "--expected-edl", edl, "-w", audio_env.ws.root, "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    ac = data["audio_check"]
    assert ac["status"] == "pass"
    segs = {s["part"]: s for s in ac["segments"]}
    assert segs[0]["status"] == "ok"
    assert segs[1]["status"] == "skipped"
    assert segs[1]["reason"] == "overlap_crossfade"
    assert segs[2]["status"] == "ok"
    assert ac["skipped"] == 1
    assert ac["skipped_reasons"] == {"overlap_crossfade": 1}
    assert "AUDIO_MISMATCH" not in {i["code"] for i in data["issues"]}


# ⑥ 旧 cuts.json（无源字段）/无源文件 → skipped 不改变 verdict


def test_old_cuts_inference_missing_source_and_no_parts(audio_env, aligned_case, tmp_path):
    old_parts = [
        {k: v for k, v in p.items() if k in ("type", "dur", "actual_dur", "frames")}
        for p in aligned_case.parts
    ]
    old_edl = _write_edl(
        tmp_path / "old.cuts.json",
        old_parts,
        duration=2.4,
        plan=aligned_case.plan,
        cuts=[
            {
                "index": 1,
                "after_part": 0,
                "after_type": "seg",
                "segment": 1,
                "actual_t": 1.2,
            }
        ],
    )
    # 旧 cuts 无源字段：按 plan.segments 反推源窗口，仍能核对
    res = _invoke(
        [
            "qc",
            aligned_case.film,
            "--expected-edl",
            old_edl,
            "-w",
            audio_env.ws.root,
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    ac = data["audio_check"]
    assert ac["enabled"] is True and ac["status"] == "pass"
    assert [s["status"] for s in ac["segments"]] == ["ok", "ok"]
    assert all(s["source_origin"] == "plan_segments" for s in ac["segments"])
    assert ac["max_lag_ms"] <= 5.0

    # 源文件无法解析：全 skip 不改 verdict；-w 不存在也不能创建/写工作区
    missing_ws = tmp_path / "missing_ws"
    assert not missing_ws.exists()
    res_missing = _invoke(
        [
            "qc",
            aligned_case.film,
            "--expected-edl",
            old_edl,
            "-w",
            missing_ws,
            "--json",
        ]
    )
    assert res_missing.exit_code == 0, res_missing.output
    d_missing = json.loads(res_missing.stdout)
    assert d_missing["ok"] is True and d_missing["verdict"] == "pass"
    acm = d_missing["audio_check"]
    assert acm["enabled"] is True and acm["status"] == "skipped"
    assert acm["reason"] == "source_missing"
    assert acm["skipped"] == 2
    assert acm["skipped_reasons"] == {"source_missing": 2}
    assert not missing_ws.exists()

    # 无 parts 的旧 EDL：音频核对不启用
    plain_edl = tmp_path / "plain.json"
    plain_edl.write_text(
        json.dumps({"duration": 2.4, "cuts": [1.2]}), encoding="utf-8"
    )
    res_plain = _invoke(
        ["qc", aligned_case.film, "--expected-edl", plain_edl, "--json"]
    )
    assert res_plain.exit_code == 0, res_plain.output
    d_plain = json.loads(res_plain.stdout)
    assert d_plain["ok"] is True
    assert d_plain["audio_check"]["enabled"] is False
    assert d_plain["audio_check"]["status"] == "skipped"
    assert d_plain["audio_check"]["reason"] == "no_parts"


# ⑦ --no-audio-check 关闭


def test_no_audio_check_flag_disables_check(audio_env, lag_case):
    res = _invoke(
        [
            "qc",
            lag_case.film,
            "--expected-edl",
            lag_case.edl,
            "-w",
            audio_env.ws.root,
            "--no-audio-check",
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass"
    assert data["audio_check"] == {
        "enabled": False,
        "status": "skipped",
        "reason": "disabled",
    }
    assert "AUDIO_LAG" not in {i["code"] for i in data["issues"]}

    bad = _invoke(
        [
            "qc",
            lag_case.film,
            "--expected-edl",
            lag_case.edl,
            "--audio-lag-ms",
            "-1",
            "--json",
        ]
    )
    assert bad.exit_code == 1, bad.output
    assert json.loads(bad.stdout)["error"]["code"] == "QC_ARGS"


# ⑧ music_replace 跳过（含黑场策略）


def test_music_replace_skips_audio_check_and_black(audio_env):
    ids = audio_env.ids
    s2 = audio_env.signals[2]
    audio = _slice(s2, 0.0, 2.8)
    film = _make_film(
        audio_env.root / "music_replace.mp4",
        [("red", 1.2), ("lime", 1.2), ("black", 0.4)],
        audio,
    )
    parts = [
        _seg_part(1.2, ids[0], 0.0, 1.2),
        _seg_part(1.2, ids[1], 0.0, 1.2),
        _black_part(0.4, "tail"),
    ]
    plan = {
        "video": ids[0],
        "fade_out": 0.4,
        "black_tail": 0.4,
        "segments": [
            {"video": ids[0], "start_t": 0.0, "end_t": 1.2},
            {"video": ids[1], "start_t": 0.0, "end_t": 1.2},
        ],
    }
    edl = _write_edl(
        audio_env.root / "music_replace.cuts.json",
        parts,
        duration=2.8,
        plan=plan,
        cuts=[
            {
                "index": 1,
                "after_part": 0,
                "after_type": "seg",
                "segment": 1,
                "actual_t": 1.2,
            }
        ],
        music={"path": str(audio_env.root / "bgm.wav"), "replace": True},
    )
    res = _invoke(
        ["qc", film, "--expected-edl", edl, "-w", audio_env.ws.root, "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    assert data["issues"] == []
    ac = data["audio_check"]
    assert ac["enabled"] is True and ac["status"] == "skipped"
    assert ac["reason"] == "music_replace"
    assert ac["skipped"] == 2
    assert ac["skipped_reasons"] == {"music_replace": 2}
    assert all(s["reason"] == "music_replace" for s in ac["segments"])
    black = ac["black"]
    assert black["status"] == "skipped" and black["reason"] == "music_replace"
    win = black["windows"][0]
    assert win["rms_dbfs"] > -50.0
    assert win["status"] == "skipped" and win["reason"] == "music_replace"


def test_black_tail_residual_warn_and_music_policy(
    audio_env, black_tail_case, tmp_path
):
    parts, plan = black_tail_case.parts, black_tail_case.plan
    cut = [
        {
            "index": 1,
            "after_part": 0,
            "after_type": "seg",
            "segment": 1,
            "actual_t": 1.2,
        }
    ]
    # 无 music：黑尾明显有声（约 -35 dBFS）→ warn 提示原声尾音，verdict=warn 但 ok
    edl = _write_edl(
        tmp_path / "black_tail.cuts.json",
        parts,
        duration=2.8,
        plan=plan,
        cuts=cut,
    )
    res = _invoke(
        [
            "qc",
            black_tail_case.film,
            "--expected-edl",
            edl,
            "-w",
            audio_env.ws.root,
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "warn", data["issues"]
    issues = [i for i in data["issues"] if i["code"] == "BLACK_AUDIO_TAIL"]
    assert len(issues) == 1
    assert issues[0]["severity"] == "warn"
    assert "黑场区间仍有原声尾音" in issues[0]["message"]
    assert issues[0]["data"]["pos"] == "tail"
    ac = data["audio_check"]
    assert ac["status"] == "warn"
    assert ac["black"]["status"] == "warn"
    assert ac["black"]["threshold_dbfs"] == -50.0
    assert ac["black"]["windows"][0]["rms_dbfs"] > -50.0
    # 片段本身仍对齐 ok
    assert [s["status"] for s in ac["segments"]] == ["ok", "ok"]
    res_txt = _invoke(
        [
            "qc",
            black_tail_case.film,
            "--expected-edl",
            edl,
            "-w",
            audio_env.ws.root,
        ]
    )
    assert res_txt.exit_code == 0, res_txt.output
    assert "QC 有警告" in res_txt.stdout
    assert "BLACK_AUDIO_TAIL" in res_txt.stdout
    assert "音频核对 warn" in res_txt.stdout

    # 有 music 混入（非 replace）：允许 BGM，黑场核对 skipped 不误报
    edl_mixed = _write_edl(
        tmp_path / "black_tail_mixed.cuts.json",
        parts,
        duration=2.8,
        plan=plan,
        cuts=cut,
        music={"path": str(audio_env.root / "bgm.wav"), "replace": False},
    )
    res_mixed = _invoke(
        [
            "qc",
            black_tail_case.film,
            "--expected-edl",
            edl_mixed,
            "-w",
            audio_env.ws.root,
            "--json",
        ]
    )
    assert res_mixed.exit_code == 0, res_mixed.output
    d_mixed = json.loads(res_mixed.stdout)
    assert d_mixed["ok"] is True and d_mixed["verdict"] == "pass", d_mixed["issues"]
    assert "BLACK_AUDIO_TAIL" not in {i["code"] for i in d_mixed["issues"]}
    black_mixed = d_mixed["audio_check"]["black"]
    assert black_mixed["status"] == "skipped"
    assert black_mixed["reason"] == "music_mixed"
    assert black_mixed["windows"][0]["rms_dbfs"] > -50.0

# 复核 P2-1：黑场检查独立于逐段源测量（旧 cuts 无 plan.segments 且 -w 缺失也测成片 PCM）


def test_black_check_runs_without_source_resolution(audio_env, black_tail_case, tmp_path):
    old_parts = [
        {k: v for k, v in p.items() if k in ("type", "dur", "actual_dur", "frames")}
        for p in black_tail_case.parts
    ]
    edl = _write_edl(
        tmp_path / "black_tail_no_sources.cuts.json",
        old_parts,
        duration=2.8,
        plan={"video": audio_env.ids[0]},
        cuts=[
            {
                "index": 1,
                "after_part": 0,
                "after_type": "seg",
                "segment": 1,
                "actual_t": 1.2,
            }
        ],
    )
    missing_ws = tmp_path / "missing_ws"
    res = _invoke(
        [
            "qc",
            black_tail_case.film,
            "--expected-edl",
            edl,
            "-w",
            missing_ws,
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "warn", data["issues"]
    ac = data["audio_check"]
    assert ac["enabled"] is True
    # 逐段源不可解析：片段全 skip
    assert ac["status"] == "warn"
    assert ac["skipped"] == 2
    assert ac["skipped_reasons"] == {"no_source_mapping": 2}
    assert all(s["status"] == "skipped" for s in ac["segments"])
    # 黑场检查仍独立执行并报警
    black = ac["black"]
    assert black["status"] == "warn"
    win = black["windows"][0]
    assert win["status"] == "warn"
    assert win["rms_dbfs"] > -50.0
    assert win["audible_pct"] >= 75.0
    assert black["audible_fraction_threshold"] == 0.75
    issues = [i for i in data["issues"] if i["code"] == "BLACK_AUDIO_TAIL"]
    assert len(issues) == 1 and issues[0]["severity"] == "warn"
    assert not missing_ws.exists()


# 复核 P2-2：从片头起头但远超 head_black 的长黑场不能被整段吞掉


def test_long_black_run_beyond_head_black_reported(audio_env):
    root = audio_env.root
    long_black = _make_film(
        root / "long_black_head.mp4",
        [("0x141414", 0.04), ("black", 0.96), ("red", 1.0)],
        _silence(2.0),
    )
    payload = analyze_qc(long_black, head_black=0.4)
    runs = [
        r
        for r in payload["black_runs"]
        if not r["at_head"] and not r["at_tail"] and r["start"] < 0.1
    ]
    assert len(runs) == 1
    assert runs[0]["start"] <= 0.08 and runs[0]["end"] >= 0.96
    seg_issues = [i for i in payload["issues"] if i["code"] == "BLACK_SEGMENT"]
    assert len(seg_issues) == 1
    assert seg_issues[0]["severity"] == "warn"
    assert seg_issues[0]["data"]["start"] == runs[0]["start"]

    # 仅覆盖片头黑场窗口内的黑场仍视为片头黑场，不报中段黑场
    short_black = _make_film(
        root / "short_black_head.mp4",
        [("0x141414", 0.04), ("black", 0.36), ("red", 1.0)],
        _silence(1.4),
    )
    payload_ok = analyze_qc(short_black, head_black=0.4)
    assert not any(i["code"] == "BLACK_SEGMENT" for i in payload_ok["issues"])


# ⑨ P2-1：fade_in 窗锚定 black_head 之后，合法成片 qc / --only-hard-cuts 均通过


def test_fade_in_window_offset_by_black_head_render(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    wav = _write_wav(tmp_path / "bright.wav", _signal(5, 4.0))
    src = _make_source(tmp_path / "bright.mp4", "0xE0E0E0", wav, dur=4.0)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    for fps in (25.0, 30.0):
        plan = {
            "video": vid,
            "black_head": 1.0,
            "fade_in": 0.1,
            "segments": [{"start_t": 0.5, "end_t": 2.5, "reason": "b"}],
        }
        plan_file = tmp_path / f"plan_{int(fps)}.json"
        plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        out = tmp_path / f"bright_{int(fps)}.mp4"
        render_plan(
            ws, plan, out, out_fps=fps, audio_normalize=False, plan_path=plan_file
        )
        cuts_path = Path(str(out) + ".cuts.json")
        spec = load_edl(cuts_path)
        fade_wins = [w for w in spec["non_cut_windows"] if w["type"] == "fade_in"]
        assert len(fade_wins) == 1
        assert round(fade_wins[0]["start"], 3) == 1.0
        assert round(fade_wins[0]["end"], 3) == 1.1
        res = _invoke(
            ["qc", out, "--expected-edl", cuts_path, "-w", ws.root, "--json"]
        )
        assert res.exit_code == 0, res.output
        data = json.loads(res.stdout)
        assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
        assert "UNEXPECTED_CUT" not in {i["code"] for i in data["issues"]}
        assert any(
            s["reason"] == "fade_in" for s in data["cuts"]["ignored_spikes"]
        )
        res_only = _invoke(
            [
                "qc",
                out,
                "--expected-edl",
                cuts_path,
                "-w",
                ws.root,
                "--only-hard-cuts",
                "--json",
            ]
        )
        assert res_only.exit_code == 0, res_only.output
        d_only = json.loads(res_only.stdout)
        assert d_only["ok"] is True
        assert d_only["cuts"]["detected"] == 0
        assert d_only["audio_check"]["status"] == "pass"


# ⑩ P2-1：首段短于 fade_in 时窗口止于首段终点，不吞真实硬切；爆满禁测窗记 forbidden_window


def test_fade_in_truncated_by_short_first_seg_keeps_cut(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    wav1 = _write_wav(tmp_path / "d1.wav", _signal(7, 3.0))
    wav2 = _write_wav(tmp_path / "d2.wav", _signal(9, 3.0))
    src1 = _make_source(tmp_path / "d1.mp4", "0x404040", wav1)
    src2 = _make_source(tmp_path / "d2.mp4", "0xFFFFFF", wav2)
    id1 = analyze_video(ws, src1, fps=1.0, embedder_name="hash")
    id2 = analyze_video(ws, src2, fps=1.0, embedder_name="hash")
    plan = {
        "video": id1,
        "black_head": 0.5,
        "fade_in": 0.6,
        "segments": [
            {"video": id1, "start_t": 0.0, "end_t": 0.3, "reason": "short"},
            {"video": id2, "start_t": 0.0, "end_t": 1.2, "reason": "next"},
        ],
    }
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "short_first.mp4"
    render_plan(
        ws, plan, out, out_fps=25.0, audio_normalize=False, plan_path=plan_file
    )
    cuts_path = Path(str(out) + ".cuts.json")
    spec = load_edl(cuts_path)
    fade_wins = [w for w in spec["non_cut_windows"] if w["type"] == "fade_in"]
    assert len(fade_wins) == 1
    assert round(fade_wins[0]["start"], 3) == 0.5
    assert round(fade_wins[0]["end"], 3) == 0.8
    assert "ramp_end" not in fade_wins[0]
    res = _invoke(
        ["qc", out, "--expected-edl", cuts_path, "-w", ws.root, "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    check = data["cuts"]["check"]
    assert check["missing"] == [] and check["extra"] == []
    assert len(check["matched"]) == 1
    assert abs(check["matched"][0]["actual"] - 0.8) <= 0.06
    assert not any(
        abs(float(s["t"]) - 0.8) <= 0.01 and s["reason"] == "fade_in"
        for s in data["cuts"]["ignored_spikes"]
    )
    ac = data["audio_check"]
    first_seg = min(
        (s for s in ac["segments"] if s.get("type") == "seg"),
        key=lambda s: float(s["start"]),
    )
    assert first_seg["status"] == "skipped"
    assert first_seg["reason"] == "forbidden_window"
    assert ac["skipped_reasons"].get("forbidden_window", 0) >= 1
    assert "part_too_short" not in ac["skipped_reasons"]


# ⑪ P2-2：粉噪错源（含非 replace BGM 在档不得掩盖）必须 AUDIO_MISMATCH


def test_audio_check_pink_noise_wrong_source_mismatch(audio_env, tmp_path):
    s0 = audio_env.signals[0]
    pink = _pink_noise(1.2, seed=321)
    audio = np.concatenate([_slice(s0, 0.0, 1.2), pink])
    film = _make_film(
        tmp_path / "pink_wrong.mp4", [("red", 1.2), ("lime", 1.2)], audio
    )
    parts, plan = _aligned_parts(audio_env)
    bgm_wav = _write_wav(tmp_path / "bgm.wav", _bgm_signal(77, 3.0, 0.2))
    for tag, music in (
        ("plain", None),
        ("music", {"path": str(bgm_wav), "replace": False, "start": 0.0}),
    ):
        edl = _write_edl(
            tmp_path / f"pink_wrong_{tag}.cuts.json",
            parts,
            duration=2.4,
            plan=plan,
            cuts=[
                {
                    "index": 1,
                    "after_part": 0,
                    "after_type": "seg",
                    "segment": 1,
                    "actual_t": 1.2,
                }
            ],
            music=music,
        )
        res = _invoke(
            ["qc", film, "--expected-edl", edl, "-w", audio_env.ws.root, "--json"]
        )
        assert res.exit_code == 3, res.output
        data = json.loads(res.stdout)
        assert data["ok"] is False and data["verdict"] == "fail"
        ac = data["audio_check"]
        assert ac["status"] == "fail"
        assert ac["mismatch_corr_threshold"] == 0.45
        assert ac["bgm_dominant_corr_threshold"] == 0.5
        segs = {s["part"]: s for s in ac["segments"]}
        assert segs[0]["status"] == "ok"
        assert segs[1]["status"] == "mismatch"
        assert segs[1]["corr"] < 0.45
        assert segs[1]["windows_checked"] >= 2
        assert segs[1]["corr_max"] >= segs[1]["corr"] >= segs[1]["corr_min"]
        issues = {i["code"]: i for i in data["issues"]}
        assert "AUDIO_MISMATCH" in issues
        assert issues["AUDIO_MISMATCH"]["data"]["parts"] == [1]
        assert issues["AUDIO_MISMATCH"]["data"]["threshold"] == 0.45


# ⑫ P2-2：单窗偶然高相关不掩盖整段错源（多窗中位判定）


def test_audio_check_single_high_window_does_not_hide_wrong_source(audio_env, tmp_path):
    s0, s1 = audio_env.signals[0], audio_env.signals[1]
    noise = _pink_noise(1.8, seed=654)
    part2 = np.concatenate([_slice(s1, 0.0, 0.6), noise])
    audio = np.concatenate([_slice(s0, 0.0, 1.2), part2])
    film = _make_film(
        tmp_path / "single_good_window.mp4",
        [("red", 1.2), ("lime", 2.4)],
        audio,
    )
    parts = [
        _seg_part(1.2, audio_env.ids[0], 0.0, 1.2),
        _seg_part(2.4, audio_env.ids[1], 0.0, 2.4),
    ]
    plan = {
        "video": audio_env.ids[0],
        "segments": [
            {"video": audio_env.ids[0], "start_t": 0.0, "end_t": 1.2},
            {"video": audio_env.ids[1], "start_t": 0.0, "end_t": 2.4},
        ],
    }
    edl = _write_edl(
        tmp_path / "single_good_window.cuts.json",
        parts,
        duration=3.6,
        plan=plan,
        cuts=[
            {
                "index": 1,
                "after_part": 0,
                "after_type": "seg",
                "segment": 1,
                "actual_t": 1.2,
            }
        ],
    )
    res = _invoke(
        ["qc", film, "--expected-edl", edl, "-w", audio_env.ws.root, "--json"]
    )
    assert res.exit_code == 3, res.output
    data = json.loads(res.stdout)
    ac = data["audio_check"]
    segs = {s["part"]: s for s in ac["segments"]}
    assert segs[0]["status"] == "ok"
    assert segs[1]["status"] == "mismatch"
    assert segs[1]["windows_checked"] >= 4
    assert segs[1]["corr_max"] >= 0.8
    assert segs[1]["corr"] < 0.45
    assert "AUDIO_MISMATCH" in {i["code"] for i in data["issues"]}


# ⑬ P2-2：静音/低底噪源 + BGM 混入 → skip(source_silent / bgm_dominant) 不误报 mismatch


def test_audio_check_silent_source_with_bgm_mixed_no_mismatch(audio_env, tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    sil_wav = _write_wav(tmp_path / "sil.wav", _silence(3.0))
    quiet_wav = _write_wav(tmp_path / "quiet38.wav", _pink_noise(3.0, -38.0, 55))
    sil_id = analyze_video(
        ws, _make_source(tmp_path / "sil.mp4", "black", sil_wav), fps=1.0,
        embedder_name="hash",
    )
    quiet_id = analyze_video(
        ws, _make_source(tmp_path / "quiet38.mp4", "navy", quiet_wav), fps=1.0,
        embedder_name="hash",
    )
    bgm = _bgm_signal(77, 3.0, 0.25)
    bgm_wav = _write_wav(tmp_path / "bgm.wav", bgm)
    film = _make_film(
        tmp_path / "silent_bgm.mp4",
        [("red", 1.2), ("lime", 1.2)],
        _slice(bgm, 0.0, 2.4),
    )
    parts = [_seg_part(1.2, sil_id, 0.0, 1.2), _seg_part(1.2, quiet_id, 0.0, 1.2)]
    plan = {
        "video": sil_id,
        "segments": [
            {"video": sil_id, "start_t": 0.0, "end_t": 1.2},
            {"video": quiet_id, "start_t": 0.0, "end_t": 1.2},
        ],
    }
    cut = [
        {
            "index": 1,
            "after_part": 0,
            "after_type": "seg",
            "segment": 1,
            "actual_t": 1.2,
        }
    ]
    edl_mixed = _write_edl(
        tmp_path / "silent_bgm_mixed.cuts.json",
        parts,
        duration=2.4,
        plan=plan,
        cuts=cut,
        music={"path": str(bgm_wav), "replace": False, "start": 0.0},
    )
    res = _invoke(
        ["qc", film, "--expected-edl", edl_mixed, "-w", ws.root, "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    assert "AUDIO_MISMATCH" not in {i["code"] for i in data["issues"]}
    ac = data["audio_check"]
    assert ac["status"] == "skipped"
    assert ac["skipped_reasons"] == {"source_silent": 1, "bgm_dominant": 1}
    segs = {s["part"]: s for s in ac["segments"]}
    assert segs[0]["status"] == "skipped" and segs[0]["reason"] == "source_silent"
    assert segs[1]["status"] == "skipped" and segs[1]["reason"] == "bgm_dominant"

    # 对照：无 BGM 时低底噪源遇无关大声仍报 mismatch（不是一律豁免）
    edl_plain = _write_edl(
        tmp_path / "silent_bgm_plain.cuts.json",
        parts,
        duration=2.4,
        plan=plan,
        cuts=cut,
    )
    res_plain = _invoke(
        ["qc", film, "--expected-edl", edl_plain, "-w", ws.root, "--json"]
    )
    assert res_plain.exit_code == 3, res_plain.output
    d_plain = json.loads(res_plain.stdout)
    segs_plain = {s["part"]: s for s in d_plain["audio_check"]["segments"]}
    assert segs_plain[1]["status"] == "mismatch"
    assert "AUDIO_MISMATCH" in {i["code"] for i in d_plain["issues"]}


# ⑭ P2-2：taskB 式低底噪源段 + BGM 回升（duck 放开）不误报；同源 BGM 混入仍精确报 lag


def test_audio_check_quiet_source_floor_bgm_rise_not_mismatch(audio_env, tmp_path):
    ws = audio_env.ws
    s0 = audio_env.signals[0]
    src_audio = np.concatenate(
        [_slice(s0, 0.0, 0.6), _quiet_noise(2.4, -45.0, seed=41)]
    )
    wav = _write_wav(tmp_path / "speech_then_quiet.wav", src_audio)
    vid = analyze_video(
        ws,
        _make_source(tmp_path / "speech_then_quiet.mp4", "0x808080", wav),
        fps=1.0,
        embedder_name="hash",
    )
    bgm = _bgm_signal(77, 3.0, 0.25)
    bgm_wav = _write_wav(tmp_path / "bgm_rise.wav", bgm)
    film = _make_film(
        tmp_path / "quiet_bgm_rise.mp4",
        [("0x808080", 0.6), ("0x808080", 1.4)],
        np.concatenate([_slice(s0, 0.0, 0.6), _slice(bgm, 0.6, 1.4)]),
    )
    parts = [_seg_part(2.0, vid, 0.0, 2.0)]
    plan = {
        "video": vid,
        "segments": [{"video": vid, "start_t": 0.0, "end_t": 2.0}],
    }
    edl = _write_edl(
        tmp_path / "quiet_bgm_rise.cuts.json",
        parts,
        duration=2.0,
        plan=plan,
        music={"path": str(bgm_wav), "replace": False, "start": 0.0},
    )
    res = _invoke(
        ["qc", film, "--expected-edl", edl, "-w", ws.root, "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    ac = data["audio_check"]
    assert ac["status"] == "pass"
    seg = ac["segments"][0]
    assert seg["status"] == "ok"
    assert seg["corr"] >= 0.8
    # 只保留含原声的窗参与判定；静音底噪/BGM 主导窗被跳过
    assert seg["windows_checked"] == 1
    assert "AUDIO_MISMATCH" not in {i["code"] for i in data["issues"]}


def test_audio_check_lag_detected_with_bgm_mix(audio_env, tmp_path):
    s0, s1 = audio_env.signals[0], audio_env.signals[1]
    bgm = _bgm_signal(77, 4.0, 0.03)
    base = np.concatenate(
        [_slice(s0, 0.0, 1.2), _delay(_slice(s1, 0.0, 1.2), 0.1, 1.2)]
    )
    audio = base + _slice(bgm, 0.0, 2.4)
    film = _make_film(
        tmp_path / "lag_bgm_mix.mp4", [("red", 1.2), ("lime", 1.2)], audio
    )
    parts, plan = _aligned_parts(audio_env)
    bgm_wav = _write_wav(tmp_path / "bgm_lag.wav", bgm)
    edl = _write_edl(
        tmp_path / "lag_bgm_mix.cuts.json",
        parts,
        duration=2.4,
        plan=plan,
        cuts=[
            {
                "index": 1,
                "after_part": 0,
                "after_type": "seg",
                "segment": 1,
                "actual_t": 1.2,
            }
        ],
        music={"path": str(bgm_wav), "replace": False, "start": 0.0},
    )
    res = _invoke(
        ["qc", film, "--expected-edl", edl, "-w", audio_env.ws.root, "--json"]
    )
    assert res.exit_code == 3, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["verdict"] == "fail"
    codes = {i["code"] for i in data["issues"]}
    assert "AUDIO_LAG" in codes and "AUDIO_MISMATCH" not in codes
    ac = data["audio_check"]
    segs = {s["part"]: s for s in ac["segments"]}
    assert segs[0]["status"] == "ok"
    assert segs[1]["status"] == "lag"
    assert abs(segs[1]["lag_ms"] - 100.0) <= 5.0
    assert segs[1]["corr"] >= 0.8
