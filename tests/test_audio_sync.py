"""音频时间轴对齐回归：逐段 AAC priming 不累积、黑尾无原声尾音泄漏。"""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from cutlens import render as render_mod
from cutlens.analyze import analyze_video
from cutlens.render import dry_run_plan, render_plan
from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace

SR = 44100
FPS = 24
FADE_OUT = 0.5
BLACK_TAIL = 0.3


def _make_source_audio(path: Path, dur: float = 2.0) -> Path:
    """连续扫频 + 已知时刻的不同频率短音：非周期波形，互相关峰尖锐。"""
    rng = np.random.default_rng(20261228)
    n = round(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    phase = 2 * np.pi * (180.0 * t + 0.5 * (1800.0 / dur) * t * t)
    x = 0.12 * np.sin(phase)
    freqs = [880.0, 1320.0, 660.0, 1760.0, 990.0, 1485.0, 1175.0]
    for idx, at in enumerate(np.arange(0.08, dur - 0.06, 0.24)):
        i0 = round(at * SR)
        m = int(0.06 * SR)
        tt = np.arange(m) / SR
        env = np.sin(np.pi * np.arange(m) / (m - 1)) ** 2
        x[i0 : i0 + m] += 0.55 * env * np.sin(2 * np.pi * freqs[idx % len(freqs)] * tt)
    x += 0.02 * rng.normal(0.0, 1.0, n)
    x = np.clip(x * 0.7, -1.0, 1.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        pcm = (x * 32767.0).astype("<i2")
        w.writeframes(np.repeat(pcm, 2).astype("<i2").tobytes())
    return path


def _make_source_video(tmp_path: Path) -> Path:
    ffmpeg, _ = require_ffmpeg()
    wav = _make_source_audio(tmp_path / "sync_src.wav", 2.0)
    out = tmp_path / "sync_src.mp4"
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
            f"color=c=steelblue:s=320x240:r={FPS}:d=2",
            "-i",
            str(wav),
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
            "192k",
            "-ar",
            str(SR),
            "-ac",
            "2",
            "-shortest",
            str(out),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    return out


def _decode_mono(path: Path, sr: int = SR) -> np.ndarray:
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
            str(sr),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[-400:]
    return np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)


def _best_lag_ms(
    film: np.ndarray,
    src: np.ndarray,
    film_start_s: float,
    src_start_s: float,
    win_dur_s: float,
    *,
    max_lag_ms: float = 120.0,
    sr: int = SR,
) -> tuple[float, float]:
    """归一化互相关测 film 相对 source 的滞后（正=音频偏晚）。"""
    n = round(win_dur_s * sr)
    f0 = round(film_start_s * sr)
    s0 = round(src_start_s * sr)
    template = src[s0 : s0 + n]
    assert len(template) == n and n > 100
    lead = round(max_lag_ms / 1000.0 * sr)
    a = max(0, f0 - lead)
    b = min(len(film), f0 + n + lead)
    search = film[a:b]
    nfft = 1 << (len(search) + len(template) - 1).bit_length()
    corr = np.fft.irfft(
        np.fft.rfft(search, nfft) * np.conj(np.fft.rfft(template, nfft)), nfft
    )
    valid = len(search) - len(template) + 1
    corr = corr[:valid]
    sq = np.concatenate(([0.0], np.cumsum(search * search)))
    energy = sq[len(template) :] - sq[:valid]
    denom = np.sqrt(np.maximum(energy, 1e-18) * float(np.sum(template * template)))
    score = np.abs(corr) / denom
    k = int(np.argmax(score))
    expected_k = f0 - a
    return (k - expected_k) / sr * 1000.0, float(score[k])


def _sync_plan(video_id: str) -> dict:
    return {
        "video": video_id,
        "intent": "音频同步回归",
        "fade_out": FADE_OUT,
        "black_tail": BLACK_TAIL,
        "segments": [
            {"start_t": 0.0, "end_t": 0.625, "reason": "s1"},
            {
                "start_t": 0.25,
                "end_t": 1.0,
                "reason": "s2",
                "transition_after": {"overlap": 0.5, "effect": "dissolve"},
            },
            {"start_t": 0.5, "end_t": 1.25, "reason": "s3"},
            {"start_t": 0.5, "end_t": 1.125, "reason": "s4"},
            {"start_t": 0.75, "end_t": 1.875, "reason": "s5"},
        ],
    }


def _part_spans(cuts: dict) -> list[tuple[str, float, float]]:
    fps = float(cuts["fps"])
    out: list[tuple[str, float, float]] = []
    acc = 0.0
    for part in cuts["parts"]:
        dur = int(part["frames"]) / fps
        out.append((str(part["type"]), acc, acc + dur))
        acc += dur
    return out


def test_render_audio_no_per_part_aac_drift_and_black_tail_silence(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src_path = _make_source_video(tmp_path)
    video_id = analyze_video(ws, src_path, fps=1.0, embedder_name="hash")
    plan = _sync_plan(video_id)
    out = tmp_path / "sync_out.mp4"
    render_plan(ws, plan, out)

    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    fps = float(cuts["fps"])
    assert fps == pytest.approx(FPS)
    spans = _part_spans(cuts)
    assert [t for t, _, _ in spans] == [
        "seg",
        "seg",
        "overlap",
        "seg",
        "seg",
        "seg",
        "black",
    ]

    film = _decode_mono(out)
    src = _decode_mono(src_path)

    # 每个 seg part 的源主区间：起始 = plan.start_t + 上一段重叠（帧补偿后主区间帧数）
    plan_segs = plan["segments"]
    overlaps = [0.0] * len(plan_segs)
    for i, seg in enumerate(plan_segs):
        ta = seg.get("transition_after")
        if isinstance(ta, dict):
            overlaps[i] = float(ta.get("overlap", 0.0))

    seg_index = 0
    lags: list[float] = []
    for ptype, f0, f1 in spans:
        if ptype != "seg":
            continue
        seg = plan_segs[seg_index]
        head_ov = overlaps[seg_index - 1] if seg_index > 0 else 0.0
        src_in = float(seg["start_t"]) + head_ov
        dur = f1 - f0
        # 避开接缝 50ms 淡入淡出；末段再避开 fade_out 区间
        start_margin = 0.06
        end_margin = 0.06
        if seg_index == len(plan_segs) - 1:
            end_margin = max(end_margin, FADE_OUT + 0.02)
        assert dur - start_margin - end_margin > 0.05, (seg_index, dur)
        lag, score = _best_lag_ms(
            film,
            src,
            f0 + start_margin,
            src_in + start_margin,
            dur - start_margin - end_margin,
        )
        assert score > 0.85, f"段 {seg_index + 1} 互相关置信度不足：{score}"
        lags.append(lag)
        seg_index += 1

    assert len(lags) == len(plan_segs)
    assert max(abs(v) for v in lags) <= 10.0, f"逐段音频滞后超限：{lags}"
    assert abs(lags[-1] - lags[0]) <= 10.0, f"音频滞后随段数累积：{lags}"

    # 黑尾（纯静音）内不能有原声尾音泄漏
    black_spans = [(a, b) for t, a, b in spans if t == "black"]
    assert len(black_spans) == 1
    b0, b1 = black_spans[0]
    assert b1 - b0 >= BLACK_TAIL - 0.05
    t0 = b0 + 0.05
    t1 = min(b1 - 0.02, b0 + 0.22)
    tail = film[round(t0 * SR) : round(t1 * SR)]
    assert tail.size > 1000
    tail_rms = float(np.sqrt(np.mean(tail**2)))
    assert tail_rms < 1e-3, f"黑尾出现原声尾音：rms={tail_rms}"


def test_render_success_cleans_parts_work_dir(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src_path = _make_source_video(tmp_path)
    video_id = analyze_video(ws, src_path, fps=1.0, embedder_name="hash")
    plan = {
        "video": video_id,
        "segments": [{"start_t": 0.0, "end_t": 0.5, "reason": "a"}],
    }
    out = tmp_path / "clean_out.mp4"
    rep = dry_run_plan(ws, plan, out)
    assert rep["ok"] is True, rep["errors"]
    assert not (tmp_path / "clean_out_parts").exists(), "dry-run 不应创建 _parts 目录"
    render_plan(ws, plan, out)
    assert out.is_file()
    assert not (tmp_path / "clean_out_parts").exists(), "成功后应清理 _parts 中间目录"


def test_render_keep_work_retains_parts_work_dir(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src_path = _make_source_video(tmp_path)
    video_id = analyze_video(ws, src_path, fps=1.0, embedder_name="hash")
    plan = {
        "video": video_id,
        "segments": [{"start_t": 0.0, "end_t": 0.5, "reason": "a"}],
    }
    out = tmp_path / "keep_out.mp4"
    render_plan(ws, plan, out, keep_work=True)
    work = tmp_path / "keep_out_parts"
    assert out.is_file()
    assert work.is_dir()
    assert (work / "film_audio.wav").is_file()
    assert list(work.glob("part_*.mp4"))


def test_render_failure_keeps_parts_work_dir(tmp_path, monkeypatch):
    ws = Workspace(tmp_path / "ws").ensure()
    src_path = _make_source_video(tmp_path)
    video_id = analyze_video(ws, src_path, fps=1.0, embedder_name="hash")
    plan = {
        "video": video_id,
        "segments": [{"start_t": 0.0, "end_t": 0.5, "reason": "a"}],
    }
    out = tmp_path / "fail_out.mp4"
    orig_run = render_mod._run

    def flaky_run(cmd, what):
        if what == "合成":
            raise RuntimeError("注入失败")
        return orig_run(cmd, what)

    monkeypatch.setattr(render_mod, "_run", flaky_run)
    with pytest.raises(RuntimeError, match="注入失败"):
        render_plan(ws, plan, out)
    work = tmp_path / "fail_out_parts"
    assert work.is_dir() and any(work.iterdir()), "失败时应保留 _parts 便于排查"
    assert not out.exists()
