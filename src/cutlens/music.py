"""BGM 深度分析：BPM / 拍格 / 置信度 / 能量段落 / 响度（本地 DSP，零 token）。

比 beats 的「能量上行峰」更适合整首配乐：用谱通量 + 自相关估速度、相位网格精修拍点，
再检测前后半段相位漂移给出置信度；低置信时明确回退能量拍并告警，不把估出来的
BPM 当真值喂给剪点吸附。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

SR = 22050
N_FFT = 512
HOP = 256
MIN_BPM = 55.0
MAX_BPM = 180.0
PRIOR_BPM = 110.0
PRIOR_SIGMA = 0.7
LATENCY_SEC = (N_FFT - HOP / 2) / SR  # 通量帧 → 真实 onset 的固定延迟补偿
SILENCE_DBFS = -55.0


class MusicInspectError(RuntimeError):
    """音乐分析的可行动失败（带机器可读 code 与修复提示）。"""

    def __init__(self, code: str, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "hint": self.hint}


def _decode_pcm(src: str) -> np.ndarray:
    from cutlens.beats import _load_pcm

    p = Path(src)
    if not p.is_file():
        raise MusicInspectError(
            "SOURCE_NOT_FOUND",
            f"找不到音频文件：{src}",
            "检查路径；或把 BGM 入库：cutlens asset import <文件> -k music -w <ws>，再传素材 id",
        )
    try:
        pcm = _load_pcm(src)
    except RuntimeError as e:
        msg = str(e)
        low = msg.lower()
        if "does not contain any stream" in low or "matches no streams" in low:
            raise MusicInspectError(
                "NO_AUDIO_STREAM",
                f"文件里没有可用音轨：{src}",
                "换带音轨的音频/视频文件；纯画面文件无法分析配乐",
            ) from e
        if "no such file" in low:
            raise MusicInspectError("SOURCE_NOT_FOUND", f"找不到音频文件：{src}") from e
        raise MusicInspectError(
            "DECODE_FAILED",
            f"音频解码失败：{src}",
            f"ffmpeg 报错：{msg[:160]}",
        ) from e
    if pcm.size == 0:
        raise MusicInspectError(
            "NO_AUDIO_STREAM",
            f"文件里没有可解码的音频样本：{src}",
            "确认文件不是空文件或损坏文件",
        )
    return pcm


def _onset_envelope(pcm: np.ndarray) -> tuple[np.ndarray, float]:
    """对数能量上升率 onset 包络（0..1），返回 (envelope, 帧率)。

    用短时 RMS 对数的正差分：起音（鼓点/拨弦/钢琴）处尖峰干净。不用逐频 log 谱通量：
    实测 60ms 纯音 click 在谱通量下会因正弦-窗相位对齐产生相隔 5 帧的双峰，
    把 3 拍短轨的 BPM 拉偏近 1 BPM、拍点整体后移 60ms。
    """
    if pcm.size < N_FFT:
        pcm = np.pad(pcm, (0, N_FFT - pcm.size))
    n = 1 + (pcm.size - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = pcm[idx].astype(np.float64)
    window = np.hanning(N_FFT)
    rms = np.sqrt(((frames * window[None, :]) ** 2).mean(axis=1) + 1e-12)
    log_rms = np.log(rms + 1e-4)
    flux = np.maximum(0.0, np.diff(log_rms, prepend=log_rms[:1]))
    fr = SR / HOP
    k = min(max(3, round(fr * 0.5)), n)
    kernel = np.ones(k, dtype=np.float64) / k
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    trend = np.convolve(np.pad(flux, (pad_l, pad_r), mode="edge"), kernel, mode="valid")
    env = np.maximum(0.0, flux - trend)
    peak = float(env.max())
    if peak > 0:
        env = env / peak
    return env, fr


def _autocorr(x: np.ndarray) -> np.ndarray:
    n = x.size
    if n == 0:
        return np.zeros(0)
    y = x - x.mean()
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    spec = np.fft.rfft(y, nfft)
    ac = np.fft.irfft(spec * np.conj(spec), nfft)[:n]
    if ac[0] <= 0:
        return np.zeros(n)
    return ac / ac[0]


def _estimate_tempo(env: np.ndarray, fr: float) -> tuple[float, float] | None:
    """自相关 + 对数先验估 BPM，返回 (bpm, 归一化自相关峰值)。"""
    ac = _autocorr(env)
    if ac.size < 8:
        return None
    bpm_grid = np.arange(MIN_BPM, MAX_BPM + 1e-9, 0.25)
    lags = 60.0 / bpm_grid * fr
    vals = np.interp(lags, np.arange(ac.size), ac)
    prior = np.exp(-0.5 * (np.log2(bpm_grid / PRIOR_BPM) / PRIOR_SIGMA) ** 2)
    score = vals * prior
    i = int(np.argmax(score))
    bpm = float(bpm_grid[i])
    if 0 < i < len(score) - 1:
        y0, y1, y2 = float(score[i - 1]), float(score[i]), float(score[i + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
            bpm += delta * 0.25
    acl = float(
        np.clip(np.interp(60.0 / bpm * fr, np.arange(ac.size), ac), 0.0, 1.0)
    )
    return bpm, acl


def _frac_phase_score(
    env_s: np.ndarray, period_frames: float, phase: float, start: int, end: int
) -> float:
    """分数相位下的拍格平均能量（对平滑包络做线性插值，避免整数取整锯齿）。"""
    n = env_s.size
    if end - start < 2 or period_frames <= 0:
        return -1.0
    k0 = math.ceil((start - phase) / period_frames)
    k1 = math.floor((end - 1 - phase) / period_frames)
    if k1 < k0:
        return -1.0
    idx = phase + np.arange(k0, k1 + 1) * period_frames
    idx = idx[(idx >= 0) & (idx <= n - 1)]
    if idx.size == 0:
        return -1.0
    return float(np.interp(idx, np.arange(n), env_s).mean())


def _best_frac_phase(
    env_s: np.ndarray, period_frames: float, start: int, end: int
) -> tuple[float, float]:
    """在 [start,end) 上找让分数拍格点平均能量最高的相位（0 ≤ phase < period）。"""
    p_int = max(1, math.ceil(period_frames))
    best_s, best_p = -1.0, 0.0
    for ph in np.arange(0.0, float(p_int), 0.5):
        s = _frac_phase_score(env_s, period_frames, float(ph), start, end)
        if s > best_s:
            best_s, best_p = s, float(ph)
    return best_p, best_s


def _refine_around(
    env_s: np.ndarray, fr: float, bpm_center: float, span: float
) -> tuple[float, float, float]:
    """分数帧评分下在 bpm_center ± span 内两阶段精修拍长（不产生整数帧平台）。"""
    n = env_s.size
    dur = n / fr
    lo = max(MIN_BPM, bpm_center - span)
    hi = min(MAX_BPM, bpm_center + span)
    # 一阶段步长保证整首累计漂移 ≲1 帧：Δbpm ≈ bpm/(dur*fr)；同时候选数不超过 ~50
    coarse = max(0.008, bpm_center / max(dur * fr, 1.0), (hi - lo) / 50.0)
    best_s, best_bpm = -1.0, bpm_center
    for bpm in np.arange(lo, hi + 1e-9, coarse):
        pf = 60.0 / float(bpm) * fr
        _, s = _best_frac_phase(env_s, pf, 0, n)
        if s > best_s:
            best_s, best_bpm = s, float(bpm)
    # 二阶段：在最优附近按 1/4 步长细化（±2 个粗步长）
    fstep = max(0.004, coarse / 4.0)
    f_lo = max(MIN_BPM, best_bpm - 2.0 * coarse)
    f_hi = min(MAX_BPM, best_bpm + 2.0 * coarse)
    for bpm in np.arange(f_lo, f_hi + 1e-9, fstep):
        pf = 60.0 / float(bpm) * fr
        _, s = _best_frac_phase(env_s, pf, 0, n)
        if s > best_s:
            best_s, best_bpm = s, float(bpm)
    best_p, _ = _best_frac_phase(env_s, 60.0 / best_bpm * fr, 0, n)
    return best_bpm, best_s, best_p


def _refine_grid(env: np.ndarray, fr: float, bpm0: float) -> dict[str, Any]:
    """分数帧两阶段定拍长 → 倍频消歧 → 前后半段相位漂移检测。"""
    env_s = np.convolve(env, np.array([0.25, 0.5, 0.25]), mode="same")
    n = env.size
    bpm, score, _ = _refine_around(env_s, fr, bpm0, 3.0)
    # 倍频消歧：两倍速仍在范围内且网格得分几乎不变（每拍都有 onset）→ 取更快基频
    # 条件放宽 1 BPM：精修值可能落在 90.02 这类略超半程的位置，不能因此跳过 180 的尝试
    while bpm * 2.0 <= MAX_BPM + 1.0:
        doubled, s2, _ = _refine_around(env_s, fr, min(MAX_BPM, bpm * 2.0), 0.8)
        if s2 >= 0.88 * max(score, 1e-9) and s2 > 0:
            bpm, score = doubled, s2
        else:
            break
    period_frames = 60.0 / bpm * fr
    best_p, best_score = _best_frac_phase(env_s, period_frames, 0, n)
    half = n // 2
    p1, s1 = _best_frac_phase(env_s, period_frames, 0, half)
    p2, s2 = _best_frac_phase(env_s, period_frames, half, n)
    drift: float | None
    if s1 > 1e-6 and s2 > 1e-6:
        raw = (p1 - p2) % period_frames
        dist = min(raw, period_frames - raw)
        drift = dist / period_frames
        half_ratio = s2 / s1
    else:
        drift = None
        half_ratio = 0.0
    contrast = best_score / max(float(env_s.mean()), 1e-9)
    return {
        "bpm": bpm,
        "period_frames": period_frames,
        "phase_frame": best_p,
        "score": best_score,
        "contrast": contrast,
        "drift": drift,
        "half_ratio": half_ratio,
    }


def _energy_sections(pcm: np.ndarray, dur: float) -> list[dict[str, Any]]:
    """0.5s RMS + 2s 平滑，按相对中位数分 high/mid/low，合并 <1s 短段。"""
    win = int(SR * 0.5)
    n = pcm.size // win
    if n < 1:
        return []
    rms = np.sqrt(np.mean(pcm[: n * win].reshape(n, win).astype(np.float64) ** 2, axis=1))
    dbfs = 20.0 * np.log10(np.maximum(rms, 1e-6))
    k = min(4, n)
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    padded = np.pad(dbfs, (pad_l, pad_r), mode="edge")
    smooth = np.convolve(padded, np.ones(k) / k, mode="valid")
    med = float(np.median(smooth))
    levels: list[str] = []
    for v in smooth:
        if v > med + 3.0:
            levels.append("high")
        elif v < med - 4.0:
            levels.append("low")
        else:
            levels.append("mid")
    runs: list[list[Any]] = []
    for i, lv in enumerate(levels):
        if runs and runs[-1][2] == lv:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1, lv])
    min_frames = 2  # ≥1.0s
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for i, r in enumerate(runs):
            if r[1] - r[0] >= min_frames:
                continue
            if i > 0:
                runs[i - 1][1] = r[1]
            else:
                runs[1][0] = r[0]
            runs.pop(i)
            changed = True
            merged: list[list[Any]] = []
            for r2 in runs:
                if merged and merged[-1][2] == r2[2]:
                    merged[-1][1] = r2[1]
                else:
                    merged.append(r2)
            runs = merged
            break
    sections: list[dict[str, Any]] = []
    for s, e, lv in runs:
        sections.append(
            {
                "start": round(s * win / SR, 2),
                "end": round(min(e * win / SR, dur), 2),
                "level": lv,
                "mean_dbfs": round(float(dbfs[s:e].mean()), 1),
            }
        )
    return sections


def _loudness(pcm: np.ndarray) -> dict[str, float]:
    x = pcm.astype(np.float64)
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    rms_db = round(20.0 * math.log10(max(rms, 1e-6)), 1)
    peak_db = round(20.0 * math.log10(max(peak, 1e-6)), 1)
    return {
        "rms_dbfs": rms_db,
        "peak_dbfs": peak_db,
        "crest_db": round(peak_db - rms_db, 1),
    }


def _grid_beats(first_t: float, grid_t: float, dur: float) -> list[float]:
    if grid_t <= 0:
        return []
    beats: list[float] = []
    k = 0
    while True:
        t = first_t + k * grid_t
        if t > dur - 0.02:
            break
        beats.append(round(t, 3))
        k += 1
        if k > 20000:
            break
    return beats


def inspect_music_file(src: str) -> dict[str, Any]:
    """分析一首 BGM：BPM/置信/拍格/拍点/能量段/响度。失败抛 MusicInspectError。"""
    pcm = _decode_pcm(src)
    dur = float(pcm.size) / SR
    loud = _loudness(pcm)
    warnings: list[str] = []
    if dur < 2.0:
        warnings.append("SHORT_AUDIO")

    env, fr = _onset_envelope(pcm)
    bpm: float | None = None
    conf = "low"
    conf_score = 0.0
    first_t = 0.0
    drift: float | None = None
    beat_source = "energy_peaks"
    beats_t: list[float] = []
    grid_trusted = False

    is_silent = loud["rms_dbfs"] <= SILENCE_DBFS
    if is_silent:
        warnings.append("SILENT_AUDIO")
        conf = "none"
    else:
        est = _estimate_tempo(env, fr)
        if est is not None and dur >= 2.0:
            bpm0, acl = est
            grid = _refine_grid(env, fr, bpm0)
            bpm = float(grid["bpm"])
            period_exact = 60.0 / bpm
            first_exact = (float(grid["phase_frame"]) / fr + LATENCY_SEC) % period_exact
            first_t = round(first_exact, 3)
            drift = grid["drift"]
            c = float(np.clip((grid["contrast"] - 1.0) / 3.0, 0.0, 1.0))
            stability = 1.0 - min(1.0, (drift if drift is not None else 0.25) / 0.2)
            conf_score = round(0.5 * acl + 0.35 * c + 0.15 * stability, 3)
            if grid["half_ratio"] < 0.35 or drift is None:
                conf_score = round(conf_score * 0.5, 3)
            if conf_score >= 0.6:
                conf = "high"
            elif conf_score >= 0.38:
                conf = "medium"
            else:
                conf = "low"
            if drift is not None and drift > 0.12:
                warnings.append("TEMPO_DRIFT")
            if conf in ("high", "medium"):
                grid_trusted = True
                beat_source = "grid"
                beats_t = _grid_beats(first_exact, period_exact, dur)
        if not grid_trusted:
            if bpm is None:
                # 时长太短没法定速：仍给出一个占位估计（不采信）
                est2 = _estimate_tempo(env, fr)
                if est2 is not None:
                    bpm = round(est2[0], 2)
                    first_t = 0.0
            warnings.append("LOW_BPM_CONFIDENCE")
            from cutlens.beats import compute_beats_from_file

            table = compute_beats_from_file(src)
            beats_t = list(table.get("beats_t") or [])
            beat_source = "energy_peaks"
    if bpm is not None and conf == "none":
        bpm = None

    grid_t_out = round(60.0 / bpm, 3) if bpm else None
    bar_t = round(4.0 * 60.0 / bpm, 3) if bpm else None
    payload: dict[str, Any] = {
        "schema_version": 1,
        "ok": True,
        "name": Path(src).name,
        "duration": round(dur, 3),
        "bpm": round(bpm, 2) if bpm is not None else None,
        "bpm_conf": conf,
        "bpm_conf_score": conf_score,
        "grid_t": grid_t_out,
        "bar_t": bar_t,
        "first_beat_t": round(first_t, 3) if bpm is not None else None,
        "beat_source": beat_source,
        "grid_trusted": grid_trusted,
        "beats_t": beats_t,
        "beat_count": len(beats_t),
        "phase_drift": round(drift, 3) if drift is not None else None,
        "energy_sections": _energy_sections(pcm, dur),
        "loudness": loud,
        "warnings": warnings,
    }
    return payload


def format_music_report(payload: dict[str, Any], *, max_beats: int | None = 16) -> str:
    """人读精简报告：默认只列前 max_beats 个拍点，控制上下文体积。"""
    lines = [f"# 音乐分析 {payload['name']}（时长 {payload['duration']:.2f}s）"]
    if payload.get("bpm") is None:
        lines.append("节拍：未检测到有效节拍（静音或太短）")
    else:
        conf = payload["bpm_conf"]
        flag = "" if payload["beat_source"] == "grid" else "；BPM 置信低，拍点已回退能量拍"
        lines.append(
            f"BPM {payload['bpm']:.1f}（置信 {conf}，分数 {payload['bpm_conf_score']:.2f}）"
            f"｜拍格 {payload['grid_t']:.3f}s/拍｜小节 {payload['bar_t']:.3f}s"
            f"｜首拍 {payload['first_beat_t']:.3f}s"
        )
        lines.append(
            f"拍点 {payload['beat_count']} 个（来源 {payload['beat_source']}）{flag}"
        )
    ld = payload["loudness"]
    lines.append(
        f"响度 RMS {ld['rms_dbfs']:.1f} dBFS｜峰值 {ld['peak_dbfs']:.1f} dBFS｜动态 {ld['crest_db']:.1f} dB"
    )
    if payload.get("warnings"):
        lines.append("告警：" + "、".join(payload["warnings"]))
    lines.append("")
    lines.append("## 能量段")
    secs = payload.get("energy_sections") or []
    if secs:
        for s in secs:
            lines.append(
                f"- {s['start']:.2f}–{s['end']:.2f}s  {s['level']}  {s['mean_dbfs']:.1f} dBFS"
            )
    else:
        lines.append("（无）")
    beats = payload.get("beats_t") or []
    if beats:
        shown = beats if max_beats is None else beats[:max_beats]
        lines.append("")
        lines.append(
            f"## 拍点（显示 {len(shown)}/{len(beats)} 个；--all 看全部，--json 取机读）"
        )
        lines.append("、".join(f"{t:.3f}s" for t in shown))
    return "\n".join(lines)
