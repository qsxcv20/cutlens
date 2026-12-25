"""动力学层（"函数"的工程形态）：从已观测信号提取连续动态，产物只出离散字段/分数。

原则（团队共识）：
- 只描述已观测信号（帧向量序列的差异包络），不脑补中间帧、不碰像素场展开；
- 与向量分工：向量管"像不像"（身份/相似），本层管"顺不顺"（动量/接缝/刀位）；
- 产物是离散字段与分数，绝不把整条曲线灌进上下文；
- 界面用语：「动量」「画面记忆」，不出现"函数/向量"。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cutlens.index import FrameIndex
from cutlens.workspace import Workspace

ZERO_TH = 0.02  # 帧间差异低于它 = 基本静止（安全刀位）
PEAK_TH = 0.10  # 帧间差异高于它才算动作峰


def envelope_from_vectors(vectors: np.ndarray) -> np.ndarray:
    """帧向量序列 → 动量包络 m[i] = 1 - cos(v[i], v[i-1])（已观测信号，非插值）。"""
    n = vectors.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    if n == 1:
        return np.zeros(1, dtype=np.float32)
    sims = np.sum(vectors[1:] * vectors[:-1], axis=1)
    m = np.clip(1.0 - sims, 0.0, 2.0).astype(np.float32)
    return np.concatenate([[float(m[0])], m])


def zeros_t(m: np.ndarray, times: list[float], th: float = ZERO_TH) -> list[float]:
    return [float(times[i]) for i in range(len(m)) if m[i] < th]


def peaks_t(m: np.ndarray, times: list[float], th: float = PEAK_TH) -> list[float]:
    """动作峰时刻（抛物线插值到亚帧精度——对已观测包络求值，非画面脑补）。"""
    out: list[float] = []
    for i in range(1, len(m) - 1):
        if m[i] >= th and m[i] >= m[i - 1] and m[i] > m[i + 1]:
            out.append(_refine_peak(m, times, i))
    return out


def _refine_peak(m: np.ndarray, times: list[float], i: int) -> float:
    """三点抛物线插值求峰的亚帧时刻。"""
    if i <= 0 or i >= len(m) - 1:
        return float(times[i])
    y0, y1, y2 = float(m[i - 1]), float(m[i]), float(m[i + 1])
    denom = y0 - 2 * y1 + y2
    if abs(denom) < 1e-9:
        return float(times[i])
    delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
    t0, t2 = float(times[i - 1]), float(times[i + 1])
    return round(float(times[i]) + delta * (t2 - t0) / 2.0, 4)


def trend(m: np.ndarray) -> str:
    if m.size < 2:
        return "→"
    x = np.arange(m.size, dtype=np.float32)
    slope = float(np.polyfit(x, m, 1)[0])
    if slope > 0.004:
        return "↑"
    if slope < -0.004:
        return "↓"
    return "→"


def shot_motion(
    vectors: np.ndarray, times: list[float], start: int, end: int
) -> dict[str, Any]:
    """单个镜头的动量摘要（离散字段）。end 为闭区间帧下标。"""
    m = envelope_from_vectors(vectors)[start : end + 1]
    seg_times = times[start : end + 1]
    return {
        "rms": round(float(np.sqrt(np.mean(m**2))) if m.size else 0.0, 4),
        "max": round(float(m.max()) if m.size else 0.0, 4),
        "trend": trend(m),
        "zeros_t": zeros_t(m, seg_times)[:4],
        "peaks_t": peaks_t(m, seg_times)[:4],
    }


def continuity(vectors: np.ndarray, end_a: int, start_b: int) -> float:
    """接缝顺滑度：前镜末帧与后镜首帧的相似度（越低越"跳"）。"""
    return round(float(vectors[end_a] @ vectors[start_b]), 4)


def motion_zero_times(ws: Workspace, video_id: str) -> list[float]:
    """全片安全刀位（动量≈0 的时刻），供剪点吸附。"""
    index = FrameIndex(ws)
    frames = index.frames(video_id)
    vectors = index.load_vectors(video_id)
    m = envelope_from_vectors(vectors)
    return zeros_t(m, [f.t for f in frames])


def splice_report(
    ws: Workspace, video_id: str, plan: dict[str, Any]
) -> list[dict[str, Any]]:
    """接缝体检：计划里相邻段的衔接处，用真实帧向量算顺滑度。"""
    index = FrameIndex(ws)
    frames = index.frames(video_id)
    if not frames:
        return []
    vectors = index.load_vectors(video_id)
    times = [f.t for f in frames]

    def nearest_idx(t: float) -> int:
        arr = np.asarray(times, dtype=np.float32)
        return int(np.argmin(np.abs(arr - t)))

    out: list[dict[str, Any]] = []
    segs = plan.get("segments") or []
    for i in range(len(segs) - 1):
        b = float(segs[i]["end_t"])
        ia = nearest_idx(b - 0.01)
        ib = nearest_idx(float(segs[i + 1]["start_t"]))
        score = continuity(vectors, ia, ib)
        if score < 0.5:
            out.append(
                {
                    "level": "warn",
                    "rule": "S1",
                    "t": round(b, 2),
                    "message": f"接缝 {b:.2f}s 顺滑度 {score:.2f}（<0.5，动接动/静接静不匹配会「跳」）",
                    "score": score,
                }
            )
    return out


def dense_knife(
    ws: Workspace,
    video_id: str,
    at: float,
    *,
    window: float = 0.6,
    fps: float = 30.0,
) -> dict[str, Any]:
    """高能窗口真帧加密：在 ±window 秒内用真帧重抽 fps 帧率，求精刀位。

    只对刀口花钱（本地 CPU），不碰全片；帧是真的，不是插值画面。
    """
    import subprocess

    from cutlens.embeddings import get_embedder
    from cutlens.video import require_ffmpeg

    index = FrameIndex(ws)
    video = index.get_video(video_id)
    if video is None:
        raise KeyError(f"视频未入索引：{video_id}")
    src = str(video["path"])
    start = max(0.0, at - window)
    dur = min(window * 2, max(0.1, at + window - start))

    out_dir = ws.root / "dense" / f"{video_id}_{int(start * 1000)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.jpg"):
        f.unlink()
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            src,
            "-vf",
            f"fps={fps},scale=320:-2",
            "-q:v",
            "3",
            str(out_dir / "k_%05d.jpg"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"加密抽帧失败：{proc.stderr.strip()[:300]}")
    paths = sorted(out_dir.glob("k_*.jpg"))
    if not paths:
        raise RuntimeError("加密抽帧没有产出")
    vecs = get_embedder("hash").embed_images(paths)
    m = envelope_from_vectors(vecs)
    times = [round(start + i / fps, 4) for i in range(len(paths))]
    return {
        "window": [round(start, 3), round(start + dur, 3)],
        "fps": fps,
        "frames": len(paths),
        "peaks_t": peaks_t(m, times)[:6],
        "zeros_t": zeros_t(m, times)[:6],
    }
