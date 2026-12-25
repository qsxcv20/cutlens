"""卡点 DSP：音频能量包络 / 节拍点 / 静默段，全本地计算零 token。

剪辑节奏的"耳朵"：剪点吸附节拍、静默处插呼吸点、对白句边界避让。
"""

from __future__ import annotations

import subprocess
import wave
from typing import Any

import numpy as np

from cutlens.index import FrameIndex
from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace

SR = 22050
HOP_SEC = 0.02  # 50 帧/秒的包络分辨率，足够剪辑精度


def _load_pcm(src: str) -> np.ndarray:
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            src,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-f",
            "wav",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"音频解码失败：{proc.stderr.decode('utf-8', 'ignore')[:300]}"
        )
    import io

    with wave.open(io.BytesIO(proc.stdout), "rb") as w:
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def compute_beats(
    ws: Workspace,
    video_id: str,
    *,
    hop_sec: float = HOP_SEC,
    onset_threshold: float = 0.35,
    silence_rms: float = 0.01,
    min_silence_sec: float = 1.2,
) -> dict[str, Any]:
    """返回：包络（压缩）、节拍点时间、静默区间、响度统计。"""
    index = FrameIndex(ws)
    video = index.get_video(video_id)
    if video is None:
        raise KeyError(f"视频未入索引：{video_id}")
    table = compute_beats_from_file(
        str(video["path"]),
        hop_sec=hop_sec,
        onset_threshold=onset_threshold,
        silence_rms=silence_rms,
        min_silence_sec=min_silence_sec,
    )
    table["video_id"] = video_id
    if not table["duration"]:
        table["duration"] = round(float(video["duration"] or 0.0), 3)
    return table


def compute_beats_from_file(
    src: str,
    *,
    hop_sec: float = HOP_SEC,
    onset_threshold: float = 0.35,
    silence_rms: float = 0.01,
    min_silence_sec: float = 1.2,
) -> dict[str, Any]:
    """对任意音/视频文件算节拍（配乐 BGM 走这里，不经视频索引）。

    无音轨/无可解码音频时返回空节拍表（不报错——静音素材的 auto/prep 不该被卡住）。
    """
    try:
        pcm = _load_pcm(src)
    except RuntimeError as e:
        msg = str(e)
        if "does not contain any stream" in msg or "matches no streams" in msg:
            pcm = np.zeros(0, dtype=np.float32)
        else:
            raise
    if pcm.size == 0:
        return {
            "video_id": None,
            "duration": 0.0,
            "envelope_t": [],
            "envelope_rms": [],
            "beats_t": [],
            "silences": [],
            "rms_mean": 0.0,
            "rms_peak": 0.0,
        }

    hop = max(1, int(SR * hop_sec))
    n_win = pcm.size // hop
    rms = np.sqrt(np.mean(pcm[: n_win * hop].reshape(n_win, hop) ** 2, axis=1))
    env_t = (np.arange(n_win) * hop_sec).round(3).tolist()
    env_rms = rms.round(5).tolist()

    # 节拍/重音点：能量上行通量的局部峰
    flux = np.diff(rms, prepend=rms[:1])
    flux[flux < 0] = 0.0
    if flux.max() > 0:
        norm = flux / flux.max()
    else:
        norm = flux
    beats: list[float] = []
    for i in range(1, len(norm) - 1):
        if (
            norm[i] >= onset_threshold
            and norm[i] >= norm[i - 1]
            and norm[i] > norm[i + 1]
        ):
            t = round(i * hop_sec, 3)
            if not beats or t - beats[-1] >= 0.25:
                beats.append(t)

    # 静默段
    silences: list[list[float]] = []
    in_sil = False
    start = 0.0
    for i, r in enumerate(rms):
        t = i * hop_sec
        if r < silence_rms and not in_sil:
            in_sil, start = True, t
        elif r >= silence_rms and in_sil:
            in_sil = False
            if t - start >= min_silence_sec:
                silences.append([round(start, 2), round(t, 2)])
    if in_sil and (len(rms) * hop_sec - start) >= min_silence_sec:
        silences.append([round(start, 2), round(len(rms) * hop_sec, 2)])

    return {
        "video_id": None,
        "duration": round(pcm.size / SR, 3),
        "envelope_t": env_t[::2],  # 再压一半，展示够用
        "envelope_rms": env_rms[::2],
        "beats_t": beats,
        "silences": silences,
        "rms_mean": round(float(rms.mean()), 5),
        "rms_peak": round(float(rms.max()), 5),
    }


def snap_time(t: float, beats_t: list[float], max_shift: float = 0.08) -> float:
    """把时间点吸附到最近节拍点；超出 max_shift 则原样返回。"""
    if not beats_t:
        return t
    arr = np.asarray(beats_t, dtype=np.float64)
    j = int(np.argmin(np.abs(arr - t)))
    cand = float(arr[j])
    return round(cand, 3) if abs(cand - t) <= max_shift else t


def beats_payload(table: dict[str, Any], *, full: bool = False) -> dict[str, Any]:
    """机读节拍表：默认不带包络数组（防一条命令把上下文打爆）；full=True 才带。"""
    payload: dict[str, Any] = {
        "schema_version": 1,
        "video_id": table.get("video_id"),
        "duration": table["duration"],
        "beat_count": len(table["beats_t"]),
        "beats_t": table["beats_t"],
        "silences": table["silences"],
        "rms_mean": table["rms_mean"],
        "rms_peak": table["rms_peak"],
    }
    if full:
        payload["envelope_t"] = table["envelope_t"]
        payload["envelope_rms"] = table["envelope_rms"]
    return payload


def format_beats_md(table: dict[str, Any], *, limit: int | None = 80) -> str:
    """节拍表。limit=None 显示全部节拍点（--all），默认只显示前 80 个。"""
    beats = table["beats_t"]
    sils = table["silences"]
    shown = beats if limit is None else beats[:limit]
    lines = [
        f"# 节拍表 video_id={table['video_id']}（时长 {table['duration']:.1f}s）",
        f"响度 均值 {table['rms_mean']} / 峰值 {table['rms_peak']}；节拍点 {len(beats)} 个",
        "",
        "## 节拍点（剪点吸附候选）",
        "、".join(f"{t:.2f}s" for t in shown) if shown else "（无明显节拍）",
    ]
    if limit is not None and len(beats) > limit:
        lines.append(f"（仅显示前 {limit} 个，共 {len(beats)}；用 --all 看全部或 --json 取全量）")
    lines.append("")
    lines.append(f"## 静默段（>{1.2}s，可插呼吸点）")
    if sils:
        for a, b in sils:
            lines.append(f"- {a:.2f}s ~ {b:.2f}s（{b - a:.1f}s）")
    else:
        lines.append("（无）")
    return "\n".join(lines)
