"""快切检测：ffmpeg scene 分数找硬切点（比向量聚类细，1fps 索引漏掉的快切靠它）。

结果按视频缓存到工作区 SQLite（scene_cuts / scene_cut_runs），源文件或阈值变了才重算。
"""

from __future__ import annotations

import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace

DEFAULT_SCENE_THRESHOLD = 0.2
DEFAULT_MIN_GAP = 0.08

_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def detect_scene_cuts(
    path: Path,
    *,
    threshold: float = DEFAULT_SCENE_THRESHOLD,
    min_gap: float = DEFAULT_MIN_GAP,
) -> list[float]:
    """跑 ffmpeg scene 检测，返回去重排序后的切点秒数。"""
    if not path.is_file():
        raise FileNotFoundError(f"视频不存在：{path}")
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-an",
            "-vf",
            f"select='gt(scene,{threshold:g})',showinfo",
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
    if proc.returncode != 0:
        raise RuntimeError(f"场景检测失败：{proc.stderr.strip()[:300]}")
    cuts: list[float] = []
    for raw in sorted({round(float(m), 3) for m in _PTS_RE.findall(proc.stderr)}):
        if raw <= 0.0:
            continue
        if cuts and raw - cuts[-1] < min_gap:
            continue
        cuts.append(raw)
    return cuts


def get_scene_cuts(
    ws: Workspace,
    video_id: str,
    *,
    threshold: float = DEFAULT_SCENE_THRESHOLD,
    refresh: bool = False,
    min_gap: float = DEFAULT_MIN_GAP,
) -> list[float]:
    """读缓存或现算快切点；源缺失/检测失败返回 []（不缓存失败）。"""
    conn = ws.connect()
    try:
        row = conn.execute(
            "SELECT path FROM videos WHERE id = ?", (video_id,)
        ).fetchone()
        if row is None:
            return []
        src = Path(str(row["path"]))
        try:
            mtime = src.stat().st_mtime
        except OSError:
            return []
        if not refresh:
            run = conn.execute(
                "SELECT threshold, source_mtime FROM scene_cut_runs WHERE video_id = ?",
                (video_id,),
            ).fetchone()
            if (
                run is not None
                and abs(float(run["threshold"]) - float(threshold)) < 1e-9
                and run["source_mtime"] is not None
                and abs(float(run["source_mtime"]) - mtime) < 1e-6
            ):
                cached = conn.execute(
                    "SELECT t FROM scene_cuts WHERE video_id = ? ORDER BY t",
                    (video_id,),
                ).fetchall()
                return [round(float(r["t"]), 3) for r in cached]
        try:
            cuts = detect_scene_cuts(src, threshold=threshold, min_gap=min_gap)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            return []
        conn.execute("DELETE FROM scene_cuts WHERE video_id = ?", (video_id,))
        conn.executemany(
            "INSERT INTO scene_cuts (video_id, t) VALUES (?, ?)",
            [(video_id, t) for t in cuts],
        )
        conn.execute(
            "INSERT OR REPLACE INTO scene_cut_runs"
            " (video_id, threshold, detected_at, count, source_mtime)"
            " VALUES (?, ?, ?, ?, ?)",
            (video_id, float(threshold), _now(), len(cuts), float(mtime)),
        )
        conn.commit()
        return cuts
    finally:
        conn.close()
