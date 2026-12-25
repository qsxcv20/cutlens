"""向量索引：帧元数据在 SQLite，向量在 .npy，检索 = 点积 top-k。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from cutlens.video import Frame, VideoInfo
from cutlens.workspace import Workspace, make_video_id


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class FrameRef:
    id: int
    video_id: str
    idx: int
    t: float
    path: Path


@dataclass(frozen=True)
class SearchHit:
    frame: FrameRef
    score: float


class FrameIndex:
    def __init__(self, ws: Workspace):
        self.ws = ws

    def save_video(
        self,
        info: VideoInfo,
        frames: list[Frame],
        vectors: np.ndarray,
        *,
        embedder: str,
    ) -> str:
        if len(frames) != len(vectors):
            raise ValueError(f"帧数({len(frames)})与向量数({len(vectors)})不一致")
        video_id = make_video_id(info.path)
        np.save(self.ws.vectors_path(video_id), vectors.astype(np.float32))
        conn = self.ws.connect()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO videos"
                " (id, path, name, duration, width, height, fps, embedder, dim, frame_count, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    video_id,
                    str(info.path),
                    info.path.name,
                    info.duration,
                    info.width,
                    info.height,
                    info.fps,
                    embedder,
                    int(vectors.shape[1]) if vectors.ndim == 2 else 0,
                    len(frames),
                    _now(),
                ),
            )
            conn.execute("DELETE FROM frames WHERE video_id = ?", (video_id,))
            conn.executemany(
                "INSERT INTO frames (video_id, idx, t, path) VALUES (?, ?, ?, ?)",
                [(video_id, f.idx, f.t, str(f.path)) for f in frames],
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                (f"frames_time_basis:{video_id}", "round-up-v1"),
            )
            conn.commit()
        finally:
            conn.close()
        return video_id

    def load_vectors(self, video_id: str) -> np.ndarray:
        path = self.ws.vectors_path(video_id)
        if not path.is_file():
            raise FileNotFoundError(f"向量文件不存在：{path}")
        return np.load(path)

    def frames(self, video_id: str) -> list[FrameRef]:
        conn = self.ws.connect()
        try:
            rows = conn.execute(
                "SELECT id, video_id, idx, t, path FROM frames WHERE video_id = ? ORDER BY idx",
                (video_id,),
            ).fetchall()
            marker = conn.execute(
                "SELECT value FROM meta WHERE key = ?",
                (f"frames_time_basis:{video_id}",),
            ).fetchone()
        finally:
            conn.close()
        # 旧工作区迁移：旧版 fps 滤镜取每个输出周期的中点，却按 idx/fps 记 t
        # （整体错后半格）；新抽取用 fps=round=up 并在 meta 打标，旧库按帧间隔补 +0.5 周期。
        offset = 0.0
        if marker is None and len(rows) >= 2:
            t0, t1 = float(rows[0]["t"]), float(rows[1]["t"])
            didx = int(rows[1]["idx"]) - int(rows[0]["idx"])
            if didx > 0:
                offset = 0.5 * (t1 - t0) / didx
        return [
            FrameRef(
                id=int(r["id"]),
                video_id=str(r["video_id"]),
                idx=int(r["idx"]),
                t=float(r["t"]) + offset,
                path=Path(str(r["path"])),
            )
            for r in rows
        ]

    def get_video(self, video_id: str) -> dict | None:
        conn = self.ws.connect()
        try:
            row = conn.execute(
                "SELECT * FROM videos WHERE id = ?", (video_id,)
            ).fetchone()
        finally:
            conn.close()
        return dict(row) if row else None

    def list_videos(self) -> list[dict]:
        conn = self.ws.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM videos ORDER BY created_at DESC"
            ).fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

    def resolve_video(self, path_or_id: str) -> str:
        """接受视频路径或 video_id，返回 video_id。"""
        p = Path(path_or_id)
        if p.is_file():
            return make_video_id(p)
        row = self.get_video(path_or_id)
        if row is None:
            known = self.list_videos()
            names = (
                "、".join(str(v["name"]) for v in known[:5])
                or "（工作区里还没有任何视频）"
            )
            raise KeyError(
                f"找不到视频：{path_or_id}（先运行 cutlens analyze）。工作区现有：{names}"
            )
        return str(row["id"])

    def search(
        self, video_id: str, vector: np.ndarray, top_k: int = 8
    ) -> list[SearchHit]:
        vectors = self.load_vectors(video_id)
        frames = self.frames(video_id)
        if len(vectors) == 0:
            return []
        q = np.asarray(vector, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(q))
        if n == 0:
            raise ValueError("查询向量为零向量")
        q = q / n
        scores = vectors @ q
        order = np.argsort(-scores)[: max(1, top_k)]
        return [
            SearchHit(frame=frames[int(i)], score=float(scores[int(i)])) for i in order
        ]
