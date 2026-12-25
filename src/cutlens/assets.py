"""素材库：转场/特效/贴纸/音乐素材的导入、检索、管理，供 AI 剪辑取用。

剪映等工具里的素材：把其素材目录整个指给 `asset import -r` 即可批量收编
（视频/图片可直接用；专有特效模板格式无法直接使用，需先在原工具里导出为视频/图片）。
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from cutlens.embeddings import get_embedder
from cutlens.events import EventStore
from cutlens.video import (
    FFmpegNotFoundError,
    VideoProbeError,
    probe_video,
    require_ffmpeg,
)
from cutlens.workspace import Workspace, make_video_id

ASSET_KINDS = ("transition", "effect", "overlay", "sticker", "music")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
AUDIO_EXTS = {".mp3", ".wav", ".aac", ".m4a", ".ogg", ".flac"}
MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass
class Asset:
    id: str
    name: str
    kind: str
    tags: list[str]
    source: str
    path: Path
    preview_path: Path | None
    embedder: str
    dim: int
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "tags": self.tags,
            "source": self.source,
            "path": str(self.path),
            "has_preview": self.preview_path is not None,
            "embedder": self.embedder,
            "dim": self.dim,
            "created_at": self.created_at,
        }


@dataclass
class AssetHit:
    asset: Asset
    score: float


def _row_to_asset(row: sqlite3.Row) -> Asset:
    return Asset(
        id=str(row["id"]),
        name=str(row["name"]),
        kind=str(row["kind"]),
        tags=json.loads(row["tags"]) if row["tags"] else [],
        source=str(row["source"]),
        path=Path(str(row["path"])),
        preview_path=Path(str(row["preview_path"])) if row["preview_path"] else None,
        embedder=str(row["embedder"]),
        dim=int(row["dim"]),
        created_at=str(row["created_at"]),
    )


def _collect_files(src: Path, *, recursive: bool) -> list[Path]:
    if src.is_file():
        return [src]
    if not src.is_dir():
        raise FileNotFoundError(f"素材路径不存在：{src}")
    it = src.rglob("*") if recursive else src.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in MEDIA_EXTS)


def _make_preview(src: Path, out_path: Path) -> Path | None:
    suffix = src.suffix.lower()
    if suffix in IMAGE_EXTS:
        shutil.copy2(src, out_path)
        return out_path
    if suffix in VIDEO_EXTS:
        ffmpeg, _ = require_ffmpeg()
        try:
            mid = max(0.0, probe_video(src).duration / 2)
        except (VideoProbeError, FFmpegNotFoundError, OSError):
            mid = 0.0
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{mid:.3f}",
                "-i",
                str(src),
                "-frames:v",
                "1",
                "-q:v",
                "4",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        return out_path if proc.returncode == 0 and out_path.is_file() else None
    return None


def import_assets(
    ws: Workspace,
    src: Path,
    *,
    kind: str,
    name: str | None = None,
    tags: list[str] | None = None,
    embedder_name: str = "hash",
    recursive: bool = False,
) -> list[Asset]:
    if kind not in ASSET_KINDS:
        raise ValueError(f"kind 只能是 {ASSET_KINDS}")
    files = _collect_files(src, recursive=recursive)
    if not files:
        raise FileNotFoundError(f"{src} 下没有可导入的媒体文件（{sorted(MEDIA_EXTS)}）")

    ws.ensure()
    conn = ws.connect()
    try:
        ev = EventStore(conn)
        embedder = get_embedder(embedder_name)
        tag_list = tags or []
        ev.emit(
            "asset.import.start",
            f"导入素材 {len(files)} 个（kind={kind}，来源 {src.name}）",
            detail={"count": len(files), "kind": kind},
        )
        imported: list[Asset] = []
        for f in files:
            aid = make_video_id(f)
            dest = ws.assets_dir / f"{aid}{f.suffix.lower()}"
            shutil.copy2(f, dest)
            preview = _make_preview(f, dest.with_suffix(".preview.jpg"))
            dim = 0
            if preview is not None:
                vec = embedder.embed_images([preview])[0]
                dim = int(vec.shape[0])
                np.save(ws.asset_vectors_dir / f"{aid}.npy", vec.astype(np.float32))
            else:
                ev.emit(
                    "asset.no_preview",
                    f"{f.name}：音频/无法预览，已入库但不参与视觉检索",
                    level="warn",
                )
            asset = Asset(
                id=aid,
                name=name if (name and len(files) == 1) else f.stem,
                kind=kind,
                tags=tag_list,
                source=str(f.resolve()),
                path=dest,
                preview_path=preview,
                embedder=embedder.name,
                dim=dim,
                created_at=_now(),
            )
            conn.execute(
                "INSERT OR REPLACE INTO assets"
                " (id, name, kind, tags, source, path, preview_path, embedder, dim, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    asset.id,
                    asset.name,
                    asset.kind,
                    json.dumps(asset.tags, ensure_ascii=False),
                    asset.source,
                    str(asset.path),
                    str(asset.preview_path) if asset.preview_path else None,
                    asset.embedder,
                    asset.dim,
                    asset.created_at,
                ),
            )
            conn.commit()
            imported.append(asset)
            ev.emit(
                "asset.imported",
                f"[{asset.kind}] {asset.name} → {asset.id}",
                detail={"asset_id": asset.id, "kind": asset.kind},
                evidence=(
                    [
                        {
                            "asset_id": asset.id,
                            "path": asset.preview_path.name,
                            "role": "preview",
                        }
                    ]
                    if asset.preview_path
                    else None
                ),
            )
        ev.emit("asset.import.done", f"素材入库完成：{len(imported)} 个")
        return imported
    finally:
        conn.close()


def list_assets(ws: Workspace, kind: str | None = None) -> list[Asset]:
    conn = ws.connect()
    try:
        if kind:
            rows = conn.execute(
                "SELECT * FROM assets WHERE kind = ? ORDER BY created_at", (kind,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM assets ORDER BY created_at").fetchall()
        return [_row_to_asset(r) for r in rows]
    finally:
        conn.close()


def get_asset(ws: Workspace, asset_id: str) -> Asset | None:
    conn = ws.connect()
    try:
        row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        return _row_to_asset(row) if row else None
    finally:
        conn.close()


def remove_asset(ws: Workspace, asset_id: str) -> bool:
    asset = get_asset(ws, asset_id)
    if asset is None:
        return False
    conn = ws.connect()
    try:
        conn.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
        conn.commit()
        EventStore(conn).emit("asset.removed", f"素材已移除 {asset.name}（{asset_id}）")
    finally:
        conn.close()
    for p in (asset.path, asset.preview_path, ws.asset_vectors_dir / f"{asset_id}.npy"):
        if p is not None and p.is_file():
            p.unlink()
    return True


def search_assets(
    ws: Workspace,
    *,
    query: str | None = None,
    image: Path | None = None,
    kind: str | None = None,
    embedder_name: str = "hash",
    top_k: int = 8,
) -> list[AssetHit]:
    """文本/图片 → 素材 top-k。只能检索与查询同后端入库的素材。"""
    embedder = get_embedder(embedder_name)
    assets = [
        a for a in list_assets(ws, kind) if a.embedder == embedder.name and a.dim > 0
    ]
    if not assets:
        raise KeyError(
            f"没有 embedder={embedder.name} 的可视素材可检索"
            + (f"（kind={kind}）" if kind else "")
        )

    conn = ws.connect()
    try:
        ev = EventStore(conn)
        if image is not None:
            ev.emit("asset.search", f"以图搜素材：{image.name}")
            qvec = embedder.embed_images([image])[0]
        elif query is not None:
            ev.emit("asset.search", f"文本搜素材：「{query}」")
            qvec = embedder.embed_text(query)
            if qvec is None:
                raise RuntimeError(
                    f"embedder={embedder.name} 不支持文本查询；"
                    "用 --embedder clip 重新导入素材后可文本检索"
                )
        else:
            raise ValueError("必须提供 query 或 image")

        mat = np.stack(
            [np.load(ws.asset_vectors_dir / f"{a.id}.npy") for a in assets]
        ).astype(np.float32)
        scores = mat @ (qvec / max(float(np.linalg.norm(qvec)), 1e-9))
        order = np.argsort(-scores)[: max(1, top_k)]
        hits = [
            AssetHit(asset=assets[int(i)], score=float(scores[int(i)])) for i in order
        ]
        ev.emit(
            "asset.search.done",
            f"命中 {len(hits)} 个素材，最高相似度 {hits[0].score:.3f}"
            if hits
            else "无命中",
            evidence=[
                {
                    "asset_id": h.asset.id,
                    "path": h.asset.preview_path.name if h.asset.preview_path else None,
                    "score": h.score,
                    "role": "asset",
                }
                for h in hits[:4]
            ],
        )
        return hits
    finally:
        conn.close()
