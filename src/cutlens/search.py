"""语义检索：文本/图片 → 向量 → 帧 top-k，全程发事件。"""

from __future__ import annotations

from pathlib import Path

from cutlens.embeddings import get_embedder
from cutlens.events import EventStore
from cutlens.index import FrameIndex, SearchHit
from cutlens.workspace import Workspace


def search_frames(
    ws: Workspace,
    video_id: str,
    *,
    query: str | None = None,
    image: Path | None = None,
    top_k: int = 8,
) -> list[SearchHit]:
    index = FrameIndex(ws)
    video = index.get_video(video_id)
    if video is None:
        raise KeyError(f"视频未入索引：{video_id}")
    embedder_name = str(video["embedder"])
    embedder = get_embedder(embedder_name)

    conn = ws.connect()
    try:
        ev = EventStore(conn)
        if image is not None:
            ev.emit("search", f"以图搜帧：{image.name}")
            qvec = embedder.embed_images([image])[0]
            query_desc = f"image:{image.name}"
        elif query is not None:
            ev.emit("search", f"文本检索：「{query}」")
            qvec = embedder.embed_text(query)
            if qvec is None:
                ev.emit(
                    "search.unsupported",
                    f"当前向量后端 {embedder_name} 不支持文本查询，需用 clip 后端重新 analyze",
                    level="error",
                )
                raise RuntimeError(
                    f"embedder={embedder_name} 不支持文本查询；"
                    "请用 --embedder clip 重新 analyze 后再检索"
                )
            query_desc = query
        else:
            raise ValueError("必须提供 query 或 image")

        hits = index.search(video_id, qvec, top_k=top_k)
        ev.emit(
            "search.done",
            f"命中 {len(hits)} 个片段，最高相似度 {hits[0].score:.3f}"
            if hits
            else "无命中",
            detail={"query": query_desc, "top_k": top_k},
            evidence=[
                {
                    "frame_id": h.frame.id,
                    "video_id": h.frame.video_id,
                    "t": h.frame.t,
                    "path": h.frame.path.name,
                    "score": h.score,
                }
                for h in hits[:4]
            ],
        )
        return hits
    finally:
        conn.close()
