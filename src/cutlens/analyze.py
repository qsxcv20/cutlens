"""分析管线：探测 → 抽帧 → 向量化 → 入索引，全程发事件。"""

from __future__ import annotations

from pathlib import Path

from cutlens.embeddings import get_embedder
from cutlens.events import EventStore
from cutlens.index import FrameIndex
from cutlens.progress import Progress, estimate_analyze_line, extract_progress_text
from cutlens.video import extract_frames, probe_video
from cutlens.workspace import Workspace, make_video_id


def analyze_video(
    ws: Workspace,
    video_path: Path,
    *,
    fps: float = 1.0,
    embedder_name: str = "hash",
    progress: Progress | None = None,
    show_estimate: bool = True,
) -> str:
    ws.ensure()
    conn = ws.connect()
    try:
        ev = EventStore(conn)
        index = FrameIndex(ws)

        ev.emit("probe", f"探测视频 {video_path.name}")
        info = probe_video(video_path)
        expected = max(1, round(info.duration * fps))
        if progress is not None and show_estimate:
            progress.reset_timer()
            progress.notice(estimate_analyze_line(expected, info.duration, fps))
        ev.emit(
            "probe.done",
            f"时长 {info.duration:.1f}s · {info.width}x{info.height} · 源 {info.fps:.2f}fps",
            detail={
                "duration": info.duration,
                "width": info.width,
                "height": info.height,
                "fps": info.fps,
            },
        )

        video_id = make_video_id(info.path)
        out_dir = ws.frames_path(video_id)
        ev.emit("extract", f"按 {fps} fps 抽帧（宽 480）")

        def _on_progress(done: int, total: int) -> None:
            if progress is not None:
                progress.update(
                    extract_progress_text(done, total or expected, progress.elapsed())
                )

        try:
            frames = extract_frames(
                info.path,
                out_dir,
                fps=fps,
                total_frames=expected,
                on_progress=_on_progress if progress is not None else None,
            )
        except Exception:
            if progress is not None:
                progress.finish("抽帧失败")
            raise
        if not frames:
            ev.emit("extract.failed", "没有抽出任何帧", level="error")
            raise RuntimeError(f"未能从 {video_path} 抽出帧")
        ev.emit(
            "extract.done",
            f"共 {len(frames)} 帧，时间跨度 0.0s ~ {frames[-1].t:.1f}s",
            detail={"count": len(frames), "last_t": frames[-1].t},
        )

        embedder = get_embedder(embedder_name)
        ev.emit("embed", f"向量化后端 {embedder.name}（dim={embedder.dim}）")
        if progress is not None:
            progress.update(f"向量化 {len(frames)} 帧…", force=True)
        vectors = embedder.embed_images([f.path for f in frames])
        ev.emit(
            "embed.done",
            f"{len(vectors)} 帧已向量化，写入索引",
            detail={"dim": embedder.dim, "backend": embedder.name},
        )

        index.save_video(info, frames, vectors, embedder=embedder.name)
        ev.emit(
            "index.done",
            f"入索引完成 video_id={video_id}，可运行 cutlens shots / search",
            detail={"video_id": video_id},
        )
        if progress is not None:
            progress.finish(
                f"分析完成：{len(frames)} 帧 · 用时 {progress.elapsed():.1f}s"
            )
        return video_id
    finally:
        conn.close()
