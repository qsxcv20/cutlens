"""prep：多源入库一条龙（analyze → beats → 镜头表 → 音频导出），把逐视频往返压成一次。

每个视频返回一行摘要（video_id / 时长 / 帧数 / 镜头数 / 节拍数 / 音频片段数），
AI 拿到摘要后只在需要时下钻；已入索引的视频不重复分析（幂等、快）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cutlens.analyze import analyze_video
from cutlens.audio import export_shot_audio
from cutlens.beats import compute_beats
from cutlens.index import FrameIndex
from cutlens.progress import (
    Progress,
    estimate_pipeline_line,
    estimate_shots_line,
)
from cutlens.shots import build_shot_table
from cutlens.video import probe_video
from cutlens.workspace import Workspace, make_video_id


def prep_video(
    ws: Workspace,
    video_path: Path,
    *,
    fps: float = 1.0,
    with_audio: bool = True,
    with_storyboards: bool = True,
    progress: Progress | None = None,
) -> dict[str, Any]:
    if not video_path.is_file():
        raise FileNotFoundError(f"视频不存在：{video_path}")
    ws.ensure()
    index = FrameIndex(ws)
    vid = make_video_id(video_path)
    analyzed = False
    row0 = index.get_video(vid)
    show_combined = False
    if row0 is None:
        if progress is not None:
            progress.reset_timer()
            try:
                info = probe_video(video_path)
                expected = max(1, round(info.duration * fps))
                progress.notice(
                    estimate_pipeline_line(
                        expected,
                        info.duration,
                        fps,
                        with_storyboards=with_storyboards,
                    )
                )
                show_combined = True
            except Exception:  # noqa: BLE001 - 探测失败交给 analyze 报具体错
                show_combined = False
        vid = analyze_video(
            ws,
            video_path,
            fps=fps,
            embedder_name="hash",
            progress=progress,
            show_estimate=not show_combined,
        )
        analyzed = True
    else:
        if progress is not None:
            progress.reset_timer()
            progress.notice(
                estimate_shots_line(
                    float(row0.get("duration") or 0.0),
                    with_storyboards=with_storyboards,
                )
            )
            progress.notice(f"已入库，跳过分析：{video_path.name}（{vid}）")
    if progress is not None:
        progress.update(
            f"节拍 / 镜头表 / 章级故事板 / 音频导出：{video_path.name}…", force=True
        )
    beats = compute_beats(ws, vid)
    table = build_shot_table(
        ws, vid, build_storyboards=with_storyboards, progress=progress
    )
    clips = export_shot_audio(ws, vid) if with_audio else []
    row = index.get_video(vid) or {}
    return {
        "video_id": vid,
        "name": str(row.get("name") or video_path.name),
        "duration": round(float(row.get("duration") or 0.0), 3),
        "frame_count": int(row.get("frame_count") or 0),
        "shots": len(table["shots"]),
        "beats": len(beats["beats_t"]),
        "silences": len(beats["silences"]),
        "audio_clips": len(clips),
        "analyzed": analyzed,
        "frames_dir": str(ws.frames_path(vid).resolve()),
        "scene_cuts": len(table.get("scene_cuts_t") or []),
        "storyboards": [
            {
                "chapter": int(b["chapter"]),
                "path": str(b["path"]),
                "cells": int(b["cells"]),
            }
            for b in table.get("storyboards") or []
        ],
    }


def prep_many(
    ws: Workspace,
    paths: list[Path],
    *,
    fps: float = 1.0,
    with_audio: bool = True,
    with_storyboards: bool = True,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """逐个处理；单个失败不拖垮整批，错误收集在 errors 里。"""
    videos: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    n = len(paths)
    for i, p in enumerate(paths, start=1):
        if progress is not None:
            progress.reset_timer()
            progress.prefix = f"[{i}/{n}] "
        try:
            info = prep_video(
                ws,
                p,
                fps=fps,
                with_audio=with_audio,
                with_storyboards=with_storyboards,
                progress=progress,
            )
            videos.append(info)
            if progress is not None:
                progress.finish(
                    f"入库完成：{info['name']} · {info['shots']} 镜 · "
                    f"{info['beats']} 拍 · 音频 {info['audio_clips']} 段"
                )
        except Exception as e:  # noqa: BLE001 - 批处理要把单个失败报给调用方
            errors.append({"path": str(p), "error": str(e)})
            if progress is not None:
                progress.finish(f"入库失败：{p.name} · {e}")
    if progress is not None:
        progress.prefix = ""
    return {"ok": not errors, "videos": videos, "errors": errors}
