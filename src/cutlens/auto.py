"""一键流程：analyze → beats → 草稿计划 → lint → (render)，全程事件可见。

小白只敲一条命令；AI 导演可在此基础上改 plan 再 render。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cutlens.analyze import analyze_video
from cutlens.beats import compute_beats
from cutlens.events import EventStore
from cutlens.lint import lint_plan
from cutlens.progress import Progress, estimate_pipeline_line
from cutlens.recipes import get_recipe
from cutlens.shots import build_shot_table
from cutlens.video import probe_video
from cutlens.workspace import Workspace


def draft_plan_from_table(
    table: dict[str, Any],
    recipe_name: str = "high-energy",
) -> dict[str, Any]:
    """启发式草稿计划：删重复、去碎段、按配方裁钩子、尾巴渐隐。"""
    recipe = get_recipe(recipe_name)
    dup_spans = [
        (d["start_t"], d["end_t"]) for d in table.get("duplicate_candidates", [])
    ]

    def in_dup(t: float) -> bool:
        return any(a - 1e-6 <= t <= b + 1e-6 for a, b in dup_spans)

    segs: list[dict[str, Any]] = []
    for s in table["shots"]:
        dur = s["end_t"] - s["start_t"]
        if dur < 0.5 or in_dup(s["start_t"]):
            continue
        segs.append(
            {
                "start_t": s["start_t"],
                "end_t": s["end_t"],
                "reason": (s.get("note") or "保留镜头")[:40],
            }
        )
    if segs:
        first = segs[0]
        if first["end_t"] - first["start_t"] > recipe.hook_sec:
            first["end_t"] = first["start_t"] + recipe.hook_sec
            first["reason"] = f"钩子裁短至 {recipe.hook_sec}s：" + first["reason"]
    return {
        "video": table["video_id"],
        "intent": f"自动草稿（{recipe_name}）",
        "fade_out": recipe.fade_out_sec,
        "segments": segs,
    }


def run_auto(
    ws: Workspace,
    video_path: Path,
    *,
    fps: float = 1.0,
    recipe_name: str = "high-energy",
    render_out: Path | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    ws.ensure()
    conn = ws.connect()
    try:
        ev = EventStore(conn)
        ev.emit("auto.start", f"一键流程启动：{video_path.name}（配方 {recipe_name}）")

        show_combined = False
        if progress is not None:
            progress.reset_timer()
            try:
                info = probe_video(video_path)
                expected = max(1, round(info.duration * fps))
                progress.notice(
                    estimate_pipeline_line(
                        expected, info.duration, fps, with_storyboards=True
                    )
                )
                show_combined = True
            except Exception:  # noqa: BLE001 - 交给 analyze 报具体错
                show_combined = False
        video_id = analyze_video(
            ws,
            video_path,
            fps=fps,
            embedder_name="hash",
            progress=progress,
            show_estimate=not show_combined,
        )
        ev.emit("auto.step", "分析完成，节拍提取中")
        if progress is not None:
            progress.update("节拍提取…", force=True)
        beats_table = compute_beats(ws, video_id)
        ev.emit(
            "auto.step",
            f"节拍 {len(beats_table['beats_t'])} 个，静默 {len(beats_table['silences'])} 段；生成草稿计划",
        )

        if progress is not None:
            progress.update("镜头表 / 快切检测 / 章级故事板…", force=True)
        table = build_shot_table(ws, video_id, build_storyboards=True, progress=progress)
        plan = draft_plan_from_table(table, recipe_name)
        findings = lint_plan(plan, get_recipe(recipe_name))
        errors = [f for f in findings if f.level == "error"]
        ev.emit(
            "auto.plan",
            f"草稿计划 {len(plan['segments'])} 段，lint：{len(findings)} 项（error {len(errors)}）",
            detail={"findings": [f.to_dict() for f in findings]},
        )

        board_rows = [
            {
                "chapter": int(b["chapter"]),
                "path": str(b["path"]),
                "cells": int(b["cells"]),
            }
            for b in table.get("storyboards") or []
        ]
        result: dict[str, Any] = {
            "video_id": video_id,
            "plan": plan,
            "lint": [f.to_dict() for f in findings],
            "beats": len(beats_table["beats_t"]),
            "storyboards": board_rows,
        }

        plan_path = ws.root / "plan.json"
        if plan["segments"]:
            plan_path.write_text(
                json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            result["plan_path"] = str(plan_path)
            ev.emit(
                "auto.plan_saved",
                f"草稿计划已落盘：{plan_path}（可改后 render，或加 --render 直接出片）",
                detail={"plan_path": str(plan_path)},
            )

        if render_out is not None and plan["segments"]:
            from cutlens.render import render_plan

            made = render_plan(
                ws,
                plan,
                render_out,
                snap_beats=True,
                plan_path=plan_path,
                progress=progress,
            )
            result["output"] = str(made)
            ev.emit("auto.done", f"一键流程完成：{made}")
        else:
            ev.emit(
                "auto.done",
                "草稿已生成（未渲染）。AI 可改 plan 后运行 cutlens render，或加 --render 直接出片",
            )
            if progress is not None:
                progress.finish("auto 完成：草稿计划已落盘")
        return result
    finally:
        conn.close()
