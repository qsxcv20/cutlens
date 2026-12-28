"""读图计量：AI 读完拼图/单帧后批量记一笔（本地 0 token），供 scorecard 算真实读图数。

AI 的 read_image 是外部工具，cutlens 看不到；验收试剪时可用
`cutlens read-log <已读图路径...> -w <ws>` 把这一批读过的图记成 read.image 事件。
未记账时读图数为 0，不代表真的没读图——scorecard/bill 会明确标出「未记录 read.image」。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cutlens.events import EventStore
from cutlens.workspace import Workspace

READ_LOG_PATHS = "<拼图/单帧路径...>"


def read_log_command(ws: Workspace) -> str:
    """可直接照抄的 read-log 命令示例（带当前工作区）。"""
    return f'cutlens read-log {READ_LOG_PATHS} -w "{ws.root}"'


def classify_read_path(ws: Workspace, path: Path) -> str:
    try:
        rp = path.resolve()
    except OSError:
        rp = path
    for kind, base in (("sheet", ws.root / "sheets"), ("frame", ws.root / "frames")):
        try:
            rp.relative_to(base.resolve())
            return kind
        except (OSError, ValueError):
            continue
    if "_ch" in path.stem and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        return "sheet"
    if path.name.startswith("frame_"):
        return "frame"
    return "other"


def read_meter(
    ws: Workspace,
    *,
    available_sheets: int = 0,
    available_single_frames: int = 0,
) -> dict[str, Any]:
    """汇总 read.image 自报读图账；无事件时明确标未记录（0 不代表真没读图）。"""
    conn = ws.connect()
    try:
        rows = conn.execute(
            "SELECT detail FROM events WHERE step = 'read.image' ORDER BY id"
        ).fetchall()
    finally:
        conn.close()
    counts = {"sheet": 0, "frame": 0, "other": 0}
    distinct: set[str] = set()
    for r in rows:
        try:
            detail = json.loads(r["detail"]) if r["detail"] else {}
        except (TypeError, ValueError):
            detail = {}
        if not isinstance(detail, dict):
            detail = {}
        kind = str(detail.get("kind") or "other")
        if kind not in counts:
            kind = "other"
        counts[kind] += 1
        path = str(detail.get("path") or "")
        if path:
            distinct.add(path)
    total = len(rows)
    measured = total > 0
    command = read_log_command(ws)
    if measured:
        status = "已记录 read.image"
        note = "自报读图账（cutlens read-log 的 read.image 事件；非平台 usage 实测）"
    else:
        status = "未记录 read.image"
        note = (
            "未记录 read.image：read-log 未记账，0 不代表真没读图；"
            f"记账用 {command}（本地 0 token）"
        )
    return {
        "measured": measured,
        "status": status,
        "recorded": total,
        "images_read": total,
        "sheet_reads": counts["sheet"],
        "frame_reads": counts["frame"],
        "other_reads": counts["other"],
        "distinct_images": len(distinct),
        "available_sheets": int(available_sheets or 0),
        "available_single_frames": int(available_single_frames or 0),
        "read_log_command": command,
        "note": note,
    }


def record_reads(
    ws: Workspace,
    paths: Sequence[str | Path],
    *,
    kind: str | None = None,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    conn = ws.connect()
    try:
        ev = EventStore(conn)
        for raw in paths:
            p = Path(str(raw))
            k = kind or classify_read_path(ws, p)
            exists = p.is_file()
            ev.emit(
                "read.image",
                f"读图：{k} {p.name}",
                detail={"kind": k, "path": str(p), "exists": exists},
            )
            records.append({"kind": k, "path": str(p), "exists": exists})
    finally:
        conn.close()
    return {
        "schema_version": 1,
        "recorded": len(records),
        "sheets": sum(1 for r in records if r["kind"] == "sheet"),
        "frames": sum(1 for r in records if r["kind"] == "frame"),
        "other": sum(1 for r in records if r["kind"] == "other"),
        "records": records,
    }
