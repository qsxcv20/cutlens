"""读图计量：AI 读完拼图/单帧后批量记一笔（本地 0 token），供 scorecard 算真实读图数。

AI 的 read_image 是外部工具，cutlens 看不到；验收试剪时可用
`cutlens read-log <已读图路径...> -w <ws>` 把这一批读过的图记成 read.image 事件。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cutlens.events import EventStore
from cutlens.workspace import Workspace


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
