"""事件流：写入、读取、持久化。"""

from __future__ import annotations

from cutlens.events import EventStore
from cutlens.workspace import Workspace


def test_emit_and_fetch_roundtrip(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    conn = ws.connect()
    try:
        ev = EventStore(conn)
        ev.emit("probe", "开始探测")
        ev.emit("decision.dedup", "剪掉一段", level="decision", detail={"k": 1})
        ev.emit("err", "出错了", level="error", evidence=[{"t": 1.0, "path": "a.jpg"}])

        events = ev.fetch()
        assert len(events) == 3
        assert events[0].step == "probe"
        assert events[1].level == "decision"
        assert events[1].detail == {"k": 1}
        assert events[2].evidence is not None
        assert events[2].evidence[0]["path"] == "a.jpg"

        only_last = ev.fetch(since_id=events[1].id)
        assert len(only_last) == 1
        assert only_last[0].id == events[2].id
        assert ev.count() == 3
    finally:
        conn.close()
