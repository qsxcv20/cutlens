"""事件流：AI 每一步动作的持久化日志，供过程界面实时回放。"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass
class Event:
    id: int
    ts: str
    step: str
    level: str
    message: str
    detail: dict[str, Any] | None = None
    evidence: list[dict[str, Any]] | None = None
    decision_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "step": self.step,
            "level": self.level,
            "message": self.message,
            "detail": self.detail,
            "evidence": self.evidence,
            "decision_id": self.decision_id,
        }


@dataclass
class EventStore:
    conn: sqlite3.Connection

    def emit(
        self,
        step: str,
        message: str,
        *,
        level: str = "info",
        detail: dict[str, Any] | None = None,
        evidence: list[dict[str, Any]] | None = None,
        decision_id: str | None = None,
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO events (ts, step, level, message, detail, evidence, decision_id)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                _now(),
                step,
                level,
                message,
                json.dumps(detail, ensure_ascii=False) if detail is not None else None,
                json.dumps(evidence, ensure_ascii=False)
                if evidence is not None
                else None,
                decision_id,
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid or 0)

    def fetch(self, since_id: int = 0, limit: int = 200) -> list[Event]:
        rows = self.conn.execute(
            "SELECT * FROM events WHERE id > ? ORDER BY id ASC LIMIT ?",
            (since_id, limit),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def fetch_tail(self, limit: int = 200) -> list[Event]:
        """最近 limit 条事件（按时间正序返回，供「最新成片/最近过程」类只读查询）。"""
        rows = self.conn.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row_to_event(r) for r in reversed(rows)]

    def count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS n FROM events").fetchone()
        return int(row["n"])

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Event:
        return Event(
            id=int(row["id"]),
            ts=str(row["ts"]),
            step=str(row["step"]),
            level=str(row["level"]),
            message=str(row["message"]),
            detail=json.loads(row["detail"]) if row["detail"] else None,
            evidence=json.loads(row["evidence"]) if row["evidence"] else None,
            decision_id=str(row["decision_id"]) if row["decision_id"] else None,
        )


@dataclass
class EventLog:
    """进程内的事件收集器，收尾时批量写入（测试用）。"""

    store: EventStore
    events: list[Event] = field(default_factory=list)
