"""场记（语义固化）：AI 第一遍读懂视频后，把每段的理解写成笔记固化入库。

这是"反复剪辑不重复花钱"的核心：理解只发生一次，之后所有剪辑迭代都翻这份笔记，
不再看视频、不再调模型重读。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cutlens.workspace import Workspace


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass
class Note:
    video_id: str
    shot_index: int
    start_t: float
    end_t: float
    text: str
    audio: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot": self.shot_index,
            "start_t": self.start_t,
            "end_t": self.end_t,
            "text": self.text,
            "audio": self.audio,
            "updated_at": self.updated_at,
        }


@dataclass
class ChapterNote:
    video_id: str
    chapter_index: int
    start_t: float
    end_t: float
    text: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chapter": self.chapter_index,
            "start_t": self.start_t,
            "end_t": self.end_t,
            "text": self.text,
            "updated_at": self.updated_at,
        }


class NoteError(ValueError):
    pass


def import_notes(ws: Workspace, video_id: str, entries: list[dict[str, Any]]) -> int:
    """批量写入场记（镜头级 + 章级）。条目格式：
    镜头级 {"shot": 1, "start_t": 0.0, "end_t": 3.0, "text": "画面理解", "audio": "语音转写（可选）"}
    章级   {"chapter": 1, "start_t": 0.0, "end_t": 60.0, "text": "本章摘要"}
    shot 或 (start_t, end_t) 二选一；text 必填（画面理解），audio 选填（ASR 转写）。
    """
    if not entries:
        raise NoteError("场记条目为空")
    ws.ensure()
    conn = ws.connect()
    try:
        # 边界用**镜头数**（场记挂镜头号，不是帧号）——灰区静默收货会复活（产品返工#3）
        from cutlens.shots import build_shot_table

        try:
            shot_count = len(build_shot_table(ws, video_id)["shots"])
        except KeyError as e:
            raise NoteError(
                f"视频未入索引：{video_id}（先运行 cutlens analyze）"
            ) from e
        for i, e in enumerate(entries):
            if not isinstance(e, dict):
                raise NoteError(f"第 {i + 1} 条必须是对象")
            text = str(e.get("text", "")).strip()
            if not text:
                raise NoteError(f"第 {i + 1} 条缺少 text（AI 的理解描述）")
            if "chapter" in e:
                chapter_index = int(e["chapter"])
                if chapter_index < 1:
                    raise NoteError(
                        f"第 {i + 1} 条 chapter 必须 ≥1（收到 {chapter_index}）"
                    )
                start_t = float(e.get("start_t", -1.0))
                end_t = float(e.get("end_t", -1.0))
                conn.execute(
                    "INSERT INTO chapter_notes (video_id, chapter_index, start_t, end_t, text, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT (video_id, chapter_index) DO UPDATE SET"
                    " start_t=excluded.start_t, end_t=excluded.end_t,"
                    " text=excluded.text, updated_at=excluded.updated_at",
                    (video_id, chapter_index, start_t, end_t, text, _now()),
                )
                continue
            audio = str(e.get("audio", "")).strip()
            if "shot" in e:
                shot_index = int(e["shot"])
                start_t = float(e.get("start_t", -1.0))
                end_t = float(e.get("end_t", -1.0))
            elif "start_t" in e and "end_t" in e:
                shot_index = int(e.get("shot", i + 1))
                start_t = float(e["start_t"])
                end_t = float(e["end_t"])
            else:
                raise NoteError(f"第 {i + 1} 条需要 shot/chapter 或 start_t/end_t")
            if shot_count and not (1 <= shot_index <= shot_count):
                raise NoteError(
                    f"第 {i + 1} 条 shot={shot_index} 越界（该视频共 {shot_count} 个镜头，"
                    f"合法范围 1~{shot_count}）——写进去也永远不会出现在镜头表"
                )
            conn.execute(
                "INSERT INTO notes (video_id, shot_index, start_t, end_t, text, audio, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (video_id, shot_index) DO UPDATE SET"
                " start_t=excluded.start_t, end_t=excluded.end_t,"
                " text=excluded.text, audio=excluded.audio, updated_at=excluded.updated_at",
                (video_id, shot_index, start_t, end_t, text, audio, _now()),
            )
        conn.commit()
        return len(entries)
    finally:
        conn.close()


def import_notes_file(ws: Workspace, video_id: str, path: Path) -> int:
    # utf-8-sig：容忍 PowerShell 等工具写出的 BOM 头
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        data = data.get("notes")
    if not isinstance(data, list):
        raise NoteError("场记文件必须是数组，或含 notes 数组的对象")
    return import_notes(ws, video_id, data)


def get_notes(ws: Workspace, video_id: str) -> list[Note]:
    conn = ws.connect()
    try:
        rows = conn.execute(
            "SELECT * FROM notes WHERE video_id = ? ORDER BY shot_index", (video_id,)
        ).fetchall()
    finally:
        conn.close()
    return [
        Note(
            video_id=str(r["video_id"]),
            shot_index=int(r["shot_index"]),
            start_t=float(r["start_t"]),
            end_t=float(r["end_t"]),
            text=str(r["text"]),
            audio=str(r["audio"] or ""),
            updated_at=str(r["updated_at"]),
        )
        for r in rows
    ]


def get_chapter_notes(ws: Workspace, video_id: str) -> list[ChapterNote]:
    conn = ws.connect()
    try:
        rows = conn.execute(
            "SELECT * FROM chapter_notes WHERE video_id = ? ORDER BY chapter_index",
            (video_id,),
        ).fetchall()
    finally:
        conn.close()
    return [
        ChapterNote(
            video_id=str(r["video_id"]),
            chapter_index=int(r["chapter_index"]),
            start_t=float(r["start_t"]),
            end_t=float(r["end_t"]),
            text=str(r["text"]),
            updated_at=str(r["updated_at"]),
        )
        for r in rows
    ]


def list_noted_videos(ws: Workspace) -> list[dict[str, Any]]:
    """列出已有场记的视频及条数（按入库时间倒序）。"""
    conn = ws.connect()
    try:
        rows = conn.execute(
            "SELECT v.id AS video_id, v.name, v.duration,"
            " (SELECT COUNT(*) FROM notes n WHERE n.video_id = v.id) AS shot_count,"
            " (SELECT COUNT(*) FROM chapter_notes c WHERE c.video_id = v.id) AS chapter_count"
            " FROM videos v ORDER BY v.created_at DESC, v.id"
        ).fetchall()
    finally:
        conn.close()
    out: list[dict[str, Any]] = []
    for r in rows:
        shot_count = int(r["shot_count"] or 0)
        chapter_count = int(r["chapter_count"] or 0)
        if shot_count + chapter_count == 0:
            continue
        out.append(
            {
                "video_id": str(r["video_id"]),
                "name": str(r["name"]),
                "duration": float(r["duration"]),
                "shot_count": shot_count,
                "chapter_count": chapter_count,
                "count": shot_count + chapter_count,
            }
        )
    return out


def notes_payload(ws: Workspace, video_id: str) -> dict[str, Any]:
    """一个视频的全部场记（镜头级 + 章级），供 notes show/list --json 复用。"""
    conn = ws.connect()
    try:
        row = conn.execute(
            "SELECT name, duration FROM videos WHERE id = ?", (video_id,)
        ).fetchone()
    finally:
        conn.close()
    shots = [n.to_dict() for n in get_notes(ws, video_id)]
    chapters = [c.to_dict() for c in get_chapter_notes(ws, video_id)]
    return {
        "video_id": video_id,
        "name": str(row["name"]) if row else "",
        "duration": float(row["duration"]) if row else 0.0,
        "count": len(shots) + len(chapters),
        "shot_count": len(shots),
        "chapter_count": len(chapters),
        "shots": shots,
        "chapters": chapters,
    }


def format_notes_text(payload: dict[str, Any]) -> str:
    """把 notes_payload 排成紧凑可读文本（一镜一行 / 一章一行）。"""
    lines = [
        (
            f"场记：{payload.get('name') or payload['video_id']}（{payload['video_id']}）· "
            f"镜头 {payload['shot_count']} 条 · 章级 {payload['chapter_count']} 条"
        )
    ]
    for n in payload["shots"]:
        audio = f" ｜语音：{n['audio']}" if n.get("audio") else ""
        lines.append(
            f"  #{n['shot']}  [{float(n['start_t']):.2f}–{float(n['end_t']):.2f}s]  "
            f"{n['text']}{audio}"
        )
    for c in payload["chapters"]:
        lines.append(
            f"  [章 {c['chapter']}]  [{float(c['start_t']):.2f}–{float(c['end_t']):.2f}s]  "
            f"{c['text']}"
        )
    if payload["count"] == 0:
        lines.append("  （该视频暂无场记：先写场记 JSON 再 notes import）")
    return "\n".join(lines)


def clear_notes(ws: Workspace, video_id: str) -> int:
    conn = ws.connect()
    try:
        cur = conn.execute("DELETE FROM notes WHERE video_id = ?", (video_id,))
        cur2 = conn.execute("DELETE FROM chapter_notes WHERE video_id = ?", (video_id,))
        conn.commit()
        return int(cur.rowcount or 0) + int(cur2.rowcount or 0)
    finally:
        conn.close()
