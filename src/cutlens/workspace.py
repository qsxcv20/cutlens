"""工作区：SQLite 元数据 + 帧目录 + 向量文件。"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    name TEXT NOT NULL,
    duration REAL NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    fps REAL NOT NULL,
    embedder TEXT NOT NULL,
    dim INTEGER NOT NULL,
    frame_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    t REAL NOT NULL,
    path TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_frames_video ON frames (video_id, idx);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    step TEXT NOT NULL,
    level TEXT NOT NULL,
    message TEXT NOT NULL,
    detail TEXT,
    evidence TEXT,
    decision_id TEXT
);
CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL,
    path TEXT NOT NULL,
    preview_path TEXT,
    embedder TEXT NOT NULL,
    dim INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assets_kind ON assets (kind, embedder);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    shot_index INTEGER NOT NULL,
    start_t REAL NOT NULL,
    end_t REAL NOT NULL,
    text TEXT NOT NULL,
    audio TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE (video_id, shot_index)
);
CREATE INDEX IF NOT EXISTS idx_notes_video ON notes (video_id);
CREATE TABLE IF NOT EXISTS chapter_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    chapter_index INTEGER NOT NULL,
    start_t REAL NOT NULL,
    end_t REAL NOT NULL,
    text TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (video_id, chapter_index)
);
CREATE INDEX IF NOT EXISTS idx_chapter_notes_video ON chapter_notes (video_id);
CREATE TABLE IF NOT EXISTS cases (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    recipe TEXT NOT NULL DEFAULT '',
    plan TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS verdicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    choice TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scene_cuts (
    video_id TEXT NOT NULL,
    t REAL NOT NULL,
    PRIMARY KEY (video_id, t)
);
CREATE TABLE IF NOT EXISTS scene_cut_runs (
    video_id TEXT PRIMARY KEY,
    threshold REAL NOT NULL,
    detected_at TEXT NOT NULL,
    count INTEGER NOT NULL,
    source_mtime REAL
);
"""


def make_video_id(path: Path) -> str:
    """视频 ID = 绝对路径的 SHA-1 前 12 位，同一文件重复分析可覆盖。"""
    key = str(path.resolve()).lower()
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


class Workspace:
    def __init__(self, root: Path):
        self.root = root

    @property
    def db_path(self) -> Path:
        return self.root / "cutlens.sqlite"

    @property
    def frames_dir(self) -> Path:
        return self.root / "frames"

    @property
    def vectors_dir(self) -> Path:
        return self.root / "vectors"

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    @property
    def asset_vectors_dir(self) -> Path:
        return self.root / "vectors" / "assets"

    def ensure(self) -> Workspace:
        self.root.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.vectors_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.asset_vectors_dir.mkdir(parents=True, exist_ok=True)
        conn = self.connect()
        conn.close()
        return self

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        # 旧库迁移：notes.audio 列
        try:
            conn.execute("ALTER TABLE notes ADD COLUMN audio TEXT NOT NULL DEFAULT ''")
            conn.commit()
        except sqlite3.OperationalError:
            pass
        return conn

    def vectors_path(self, video_id: str) -> Path:
        return self.vectors_dir / f"{video_id}.npy"

    def frames_path(self, video_id: str) -> Path:
        return self.frames_dir / video_id
