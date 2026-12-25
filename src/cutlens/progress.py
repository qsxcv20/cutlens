"""进度与预估：长耗时命令在 stderr 打预估与单行刷新；--json 时 stdout 保持纯 JSON。

常量是本地标定速率（可调）：
- ANALYZE_FRAMES_PER_SEC：抽帧+向量化，按 mv2026 实测约 16 帧/秒；
- RENDER_SECONDS_PER_OUTPUT_SEC：渲染 1 秒成片约 0.4 秒（实测 70s 成片 13~27s）。
"""

from __future__ import annotations

import math
import sys
import time
from typing import TextIO

ANALYZE_FRAMES_PER_SEC = 16.0
RENDER_SECONDS_PER_OUTPUT_SEC = 0.4
# 批次 4 标定（圣诞 6×15s 实测 scene ≈0.02×源时长；故事板冷生成 ≈1~2s/章，含选帧探针留余量）
SCENE_DETECT_SECONDS_PER_SOURCE_SEC = 0.02
STORYBOARD_SECONDS_PER_CHAPTER = 2.0
STORYBOARD_CACHED_SECONDS_PER_CHAPTER = 0.02
CHAPTER_EST_SEC = 180.0


def _clock(sec: float) -> str:
    sec = max(0, round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


def _minutes(mins: float) -> str:
    return f"{mins:.1f}" if mins >= 0.05 else "<0.1"


def estimate_analyze_line(frames: int, duration: float, fps: float) -> str:
    frames = max(1, int(frames))
    mins = frames / ANALYZE_FRAMES_PER_SEC / 60.0
    return (
        f"将抽 {frames} 帧（时长 {duration:.1f}s × {fps:g}fps），"
        f"预计约 {_minutes(mins)} 分钟"
    )


def estimate_render_line(segments: int, duration: float) -> str:
    mins = max(0.0, duration) * RENDER_SECONDS_PER_OUTPUT_SEC / 60.0
    return (
        f"将渲染 {segments} 段（净时长 {duration:.1f}s），"
        f"预计约 {_minutes(mins)} 分钟"
    )


def estimate_chapters(duration: float, chapters: int | None = None) -> int:
    if chapters is not None:
        return max(0, int(chapters))
    return max(1, math.ceil(max(0.0, float(duration)) / CHAPTER_EST_SEC))


def estimate_scene_seconds(duration: float) -> float:
    return max(0.0, float(duration)) * SCENE_DETECT_SECONDS_PER_SOURCE_SEC


def estimate_storyboards_seconds(
    duration: float, *, chapters: int | None = None
) -> float:
    return estimate_chapters(duration, chapters) * STORYBOARD_SECONDS_PER_CHAPTER


def estimate_pipeline_line(
    frames: int,
    duration: float,
    fps: float,
    *,
    with_storyboards: bool = True,
    chapters: int | None = None,
) -> str:
    """prep/auto 总预估：analyze 抽帧 + 快切检测 + 章级故事板（含 --no-storyboard 省时）。"""
    frames = max(1, int(frames))
    analyze_sec = frames / ANALYZE_FRAMES_PER_SEC
    scene_sec = estimate_scene_seconds(duration)
    sb_sec = (
        estimate_storyboards_seconds(duration, chapters=chapters)
        if with_storyboards
        else 0.0
    )
    total_min = (analyze_sec + scene_sec + sb_sec) / 60.0
    saved_min = estimate_storyboards_seconds(duration, chapters=chapters) / 60.0
    ch = estimate_chapters(duration, chapters)
    head = (
        f"将抽 {frames} 帧（时长 {duration:.1f}s × {fps:g}fps）+ 快切检测 + "
        f"章级故事板约 {ch} 章"
    )
    if with_storyboards:
        return (
            f"{head}，预计约 {_minutes(total_min)} 分钟"
            f"（--no-storyboard 可省略故事板，约省 {_minutes(saved_min)} 分钟）"
        )
    return (
        f"{head}（已关 --no-storyboard：省约 {_minutes(saved_min)} 分钟），"
        f"预计约 {_minutes(total_min)} 分钟"
    )


def estimate_shots_line(
    duration: float, *, with_storyboards: bool = True, chapters: int | None = None
) -> str:
    """shots 阶段预估：快切检测 + 章级故事板（默认生成缓存、可关）。"""
    scene_sec = estimate_scene_seconds(duration)
    sb_sec = estimate_storyboards_seconds(duration, chapters=chapters)
    ch = estimate_chapters(duration, chapters)
    if with_storyboards:
        return (
            f"将做快切检测 + 章级故事板约 {ch} 章（默认生成并缓存；"
            f"--no-storyboard 可关、约省 {_minutes(sb_sec / 60)} 分钟），"
            f"预计约 {_minutes((scene_sec + sb_sec) / 60)} 分钟"
        )
    return (
        f"已关章级故事板（--no-storyboard）：只做快切检测，预计约 "
        f"{_minutes(scene_sec / 60)} 分钟（比默认省约 {_minutes(sb_sec / 60)} 分钟）"
    )


def estimate_storyboards_line(
    duration: float, *, chapters: int | None = None
) -> str:
    ch = estimate_chapters(duration, chapters)
    cold_min = ch * STORYBOARD_SECONDS_PER_CHAPTER / 60.0
    cached_min = ch * STORYBOARD_CACHED_SECONDS_PER_CHAPTER / 60.0
    return (
        f"将生成章级故事板约 {ch} 章（冷生成约 {_minutes(cold_min)} 分钟；"
        f"命中缓存约 {_minutes(cached_min)} 分钟）"
    )


def extract_progress_text(done: int, total: int, elapsed: float) -> str:
    total = max(1, total, done)
    done = max(0, min(done, total))
    pct = int(done * 100 / total)
    if done > 0:
        eta_sec = elapsed * max(0, total - done) / done if done < total else 0.0
    else:
        eta_sec = total / ANALYZE_FRAMES_PER_SEC
    return (
        f"抽帧 {done}/{total} ({pct}%) · 已用 {_clock(elapsed)} / 约 {_clock(eta_sec)}"
    )


class Progress:
    """stderr 单行刷新器；enabled=False（--quiet）时所有方法都是空操作。"""

    def __init__(self, enabled: bool = True, stream: TextIO | None = None):
        self.enabled = bool(enabled)
        self.stream = stream if stream is not None else sys.stderr
        self.prefix = ""
        self._start = time.monotonic()
        self._last_emit = 0.0
        self._last_len = 0
        self._line_open = False

    def elapsed(self) -> float:
        return time.monotonic() - self._start

    def reset_timer(self) -> None:
        self._start = time.monotonic()

    def notice(self, msg: str) -> None:
        """完整一行（预估/提示），先清掉未完成的刷新行。"""
        if not self.enabled:
            return
        self._clear()
        self.stream.write(msg + "\n")
        self.stream.flush()

    def update(self, msg: str, *, force: bool = False, min_interval: float = 0.2) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if not force and now - self._last_emit < min_interval:
            return
        self._last_emit = now
        full = f"{self.prefix}{msg}"
        pad = " " * max(0, self._last_len - len(full))
        self.stream.write("\r" + full + pad)
        self.stream.flush()
        self._last_len = len(full)
        self._line_open = True

    def finish(self, msg: str | None = None) -> None:
        if not self.enabled:
            return
        if msg is not None:
            full = f"{self.prefix}{msg}"
            pad = " " * max(0, self._last_len - len(full))
            self.stream.write("\r" + full + pad + "\n")
            self._line_open = False
            self._last_len = 0
            self.stream.flush()
            return
        if self._line_open:
            self.stream.write("\n")
            self.stream.flush()
            self._line_open = False
            self._last_len = 0

    def _clear(self) -> None:
        if self._line_open:
            self.stream.write("\r" + " " * self._last_len + "\r")
            self._line_open = False
            self._last_len = 0
