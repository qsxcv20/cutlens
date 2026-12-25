"""按镜头段导出音频剪辑，供 ASR 转写进场记。

这是第一遍理解的音频半边：导出 → （MiMo 用 ASR 转写）→ notes import 固化。
此后反复剪辑连"说了什么"也只翻场记。
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Any

from cutlens.index import FrameIndex
from cutlens.shots import build_shot_table
from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace

ASR_CHUNK_SEC = 88.0  # ASR 单段上限 ~90s，留余量


@dataclass
class AudioClip:
    shot_index: int
    part: int
    start_t: float
    end_t: float
    path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot": self.shot_index,
            "part": self.part,
            "start_t": self.start_t,
            "end_t": self.end_t,
            "path": self.path,
        }


def export_shot_audio(ws: Workspace, video_id: str) -> list[AudioClip]:
    """按镜头段导出 16kHz 单声道 wav（ASR 友好）；长段自动切块。无音轨则返回空。"""
    index = FrameIndex(ws)
    video = index.get_video(video_id)
    if video is None:
        raise KeyError(f"视频未入索引：{video_id}")
    source = str(video["path"])
    if not _has_audio(source):
        return []

    table = build_shot_table(ws, video_id)
    out_dir = ws.root / "audio" / video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg, _ = require_ffmpeg()

    clips: list[AudioClip] = []
    for shot in table["shots"]:
        start, end = float(shot["start_t"]), float(shot["end_t"])
        if end - start < 0.2:
            end = start + 0.2  # 单帧/过短镜头给最小窗口，避免 -to<=-ss
        parts = _split_range(start, end, ASR_CHUNK_SEC)
        for part_no, (a, b) in enumerate(parts, start=1):
            name = f"shot_{shot['index']:02d}_{part_no}.wav"
            out = out_dir / name
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    f"{a:.3f}",
                    "-to",
                    f"{b:.3f}",
                    "-i",
                    source,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(out),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"导出音频失败（shot {shot['index']}）：{proc.stderr.strip()[:300]}"
                )
            clips.append(
                AudioClip(
                    shot_index=int(shot["index"]),
                    part=part_no,
                    start_t=a,
                    end_t=b,
                    path=str(out),
                )
            )
    return clips


def _split_range(start: float, end: float, chunk: float) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    a = start
    while a < end - 1e-6:
        b = min(a + chunk, end)
        spans.append((a, b))
        a = b
    return spans or [(start, end)]


def _has_audio(path: str) -> bool:
    _, ffprobe = require_ffmpeg()
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-select_streams",
            "a",
            path,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    return proc.returncode == 0 and '"codec_type"' in proc.stdout
