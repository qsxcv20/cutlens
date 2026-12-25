"""ffmpeg 封装：探测视频、按 fps 抽帧。"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


class FFmpegNotFoundError(RuntimeError):
    pass


class VideoProbeError(RuntimeError):
    pass


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    duration: float
    width: int
    height: int
    fps: float


@dataclass(frozen=True)
class Frame:
    idx: int
    t: float
    path: Path


def require_ffmpeg() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise FFmpegNotFoundError(
            "未找到 ffmpeg/ffprobe，请先安装并加入 PATH（Windows 可用 winget install ffmpeg）"
        )
    return ffmpeg, ffprobe


def probe_video(path: Path) -> VideoInfo:
    _, ffprobe = require_ffmpeg()
    if not path.is_file():
        raise VideoProbeError(f"视频不存在：{path}")
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        raise VideoProbeError(f"ffprobe 失败：{proc.stderr.strip()[:400]}")
    data = json.loads(proc.stdout)
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    if not streams:
        raise VideoProbeError(f"文件中没有视频流：{path}")
    s = streams[0]
    duration = float(data.get("format", {}).get("duration") or s.get("duration") or 0.0)
    rate = str(s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1")
    if "/" in rate:
        num, den = rate.split("/", 1)
        fps = float(num) / float(den) if float(den) != 0 else 0.0
    else:
        fps = float(rate or 0.0)
    return VideoInfo(
        path=path.resolve(),
        duration=duration,
        width=int(s.get("width") or 0),
        height=int(s.get("height") or 0),
        fps=fps,
    )


def extract_frames(
    path: Path,
    out_dir: Path,
    *,
    fps: float = 1.0,
    width: int = 480,
    total_frames: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[Frame]:
    ffmpeg, _ = require_ffmpeg()
    if fps <= 0:
        raise ValueError("fps 必须大于 0")
    out_dir.mkdir(parents=True, exist_ok=True)
    # 重分析必须清掉旧帧：否则残留帧混入 glob，时间轴被污染（架构师#2）
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()
    pattern = out_dir / "frame_%06d.jpg"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-vf",
        f"fps={fps}:round=up,scale={width}:-2",
        "-q:v",
        "4",
    ]
    if on_progress is None:
        proc = subprocess.run(
            [*cmd, str(pattern)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            raise VideoProbeError(f"ffmpeg 抽帧失败：{proc.stderr.strip()[:400]}")
    else:
        cmd += ["-progress", "pipe:1", "-nostats", str(pattern)]
        popen = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert popen.stdout is not None and popen.stderr is not None
        total = int(total_frames or 0)
        last_seen = -1
        try:
            for raw in popen.stdout:
                line = raw.strip()
                if not line.startswith("frame="):
                    continue
                try:
                    n = int(line.split("=", 1)[1])
                except ValueError:
                    continue
                if n != last_seen:
                    last_seen = n
                    on_progress(n, total)
            stderr_text = popen.stderr.read()
            rc = popen.wait()
        finally:
            if popen.poll() is None:
                popen.kill()
        if rc != 0:
            raise VideoProbeError(f"ffmpeg 抽帧失败：{stderr_text.strip()[:400]}")
    frames: list[Frame] = []
    for f in sorted(out_dir.glob("frame_*.jpg")):
        idx = int(f.stem.split("_")[1]) - 1  # ffmpeg 输出编号从 1 开始
        frames.append(Frame(idx=idx, t=idx / fps, path=f))
    return frames
