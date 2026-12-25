"""音频导出（ASR 用）。无 ffmpeg 时跳过。"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from cutlens.analyze import analyze_video
from cutlens.audio import export_shot_audio
from cutlens.workspace import Workspace


@pytest.fixture()
def video_with_audio(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path / "talk.mp4"
    # 红 3s + 蓝 3s，配 440Hz 正弦音轨
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=320x240:d=3:r=10",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=3:r=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=6",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-shortest",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return out


def test_export_shot_audio(tmp_path, video_with_audio):
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, video_with_audio, fps=1.0, embedder_name="hash")
    clips = export_shot_audio(ws, video_id)
    assert clips, "有音轨应导出音频片段"
    for c in clips:
        assert c.path.endswith(".wav")
        from pathlib import Path

        assert Path(c.path).is_file() and Path(c.path).stat().st_size > 0


def test_export_no_audio(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    ws = Workspace(tmp_path / "ws").ensure()
    out = tmp_path / "mute.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=64x64:d=1:r=10",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    video_id = analyze_video(ws, out, fps=1.0, embedder_name="hash")
    assert export_shot_audio(ws, video_id) == []
