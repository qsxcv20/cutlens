"""端到端：合成视频 → analyze → 索引/检索（无 ffmpeg 时跳过）。"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from cutlens.analyze import analyze_video
from cutlens.events import EventStore
from cutlens.index import FrameIndex
from cutlens.search import search_frames
from cutlens.workspace import Workspace


@pytest.fixture()
def fixture_video(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path / "red_red_blue.mp4"
    # 0-4s 纯红（其中 2-4s 是重复段），4-6s 纯蓝 → 触发镜头切换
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
            "color=c=red:s=320x240:d=2:r=10",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=2:r=10",
            "-filter_complex",
            "[0:v][0:v]concat=n=2:v=1:a=0[b];[b][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return out


def test_full_pipeline(tmp_path, fixture_video):
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, fixture_video, fps=1.0, embedder_name="hash")

    index = FrameIndex(ws)
    frames = index.frames(video_id)
    assert len(frames) >= 5
    assert index.load_vectors(video_id).shape[0] == len(frames)

    conn = ws.connect()
    try:
        steps = [e.step for e in EventStore(conn).fetch()]
    finally:
        conn.close()
    assert "index.done" in steps

    with pytest.raises(RuntimeError):
        search_frames(ws, video_id, query="红色画面")


def test_image_search(tmp_path, fixture_video):
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, fixture_video, fps=1.0, embedder_name="hash")
    frames = FrameIndex(ws).frames(video_id)
    hits = search_frames(ws, video_id, image=frames[0].path, top_k=3)
    assert hits
    assert hits[0].frame.idx == 0
    assert hits[0].score > 0.99
