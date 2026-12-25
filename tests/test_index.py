"""索引：存取帧、向量检索。"""

from __future__ import annotations

import numpy as np

from cutlens.index import FrameIndex
from cutlens.video import Frame, VideoInfo
from cutlens.workspace import Workspace


def _fake_video(tmp_path):
    p = tmp_path / "demo.mp4"
    p.write_bytes(b"\x00")
    return VideoInfo(path=p, duration=3.0, width=64, height=64, fps=1.0)


def test_save_and_search(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    index = FrameIndex(ws)
    info = _fake_video(tmp_path)
    frames = [
        Frame(idx=i, t=float(i), path=ws.frames_path("x") / f"f{i}.jpg")
        for i in range(3)
    ]
    vectors = np.eye(3, 8, dtype=np.float32)

    video_id = index.save_video(info, frames, vectors, embedder="hash")
    saved = index.get_video(video_id)
    assert saved is not None
    assert saved["frame_count"] == 3

    loaded = index.load_vectors(video_id)
    assert loaded.shape == (3, 8)

    query = np.zeros(8, dtype=np.float32)
    query[1] = 1.0
    hits = index.search(video_id, query, top_k=2)
    assert hits[0].frame.idx == 1
    assert hits[0].score > 0.9
    assert len(hits) == 2

    assert index.resolve_video(str(info.path)) == video_id
    assert index.resolve_video(video_id) == video_id
