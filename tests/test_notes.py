"""场记（语义固化）：写入、镜头表回读。"""

from __future__ import annotations

import json

import pytest

from cutlens.notes import (
    NoteError,
    clear_notes,
    get_chapter_notes,
    get_notes,
    import_notes,
    import_notes_file,
)
from cutlens.shots import build_shot_table, format_shot_table_md
from cutlens.workspace import Workspace


def _fake_analyze(ws, tmp_path):
    """不跑 ffmpeg，直接塞最小索引数据。"""
    import numpy as np

    from cutlens.index import FrameIndex
    from cutlens.video import Frame, VideoInfo

    p = tmp_path / "v.mp4"
    p.write_bytes(b"\x00")
    info = VideoInfo(path=p, duration=0.3, width=8, height=8, fps=1.0)
    frames = []
    frame_dir = ws.frames_path("vidX")
    frame_dir.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        fp = frame_dir / f"f{i}.jpg"
        fp.write_bytes(b"\xff\xd8\xff\xd9")
        # 0.1s 间距：出点修正后每镜 0.1s，可测碎片折叠（<0.3s）
        frames.append(Frame(idx=i, t=i * 0.1, path=fp))
    vecs = np.eye(3, 8, dtype=np.float32)
    return FrameIndex(ws).save_video(info, frames, vecs, embedder="hash")


def test_import_and_read_notes(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = _fake_analyze(ws, tmp_path)

    n = import_notes(
        ws,
        video_id,
        [
            {
                "shot": 1,
                "start_t": 0.0,
                "end_t": 1.0,
                "text": "开场：红色空镜",
                "audio": "你好，这是开场",
            },
            {"shot": 2, "start_t": 1.0, "end_t": 2.0, "text": "递围巾特写"},
        ],
    )
    assert n == 2
    notes = get_notes(ws, video_id)
    assert [x.text for x in notes] == ["开场：红色空镜", "递围巾特写"]
    assert notes[0].audio == "你好，这是开场"
    assert notes[1].audio == ""

    # 同 shot 覆盖更新
    import_notes(
        ws, video_id, [{"shot": 2, "text": "递围巾特写（修正）", "audio": "给你"}]
    )
    notes = get_notes(ws, video_id)
    assert notes[1].text == "递围巾特写（修正）"
    assert notes[1].audio == "给你"

    table = build_shot_table(ws, video_id)
    assert table["shots"][0]["note"] == "开场：红色空镜"
    assert table["shots"][0]["audio"] == "你好，这是开场"
    md = format_shot_table_md(table)
    assert "场记：开场：红色空镜" in md
    assert "语音：你好，这是开场" in md

    assert clear_notes(ws, video_id) == 2
    assert get_notes(ws, video_id) == []


def test_import_file_and_validation(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = _fake_analyze(ws, tmp_path)

    f = tmp_path / "notes.json"
    f.write_text(
        json.dumps({"notes": [{"shot": 1, "text": "片段A"}]}), encoding="utf-8"
    )
    assert import_notes_file(ws, video_id, f) == 1

    with pytest.raises(NoteError):
        import_notes(ws, video_id, [{"shot": 1}])
    with pytest.raises(NoteError):
        import_notes(ws, video_id, [])
    with pytest.raises(NoteError):
        import_notes(ws, video_id, [{"text": "缺 shot"}])


def test_chapter_notes_two_level(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = _fake_analyze(ws, tmp_path)

    n = import_notes(
        ws,
        video_id,
        [
            {"chapter": 1, "start_t": 0.0, "end_t": 2.0, "text": "第一章：开场铺垫"},
            {"shot": 1, "text": "红色空镜"},
        ],
    )
    assert n == 2
    chs = get_chapter_notes(ws, video_id)
    assert len(chs) == 1
    assert chs[0].text == "第一章：开场铺垫"

    table = build_shot_table(ws, video_id)
    assert table["chapters"], "应有章节层"
    assert table["chapters"][0]["summary"] == "第一章：开场铺垫"
    assert table["shots"][0]["chapter"] == table["chapters"][0]["index"]
    md = format_shot_table_md(table)
    assert "## 章节" in md
    assert "摘要：第一章：开场铺垫" in md

    assert clear_notes(ws, video_id) == 2
    assert get_chapter_notes(ws, video_id) == []


def test_fold_fragments_and_short_placeholder(tmp_path):
    """展示层：<0.3s 镜头并入前镜；章摘要缺省「（待写）」。JSON 索引保持独立。"""
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = _fake_analyze(ws, tmp_path)  # 3 帧正交向量 → 3 个 0.0s 镜头

    import_notes(
        ws,
        video_id,
        [{"shot": 2, "text": "中间帧的说明"}],
    )
    table = build_shot_table(ws, video_id)
    assert len(table["shots"]) == 3, "JSON 索引必须保持独立（notes 按索引对齐）"
    assert table["shots"][1]["note"] == "中间帧的说明"

    md = format_shot_table_md(table)
    assert "摘要：（待写）" in md
    assert "（缺——" not in md
    assert "／碎片：" in md, "0.0s 碎片应折叠并入前镜"
    assert md.count("代表帧") == 1, "md 展示应只剩 1 条镜头行（其余折叠）"
    # 占位行必须原位紧跟前镜（行序与 # 号对应，产品返工#4）
    assert "#2〔碎片并入 #1〕" in md
    assert "#3〔碎片并入 #1〕" in md
    i_main = md.find("代表帧")
    i_ph2 = md.find("#2〔碎片并入 #1〕")
    i_ph3 = md.find("#3〔碎片并入 #1〕")
    assert 0 < i_main < i_ph2 < i_ph3, "占位行应紧跟主行原位插入"
