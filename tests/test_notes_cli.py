"""notes 命令统一 JSON / 结构化错误 / list / show / 批量 manifest 测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from cutlens.cli import app
from cutlens.index import FrameIndex
from cutlens.notes import get_notes
from cutlens.video import Frame, VideoInfo
from cutlens.workspace import Workspace

runner = CliRunner()


def _fake_indexed(ws: Workspace, tmp_path: Path, name: str, n: int = 4) -> tuple[str, Path]:
    p = tmp_path / name
    p.write_bytes(b"\x00")
    info = VideoInfo(path=p, duration=float(n), width=8, height=8, fps=1.0)
    frame_dir = ws.frames_path("placeholder")
    frame_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(n):
        fp = tmp_path / f"{name}_{i}.jpg"
        fp.write_bytes(b"\xff\xd8\xff\xd9")
        frames.append(Frame(idx=i, t=float(i), path=fp))
    vecs = np.eye(n, 8, dtype=np.float32)
    video_id = FrameIndex(ws).save_video(info, frames, vecs, embedder="hash")
    return video_id, p


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _notes_for(n: int = 2):
    entries = [
        {"shot": i, "start_t": float(i - 1), "end_t": float(i), "text": f"镜头{i}理解"}
        for i in range(1, n + 1)
    ]
    entries.append(
        {"chapter": 1, "start_t": 0.0, "end_t": 4.0, "text": "整章摘要"}
    )
    return {"notes": entries}


def test_notes_import_json_and_show_list(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    vid, _ = _fake_indexed(ws, tmp_path, "v1.mp4")
    notes_file = _write_json(tmp_path / "notes.json", _notes_for(2))

    res = runner.invoke(
        app,
        ["notes", "import", vid, str(notes_file), "--json", "-w", str(ws.root)],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["video_id"] == vid and data["imported"] == 3
    assert data["file"] == str(notes_file)
    assert len(res.stdout) < 300

    # 视频总览
    res_list = runner.invoke(app, ["notes", "list", "--json", "-w", str(ws.root)])
    assert res_list.exit_code == 0, res_list.output
    ov = json.loads(res_list.stdout)
    assert ov["schema_version"] == 1 and ov["ok"] is True and ov["count"] == 1
    row = ov["videos"][0]
    assert row["video_id"] == vid and row["name"] == "v1.mp4"
    assert row["shot_count"] == 2 and row["chapter_count"] == 1 and row["count"] == 3

    # notes list VIDEO 与 show 返回同结构全量场记
    res_show = runner.invoke(
        app, ["notes", "show", vid, "--json", "-w", str(ws.root)]
    )
    assert res_show.exit_code == 0, res_show.output
    show = json.loads(res_show.stdout)
    assert show["schema_version"] == 1 and show["ok"] is True
    assert show["video_id"] == vid and show["name"] == "v1.mp4"
    assert show["count"] == 3 and show["shot_count"] == 2 and show["chapter_count"] == 1
    assert [s["text"] for s in show["shots"]] == ["镜头1理解", "镜头2理解"]
    assert show["chapters"][0]["text"] == "整章摘要"

    res_list_v = runner.invoke(
        app, ["notes", "list", vid, "--json", "-w", str(ws.root)]
    )
    assert res_list_v.exit_code == 0, res_list_v.output
    assert json.loads(res_list_v.stdout) == show

    # 文本输出
    res_show_txt = runner.invoke(
        app, ["notes", "show", vid, "-w", str(ws.root)]
    )
    assert res_show_txt.exit_code == 0, res_show_txt.output
    assert "场记：v1.mp4" in res_show_txt.stdout
    assert "#1" in res_show_txt.stdout and "[章 1]" in res_show_txt.stdout
    assert "整章摘要" in res_show_txt.stdout

    res_overview_txt = runner.invoke(
        app, ["notes", "list", "-w", str(ws.root)]
    )
    assert res_overview_txt.exit_code == 0
    assert "场记总览（1 个视频）" in res_overview_txt.stdout
    assert vid in res_overview_txt.stdout


def test_notes_import_json_errors_and_clear(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    vid, _ = _fake_indexed(ws, tmp_path, "v1.mp4")
    missing = tmp_path / "missing.json"

    res = runner.invoke(
        app,
        ["notes", "import", vid, str(missing), "--json", "-w", str(ws.root)],
    )
    assert res.exit_code == 1
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["error"]["code"] == "NOTES_FILE_NOT_FOUND"
    assert "场记文件不存在" in data["error"]["message"]

    res_vid = runner.invoke(
        app,
        [
            "notes",
            "import",
            "nosuchvideo",
            str(_write_json(tmp_path / "ok.json", _notes_for(1))),
            "--json",
            "-w",
            str(ws.root),
        ],
    )
    assert res_vid.exit_code == 1
    err_vid = json.loads(res_vid.stdout)
    assert err_vid["ok"] is False
    assert err_vid["error"]["code"] == "NOTES_VIDEO_NOT_FOUND"

    bad_file = _write_json(tmp_path / "bad.json", [{"shot": 1, "text": ""}])
    res_bad = runner.invoke(
        app,
        ["notes", "import", vid, str(bad_file), "--json", "-w", str(ws.root)],
    )
    assert res_bad.exit_code == 1
    assert json.loads(res_bad.stdout)["error"]["code"] == "NOTES_IMPORT_FAILED"

    # 清空 --json
    _write_json(tmp_path / "n2.json", _notes_for(2))
    runner.invoke(
        app,
        [
            "notes",
            "import",
            vid,
            str(tmp_path / "n2.json"),
            "--json",
            "-w",
            str(ws.root),
        ],
    )
    res_clear = runner.invoke(
        app, ["notes", "clear", vid, "--json", "-w", str(ws.root)]
    )
    assert res_clear.exit_code == 0, res_clear.output
    cleared = json.loads(res_clear.stdout)
    assert cleared == {
        "schema_version": 1,
        "ok": True,
        "video_id": vid,
        "cleared": 3,
    }
    assert get_notes(ws, vid) == []

    res_empty = runner.invoke(app, ["notes", "list", "--json", "-w", str(ws.root)])
    assert json.loads(res_empty.stdout)["count"] == 0
    res_empty_txt = runner.invoke(app, ["notes", "list", "-w", str(ws.root)])
    assert "暂无视频场记" in res_empty_txt.stdout


def test_notes_import_manifest_batch_and_partial_failure(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    vid1, _ = _fake_indexed(ws, tmp_path, "v1.mp4")
    vid2, _ = _fake_indexed(ws, tmp_path, "v2.mp4")
    man_dir = tmp_path / "man"
    _write_json(man_dir / "notes" / "v1.json", _notes_for(1))
    _write_json(man_dir / "notes" / "v2.json", _notes_for(1))
    manifest = _write_json(
        man_dir / "manifest.json",
        {
            "items": [
                {"video": vid1, "file": "notes/v1.json"},
                {"video": vid2, "file": "notes/v2.json"},
            ]
        },
    )
    res = runner.invoke(
        app,
        ["notes", "import", "--manifest", str(manifest), "--json", "-w", str(ws.root)],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["count"] == 2 and data["succeeded"] == 2 and data["failed"] == 0
    assert {r["video_id"] for r in data["results"]} == {vid1, vid2}
    assert [r["imported"] for r in data["results"]] == [2, 2]
    assert len(get_notes(ws, vid1)) == 1 and len(get_notes(ws, vid2)) == 1

    # 文本模式
    txt_manifest = _write_json(
        tmp_path / "m_txt.json",
        [
            {"video": vid1, "file": str(man_dir / "notes" / "v1.json")},
        ],
    )
    res_txt = runner.invoke(
        app,
        ["notes", "import", "--manifest", str(txt_manifest), "-w", str(ws.root)],
    )
    assert res_txt.exit_code == 0, res_txt.output
    assert "批量导入完成：成功 1 / 共 1（失败 0）" in res_txt.output

    # 部分失败：好一条、缺文件一条、未知视频一条
    partial = _write_json(
        man_dir / "partial.json",
        [
            {"video": vid1, "file": "notes/v1.json"},
            {"video": vid2, "file": "notes/missing.json"},
            {"video": "nosuchvideo", "file": "notes/v1.json"},
        ],
    )
    res_partial = runner.invoke(
        app,
        ["notes", "import", "--manifest", str(partial), "--json", "-w", str(ws.root)],
    )
    assert res_partial.exit_code == 1
    pdata = json.loads(res_partial.stdout)
    assert pdata["ok"] is False and pdata["succeeded"] == 1 and pdata["failed"] == 2
    codes = [r["error"]["code"] for r in pdata["results"] if not r["ok"]]
    assert codes == ["NOTES_FILE_NOT_FOUND", "NOTES_VIDEO_NOT_FOUND"]

    # 清单格式错误 / 与位置参数冲突
    bad_manifest = _write_json(man_dir / "bad.json", {"items": [{"video": vid1}]})
    res_bad = runner.invoke(
        app,
        ["notes", "import", "--manifest", str(bad_manifest), "--json", "-w", str(ws.root)],
    )
    assert res_bad.exit_code == 1
    assert json.loads(res_bad.stdout)["error"]["code"] == "NOTES_MANIFEST_INVALID"

    res_conflict = runner.invoke(
        app,
        [
            "notes",
            "import",
            vid1,
            str(man_dir / "notes" / "v1.json"),
            "--manifest",
            str(manifest),
            "--json",
            "-w",
            str(ws.root),
        ],
    )
    assert res_conflict.exit_code == 2
    assert json.loads(res_conflict.stdout)["error"]["code"] == "NOTES_ARGS"

    res_args = runner.invoke(
        app, ["notes", "import", "--json", "-w", str(ws.root)]
    )
    assert res_args.exit_code == 2
    assert json.loads(res_args.stdout)["error"]["code"] == "NOTES_ARGS"
