"""shots 批量入口（多个 VIDEO / --all）与 JSON 错误测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from cutlens.cli import app
from cutlens.index import FrameIndex
from cutlens.video import Frame, VideoInfo
from cutlens.workspace import Workspace

runner = CliRunner()


def _fake_indexed(ws: Workspace, tmp_path: Path, name: str, n: int = 4) -> str:
    p = tmp_path / name
    p.write_bytes(b"\x00")
    info = VideoInfo(path=p, duration=float(n), width=8, height=8, fps=1.0)
    frames = []
    for i in range(n):
        fp = tmp_path / f"{name}_{i}.jpg"
        fp.write_bytes(b"\xff\xd8\xff\xd9")
        frames.append(Frame(idx=i, t=float(i), path=fp))
    vecs = np.eye(n, 8, dtype=np.float32)
    return FrameIndex(ws).save_video(info, frames, vecs, embedder="hash")


def test_shots_single_json_shape_unchanged(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = _fake_indexed(ws, tmp_path, "v1.mp4")
    res = runner.invoke(
        app,
        ["shots", vid, "--json", "--no-storyboard", "-w", str(ws.root)],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["video_id"] == vid
    assert isinstance(data["shots"], list) and len(data["shots"]) >= 1
    assert "results" not in data


def test_shots_multiple_and_all_batch_json(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    vid1 = _fake_indexed(ws, tmp_path, "v1.mp4")
    vid2 = _fake_indexed(ws, tmp_path, "v2.mp4")

    res = runner.invoke(
        app,
        ["shots", vid1, vid2, "--json", "--no-storyboard", "-w", str(ws.root)],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["count"] == 2 and data["succeeded"] == 2 and data["failed"] == 0
    assert [r["video_id"] for r in data["results"]] == [vid1, vid2]
    for item in data["results"]:
        assert item["ok"] is True and item["table"]["video_id"] == item["video_id"]
        assert isinstance(item["table"]["shots"], list)
    assert len(res.stdout) < 20000

    res_all = runner.invoke(
        app, ["shots", "--all", "--json", "--no-storyboard", "-w", str(ws.root)]
    )
    assert res_all.exit_code == 0, res_all.output
    all_data = json.loads(res_all.stdout)
    assert all_data["count"] == 2
    assert {r["video_id"] for r in all_data["results"]} == {vid1, vid2}


def test_shots_batch_summary_text(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    vid1 = _fake_indexed(ws, tmp_path, "v1.mp4")
    vid2 = _fake_indexed(ws, tmp_path, "v2.mp4")
    res = runner.invoke(
        app,
        ["shots", "--all", "--summary", "--no-storyboard", "-w", str(ws.root)],
    )
    assert res.exit_code == 0, res.output
    out = res.stdout
    assert f"===== {vid1}" in out and f"===== {vid2}" in out
    assert "镜头速览" in out


def test_shots_batch_partial_failure_and_usage_errors(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = _fake_indexed(ws, tmp_path, "v1.mp4")
    res = runner.invoke(
        app,
        [
            "shots",
            vid,
            "nosuchvideo",
            "--json",
            "--no-storyboard",
            "-w",
            str(ws.root),
        ],
    )
    assert res.exit_code == 1
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["count"] == 2 and data["succeeded"] == 1
    assert data["failed"] == 1
    assert data["results"][0]["ok"] is True
    bad = data["results"][1]
    assert bad["ok"] is False and bad["video"] == "nosuchvideo"
    assert bad["error"]["code"] == "SHOTS_FAILED"

    res_args = runner.invoke(
        app, ["shots", "--json", "-w", str(ws.root)]
    )
    assert res_args.exit_code == 2
    assert json.loads(res_args.stdout)["error"]["code"] == "SHOTS_ARGS"

    res_conflict = runner.invoke(
        app, ["shots", "--all", vid, "--json", "-w", str(ws.root)]
    )
    assert res_conflict.exit_code == 2
    assert json.loads(res_conflict.stdout)["error"]["code"] == "SHOTS_ARGS"

    empty = Workspace(tmp_path / "empty_ws").ensure()
    res_empty = runner.invoke(
        app, ["shots", "--all", "--json", "-w", str(empty.root)]
    )
    assert res_empty.exit_code == 1
    assert json.loads(res_empty.stdout)["error"]["code"] == "SHOTS_NO_VIDEOS"
