"""R02 会话回归：shots --brief 与 result show --brief / spill 回执 item_keys+下一步示例。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cutlens.cli import app
from cutlens.index import FrameIndex
from cutlens.video import Frame, VideoInfo
from cutlens.workspace import Workspace

runner = CliRunner()


@pytest.fixture(autouse=True)
def _clean_output_env(monkeypatch):
    monkeypatch.delenv("CUTLENS_OUTPUT_BUDGET", raising=False)
    monkeypatch.delenv("CUTLENS_OUTPUT_DIR", raising=False)


def _invoke(args: Sequence[object]):
    return runner.invoke(app, [str(a) for a in args])


def _fake_indexed(
    ws: Workspace, tmp_path: Path, name: str, *, frames_per_shot: int = 4, shots: int = 3
) -> str:
    """3 个 4 帧镜头（同镜向量相同、跨镜正交）→ 每视频 3 镜 / 3 章。"""
    p = tmp_path / name
    p.write_bytes(b"\x00")
    n = frames_per_shot * shots
    duration = float(n)
    info = VideoInfo(path=p, duration=duration, width=16, height=16, fps=1.0)
    frames = []
    for i in range(n):
        fp = tmp_path / f"{name}_{i}.jpg"
        fp.write_bytes(b"\xff\xd8\xff\xd9")
        frames.append(Frame(idx=i, t=float(i), path=fp))
    vecs = np.zeros((n, 8), dtype=np.float32)
    for i in range(n):
        vecs[i, i // frames_per_shot] = 1.0
    return FrameIndex(ws).save_video(info, frames, vecs, embedder="hash")


def _patch_shots_media(monkeypatch):
    monkeypatch.setattr(
        "cutlens.shots.get_scene_cuts",
        lambda ws, video_id, **kwargs: [1.5, 4.25],
    )

    def _fake_make(ws, video_id, chapters, scene_cuts=(), **kwargs):
        boards = []
        for chapter in chapters:
            path = ws.root / "sheets" / f"{video_id}_ch{chapter['index']}_4.jpg"
            boards.append(
                {
                    "chapter": int(chapter["index"]),
                    "path": str(path.resolve()),
                    "manifest": str(path.with_suffix(".json").resolve()),
                    "cells": 4,
                    "frames": [{"cell": 1, "t": float(chapter["start_t"])}],
                }
            )
        return {"storyboards": boards, "storyboard_errors": []}

    monkeypatch.setattr("cutlens.shots.make_chapter_storyboards", _fake_make)


def _write_json(tmp_path: Path, name: str, payload: object) -> Path:
    path = tmp_path / name
    path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return path


# ── ① shots --brief：4 视频 JSON < 6000 字符，关键字段保留，--summary 不变 ──


def test_shots_brief_four_videos_under_budget_json_and_text(tmp_path, monkeypatch):
    _patch_shots_media(monkeypatch)
    ws = Workspace(tmp_path / "ws").ensure()
    vids = [
        _fake_indexed(ws, tmp_path, f"clip_{i}.mp4") for i in range(4)
    ]

    res = _invoke(
        ["shots", *vids, "--brief", "--json", "-w", str(ws.root)]
    )
    assert res.exit_code == 0, res.output
    assert len(res.stdout) < 6000, len(res.stdout)
    assert len(res.stdout.splitlines()) == 1
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["count"] == 4 and data["succeeded"] == 4 and data["failed"] == 0
    assert "output_budget" not in data  # 预算内直接输出，不落盘
    assert not (ws.root / "outputs").exists()
    assert [r["video_id"] for r in data["results"]] == vids
    for item in data["results"]:
        assert item["ok"] is True
        assert item["duration"] == 12.0
        assert item["shot_count"] == 3
        assert item["scene_cuts_count"] == 2
        assert item["scene_cuts_t"] == [1.5, 4.25]
        assert item["shot_fields"] == [
            "start_t",
            "end_t",
            "trend",
            "motion_rms",
            "note",
            "dup_of_t",
            "sheet_cells",
        ]
        assert len(item["shots"]) == 3
        first = dict(zip(item["shot_fields"], item["shots"][0], strict=True))
        assert first["start_t"] == 0.0 and first["end_t"] == 4.0
        assert first["trend"] in {"↑", "↓", "→"}
        assert isinstance(first["motion_rms"], (int, float))
        sheets = [
            c["sheet_path"] for c in item["chapters"] if c.get("sheet_path")
        ]
        assert len(sheets) == 3
        assert all(s.endswith(".jpg") for s in sheets)
        assert all(item["video_id"] in s for s in sheets)
        assert [c["index"] for c in item["chapters"]] == [1, 2, 3]

    # 单视频 --brief --json：不带批量 results，也不带完整 table
    single = _invoke(["shots", vids[0], "--brief", "--json", "-w", str(ws.root)])
    assert single.exit_code == 0, single.output
    single_data = json.loads(single.stdout)
    assert single_data["video_id"] == vids[0]
    assert "results" not in single_data and "table" not in single_data
    assert single_data["shot_count"] == 3 and len(single_data["shots"]) == 3

    # --brief 与 --summary 同时给：brief 优先（文本）
    brief_text = _invoke(["shots", *vids, "--brief", "-w", str(ws.root)])
    assert brief_text.exit_code == 0, brief_text.output
    assert len(brief_text.stdout) < 6000
    assert "简表" in brief_text.stdout and "镜头速览" not in brief_text.stdout
    for vid in vids:
        assert vid in brief_text.stdout
    assert "拼图" in brief_text.stdout and "快切点" in brief_text.stdout
    both_text = _invoke(
        ["shots", *vids, "--brief", "--summary", "-w", str(ws.root)]
    )
    assert both_text.exit_code == 0
    assert both_text.stdout == brief_text.stdout

    # 既有 --summary 行为不变：JSON 仍是完整 table（与默认 --json 一致）；文本仍是镜头速览
    summary_json = _invoke(["shots", vids[0], "--summary", "--json", "-w", str(ws.root)])
    plain_json = _invoke(["shots", vids[0], "--json", "-w", str(ws.root)])
    assert summary_json.exit_code == 0 and plain_json.exit_code == 0
    assert summary_json.stdout == plain_json.stdout
    assert "results" not in json.loads(summary_json.stdout)
    summary_text = _invoke(["shots", vids[0], "--summary", "-w", str(ws.root)])
    assert summary_text.exit_code == 0
    assert "镜头速览" in summary_text.stdout

    # --fields 在 --brief --json 上照常可用（先 brief 再投影）
    projected = _invoke(
        [
            "shots",
            *vids,
            "--brief",
            "--json",
            "--fields",
            "count,results.video_id",
            "-w",
            str(ws.root),
        ]
    )
    assert projected.exit_code == 0, projected.output
    pdata = json.loads(projected.stdout)
    assert pdata["count"] == 4
    assert [r["video_id"] for r in pdata["results"]] == vids
    assert "shots" not in pdata["results"][0]


# ── ② result show --brief：对象数组 / 对象 / 文本 / 预算约束 ──────────


def _brief_fixture_payload() -> dict:
    items = []
    for i in range(4):
        item = {
            "video_id": f"vid{i}",
            "name": f"视频{i}.mp4",
            "duration": 12.5 + i,
            "path": "/workspace/" + "a" * 300,
            "shots": [
                {"index": j, "start_t": j, "end_t": j + 1, "note": "n" * 60}
                for j in range(20)
            ],
            "tags": ["a", "b"],
            "extra": 1 if i else "x" * 150,
        }
        items.append(item)
    return {
        "schema_version": 1,
        "ok": True,
        "workspace": "/workspace/ws",
        "video_count": 4,
        "results": items,
        "meta": {"note": "m" * 200, "nested": {"k": 1}},
    }


def test_result_show_brief_for_selected_array_and_object(tmp_path):
    payload = _brief_fixture_payload()
    path = _write_json(tmp_path, "big_results.json", payload)
    raw_chars = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    assert raw_chars > 6000

    # 对象数组：每项标量字段截断 + counts + item_keys
    arr = _invoke(
        ["result", "show", str(path), "--path", "results", "--brief", "--json"]
    )
    assert arr.exit_code == 0, arr.output
    assert len(arr.stdout) < 6000, len(arr.stdout)
    assert len(arr.stdout.splitlines()) == 1
    data = json.loads(arr.stdout)
    assert data["schema_version"] == 1 and data["ok"] is True and data["brief"] is True
    assert data["root_type"] == "array"
    assert data["length"] == 4 and data["shown"] == 4
    assert data["item_keys"][:5] == [
        "video_id",
        "name",
        "duration",
        "path",
        "shots",
    ]
    assert "tags" in data["item_keys"] and "extra" in data["item_keys"]
    assert "shots" in data["item_nested_keys"]
    assert "tags" in data["item_nested_keys"]
    assert len(data["items"]) == 4
    first = data["items"][0]
    assert first["video_id"] == "vid0" and first["duration"] == 12.5
    assert first["path"].endswith("…") and len(first["path"]) <= 121
    assert first["extra"].endswith("…")
    assert "shots" not in first and "tags" not in first  # 嵌套集合不逐项展开
    assert "output_budget" not in data
    assert "--path results" in data["hint"]
    assert "--fields video_id,name" in data["hint"]
    assert "--limit 2" in data["hint"] and "--json" in data["hint"]

    # 切片选择后再 brief：length 跟随选中值
    sliced = _invoke(
        [
            "result",
            "show",
            str(path),
            "--path",
            "results",
            "--limit",
            "2",
            "--brief",
            "--json",
        ]
    )
    assert sliced.exit_code == 0, sliced.output
    sliced_data = json.loads(sliced.stdout)
    assert sliced_data["length"] == 2 and sliced_data["shown"] == 2
    assert [it["video_id"] for it in sliced_data["items"]] == ["vid0", "vid1"]

    # 对象：标量字段 + 嵌套集合长度/路径（路径包含 --path 前缀）
    obj = _invoke(["result", "show", str(path), "--brief", "--json"])
    assert obj.exit_code == 0, obj.output
    assert len(obj.stdout) < 6000
    odata = json.loads(obj.stdout)
    assert odata["root_type"] == "object" and odata["key_count"] == len(payload)
    assert odata["scalars"]["workspace"] == "/workspace/ws"
    assert odata["scalars"]["video_count"] == 4
    collections = odata["collections"]
    assert collections["results"]["type"] == "array"
    assert collections["results"]["length"] == 4
    assert collections["results"]["path"] == "results"
    assert collections["results"]["item_keys"][:2] == ["video_id", "name"]
    assert collections["meta"]["type"] == "object"
    assert collections["meta"]["length"] == 2
    assert collections["meta"]["path"] == "meta"
    assert "--path results --fields video_id,name --limit 2" in odata["hint"]
    assert "output_budget" not in odata

    # 嵌套 --path 选择的对象：集合路径带上前缀
    meta_res = _invoke(
        ["result", "show", str(path), "--path", "meta", "--brief", "--json"]
    )
    assert meta_res.exit_code == 0, meta_res.output
    mdata = json.loads(meta_res.stdout)
    assert mdata["root_type"] == "object"
    assert mdata["scalars"]["note"].endswith("…")
    assert len(mdata["scalars"]["note"]) == 120
    assert mdata["collections"]["nested"]["path"] == "meta.nested"

    # 不带 --json 时的文本 brief 也是紧凑可读的
    text_out = _invoke(["result", "show", str(path), "--path", "results", "--brief"])
    assert text_out.exit_code == 0, text_out.output
    assert "JSON brief" in text_out.stdout
    assert "item_keys" in text_out.stdout
    assert len(text_out.stdout) < 6000

    # 跟随 --max-output 收紧：brief 自身压到预算内，不触发二次落盘
    tight = _invoke(
        [
            "result",
            "show",
            str(path),
            "--path",
            "results",
            "--brief",
            "--json",
            "--max-output",
            "900",
        ]
    )
    assert tight.exit_code == 0, tight.output
    assert len(tight.stdout) < 900, len(tight.stdout)
    tight_data = json.loads(tight.stdout)
    assert tight_data["brief"] is True
    assert "output_budget" not in tight_data

    # 文本文件不走 JSON brief：明确报参数错误
    txt = tmp_path / "note.txt"
    txt.write_text("hello\n", encoding="utf-8")
    bad = _invoke(["result", "show", str(txt), "--brief", "--json"])
    assert bad.exit_code == 2
    assert json.loads(bad.stdout)["error"]["code"] == "RESULT_ARGS"


# ── ③ result show 选择仍超预算：回执 output_budget.item_keys + 具体下一步 ──


def test_result_show_spill_receipt_item_keys_and_concrete_hint(tmp_path):
    entries = []
    for i in range(40):
        entry = {
            "video_id": f"vid{i:03d}",
            "name": f"clip_{i}.mp4",
            "duration": 12.5,
            "summary": "长文本" * 120,
            "path": "/workspace/" + "p" * 80,
        }
        if i % 2 == 1:
            entry["extra_key"] = i
        entries.append(entry)
    path = _write_json(
        tmp_path,
        "big_array.json",
        {"schema_version": 1, "ok": True, "count": len(entries), "items": entries},
    )

    res = _invoke(["result", "show", str(path), "--path", "items", "--json"])
    assert res.exit_code == 0, res.output
    assert len(res.stdout) < 6000
    assert len(res.stdout.splitlines()) == 1
    data = json.loads(res.stdout)
    budget = data["output_budget"]
    assert budget["spilled"] is True
    assert budget["root_type"] == "array"
    assert budget["length"] == 40
    assert budget["item_keys"][:5] == [
        "video_id",
        "name",
        "duration",
        "summary",
        "path",
    ]
    assert "extra_key" in budget["item_keys"]  # 跨项并集
    hint = data["hint"]
    assert f'cutlens result show "{budget["full_output"]}"' in hint
    assert "--fields video_id,name" in hint
    assert "--limit 2" in hint and "--json" in hint
    full = Path(budget["full_output"])
    assert full.is_file()
    assert json.loads(full.read_text(encoding="utf-8")) == entries

    # 回执里的示例命令可直接执行（按 --fields 继续读落盘文件）
    follow = _invoke(
        [
            "result",
            "show",
            str(full),
            "--fields",
            "video_id,name",
            "--limit",
            "2",
            "--json",
        ]
    )
    assert follow.exit_code == 0, follow.output
    assert len(follow.stdout) < 6000
    got = json.loads(follow.stdout)
    assert len(got) == 2
    assert list(got[0]) == ["video_id", "name"]


def test_result_show_object_selection_spill_receipt_hint(tmp_path):
    big_object = {
        "video_id": "vidX",
        "huge": "x" * 8000,
        "segments": [{"start_t": i, "end_t": i + 1} for i in range(50)],
        "name": "obj",
    }
    path = _write_json(
        tmp_path,
        "big_object.json",
        {"schema_version": 1, "ok": True, "item": big_object},
    )
    res = _invoke(["result", "show", str(path), "--path", "item", "--json"])
    assert res.exit_code == 0, res.output
    assert len(res.stdout) < 6000
    data = json.loads(res.stdout)
    budget = data["output_budget"]
    assert budget["spilled"] is True
    assert budget["root_type"] == "object"
    assert "huge" in budget["keys"] and "segments" in budget["keys"]
    assert "huge" in budget["omitted_keys"]
    hint = data["hint"]
    assert "result show" in hint and "--fields" in hint and "--json" in hint
    assert "--fields video_id,name --json" in hint
