"""输出预算与落盘回执：小输出逐字节不变、超预算落盘/回执、result show/list、降级与路径推断。"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cutlens import __version__
from cutlens import output as output_mod
from cutlens.cli import app
from cutlens.workspace import Workspace

runner = CliRunner()


@pytest.fixture(autouse=True)
def _clean_output_env(monkeypatch):
    monkeypatch.delenv("CUTLENS_OUTPUT_BUDGET", raising=False)
    monkeypatch.delenv("CUTLENS_OUTPUT_DIR", raising=False)


def _invoke(args: Sequence[object]):
    return runner.invoke(app, [str(a) for a in args])


def _make_ws(root: Path, count: int = 0, prefix: str = "cloak_video") -> Workspace:
    ws = Workspace(root).ensure()
    if count:
        conn = ws.connect()
        try:
            conn.executemany(
                "INSERT INTO videos"
                " (id, path, name, duration, width, height, fps, embedder, dim,"
                " frame_count, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        f"vid{i:04d}",
                        f"/fake/{prefix}_{i}.mp4",
                        f"{prefix}_{i}.mp4",
                        30.0,
                        1920,
                        1080,
                        30.0,
                        "hash",
                        64,
                        900,
                        "2026-12-26T00:00:00+00:00",
                    )
                    for i in range(count)
                ],
            )
            conn.commit()
        finally:
            conn.close()
    return ws


def _spill_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file())


def _receipt_json(res, exit_code: int = 0) -> tuple[dict, Path]:
    assert res.exit_code == exit_code, res.output
    lines = res.stdout.splitlines()
    assert len(lines) == 1, f"应收单行 JSON：{res.stdout!r}"
    data = json.loads(res.stdout)
    assert list(data)[:2] == ["schema_version", "ok"]
    assert data["output_budget"]["spilled"] is True
    raw_full = data.get("full_output") or data["output_budget"].get("full_output")
    assert raw_full, data
    full = Path(raw_full)
    assert data["output_budget"]["full_output"] == str(full)
    assert full.is_file()
    return data, full


def _error_codes(res) -> str:
    data = json.loads(res.stdout)
    return data["error"]["code"]


# ── ① 默认/阈值内输出逐字节不变（含 JSON/文本/--fields、退出码 2/3 错误） ──


def test_small_outputs_byte_identical_vs_budget_disabled(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=3)
    err_plan = tmp_path / "err_plan.json"
    err_plan.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start_t": 0,
                        "end_t": 2,
                        "reason": "x",
                        "transition_after": "fade_black",
                    },
                    {"start_t": 2, "end_t": 4, "reason": "y"},
                ]
            }
        ),
        encoding="utf-8",
    )
    spill = tmp_path / "spill"

    cases = [
        ["status", "--json", "-w", str(ws.root)],
        ["status", "--json", "--fields", "video_count,videos.name", "-w", str(ws.root)],
        ["status", "-w", str(ws.root)],
        ["notes", "list", "--json", "-w", str(ws.root)],
        ["repeats", "--json"],
        ["repeats"],
        ["lint", str(err_plan), "--json"],
        ["lint", str(err_plan)],
    ]
    expected_codes = [0, 0, 0, 0, 2, 2, 3, 3]
    for args, code in zip(cases, expected_codes):
        monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))
        monkeypatch.delenv("CUTLENS_OUTPUT_BUDGET", raising=False)
        res_default = _invoke(args)
        assert res_default.exit_code == code, (args, res_default.output)
        assert res_default.stdout or res_default.stderr, args

        monkeypatch.setenv("CUTLENS_OUTPUT_BUDGET", "0")
        res_off = _invoke(args)
        assert res_off.exit_code == code, (args, res_off.output)
        assert res_default.stdout == res_off.stdout, args
        assert res_default.stderr == res_off.stderr, args
        if "--json" in args:
            assert len(res_default.stdout.splitlines()) == 1

    assert _spill_files(spill) == []
    # --fields 投影在默认预算下仍生效且保留 schema_version/ok
    projected = _invoke(
        ["status", "--json", "--fields", "video_count,videos.name", "-w", str(ws.root)]
    )
    data = json.loads(projected.stdout)
    assert data["schema_version"] == 1
    assert data["video_count"] == 3
    assert list(data["videos"][0]) == ["name"]


def test_help_and_version_not_spilled(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(tmp_path / "spill"))
    for args, fragment in (
        (["--help"], "Commands"),
        (["--max-output", "20", "--help"], "Commands"),
        (["transcribe", "--help"], "--json"),
        (["notes", "--help"], "list"),
        (["result", "--help"], "show"),
    ):
        res = _invoke(args)
        assert res.exit_code == 0, (args, res.output)
        assert fragment in res.stdout, args
        assert len(res.stdout) > 20
        assert "输出超预算" not in res.stdout

    version = _invoke(["--version"])
    assert version.exit_code == 0
    assert version.stdout == f"cutlens {__version__}\n"
    assert _spill_files(tmp_path / "spill") == []


def test_max_output_zero_and_env_zero_disable_budget(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=160)
    spill = tmp_path / "spill"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))

    res = _invoke(["status", "--json", "--max-output", "0", "-w", str(ws.root)])
    assert res.exit_code == 0
    assert len(json.loads(res.stdout)["videos"]) == 160
    assert len(res.stdout) > 6000

    monkeypatch.setenv("CUTLENS_OUTPUT_BUDGET", "0")
    res_env = _invoke(["status", "--json", "-w", str(ws.root)])
    assert res_env.exit_code == 0
    assert len(json.loads(res_env.stdout)["videos"]) == 160
    assert _spill_files(spill) == []


# ── ② JSON 超预算 → 合规单行回执 + 原文件可解析且等于完整 payload ──────


def test_json_over_budget_spills_and_receipt_is_valid(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=160)
    spill = tmp_path / "spill"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))

    res = _invoke(["status", "--json", "-w", str(ws.root)])
    assert res.exit_code == 0, res.output
    assert res.stderr == ""
    assert len(res.stdout) < 6000
    data, full = _receipt_json(res)
    assert data["ok"] is True
    assert data["video_count"] == 160
    assert data["output_budget"]["limit_chars"] == 6000
    assert data["output_budget"]["actual_chars"] > 6000
    assert data["output_budget"]["command"] == "status"
    assert "videos" in data["output_budget"]["keys"]
    assert "videos" in data["output_budget"]["omitted_keys"]
    assert "videos" not in data  # 大数组不内联
    hint = data["hint"]
    assert "result show" in hint and "--fields" in hint
    assert "--path" in hint and "--limit" in hint
    assert full.suffix == ".json"
    assert full.parent == spill.resolve()
    assert re.match(r"^\d{8}-\d{6}-\d{3}_status_[0-9a-f]{10}\.json$", full.name)

    full_run = _invoke(
        ["status", "--json", "--max-output", "0", "-w", str(ws.root)]
    )
    assert full.read_text(encoding="utf-8") == full_run.stdout
    payload = json.loads(full.read_text(encoding="utf-8"))
    assert payload == json.loads(full_run.stdout)
    assert len(payload["videos"]) == 160


def test_json_fields_still_apply_when_result_spills(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=160)
    spill = tmp_path / "spill"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))

    res = _invoke(
        [
            "status",
            "--json",
            "--fields",
            "videos.id,video_count",
            "--max-output",
            "900",
            "-w",
            str(ws.root),
        ]
    )
    assert res.exit_code == 0, res.output
    assert len(res.stdout) < 900
    data, full = _receipt_json(res)
    assert data["output_budget"]["limit_chars"] == 900
    assert data["video_count"] == 160

    projected_off = _invoke(
        [
            "status",
            "--json",
            "--fields",
            "videos.id,video_count",
            "--max-output",
            "0",
            "-w",
            str(ws.root),
        ]
    )
    spilled_payload = json.loads(full.read_text(encoding="utf-8"))
    assert spilled_payload == json.loads(projected_off.stdout)
    assert list(spilled_payload["videos"][0]) == ["id"]


def test_big_error_json_exit3_receipt_preserves_ok_false(tmp_path, monkeypatch):
    spill = tmp_path / "spill"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))
    plan = tmp_path / "big_err.json"
    plan.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start_t": i * 2.5,
                        "end_t": (i + 1) * 2.5,
                        "reason": f"seg{i}",
                        "transition_after": "fade_black",
                    }
                    for i in range(80)
                ]
            }
        ),
        encoding="utf-8",
    )
    res = _invoke(["lint", str(plan), "--json"])
    assert res.exit_code == 3, res.output
    assert res.stderr == ""
    assert len(res.stdout) < 6000
    data, full = _receipt_json(res, exit_code=3)
    assert data["ok"] is False
    assert data["errors"] == 79
    payload = json.loads(full.read_text(encoding="utf-8"))
    assert payload["ok"] is False and payload["errors"] == 79
    assert len(payload["findings"]) == 79


# ── ③ 文本超预算 → head/tail + 路径提示 ──────────────────────────────


def test_text_over_budget_head_tail_with_path_hint(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=160)
    spill = tmp_path / "spill"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))

    res = _invoke(["status", "-w", str(ws.root)])
    assert res.exit_code == 0, res.output
    assert res.stderr == ""
    assert len(res.stdout) < 6000
    files = _spill_files(spill)
    assert len(files) == 1
    full = files[0].resolve()
    assert full.suffix == ".txt"
    assert re.match(r"^\d{8}-\d{6}-\d{3}_status_[0-9a-f]{10}\.txt$", full.name)

    out = res.stdout
    assert "[输出超预算]" in out
    assert str(full) in out
    assert "开头" in out and "结尾" in out
    assert "省略" in out and "字符" in out
    assert "result show" in out
    assert "--head" in out and "--tail" in out
    assert "工作区：" in out  # 头部片段
    assert "--summary" in out  # 尾部片段
    omitted = re.search(r"省略 (\d+) 字符", out)
    assert omitted and int(omitted.group(1)) > 0

    full_run = _invoke(["status", "--max-output", "0", "-w", str(ws.root)])
    assert full.read_text(encoding="utf-8") == full_run.stdout
    assert "未指定 -w" not in full.read_text(encoding="utf-8")


def test_text_receipt_respects_small_max_output(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=160)
    spill = tmp_path / "spill"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))
    res = _invoke(["status", "-w", str(ws.root), "--max-output", "500"])
    assert res.exit_code == 0
    assert len(res.stdout) < 500
    out = res.stdout
    assert "输出超预算" in out and "result show" in out
    assert "开头" in out and "结尾" in out
    full = _spill_files(spill)[0]
    assert str(full.resolve()) in out


# ── ④ result show / list ─────────────────────────────────────────────


@pytest.fixture()
def spilled_status_json(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=160)
    spill = tmp_path / "spill"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))
    res = _invoke(["status", "--json", "-w", str(ws.root)])
    _, full = _receipt_json(res)
    payload = json.loads(full.read_text(encoding="utf-8"))
    return full, payload


def test_result_show_json_summary_fields_path_limit_offset(spilled_status_json):
    full, payload = spilled_status_json

    summary_text = _invoke(["result", "show", str(full)])
    assert summary_text.exit_code == 0, summary_text.output
    assert summary_text.stderr == ""
    out = summary_text.stdout
    assert "格式：JSON 对象" in out
    assert "顶层键" in out
    assert "videos: array (len=160)" in out
    assert "result show" in out and "--fields" in out and "--path" in out
    assert "cloak_video_0.mp4" not in out
    assert len(out) < 6000

    summary_json = _invoke(["result", "show", str(full), "--json"])
    assert summary_json.exit_code == 0, summary_json.output
    data = json.loads(summary_json.stdout)
    assert list(data)[:2] == ["schema_version", "ok"]
    assert data["format"] == "json" and data["root_type"] == "object"
    assert data["key_count"] == len(payload)
    keys = {entry["key"]: entry for entry in data["keys"]}
    assert keys["videos"]["type"] == "array" and keys["videos"]["length"] == 160
    assert "hint" in data and "--fields" in data["hint"]
    assert "cloak_video_0.mp4" not in summary_json.stdout

    fields_res = _invoke(
        ["result", "show", str(full), "--fields", "workspace,video_count", "--json"]
    )
    assert fields_res.exit_code == 0, fields_res.output
    fields_data = json.loads(fields_res.stdout)
    assert list(fields_data) == ["schema_version", "workspace", "video_count"]
    assert fields_data["workspace"] == payload["workspace"]
    assert fields_data["video_count"] == 160
    assert "videos" not in fields_data

    slice_res = _invoke(
        [
            "result",
            "show",
            str(full),
            "--path",
            "videos",
            "--limit",
            "3",
            "--offset",
            "2",
            "--json",
        ]
    )
    assert slice_res.exit_code == 0, slice_res.output
    assert json.loads(slice_res.stdout) == payload["videos"][2:5]

    scalar_res = _invoke(
        ["result", "show", str(full), "--path", "videos.0.id", "--json"]
    )
    assert scalar_res.exit_code == 0, scalar_res.output
    assert json.loads(scalar_res.stdout) == payload["videos"][0]["id"]

    list_fields = _invoke(
        [
            "result",
            "show",
            str(full),
            "--path",
            "videos",
            "--fields",
            "id",
            "--limit",
            "2",
            "--offset",
            "1",
            "--json",
        ]
    )
    assert list_fields.exit_code == 0, list_fields.output
    got = json.loads(list_fields.stdout)
    assert got == [{"id": v["id"]} for v in payload["videos"][1:3]]

    missing_path = _invoke(
        ["result", "show", str(full), "--path", "videos.9999", "--json"]
    )
    assert missing_path.exit_code == 2
    assert _error_codes(missing_path) == "RESULT_ARGS"

    no_list = _invoke(["result", "show", str(full), "--limit", "2", "--json"])
    assert no_list.exit_code == 2
    assert _error_codes(no_list) == "RESULT_ARGS"

    bad_fields = _invoke(
        ["result", "show", str(full), "--fields", "nope", "--json"]
    )
    assert bad_fields.exit_code == 2
    assert _error_codes(bad_fields) == "RESULT_ARGS"

    bad_limit = _invoke(
        ["result", "show", str(full), "--path", "videos", "--limit", "-1", "--json"]
    )
    assert bad_limit.exit_code == 2
    assert _error_codes(bad_limit) == "RESULT_ARGS"

    text_only = _invoke(["result", "show", str(full), "--head", "2", "--json"])
    assert text_only.exit_code == 2
    assert _error_codes(text_only) == "RESULT_ARGS"


def test_result_show_json_array_spill_chains_budget(spilled_status_json, monkeypatch, tmp_path):
    full, payload = spilled_status_json
    spill = tmp_path / "spill"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))

    res = _invoke(
        [
            "result",
            "show",
            str(full),
            "--path",
            "videos",
            "--limit",
            "200",
            "--json",
            "--max-output",
            "500",
        ]
    )
    assert res.exit_code == 0, res.output
    assert len(res.stdout) < 500
    data, new_full = _receipt_json(res)
    assert data["output_budget"]["root_type"] == "array"
    assert data["output_budget"]["length"] == 160
    assert new_full != full
    assert json.loads(new_full.read_text(encoding="utf-8")) == payload["videos"]

    summary = _invoke(["result", "show", str(new_full), "--json"])
    assert summary.exit_code == 0, summary.output
    summary_data = json.loads(summary.stdout)
    assert summary_data["root_type"] == "array"
    assert summary_data["length"] == 160
    assert summary_data["item_types"]["object"] == 160

    text_summary = _invoke(["result", "show", str(new_full)])
    assert text_summary.exit_code == 0
    assert "JSON 数组" in text_summary.stdout and "160" in text_summary.stdout

    sliced = _invoke(
        ["result", "show", str(new_full), "--limit", "2", "--offset", "3", "--json"]
    )
    assert sliced.exit_code == 0, sliced.output
    assert json.loads(sliced.stdout) == payload["videos"][3:5]


def test_result_show_text_modes_and_summary(tmp_path):
    text_path = tmp_path / "中文 输出.txt"
    lines = [
        f"行{i:03d} {'hit' if i % 2 == 0 else 'plain'} 内容" for i in range(60)
    ]
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = _invoke(["result", "show", str(text_path)])
    assert summary.exit_code == 0, summary.output
    out = summary.stdout
    assert "格式：文本（60 行）" in out
    assert "开头预览" in out
    assert "行000" in out and "行059" not in out
    assert "result show" in out and "--head" in out and "--grep" in out
    assert len(out) < 1500

    summary_json = _invoke(["result", "show", str(text_path), "--json"])
    assert summary_json.exit_code == 0, summary_json.output
    data = json.loads(summary_json.stdout)
    assert data["format"] == "text"
    assert data["line_count"] == 60
    assert data["preview"] == lines[:3]
    assert "hint" in data

    head = _invoke(["result", "show", str(text_path), "--head", "3"])
    assert head.exit_code == 0
    assert head.stdout.splitlines() == lines[:3]

    head_json = _invoke(["result", "show", str(text_path), "--head", "2", "--json"])
    assert head_json.exit_code == 0
    head_data = json.loads(head_json.stdout)
    assert head_data["mode"] == "head" and head_data["content"] == "\n".join(lines[:2])

    tail = _invoke(["result", "show", str(text_path), "--tail", "2"])
    assert tail.exit_code == 0
    assert tail.stdout.splitlines() == lines[-2:]

    lines_res = _invoke(["result", "show", str(text_path), "--lines", "5-7"])
    assert lines_res.exit_code == 0
    assert lines_res.stdout.splitlines() == lines[4:7]

    single_line = _invoke(["result", "show", str(text_path), "--lines", "5"])
    assert single_line.exit_code == 0
    assert single_line.stdout.splitlines() == [lines[4]]

    grep = _invoke(["result", "show", str(text_path), "--grep", "hit"])
    assert grep.exit_code == 0
    grep_lines = grep.stdout.splitlines()
    assert len(grep_lines) == 20  # 默认限制 20 条命中
    assert grep_lines[0] == f"1: {lines[0]}"
    assert grep_lines[-1] == f"39: {lines[38]}"

    grep_page = _invoke(
        [
            "result",
            "show",
            str(text_path),
            "--grep",
            "hit",
            "--offset",
            "10",
            "--limit",
            "5",
        ]
    )
    assert grep_page.exit_code == 0
    page_lines = grep_page.stdout.splitlines()
    assert len(page_lines) == 5
    assert page_lines[0] == f"21: {lines[20]}"
    assert page_lines[-1] == f"29: {lines[28]}"

    grep_json = _invoke(
        [
            "result",
            "show",
            str(text_path),
            "--grep",
            "hit",
            "--offset",
            "2",
            "--limit",
            "3",
            "--json",
        ]
    )
    assert grep_json.exit_code == 0, grep_json.output
    grep_data = json.loads(grep_json.stdout)
    assert grep_data["mode"] == "grep"
    assert grep_data["match_count"] == 30
    assert grep_data["offset"] == 2 and grep_data["limit"] == 3
    assert grep_data["truncated"] is True
    assert [m["line"] for m in grep_data["matches"]] == [5, 7, 9]

    no_match = _invoke(["result", "show", str(text_path), "--grep", "不存在"])
    assert no_match.exit_code == 0
    assert "无命中" in no_match.stdout

    bad_modes = _invoke(
        ["result", "show", str(text_path), "--head", "1", "--tail", "1", "--json"]
    )
    assert bad_modes.exit_code == 2 and _error_codes(bad_modes) == "RESULT_ARGS"

    bad_text_path = _invoke(
        ["result", "show", str(text_path), "--path", "a", "--json"]
    )
    assert bad_text_path.exit_code == 2 and _error_codes(bad_text_path) == "RESULT_ARGS"

    bad_text_limit = _invoke(["result", "show", str(text_path), "--limit", "2"])
    assert bad_text_limit.exit_code == 2
    assert "RESULT_ARGS" in bad_text_limit.output

    bad_lines = _invoke(["result", "show", str(text_path), "--lines", "7-5"])
    assert bad_lines.exit_code == 2
    assert "RESULT_ARGS" in bad_lines.output

    negative_head = _invoke(
        ["result", "show", str(text_path), "--head", "-1", "--json"]
    )
    assert negative_head.exit_code == 2
    assert _error_codes(negative_head) == "RESULT_ARGS"


def test_result_errors_structured_json_and_text(tmp_path):
    missing = tmp_path / "missing.json"
    res = _invoke(["result", "show", str(missing), "--json"])
    assert res.exit_code == 1
    assert res.stdout.strip().startswith('{"schema_version":1,"ok":false')
    assert _error_codes(res) == "RESULT_NOT_FOUND"

    res_text = _invoke(["result", "show", str(missing)])
    assert res_text.exit_code == 1
    assert res_text.stdout == ""
    assert "RESULT_NOT_FOUND" in res_text.output

    bad = tmp_path / "bad.json"
    bad.write_text("{not-json", encoding="utf-8")
    res_bad = _invoke(["result", "show", str(bad), "--json"])
    assert res_bad.exit_code == 1
    assert _error_codes(res_bad) == "RESULT_INVALID"

    res_bad_text = _invoke(["result", "show", str(bad)])
    assert res_bad_text.exit_code == 1
    assert "RESULT_INVALID" in res_bad_text.output

    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe\x00\x01")
    res_bin = _invoke(["result", "show", str(binary), "--json"])
    assert res_bin.exit_code == 1
    assert _error_codes(res_bin) == "RESULT_INVALID"


def test_result_list_json_text_and_hidden_outputs_dir(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=160)
    spill = tmp_path / "spill"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))

    big = _invoke(["status", "--json", "-w", str(ws.root)])
    _, full_json = _receipt_json(big)

    listed = _invoke(["result", "list", "--json"])
    assert listed.exit_code == 0, listed.output
    data = json.loads(listed.stdout)
    assert list(data)[:2] == ["schema_version", "ok"]
    assert data["count"] == 1
    entry = data["outputs"][0]
    assert entry["path"] == str(full_json)
    assert entry["command"] == "status"
    assert entry["format"] == "json"
    assert entry["size_bytes"] == full_json.stat().st_size
    assert re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$", entry["time"])

    listed_text = _invoke(["result", "list"])
    assert listed_text.exit_code == 0
    assert "已落盘输出（1 条" in listed_text.stdout
    assert str(full_json) in listed_text.stdout
    assert "status" in listed_text.stdout

    # 空目录
    empty_dir = tmp_path / "empty"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(empty_dir))
    empty = _invoke(["result", "list", "--json"])
    assert empty.exit_code == 0
    empty_data = json.loads(empty.stdout)
    assert empty_data["count"] == 0 and empty_data["outputs"] == []
    empty_text = _invoke(["result", "list"])
    assert "暂无落盘输出" in empty_text.stdout

    # 工作区 outputs + .cutlens/outputs 都列出
    monkeypatch.delenv("CUTLENS_OUTPUT_DIR", raising=False)
    ws2 = _make_ws(tmp_path / "ws2", count=160)
    spill_ws = _invoke(["status", "--json", "-w", str(ws2.root)])
    _, full_ws = _receipt_json(spill_ws)
    hidden = ws2.root / ".cutlens" / "outputs"
    hidden.mkdir(parents=True, exist_ok=True)
    manual = hidden / "20261226-000000-123_notes-list_abcdef0123.json"
    manual.write_text("{}", encoding="utf-8")
    ws_list = _invoke(["result", "list", "-w", str(ws2.root), "--json"])
    assert ws_list.exit_code == 0, ws_list.output
    ws_data = json.loads(ws_list.stdout)
    assert ws_data["count"] == 2
    by_path = {e["path"]: e for e in ws_data["outputs"]}
    assert by_path[str(full_ws)]["command"] == "status"
    assert by_path[str(manual.resolve())]["command"] == "notes list"
    assert by_path[str(manual.resolve())]["format"] == "json"
    assert ws_data["outputs"][0]["path"] == str(manual.resolve())
    ws_text = _invoke(["result", "list", "-w", str(ws2.root)])
    assert "notes list" in ws_text.stdout and str(full_ws) in ws_text.stdout
    assert "KB" in ws_text.stdout


# ── ⑤ --max-output 任意位置 / 0 / env / CUTLENS_OUTPUT_DIR 覆盖 ───────


def test_max_output_anywhere_and_env_precedence(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=160)
    spill = tmp_path / "spill"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))

    after = _invoke(
        ["status", "--json", "-w", str(ws.root), "--max-output", "800"]
    )
    data_after, _ = _receipt_json(after)
    assert data_after["output_budget"]["limit_chars"] == 800
    assert len(after.stdout) < 800

    before = _invoke(
        ["--max-output", "800", "status", "--json", "-w", str(ws.root)]
    )
    data_before, _ = _receipt_json(before)
    assert data_before["output_budget"]["limit_chars"] == 800
    assert len(before.stdout) < 800

    equals = _invoke(
        ["status", "--json", "--max-output=800", "-w", str(ws.root)]
    )
    data_equals, _ = _receipt_json(equals)
    assert data_equals["output_budget"]["limit_chars"] == 800
    assert len(equals.stdout) < 800

    # 环境变量阈值与 CLI 覆盖
    monkeypatch.setenv("CUTLENS_OUTPUT_BUDGET", "800")
    env_res = _invoke(["status", "--json", "-w", str(ws.root)])
    env_data, _ = _receipt_json(env_res)
    assert env_data["output_budget"]["limit_chars"] == 800
    override_zero = _invoke(
        ["status", "--json", "--max-output", "0", "-w", str(ws.root)]
    )
    assert len(json.loads(override_zero.stdout)["videos"]) == 160

    no_budget = _invoke(["status", "--json", "--no-output-budget", "-w", str(ws.root)])
    assert len(json.loads(no_budget.stdout)["videos"]) == 160

    # 纯开关校验与非法值
    for args, fragment in (
        (["status", "--no-output-budget", "true"], "纯开关"),
        (["status", "--max-output", "abc"], "--max-output"),
        (["status", "--max-output", "-5"], "--max-output"),
        (["status", "--max-output"], "--max-output"),
        (["status", "--max-output=abc"], "--max-output"),
    ):
        bad = _invoke(args)
        assert bad.exit_code == 2, (args, bad.output)
        assert fragment in bad.output


def test_invalid_env_budget_falls_back_to_default():
    assert output_mod.parse_env_budget({}) == 6000
    assert output_mod.parse_env_budget({"CUTLENS_OUTPUT_BUDGET": "0"}) == 0
    assert output_mod.parse_env_budget({"CUTLENS_OUTPUT_BUDGET": "1234"}) == 1234
    assert output_mod.parse_env_budget({"CUTLENS_OUTPUT_BUDGET": "abc"}) == 6000
    assert output_mod.parse_env_budget({"CUTLENS_OUTPUT_BUDGET": "-1"}) == 6000


def test_cutlens_output_dir_override_with_unicode_space_path(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=160)
    custom = tmp_path / "中文 自定义 输出"
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(custom))
    res = _invoke(["status", "--json", "-w", str(ws.root)])
    data, full = _receipt_json(res)
    assert full.parent == custom.resolve()
    assert not (ws.root / "outputs").exists()
    assert data["hint"]

    listed = _invoke(["result", "list", "--json"])
    assert json.loads(listed.stdout)["count"] == 1
    shown = _invoke(["result", "show", str(full), "--path", "video_count", "--json"])
    assert shown.exit_code == 0, shown.output
    assert json.loads(shown.stdout) == 160

    text_res = _invoke(["status", "-w", str(ws.root)])
    assert text_res.exit_code == 0
    texts = [p for p in _spill_files(custom) if p.suffix == ".txt"]
    assert len(texts) == 1
    head = _invoke(["result", "show", str(texts[0]), "--head", "2"])
    assert head.exit_code == 0, head.output
    assert "工作区" in head.stdout


# ── ⑥ spill 写失败降级不崩 ───────────────────────────────────────────


def test_spill_write_failure_degrades_safely(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=160)
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(blocker))

    res_json = _invoke(["status", "--json", "-w", str(ws.root)])
    assert res_json.exit_code == 0, res_json.output
    assert len(res_json.stdout) < 6000
    assert len(res_json.stdout.splitlines()) == 1
    data = json.loads(res_json.stdout)
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["output_budget"]["spilled"] is False
    assert data["output_budget"]["truncated"] is True
    assert "spill_error" in data["output_budget"]
    assert "full_output" not in data
    assert "落盘失败" in data["hint"]
    assert "落盘失败" in res_json.stderr
    assert "Traceback" not in res_json.stderr

    res_text = _invoke(["status", "-w", str(ws.root)])
    assert res_text.exit_code == 0, res_text.output
    assert len(res_text.stdout) < 6000
    assert "落盘失败" in res_text.stdout
    assert "省略" in res_text.stdout
    assert "工作区：" in res_text.stdout
    assert "落盘失败" in res_text.stderr
    assert "Traceback" not in res_text.stderr
    assert blocker.is_file() and blocker.read_text(encoding="utf-8") == "x"
    assert not (ws.root / "outputs").exists()


# ── ⑦ 工作区路径推断与无 -w 回退 ─────────────────────────────────────


def test_workspace_path_inference_unicode_and_space(tmp_path, monkeypatch):
    ws_root = tmp_path / "中文 工作 区"
    _make_ws(ws_root, count=160)
    monkeypatch.chdir(tmp_path)

    res = _invoke(["status", "--json", "-w", "中文 工作 区"])
    data, full = _receipt_json(res)
    assert full.parent == (ws_root / "outputs").resolve()
    assert data["output_budget"]["command"] == "status"

    listed = _invoke(["result", "list", "-w", "中文 工作 区", "--json"])
    assert listed.exit_code == 0, listed.output
    assert json.loads(listed.stdout)["count"] == 1

    selected = _invoke(
        ["result", "show", str(full), "--path", "videos", "--limit", "2", "--json"]
    )
    assert selected.exit_code == 0, selected.output
    assert len(json.loads(selected.stdout)) == 2

    text_res = _invoke(["status", "-w", "中文 工作 区"])
    assert text_res.exit_code == 0
    assert "[输出超预算]" in text_res.stdout
    assert "中文 工作 区" in text_res.stdout
    assert not (tmp_path / "outputs").exists()


def test_no_workspace_falls_back_to_cache(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    _make_ws(tmp_path / "cutlens-ws", count=160)

    res = _invoke(["status", "--json"])
    _data, full = _receipt_json(res)
    expected_dir = home / ".cache" / "cutlens" / "outputs"
    assert full.parent == expected_dir.resolve()
    assert "未指定 -w" in res.stderr  # stderr 提示不受捕获影响
    assert "未指定 -w" not in full.read_text(encoding="utf-8")
    assert not (tmp_path / "cutlens-ws" / "outputs").exists()
    assert not (tmp_path / "outputs").exists()

    listed = _invoke(["result", "list", "--json"])
    assert listed.exit_code == 0, listed.output
    list_data = json.loads(listed.stdout)
    assert list_data["dirs"] == [str(expected_dir)]
    assert list_data["count"] == 1
    assert list_data["outputs"][0]["path"] == str(full)


# ── 单元：预算解析、边界、数组回执、提取工具 ─────────────────────────


def test_extract_global_flags_and_workspace_inference(tmp_path, monkeypatch):
    cleaned, override, err = output_mod.extract_global_flags(
        ["status", "--json", "--max-output", "100", "-w", "ws"]
    )
    assert cleaned == ["status", "--json", "-w", "ws"]
    assert override == 100 and err is None

    cleaned, override, err = output_mod.extract_global_flags(
        ["--max-output=250", "notes", "list"]
    )
    assert cleaned == ["notes", "list"] and override == 250 and err is None

    cleaned, override, err = output_mod.extract_global_flags(
        ["notes", "--no-output-budget", "list"]
    )
    assert cleaned == ["notes", "list"] and override == 0 and err is None

    cleaned, override, err = output_mod.extract_global_flags(
        ["--max-output", "5", "--no-output-budget", "status"]
    )
    assert cleaned == ["status"] and override == 0 and err is None

    _, override, err = output_mod.extract_global_flags(["status", "--max-output", "x"])
    assert override is None and err is not None
    _, override, err = output_mod.extract_global_flags(["status", "--max-output"])
    assert err is not None

    assert output_mod.extract_workspace_arg(["notes", "list", "-w", "ws1"]) == Path("ws1")
    assert output_mod.extract_workspace_arg(["notes", "--workspace", "ws2"]) == Path("ws2")
    assert output_mod.extract_workspace_arg(["notes", "--workspace=ws 3"]) == Path("ws 3")
    assert output_mod.extract_workspace_arg(["notes", "-wws4"]) == Path("ws4")
    assert output_mod.extract_workspace_arg(["notes"]) is None

    assert output_mod.resolve_spill_dir(["x"], {"CUTLENS_OUTPUT_DIR": "/tmp/x"}) == Path("/tmp/x")
    assert output_mod.resolve_spill_dir(["-w", "wsx"], {}) == Path("wsx") / "outputs"
    assert output_mod.resolve_spill_dir([], {}) == Path.home() / ".cache" / "cutlens" / "outputs"


def test_apply_output_budget_boundary_and_array_receipt(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(tmp_path / "spill"))
    exact = "x" * 100
    res_exact = output_mod.apply_output_budget(
        exact, 100, args=[], command="unit"
    )
    assert res_exact.spilled is False
    assert res_exact.output == exact

    over_text = "abc\n" * 1000
    res_over = output_mod.apply_output_budget(
        over_text, 600, args=[], command="unit"
    )
    assert res_over.spilled is True
    assert res_over.full_output is not None
    assert Path(res_over.full_output).read_text(encoding="utf-8") == over_text
    assert len(res_over.output) < 600
    assert "[输出超预算]" in res_over.output

    array = [{"i": i, "text": "y" * 60} for i in range(300)]
    array_text = json.dumps(array, ensure_ascii=False, separators=(",", ":")) + "\n"
    res_array = output_mod.apply_output_budget(
        array_text, 6000, args=[], command="unit"
    )
    assert res_array.spilled is True and res_array.is_json is True
    data = json.loads(res_array.output)
    assert list(data)[:2] == ["schema_version", "ok"]
    assert data["output_budget"]["root_type"] == "array"
    assert data["output_budget"]["length"] == 300
    assert data["output_budget"]["item_types"]["object"] >= 1
    assert "items" not in data
    assert res_array.full_output is not None
    assert json.loads(Path(res_array.full_output).read_text(encoding="utf-8")) == array
    assert len(res_array.output) < 6000


def test_spill_content_reuses_identical_and_keeps_distinct(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(tmp_path / "spill"))
    text = "same content\n" * 100
    p1 = output_mod.spill_output(text, args=[], command="ignored", is_json=False)
    p2 = output_mod.spill_output(text, args=[], command="ignored", is_json=False)
    if p1 == p2:
        assert p1.read_text(encoding="utf-8") == text
    else:
        assert p1.read_text(encoding="utf-8") == text
        assert p2.read_text(encoding="utf-8") == text
    other = "other content\n" * 100
    p3 = output_mod.spill_output(other, args=[], command="ignored", is_json=False)
    assert p3.read_text(encoding="utf-8") == other


def test_result_show_direct_integer_params(tmp_path):
    path = tmp_path / "arr.json"
    path.write_text(
        json.dumps({"schema_version": 1, "ok": True, "items": list(range(10))}),
        encoding="utf-8",
    )
    out = output_mod.result_show(
        path=str(path), json_path="items", limit=3, offset=2, as_json=True
    )
    assert json.loads(out) == [2, 3, 4]
    with pytest.raises(output_mod.ResultError) as ei:
        output_mod.result_show(path=str(path), limit=-1)
    assert ei.value.code == output_mod.RESULT_ARGS
    assert ei.value.exit_code == 2


def test_spill_files_not_written_into_repo_tree(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path / "ws", count=160)
    monkeypatch.chdir(tmp_path)
    res = _invoke(["status", "--json", "-w", "ws"])
    _, full = _receipt_json(res)
    assert full.is_relative_to(ws.root.resolve() / "outputs")
    cutlens_dir = Path(__file__).resolve().parents[1]
    spill_re = re.compile(
        r"^\d{8}-\d{6}-\d{3}_[A-Za-z0-9-]+_[0-9a-f]{10}(?:-\d+)?\.(?:json|txt)$"
    )
    assert not [
        p for p in (cutlens_dir / "outputs").glob("*") if spill_re.match(p.name)
    ]
    assert not (cutlens_dir / "outputs").exists()
    assert not (tmp_path / "outputs").exists()


def test_brief_and_explain_small_outputs_respect_budget(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "segments": [
                    {"start_t": i * 4.0, "end_t": (i + 1) * 4.0, "reason": f"s{i}"}
                    for i in range(10)
                ]
            }
        ),
        encoding="utf-8",
    )
    spill = tmp_path / "spill"
    cases = [
        (["lint", str(plan), "--brief"], 0),
        (["lint", str(plan), "--json", "--brief"], 0),
        (["lint", str(plan), "--brief", "--style", "long_take"], 0),
        (["explain", "plan"], 0),
        (["explain", "--list"], 0),
        (["explain", "qc", "--json"], 0),
        (["explain", "--list", "--json"], 0),
        (["explain", "nope", "--json"], 2),
    ]
    for args, code in cases:
        monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))
        monkeypatch.delenv("CUTLENS_OUTPUT_BUDGET", raising=False)
        res_default = _invoke(args)
        assert res_default.exit_code == code, (args, res_default.output)
        assert len(res_default.stdout) < 6000, (args, len(res_default.stdout))

        monkeypatch.setenv("CUTLENS_OUTPUT_BUDGET", "0")
        res_off = _invoke(args)
        assert res_off.exit_code == code, (args, res_off.output)
        assert res_default.stdout == res_off.stdout, args
        assert res_default.stderr == res_off.stderr, args
        if "--json" in args:
            assert len(res_default.stdout.splitlines()) == 1
    assert _spill_files(spill) == []

    # 显式收紧预算时 explain 也走既有落盘/回执机制
    monkeypatch.setenv("CUTLENS_OUTPUT_DIR", str(spill))
    res_small = _invoke(["explain", "fields", "--json", "--max-output", "200"])
    assert res_small.exit_code == 0, res_small.output
    data, full = _receipt_json(res_small)
    assert data["output_budget"]["spilled"] is True
    assert json.loads(full.read_text(encoding="utf-8"))["topic"] == "fields"
