"""--fields JSON 字段裁剪：默认输出不变、嵌套/列表投影、保留键、错误与退出码。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cutlens.agentout import FieldsError, project_payload
from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.workspace import Workspace

runner = CliRunner()

SAMPLE = {
    "schema_version": 1,
    "ok": True,
    "video_id": "abc",
    "duration": 12.5,
    "parts": [
        {"index": 1, "path": "/a.mp4", "extra": "x"},
        {"index": 2, "path": "/b.mp4", "extra": "y"},
    ],
    "segments": [
        {
            "start_t": 0.0,
            "end_t": 2.0,
            "reason": "开场",
            "matte": {"targets": ["cat"], "feather": 0},
        },
        {
            "start_t": 2.0,
            "end_t": 4.0,
            "reason": "结尾",
            "matte": {"targets": ["dog"], "feather": 2},
        },
    ],
    "nested": {"a": {"b": {"c": 1, "d": 2}}},
}


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _single_json(res, exit_code: int = 0) -> dict:
    assert res.exit_code == exit_code, res.output
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"应只输出一行 JSON：{res.stdout!r}"
    return json.loads(lines[0])


def _assert_canonical_line(res, data: dict) -> None:
    """未传 --fields 时保持原来的紧凑单行格式（逐字节一致）。"""
    assert res.stdout.strip() == json.dumps(
        data, ensure_ascii=False, separators=(",", ":")
    )


@pytest.fixture(scope="module")
def video(tmp_path_factory) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path_factory.mktemp("media") / "fieldtrim.mp4"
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
            "color=c=green:s=320x240:d=2:r=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2:sample_rate=44100",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-shortest",
            str(out),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    return out


@pytest.fixture(scope="module")
def ws_and_vid(video: Path, tmp_path_factory):
    ws_dir = tmp_path_factory.mktemp("wsroot") / "ws"
    ws = Workspace(ws_dir).ensure()
    vid = analyze_video(ws, video, fps=1.0, embedder_name="hash")
    return ws_dir, vid


# ── project_payload 单元语义 ───────────────────────────────────────────


def test_project_none_returns_original_payload():
    assert project_payload(SAMPLE, None) is SAMPLE


def test_project_top_level_and_meta_preserved():
    out = project_payload(SAMPLE, "video_id,duration")
    assert out == {
        "schema_version": 1,
        "ok": True,
        "video_id": "abc",
        "duration": 12.5,
    }
    # 选字段顺序稳定：元字段在前，其后按 --fields 顺序
    assert list(out) == ["schema_version", "ok", "video_id", "duration"]
    # 用户只点名字段也不会丢掉 schema_version/ok
    assert list(project_payload(SAMPLE, "duration")) == [
        "schema_version",
        "ok",
        "duration",
    ]


def test_project_meta_only_when_payload_has_it():
    out = project_payload({"video_id": "v", "count": 2}, "count")
    assert out == {"count": 2}
    assert project_payload({"schema_version": 1, "x": 1}, "x") == {
        "schema_version": 1,
        "x": 1,
    }


def test_project_nested_paths_merge_under_shared_root():
    out = project_payload(
        SAMPLE, "segments.start_t,segments.end_t,segments.matte.targets"
    )
    assert out["segments"] == [
        {"start_t": 0.0, "end_t": 2.0, "matte": {"targets": ["cat"]}},
        {"start_t": 2.0, "end_t": 4.0, "matte": {"targets": ["dog"]}},
    ]
    assert "reason" not in out["segments"][0]
    deep = project_payload(SAMPLE, "nested.a.b.c")
    assert deep["nested"] == {"a": {"b": {"c": 1}}}


def test_project_list_of_dicts_maps_each_element():
    out = project_payload(SAMPLE, "parts.index,parts.path")
    assert out["parts"] == [
        {"index": 1, "path": "/a.mp4"},
        {"index": 2, "path": "/b.mp4"},
    ]
    # 整列选中则原样保留
    out = project_payload(SAMPLE, "segments")
    assert out["segments"] == SAMPLE["segments"]


@pytest.mark.parametrize(
    ("fields", "fragment"),
    [
        ("", "空字段"),
        (" , ", "空字段"),
        ("video_id,", "空字段"),
        ("video_id,,duration", "空字段"),
        ("segments..start_t", "语法错误"),
        (".video_id", "语法错误"),
        ("video_id.", "语法错误"),
        ("video id", "语法错误"),
    ],
)
def test_project_invalid_syntax_raises_fields_invalid(fields: str, fragment: str):
    with pytest.raises(FieldsError) as ei:
        project_payload(SAMPLE, fields)
    assert ei.value.code == "FIELDS_INVALID"
    assert fragment in ei.value.message
    assert ei.value.hint


def test_project_missing_field_raises_fields_invalid_with_hint():
    with pytest.raises(FieldsError) as ei:
        project_payload(SAMPLE, "video_id,nope")
    assert ei.value.code == "FIELDS_INVALID"
    assert "nope" in ei.value.message
    assert "video_id" in ei.value.hint

    with pytest.raises(FieldsError) as ei:
        project_payload(SAMPLE, "segments.nope")
    assert "segments[0].nope" in ei.value.message
    assert "start_t" in ei.value.hint

    with pytest.raises(FieldsError) as ei:
        project_payload(SAMPLE, "segments.matte.missing")
    assert "segments[0].matte.missing" in ei.value.message

    with pytest.raises(FieldsError) as ei:
        project_payload(SAMPLE, "video_id.duration")
    assert "video_id.duration" in ei.value.message
    assert "不能再取子字段" in ei.value.message


# ── CLI：默认输出不变 + --fields 投影 ─────────────────────────────────


def test_status_json_default_unchanged_and_fields(tmp_path):
    ws = tmp_path / "ws"
    base = _invoke(["status", "-w", ws, "--json"])
    full = _single_json(base)
    assert set(full) == {
        "schema_version",
        "workspace",
        "videos",
        "video_count",
        "events",
        "hint",
    }
    _assert_canonical_line(base, full)

    proj = _single_json(
        _invoke(["status", "-w", ws, "--json", "--fields", "video_count,events"])
    )
    assert proj == {
        "schema_version": 1,
        "video_count": full["video_count"],
        "events": full["events"],
    }
    assert list(proj) == ["schema_version", "video_count", "events"]

    # 非 --json：--fields 被忽略，文本输出逐字不变（即使字段名非法）
    text = _invoke(["status", "-w", ws])
    text_with_fields = _invoke(["status", "-w", ws, "--fields", "no_such_field"])
    assert text_with_fields.exit_code == 0
    assert text_with_fields.stdout == text.stdout


def test_lint_summary_json_default_unchanged_and_fields(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "intent": "字段裁剪",
                "style": "full_clip",
                "segments": [
                    {"video": "v1", "start_t": 0, "end_t": 15, "reason": "保留整段"}
                    for _ in range(10)
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    base = _invoke(["lint", plan, "--summary", "--json"])
    full = _single_json(base)
    assert full["ok"] is True and full["style"] == "full_clip"
    _assert_canonical_line(base, full)

    proj = _single_json(
        _invoke(
            [
                "lint",
                plan,
                "--summary",
                "--json",
                "--fields",
                "errors,warnings,rule_counts",
            ]
        )
    )
    assert proj == {
        "schema_version": 1,
        "ok": True,
        "errors": full["errors"],
        "warnings": full["warnings"],
        "rule_counts": full["rule_counts"],
    }
    assert "style" not in proj and "suppressed" not in proj
    assert "findings" not in proj

    # 列表逐项投影：findings 只留 rule；有 error 时退出码仍为 3
    err_plan = tmp_path / "err.json"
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
    full_err = _single_json(_invoke(["lint", err_plan, "--summary", "--json"]), 3)
    proj_err = _single_json(
        _invoke(
            [
                "lint",
                err_plan,
                "--summary",
                "--json",
                "--fields",
                "errors,findings.rule",
            ]
        ),
        3,
    )
    assert proj_err["ok"] is False
    assert proj_err["errors"] == full_err["errors"] >= 1
    assert proj_err["findings"] == [{"rule": f["rule"]} for f in full_err["findings"]]
    assert all(list(f) == ["rule"] for f in proj_err["findings"])


def test_shots_summary_json_fields(ws_and_vid):
    ws_dir, vid = ws_and_vid
    base = _invoke(["shots", vid, "-w", ws_dir, "--summary", "--json"])
    full = _single_json(base)
    assert full["schema_version"] == 1 and full["shots"]
    _assert_canonical_line(base, full)

    proj = _single_json(
        _invoke(
            [
                "shots",
                vid,
                "-w",
                ws_dir,
                "--summary",
                "--json",
                "--fields",
                "video_id,shots.index,shots.start_t,shots.end_t",
            ]
        )
    )
    assert list(proj) == ["schema_version", "video_id", "shots"]
    assert proj["video_id"] == vid
    assert len(proj["shots"]) == len(full["shots"])
    for got, want in zip(proj["shots"], full["shots"], strict=True):
        assert got == {
            "index": want["index"],
            "start_t": want["start_t"],
            "end_t": want["end_t"],
        }
    assert len(json.dumps(proj, ensure_ascii=False)) < len(
        json.dumps(full, ensure_ascii=False)
    )


def test_render_dry_run_json_fields(tmp_path, ws_and_vid):
    ws_dir, vid = ws_and_vid
    plan = {
        "video": vid,
        "intent": "字段裁剪",
        "segments": [{"start_t": 0.0, "end_t": 1.5, "reason": "测试"}],
    }
    pf = tmp_path / "plan.json"
    pf.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "dry_out.mp4"

    base = _invoke(
        ["render", pf, "-o", out, "-w", ws_dir, "--dry-run", "--json"]
    )
    full = _single_json(base)
    assert full["ok"] is True and full["dry_run"] is True
    assert "segments" in full and "parts" in full
    _assert_canonical_line(base, full)

    proj = _single_json(
        _invoke(
            [
                "render",
                pf,
                "-o",
                out,
                "-w",
                ws_dir,
                "--dry-run",
                "--json",
                "--fields",
                "expected_duration,segments.start_t,segments.end_t",
            ]
        )
    )
    assert list(proj) == ["schema_version", "ok", "expected_duration", "segments"]
    assert proj["ok"] is True
    assert proj["expected_duration"] == full["expected_duration"]
    assert len(proj["segments"]) == len(full["segments"])
    for got, want in zip(proj["segments"], full["segments"], strict=True):
        assert got == {"start_t": want["start_t"], "end_t": want["end_t"]}
    assert not out.exists()


# ── 非法字段：结构化 FIELDS_INVALID + 退出码 2 ──────────────────────────


def test_invalid_fields_cli_error_and_exit_code(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "style": "full_clip",
                "segments": [
                    {"video": "v1", "start_t": 0, "end_t": 15, "reason": "保留"}
                ],
            }
        ),
        encoding="utf-8",
    )
    cases = [
        ("nope", "字段不存在"),
        ("segments..start_t", "语法错误"),
        ("errors,", "空字段"),
        ("", "空字段"),
    ]
    for fields, fragment in cases:
        res = _invoke(
            ["lint", plan, "--summary", "--json", "--fields", fields]
        )
        data = _single_json(res, exit_code=2)
        assert data["schema_version"] == 1 and data["ok"] is False
        assert data["error"]["code"] == "FIELDS_INVALID"
        assert fragment in data["error"]["message"]
        assert data["error"].get("hint")

    res = _invoke(["status", "-w", tmp_path / "ws", "--json", "--fields", "nope"])
    data = _single_json(res, exit_code=2)
    assert data["error"]["code"] == "FIELDS_INVALID"
    assert "nope" in data["error"]["message"]

    # 列表内字段缺失同样报 FIELDS_INVALID（定位到具体元素）
    err_plan = tmp_path / "err.json"
    err_plan.write_text(
        json.dumps(
            {
                "segments": [
                    {"start_t": 0, "end_t": 2, "transition_after": "fade_black"}
                ]
            }
        ),
        encoding="utf-8",
    )
    res = _invoke(
        ["lint", err_plan, "--summary", "--json", "--fields", "findings.no_such"]
    )
    data = _single_json(res, exit_code=2)
    assert data["error"]["code"] == "FIELDS_INVALID"
    assert "findings[0].no_such" in data["error"]["message"]


def test_asset_list_json_and_fields(tmp_path):
    ws = tmp_path / "ws"
    base = _invoke(["asset", "list", "-w", ws, "--json"])
    full = _single_json(base)
    assert full == {"schema_version": 1, "ok": True, "count": 0, "assets": []}
    _assert_canonical_line(base, full)

    proj = _single_json(
        _invoke(["asset", "list", "-w", ws, "--json", "--fields", "count"])
    )
    assert proj == {"schema_version": 1, "ok": True, "count": 0}

    txt = _invoke(["asset", "list", "-w", ws])
    assert txt.exit_code == 0 and "素材库为空" in txt.output
