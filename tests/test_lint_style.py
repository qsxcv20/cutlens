"""lint 风格配置（full_clip / long_take）与紧凑摘要输出测试。"""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from cutlens.cli import app
from cutlens.lint import (
    count_by_rule,
    format_report,
    lint_plan,
    normalize_lint_style,
    run_lint,
)
from cutlens.recipes import get_recipe

runner = CliRunner()


def _ten_clip_plan(**extra):
    plan = {
        "intent": "十段完整保留",
        "segments": [
            {"video": "v1", "start_t": 0, "end_t": 15, "reason": "保留整段"}
            for _ in range(10)
        ],
    }
    plan.update(extra)
    return plan


def _long_take_plan(**extra):
    plan = {
        "intent": "长镜头叙事",
        "segments": [
            {"video": "v1", "start_t": 0, "end_t": 10, "reason": "长镜头开场"},
            {"video": "v1", "start_t": 10, "end_t": 22, "reason": "保留完整过程"},
            {"video": "v1", "start_t": 22, "end_t": 32, "reason": "长镜延续"},
            {"video": "v1", "start_t": 32, "end_t": 46, "reason": "长镜收束"},
        ],
    }
    plan.update(extra)
    return plan


def _write(tmp_path: Path, plan: dict) -> Path:
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    return p


def test_standard_ten_clips_original_noise_and_full_clip_suppresses():
    recipe = get_recipe("high-energy")
    rep = run_lint(_ten_clip_plan(), recipe)
    assert rep.style == "standard"
    assert len(rep.findings) == 21 and rep.suppressed == []
    assert count_by_rule(rep.findings) == {"R1": 1, "R2": 10, "R3": 10}

    rep2 = run_lint(_ten_clip_plan(style="full_clip"), recipe)
    assert rep2.style == "full_clip"
    assert rep2.findings == [] and rep2.errors == [] and rep2.warnings == []
    assert len(rep2.suppressed) == 21
    assert count_by_rule(rep2.suppressed) == {"R1": 1, "R2": 10, "R3": 10}
    assert lint_plan(_ten_clip_plan(style="full_clip"), recipe) == []


def test_full_clip_still_enforces_correctness_rules():
    plan = _ten_clip_plan(style="full_clip")
    plan["segments"][1]["transition_after"] = "自制花字"
    plan["segments"][2]["transition_after"] = "fade_black"
    plan["segments"][3].pop("reason")
    rep = run_lint(plan, get_recipe("high-energy"))
    assert rep.style == "full_clip"
    assert {f.rule for f in rep.findings} == {"R4", "R5", "R6"}
    assert all(f.level == "error" for f in rep.findings)
    assert len(rep.suppressed) > 0


def test_cli_default_json_and_full_clip_json(tmp_path):
    p = _write(tmp_path, _ten_clip_plan())
    res = runner.invoke(app, ["lint", str(p), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["errors"] == 0 and data["warnings"] == 21
    assert data["style"] == "standard" and data["suppressed"] == 0
    assert len(data["findings"]) == 21

    res2 = runner.invoke(app, ["lint", str(p), "--style", "full_clip", "--json"])
    assert res2.exit_code == 0, res2.output
    data2 = json.loads(res2.stdout)
    assert data2["ok"] is True and data2["errors"] == 0 and data2["warnings"] == 0
    assert data2["style"] == "full_clip" and data2["suppressed"] == 21
    assert data2["findings"] == []
    assert len(res2.stdout) < 400


def test_cli_plan_style_and_cli_override(tmp_path):
    p = _write(tmp_path, _ten_clip_plan(style="full_clip"))
    res = runner.invoke(app, ["lint", str(p), "--json"])
    data = json.loads(res.stdout)
    assert res.exit_code == 0 and data["warnings"] == 0 and data["suppressed"] == 21

    res_override = runner.invoke(
        app, ["lint", str(p), "--style", "standard", "--json"]
    )
    data_override = json.loads(res_override.stdout)
    assert res_override.exit_code == 0
    assert data_override["style"] == "standard"
    assert data_override["warnings"] == 21 and data_override["suppressed"] == 0

    bad = _write(tmp_path, _ten_clip_plan(style="mystery"))
    res_bad = runner.invoke(app, ["lint", str(bad), "--json"])
    assert res_bad.exit_code == 1
    err = json.loads(res_bad.stdout)
    assert err["ok"] is False and err["error"]["code"] == "LINT_FAILED"
    assert "full_clip" in err["error"]["message"]
    assert "long_take" in err["error"]["message"]
    assert "story" in err["error"]["message"]

    res_bad_cli = runner.invoke(
        app, ["lint", str(p), "--style", "mystery", "--json"]
    )
    assert res_bad_cli.exit_code == 1
    assert json.loads(res_bad_cli.stdout)["error"]["code"] == "LINT_FAILED"


def test_cli_summary_text_is_one_line(tmp_path):
    p = _write(tmp_path, _ten_clip_plan())
    res = runner.invoke(
        app, ["lint", str(p), "--style", "full_clip", "--summary"]
    )
    assert res.exit_code == 0, res.output
    out = res.stdout.strip()
    assert "\n" not in out
    assert "lint 通过" in out and "0 error" in out and "0 warning" in out
    assert "style=full_clip" in out and "抑制 21 条节奏建议" in out
    assert "R1×1" in out and "R2×10" in out and "R3×10" in out
    assert "段 1 长达" not in out


def test_cli_summary_json_compact(tmp_path):
    p = _write(tmp_path, _ten_clip_plan())
    res = runner.invoke(
        app,
        ["lint", str(p), "--style", "full_clip", "--summary", "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data == {
        "schema_version": 1,
        "ok": True,
        "style": "full_clip",
        "errors": 0,
        "warnings": 0,
        "suppressed": 21,
        "rule_counts": {},
        "suppressed_rules": {"R1": 1, "R2": 10, "R3": 10},
        "findings": [],
    }
    assert len(res.stdout) < 320

    # 只有被抑制的节奏建议时，--strict 也不该失败
    strict_res = runner.invoke(
        app,
        [
            "lint",
            str(p),
            "--style",
            "full_clip",
            "--summary",
            "--json",
            "--strict",
        ],
    )
    assert strict_res.exit_code == 0, strict_res.output

    # 普通模式下摘要仍给出 warning 规则分布
    res_std = runner.invoke(app, ["lint", str(p), "--summary", "--json"])
    assert res_std.exit_code == 0, res_std.output
    data_std = json.loads(res_std.stdout)
    assert data_std["warnings"] == 21 and data_std["suppressed"] == 0
    assert data_std["findings"] == []
    assert data_std["rule_counts"] == {"R1": 1, "R2": 10, "R3": 10}
    assert len(res_std.stdout) < 320


def test_cli_summary_with_errors_still_lists_error_details(tmp_path):
    plan = _ten_clip_plan(style="full_clip")
    plan["segments"][0].pop("reason")
    p = _write(tmp_path, plan)

    res = runner.invoke(app, ["lint", str(p), "--summary", "--json"])
    assert res.exit_code == 3, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["errors"] == 1 and data["warnings"] == 0
    assert data["suppressed"] == 21
    assert len(data["findings"]) == 1 and data["findings"][0]["rule"] == "R6"
    assert data["suppressed_rules"] == {"R1": 1, "R2": 10, "R3": 10}

    res_text = runner.invoke(app, ["lint", str(p), "--summary"])
    assert res_text.exit_code == 3
    out = res_text.stdout
    assert "lint 未通过" in out and "1 error" in out
    assert "R6" in out and "缺 reason" in out
    assert "抑制 21 条" in out


def test_long_take_and_story_alias_suppress_rhythm_only():
    recipe = get_recipe("warm-story")

    std = run_lint(_long_take_plan(), recipe)
    assert std.style == "standard"
    assert std.suppressed == []
    assert count_by_rule(std.findings) == {"R1": 1, "R2": 4, "R3": 4}
    assert any("长达" in f.message for f in std.findings if f.rule == "R2")
    assert all(f.level == "warn" for f in std.findings)

    rep = run_lint(_long_take_plan(style="long_take"), recipe)
    assert rep.style == "long_take"
    assert rep.findings == [] and rep.errors == [] and rep.warnings == []
    assert len(rep.suppressed) == 9
    assert count_by_rule(rep.suppressed) == {"R1": 1, "R2": 4, "R3": 4}
    assert lint_plan(_long_take_plan(style="long_take"), recipe) == []

    alias = run_lint(_long_take_plan(style="story"), recipe)
    assert alias.style == "long_take"
    assert alias.findings == []
    assert count_by_rule(alias.suppressed) == {"R1": 1, "R2": 4, "R3": 4}

    assert normalize_lint_style("story") == "long_take"
    assert normalize_lint_style(" Long-Take ") == "long_take"
    assert normalize_lint_style("full_clip") == "full_clip"
    assert normalize_lint_style(None) == "standard"


def test_long_take_still_enforces_structure_rules():
    plan = _long_take_plan(style="long_take")
    plan["segments"][0]["transition_after"] = "自制花字"  # R4
    plan["segments"][1]["transition_after"] = "fade_black"  # R5
    plan["segments"][2]["effects"] = [{"type": "glitter", "start_t": 0}]  # R9
    plan["segments"][3]["matte"] = {"shape": "rect"}  # R7
    plan["subtitles"] = {
        "cues": [{"start": 0, "end": 1, "text": "x"}],
        "style": {"position": "left"},
    }  # R8
    rep = run_lint(plan, get_recipe("warm-story"))
    assert rep.style == "long_take"
    assert {f.rule for f in rep.errors} == {"R4", "R5", "R7", "R8", "R9"}
    assert rep.warnings == []
    assert len(rep.suppressed) == 9
    assert all(f.level == "error" for f in rep.findings)

    # 别名 story 同样不隐藏结构错误
    alias_plan = _long_take_plan(style="story")
    alias_plan["segments"][0].pop("reason")
    alias_rep = run_lint(alias_plan, get_recipe("warm-story"))
    assert alias_rep.style == "long_take"
    assert {f.rule for f in alias_rep.findings} == {"R6"}
    assert alias_rep.errors and len(alias_rep.suppressed) == 9


def test_cli_long_take_and_story_alias_json(tmp_path):
    p = _write(tmp_path, _long_take_plan())
    std = runner.invoke(app, ["lint", str(p), "--json"])
    assert std.exit_code == 0, std.output
    data_std = json.loads(std.stdout)
    assert data_std["style"] == "standard"
    assert data_std["warnings"] == 9 and data_std["suppressed"] == 0
    assert len(data_std["findings"]) == 9

    for style_value in ("long_take", "story"):
        res = runner.invoke(
            app, ["lint", str(p), "--style", style_value, "--json"]
        )
        assert res.exit_code == 0, res.output
        data = json.loads(res.stdout)
        assert data["ok"] is True
        assert data["style"] == "long_take"
        assert data["errors"] == 0 and data["warnings"] == 0
        assert data["suppressed"] == 9 and data["findings"] == []

    story_dir = tmp_path / "story_plan"
    story_dir.mkdir()
    story_plan = _write(story_dir, _long_take_plan(style="story"))
    res_plan = runner.invoke(app, ["lint", str(story_plan), "--json"])
    assert res_plan.exit_code == 0, res_plan.output
    data_plan = json.loads(res_plan.stdout)
    assert data_plan["style"] == "long_take" and data_plan["suppressed"] == 9
    assert data_plan["warnings"] == 0 and data_plan["findings"] == []

    override = runner.invoke(
        app, ["lint", str(story_plan), "--style", "standard", "--json"]
    )
    assert override.exit_code == 0, override.output
    data_override = json.loads(override.stdout)
    assert data_override["style"] == "standard"
    assert data_override["warnings"] == 9 and data_override["suppressed"] == 0


def test_cli_long_take_summary_text_and_json(tmp_path):
    p = _write(tmp_path, _long_take_plan())
    res = runner.invoke(
        app, ["lint", str(p), "--style", "long_take", "--summary"]
    )
    assert res.exit_code == 0, res.output
    out = res.stdout.strip()
    assert "\n" not in out
    assert "lint 通过" in out and "0 error" in out and "0 warning" in out
    assert "style=long_take" in out and "抑制 9 条节奏建议" in out
    assert "R1×1" in out and "R2×4" in out and "R3×4" in out

    summ = runner.invoke(
        app,
        ["lint", str(p), "--style", "story", "--summary", "--json"],
    )
    assert summ.exit_code == 0, summ.output
    assert json.loads(summ.stdout) == {
        "schema_version": 1,
        "ok": True,
        "style": "long_take",
        "errors": 0,
        "warnings": 0,
        "suppressed": 9,
        "rule_counts": {},
        "suppressed_rules": {"R1": 1, "R2": 4, "R3": 4},
        "findings": [],
    }

    strict = runner.invoke(
        app,
        [
            "lint",
            str(p),
            "--style",
            "long_take",
            "--summary",
            "--json",
            "--strict",
        ],
    )
    assert strict.exit_code == 0, strict.output

    # 结构错误在 long_take 下仍失败并保留错误明细
    bad_plan = _long_take_plan(style="long_take")
    bad_plan["segments"][0].pop("reason")
    bad_dir = tmp_path / "bad_plan"
    bad_dir.mkdir()
    bad = _write(bad_dir, bad_plan)
    res_bad = runner.invoke(app, ["lint", str(bad), "--summary", "--json"])
    assert res_bad.exit_code == 3, res_bad.output
    data_bad = json.loads(res_bad.stdout)
    assert data_bad["ok"] is False and data_bad["style"] == "long_take"
    assert data_bad["errors"] == 1 and data_bad["warnings"] == 0
    assert data_bad["suppressed"] == 9
    assert [f["rule"] for f in data_bad["findings"]] == ["R6"]
    assert data_bad["suppressed_rules"] == {"R1": 1, "R2": 4, "R3": 4}

    res_text = runner.invoke(app, ["lint", str(bad), "--summary"])
    assert res_text.exit_code == 3
    text_out = res_text.stdout
    assert "lint 未通过" in text_out and "1 error" in text_out
    assert "style=long_take" in text_out and "R6" in text_out
    assert "抑制 9 条节奏建议" in text_out


def test_format_report_long_take_mentions_style_and_suppressed():
    report = run_lint(_long_take_plan(style="long_take"), get_recipe("warm-story"))
    text = format_report(report)
    assert "lint 通过" in text
    assert "style=long_take" in text
    assert "已抑制 9 条节奏建议" in text
    assert "R2×4" in text
