"""lint 镜头规范 + 审美配方卡 回归测试。"""

from __future__ import annotations

import pytest

from cutlens.lint import (
    LINT_STYLES,
    format_findings,
    lint_plan,
    normalize_lint_style,
    run_lint,
)
from cutlens.recipes import get_recipe, list_recipes, recipe_director_block


def _plan(segments):
    return {"intent": "测试", "segments": segments}


def test_recipes_builtin():
    names = {r.name for r in list_recipes()}
    assert {"high-energy", "warm-story", "vlog-quick"} <= names
    r = get_recipe("high-energy")
    block = recipe_director_block(r)
    assert "高燃卡点" in block and "1.2" in block and "hard_cut" in block


def test_lint_catches_violations():
    r = get_recipe("high-energy")
    findings = lint_plan(
        _plan(
            [
                {"start_t": 0, "end_t": 8, "reason": "开场太长"},  # R1 + R2
                {
                    "start_t": 8,
                    "end_t": 8.5,
                    "reason": "太碎",
                    "transition_after": "fade_black",
                },
                {"start_t": 8.5, "end_t": 12, "reason": "正常"},
            ]
        ),
        r,
    )
    rules = {f.rule for f in findings}
    assert "R1" in rules
    assert "R2" in rules
    assert "R5" in rules, "fade_black 不在片尾应报错"

    ok = lint_plan(
        _plan(
            [
                {
                    "start_t": 0,
                    "end_t": 2.5,
                    "reason": "钩子",
                    "transition_after": "hard_cut",
                },
                {"start_t": 2.5, "end_t": 5, "reason": "推进"},
                {"start_t": 5, "end_t": 7.5, "reason": "收尾"},
            ]
        ),
        r,
    )
    assert ok == [], format_findings(ok)


def test_lint_styles_long_take_alias_and_invalid():
    assert LINT_STYLES == ("standard", "full_clip", "long_take")
    assert normalize_lint_style("story") == "long_take"
    assert normalize_lint_style(" Story ") == "long_take"
    assert normalize_lint_style("long-take") == "long_take"
    assert normalize_lint_style("full_clip") == "full_clip"
    assert normalize_lint_style("") == "standard"
    with pytest.raises(ValueError, match="long_take"):
        normalize_lint_style("storyboard")
    with pytest.raises(ValueError, match="story"):
        normalize_lint_style("mystery")


def _long_segments() -> list[dict[str, object]]:
    return [
        {"start_t": 0, "end_t": 11, "reason": "长镜头开场"},
        {"start_t": 11, "end_t": 23, "reason": "过程完整保留"},
        {"start_t": 23, "end_t": 34, "reason": "长镜收束"},
    ]


def test_lint_long_take_suppresses_rhythm_and_keeps_structure():
    r = get_recipe("warm-story")
    plan = _plan(_long_segments())
    std = lint_plan(plan, r)
    assert {f.rule for f in std} == {"R1", "R2", "R3"}
    assert all(f.level == "warn" for f in std)

    assert lint_plan({**plan, "style": "long_take"}, r) == []
    assert lint_plan({**plan, "style": "story"}, r) == []
    rep = run_lint({**plan, "style": "story"}, r)
    assert rep.style == "long_take"
    assert rep.findings == [] and len(rep.suppressed) == 7

    bad_segments = _long_segments()
    bad_segments[0]["transition_after"] = "fade_black"
    bad = {**plan, "style": "story", "segments": bad_segments}
    rep_bad = run_lint(bad, r)
    assert rep_bad.style == "long_take"
    assert [f.rule for f in rep_bad.errors] == ["R5"]
    assert rep_bad.warnings == []
    assert len(rep_bad.suppressed) == 7
