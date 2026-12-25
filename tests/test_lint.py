"""lint 镜头规范 + 审美配方卡 回归测试。"""

from __future__ import annotations

from cutlens.lint import format_findings, lint_plan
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
