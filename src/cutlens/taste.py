"""审美沉淀：案例库 + 口味画像 + 对比评分。

审美不用模板灌，用经验攒：
- 案例库：剪成过的计划 + 当时的为什么，按需借参考（不是套模板）；
- 口味画像：每次取舍/偏好记一笔，越用越懂你（私有、活的）；
- 对比评分：同一意图的多个变体用代理分排序，人选完再写回口味。
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from cutlens.recipes import Recipe
from cutlens.workspace import Workspace


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def save_case(
    ws: Workspace,
    name: str,
    plan: dict[str, Any],
    note: str,
    *,
    recipe: str = "",
) -> str:
    case_id = f"case-{uuid.uuid4().hex[:8]}"
    conn = ws.connect()
    try:
        conn.execute(
            "INSERT INTO cases (id, name, recipe, plan, note, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                case_id,
                name,
                recipe,
                json.dumps(plan, ensure_ascii=False),
                note,
                _now(),
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return case_id


def list_cases(ws: Workspace) -> list[dict[str, Any]]:
    conn = ws.connect()
    try:
        rows = conn.execute("SELECT * FROM cases ORDER BY created_at").fetchall()
    finally:
        conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["plan"] = json.loads(d["plan"])
        out.append(d)
    return out


def record_verdict(ws: Workspace, question: str, choice: str, reason: str) -> None:
    conn = ws.connect()
    try:
        conn.execute(
            "INSERT INTO verdicts (question, choice, reason, created_at)"
            " VALUES (?, ?, ?, ?)",
            (question, choice, reason, _now()),
        )
        conn.commit()
    finally:
        conn.close()


def taste_profile(ws: Workspace) -> str:
    conn = ws.connect()
    try:
        rows = conn.execute(
            "SELECT question, choice, reason, created_at FROM verdicts ORDER BY created_at"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return "口味画像为空：多做几次对比选择/偏好记录就开始积累。"
    lines = [f"# 口味画像（{len(rows)} 笔偏好）"]
    for r in rows:
        lines.append(
            f"- [{str(r['created_at'])[:10]}] {r['question']} → 选「{r['choice']}」：{r['reason']}"
        )
    return "\n".join(lines)


def score_plan(plan: dict[str, Any], recipe: Recipe) -> dict[str, Any]:
    """代理评分（不是审美本身，是可比的近似）：节奏拟合 + 多样性 + 钩子。"""
    segs = plan.get("segments") or []
    if not segs:
        return {"score": 0, "verdict": "空计划", "details": {}}
    lo, hi = recipe.shot_sec
    durs = [float(s["end_t"]) - float(s["start_t"]) for s in segs]
    fit = sum(1 for d in durs if lo <= d <= hi) / len(durs)
    hook_ok = 1.0 if durs[0] <= recipe.hook_sec else 0.0
    sources = {str(s.get("video", "")) for s in segs}
    reasons = {str(s.get("reason", "")) for s in segs}
    variety = min(1.0, (len(sources) * 0.4 + len(reasons) * 0.1))
    score = round(100 * (fit * 0.5 + hook_ok * 0.2 + variety * 0.3), 1)
    return {
        "score": score,
        "verdict": f"代理分 {score}/100（节奏拟合 {fit:.0%}，钩子 {'✓' if hook_ok else '✗'}，多样性 {variety:.2f}）",
        "details": {
            "pace_fit": round(fit, 3),
            "hook_ok": bool(hook_ok),
            "variety": round(variety, 3),
            "dur_min": round(min(durs), 2),
            "dur_max": round(max(durs), 2),
        },
    }
