"""挪刀微调：在候选刀位格上做离散搜索，把能量 E 往小里推。

- 镜头选择、顺序、理由全冻结，只动 start_t / end_t（毫秒级）；
- 候选格 = 邻域均匀步进 ∪ 节拍点 ∪ 静止点；逐刀坐标下降，E 变好才落刀；
- 抛光结果只是默认建议，人可否决（剪辑师红线）。
"""

from __future__ import annotations

import copy
from typing import Any

from cutlens.energy import (
    DEFAULT_MIN_DUR,
    VideoData,
    evaluate_plan,
    is_movable,
    load_video_data,
    resolve_video_key,
)
from cutlens.recipes import Recipe
from cutlens.workspace import Workspace


def _candidates(
    vd: VideoData, t: float, *, radius: float, step: float
) -> list[float]:
    """刀位候选：均匀步进 ∪ 节拍点 ∪ 静止点，全部落在 ±radius 内。"""
    lo, hi = t - radius, t + radius
    cands: set[float] = set()
    n = max(1, round(radius / step))
    for k in range(-n, n + 1):
        cands.add(round(t + k * step, 3))
    for b in vd.beats:
        if lo <= b <= hi:
            cands.add(round(b, 3))
    for z in vd.zero_times():
        if lo <= z <= hi:
            cands.add(round(z, 3))
    return sorted(c for c in cands if lo <= c <= hi)


def polish_plan(
    ws: Workspace,
    plan: dict[str, Any],
    recipe: Recipe,
    *,
    radius: float = 0.2,
    step: float = 0.04,
    min_dur: float = DEFAULT_MIN_DUR,
    no_cut_ranges: list[tuple[float, float]] | None = None,
    weights: dict[str, float] | None = None,
    max_passes: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """逐刀坐标下降：返回（抛光后计划，报告）。

    报告含 E 前后、每刀移动明细；E 没变好就原样返回（不许变坏）。
    """
    ranges = no_cut_ranges or []
    cache: dict[str, VideoData] = {}
    segs = plan.get("segments") or []
    if not segs:
        raise ValueError("计划没有 segments")

    current = copy.deepcopy(plan)
    e_before = evaluate_plan(ws, current, recipe, weights=weights, cache=cache)["E"]
    moves: list[dict[str, Any]] = []

    for _ in range(max_passes):
        improved = False
        for i, seg in enumerate(current["segments"], start=1):
            vd = load_video_data(ws, resolve_video_key(current, seg), cache)
            for kind in ("start", "end"):
                key = "start_t" if kind == "start" else "end_t"
                t0 = float(seg[key])
                e0 = evaluate_plan(ws, current, recipe, weights=weights, cache=cache)["E"]
                best_t, best_e = t0, e0
                for t in _candidates(vd, t0, radius=radius, step=step):
                    if t == t0:
                        continue
                    if not is_movable(
                        current, i, kind, t,
                        min_dur=min_dur, no_cut_ranges=ranges, duration=vd.duration,
                    ):
                        continue
                    moved = copy.deepcopy(current)
                    moved["segments"][i - 1][key] = t
                    e = evaluate_plan(ws, moved, recipe, weights=weights, cache=cache)["E"]
                    if e < best_e - 1e-6:
                        best_t, best_e = t, e
                if best_t != t0:
                    current["segments"][i - 1][key] = best_t
                    moves.append(
                        {
                            "seg": i,
                            "kind": kind,
                            "from": round(t0, 3),
                            "to": round(best_t, 3),
                            "E_before": e0,
                            "E_after": round(best_e, 4),
                        }
                    )
                    improved = True
        if not improved:
            break

    e_after = evaluate_plan(ws, current, recipe, weights=weights, cache=cache)["E"]
    if e_after > e_before + 1e-9:
        # 不许变坏：回退到原计划
        current = copy.deepcopy(plan)
        e_after = e_before
        moves = []
    report = {
        "E_before": e_before,
        "E_after": e_after,
        "improved": round(e_before - e_after, 4),
        "moves": moves,
        "params": {
            "radius": radius,
            "step": step,
            "min_dur": min_dur,
            "passes": max_passes,
        },
    }
    return current, report
