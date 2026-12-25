"""能量公式：把剪辑计划打成一个可比的分（E 越小越顺）。

E = w_seam·接缝代价 + w_beat·落拍误差 + w_pace·节奏违规 + w_val·价值代价

- 分项全部归一到 0~1，加权求和后仍是 0~1 量级；
- 全部来自离散测量值（帧向量点积 / 节拍距离 / 配方区间），零 token、零假帧；
- 价值项 = 段落价值的补（导演赋权，默认 0.5），抛刀微调时它是常数。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from cutlens.index import FrameIndex
from cutlens.recipes import Recipe
from cutlens.workspace import Workspace

WEIGHTS: dict[str, float] = {"seam": 1.0, "beat": 1.0, "pace": 0.5, "value": 0.5}
BEAT_TOL = 0.25  # 秒：离最近节拍超过这么多就算脱拍上限
DEFAULT_MIN_DUR = 0.15  # 秒：段长下限（硬约束）


@dataclass
class VideoData:
    video_id: str
    times: np.ndarray
    vectors: np.ndarray
    beats: list[float]
    duration: float

    def nearest(self, t: float) -> int:
        return int(np.argmin(np.abs(self.times - t)))

    def zero_times(self, th: float = 0.02) -> list[float]:
        from cutlens.motion import envelope_from_vectors, zeros_t

        m = envelope_from_vectors(self.vectors)
        return zeros_t(m, [float(x) for x in self.times], th)


def load_video_data(
    ws: Workspace, video_key: str, cache: dict[str, VideoData]
) -> VideoData:
    index = FrameIndex(ws)
    video_id = index.resolve_video(video_key)
    if video_id not in cache:
        row = index.get_video(video_id)
        if row is None:
            raise KeyError(f"视频未入索引：{video_key}")
        frames = index.frames(video_id)
        times = np.asarray([f.t for f in frames], dtype=np.float64)
        vectors = (
            index.load_vectors(video_id)
            if frames
            else np.zeros((0, 1), dtype=np.float32)
        )
        try:
            from cutlens.beats import compute_beats

            beats = [float(b) for b in compute_beats(ws, video_id)["beats_t"]]
        except (KeyError, RuntimeError, OSError):
            # 无声轨/解码失败：节拍项按"无信号"处理，不算脱拍
            beats = []
        cache[video_id] = VideoData(
            video_id=video_id,
            times=times,
            vectors=vectors,
            beats=beats,
            duration=float(row["duration"] or 0.0),
        )
    return cache[video_id]


def resolve_video_key(plan: dict[str, Any], seg: dict[str, Any]) -> str:
    key = seg.get("video") or plan.get("video")
    if not key:
        raise ValueError("计划缺少 video（每段或顶层至少给一个）")
    return str(key)


def evaluate_plan(
    ws: Workspace,
    plan: dict[str, Any],
    recipe: Recipe,
    *,
    weights: dict[str, float] | None = None,
    cache: dict[str, VideoData] | None = None,
) -> dict[str, Any]:
    """整计划能量评估。返回 E（越小越顺）、加权分项、每刀/每缝明细。"""
    w = {**WEIGHTS, **(weights or {})}
    segs = plan.get("segments") or []
    if not segs:
        raise ValueError("计划没有 segments")
    cache = {} if cache is None else cache
    data = [load_video_data(ws, resolve_video_key(plan, s), cache) for s in segs]
    starts = [float(s["start_t"]) for s in segs]
    ends = [float(s["end_t"]) for s in segs]
    values = [float(s.get("value", 0.5)) for s in segs]

    # ---- 接缝：上段出点帧 · 下段入点帧 的点积（同 motion.continuity 口径）----
    per_seam: list[dict[str, Any]] = []
    seam_costs: list[float] = []
    for i in range(len(segs) - 1):
        va = data[i].vectors[data[i].nearest(max(0.0, ends[i] - 0.01))]
        vb = data[i + 1].vectors[data[i + 1].nearest(starts[i + 1])]
        score = float(va @ vb) if va.size and vb.size else 0.5
        cost = (1.0 - score) / 2.0
        seam_costs.append(cost)
        per_seam.append(
            {"between": [i + 1, i + 2], "score": round(score, 4), "cost": round(cost, 4)}
        )
    c_seam = float(np.mean(seam_costs)) if seam_costs else 0.0

    # ---- 落拍：每个刀位（段入点+出点）到最近节拍距离，BEAT_TOL 封顶 ----
    per_cut: list[dict[str, Any]] = []
    beat_errs: list[float] = []
    for i, s in enumerate(segs):
        for kind, t in (("start", starts[i]), ("end", ends[i])):
            beats = data[i].beats
            err_s: float | None = None
            if beats:
                err_s = min(abs(t - b) for b in beats)
                beat_errs.append(min(err_s, BEAT_TOL) / BEAT_TOL)
            per_cut.append(
                {
                    "seg": i + 1,
                    "kind": kind,
                    "t": round(t, 3),
                    "beat_err_s": (round(err_s, 3) if err_s is not None else None),
                }
            )
    c_beat = float(np.mean(beat_errs)) if beat_errs else 0.0

    # ---- 节奏：段长落在配方区间，钩子单独一票 ----
    lo, hi = recipe.shot_sec
    per_seg: list[dict[str, Any]] = []
    viol_sum = 0.0
    for i, (s, e) in enumerate(zip(starts, ends, strict=True)):
        dur = e - s
        viol = min(1.0, max(0.0, (lo - dur) / lo if dur < lo else (dur - hi) / hi))
        viol_sum += viol
        per_seg.append(
            {
                "seg": i + 1,
                "dur": round(dur, 3),
                "value": values[i],
                "pace_violation": round(viol, 4),
            }
        )
    hook = 1.0 if (ends[0] - starts[0]) > recipe.hook_sec + 0.01 else 0.0
    c_pace = (viol_sum + hook) / (len(segs) + 1)

    # ---- 价值：导演赋权（段上可写 value，默认 0.5），微调时是常数 ----
    c_val = 1.0 - float(np.mean(values))

    terms = {
        "seam": round(w["seam"] * c_seam, 4),
        "beat": round(w["beat"] * c_beat, 4),
        "pace": round(w["pace"] * c_pace, 4),
        "value": round(w["value"] * c_val, 4),
    }
    e = round(sum(terms.values()), 4)
    return {
        "E": e,
        "terms": terms,
        "raw": {
            "C_seam": round(c_seam, 4),
            "C_beat": round(c_beat, 4),
            "C_pace": round(c_pace, 4),
            "C_value": round(c_val, 4),
        },
        "weights": dict(w),
        "per_seam": per_seam,
        "per_cut": per_cut,
        "per_seg": per_seg,
    }


def clone_moved(plan: dict[str, Any], seg: int, kind: str, t: float) -> dict[str, Any]:
    p = copy.deepcopy(plan)
    key = "start_t" if kind == "start" else "end_t"
    p["segments"][seg - 1][key] = round(t, 3)
    return p


def is_movable(
    plan: dict[str, Any],
    seg: int,
    kind: str,
    t: float,
    *,
    min_dur: float,
    no_cut_ranges: list[tuple[float, float]],
    duration: float,
) -> bool:
    if t < 0.0 or t > duration + 1e-6:
        return False
    for a, b in no_cut_ranges:
        if a < t < b:
            return False
    s = float(plan["segments"][seg - 1]["start_t"])
    e = float(plan["segments"][seg - 1]["end_t"])
    ns, ne = (t, e) if kind == "start" else (s, t)
    return ne - ns >= min_dur


def sensitivity(
    ws: Workspace,
    plan: dict[str, Any],
    recipe: Recipe,
    *,
    delta: float = 0.1,
    min_dur: float = DEFAULT_MIN_DUR,
    no_cut_ranges: list[tuple[float, float]] | None = None,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """挪刀看看：每刀挪 ±delta 的能量变化（有限差分 = 离散求导）。

    返回每刀一行：现在分 / 左挪分 / 右挪分 / 建议（keep|left|right）。
    """
    ranges = no_cut_ranges or []
    cache: dict[str, VideoData] = {}
    base = evaluate_plan(ws, plan, recipe, weights=weights, cache=cache)["E"]
    out: list[dict[str, Any]] = []
    for cut in evaluate_plan(ws, plan, recipe, weights=weights, cache=cache)["per_cut"]:
        seg, kind, t = cut["seg"], cut["kind"], float(cut["t"])
        row: dict[str, Any] = {
            "seg": seg,
            "kind": kind,
            "t": cut["t"],
            "E_now": base,
            "beat_err_s": cut["beat_err_s"],
        }
        for side, dt in (("left", -delta), ("right", +delta)):
            t2 = t + dt
            vd = load_video_data(ws, resolve_video_key(plan, plan["segments"][seg - 1]), cache)
            if is_movable(
                plan, seg, kind, t2,
                min_dur=min_dur, no_cut_ranges=ranges, duration=vd.duration,
            ):
                row[f"E_{side}"] = evaluate_plan(
                    ws, clone_moved(plan, seg, kind, t2), recipe,
                    weights=weights, cache=cache,
                )["E"]
            else:
                row[f"E_{side}"] = None
        cands = {k: row[k] for k in ("E_now", "E_left", "E_right") if row[k] is not None}
        best = min(cands, key=lambda k: cands[k])
        row["suggest"] = {"E_now": "keep", "E_left": "left", "E_right": "right"}[best]
        row["gain"] = round(base - cands[best], 4)
        out.append(row)
    return out


def _verdict(gain: float) -> str:
    if gain >= 0.02:
        return "更顺"
    if gain >= 0.005:
        return "顺一点"
    return "差不多"


def format_sensitivity_md(rows: list[dict[str, Any]]) -> str:
    """挪刀看看：人话版敏感度卡（剪点体检）。零术语：不出现求导/梯度/函数。"""
    lines = ["# 剪点体检（挪刀看看）", ""]
    lines.append("每个剪点挪一挪会怎样？建议只在真的更顺时才提。")
    lines.append("")
    for r in rows:
        kind_cn = "入点" if r["kind"] == "start" else "出点"
        head = f"## 剪点 段{r['seg']}{kind_cn} @{r['t']}s"
        if r.get("beat_err_s") is not None:
            head += f"（离节拍 {r['beat_err_s'] * 1000:.0f}ms）"
        lines.append(head)
        if r["suggest"] == "keep":
            lines.append("- 建议：保持现在的位置（挪了不会更好）")
        else:
            side_cn = "右挪" if r["suggest"] == "right" else "左挪"
            lines.append(
                f"- 建议：{side_cn} 0.1s → {_verdict(r['gain'])}"
                f"（不顺分 {r['E_now']:.2f} → {r['E_now'] - r['gain']:.2f}，越小越顺）"
            )
        det = []
        if r["E_left"] is not None:
            det.append(f"左挪 0.1s：{r['E_left']:.2f}")
        else:
            det.append("左挪 0.1s：（越界，不动）")
        det.append(f"保持：{r['E_now']:.2f}")
        if r["E_right"] is not None:
            det.append(f"右挪 0.1s：{r['E_right']:.2f}")
        else:
            det.append("右挪 0.1s：（越界，不动）")
        lines.append(f"- 对比：{' ｜ '.join(det)}")
        lines.append("")
    return "\n".join(lines)
