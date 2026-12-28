"""成片验收：把 cuts.json / flow-check / 账单 / 挪刀建议组装成验收页数据（只读）。

所有字段都来自已有数据源，不额外解码视频、不调模型：
- cuts.json v3：parts（分段/重叠转场/转场/黑屏）、overlaps、effects、seams_out、snaps（吸附前后）、beats_film、music；
  缺少 cuts.json 时按 plan 与 render 同源规则推导 parts（含重叠/转场/黑尾，effects 不改时长）；
- flow-check：A1 响度跳变、A2 拖沓/过碎、S1 接缝不顺（附带成片时间轴坐标）；
- budget / scorecard：读图帧数与 token 估算；
- energy.sensitivity：每刀挪 ±0.1s 的顺滑度变化（v1 只展示）。
"""

from __future__ import annotations

import json
import math
import re
import zlib
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cutlens.assets import get_asset
from cutlens.budget import workspace_bill
from cutlens.events import Event, EventStore
from cutlens.flowcheck import flow_check
from cutlens.index import FrameIndex
from cutlens.recipes import Recipe, get_recipe, list_recipes
from cutlens.render import load_plan
from cutlens.workspace import Workspace

PALETTE = (
    "#3b82f6",
    "#8b5cf6",
    "#ec4899",
    "#f59e0b",
    "#10b981",
    "#06b6d4",
    "#f97316",
    "#6366f1",
    "#84cc16",
    "#14b8a6",
)
CUT_LABELS = {"start": "入点", "end": "出点", "seam_after": "接缝"}
REASON_LABELS = {"music": "配乐节拍", "snap": "源节拍/静止点", "linkage": "首尾联动"}


def _source_color(key: str) -> str:
    return PALETTE[zlib.crc32(key.encode("utf-8")) % len(PALETTE)]


def _resolve_event_out(ws: Workspace, raw: str) -> Path | None:
    p = Path(raw)
    cands: list[Path] = []
    if p.is_absolute():
        cands.append(p)
    else:
        try:
            cands.append(p.resolve())
        except OSError:
            pass
        cands.append(ws.root / p.name)
        cands.append(ws.root / p)
    for c in cands:
        try:
            if c.is_file():
                return c.resolve()
        except OSError:
            continue
    return None


def _render_dones(events: list[Event]) -> list[Event]:
    return [
        e
        for e in events
        if e.step == "render.done"
        and isinstance(e.detail, dict)
        and e.detail.get("out")
    ]


def find_render(
    ws: Workspace, events: list[Event], out: str | None = None
) -> tuple[Path, Event] | None:
    """按事件记录定位某次成片（默认最近一次产物仍存在的 render.done）。"""
    dones = _render_dones(events)
    if out:
        want = out.strip()
        for e in reversed(dones):
            detail = e.detail or {}
            raw = str(detail.get("out", ""))
            p = Path(raw)
            names = {raw, p.name, str(p)}
            try:
                names.add(str(p.resolve()))
            except OSError:
                pass
            if want in names:
                resolved = _resolve_event_out(ws, raw)
                if resolved is not None:
                    return resolved, e
        return None
    for e in reversed(dones):
        detail = e.detail or {}
        resolved = _resolve_event_out(ws, str(detail.get("out", "")))
        if resolved is not None:
            return resolved, e
    return None


def _events_for_render(events: list[Event], done: Event) -> list[Event]:
    prev_id = 0
    for e in events:
        if e.id < done.id and e.step == "render.done":
            prev_id = max(prev_id, e.id)
    return [e for e in events if prev_id < e.id <= done.id]


def _resolve_plan(
    ws: Workspace, cuts_raw: dict[str, Any], seg_count: int
) -> tuple[dict[str, Any] | None, Path | None]:
    plan: dict[str, Any] | None = None
    plan_path: Path | None = None
    raw_path = cuts_raw.get("plan_path")
    if isinstance(raw_path, str) and raw_path:
        pp = Path(raw_path)
        if not pp.is_absolute():
            pp = ws.root / pp
        if pp.is_file():
            try:
                plan = load_plan(pp)
                plan_path = pp.resolve()
            except (OSError, ValueError):
                plan = None
    embedded = cuts_raw.get("plan")
    if (
        plan is None
        and isinstance(embedded, dict)
        and isinstance(embedded.get("segments"), list)
        and embedded["segments"]
    ):
        plan = embedded
    if plan_path is None:
        best: tuple[float, dict[str, Any], Path] | None = None
        try:
            candidates = sorted(ws.root.glob("*.json"))
        except OSError:
            candidates = []
        for p in candidates:
            if p.name.endswith(".cuts.json") or p.name.startswith("notes"):
                continue
            try:
                cand = load_plan(p)
            except (OSError, ValueError):
                cand = None
            if cand is None:
                continue
            segs = cand.get("segments")
            if not isinstance(segs, list) or not segs:
                continue
            if seg_count and len(segs) != seg_count:
                continue
            mt = p.stat().st_mtime
            if best is None or mt > best[0]:
                best = (mt, cand, p.resolve())
        if best is not None:
            if plan is None:
                plan = best[1]
            plan_path = best[2]
    return plan, plan_path


def _plan_black_tail(plan: dict[str, Any]) -> float:
    fade_out = float(plan.get("fade_out", 0) or 0)
    return float(plan.get("black_tail", 0.5 if fade_out > 0 else 0) or 0)


def _overlap_seconds(raw: Any) -> float:
    if not isinstance(raw, dict):
        return 0.0
    value = raw.get("overlap", raw.get("duration"))
    try:
        sec = float(value)
    except (TypeError, ValueError):
        return 0.0
    return sec if math.isfinite(sec) and sec > 0 else 0.0


def _effect_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        return {"type": raw or "dissolve", "params": {}}
    if isinstance(raw, dict):
        eff_type = raw.get("type")
        params = raw.get("params")
        if isinstance(params, dict):
            return {"type": str(eff_type or "dissolve"), "params": dict(params)}
        if eff_type is not None:
            return {
                "type": str(eff_type),
                "params": {k: v for k, v in raw.items() if k != "type"},
            }
        nested = raw.get("effect")
        if nested is not None:
            return _effect_dict(nested)
    return {"type": "dissolve", "params": {}}


def _as_int(raw: Any, default: int = 0) -> int:
    if isinstance(raw, bool):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _as_float(raw: Any, default: float = 0.0) -> float:
    if isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def _primary_source_fps(
    ws: Workspace, plan: dict[str, Any], segments: list[Any]
) -> float | None:
    keys: list[str] = []
    if segments:
        first = getattr(segments[0], "video", None)
        if first:
            keys.append(str(first))
    if plan.get("video"):
        keys.append(str(plan["video"]))
    index = FrameIndex(ws)
    for key in keys:
        try:
            row = index.get_video(index.resolve_video(key))
        except (KeyError, ValueError, OSError):
            row = None
        if row and float(row.get("fps") or 0) > 0:
            return round(min(float(row["fps"]), 30.0), 3)
    return None


def _derive_parts_manual(
    ws: Workspace, plan: dict[str, Any]
) -> list[dict[str, Any]]:
    raw_segs = plan.get("segments") or []
    segs = [s for s in raw_segs if isinstance(s, dict)]
    out: list[dict[str, Any]] = []
    n = len(segs)
    for i, s in enumerate(segs):
        try:
            length = max(0.0, float(s["end_t"]) - float(s["start_t"]))
        except (KeyError, TypeError, ValueError):
            length = 0.0
        prev_raw = segs[i - 1].get("transition_after") if i > 0 else None
        prev_ov = _overlap_seconds(prev_raw) if isinstance(prev_raw, dict) else 0.0
        raw_trans = s.get("transition_after")
        next_ov = (
            _overlap_seconds(raw_trans)
            if isinstance(raw_trans, dict) and i < n - 1
            else 0.0
        )
        out.append({"type": "seg", "dur": max(0.0, length - prev_ov - next_ov)})
        if isinstance(raw_trans, dict):
            if i < n - 1 and next_ov > 0:
                out.append({"type": "overlap", "dur": next_ov})
        elif isinstance(raw_trans, str) and raw_trans:
            asset = get_asset(ws, raw_trans)
            if asset is not None and Path(asset.path).is_file():
                out.append({"type": "transition", "dur": min(1.0, max(0.2, length))})
    black_tail = _plan_black_tail(plan)
    if black_tail > 0:
        out.append({"type": "black", "dur": black_tail})
    return out


def _derive_parts(
    ws: Workspace,
    plan: dict[str, Any] | None,
    plan_path: Path | None = None,
) -> list[dict[str, Any]]:
    if not plan:
        return []
    raw_segs = plan.get("segments")
    if not isinstance(raw_segs, list) or not raw_segs:
        return []
    # 优先复用 render 的同一套编排（overlap 顺序、旧转场素材、黑尾、帧补偿）。
    try:
        from cutlens.render import PlanError, _plan_film_jobs, _segments_of

        segments = _segments_of(plan)
        fps = _primary_source_fps(ws, plan, segments)
        if fps and fps > 0:
            default_video_id: str | None = None
            if plan.get("video"):
                try:
                    default_video_id = FrameIndex(ws).resolve_video(
                        str(plan["video"])
                    )
                except (KeyError, ValueError, OSError):
                    default_video_id = None
            film = _plan_film_jobs(
                segments,
                ws=ws,
                default_video_id=default_video_id,
                transition_duration=1.0,
                black_tail=_plan_black_tail(plan),
                fps=fps,
                compensate=True,
                plan_dir=plan_path.parent if plan_path is not None else None,
            )
            return [
                {"type": str(p["type"]), "dur": float(p["dur"])}
                for p in film["parts"]
            ]
    except (PlanError, KeyError, TypeError, ValueError, OSError):
        pass
    return _derive_parts_manual(ws, plan)


def _plan_seg_effects(
    ps: dict[str, Any] | None,
    seg_no: int,
    out_start: float,
    out_end: float,
) -> list[dict[str, Any]]:
    if not isinstance(ps, dict):
        return []
    raw_fx = ps.get("effects")
    if not isinstance(raw_fx, list):
        return []
    dur = max(0.0, out_end - out_start)
    out: list[dict[str, Any]] = []
    for j, item in enumerate(raw_fx, start=1):
        if not isinstance(item, dict):
            continue
        effect_src = item.get("effect") if isinstance(item.get("effect"), dict) else item
        start_f = _as_float(item.get("start_t"), 0.0)
        end_raw = item.get("end_t")
        end_f = dur if end_raw is None else _as_float(end_raw, dur)
        out.append(
            {
                "segment": seg_no,
                "index": j,
                "effect": _effect_dict(effect_src),
                "start_t": round(start_f, 3),
                "end_t": round(end_f, 3),
                "out_start_t": round(out_start + start_f, 3),
                "out_end_t": round(out_start + end_f, 3),
            }
        )
    return out


def _overlaps_from_timeline(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if row.get("type") != "overlap":
            continue
        item: dict[str, Any] = {
            "index": len(out) + 1,
            "after_segment": row.get("after_seg"),
            "before_segment": row.get("before_seg"),
            "overlap": row.get("overlap"),
            "duration": row.get("dur"),
            "start_t": row.get("out_start"),
            "end_t": row.get("out_end"),
            "effect": row.get("effect"),
        }
        for key in ("start_frame", "end_frame", "a_src_start", "b_src_start"):
            if row.get(key) is not None:
                item[key] = row[key]
        out.append(item)
    return out


def _build_timeline(
    ws: Workspace,
    parts: list[dict[str, Any]],
    plan: dict[str, Any] | None,
    overlaps: list[dict[str, Any]] | None = None,
    effects: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[float, float]]]:
    plan_segs = (plan or {}).get("segments") or []
    default_key = str(plan["video"]) if plan and plan.get("video") else None
    ov_list = [o for o in (overlaps or []) if isinstance(o, dict)]
    fx_list = [e for e in (effects or []) if isinstance(e, dict)]
    index = FrameIndex(ws)
    rows: list[dict[str, Any]] = []
    seg_spans: list[tuple[float, float]] = []
    acc = 0.0
    seg_seq = 0
    ov_seq = 0
    for pidx, part in enumerate(parts):
        typ = str(part.get("type", "seg"))
        dur = max(0.0, float(part.get("dur") or 0.0))
        out_start = acc
        out_end = acc + dur
        row: dict[str, Any] = {
            "index": pidx,
            "type": typ,
            "dur": round(dur, 3),
            "out_start": round(out_start, 3),
            "out_end": round(out_end, 3),
        }
        if typ == "seg":
            seg_no = seg_seq + 1
            ps = (
                plan_segs[seg_seq]
                if seg_seq < len(plan_segs) and isinstance(plan_segs[seg_seq], dict)
                else None
            )
            key = (
                str(ps["video"]) if ps and ps.get("video") else None
            ) or default_key
            source_id = key or ""
            source_name = key or f"段 {seg_no}"
            if key:
                vrow = None
                try:
                    vrow = index.get_video(index.resolve_video(key))
                except KeyError:
                    vrow = None
                if vrow is not None:
                    source_id = str(vrow["id"])
                    source_name = str(vrow["name"])
            src_start = src_end = None
            if ps:
                try:
                    src_start = round(float(ps["start_t"]), 3)
                    src_end = round(float(ps["end_t"]), 3)
                except (KeyError, TypeError, ValueError):
                    pass
            row.update(
                {
                    "seg": seg_no,
                    "source_id": source_id,
                    "source_name": source_name,
                    "color": _source_color(source_id or source_name),
                    "src_start_t": src_start,
                    "src_end_t": src_end,
                    "reason": str(ps.get("reason", "")) if ps else "",
                }
            )
            seg_fx = [
                dict(e) for e in fx_list if _as_int(e.get("segment")) == seg_no
            ]
            if not seg_fx and ps:
                seg_fx = _plan_seg_effects(ps, seg_no, out_start, out_end)
            if seg_fx:
                row["effects"] = seg_fx
            if ov_list:
                main_start, main_end = src_start, src_end
                for meta in ov_list:
                    if (
                        _as_int(meta.get("before_segment")) == seg_no
                        and meta.get("b_src_start") is not None
                    ):
                        head_raw = meta.get("duration")
                        if head_raw is None:
                            head_raw = meta.get("overlap", 0.0)
                        main_start = round(
                            _as_float(meta["b_src_start"]) + _as_float(head_raw), 3
                        )
                    if (
                        _as_int(meta.get("after_segment")) == seg_no
                        and meta.get("a_src_start") is not None
                    ):
                        main_end = round(_as_float(meta["a_src_start"]), 3)
                if main_start is not None:
                    row["src_main_start_t"] = main_start
                if main_end is not None:
                    row["src_main_end_t"] = main_end
            seg_spans.append((round(out_start, 3), round(out_end, 3)))
            seg_seq += 1
        elif typ == "overlap":
            meta = ov_list[ov_seq] if ov_seq < len(ov_list) else None
            ov_seq += 1
            after_seg = seg_seq
            before_seg = seg_seq + 1
            overlap_sec = dur
            effect: dict[str, Any] = {"type": "dissolve", "params": {}}
            if meta is not None:
                after_seg = _as_int(meta.get("after_segment"), after_seg)
                before_seg = _as_int(meta.get("before_segment"), before_seg)
                if meta.get("overlap") is not None:
                    overlap_sec = _as_float(meta.get("overlap"), overlap_sec)
                if meta.get("effect") is not None:
                    effect = _effect_dict(meta.get("effect"))
            elif 1 <= after_seg <= len(plan_segs):
                ps_prev = plan_segs[after_seg - 1]
                raw_trans = (
                    ps_prev.get("transition_after")
                    if isinstance(ps_prev, dict)
                    else None
                )
                if isinstance(raw_trans, dict):
                    ov = _overlap_seconds(raw_trans)
                    if ov > 0:
                        overlap_sec = ov
                    effect = _effect_dict(raw_trans.get("effect"))
            row.update(
                {
                    "label": "重叠转场",
                    "after_seg": after_seg,
                    "before_seg": before_seg,
                    "overlap": round(overlap_sec, 3),
                    "effect": effect,
                    "effect_type": str(effect.get("type", "")),
                }
            )
            if meta is not None:
                for key in (
                    "index",
                    "start_frame",
                    "end_frame",
                    "a_src_start",
                    "b_src_start",
                ):
                    if meta.get(key) is not None:
                        row[key] = meta[key]
        elif typ == "transition":
            asset_id = ""
            asset_name = "转场"
            if 0 < seg_seq <= len(plan_segs) and isinstance(plan_segs[seg_seq - 1], dict):
                asset_id = str(plan_segs[seg_seq - 1].get("transition_after") or "")
                asset_name = asset_id or asset_name
                if asset_id:
                    asset = get_asset(ws, asset_id)
                    if asset is not None:
                        asset_name = asset.name
            row.update(
                {
                    "label": "转场",
                    "asset_id": asset_id,
                    "asset_name": asset_name,
                    "after_seg": seg_seq,
                }
            )
        elif typ == "black":
            row.update({"label": "结尾黑屏"})
        else:
            row.update({"label": typ})
        rows.append(row)
        acc = out_end
    return rows, seg_spans


def _build_snaps(
    snaps: list[dict[str, Any]], seg_spans: list[tuple[float, float]]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw in snaps:
        if not isinstance(raw, dict):
            continue
        seg = int(raw.get("seg", 0) or 0)
        cut = str(raw.get("cut", ""))
        status = str(raw.get("status", "snapped"))
        before = float(raw.get("before", 0.0) or 0.0)
        after = float(raw.get("after", before) or before)
        candidate = float(raw.get("candidate", after) or after)
        shift = float(raw.get("shift", 0.0) or 0.0)
        cand_shift = float(raw.get("candidate_shift", 0.0) or 0.0)
        reason = str(raw.get("reason", "") or "")
        span = seg_spans[seg - 1] if 1 <= seg <= len(seg_spans) else None
        label = f"{before:.2f}→{after:.2f}"
        if cut == "seam_after":
            # 剪口落在该段在成片里的真实结束位置（转场/黑屏会占用成片时间轴，
            # 而 cuts.json 的 before/after 只按段时长累计；这里统一换算到成片坐标）
            actual_end = span[1] if span is not None else before
            if status == "snapped":
                offset = actual_end - after
                out_before = before + offset
                out_after = actual_end
                out_t = out_after
                if span is not None:
                    label = f"{out_before:.2f}→{out_after:.2f}"
            else:
                out_before = out_after = out_t = actual_end
        elif cut == "start":
            out_t = span[0] if span is not None else before
            out_before = out_after = out_t
        elif cut == "end":
            out_t = span[1] if span is not None else after
            out_before = out_after = out_t
        else:
            out_before = before
            out_after = after
            out_t = after
        out.append(
            {
                "seg": seg,
                "cut": cut,
                "cut_label": CUT_LABELS.get(cut, cut),
                "before": round(before, 3),
                "candidate": round(candidate, 3),
                "after": round(after, 3),
                "shift": round(shift, 3),
                "candidate_shift": round(cand_shift, 3),
                "status": status,
                "reason": reason,
                "reason_text": REASON_LABELS.get(reason, reason),
                "out_t": round(out_t, 3),
                "out_before": round(out_before, 3),
                "out_after": round(out_after, 3),
                "label": label,
            }
        )
    return out


def _flow_with_timeline(
    report: dict[str, Any],
    plan: dict[str, Any] | None,
    seg_spans: list[tuple[float, float]],
    cuts: list[Any] | None = None,
) -> list[dict[str, Any]]:
    plan_segs = (plan or {}).get("segments") or []
    cut_rows = [c for c in (cuts or []) if isinstance(c, dict)]

    def _seg_at_out_t(t: float) -> int | None:
        best: int | None = None
        best_d = 0.06
        for c in cut_rows:
            try:
                at = float(c["actual_t"])
                seg_no = int(c["segment"])
            except (KeyError, TypeError, ValueError):
                continue
            d = abs(at - t)
            if d <= best_d:
                best, best_d = seg_no, d
        return best

    out: list[dict[str, Any]] = []
    for raw in report.get("findings", []):
        if not isinstance(raw, dict):
            continue
        f = dict(raw)
        rule = str(f.get("rule", ""))
        kind = {"A1": "jump", "A2": "pace", "S1": "splice", "A0": "coverage"}.get(
            rule, "other"
        )
        f["kind"] = kind
        if kind == "pace":
            m = re.search(r"段\s*(\d+)", str(f.get("message", "")))
            if f.get("seg") is None and m:
                f["seg"] = int(m.group(1))
            if f.get("out_t") is None:
                seg_no = f.get("seg")
                if isinstance(seg_no, int) and 1 <= seg_no <= len(seg_spans):
                    f["out_t"] = seg_spans[seg_no - 1][0]
                else:
                    f["out_t"] = float(f.get("t", 0.0) or 0.0)
            if isinstance(f.get("out_t"), (int, float)):
                f["out_t"] = round(float(f["out_t"]), 3)
        elif kind == "jump":
            f["out_t"] = round(float(f.get("out_t", f.get("t", 0.0)) or 0.0), 3)
            if f.get("seg") is None:
                seg_no = _seg_at_out_t(float(f["out_t"]))
                if seg_no is not None:
                    f["seg"] = seg_no
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*dB", str(f.get("message", "")))
            if m:
                f["db"] = float(m.group(1))
        elif kind == "splice":
            t = float(f.get("t", 0.0) or 0.0)
            out_t = t
            matched = False
            for i, seg in enumerate(plan_segs):
                if not isinstance(seg, dict):
                    continue
                try:
                    end_t = float(seg["end_t"])
                except (KeyError, TypeError, ValueError):
                    continue
                if abs(end_t - t) < 0.05:
                    if i < len(seg_spans):
                        out_t = seg_spans[i][1]
                    f["seg"] = i + 1
                    matched = True
                    break
            if not matched:
                seg_no = _seg_at_out_t(t)
                if seg_no is not None:
                    f["seg"] = seg_no
                    if 1 <= seg_no <= len(seg_spans):
                        out_t = seg_spans[seg_no - 1][1]
            f["out_t"] = round(out_t, 3)
        else:
            f["out_t"] = round(float(f.get("out_t", f.get("t", 0.0)) or 0.0), 3)
        out.append(f)
    return out


def _bill_info(ws: Workspace) -> dict[str, Any]:
    bill = workspace_bill(ws)
    frames = int(bill.get("vision_frames_read") or 0)
    ours = float(bill.get("total_tokens_est") or 0.0)
    native = float(bill.get("native_video_baseline_tokens") or 0.0)
    same = float(bill.get("same_footage_baseline_tokens") or 0.0)
    saved_x = round(native / ours, 2) if ours > 0 and native > 0 else None
    saved_txt = f"{saved_x:.2f}" if saved_x is not None else "—"
    line = (
        f"读图 {frames} 帧 · 本地计算 0 token · "
        f"估算省 ≈ {saved_txt}×（对比直接喂视频）"
    )
    return {
        "line": line,
        "vision_frames_read": frames,
        "local_tokens": 0,
        "tokens_est": round(ours, 2),
        "native_video_baseline_tokens": round(native, 2),
        "same_footage_baseline_tokens": round(same, 2),
        "ratio_native_video_est": bill.get("ratio_native_video_est"),
        "ratio_same_footage_est": bill.get("ratio_same_footage_est"),
        "estimated_savings_x": saved_x,
        "measured": bool(bill.get("measured", False)),
    }


def _moves(
    ws: Workspace,
    plan: dict[str, Any] | None,
    recipe: Recipe,
    seg_spans: list[tuple[float, float]],
) -> tuple[list[dict[str, Any]], str | None]:
    if not plan or not plan.get("segments"):
        return [], "缺少剪辑计划（旧版 cuts.json 未含 plan），无法计算挪刀建议"
    try:
        from cutlens.energy import sensitivity

        rows = sensitivity(ws, plan, recipe)
    except (KeyError, ValueError, RuntimeError, OSError) as e:
        return [], f"挪刀建议不可用：{e}"
    out: list[dict[str, Any]] = []
    for r in rows:
        seg = int(r["seg"])
        kind = str(r["kind"])
        t = float(r["t"])
        e_now = float(r["E_now"])
        gain = float(r.get("gain", 0.0) or 0.0)
        side = str(r.get("suggest", "keep"))
        kind_cn = "入点" if kind == "start" else "出点"
        if side == "keep":
            verdict = "保持"
            line = (
                f"段 {seg} {kind_cn} @{t:.2f}s 保持原位"
                f"（挪 0.1s 不会更顺，不顺分 {e_now:.2f}）"
            )
            e_new = round(e_now, 4)
        else:
            side_cn = "右移" if side == "right" else "左移"
            verdict = (
                "更顺" if gain >= 0.02 else ("顺一点" if gain >= 0.005 else "差不多")
            )
            e_new = round(e_now - gain, 4)
            line = (
                f"{side_cn} 0.1s {verdict}"
                f"（不顺分 {e_now:.2f}→{e_new:.2f}，越小越顺）"
            )
        span = seg_spans[seg - 1] if 1 <= seg <= len(seg_spans) else None
        if span is not None:
            out_t = span[0] if kind == "start" else span[1]
        else:
            out_t = t
        out.append(
            {
                "seg": seg,
                "kind": kind,
                "kind_label": kind_cn,
                "t": round(t, 3),
                "out_t": round(out_t, 3),
                "suggest": side,
                "suggested": side != "keep",
                "move_sec": 0.1,
                "gain": round(gain, 4),
                "score_now": round(e_now, 4),
                "score_new": e_new,
                "score_kind": "badness",
                "beat_err_s": r.get("beat_err_s"),
                "line": line,
                "verdict": verdict,
                "can_apply": False,
            }
        )
    return out, None


def _recipe_brief(recipe: Recipe) -> dict[str, Any]:
    return {
        "name": recipe.name,
        "title": recipe.title,
        "use_case": recipe.use_case,
        "shot_sec": list(recipe.shot_sec),
        "beat_sync": recipe.beat_sync,
    }


def build_review(
    ws: Workspace, *, out: str | None = None, recipe_name: str = "high-energy"
) -> dict[str, Any]:
    """组装成片验收页数据；找不到成片抛 FileNotFoundError，配方不存在抛 KeyError。"""
    recipe = get_recipe(recipe_name)
    conn = ws.connect()
    try:
        events = EventStore(conn).fetch_tail(4000)
    finally:
        conn.close()
    found = find_render(ws, events, out)
    if found is None:
        raise FileNotFoundError(
            "暂无可用成片：先运行 cutlens render <计划> -o out.mp4（或带 --render 的 auto）"
        )
    rendered, done_ev = found
    cuts_path = Path(str(rendered) + ".cuts.json")
    cuts_raw: dict[str, Any] = {}
    if cuts_path.is_file():
        try:
            loaded = json.loads(cuts_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                cuts_raw = loaded
        except (OSError, ValueError):
            cuts_raw = {}
    raw_overlaps = cuts_raw.get("overlaps")
    overlaps = (
        [dict(o) for o in raw_overlaps if isinstance(o, dict)]
        if isinstance(raw_overlaps, list)
        else []
    )
    raw_effects = cuts_raw.get("effects")
    effects = (
        [dict(e) for e in raw_effects if isinstance(e, dict)]
        if isinstance(raw_effects, list)
        else []
    )
    if not cuts_raw.get("parts"):
        plan_for_parts, plan_for_parts_path = _resolve_plan(ws, cuts_raw, 0)
        parts_raw = _derive_parts(ws, plan_for_parts, plan_for_parts_path)
    else:
        parts_raw = [
            {"type": str(p.get("type", "seg")), "dur": float(p.get("dur") or 0.0)}
            for p in cuts_raw.get("parts", [])
            if isinstance(p, dict)
        ]
    seg_count = sum(1 for p in parts_raw if p.get("type") == "seg")
    plan, plan_path = _resolve_plan(ws, cuts_raw, seg_count)
    if not parts_raw:
        parts_raw = _derive_parts(ws, plan, plan_path)
    timeline, seg_spans = _build_timeline(
        ws, parts_raw, plan, overlaps, effects
    )
    if not overlaps:
        overlaps = _overlaps_from_timeline(timeline)
    if not effects:
        effects = [
            dict(fx)
            for row in timeline
            if row.get("type") == "seg"
            for fx in (row.get("effects") or [])
            if isinstance(fx, dict)
        ]

    seams_out = cuts_raw.get("seams_out")
    if not isinstance(seams_out, list):
        acc = 0.0
        seams_out = []
        for p in parts_raw[:-1]:
            acc += float(p.get("dur") or 0.0)
            seams_out.append(round(acc, 3))
    raw_snaps = cuts_raw.get("snaps")
    snaps = _build_snaps(
        [s for s in raw_snaps if isinstance(s, dict)]
        if isinstance(raw_snaps, list)
        else [],
        seg_spans,
    )
    beats_film = (
        cuts_raw.get("beats_film") if isinstance(cuts_raw.get("beats_film"), list) else []
    )
    music_offset = float(cuts_raw.get("music_offset") or 0.0)
    duration = float(cuts_raw.get("duration") or 0.0)
    if duration <= 0 and isinstance(done_ev.detail, dict):
        duration = float(done_ev.detail.get("duration") or 0.0)
    if duration <= 0:
        duration = sum(float(p.get("dur") or 0.0) for p in parts_raw)
    duration = round(duration, 3)

    render_events = _events_for_render(events, done_ev)
    music_info = cuts_raw.get("music")
    if not isinstance(music_info, dict):
        music_info = None
        for e in render_events:
            if e.step == "render.music" and isinstance(e.detail, dict):
                d = e.detail
                music_info = {
                    "path": str(d.get("music", "")),
                    "replace": bool(d.get("replace", False)),
                    "volume": d.get("volume"),
                    "fade_in": d.get("fade_in"),
                    "fade_out": d.get("fade_out"),
                    "start": d.get("start", 0.0),
                }
    if isinstance(music_info, dict):
        mp = str(music_info.get("path", "") or "")
        music_info = {**music_info, "name": Path(mp).name if mp else "BGM"}

    primary_video_id: str | None = None
    if plan:
        keys: list[str] = []
        if plan.get("video"):
            keys.append(str(plan["video"]))
        for s in plan.get("segments") or []:
            if isinstance(s, dict) and s.get("video"):
                keys.append(str(s["video"]))
                break
        for key in keys:
            resolved_vid: str | None = None
            try:
                resolved_vid = FrameIndex(ws).resolve_video(key)
            except KeyError:
                resolved_vid = None
            if resolved_vid is not None:
                primary_video_id = resolved_vid
                break
    flow_rep: dict[str, Any]
    try:
        flow_rep = flow_check(
            rendered,
            plan=plan,
            recipe_name=recipe.name,
            ws=ws if plan and primary_video_id else None,
            video_id=primary_video_id,
        )
    except (KeyError, ValueError, RuntimeError, OSError):
        try:
            flow_rep = flow_check(rendered, plan=plan, recipe_name=recipe.name)
        except (KeyError, ValueError, RuntimeError, OSError) as e:
            flow_rep = {
                "rendered": str(rendered),
                "score": 0,
                "verdict": f"质检失败：{e}",
                "findings": [],
            }
    findings = _flow_with_timeline(
        flow_rep, plan, seg_spans, cuts_raw.get("cuts")
    )
    moves, moves_error = _moves(ws, plan, recipe, seg_spans)

    available: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for e in reversed(_render_dones(events)):
        detail = e.detail or {}
        resolved = _resolve_event_out(ws, str(detail.get("out", "")))
        if resolved is None or str(resolved) in seen_paths:
            continue
        seen_paths.add(str(resolved))
        available.append(
            {
                "name": resolved.name,
                "path": str(resolved),
                "duration": round(float(detail.get("duration") or 0.0), 3),
            }
        )
        if len(available) >= 20:
            break

    next_steps = [
        {
            "id": "replan",
            "label": "重剪",
            "plan_path": str(plan_path) if plan_path else None,
            "hint": (
                f'改计划后重渲：cutlens render "{plan_path}" -o "{rendered}" '
                f"-w {ws.root}"
                if plan_path
                else "未找到磁盘上的计划文件；用原 plan.json 重渲"
            ),
        },
        {
            "id": "recipe",
            "label": "换配方重评",
            "hint": "在顶部下拉切换质检配方：只重评分与建议，不改成片",
        },
        {"id": "close", "label": "关闭", "hint": "关闭验收页，回到过程流"},
    ]

    return {
        "schema_version": 1,
        "ok": True,
        "out": {
            "path": str(rendered),
            "name": rendered.name,
            "duration": duration,
            "url": "/api/review/video?out=" + quote(str(rendered), safe=""),
            "size_bytes": rendered.stat().st_size,
        },
        "available_outs": available,
        "recipe": _recipe_brief(recipe),
        "recipes": [
            {"name": r.name, "title": r.title, "use_case": r.use_case}
            for r in list_recipes()
        ],
        "cuts": {
            "schema_version": int(cuts_raw.get("schema_version") or 1),
            "parts": parts_raw,
            "seams_out": seams_out,
            "overlaps": overlaps,
            "effects": effects,
            "snaps": snaps,
            "beats_film": beats_film,
            "music_offset": round(music_offset, 3),
            "fps": cuts_raw.get("fps"),
            "duration": duration,
            "music": music_info,
            "audio_normalize": cuts_raw.get("audio_normalize"),
        },
        "timeline": timeline,
        "overlaps": overlaps,
        "effects": effects,
        "seg_spans": [list(span) for span in seg_spans],
        "snaps": snaps,
        "beats_film": beats_film,
        "music_offset": round(music_offset, 3),
        "music": music_info,
        "flow": {
            "score": int(flow_rep.get("score") or 0),
            "verdict": str(flow_rep.get("verdict", "")),
            "findings": findings,
            "recipe_name": recipe.name,
            "recipe_title": recipe.title,
        },
        "bill": _bill_info(ws),
        "moves": moves,
        "moves_error": moves_error,
        "plan_path": str(plan_path) if plan_path else None,
        "next": next_steps,
    }
