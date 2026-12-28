"""plan 快照与增量 delta：改完 plan 只读变更段，不重读全文。

快照存 `<ws>/plans/`：`latest.json` 指针 + `snapshots/<sha256>.json` 不可变内容寻址文件。
指纹按语义字段规范化：忽略 JSON 空白、键序与未知字段，数值按 6 位小数归一；
段落指纹不含下标，插入/删除不会把后面未改段误报为修改。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

SEGMENT_KEYS = (
    "video",
    "start_t",
    "end_t",
    "reason",
    "transition_after",
    "effects",
    "matte",
)
GLOBAL_KEYS = (
    "video",
    "intent",
    "style",
    "fade_in",
    "black_head",
    "fade_out",
    "black_tail",
    "subtitles",
)

_SAVE_HINT = "先留一个快照：cutlens render <plan.json> --dry-run -w <ws> 或 cutlens plan snapshot <plan.json> -w <ws>"
_RESAVE_HINT = "重新保存快照：cutlens plan snapshot <plan.json> -w <ws>"


class PlansnapError(ValueError):
    """plansnap 的结构化错误（CLI 转成 JSON error 或可读文本）。"""

    def __init__(self, code: str, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


def _r3(value: float) -> float:
    return round(float(value), 3) or 0.0


def _numeric(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        out = round(float(value), 6)
    except (TypeError, ValueError):
        return default
    return out or 0.0


def _norm_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, float)):
        return _numeric(value)
    if isinstance(value, dict):
        return {str(k): _norm_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_norm_value(v) for v in value]
    return str(value)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_segment(seg: dict[str, Any]) -> dict[str, Any]:
    start = seg.get("start_t")
    end = seg.get("end_t")
    video = seg.get("video")
    reason = seg.get("reason")
    ta = seg.get("transition_after")
    matte = seg.get("matte")
    effects = seg.get("effects")
    return {
        "video": (str(video).strip() or None) if video is not None else None,
        "start_t": _numeric(start, 0.0),
        "end_t": _numeric(end, 0.0),
        "reason": str(reason).strip() if reason is not None else "",
        "transition_after": _norm_value(ta) if ta else None,
        "effects": _norm_value(effects) if effects else [],
        "matte": _norm_value(matte) if matte is not None else None,
    }


def normalize_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """只保留语义字段并规范化（未知字段/键序/JSON 空白/数值写法不影响结果）。"""
    raw_segments = plan.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise PlansnapError(
            "PLAN_INVALID",
            "计划缺少 segments（至少一条）",
            '示例：{"video":"<video_id>","segments":[{"start_t":0,"end_t":2,"reason":"开场"}]}',
        )
    segments: list[dict[str, Any]] = []
    for i, seg in enumerate(raw_segments):
        if not isinstance(seg, dict):
            raise PlansnapError(
                "PLAN_INVALID",
                f"segments[{i}] 必须是对象",
                '每段形如 {"start_t":0,"end_t":2,"reason":"…"}',
            )
        segments.append(normalize_segment(seg))
    video_raw = plan.get("video")
    video = (str(video_raw).strip() or None) if video_raw not in (None, "") else None
    style_raw = plan.get("style")
    style = _norm_value(style_raw)
    if isinstance(style, str):
        style = style.strip() or None
    sub_raw = plan.get("subtitles")
    if sub_raw is None and "subtitle" in plan:
        sub_raw = plan.get("subtitle")
    fade_out = _numeric(plan.get("fade_out"), 0.0)
    if "black_tail" not in plan:
        black_tail = _numeric(0.5 if fade_out > 0 else 0.0, 0.0)
    else:
        black_tail = _numeric(plan.get("black_tail"), 0.0)
    fade_in = _numeric(plan.get("fade_in"), 0.0)
    black_head = _numeric(plan.get("black_head"), 0.0)
    return {
        "video": video,
        "intent": str(plan.get("intent") or "").strip(),
        "style": style,
        "fade_in": fade_in,
        "black_head": black_head,
        "fade_out": fade_out,
        "black_tail": black_tail,
        "subtitles": _norm_value(sub_raw) if sub_raw is not None else None,
        "segments": segments,
    }


def segment_fingerprint(seg_norm: dict[str, Any]) -> str:
    return _sha256(canonical_json(seg_norm))


def segment_rev(seg_norm_or_fp: dict[str, Any] | str) -> str:
    fp = (
        seg_norm_or_fp
        if isinstance(seg_norm_or_fp, str)
        else segment_fingerprint(seg_norm_or_fp)
    )
    return fp[:12]


def plan_fingerprint(plan: dict[str, Any]) -> str:
    return _sha256(canonical_json(normalize_plan(plan)))


def segment_fingerprints(plan: dict[str, Any]) -> list[str]:
    return [segment_fingerprint(s) for s in normalize_plan(plan)["segments"]]


def validate_plan_document(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise PlansnapError(
            "PLAN_INVALID",
            "计划必须是 JSON 对象",
            '顶层格式：{"video":"<video_id>","segments":[...]}',
        )
    segs = data.get("segments")
    if not isinstance(segs, list) or not segs:
        raise PlansnapError(
            "PLAN_INVALID",
            "计划缺少 segments（至少一条）",
            '示例：{"segments":[{"start_t":0,"end_t":2,"reason":"开场"}]}',
        )
    for i, seg in enumerate(segs):
        if not isinstance(seg, dict):
            raise PlansnapError(
                "PLAN_INVALID",
                f"segments[{i}] 必须是对象",
                '每段形如 {"start_t":0,"end_t":2,"reason":"…"}',
            )
        try:
            start = float(seg["start_t"])
            end = float(seg["end_t"])
        except (KeyError, TypeError, ValueError) as e:
            raise PlansnapError(
                "PLAN_INVALID",
                f"segments[{i}] 缺少合法的 start_t/end_t",
                "每段都要有数字 start_t 与 end_t（单位：秒）",
            ) from e
        if not (math.isfinite(start) and math.isfinite(end)):
            raise PlansnapError(
                "PLAN_INVALID",
                f"segments[{i}] 的 start_t/end_t 必须是有限数字",
                "检查该段起止秒",
            )
        if end <= start:
            raise PlansnapError(
                "PLAN_INVALID",
                f"segments[{i}] 的 end_t 必须大于 start_t（{start:g}→{end:g}）",
                "检查该段起止秒",
            )
    return data


def load_plan_document(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PlansnapError(
            "PLAN_NOT_FOUND",
            f"计划文件不存在：{path}",
            f"先写 plan（或 cutlens auto <视频> -w <ws> 生成草稿）；示例：cutlens plan diff {path}",
        )
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as e:
        raise PlansnapError(
            "PLAN_INVALID", f"计划文件读取失败：{e}", "检查文件路径与读取权限"
        ) from e
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise PlansnapError(
            "PLAN_INVALID",
            f"计划不是合法 JSON：{e.msg}（第 {e.lineno} 行第 {e.colno} 列）",
            "检查 JSON 括号/逗号/引号；可先用 python -m json.tool 校验",
        ) from e
    return validate_plan_document(data)


# ── 成片时间线估算 ────────────────────────────────────────────────


def _transition_overlap(seg: dict[str, Any]) -> float:
    ta = seg.get("transition_after")
    if isinstance(ta, dict):
        ov_raw = ta.get("overlap", ta.get("duration"))
        return max(0.0, _numeric(ov_raw, 0.0))
    return 0.0


def _segment_timings(norm_plan: dict[str, Any]) -> list[dict[str, float]]:
    segs = norm_plan["segments"]
    overlaps = [_transition_overlap(seg) for seg in segs]
    timings: list[dict[str, float]] = []
    # 片头纯黑/静音段：整条内容时间线（含段区间/重叠/总时长）整体后移 black_head
    cursor = max(0.0, _numeric(norm_plan.get("black_head"), 0.0))
    for i, seg in enumerate(segs):
        start = _numeric(seg.get("start_t"), 0.0)
        end = _numeric(seg.get("end_t"), 0.0)
        dur = max(0.0, end - start)
        prev_ov = overlaps[i - 1] if i > 0 else 0.0
        next_ov = overlaps[i]
        main = max(0.0, dur - prev_ov - next_ov)
        ta = seg.get("transition_after")
        trans = min(1.0, max(0.2, dur)) if isinstance(ta, str) and ta else 0.0
        film_start = cursor
        film_end = film_start + main + next_ov + trans
        cursor = film_end
        timings.append(
            {
                "start_t": _r3(start),
                "end_t": _r3(end),
                "duration": _r3(dur),
                "film_start": _r3(film_start),
                "film_end": _r3(film_end),
            }
        )
    return timings


def _film_duration(norm_plan: dict[str, Any], timings: list[dict[str, float]]) -> float:
    base = (
        timings[-1]["film_end"]
        if timings
        else max(0.0, _numeric(norm_plan.get("black_head"), 0.0))
    )
    return _r3(base + _numeric(norm_plan.get("black_tail"), 0.0))


# ── plan diff ─────────────────────────────────────────────────────


def _seg_similarity(old_seg: dict[str, Any], new_seg: dict[str, Any]) -> int:
    return sum(1 for k in SEGMENT_KEYS if old_seg.get(k) == new_seg.get(k))


def _pair_replace(
    old_segs: list[dict[str, Any]],
    old_range: list[int],
    new_segs: list[dict[str, Any]],
    new_range: list[int],
) -> list[tuple[int, int]]:
    """replace 区间内按语义相似度配对，剩下的才算新增/删除。"""
    candidates: list[tuple[int, int, int]] = []
    for oi in old_range:
        for ni in new_range:
            score = _seg_similarity(old_segs[oi], new_segs[ni])
            candidates.append((-score, oi, ni))
    candidates.sort()
    used_old: set[int] = set()
    used_new: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _neg, oi, ni in candidates:
        if oi in used_old or ni in used_new:
            continue
        used_old.add(oi)
        used_new.add(ni)
        pairs.append((oi, ni))
    return pairs


def _timing_entry(seg: dict[str, Any], fp: str, timing: dict[str, float]) -> dict[str, Any]:
    return {
        "rev": fp[:12],
        "video": seg["video"],
        "start_t": timing["start_t"],
        "end_t": timing["end_t"],
        "duration": timing["duration"],
        "film_start": timing["film_start"],
        "film_end": timing["film_end"],
        "reason": seg["reason"],
    }


def _build_summary(counts: dict[str, int], global_count: int) -> str:
    parts: list[str] = []
    if counts["added"]:
        parts.append(f"{counts['added']} 段新增")
    if counts["removed"]:
        parts.append(f"{counts['removed']} 段删除")
    if counts["modified"]:
        parts.append(f"{counts['modified']} 段修改")
    if not parts:
        parts.append("0 段变更")
    text = (
        f"{counts['segments']} 段："
        + "、".join(parts)
        + f"、{counts['unchanged']} 段未变（可跳过重读）"
    )
    if global_count:
        text += f"；全局 {global_count} 项变更"
    return text


def diff_plan(old_plan: dict[str, Any], new_plan: dict[str, Any]) -> dict[str, Any]:
    """新 plan 相对旧 plan 的增量：只列 added/removed/modified/global 与成片影响。"""
    old_norm = normalize_plan(old_plan)
    new_norm = normalize_plan(new_plan)
    old_segs = old_norm["segments"]
    new_segs = new_norm["segments"]
    old_fps = [segment_fingerprint(s) for s in old_segs]
    new_fps = [segment_fingerprint(s) for s in new_segs]
    old_timings = _segment_timings(old_norm)
    new_timings = _segment_timings(new_norm)
    old_total = _film_duration(old_norm, old_timings)
    new_total = _film_duration(new_norm, new_timings)

    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    unchanged_indexes: list[int] = []

    matcher = SequenceMatcher(a=old_fps, b=new_fps, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            unchanged_indexes.extend(j + 1 for j in range(j1, j2))
        elif tag == "insert":
            for j in range(j1, j2):
                added.append(
                    {
                        "index": j + 1,
                        **_timing_entry(new_segs[j], new_fps[j], new_timings[j]),
                    }
                )
        elif tag == "delete":
            for i in range(i1, i2):
                removed.append(
                    {
                        "old_index": i + 1,
                        **_timing_entry(old_segs[i], old_fps[i], old_timings[i]),
                    }
                )
        else:  # replace
            old_range = list(range(i1, i2))
            new_range = list(range(j1, j2))
            pairs = _pair_replace(old_segs, old_range, new_segs, new_range)
            paired_old = {i for i, _ in pairs}
            paired_new = {j for _, j in pairs}
            for i in old_range:
                if i not in paired_old:
                    removed.append(
                        {
                            "old_index": i + 1,
                            **_timing_entry(old_segs[i], old_fps[i], old_timings[i]),
                        }
                    )
            for j in new_range:
                if j not in paired_new:
                    added.append(
                        {
                            "index": j + 1,
                            **_timing_entry(new_segs[j], new_fps[j], new_timings[j]),
                        }
                    )
            for i, j in sorted(pairs, key=lambda p: p[1]):
                o_seg = old_segs[i]
                n_seg = new_segs[j]
                changes = [
                    {"field": k, "old": o_seg[k], "new": n_seg[k]}
                    for k in SEGMENT_KEYS
                    if o_seg[k] != n_seg[k]
                ]
                modified.append(
                    {
                        "index": j + 1,
                        "old_index": i + 1,
                        "rev": new_fps[j][:12],
                        "old_rev": old_fps[i][:12],
                        "changes": changes,
                        "duration": {
                            "old": old_timings[i]["duration"],
                            "new": new_timings[j]["duration"],
                            "delta": _r3(
                                new_timings[j]["duration"] - old_timings[i]["duration"]
                            ),
                        },
                        "film": {
                            "old_start": old_timings[i]["film_start"],
                            "old_end": old_timings[i]["film_end"],
                            "new_start": new_timings[j]["film_start"],
                            "new_end": new_timings[j]["film_end"],
                        },
                    }
                )

    added.sort(key=lambda x: int(x["index"]))
    removed.sort(key=lambda x: int(x["old_index"]))
    modified.sort(key=lambda x: int(x["index"]))
    unchanged_indexes.sort()

    global_changes = [
        {"field": k, "old": old_norm[k], "new": new_norm[k]}
        for k in GLOBAL_KEYS
        if old_norm[k] != new_norm[k]
    ]

    spans: list[tuple[float, float]] = []
    for item in added:
        spans.append((float(item["film_start"]), float(item["film_end"])))
    for item in removed:
        spans.append((float(item["film_start"]), float(item["film_end"])))
    for item in modified:
        film_info = item["film"]
        spans.append((float(film_info["old_start"]), float(film_info["old_end"])))
        spans.append((float(film_info["new_start"]), float(film_info["new_end"])))
    max_total = max(old_total, new_total)
    for change in global_changes:
        field = str(change["field"])
        if field == "black_tail":
            spans.append((min(old_total, new_total), max_total))
        elif field == "black_head":
            head = min(_numeric(change["old"]), _numeric(change["new"]))
            spans.append((max(0.0, head), max_total))
        elif field == "fade_in":
            head = min(
                _numeric(old_norm.get("black_head"), 0.0),
                _numeric(new_norm.get("black_head"), 0.0),
            )
            fade = max(_numeric(change["old"]), _numeric(change["new"]))
            spans.append((max(0.0, head), min(max_total, head + fade)))
        elif field == "fade_out":
            tail = max(_numeric(change["old"]), _numeric(change["new"]))
            spans.append((max(0.0, old_total - tail), old_total))
            spans.append((max(0.0, new_total - tail), new_total))
        elif field == "intent":
            continue
        else:
            spans.append((0.0, max_total))
    if spans and new_total != old_total and (added or removed or modified):
        spans.append((min(s[0] for s in spans), max_total))
    affected = None
    if spans:
        affected = {
            "start": _r3(min(s[0] for s in spans)),
            "end": _r3(max(s[1] for s in spans)),
        }

    counts = {
        "old_segments": len(old_segs),
        "segments": len(new_segs),
        "added": len(added),
        "removed": len(removed),
        "modified": len(modified),
        "unchanged": len(unchanged_indexes),
        "global": len(global_changes),
    }
    old_fp = _sha256(canonical_json(old_norm))
    new_fp = _sha256(canonical_json(new_norm))
    return {
        "changed": bool(added or removed or modified or global_changes),
        "summary": _build_summary(counts, len(global_changes)),
        "counts": counts,
        "unchanged_count": len(unchanged_indexes),
        "unchanged_indexes": unchanged_indexes,
        "added": added,
        "removed": removed,
        "modified": modified,
        "global": global_changes,
        "film": {
            "old_duration": old_total,
            "new_duration": new_total,
            "delta": _r3(new_total - old_total),
            "affected_range": affected,
        },
        "old_fingerprint": old_fp,
        "new_fingerprint": new_fp,
    }


# ── 快照存储（<ws>/plans） ────────────────────────────────────────


def plans_root(root: Path) -> Path:
    return root / "plans"


def snapshots_dir(root: Path) -> Path:
    return plans_root(root) / "snapshots"


def latest_path(root: Path) -> Path:
    return plans_root(root) / "latest.json"


def snapshot_path(root: Path, snapshot_id: str) -> Path:
    return snapshots_dir(root) / f"{snapshot_id}.json"


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def save_snapshot(
    root: Path,
    plan: dict[str, Any],
    *,
    source: str = "manual",
    source_plan: Path | None = None,
) -> dict[str, Any]:
    """写入内容寻址快照并更新 latest 指针；同内容重复保存幂等。"""
    norm = normalize_plan(plan)
    sid = _sha256(canonical_json(norm))
    sdir = snapshots_dir(root)
    spath = snapshot_path(root, sid)
    plan_str = str(source_plan.resolve()) if source_plan is not None else ""
    existing: dict[str, Any] | None = None
    if spath.is_file():
        try:
            raw = json.loads(spath.read_text(encoding="utf-8"))
            if (
                isinstance(raw, dict)
                and isinstance(raw.get("plan"), dict)
                and raw.get("snapshot") == sid
                and _sha256(canonical_json(normalize_plan(raw["plan"]))) == sid
            ):
                existing = raw
        except (OSError, ValueError):
            existing = None
    created = existing is None
    if existing is not None:
        created_at = str(existing.get("created_at") or _now_iso())
        record_source = str(existing.get("source") or source)
        record_plan = str(existing.get("source_plan") or plan_str)
        segment_count = len(norm["segments"])
    else:
        created_at = _now_iso()
        record_source = source
        record_plan = plan_str
        segment_count = len(norm["segments"])
        _write_json_atomic(
            spath,
            {
                "schema_version": SCHEMA_VERSION,
                "snapshot": sid,
                "rev": sid[:12],
                "created_at": created_at,
                "source": record_source,
                "source_plan": record_plan,
                "segment_count": segment_count,
                "plan": norm,
            },
        )
    _write_json_atomic(
        latest_path(root),
        {
            "schema_version": SCHEMA_VERSION,
            "snapshot": sid,
            "rev": sid[:12],
            "updated_at": _now_iso(),
            "source": record_source,
            "source_plan": record_plan,
        },
    )
    return {
        "snapshot": sid,
        "rev": sid[:12],
        "created": created,
        "created_at": created_at,
        "source": record_source,
        "source_plan": record_plan,
        "segment_count": segment_count,
        "snapshots_dir": str(sdir.resolve()),
    }


def _parse_snapshot_file(path: Path) -> dict[str, Any]:
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise PlansnapError(
            "SNAPSHOT_INVALID", f"快照文件无法读取：{path}", _RESAVE_HINT
        ) from e
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise PlansnapError(
            "SNAPSHOT_INVALID",
            f"快照文件损坏（不是合法 JSON）：{path.name}",
            _RESAVE_HINT,
        ) from e
    if not isinstance(data, dict) or not isinstance(data.get("plan"), dict):
        raise PlansnapError(
            "SNAPSHOT_INVALID", f"快照文件缺少 plan 内容：{path.name}", _RESAVE_HINT
        )
    plan_raw: dict[str, Any] = data["plan"]
    try:
        validate_plan_document(plan_raw)
        norm = normalize_plan(plan_raw)
    except PlansnapError as e:
        raise PlansnapError(
            "SNAPSHOT_INVALID", f"快照内 plan 无效：{e.message}", _RESAVE_HINT
        ) from e
    sid = str(data.get("snapshot") or path.stem)
    hash_ok = _sha256(canonical_json(norm)) == sid
    if not hash_ok and "fade_in" not in plan_raw and "black_head" not in plan_raw:
        # 兼容旧版（无 fade_in/black_head 字段）存的快照：按其原规范化口径复核 id
        legacy_norm = {
            k: v for k, v in norm.items() if k not in ("fade_in", "black_head")
        }
        hash_ok = _sha256(canonical_json(legacy_norm)) == sid
    if sid != path.stem or not hash_ok:
        raise PlansnapError(
            "SNAPSHOT_INVALID",
            f"快照内容与 id 不一致（可能被改动）：{path.name}",
            _RESAVE_HINT,
        )
    source_plan = data.get("source_plan")
    return {
        "snapshot": sid,
        "rev": sid[:12],
        "created_at": str(data.get("created_at") or ""),
        "source": str(data.get("source") or ""),
        "source_plan": str(source_plan or ""),
        "segment_count": len(norm["segments"]),
        "plan": norm,
        "path": str(path),
    }


def _read_latest_pointer(root: Path) -> dict[str, Any]:
    path = latest_path(root)
    if not path.is_file():
        raise PlansnapError(
            "SNAPSHOT_MISSING",
            "工作区还没有 plan 快照",
            _SAVE_HINT.replace("<ws>", str(root)),
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PlansnapError(
            "SNAPSHOT_INVALID",
            f"latest 指针损坏：{path}",
            _RESAVE_HINT,
        ) from e
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("snapshot"), str)
        or not data["snapshot"]
    ):
        raise PlansnapError(
            "SNAPSHOT_INVALID", "latest 指针缺少 snapshot 字段", _RESAVE_HINT
        )
    return data


def resolve_snapshot(root: Path, ref: str | None = "last") -> dict[str, Any]:
    """按 last、完整 id 或唯一前缀取快照；缺失/歧义/损坏抛 PlansnapError。"""
    ref_raw = (ref or "").strip() or "last"
    if ref_raw.lower() in ("last", "latest"):
        pointer = _read_latest_pointer(root)
        sid = str(pointer["snapshot"])
        path = snapshot_path(root, sid)
        if not path.is_file():
            raise PlansnapError(
                "SNAPSHOT_NOT_FOUND",
                f"latest 指向的快照不存在：{sid[:12]}",
                f"用 cutlens plan snapshots -w {root} 查看可用快照；或重新保存快照",
            )
        return _parse_snapshot_file(path)
    if Path(ref_raw).name != ref_raw:
        raise PlansnapError(
            "SNAPSHOT_NOT_FOUND",
            f"快照引用无效：{ref_raw}",
            "传 last、完整快照 id 或前缀（cutlens plan snapshots 查看）",
        )
    direct = snapshot_path(root, ref_raw)
    if direct.is_file():
        return _parse_snapshot_file(direct)
    sdir = snapshots_dir(root)
    matches = (
        sorted(p for p in sdir.glob("*.json") if p.stem.startswith(ref_raw))
        if sdir.is_dir()
        else []
    )
    if len(matches) == 1:
        return _parse_snapshot_file(matches[0])
    if len(matches) > 1:
        revs = "、".join(p.stem[:12] for p in matches[:8])
        raise PlansnapError(
            "SNAPSHOT_AMBIGUOUS",
            f"快照前缀 {ref_raw!r} 匹配到 {len(matches)} 个快照（{revs}）",
            f"给更长的前缀或完整 id（cutlens plan snapshots -w {root} 查看）",
        )
    raise PlansnapError(
        "SNAPSHOT_NOT_FOUND",
        f"找不到快照：{ref_raw}",
        f"用 cutlens plan snapshots -w {root} 查看可用快照；"
        f"或先 cutlens plan snapshot <plan.json> -w {root}",
    )


def list_snapshots(root: Path) -> dict[str, Any]:
    latest_id = ""
    try:
        latest_id = str(_read_latest_pointer(root)["snapshot"])
    except PlansnapError:
        latest_id = ""
    sdir = snapshots_dir(root)
    items: list[dict[str, Any]] = []
    if sdir.is_dir():
        for path in sorted(sdir.glob("*.json")):
            try:
                snap = _parse_snapshot_file(path)
            except PlansnapError:
                continue
            items.append(
                {
                    "snapshot": snap["snapshot"],
                    "rev": snap["rev"],
                    "created_at": snap["created_at"],
                    "source": snap["source"],
                    "source_plan": snap["source_plan"],
                    "segment_count": snap["segment_count"],
                    "latest": snap["snapshot"] == latest_id,
                }
            )
    items.sort(
        key=lambda x: (str(x["created_at"]), str(x["snapshot"])), reverse=True
    )
    return {
        "count": len(items),
        "latest": latest_id or None,
        "snapshots": items,
        "snapshots_dir": str(sdir.resolve()),
    }


# ── 文本输出（紧凑） ─────────────────────────────────────────────


def _fmt_value(value: Any, limit: int = 60) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{float(value):g}"
    text = json.dumps(value, ensure_ascii=False) if isinstance(value, str) else canonical_json(value)
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def _compact_indexes(indexes: list[int]) -> str:
    if not indexes:
        return ""
    parts: list[str] = []
    start = prev = indexes[0]
    for idx in indexes[1:]:
        if idx == prev + 1:
            prev = idx
            continue
        parts.append(f"{start}" if start == prev else f"{start}-{prev}")
        start = prev = idx
    parts.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(parts)


def format_diff_text(delta: dict[str, Any]) -> str:
    lines: list[str] = [str(delta["summary"])]
    for item in delta["added"]:
        reason = f" {item['reason']}" if item["reason"] else ""
        lines.append(
            f"+ 段 {item['index']} rev {item['rev']} "
            f"{item['start_t']:.2f}~{item['end_t']:.2f}s（{item['duration']:.2f}s）"
            f" · 成片 {item['film_start']:.2f}~{item['film_end']:.2f}s{reason}"
        )
    for item in delta["removed"]:
        reason = f" {item['reason']}" if item["reason"] else ""
        lines.append(
            f"- 段 {item['old_index']} rev {item['rev']} "
            f"{item['start_t']:.2f}~{item['end_t']:.2f}s（{item['duration']:.2f}s）"
            f" · 成片 {item['film_start']:.2f}~{item['film_end']:.2f}s{reason}"
        )
    for item in delta["modified"]:
        pos = (
            f"段 {item['index']}"
            if item["index"] == item["old_index"]
            else f"段 {item['index']}（原 {item['old_index']}）"
        )
        changes = "、".join(
            f"{c['field']} {_fmt_value(c['old'])}→{_fmt_value(c['new'])}"
            for c in item["changes"]
        )
        line = f"~ {pos} rev {item['old_rev']}→{item['rev']} · 变更：{changes}"
        dur = item["duration"]
        if dur["delta"] != 0:
            line += f" · 时长 {dur['old']:.2f}→{dur['new']:.2f}s"
        lines.append(line)
    for change in delta["global"]:
        lines.append(
            f"全局 {change['field']} {_fmt_value(change['old'])}→{_fmt_value(change['new'])}"
        )
    film = delta["film"]
    affected = film.get("affected_range")
    if affected is not None:
        old_d = film["old_duration"]
        new_d = film["new_duration"]
        film_line = (
            f"成片 {old_d:.2f}s→{new_d:.2f}s（{film['delta']:+.2f}s）"
            if film["delta"] != 0
            else f"成片 {new_d:.2f}s"
        )
        film_line += f" · 受影响成片时间 {affected['start']:.2f}~{affected['end']:.2f}s"
        lines.append(film_line)
    unchanged = delta["unchanged_indexes"]
    if unchanged:
        lines.append(f"未变段（可跳过重读）：{_compact_indexes(unchanged)}")
    return "\n".join(lines)
