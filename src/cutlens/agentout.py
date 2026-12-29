"""JSON 字段裁剪：给 AI Agent 的 JSON 输出只保留需要的字段（降 token）。"""

from __future__ import annotations

import json
from typing import Any

_PRESERVED_KEYS = ("schema_version", "ok")
_DEFAULT_HINT = (
    "用逗号分隔字段名，支持点路径（如 video_id,segments.start_t,segments.end_t）；"
    "字段名须与 --json 完整输出一致"
)


class FieldsError(ValueError):
    """--fields 语法错误或字段不存在（CLI 转成 FIELDS_INVALID 结构化错误）。"""

    def __init__(self, message: str, hint: str = _DEFAULT_HINT) -> None:
        super().__init__(message)
        self.code = "FIELDS_INVALID"
        self.message = message
        self.hint = hint


class _Select:
    __slots__ = ("children", "full")

    def __init__(self) -> None:
        self.full = False
        self.children: dict[str, _Select] = {}


def parse_fields(fields: str) -> list[tuple[str, ...]]:
    """把 `a,b.c,d.e.f` 解析成点路径列表；空项/语法错误抛 FieldsError。"""
    if not isinstance(fields, str):
        raise FieldsError("--fields 需要逗号分隔的字段名")
    paths: list[tuple[str, ...]] = []
    for raw in fields.split(","):
        item = raw.strip()
        if not item:
            raise FieldsError(
                "--fields 含空字段：不能为空，也不能有多余逗号",
                "示例：--fields video_id,duration；--fields segments.start_t,segments.end_t",
            )
        parts = item.split(".")
        if any(not p or any(ch.isspace() for ch in p) for p in parts):
            raise FieldsError(
                f"--fields 语法错误：{item!r}（点路径每段不能为空或含空白）",
                "示例：--fields segments.start_t,segments.end_t",
            )
        paths.append(tuple(parts))
    return paths


def _available_hint(container: dict[str, Any]) -> str:
    keys = [str(k) for k in container]
    shown = keys[:16]
    suffix = "…" if len(keys) > len(shown) else ""
    if not shown:
        return "该对象为空，不能用点路径取子字段"
    return f"该层可用字段：{', '.join(shown)}{suffix}"


def _project(value: Any, node: _Select, path: str) -> Any:
    if node.full:
        return value
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, child in node.children.items():
            sub = f"{path}.{key}" if path else key
            if key not in value:
                raise FieldsError(
                    f"字段不存在：{sub}", _available_hint(value)
                )
            out[key] = _project(value[key], child, sub)
        return out
    if isinstance(value, list):
        return [
            _project(item, node, f"{path}[{i}]") for i, item in enumerate(value)
        ]
    try:
        next_key = next(iter(node.children))
    except StopIteration:
        next_key = ""
    attempted = f"{path}.{next_key}" if path and next_key else (next_key or path)
    raise FieldsError(
        f"字段不存在：{attempted}（当前值是 {type(value).__name__}，不能再取子字段）",
        "检查点路径层级是否与 --json 输出结构一致",
    )


def project_payload(
    payload: dict[str, Any], fields: str | None
) -> dict[str, Any]:
    """按 fields 投影 payload：顶层/嵌套/列表逐项映射，始终保留 schema_version 与 ok。

    fields 为 None 时原样返回；空串、空字段、语法错误或字段不存在抛 FieldsError。
    """
    if fields is None:
        return payload
    tree = _Select()
    for key in _PRESERVED_KEYS:
        if key in payload:
            tree.children[key] = _Select()
            tree.children[key].full = True
    for path in parse_fields(fields):
        node = tree
        for i, part in enumerate(path):
            if part not in node.children:
                node.children[part] = _Select()
            node = node.children[part]
            if i == len(path) - 1:
                node.full = True
    projected = _project(payload, tree, "")
    if not isinstance(projected, dict):
        raise FieldsError("--fields 只能用于 JSON 对象输出")
    return projected


# ── --brief 紧凑输出（render/qc/lint 的文本与 JSON 核心键）──────────────

BRIEF_MESSAGE_MAX = 80
BRIEF_LINT_MESSAGE_MAX = 200
BRIEF_ITEM_LIMIT = 8


def clip_text(value: Any, limit: int = BRIEF_MESSAGE_MAX) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1] + "…"


def _brief_messages(items: Any) -> list[str]:
    return [clip_text(item) for item in list(items or [])[:BRIEF_ITEM_LIMIT]]


def _slim_snapshot(snap: Any) -> dict[str, Any] | None:
    if not isinstance(snap, dict):
        return None
    out: dict[str, Any] = {}
    if "rev" in snap:
        out["rev"] = snap["rev"]
    if "segment_count" in snap:
        out["segment_count"] = snap["segment_count"]
    return out or None


def _slim_preflight(pre: Any) -> dict[str, int] | None:
    if not isinstance(pre, dict):
        return None
    seams = pre.get("soft_seams") or []
    return {
        "internal_cuts": len(pre.get("internal_cuts") or []),
        "soft_seams": sum(
            1
            for seam in seams
            if isinstance(seam, dict) and seam.get("soft")
        ),
        "warnings": len(pre.get("warnings") or []),
    }


def build_render_dry_brief(report: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": bool(report.get("ok")),
        "errors": _brief_messages(report.get("errors")),
        "warnings": _brief_messages(report.get("warnings")),
        "expected_duration": report.get("expected_duration"),
        "fps": report.get("fps"),
        "cuts_fixed": int(report.get("cuts_fixed") or 0),
        "frame_mismatches": int(report.get("frame_mismatches") or 0),
    }
    pre = _slim_preflight(report.get("qc_preflight"))
    if pre is not None:
        out["qc_preflight"] = pre
    snap = _slim_snapshot(report.get("plan_snapshot"))
    if snap is not None:
        out["plan_snapshot"] = snap
    return out


def format_render_dry_brief_text(report: dict[str, Any]) -> str:
    errors = list(report.get("errors") or [])
    warnings = list(report.get("warnings") or [])
    segments = len(report.get("segments") or [])
    line = (
        f"render dry-run ok={'true' if report.get('ok') else 'false'}"
        f" | 输出={report.get('out')}"
        f" | 期望={float(report.get('expected_duration') or 0):.2f}s"
        f" | 段={segments}"
        f" | 警告={len(warnings)}"
    )
    if errors:
        line += f" | 错误={len(errors)}\n错误: {clip_text(errors[0])}"
    return line


def build_render_brief(
    payload: dict[str, Any], cuts_data: dict[str, Any] | None = None
) -> dict[str, Any]:
    cuts = cuts_data if isinstance(cuts_data, dict) else {}
    sub = cuts.get("subtitles") if isinstance(cuts.get("subtitles"), dict) else {}
    warnings = sub.get("warnings") if sub else []
    out: dict[str, Any] = {
        "ok": bool(payload.get("ok", True)),
        "errors": [],
        "warnings": _brief_messages(warnings),
        "duration": payload.get("duration"),
        "fps": payload.get("fps"),
        "cuts_fixed": int(payload.get("cuts_fixed") or 0),
        "frame_mismatches": int(cuts.get("frame_mismatches") or 0),
    }
    if payload.get("output"):
        out["output"] = payload["output"]
    if payload.get("cuts_file"):
        out["cuts_file"] = payload["cuts_file"]
    snap = _slim_snapshot(payload.get("plan_snapshot"))
    if snap is not None:
        out["plan_snapshot"] = snap
    return out


def format_render_brief_text(
    *,
    ok: bool,
    output: str,
    duration: float | None,
    segment_count: int,
    warnings: int = 0,
    errors: int = 0,
) -> str:
    line = (
        f"render ok={'true' if ok else 'false'}"
        f" | 输出={output}"
        f" | 时长={float(duration or 0):.2f}s"
        f" | 段={segment_count}"
        f" | 警告={warnings}"
    )
    if errors:
        line += f" | 错误={errors}"
    return line


def build_qc_brief(payload: dict[str, Any]) -> dict[str, Any]:
    issues = list(payload.get("issues") or [])
    brief_issues = [
        {
            "code": str(item.get("code") or ""),
            "message": clip_text(item.get("message")),
        }
        for item in issues[:BRIEF_ITEM_LIMIT]
    ]
    cuts = payload.get("cuts") if isinstance(payload.get("cuts"), dict) else {}
    check = cuts.get("check") if isinstance(cuts.get("check"), dict) else {}
    cuts_brief = {
        "expected": int(check.get("expected") or 0) if check else 0,
        "detected": int(cuts.get("detected") or 0),
        "missing": len(check.get("missing") or []) if check else 0,
        "extra": len(check.get("extra") or []) if check else 0,
    }
    ac = payload.get("audio_check") if isinstance(payload.get("audio_check"), dict) else {}
    ac_brief = {
        "status": str(ac.get("status") or "skipped"),
        "max_lag_ms": ac.get("max_lag_ms"),
        "mismatches": len(ac.get("mismatches") or []),
        "skipped": int(ac.get("skipped") or 0),
    }
    out: dict[str, Any] = {
        "ok": bool(payload.get("ok")),
        "verdict": payload.get("verdict"),
        "issues": brief_issues,
        "audio_check": ac_brief,
        "cuts": cuts_brief,
    }
    duration = payload.get("duration")
    if isinstance(duration, dict) and duration.get("expected") is not None:
        out["duration_ok"] = not any(
            item.get("code") == "DURATION_MISMATCH" for item in issues
        )
    else:
        out["duration_ok"] = None
    return out


def format_qc_brief_text(payload: dict[str, Any]) -> str:
    issues = list(payload.get("issues") or [])
    codes = ",".join(
        str(item.get("code") or "") for item in issues[:BRIEF_ITEM_LIMIT]
    )
    ac = payload.get("audio_check") if isinstance(payload.get("audio_check"), dict) else {}
    line = (
        f"qc verdict={payload.get('verdict')}"
        f" ok={'true' if payload.get('ok') else 'false'}"
        f" | issues={len(issues)}"
    )
    if codes:
        line += f" codes={codes}"
    line += (
        f" | audio_check={ac.get('status') or 'skipped'}"
        f"(max_lag_ms={ac.get('max_lag_ms')},"
        f"mismatches={len(ac.get('mismatches') or [])},"
        f"skipped={int(ac.get('skipped') or 0)})"
    )
    return line


def _lint_finding_items(findings: Any) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for finding in list(findings or [])[:BRIEF_ITEM_LIMIT]:
        if isinstance(finding, dict):
            code = finding.get("code", finding.get("rule"))
            message = finding.get("message")
        else:
            code = getattr(finding, "rule", "")
            message = getattr(finding, "message", "")
        items.append(
            {
                "code": str(code or ""),
                "message": clip_text(message, BRIEF_LINT_MESSAGE_MAX),
            }
        )
    return items


def build_lint_brief(report: Any) -> dict[str, Any]:
    errors = list(getattr(report, "errors", []) or [])
    warnings = list(getattr(report, "warnings", []) or [])
    suppressed = list(getattr(report, "suppressed", []) or [])
    return {
        "ok": not errors,
        "errors": _lint_finding_items(errors),
        "warnings": _lint_finding_items(warnings),
        "suppressed": len(suppressed),
    }


def format_lint_brief_text(report: Any) -> str:
    errors = list(getattr(report, "errors", []) or [])
    warnings = list(getattr(report, "warnings", []) or [])
    suppressed = list(getattr(report, "suppressed", []) or [])
    return (
        f"lint ok={'true' if not errors else 'false'}"
        f" errors={len(errors)} warnings={len(warnings)} suppressed={len(suppressed)}"
    )


# ── result show --brief：任意 JSON 选中值的紧凑摘要（受预算约束）──────────

JSON_BRIEF_DEFAULT_CHARS = 6000
_JSON_BRIEF_LEVELS: tuple[tuple[int, int, int, int], ...] = (
    # (max_items, scalar_clip, max_keys, max_collections)
    (10, 120, 40, 20),
    (6, 100, 28, 12),
    (4, 80, 20, 8),
    (2, 64, 12, 6),
    (1, 48, 8, 4),
    (0, 32, 6, 2),
    (0, 24, 4, 0),
)


def _json_chars(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def collect_item_keys(
    items: Any, *, max_items: int = 200, max_keys: int | None = None
) -> list[str]:
    """对象数组的元素键并集：首项键序优先，采样前 max_items 项，可截断到 max_keys。"""
    if not isinstance(items, (list, tuple)):
        return []
    keys: list[str] = []
    seen: set[str] = set()
    for item in list(items)[:max_items]:
        if not isinstance(item, dict):
            continue
        for key in item:
            name = str(key)
            if name in seen:
                continue
            seen.add(name)
            keys.append(name)
            if max_keys is not None and len(keys) >= max_keys:
                return keys
    return keys


def _brief_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _brief_scalar(value: Any, clip: int) -> Any:
    if isinstance(value, str):
        return clip_text(value, clip)
    return value


def _brief_object(
    value: dict[str, Any], *, base_path: str, cfg: tuple[int, int, int, int]
) -> dict[str, Any]:
    _, clip, max_keys, max_collections = cfg
    scalars: dict[str, Any] = {}
    collections: dict[str, Any] = {}
    scalars_omitted = 0
    collections_omitted = 0
    for key, item in value.items():
        name = str(key)
        if isinstance(item, (dict, list)):
            if len(collections) >= max_collections:
                collections_omitted += 1
                continue
            path = f"{base_path}.{name}" if base_path else name
            col: dict[str, Any] = {
                "type": _brief_type(item),
                "length": len(item),
                "path": path,
            }
            if isinstance(item, list):
                item_keys = collect_item_keys(item, max_keys=max_keys)
                if item_keys:
                    col["item_keys"] = item_keys
            else:
                keys = [str(k) for k in list(item)[:max_keys]]
                if keys:
                    col["keys"] = keys
            collections[name] = col
        else:
            if len(scalars) >= max_keys:
                scalars_omitted += 1
                continue
            scalars[name] = _brief_scalar(item, clip)
    out: dict[str, Any] = {"root_type": "object", "key_count": len(value)}
    if scalars:
        out["scalars"] = scalars
    if collections:
        out["collections"] = collections
    if scalars_omitted:
        out["scalars_omitted"] = scalars_omitted
    if collections_omitted:
        out["collections_omitted"] = collections_omitted
    return out


def _brief_array(
    value: list[Any], cfg: tuple[int, int, int, int]
) -> dict[str, Any]:
    max_items, clip, max_keys, _ = cfg
    out: dict[str, Any] = {"root_type": "array", "length": len(value)}
    objects = [item for item in value if isinstance(item, dict)]
    if value and len(objects) == len(value):
        all_keys = collect_item_keys(value, max_keys=None)
        keys = all_keys[:max_keys]
        out["item_keys"] = keys
        if len(all_keys) > len(keys):
            out["item_keys_truncated"] = True
        nested: list[str] = []
        for item in value[:200]:
            for key, val in item.items():
                name = str(key)
                if isinstance(val, (dict, list)) and name not in nested:
                    nested.append(name)
        if nested:
            out["item_nested_keys"] = nested[:max_keys]
        shown_items = value[:max_items]
        out["shown"] = len(shown_items)
        items_out: list[dict[str, Any]] = []
        for item in shown_items:
            rec: dict[str, Any] = {}
            for key, val in item.items():
                if isinstance(val, (dict, list)):
                    continue
                if len(rec) >= max_keys:
                    break
                rec[str(key)] = _brief_scalar(val, clip)
            items_out.append(rec)
        out["items"] = items_out
        if len(shown_items) < len(value):
            out["truncated"] = True
        return out
    counts: dict[str, int] = {}
    for item in value[:500]:
        name = _brief_type(item)
        counts[name] = counts.get(name, 0) + 1
    if len(value) > 500:
        counts["sampled"] = 500
    out["item_types"] = counts
    shown_items = value[:max_items]
    out["shown"] = len(shown_items)
    items_out = []
    for item in shown_items:
        if isinstance(item, (dict, list)):
            items_out.append({"type": _brief_type(item), "length": len(item)})
        else:
            items_out.append(_brief_scalar(item, clip))
    out["items"] = items_out
    if len(shown_items) < len(value):
        out["truncated"] = True
    return out


def _brief_value(
    value: Any, *, base_path: str, cfg: tuple[int, int, int, int]
) -> dict[str, Any]:
    if isinstance(value, dict):
        return _brief_object(value, base_path=base_path, cfg=cfg)
    if isinstance(value, list):
        return _brief_array(value, cfg=cfg)
    return {"root_type": _brief_type(value), "value": _brief_scalar(value, cfg[1])}


def _brief_next_command(
    body: dict[str, Any],
    *,
    source_path: str | None,
    selector_path: str | None,
    offset: int | None,
) -> str | None:
    if not source_path:
        return None
    cmd = f'cutlens result show "{source_path}"'
    raw_selector = (selector_path or "").strip()
    if raw_selector in ("", "$", "$."):
        raw_selector = ""
    selector_arg = f" --path {raw_selector}" if raw_selector else ""
    root = body.get("root_type")
    if root == "array":
        keys = body.get("item_keys") or []
        args = selector_arg
        if keys:
            args += f" --fields {','.join(keys[:2])}"
        args += " --limit 2"
        args += f" --offset {offset if isinstance(offset, int) and offset > 0 else 0}"
        return f"{cmd}{args} --json"
    if root == "object":
        for col in (body.get("collections") or {}).values():
            cpath = col.get("path")
            if not cpath:
                continue
            if col.get("type") == "array":
                keys = col.get("item_keys") or col.get("keys") or []
                args = f" --path {cpath}"
                if keys:
                    args += f" --fields {','.join(keys[:2])}"
                args += " --limit 2"
                return f"{cmd}{args} --json"
        scalars = body.get("scalars") or {}
        if scalars:
            keys = list(scalars)[:2]
            return f"{cmd}{selector_arg} --fields {','.join(keys)} --json"
        if selector_arg:
            return f"{cmd}{selector_arg} --json"
    if selector_arg:
        return f"{cmd}{selector_arg} --json"
    return None


def build_json_brief(
    value: Any,
    *,
    meta: dict[str, Any] | None = None,
    base_path: str = "",
    source_path: str | None = None,
    selector_path: str | None = None,
    offset: int | None = None,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """选中 JSON 值的紧凑摘要；按 max_chars（默认 6000）逐级收缩，保证 sub-budget。"""
    target = (
        max_chars
        if isinstance(max_chars, int) and max_chars > 0
        else JSON_BRIEF_DEFAULT_CHARS
    )
    target = max(200, target - 2)
    base_meta = dict(meta or {})
    last: dict[str, Any] = {}
    for cfg in _JSON_BRIEF_LEVELS:
        body = _brief_value(value, base_path=base_path, cfg=cfg)
        payload: dict[str, Any] = {"schema_version": 1, "ok": True}
        payload.update(base_meta)
        payload.update(body)
        hint = _brief_next_command(
            payload,
            source_path=source_path,
            selector_path=selector_path,
            offset=offset,
        )
        if hint:
            payload["hint"] = hint
        last = payload
        if _json_chars(payload) + 1 <= target:
            return payload
    keep = (
        "schema_version",
        "ok",
        "path",
        "format",
        "brief",
        "size_bytes",
        "chars",
        "root_type",
        "key_count",
        "length",
        "shown",
        "item_keys",
        "item_keys_truncated",
        "item_nested_keys",
        "hint",
    )
    slim = {k: last[k] for k in keep if k in last}
    if _json_chars(slim) + 1 <= target:
        return slim
    for key in (
        "item_nested_keys",
        "hint",
        "item_keys_truncated",
        "item_keys",
        "chars",
        "size_bytes",
    ):
        slim.pop(key, None)
        if slim and _json_chars(slim) + 1 <= target:
            return slim
    return slim or last


def format_json_brief_text(payload: dict[str, Any]) -> str:
    """result show --brief 的文本渲染（同 payload，供不加 --json 时阅读）。"""
    lines = [f"文件：{payload.get('path', '')}"]
    root = payload.get("root_type")
    if root == "object":
        lines.append(
            f"格式：JSON brief（对象，{payload.get('key_count', 0)} 个键）"
        )
        scalars = payload.get("scalars") or {}
        if scalars:
            lines.append("标量字段：")
            for key, value in scalars.items():
                lines.append(f"  {key}: {json.dumps(value, ensure_ascii=False)}")
        collections = payload.get("collections") or {}
        if collections:
            lines.append("集合（可用 --path 下钻）：")
            for name, col in collections.items():
                detail = (
                    f"{col.get('type')} len={col.get('length')} "
                    f"path={col.get('path')}"
                )
                keys = col.get("item_keys") or col.get("keys")
                if keys:
                    shown = ",".join(keys[:8])
                    if len(keys) > 8:
                        shown += "…"
                    detail += f" keys={shown}"
                lines.append(f"  {name}: {detail}")
        if payload.get("scalars_omitted"):
            lines.append(f"  …（另有 {payload['scalars_omitted']} 个标量字段未列）")
        if payload.get("collections_omitted"):
            lines.append(
                f"  …（另有 {payload['collections_omitted']} 个集合未列）"
            )
    elif root == "array":
        mode = "对象数组" if "item_keys" in payload else "数组"
        lines.append(
            f"格式：JSON brief（{mode}，{payload.get('length', 0)} 项，"
            f"显示 {payload.get('shown', 0)} 项）"
        )
        if payload.get("item_keys") is not None:
            lines.append(
                "元素键（item_keys）：" + ", ".join(payload.get("item_keys") or [])
            )
        if payload.get("item_nested_keys"):
            lines.append(
                "嵌套键（item_nested_keys）："
                + ", ".join(payload["item_nested_keys"])
            )
        items = payload.get("items") or []
        if items:
            lines.append("元素（标量字段已截断）：")
            for item in items:
                if isinstance(item, dict):
                    pairs = "  ".join(
                        f"{k}={json.dumps(v, ensure_ascii=False)}"
                        for k, v in item.items()
                    )
                    lines.append(f"  - {pairs}")
                else:
                    lines.append(f"  - {json.dumps(item, ensure_ascii=False)}")
        if payload.get("truncated"):
            lines.append("  …（其余项用 --limit/--offset 或 --fields 精确读取）")
    else:
        lines.append(
            f"格式：JSON brief（{root}）= "
            f"{json.dumps(payload.get('value'), ensure_ascii=False)}"
        )
    if payload.get("hint"):
        lines.append(f"提示：{payload['hint']}")
    return "\n".join(lines)
