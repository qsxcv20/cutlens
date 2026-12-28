"""JSON 字段裁剪：给 AI Agent 的 JSON 输出只保留需要的字段（降 token）。"""

from __future__ import annotations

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
        items.append({"code": str(code or ""), "message": clip_text(message)})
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
