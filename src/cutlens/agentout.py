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
