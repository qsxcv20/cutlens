"""全局 stdout 输出预算：超预算原样落盘 + 紧凑回执；result show/list 选择性读取。

默认预算 6000 字符（``CUTLENS_OUTPUT_BUDGET`` 可调，0=关闭）。未超预算时 stdout 逐字节不变；
超预算时把完整输出写入工作区 ``outputs/``（无工作区则 ``~/.cache/cutlens/outputs``，
``CUTLENS_OUTPUT_DIR`` 可覆盖），并对 JSON/文本输出生成受预算约束的回执。
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

DEFAULT_BUDGET_CHARS = 6000
ENV_OUTPUT_BUDGET = "CUTLENS_OUTPUT_BUDGET"
ENV_OUTPUT_DIR = "CUTLENS_OUTPUT_DIR"
SPILL_SUBDIR = "outputs"
SPILL_HIDDEN_SUBDIR = Path(".cutlens") / "outputs"
CACHE_SUBDIR = Path(".cache") / "cutlens" / "outputs"

RESULT_NOT_FOUND = "RESULT_NOT_FOUND"
RESULT_INVALID = "RESULT_INVALID"
RESULT_ARGS = "RESULT_ARGS"

_BYPASS_COMMANDS = {"view"}
_HELP_TOKENS = {"-h", "--help", "--version"}
_GROUP_COMMANDS = {"asset", "music", "recipe", "case", "notes", "plan", "result"}
_SPILL_RE = re.compile(
    r"^(?P<ts>\d{8}-\d{6}-\d{3})_(?P<cmd>[A-Za-z0-9-]+)_"
    r"(?P<hash>[0-9a-f]{10})(?:-(?P<dup>\d+))?\.(?P<ext>json|txt)$"
)


class ResultError(Exception):
    """result 子命令的结构化错误。"""

    def __init__(self, code: str, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    @property
    def exit_code(self) -> int:
        return 2 if self.code == RESULT_ARGS else 1


@dataclass
class BudgetResult:
    output: str
    spilled: bool
    full_output: str | None = None
    warning: str | None = None
    is_json: bool = False


# ── 预算配置与全局开关 ───────────────────────────────────────────────


def parse_env_budget(environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(ENV_OUTPUT_BUDGET)
    if raw is None or not raw.strip():
        return DEFAULT_BUDGET_CHARS
    try:
        value = int(raw.strip())
    except ValueError:
        return DEFAULT_BUDGET_CHARS
    if value < 0:
        return DEFAULT_BUDGET_CHARS
    return value


def _parse_budget_value(raw: str) -> int | None:
    text = raw.strip()
    if not text:
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    if value < 0:
        return None
    return value


def extract_global_flags(
    args: Iterable[str],
) -> tuple[list[str], int | None, str | None]:
    """从任意位置剥离 --max-output N / --no-output-budget。

    返回 (剩余参数, 覆盖预算值, 错误信息)。覆盖值为 None 表示未给开关；0 表示关闭预算；
    错误信息非 None 时调用方应按用法错误处理。
    """
    cleaned: list[str] = []
    override: int | None = None
    items = list(args)
    i = 0
    while i < len(items):
        token = items[i]
        if token == "--":
            cleaned.extend(items[i:])
            break
        if token == "--no-output-budget":
            override = 0
            i += 1
            continue
        if token.startswith("--no-output-budget="):
            return cleaned, None, (
                "--no-output-budget 是纯开关，不带值：直接写 --no-output-budget 即可"
            )
        if token == "--max-output":
            if i + 1 >= len(items):
                return cleaned, None, (
                    "--max-output 需要一个非负整数（字符数；0=关闭预算）"
                )
            value = _parse_budget_value(items[i + 1])
            if value is None:
                return cleaned, None, (
                    f"--max-output 需要非负整数（0=关闭预算），收到：{items[i + 1]!r}"
                )
            override = value
            i += 2
            continue
        if token.startswith("--max-output="):
            raw = token.split("=", 1)[1]
            value = _parse_budget_value(raw)
            if value is None:
                return cleaned, None, (
                    f"--max-output 需要非负整数（0=关闭预算），收到：{raw!r}"
                )
            override = value
            i += 1
            continue
        cleaned.append(token)
        i += 1
    return cleaned, override, None


def resolve_budget_limit(override: int | None = None) -> int:
    if override is not None:
        return override
    return parse_env_budget()


class StdoutCapture:
    """替换 sys.stdout 的文本缓冲流；不接管 stderr。"""

    def __init__(self, target: TextIO) -> None:
        self._target = target
        self._parts: list[str] = []

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            raise TypeError("StdoutCapture 只接受 str")
        self._parts.append(s)
        return len(s)

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        probe = getattr(self._target, "isatty", None)
        if callable(probe):
            try:
                return bool(probe())
            except (OSError, ValueError):
                return False
        return False

    @property
    def encoding(self) -> str:
        return getattr(self._target, "encoding", None) or "utf-8"

    def getvalue(self) -> str:
        return "".join(self._parts)


def should_bypass_budget(args: Iterable[str], command: str = "") -> bool:
    items = list(args)
    if any(token in _HELP_TOKENS for token in items):
        return True
    first = command.split(" ", 1)[0] if command else ""
    return first in _BYPASS_COMMANDS


# ── 落盘目录与文件名 ─────────────────────────────────────────────────


def extract_workspace_arg(args: Iterable[str]) -> Path | None:
    items = list(args)
    found: Path | None = None
    i = 0
    while i < len(items):
        token = items[i]
        if token == "--":
            break
        if token in ("-w", "--workspace"):
            if i + 1 < len(items):
                found = Path(items[i + 1])
                i += 2
                continue
        elif token.startswith("--workspace="):
            value = token.split("=", 1)[1]
            if value:
                found = Path(value)
        elif token.startswith("-w") and not token.startswith("--") and len(token) > 2:
            value = token[2:].removeprefix("=")
            if value:
                found = Path(value)
        i += 1
    return found


def resolve_spill_dir(
    args: Iterable[str], environ: Mapping[str, str] | None = None
) -> Path:
    env = os.environ if environ is None else environ
    override = (env.get(ENV_OUTPUT_DIR) or "").strip()
    if override:
        return Path(override)
    workspace = extract_workspace_arg(args)
    if workspace is not None:
        return workspace / SPILL_SUBDIR
    return Path.home() / CACHE_SUBDIR


def _safe_command(command: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", command).strip("-").lower()
    cleaned = cleaned[:40].strip("-")
    return cleaned or "cutlens"


def spill_output(
    text: str, *, args: Iterable[str], command: str, is_json: bool
) -> Path:
    directory = resolve_spill_dir(list(args))
    directory.mkdir(parents=True, exist_ok=True)
    payload = text.encode("utf-8")
    digest = hashlib.sha1(payload).hexdigest()[:10]
    now = datetime.now()
    stamp = f"{now:%Y%m%d-%H%M%S}-{now.microsecond // 1000:03d}"
    stem = f"{stamp}_{_safe_command(command)}_{digest}"
    ext = "json" if is_json else "txt"
    for attempt in range(1, 1000):
        name = f"{stem}.{ext}" if attempt == 1 else f"{stem}-{attempt}.{ext}"
        path = directory / name
        created = False
        try:
            with open(path, "xb") as handle:
                created = True
                handle.write(payload)
        except FileExistsError:
            with contextlib.suppress(OSError):
                if path.read_bytes() == payload:
                    return path.resolve()
            continue
        except OSError:
            if created:
                with contextlib.suppress(OSError):
                    path.unlink()
            raise
        return path.resolve()
    raise OSError(f"无法在 {directory} 生成唯一输出文件名")


# ── 回执生成 ─────────────────────────────────────────────────────────


def _type_name(value: Any) -> str:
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


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _truncate_text(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    if limit <= 1:
        return value[:limit]
    return value[: limit - 1] + "…"


def parse_json_output(text: str) -> dict[str, Any] | list[Any] | None:
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        value = json.loads(stripped)
    except (ValueError, TypeError):
        return None
    if isinstance(value, (dict, list)):
        return value
    return None


def _is_small_inline(value: Any, max_string: int = 120, max_flat: int = 240) -> bool:
    if isinstance(value, str):
        return len(value) <= max_string
    if value is None or isinstance(value, (bool, int, float)):
        return True
    if isinstance(value, list):
        if not all(
            item is None or isinstance(item, (bool, int, float, str))
            for item in value
        ):
            return False
        if any(isinstance(item, str) and len(item) > max_string for item in value):
            return False
        return len(_compact_json(value)) <= max_flat
    if isinstance(value, dict):
        if not all(
            item is None or isinstance(item, (bool, int, float, str))
            for item in value.values()
        ):
            return False
        if any(
            isinstance(item, str) and len(item) > max_string
            for item in value.values()
        ):
            return False
        return len(_compact_json(value)) <= max_flat
    return False


def build_json_receipt(
    payload: Any,
    *,
    actual: int,
    limit: int,
    full_output: str | None,
    command: str,
    spill_error: str | None = None,
) -> str:
    is_obj = isinstance(payload, dict)
    schema_version: Any = 1
    ok: Any = True
    scalar_items: list[tuple[str, Any]] = []
    omitted_keys: list[str] = []
    all_keys: list[str] = []
    item_keys: list[str] = []
    item_keys_more = 0
    if is_obj:
        if "schema_version" in payload:
            schema_version = payload["schema_version"]
        if "ok" in payload:
            ok = payload["ok"]
        for key, value in payload.items():
            all_keys.append(str(key))
            if key in {"schema_version", "ok", "output_budget", "hint", "full_output"}:
                continue
            if _is_small_inline(value):
                scalar_items.append((str(key), value))
            else:
                omitted_keys.append(str(key))
    else:
        from cutlens.agentout import collect_item_keys

        raw_keys = collect_item_keys(payload, max_items=200)
        item_keys = raw_keys[:40]
        item_keys_more = len(raw_keys) - len(item_keys)

    def base_budget() -> dict[str, Any]:
        info: dict[str, Any] = {
            "limit_chars": limit,
            "actual_chars": actual,
            "spilled": full_output is not None,
        }
        if full_output is not None:
            info["full_output"] = full_output
        info["command"] = command
        return info

    if full_output is not None:
        if is_obj:
            example_keys = [str(key) for key, _ in scalar_items][:2]
            if not example_keys:
                example_keys = [
                    key
                    for key in all_keys
                    if key
                    not in {
                        "schema_version",
                        "ok",
                        "output_budget",
                        "hint",
                        "full_output",
                    }
                ][:2]
            if example_keys:
                concrete = (
                    f'cutlens result show "{full_output}" '
                    f'--fields {",".join(example_keys)} --json'
                )
            else:
                concrete = f'cutlens result show "{full_output}" --json'
            full_hint = (
                f"输出 {actual} 字符超过预算 {limit}；完整内容已保存到 {full_output}。"
                f'下一步：cutlens result show "{full_output}"（默认结构摘要），'
                "可加 --fields k1,k2 或 --path a.b 或 --limit N --offset M；"
                f"示例：{concrete}；读取结果继续受 {limit} 字符预算约束"
            )
            short_hint = f"下一步：{concrete}"
            tiny_hint = f'cutlens result show "{full_output}"'
        else:
            if item_keys:
                example = (
                    f'cutlens result show "{full_output}" '
                    f'--fields {",".join(item_keys[:2])} --limit 2 --json'
                )
                keys_preview = ", ".join(item_keys[:8])
                if len(item_keys) > 8 or item_keys_more:
                    keys_preview += "…"
                keys_note = f"（数组 {len(payload)} 项，元素键：{keys_preview}）"
            else:
                example = (
                    f'cutlens result show "{full_output}" '
                    "--limit 2 --offset 0 --json"
                )
                keys_note = f"（数组 {len(payload)} 项）"
            full_hint = (
                f"输出 {actual} 字符超过预算 {limit}；完整内容已保存到 {full_output}"
                f"{keys_note}。下一步：{example}；"
                "或 --path 0.<字段> 取单条、--offset M 翻页；"
                f"读取结果继续受 {limit} 字符预算约束"
            )
            short_hint = f"下一步：{example}"
            tiny_hint = f'cutlens result show "{full_output}" --limit 2 --json'
    else:
        full_hint = (
            f"输出 {actual} 字符超过预算 {limit}，但落盘失败（{spill_error}）；"
            "已降级为内联摘要。请检查 CUTLENS_OUTPUT_DIR 或工作区 outputs 目录权限"
        )
        short_hint = "落盘失败，已降级为内联摘要"
        tiny_hint = "已安全降级为内联摘要"

    def build(
        *,
        include_scalars: bool = True,
        include_top_full: bool = True,
        include_hint: bool = True,
        hint_text: str | None = None,
        include_keys: bool = True,
        include_omitted: bool = True,
        include_item_keys: bool = True,
        max_keys: int = 60,
        include_omitted_count: bool = True,
    ) -> dict[str, Any]:
        receipt: dict[str, Any] = {}
        receipt["schema_version"] = schema_version
        receipt["ok"] = ok
        if include_top_full and full_output is not None:
            receipt["full_output"] = full_output
        if include_scalars:
            for key, value in scalar_items:
                receipt[key] = value
        budget_info = base_budget()
        if is_obj:
            budget_info["root_type"] = "object"
            if include_keys:
                budget_info["keys"] = all_keys[:max_keys]
                if len(all_keys) > max_keys:
                    budget_info["keys_truncated"] = True
            if include_omitted and omitted_keys:
                shown = omitted_keys[:20]
                budget_info["omitted_keys"] = shown
                if len(omitted_keys) > len(shown) and include_omitted_count:
                    budget_info["omitted_keys_more"] = len(omitted_keys) - len(shown)
        else:
            budget_info["root_type"] = "array"
            budget_info["length"] = len(payload)
            type_counts: dict[str, int] = {}
            for item in payload[:200]:
                name = _type_name(item)
                type_counts[name] = type_counts.get(name, 0) + 1
            if len(payload) > 200:
                type_counts["sampled"] = 200
            budget_info["item_types"] = type_counts
            if include_item_keys and item_keys:
                shown_keys = item_keys[:max_keys]
                budget_info["item_keys"] = shown_keys
                more = item_keys_more + (len(item_keys) - len(shown_keys))
                if more > 0:
                    budget_info["item_keys_more"] = more
        if spill_error is not None:
            budget_info["spill_error"] = _truncate_text(spill_error, 160)
            budget_info["truncated"] = True
        receipt["output_budget"] = budget_info
        if include_hint:
            receipt["hint"] = hint_text if hint_text is not None else full_hint
        return receipt

    def compact_budget(
        *, with_item_keys: bool = False, max_keys: int = 25
    ) -> dict[str, Any]:
        info = base_budget()
        info["root_type"] = "object" if is_obj else "array"
        if not is_obj:
            info["length"] = len(payload)
            if with_item_keys and item_keys:
                shown_keys = item_keys[:max_keys]
                info["item_keys"] = shown_keys
                more = item_keys_more + (len(item_keys) - len(shown_keys))
                if more > 0:
                    info["item_keys_more"] = more
        return info

    placeholder_hint = (
        "下一步：cutlens result show <full_output> --fields/--path/--limit"
        if full_output is not None
        else "落盘失败，已降级为内联摘要"
    )

    def compact_receipt(
        hint_text: str,
        *,
        with_scalars: bool = True,
        with_top_full: bool = False,
        with_item_keys: bool = False,
    ) -> dict[str, Any]:
        receipt: dict[str, Any] = {
            "schema_version": schema_version,
            "ok": ok,
        }
        if with_top_full and full_output is not None:
            receipt["full_output"] = full_output
        if with_scalars:
            for key, value in scalar_items:
                receipt[key] = value
        receipt["output_budget"] = compact_budget(with_item_keys=with_item_keys)
        receipt["hint"] = hint_text
        return receipt

    candidates = [
        build(),
        build(include_omitted=False, max_keys=25, hint_text=short_hint),
        build(
            include_scalars=False,
            include_omitted=False,
            max_keys=12,
            hint_text=short_hint,
        ),
        compact_receipt(tiny_hint, with_top_full=True, with_item_keys=True),
        compact_receipt(tiny_hint, with_top_full=True),
        compact_receipt(tiny_hint, with_item_keys=True),
        compact_receipt(tiny_hint),
        compact_receipt(
            tiny_hint,
            with_scalars=False,
            with_top_full=True,
            with_item_keys=True,
        ),
        compact_receipt(tiny_hint, with_scalars=False, with_top_full=True),
        compact_receipt(tiny_hint, with_scalars=False, with_item_keys=True),
        compact_receipt(tiny_hint, with_scalars=False),
        compact_receipt(placeholder_hint, with_scalars=False),
        build(
            include_scalars=False,
            include_keys=False,
            include_omitted=False,
            include_item_keys=False,
            include_hint=False,
        ),
        {
            "schema_version": schema_version,
            "ok": ok,
            "output_budget": compact_budget(),
        },
    ]
    best = ""
    target = limit - 1 if limit > 1 else limit
    for candidate in candidates:
        line = _compact_json(candidate) + "\n"
        best = line
        if len(line) <= target:
            return line
    return best


def _fit_text_receipt(
    captured: str,
    *,
    actual: int,
    limit: int,
    full_output: str | None,
    spill_error: str | None = None,
) -> str:
    path_text = full_output or ""
    target = limit - 1 if limit > 1 else limit
    if full_output is not None:
        header = (
            f"[输出超预算] 原输出 {actual} 字符 > 预算 {limit}；"
            f"完整内容已保存：{path_text}\n"
        )
        footer = (
            f'下一步：cutlens result show "{path_text}" --head N｜--tail N｜'
            f"--lines A-B｜--grep TEXT（结果同受 {limit} 字符预算约束）\n"
        )
    else:
        header = (
            f"[输出超预算/落盘失败] 原输出 {actual} 字符 > 预算 {limit}："
            f"{_truncate_text(spill_error or '未知错误', 120)}\n"
        )
        footer = (
            "警告：已安全降级为内联截断"
            "（检查 CUTLENS_OUTPUT_DIR 或工作区 outputs 权限）\n"
        )

    def render(head: str, tail: str, omitted: int) -> str:
        return (
            header
            + f"--- 开头（{len(head)} 字符）---\n"
            + head
            + "\n"
            + f"--- 省略 {omitted} 字符 ---\n"
            + f"--- 结尾（{len(tail)} 字符）---\n"
            + tail
            + "\n"
            + footer
        )

    overhead = len(render("", "", 0))
    if overhead < target:
        allowance = target - overhead
        total_frag = min(allowance, actual)
        head_len = total_frag // 2
        tail_len = total_frag - head_len
        for _ in range(10):
            head = captured[:head_len]
            tail = captured[-tail_len:] if tail_len > 0 else ""
            omitted = actual - len(head) - len(tail)
            text = render(head, tail, omitted)
            overflow = len(text) - target
            if overflow <= 0:
                return text
            if tail_len >= overflow:
                tail_len -= overflow
            else:
                overflow -= tail_len
                tail_len = 0
                head_len = max(0, head_len - overflow)
            if head_len == 0 and tail_len == 0:
                break
        text = render("", "", actual)
        if len(text) <= target:
            return text
    if full_output is not None:
        minimal = (
            f"[输出超预算 {actual}>{limit}] 完整文件：{path_text}\n"
            f'下一步：cutlens result show "{path_text}" --head/--tail/--lines/--grep\n'
        )
        if len(minimal) <= target:
            return minimal
    if target <= 0:
        return ""
    suffix = f"…（省略 {max(0, actual - target)} 字符）"
    keep = max(0, target - len(suffix))
    if keep > 0:
        return captured[:keep] + suffix
    return captured[:target]


def emergency_truncate(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit]


def apply_output_budget(
    text: str,
    limit: int,
    *,
    args: Iterable[str] = (),
    command: str = "cutlens",
) -> BudgetResult:
    actual = len(text)
    if limit <= 0 or actual <= limit:
        return BudgetResult(output=text, spilled=False)
    payload = parse_json_output(text)
    is_json = payload is not None
    full_path: Path | None = None
    spill_error: str | None = None
    try:
        full_path = spill_output(
            text, args=list(args), command=command, is_json=is_json
        )
    except Exception as exc:  # noqa: BLE001 - 落盘失败必须安全降级
        spill_error = f"{type(exc).__name__}: {exc}"
    full_output = str(full_path) if full_path is not None else None
    if is_json:
        rendered = build_json_receipt(
            payload,
            actual=actual,
            limit=limit,
            full_output=full_output,
            command=command,
            spill_error=spill_error,
        )
    else:
        rendered = _fit_text_receipt(
            text,
            actual=actual,
            limit=limit,
            full_output=full_output,
            spill_error=spill_error,
        )
    warning = None
    if full_path is None:
        warning = (
            "警告：输出超出预算但落盘失败（"
            + _truncate_text(spill_error or "未知错误", 120)
            + "），已安全降级为内联截断\n"
        )
    return BudgetResult(
        output=rendered,
        spilled=full_path is not None,
        full_output=full_output,
        warning=warning,
        is_json=is_json,
    )


# ── result show / list ───────────────────────────────────────────────


def _coerce_nonneg_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ResultError(
            RESULT_ARGS, f"{name} 需要非负整数，收到：{value!r}", f"示例：{name} 10"
        )
    if isinstance(value, int):
        number = value
    else:
        raw = str(value).strip()
        try:
            number = int(raw)
        except ValueError as exc:
            raise ResultError(
                RESULT_ARGS,
                f"{name} 需要非负整数，收到：{value!r}",
                f"示例：{name} 10",
            ) from exc
    if number < 0:
        raise ResultError(
            RESULT_ARGS, f"{name} 不能为负：{number}", f"示例：{name} 10"
        )
    return number


def _parse_lines_spec(spec: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", spec or "")
    if not match:
        raise ResultError(
            RESULT_ARGS,
            f"--lines 格式应为 A-B（1 起始），收到：{spec!r}",
            "示例：--lines 1-40",
        )
    start = int(match.group(1))
    end = int(match.group(2) or match.group(1))
    if start < 1 or end < start:
        raise ResultError(
            RESULT_ARGS,
            f"--lines 范围无效：{spec!r}（需 1 ≤ A ≤ B）",
            "示例：--lines 1-40",
        )
    return start, end


def _load_result_file(path_str: str) -> tuple[Path, str, bool, Any, int]:
    path = Path(path_str).expanduser()
    if not path.exists() or not path.is_file():
        raise ResultError(
            RESULT_NOT_FOUND,
            f"落盘输出文件不存在：{path_str}",
            "用 cutlens result list -w <工作区> 查看可读取的落盘输出路径",
        )
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ResultError(
            RESULT_INVALID,
            f"无法读取文件：{path_str}（{exc}）",
            "检查文件权限与路径",
        ) from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ResultError(
            RESULT_INVALID,
            f"文件不是有效 UTF-8 文本：{path_str}",
            "仅支持 cutlens 落盘的 UTF-8 JSON/文本输出",
        ) from exc
    resolved = path.resolve()
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            payload = json.loads(text)
        except ValueError as exc:
            raise ResultError(
                RESULT_INVALID,
                f"JSON 解析失败：{exc}",
                f"检查文件内容：{resolved}",
            ) from exc
        return resolved, text, True, payload, len(raw)
    if suffix == ".txt":
        return resolved, text, False, None, len(raw)
    stripped = text.lstrip()
    if stripped[:1] in ("{", "["):
        try:
            payload = json.loads(stripped)
        except ValueError:
            payload = None
        if isinstance(payload, (dict, list)):
            return resolved, text, True, payload, len(raw)
    return resolved, text, False, None, len(raw)


def _lookup_dotted(value: Any, dotted: str) -> Any:
    spec = (dotted or "").strip()
    if spec == "$":
        return value
    spec = spec.removeprefix("$.")
    if not spec:
        raise ResultError(
            RESULT_ARGS,
            "--path 不能为空",
            "示例：--path segments 或 --path segments.0.start_t",
        )
    current = value
    parts = spec.split(".")
    for depth, part in enumerate(parts):
        segment = part.strip()
        if not segment:
            raise ResultError(
                RESULT_ARGS,
                f"--path 语法错误：{dotted!r}（点路径每段不能为空）",
                "示例：--path segments.0.start_t",
            )
        walked = ".".join(parts[: depth + 1])
        if isinstance(current, dict):
            if segment not in current:
                keys = [str(k) for k in current]
                shown = "、".join(keys[:12])
                if len(keys) > 12:
                    shown += "…"
                hint = f"该层可用键：{shown}" if shown else "该层是空对象"
                raise ResultError(RESULT_ARGS, f"--path 不存在：{walked}", hint)
            current = current[segment]
        elif isinstance(current, list):
            try:
                index = int(segment)
            except ValueError as exc:
                raise ResultError(
                    RESULT_ARGS,
                    f"--path 指向数组时需用数字下标：{walked}",
                    f"数组长度 {len(current)}；示例：{walked}.0",
                ) from exc
            if index < 0 or index >= len(current):
                raise ResultError(
                    RESULT_ARGS,
                    f"--path 下标越界：{walked}（数组长度 {len(current)}）",
                    "检查下标范围",
                )
            current = current[index]
        else:
            raise ResultError(
                RESULT_ARGS,
                f"--path 无法继续取值：{walked}（当前是 {_type_name(current)}）",
                "检查路径层级是否与 JSON 结构一致",
            )
    return current


def _apply_fields_to_value(value: Any, fields: str | None) -> Any:
    if fields is None:
        return value
    from cutlens.agentout import FieldsError, project_payload

    def project(item: Any) -> Any:
        if not isinstance(item, dict):
            raise ResultError(
                RESULT_ARGS,
                "--fields 只能用于 JSON 对象（或对象数组）",
                "先用 --path 指向对象；或直接查看文本/数组",
            )
        try:
            return project_payload(item, fields)
        except FieldsError as exc:
            raise ResultError(RESULT_ARGS, exc.message, exc.hint) from exc

    if isinstance(value, dict):
        return project(value)
    if isinstance(value, list):
        return [project(item) for item in value]
    raise ResultError(
        RESULT_ARGS,
        "--fields 只能用于 JSON 对象（或对象数组）",
        "示例：--fields video_id,duration",
    )


def summarize_json_value(value: Any, *, max_keys: int = 50) -> dict[str, Any]:
    if isinstance(value, dict):
        entries: list[dict[str, Any]] = []
        for key, item in list(value.items())[:max_keys]:
            entry: dict[str, Any] = {"key": str(key), "type": _type_name(item)}
            if isinstance(item, (str, list, dict)):
                entry["length"] = len(item)
            if (
                item is None
                or isinstance(item, (bool, int, float))
                or (isinstance(item, str) and len(item) <= 60)
            ):
                entry["value"] = item
            entries.append(entry)
        summary: dict[str, Any] = {
            "root_type": "object",
            "key_count": len(value),
            "keys": entries,
        }
        if len(value) > max_keys:
            summary["keys_truncated"] = True
        return summary
    if isinstance(value, list):
        counts: dict[str, int] = {}
        for item in value[:500]:
            name = _type_name(item)
            counts[name] = counts.get(name, 0) + 1
        if len(value) > 500:
            counts["sampled"] = 500
        return {
            "root_type": "array",
            "length": len(value),
            "item_types": counts,
        }
    if isinstance(value, str):
        preview = _truncate_text(value, 120)
    else:
        preview = value
    return {"root_type": _type_name(value), "value": preview}


def _format_json_summary_text(
    path: Path,
    size_bytes: int,
    chars: int,
    summary: dict[str, Any],
    hint: str,
) -> str:
    root = summary.get("root_type")
    if root == "object":
        lines = [
            f"文件：{path}",
            f"格式：JSON 对象（{summary.get('key_count', 0)} 个顶层键）",
            f"大小：{size_bytes} 字节 / {chars} 字符",
            "顶层键（keys）：",
        ]
        for entry in summary.get("keys", []):
            detail = str(entry["type"])
            if "length" in entry:
                detail += f" (len={entry['length']})"
            if "value" in entry:
                detail += f" = {json.dumps(entry['value'], ensure_ascii=False)}"
            lines.append(f"  {entry['key']}: {detail}")
        if summary.get("keys_truncated"):
            lines.append("  …（仅列前 50 个键；用 --path/--fields 精确读取）")
    elif root == "array":
        type_text = ", ".join(
            f"{name}×{count}" for name, count in summary.get("item_types", {}).items()
        )
        lines = [
            f"文件：{path}",
            f"格式：JSON 数组（{summary.get('length', 0)} 项）",
            f"大小：{size_bytes} 字节 / {chars} 字符",
            f"元素类型：{type_text}",
        ]
    else:
        lines = [
            f"文件：{path}",
            f"格式：JSON ({root}) = {json.dumps(summary.get('value'), ensure_ascii=False)}",
            f"大小：{size_bytes} 字节 / {chars} 字符",
        ]
    lines.append(f"提示：{hint}")
    return "\n".join(lines)


def _format_text_summary_text(
    path: Path,
    size_bytes: int,
    text: str,
    text_lines: list[str],
    hint: str,
) -> str:
    lines = [
        f"文件：{path}",
        f"格式：文本（{len(text_lines)} 行）",
        f"大小：{size_bytes} 字节 / {len(text)} 字符",
        "开头预览：",
    ]
    preview = [_truncate_text(line, 100) for line in text_lines[:3]]
    if preview:
        for line in preview:
            lines.append(f"  {line}")
        if len(text_lines) > 3:
            lines.append("  …")
    else:
        lines.append("  （空文件）")
    lines.append(f"提示：{hint}")
    return "\n".join(lines)


def result_show(
    *,
    path: str,
    fields: str | None = None,
    json_path: str | None = None,
    limit: Any = None,
    offset: Any = None,
    as_json: bool = False,
    head: Any = None,
    tail: Any = None,
    lines: str | None = None,
    grep: str | None = None,
    brief: bool = False,
    max_chars: int | None = None,
) -> str:
    resolved, text, is_json, payload, size_bytes = _load_result_file(path)
    limit_i = _coerce_nonneg_int(limit, "--limit")
    offset_i = _coerce_nonneg_int(offset, "--offset")
    head_i = _coerce_nonneg_int(head, "--head")
    tail_i = _coerce_nonneg_int(tail, "--tail")

    if brief and not is_json:
        raise ResultError(
            RESULT_ARGS,
            "--brief 仅用于 JSON 落盘输出",
            "文本输出请用 --head/--tail/--lines/--grep（默认摘要已是精简预览）",
        )

    if is_json:
        if any(
            value is not None for value in (head_i, tail_i, lines, grep)
        ):
            raise ResultError(
                RESULT_ARGS,
                "JSON 落盘输出不支持 --head/--tail/--lines/--grep",
                "JSON 请用 --fields/--path/--limit/--offset；文本输出才支持 head/tail/lines/grep",
            )
        has_selector = (
            fields is not None
            or json_path is not None
            or limit_i is not None
            or offset_i is not None
        )
        if not has_selector and not brief:
            summary = summarize_json_value(payload)
            hint = (
                f'默认只显示结构摘要；按需读取：cutlens result show "{resolved}" '
                "--fields k1,k2｜--path a.b｜--limit N --offset M（加 --json 输出 JSON）"
            )
            if as_json:
                out: dict[str, Any] = {
                    "schema_version": 1,
                    "ok": True,
                    "path": str(resolved),
                    "format": "json",
                    "size_bytes": size_bytes,
                    "chars": len(text),
                }
                out.update(summary)
                out["hint"] = hint
                return _compact_json(out)
            return _format_json_summary_text(
                resolved, size_bytes, len(text), summary, hint
            )
        selected = payload
        if json_path is not None:
            selected = _lookup_dotted(selected, json_path)
        if isinstance(selected, list):
            start = offset_i or 0
            end = None if limit_i is None else start + limit_i
            selected = selected[start:end]
        elif limit_i is not None or offset_i is not None:
            raise ResultError(
                RESULT_ARGS,
                "--limit/--offset 只能用于 JSON 数组（可先用 --path 指向数组）",
                "示例：--path segments --limit 20 --offset 0",
            )
        selected = _apply_fields_to_value(selected, fields)
        if brief:
            from cutlens.agentout import build_json_brief, format_json_brief_text

            selector = (json_path or "").strip().removeprefix("$.").removeprefix(
                "$"
            )
            selector = selector or None
            meta: dict[str, Any] = {
                "path": str(resolved),
                "format": "json",
                "brief": True,
                "size_bytes": size_bytes,
                "chars": len(text),
            }
            brief_payload = build_json_brief(
                selected,
                meta=meta,
                base_path=selector or "",
                source_path=str(resolved),
                selector_path=selector,
                offset=offset_i,
                max_chars=max_chars,
            )
            if as_json:
                return _compact_json(brief_payload)
            return format_json_brief_text(brief_payload)
        return _compact_json(selected)

    if fields is not None or json_path is not None:
        raise ResultError(
            RESULT_ARGS,
            "文本落盘输出不支持 --fields/--path",
            "文本请用 --head/--tail/--lines/--grep；JSON 才用 --fields/--path",
        )
    modes = [
        head_i is not None,
        tail_i is not None,
        lines is not None,
        grep is not None,
    ]
    if sum(modes) > 1:
        raise ResultError(
            RESULT_ARGS,
            "--head/--tail/--lines/--grep 一次只能选一种",
            '示例：--head 40 或 --grep "关键词" --limit 20',
        )
    text_lines = text.splitlines()
    line_count = len(text_lines)
    if not any(modes) and (limit_i is not None or offset_i is not None):
        raise ResultError(
            RESULT_ARGS,
            "文本落盘输出使用 --limit/--offset 时需要配合 --grep",
            "示例：--grep 关键词 --limit 20 --offset 0；或 --head/--tail/--lines 取行",
        )
    if any(modes):
        if offset_i is not None and grep is None:
            raise ResultError(
                RESULT_ARGS,
                "--offset 仅用于 JSON 数组或文本 --grep 分页",
                "示例：--grep 关键词 --offset 20 --limit 20",
            )
        if limit_i is not None and grep is None:
            raise ResultError(
                RESULT_ARGS,
                "--limit 仅用于 JSON 数组或文本 --grep 命中上限",
                "示例：--grep 关键词 --limit 20",
            )
        if head_i is not None:
            content = "\n".join(text_lines[:head_i])
            if as_json:
                return _compact_json(
                    {
                        "schema_version": 1,
                        "ok": True,
                        "path": str(resolved),
                        "format": "text",
                        "mode": "head",
                        "head": head_i,
                        "line_count": line_count,
                        "size_bytes": size_bytes,
                        "content": content,
                    }
                )
            return content
        if tail_i is not None:
            chosen = text_lines[-tail_i:] if tail_i > 0 else []
            content = "\n".join(chosen)
            if as_json:
                return _compact_json(
                    {
                        "schema_version": 1,
                        "ok": True,
                        "path": str(resolved),
                        "format": "text",
                        "mode": "tail",
                        "tail": tail_i,
                        "line_count": line_count,
                        "size_bytes": size_bytes,
                        "content": content,
                    }
                )
            return content
        if lines is not None:
            start, end = _parse_lines_spec(lines)
            content = "\n".join(text_lines[start - 1 : end])
            if as_json:
                return _compact_json(
                    {
                        "schema_version": 1,
                        "ok": True,
                        "path": str(resolved),
                        "format": "text",
                        "mode": "lines",
                        "start": start,
                        "end": end,
                        "line_count": line_count,
                        "size_bytes": size_bytes,
                        "content": content,
                    }
                )
            return content
        pattern = grep if grep is not None else ""
        offset_value = offset_i or 0
        limit_value = 20 if limit_i is None else limit_i
        matches = [
            (index + 1, line)
            for index, line in enumerate(text_lines)
            if pattern in line
        ]
        total = len(matches)
        page = (
            matches[offset_value : offset_value + limit_value]
            if limit_value > 0
            else []
        )
        truncated = offset_value + len(page) < total
        if as_json:
            return _compact_json(
                {
                    "schema_version": 1,
                    "ok": True,
                    "path": str(resolved),
                    "format": "text",
                    "mode": "grep",
                    "pattern": pattern,
                    "match_count": total,
                    "offset": offset_value,
                    "limit": limit_value,
                    "truncated": truncated,
                    "matches": [
                        {"line": number, "text": line} for number, line in page
                    ],
                }
            )
        if not matches:
            return f"无命中：{pattern}"
        if not page:
            return (
                f"无命中：{pattern}（共 {total} 条，当前 offset={offset_value} 超出范围）"
            )
        return "\n".join(
            f"{number}: {line}" for number, line in page
        )

    hint = (
        f'默认只显示安全摘要；按需读取：cutlens result show "{resolved}" '
        "--head N｜--tail N｜--lines A-B｜--grep TEXT --limit 20（加 --json 输出 JSON）"
    )
    if as_json:
        preview = [_truncate_text(line, 120) for line in text_lines[:3]]
        return _compact_json(
            {
                "schema_version": 1,
                "ok": True,
                "path": str(resolved),
                "format": "text",
                "size_bytes": size_bytes,
                "chars": len(text),
                "line_count": line_count,
                "preview": preview,
                "hint": hint,
            }
        )
    return _format_text_summary_text(
        resolved, size_bytes, text, text_lines, hint
    )


def _list_dirs(
    workspace: str | None, environ: Mapping[str, str] | None = None
) -> list[Path]:
    env = os.environ if environ is None else environ
    override = (env.get(ENV_OUTPUT_DIR) or "").strip()
    if override:
        return [Path(override)]
    if workspace is not None:
        ws = Path(workspace)
        return [ws / SPILL_SUBDIR, ws / SPILL_HIDDEN_SUBDIR]
    return [Path.home() / CACHE_SUBDIR]


def _display_command_from_filename(raw: str) -> str:
    if "-" in raw:
        head, rest = raw.split("-", 1)
        if head in _GROUP_COMMANDS and rest:
            return f"{head} {rest}"
    return raw


def _human_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def collect_result_files(
    workspace: str | None = None, environ: Mapping[str, str] | None = None
) -> tuple[list[Path], list[dict[str, Any]]]:
    dirs = _list_dirs(workspace, environ)
    ranked: list[tuple[int, str, dict[str, Any]]] = []
    seen: set[str] = set()
    for directory in dirs:
        if not directory.is_dir():
            continue
        try:
            candidates = list(directory.iterdir())
        except OSError:
            continue
        for file in candidates:
            try:
                if not file.is_file():
                    continue
            except OSError:
                continue
            if file.suffix.lower() not in {".json", ".txt"}:
                continue
            try:
                resolved = file.resolve()
                key = (
                    str(resolved).lower() if os.name == "nt" else str(resolved)
                )
                if key in seen:
                    continue
                stat = file.stat()
            except OSError:
                continue
            seen.add(key)
            match = _SPILL_RE.match(file.name)
            if match:
                stamp = match.group("ts")
                command = _display_command_from_filename(match.group("cmd"))
                display_time = (
                    f"{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]} "
                    f"{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}"
                )
                fmt = "json" if match.group("ext") == "json" else "text"
                timestamp = stamp
            else:
                moment = datetime.fromtimestamp(stat.st_mtime)
                display_time = f"{moment:%Y-%m-%d %H:%M:%S}"
                command = file.stem
                fmt = "json" if file.suffix.lower() == ".json" else "text"
                timestamp = f"{moment:%Y%m%d-%H%M%S}-000"
            entry = {
                "time": display_time,
                "timestamp": timestamp,
                "command": command,
                "format": fmt,
                "size_bytes": int(stat.st_size),
                "size": int(stat.st_size),
                "name": file.name,
                "path": str(resolved),
            }
            ranked.append((stat.st_mtime_ns, file.name, entry))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return dirs, [entry for _, _, entry in ranked]


def result_list(
    *,
    workspace: str | None = None,
    as_json: bool = False,
    environ: Mapping[str, str] | None = None,
) -> str:
    dirs, entries = collect_result_files(workspace, environ)
    if as_json:
        return _compact_json(
            {
                "schema_version": 1,
                "ok": True,
                "dirs": [str(directory) for directory in dirs],
                "count": len(entries),
                "outputs": entries,
            }
        )
    dirs_text = "，".join(str(directory) for directory in dirs)
    if not entries:
        return f"暂无落盘输出（已查找：{dirs_text}）"
    lines = [f"已落盘输出（{len(entries)} 条；目录：{dirs_text}）："]
    for entry in entries:
        lines.append(
            f"  {entry['time']}  {_human_size(int(entry['size_bytes']))}  "
            f"{entry['command']}  {entry['path']}"
        )
    return "\n".join(lines)
