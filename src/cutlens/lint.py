"""lint 镜头规范：对剪辑计划做机器校验，保证"不出错"的底线。

规则来自剪辑师规范的可机检子集：
- 段时长落在配方区间内（节奏）
- 开场钩子够短
- 信息变化间隔不过长（不拖）
- 转场只用配方允许的手法/素材 id
- 渐隐黑只用于收尾（章节呼吸）
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cutlens.recipes import Recipe

FADE_ALIASES = {"fade_black", "fade_to_black", "fade", "渐隐黑", "渐隐", "黑屏收尾"}
LINT_STYLES = ("standard", "full_clip", "long_take")
LINT_STYLE_ALIASES = {"story": "long_take"}
RHYTHM_RULES = frozenset({"R1", "R2", "R3"})
RHYTHM_SILENCED_STYLES = frozenset({"full_clip", "long_take"})
FADE_MAX_SEC = 30.0
BLACK_MAX_SEC = 60.0
DURATION_FIELDS = (
    ("fade_in", FADE_MAX_SEC),
    ("fade_out", FADE_MAX_SEC),
    ("black_head", BLACK_MAX_SEC),
    ("black_tail", BLACK_MAX_SEC),
)


def normalize_lint_style(value: Any) -> str:
    style = str(value or "standard").strip().lower().replace("-", "_")
    style = LINT_STYLE_ALIASES.get(style, style)
    if style not in LINT_STYLES:
        raise ValueError(
            f"未知 lint style：{value}（可选 {' / '.join(LINT_STYLES)}；"
            f"别名 story → long_take）"
        )
    return style


@dataclass
class Finding:
    level: str  # error | warn
    rule: str
    message: str
    segment: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "rule": self.rule,
            "message": self.message,
            "segment": self.segment,
        }


@dataclass
class LintReport:
    style: str
    findings: list[Finding]
    suppressed: list[Finding]

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.level != "error"]


def count_by_rule(findings: list[Finding]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for f in findings:
        counts[f.rule] = counts.get(f.rule, 0) + 1
    return dict(sorted(counts.items()))


def _collect_findings(
    plan: dict[str, Any], recipe: Recipe, *, plan_path: Path | None = None
) -> list[Finding]:
    findings: list[Finding] = []
    segs = plan.get("segments") or []
    if not segs:
        findings.append(Finding("error", "E00", "计划没有 segments"))
        return findings

    # R10 片头/片尾时长字段（fade_in/fade_out/black_head/black_tail）合法性
    for field, max_sec in DURATION_FIELDS:
        raw = plan.get(field)
        if raw is None or raw == "":
            continue
        if isinstance(raw, bool):
            findings.append(
                Finding("error", "R10", f"{field} 必须是数字（秒）：{raw!r}")
            )
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            findings.append(
                Finding("error", "R10", f"{field} 必须是数字（秒）：{raw!r}")
            )
            continue
        if not math.isfinite(val):
            findings.append(
                Finding("error", "R10", f"{field} 必须是有限数字（秒）：{raw!r}")
            )
        elif val < 0:
            findings.append(
                Finding("error", "R10", f"{field} 不能为负数（{val:g}s）")
            )
        elif val > max_sec:
            findings.append(
                Finding(
                    "error",
                    "R10",
                    f"{field}={val:g}s 超过合理上界 {max_sec:g}s",
                )
            )

    lo, hi = recipe.shot_sec
    _, phi = recipe.pace_sec

    # R1 开场钩子：第一段要短、抓人
    first = segs[0]
    first_dur = float(first["end_t"]) - float(first["start_t"])
    if first_dur > recipe.hook_sec + 0.01:
        findings.append(
            Finding(
                "warn",
                "R1",
                f"开场段 {first_dur:.1f}s 超过钩子上限 {recipe.hook_sec}s，前 {recipe.hook_sec:.0f}s 要抓人",
                1,
            )
        )

    # R2 段时长节奏区间
    for i, s in enumerate(segs, start=1):
        dur = float(s["end_t"]) - float(s["start_t"])
        if dur < lo - 0.01:
            findings.append(
                Finding(
                    "warn", "R2", f"段 {i} 只有 {dur:.1f}s，短于配方下限 {lo}s（碎）", i
                )
            )
        elif dur > hi + 0.01:
            findings.append(
                Finding(
                    "warn", "R2", f"段 {i} 长达 {dur:.1f}s，超过配方上限 {hi}s（拖）", i
                )
            )

    # R3 信息变化间隔：相邻段落间隔不超过 pace 上限（按累计时长检查）
    elapsed = 0.0
    last_change = 0.0
    for i, s in enumerate(segs, start=1):
        dur = float(s["end_t"]) - float(s["start_t"])
        elapsed += dur
        # 有新段即视为信息变化点；段内超长已在 R2 覆盖
        if elapsed - last_change > phi + 0.01:
            findings.append(
                Finding(
                    "warn",
                    "R3",
                    f"距上次信息变化已 {elapsed - last_change:.1f}s，超过 {phi}s",
                    i,
                )
            )
        last_change = elapsed

    # R4 转场：只用默认手法或素材 id（不允许自创语义）
    allowed_semantic = set(recipe.transitions.values())
    for i, s in enumerate(segs, start=1):
        t = s.get("transition_after")
        if not t:
            continue
        if isinstance(t, dict):
            continue  # 重叠转场对象由 R9 校验
        if t not in ("hard_cut", "fade_black") and not str(t).startswith(
            ("ast-", "trans")
        ):
            # 素材 id 形如 12 位 hex（asset 库）；语义词只允许配方里出现过的手法
            if t in allowed_semantic:
                continue
            if len(str(t)) >= 8:
                continue  # 视为素材 id，由渲染期校验存在性
            findings.append(
                Finding(
                    "error",
                    "R4",
                    f"段 {i} 转场「{t}」不在配方允许范围（默认 hard_cut，语义："
                    f"{'/'.join(sorted(allowed_semantic))}）",
                    i,
                )
            )

    # R5 渐隐黑只用于收尾（含中文别名——配方语义表里就写着「渐隐黑」）
    for i, s in enumerate(segs[:-1], start=1):
        t_after = s.get("transition_after")
        if isinstance(t_after, str) and t_after in FADE_ALIASES:
            findings.append(
                Finding("error", "R5", f"段 {i} 用了渐隐黑类转场，只允许在片尾", i)
            )

    # R9 重叠转场与段内 effects 规格（格式/越界/冲突/自定义插件可用性）
    from cutlens.effects import (
        EffectError,
        check_effect_available,
        normalize_overlap_spec,
        normalize_segment_effects,
    )

    plan_dir = plan_path.parent if plan_path is not None else None
    seg_count = len(segs)
    overlap_after: dict[int, Any] = {}
    for i, s in enumerate(segs, start=1):
        dur = float(s["end_t"]) - float(s["start_t"])
        raw_tr = s.get("transition_after")
        if isinstance(raw_tr, dict):
            try:
                ov_spec = normalize_overlap_spec(raw_tr, index=i - 1)
            except EffectError as e:
                findings.append(
                    Finding("error", "R9", f"段 {i} 重叠转场无效：{e}", i)
                )
                ov_spec = None
            if ov_spec is not None:
                overlap_after[i] = ov_spec
                if i == seg_count:
                    findings.append(
                        Finding(
                            "error",
                            "R9",
                            f"段 {i} 的 transition_after 是重叠转场，但最后一段之后没有下一段可重叠",
                            i,
                        )
                    )
                elif ov_spec.overlap >= dur:
                    findings.append(
                        Finding(
                            "error",
                            "R9",
                            f"段 {i} 重叠 {ov_spec.overlap:g}s 必须小于段时长 {dur:g}s",
                            i,
                        )
                    )
                try:
                    check_effect_available(
                        ov_spec.effect,
                        plan_dir,
                        kind="transition",
                        what=f"段 {i} transition_after",
                    )
                except EffectError as e:
                    findings.append(Finding("error", "R9", str(e), i))
        elif raw_tr not in (None, "") and not isinstance(raw_tr, (str, dict)):
            findings.append(
                Finding(
                    "error",
                    "R9",
                    f"段 {i} transition_after 必须是素材 id 字符串或重叠转场对象：{raw_tr!r}",
                    i,
                )
            )
        effects = []
        raw_effects = s.get("effects")
        if raw_effects is not None and not isinstance(raw_effects, list):
            findings.append(
                Finding("error", "R9", f"段 {i} effects 无效：必须是数组", i)
            )
            raw_effects = []
        for raw_item in raw_effects or []:
            try:
                effects.extend(normalize_segment_effects([raw_item], index=i - 1))
            except EffectError as e:
                # 单项无效不阻断其余项检查（一次 lint 报全所有问题）
                findings.append(Finding("error", "R9", f"段 {i} {e}", i))
        prev_ov = overlap_after.get(i - 1)
        next_ov = overlap_after.get(i)
        for j, se in enumerate(effects, start=1):
            end = dur if se.end_t is None else se.end_t
            if se.start_t >= dur:
                findings.append(
                    Finding(
                        "error",
                        "R9",
                        f"段 {i} effects[{j}] 起点 {se.start_t:g}s 超出段时长 {dur:g}s"
                        "（start_t/end_t 相对该段源入点）",
                        i,
                    )
                )
            if end > dur + 1e-6:
                findings.append(
                    Finding(
                        "error",
                        "R9",
                        f"段 {i} effects[{j}] 终点 {end:g}s 超出段时长 {dur:g}s",
                        i,
                    )
                )
            try:
                check_effect_available(
                    se.effect,
                    plan_dir,
                    kind="segment",
                    what=f"段 {i} effects[{j}]",
                )
            except EffectError as e:
                findings.append(Finding("error", "R9", str(e), i))
        if effects and s.get("matte") is not None:
            findings.append(
                Finding(
                    "error",
                    "R9",
                    f"段 {i} 不能同时使用 matte 与 effects（请拆段或去掉其一）",
                    i,
                )
            )
        if s.get("matte") is not None and (prev_ov is not None or next_ov is not None):
            findings.append(
                Finding(
                    "error",
                    "R9",
                    f"段 {i} 使用 matte，暂不支持同时参与重叠转场（请改用旧版转场素材 id 或拆段）",
                    i,
                )
            )
        if prev_ov is not None or next_ov is not None:
            total_ov = (prev_ov.overlap if prev_ov else 0.0) + (
                next_ov.overlap if next_ov else 0.0
            )
            if total_ov >= dur:
                findings.append(
                    Finding(
                        "error",
                        "R9",
                        f"段 {i} 与相邻段重叠合计 {total_ov:g}s ≥ 段时长 {dur:g}s，主区间必须大于 0",
                        i,
                    )
                )

    # R6 每段必须写剪辑理由（规范与机器校验对齐）
    for i, s in enumerate(segs, start=1):
        if not str(s.get("reason", "")).strip():
            findings.append(
                Finding("error", "R6", f"段 {i} 缺 reason（每段必须写剪辑理由）", i)
            )

    # R7 抠像字段语法（只校验格式；缓存是否存在由 render/dry-run 检查）
    from cutlens.matte import normalize_matte_spec

    for i, s in enumerate(segs, start=1):
        if s.get("matte") is not None:
            try:
                normalize_matte_spec(s["matte"])
            except ValueError as e:
                findings.append(
                    Finding("error", "R7", f"段 {i} matte 字段无效：{e}", i)
                )

    # R8 字幕字段语法（给出 plan_path 时同时校验字幕文件可读/可解析）
    from cutlens.subtitles import SubtitleError, load_subtitle_config

    try:
        sub_cfg = load_subtitle_config(
            plan, plan_path=plan_path, check_files=plan_path is not None
        )
    except SubtitleError as e:
        msg = e.message + (f"（{e.hint}）" if e.hint else "")
        findings.append(Finding("error", "R8", f"字幕配置无效：{msg}"))
    else:
        cues = (sub_cfg or {}).get("cues") or []
        for i in range(len(cues) - 1):
            a, b = cues[i], cues[i + 1]
            if float(b["start"]) < float(a["end"]) - 1e-6:
                findings.append(
                    Finding(
                        "warn",
                        "R8",
                        f"字幕第 {i + 1} 条（{float(a['start']):.2f}–{float(a['end']):.2f}s）与"
                        f"第 {i + 2} 条（{float(b['start']):.2f}–{float(b['end']):.2f}s）时间重叠，同屏可能叠字",
                    )
                )

    return findings


def run_lint(
    plan: dict[str, Any],
    recipe: Recipe,
    *,
    plan_path: Path | None = None,
    style: Any = None,
) -> LintReport:
    resolved = normalize_lint_style(
        style if style not in (None, "") else plan.get("style")
    )
    all_findings = _collect_findings(plan, recipe, plan_path=plan_path)
    if resolved in RHYTHM_SILENCED_STYLES:
        suppressed = [f for f in all_findings if f.rule in RHYTHM_RULES]
        active = [f for f in all_findings if f.rule not in RHYTHM_RULES]
    else:
        suppressed, active = [], all_findings
    return LintReport(style=resolved, findings=active, suppressed=suppressed)


def lint_plan(
    plan: dict[str, Any],
    recipe: Recipe,
    *,
    plan_path: Path | None = None,
    style: Any = None,
) -> list[Finding]:
    return run_lint(plan, recipe, plan_path=plan_path, style=style).findings


def _rule_breakdown(findings: list[Finding]) -> str:
    return " / ".join(f"{r}×{n}" for r, n in count_by_rule(findings).items())


def format_findings(findings: list[Finding]) -> str:
    if not findings:
        return "lint 通过：计划符合配方规范。"
    lines = [f"lint 发现 {len(findings)} 项："]
    for f in findings:
        seg = f"（段 {f.segment}）" if f.segment else ""
        lines.append(f"  [{f.level}] {f.rule}{seg} {f.message}")
    return "\n".join(lines)


def format_report(report: LintReport, *, summary: bool = False) -> str:
    errors, warnings = report.errors, report.warnings
    suppressed_note = ""
    if report.suppressed:
        suppressed_note = (
            f" · 抑制 {len(report.suppressed)} 条节奏建议（{_rule_breakdown(report.suppressed)}）"
        )
    if summary:
        verdict = "lint 通过" if not errors else "lint 未通过"
        lines = [
            (
                f"{verdict}：{len(errors)} error · {len(warnings)} warning"
                f" · style={report.style}{suppressed_note}"
            )
        ]
        for f in errors:
            seg = f"（段 {f.segment}）" if f.segment else ""
            lines.append(f"  [{f.level}] {f.rule}{seg} {f.message}")
        if warnings and not errors:
            lines.append(f"  warning 分布：{_rule_breakdown(warnings)}")
        return "\n".join(lines)
    text = format_findings(report.findings)
    if report.suppressed:
        text += (
            f"\n（style={report.style}，"
            f"已抑制 {len(report.suppressed)} 条节奏建议：{_rule_breakdown(report.suppressed)}）"
        )
    return text
