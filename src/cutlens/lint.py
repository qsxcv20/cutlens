"""lint 镜头规范：对剪辑计划做机器校验，保证"不出错"的底线。

规则来自剪辑师规范的可机检子集：
- 段时长落在配方区间内（节奏）
- 开场钩子够短
- 信息变化间隔不过长（不拖）
- 转场只用配方允许的手法/素材 id
- 渐隐黑只用于收尾（章节呼吸）
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cutlens.recipes import Recipe

FADE_ALIASES = {"fade_black", "fade_to_black", "fade", "渐隐黑", "渐隐", "黑屏收尾"}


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


def lint_plan(
    plan: dict[str, Any], recipe: Recipe, *, plan_path: Path | None = None
) -> list[Finding]:
    findings: list[Finding] = []
    segs = plan.get("segments") or []
    if not segs:
        findings.append(Finding("error", "E00", "计划没有 segments"))
        return findings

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
        if s.get("transition_after") in FADE_ALIASES:
            findings.append(
                Finding("error", "R5", f"段 {i} 用了渐隐黑类转场，只允许在片尾", i)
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


def format_findings(findings: list[Finding]) -> str:
    if not findings:
        return "lint 通过：计划符合配方规范。"
    lines = [f"lint 发现 {len(findings)} 项："]
    for f in findings:
        seg = f"（段 {f.segment}）" if f.segment else ""
        lines.append(f"  [{f.level}] {f.rule}{seg} {f.message}")
    return "\n".join(lines)
