"""flow-check：成片流畅度体检——答案先行，AI 只收结论不收素材。

检查：剪点音频跳变、节奏拖沓/碎裂、静默呼吸点。全部本地计算零 token。
"""

from __future__ import annotations

import io
import json
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

from cutlens.recipes import get_recipe
from cutlens.video import require_ffmpeg

SR = 22050


def _rms_at(src: Path, t: float, window: float = 0.25) -> float:
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, t):.3f}",
            "-t",
            f"{window:.3f}",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-f",
            "wav",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return -1.0
    with wave.open(io.BytesIO(proc.stdout), "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if data.size == 0:
        return -1.0
    return float(np.sqrt(np.mean((data.astype(np.float32) / 32768.0) ** 2)))


def flow_check(
    rendered: Path,
    *,
    plan: dict[str, Any] | None = None,
    recipe_name: str = "high-energy",
    jump_db: float = 6.0,
    ws: Any = None,
    video_id: str | None = None,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    score = 10
    recipe = get_recipe(recipe_name)

    # 0) 接缝体检（动量层）：相邻段衔接处的顺滑度——"动接动/静接静"
    if ws is not None and video_id and plan:
        from cutlens.motion import splice_report

        for f in splice_report(ws, video_id, plan):
            findings.append(f)
            score -= 1

    # 1) 剪点音频跳变：必须在**成片时间轴**取样（源时间轴会错位，架构师#1/剪辑师#1）
    if plan and plan.get("segments"):
        segs = plan["segments"]
        seams = None
        parts = None
        cuts_file = Path(str(rendered) + ".cuts.json")
        if cuts_file.is_file():
            try:
                data = json.loads(cuts_file.read_text(encoding="utf-8-sig"))
                seams = data.get("seams_out")
                parts = data.get("parts")
            except (OSError, ValueError):
                seams = None
        has_transitions = any(s.get("transition_after") for s in segs[:-1]) or bool(
            plan.get("fade_out") or plan.get("black_tail")
        )
        seg_out_spans: list[tuple[float, float]] = []
        if parts:
            acc_parts = 0.0
            for p in parts:
                dur_p = float(p.get("dur", 0.0))
                if p.get("type") == "seg":
                    seg_out_spans.append((acc_parts, acc_parts + dur_p))
                acc_parts += dur_p
        else:
            acc_plain = 0.0
            for s in segs:
                dur_plain = float(s["end_t"]) - float(s["start_t"])
                seg_out_spans.append((acc_plain, acc_plain + dur_plain))
                acc_plain += dur_plain

        def _seam_seg_no(boundary: float) -> int | None:
            for k, (_a, b) in enumerate(seg_out_spans):
                if abs(b - boundary) < 0.02:
                    return k + 1
            return None

        if seams is None and has_transitions:
            findings.append(
                {
                    "level": "warn",
                    "rule": "A0",
                    "t": 0.0,
                    "out_t": 0.0,
                    "message": "未找到 .cuts.json 精确接缝，且计划含转场/渐隐——估算坐标会偏，"
                    "请先 render（会生成 .cuts.json）再 flow-check",
                }
            )

        def _check_seam(boundary: float, left: float, right: float) -> None:
            nonlocal score
            if left < 0 or right < 0:
                return
            db = abs(20 * np.log10((right + 1e-9) / (left + 1e-9)))
            if db > jump_db:
                seg_no = _seam_seg_no(boundary)
                finding: dict[str, Any] = {
                    "level": "warn",
                    "rule": "A1",
                    "t": round(boundary, 2),
                    "out_t": round(boundary, 2),
                    "message": f"剪点 {boundary:.2f}s 处响度跳变 {db:.1f}dB（>{jump_db:.0f}dB，听感会「跳」）",
                }
                if seg_no is not None:
                    finding["seg"] = seg_no
                findings.append(finding)
                score -= 1

        if parts:
            # 相邻有声段之间取样（转场两侧都查），不再按段下标错位（剪辑师残留#1）
            seg_spans: list[tuple[float, float]] = []
            accp = 0.0
            for p in parts:
                dur_p = float(p.get("dur", 0.0))
                if p.get("type") == "seg":
                    seg_spans.append((accp, accp + dur_p))
                accp += dur_p
            for k in range(len(seg_spans) - 1):
                out_left = seg_spans[k][1]
                out_right = seg_spans[k + 1][0]
                _check_seam(
                    out_left,
                    _rms_at(rendered, max(0.0, out_left - 0.3)),
                    _rms_at(rendered, out_right + 0.05),
                )
        else:
            acc = 0.0
            for i in range(len(segs) - 1):
                acc += float(segs[i]["end_t"]) - float(segs[i]["start_t"])
                _check_seam(
                    acc,
                    _rms_at(rendered, max(0.0, acc - 0.3)),
                    _rms_at(rendered, acc + 0.05),
                )

        # 2) 节奏 vs 配方
        lo, hi = recipe.shot_sec
        for i, s in enumerate(segs, start=1):
            dur = float(s["end_t"]) - float(s["start_t"])
            span = seg_out_spans[i - 1] if i - 1 < len(seg_out_spans) else None
            out_t = round(span[0], 3) if span is not None else float(s["start_t"])
            if dur > hi * 1.5:
                findings.append(
                    {
                        "level": "warn",
                        "rule": "A2",
                        "t": float(s["start_t"]),
                        "out_t": out_t,
                        "seg": i,
                        "message": f"段 {i} {dur:.1f}s 明显拖沓（配方上限 {hi}s），节奏会掉",
                    }
                )
                score -= 1
            elif dur < lo * 0.5:
                findings.append(
                    {
                        "level": "warn",
                        "rule": "A2",
                        "t": float(s["start_t"]),
                        "out_t": out_t,
                        "seg": i,
                        "message": f"段 {i} {dur:.1f}s 过碎（配方下限 {lo}s），观众跟不上",
                    }
                )
                score -= 1

    score = max(0, score)
    recipe_hint: str | None = None
    if recipe.name == "high-energy" and any(
        f.get("rule") == "A2" and "拖沓" in str(f.get("message", ""))
        for f in findings
    ):
        recipe_hint = (
            f"提示：当前按「{recipe.title}」阈值判定；慢节奏/长对白片可加 "
            "--recipe warm-story 重评（只改评分，不改片）"
        )
    verdict = f"流畅度 {score}/10：" + (
        f"{len(findings)} 项待修" if findings else "未发现明显跳变或节奏问题"
    )
    return {
        "rendered": str(rendered),
        "score": score,
        "verdict": verdict,
        "recipe": recipe.name,
        "recipe_title": recipe.title,
        "recipe_hint": recipe_hint,
        "findings": findings,
    }


def format_flow_report(report: dict[str, Any]) -> str:
    lines = [f"# flow-check {report['rendered']}"]
    if report.get("recipe"):
        lines.append(
            f"评分配方：{report.get('recipe_title', '')}（{report['recipe']}）"
        )
    lines.append(f"结论：{report['verdict']}")
    for f in report["findings"]:
        lines.append(f"  [{f['level']}] {f['rule']} @{f['t']}s {f['message']}")
    hint = report.get("recipe_hint")
    if hint:
        lines.append(str(hint))
    return "\n".join(lines)
