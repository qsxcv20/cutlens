"""flow-check：成片流畅度体检——答案先行，AI 只收结论不收素材。

检查：剪点音频跳变、节奏拖沓/碎裂、静默呼吸点。全部本地计算零 token。
"""

from __future__ import annotations

import io
import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

from cutlens.recipes import get_recipe
from cutlens.video import require_ffmpeg

SR = 22050
A1_SILENCE_RMS = 10 ** (-50.0 / 20.0)


def rms_at(src: Path, t: float, window: float = 0.25) -> float:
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


_rms_at = rms_at  # 旧私有名兼容别名；新调用方请用 rms_at 或 flow-check JSON seams


def _rms_db(rms: float) -> float | None:
    if rms < 0:
        return None
    if rms <= 1e-12:
        return -120.0
    return round(max(-120.0, 20.0 * math.log10(rms)), 2)


def flow_check(
    rendered: Path,
    *,
    plan: dict[str, Any] | None = None,
    recipe_name: str = "high-energy",
    jump_db: float = 6.0,
    ws: Any = None,
    video_id: str | None = None,
    style: str | None = None,
    suppress_a2_length: bool = False,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    seam_metrics: list[dict[str, Any]] = []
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
        def _plan_sec(key: str) -> float:
            raw = plan.get(key, 0) if isinstance(plan, dict) else 0
            if raw in (None, "") or isinstance(raw, bool):
                return 0.0
            try:
                val = float(raw)
            except (TypeError, ValueError):
                return 0.0
            return val if math.isfinite(val) and val > 0 else 0.0

        fade_in_sec = _plan_sec("fade_in")
        black_head_plan = _plan_sec("black_head")
        head_black_dur = 0.0
        if parts:
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if str(p.get("type", "")) == "black":
                    head_black_dur += float(p.get("dur", 0.0) or 0.0)
                else:
                    break
        else:
            head_black_dur = black_head_plan
        opening_end = head_black_dur + fade_in_sec
        # 片头 black_head/fade_in 是合法开场：淡入窗口 + 取样窗内不做剪点跳变判定
        opening_guard = (
            opening_end + 0.35 if (head_black_dur > 0 or fade_in_sec > 0) else 0.0
        )
        has_transitions = any(s.get("transition_after") for s in segs[:-1]) or bool(
            plan.get("fade_in")
            or plan.get("black_head")
            or plan.get("fade_out")
            or plan.get("black_tail")
        )
        has_overlap_parts = bool(parts) and any(
            isinstance(p, dict) and p.get("type") == "overlap" for p in parts
        )
        seg_out_spans: list[tuple[float, float]] = []
        if parts:
            acc_parts = 0.0
            for p in parts:
                if not isinstance(p, dict):
                    continue
                dur_p = float(p.get("dur", 0.0) or 0.0)
                if p.get("type") == "seg":
                    seg_out_spans.append((acc_parts, acc_parts + dur_p))
                acc_parts += dur_p
        else:
            acc_plain = head_black_dur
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
            seg_no = _seam_seg_no(boundary)
            jump = (
                None
                if left < 0 or right < 0
                else round(abs(20 * math.log10((right + 1e-9) / (left + 1e-9))), 2)
            )
            seam = {
                "t": round(boundary, 3),
                "seg": seg_no,
                "left_db": _rms_db(left),
                "right_db": _rms_db(right),
                "jump_db": jump,
            }
            seam_metrics.append(seam)
            if opening_guard > 0 and boundary < opening_guard - 1e-9:
                return
            if left < 0 or right < 0:
                return
            left_silent = left < A1_SILENCE_RMS
            right_silent = right < A1_SILENCE_RMS
            if left_silent and right_silent:
                return
            if left_silent or right_silent:
                direction = "静音→有声" if left_silent else "有声→静音"
                finding: dict[str, Any] = {
                    "level": "warn",
                    "rule": "A1",
                    "t": round(boundary, 2),
                    "out_t": round(boundary, 2),
                    "message": (
                        f"剪点 {boundary:.2f}s 处{direction}"
                        "（一侧近静音，听感会「跳」）"
                    ),
                    "direction": direction,
                    "silent_side": "left" if left_silent else "right",
                    "left_rms": round(left, 5),
                    "right_rms": round(right, 5),
                }
                if seg_no is not None:
                    finding["seg"] = seg_no
                findings.append(finding)
                score -= 1
                return
            db = abs(20 * np.log10((right + 1e-9) / (left + 1e-9)))
            if db > jump_db:
                finding = {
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
            # 相邻有声段之间取样（转场两侧都查），不再按段下标错位（剪辑师残留#1）；
            # 重叠转场（overlap part）两侧是交叉淡化，A1 不跨 overlap 直接比较，避免误报。
            seg_info: list[dict[str, Any]] = []
            accp = 0.0
            pending_overlap = False
            for p in parts:
                if not isinstance(p, dict):
                    continue
                dur_p = float(p.get("dur", 0.0) or 0.0)
                ptype = str(p.get("type", "seg"))
                if ptype == "seg":
                    seg_info.append(
                        {
                            "start": accp,
                            "end": accp + dur_p,
                            "after_overlap": pending_overlap,
                        }
                    )
                    pending_overlap = False
                elif ptype == "overlap":
                    pending_overlap = True
                accp += dur_p
            for k in range(len(seg_info) - 1):
                cur = seg_info[k]
                nxt = seg_info[k + 1]
                if nxt["after_overlap"]:
                    continue
                out_left = float(cur["end"])
                out_right = float(nxt["start"])
                if has_overlap_parts:
                    # 取样窗夹在各自主段内，避免窗尾扫进相邻重叠区/交叉淡化
                    left_start = max(float(cur["start"]), out_left - 0.3)
                    left_win = min(0.25, max(0.02, out_left - 0.05 - left_start))
                    right_start = out_right + 0.05
                    right_win = min(0.25, max(0.02, float(nxt["end"]) - right_start))
                    _check_seam(
                        out_left,
                        rms_at(rendered, left_start, window=left_win),
                        rms_at(rendered, right_start, window=right_win),
                    )
                else:
                    _check_seam(
                        out_left,
                        rms_at(rendered, max(0.0, out_left - 0.3)),
                        rms_at(rendered, out_right + 0.05),
                    )
        else:
            acc = head_black_dur
            for i in range(len(segs) - 1):
                acc += float(segs[i]["end_t"]) - float(segs[i]["start_t"])
                _check_seam(
                    acc,
                    rms_at(rendered, max(0.0, acc - 0.3)),
                    rms_at(rendered, acc + 0.05),
                )

        # 2) 节奏 vs 配方（含重叠时按成片 parts 的段内主区间算，不把重叠窗算进单段时长）
        if not suppress_a2_length:
            lo, hi = recipe.shot_sec
            for i, s in enumerate(segs, start=1):
                dur = float(s["end_t"]) - float(s["start_t"])
                span = seg_out_spans[i - 1] if i - 1 < len(seg_out_spans) else None
                out_t = round(span[0], 3) if span is not None else float(s["start_t"])
                if has_overlap_parts and span is not None:
                    dur = float(span[1]) - float(span[0])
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
            "--recipe warm-story，长镜头/完整过程保留可加 --recipe long-take "
            "重评（只改评分，不改片）"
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
        "style": style,
        "recipe_hint": recipe_hint,
        "seams": seam_metrics,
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
