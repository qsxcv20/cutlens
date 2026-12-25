"""只读记分卡：从工作区（videos/events/notes/shots）重建一张可复算的验收卡。

包含：token 估算（R_est，同素材基线）、实测台账状态（R_meas 未接入平台 usage）、
耗时（analyze/render 合计与事件跨度）、覆盖（镜头场记 / 章摘要）。
只读：不写事件、不改任何文件。
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from cutlens.budget import workspace_bill
from cutlens.index import FrameIndex
from cutlens.matte import matte_usage
from cutlens.notes import get_chapter_notes, get_notes
from cutlens.shots import build_shot_table
from cutlens.workspace import Workspace


def _parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def _timings(ws: Workspace) -> dict[str, Any]:
    conn = ws.connect()
    try:
        rows = conn.execute("SELECT ts, step FROM events ORDER BY id").fetchall()
    finally:
        conn.close()
    times: list[tuple[datetime, str]] = []
    for r in rows:
        try:
            times.append((_parse_ts(str(r["ts"])), str(r["step"])))
        except ValueError:
            continue

    analyze_runs: list[float] = []
    render_runs: list[float] = []
    probe_t: datetime | None = None
    render_t: datetime | None = None
    for t, step in times:
        if step == "probe":
            probe_t = t
        elif step == "index.done" and probe_t is not None:
            analyze_runs.append((t - probe_t).total_seconds())
            probe_t = None
        elif step == "render.start":
            render_t = t
        elif step == "render.done" and render_t is not None:
            render_runs.append((t - render_t).total_seconds())
            render_t = None
    span = (times[-1][0] - times[0][0]).total_seconds() if len(times) >= 2 else 0.0
    return {
        "events": len(times),
        "analyze_seconds": round(sum(analyze_runs), 2),
        "analyze_runs": len(analyze_runs),
        "render_seconds": round(sum(render_runs), 2),
        "render_runs": len(render_runs),
        "event_span_seconds": round(max(0.0, span), 2),
    }


def _coverage(ws: Workspace) -> dict[str, int]:
    index = FrameIndex(ws)
    shots_total = 0
    shots_noted = 0
    chapters_total = 0
    chapters_summarized = 0
    for v in index.list_videos():
        vid = str(v["id"])
        try:
            table = build_shot_table(ws, vid)
        except (KeyError, FileNotFoundError, ValueError, OSError):
            continue
        shot_count = len(table["shots"])
        shots_total += shot_count
        notes = get_notes(ws, vid)
        shots_noted += sum(
            1 for n in notes if n.text.strip() and 1 <= n.shot_index <= shot_count
        )
        chapter_count = len(table["chapters"])
        chapters_total += chapter_count
        chapters_summarized += sum(
            1
            for cn in get_chapter_notes(ws, vid)
            if cn.text.strip() and 1 <= cn.chapter_index <= chapter_count
        )
    return {
        "shots_total": shots_total,
        "shots_with_note": shots_noted,
        "chapters_total": chapters_total,
        "chapters_with_summary": chapters_summarized,
    }


def _read_meter(ws: Workspace, bill: dict[str, Any]) -> dict[str, Any]:
    conn = ws.connect()
    try:
        rows = conn.execute(
            "SELECT detail FROM events WHERE step = 'read.image' ORDER BY id"
        ).fetchall()
    finally:
        conn.close()
    counts = {"sheet": 0, "frame": 0, "other": 0}
    distinct: set[str] = set()
    for r in rows:
        try:
            detail = json.loads(r["detail"]) if r["detail"] else {}
        except ValueError:
            detail = {}
        if not isinstance(detail, dict):
            detail = {}
        kind = str(detail.get("kind") or "other")
        if kind not in counts:
            kind = "other"
        counts[kind] += 1
        path = str(detail.get("path") or "")
        if path:
            distinct.add(path)
    total = len(rows)
    return {
        "measured": total > 0,
        "images_read": total,
        "sheet_reads": counts["sheet"],
        "frame_reads": counts["frame"],
        "other_reads": counts["other"],
        "distinct_images": len(distinct),
        "available_sheets": int(bill.get("sheets") or 0),
        "available_single_frames": int(bill.get("vision_frames_read") or 0),
        "note": (
            "自报读图账（cutlens read-log 的 read.image 事件；非平台 usage 实测）"
            if total > 0
            else "尚未记录 read.image：读完图可批量 cutlens read-log <拼图/单帧路径...> -w <ws>"
        ),
    }


def scorecard(ws: Workspace) -> dict[str, Any]:
    bill = workspace_bill(ws)
    timing = dict(_timings(ws))
    matte = matte_usage(ws)
    timing.update(
        {
            "matte_seconds": matte["matte_seconds"],
            "matte_runs": matte["matte_runs"],
            "matte_frames": matte["matte_frames"],
            "matte_models": matte["matte_models"],
            "matte_model": matte["matte_model"],
            "matte_devices": matte["matte_devices"],
            "matte_device": matte["matte_device"],
        }
    )
    coverage = _coverage(ws)
    reads = _read_meter(ws, bill)
    hints: list[str] = []
    if bill["videos"] == 0:
        hints.append("工作区为空：先 cutlens prep <视频...> -w <ws>")
    if coverage["shots_with_note"] < coverage["shots_total"]:
        hints.append(
            f"镜头场记 {coverage['shots_with_note']}/{coverage['shots_total']}："
            "未写全的镜头 AI 只能读图（用 notes import 补）"
        )
    if coverage["chapters_with_summary"] < coverage["chapters_total"]:
        hints.append(
            f"章摘要 {coverage['chapters_with_summary']}/{coverage['chapters_total']}："
            "分层速览失效（先读章摘要再下钻的路线没跑起来）"
        )
    hints.append(
        f"视觉账双口径：按张估 {bill['vision_tokens_est']:,} token / "
        f"按像素估 {bill['vision_tokens_pixel_est']:,} token（未标定；"
        "R_est 成色取决于真实视觉计费）"
    )
    if not reads["measured"]:
        hints.append(
            "读图计量：尚未记录 read.image；读完图可批量 "
            "cutlens read-log <拼图/单帧路径...> -w <ws>（本地 0 token）"
        )
    hints.append("R_meas 未接入：当前只有估算上界 R_est；验收成绩只认实测台账")
    return {
        "schema_version": 1,
        "estimate_only": True,
        "workspace": str(ws.root.resolve()),
        "videos": bill["videos"],
        "total_duration_sec": bill["total_duration_sec"],
        "frames": bill["extracted_frames"],
        "shots": bill["shots"],
        "tokens": {
            "content_est": bill["total_tokens_est"],
            "vision_est": bill["vision_tokens_est"],
            "vision_pixel_est": bill["vision_tokens_pixel_est"],
            "content_pixel_est": bill["total_tokens_pixel_est"],
            "text_est": bill["text_tokens_est"],
            "asr_est": bill["asr_tokens_est"],
            "same_footage_baseline": bill["same_footage_baseline_tokens"],
            "R_est": bill["ratio_same_footage_est"],
            "R_pixel_est": bill["ratio_same_footage_pixel_est"],
            "native_video_baseline": bill["native_video_baseline_tokens"],
            "R_native_est": bill["ratio_native_video_est"],
            "R_native_pixel_est": bill["ratio_native_video_pixel_est"],
            "R_meas": None,
            "R_meas_status": "未接入：需要平台 usage 实测台账（scorecard 读不到）",
        },
        "timing": timing,
        "matte": matte,
        "coverage": coverage,
        "reads": reads,
        "hints": hints,
    }


def format_scorecard(card: dict[str, Any]) -> str:
    tk = card["tokens"]
    tm = card["timing"]
    cv = card["coverage"]
    r_est = tk["R_est"]
    r_txt = "—" if r_est is None else f"{r_est:.3f}×"
    r_px = tk["R_pixel_est"]
    r_px_txt = "—" if r_px is None else f"{r_px:.3f}×"
    reads = card["reads"]
    if reads["measured"]:
        reads_txt = (
            f"已读 {reads['images_read']} 张（拼图 {reads['sheet_reads']} / "
            f"单帧 {reads['frame_reads']} / 其他 {reads['other_reads']}；"
            f"去重 {reads['distinct_images']}；自报账·非实测）· 可用拼图 "
            f"{reads['available_sheets']} 张 / 单帧候选 {reads['available_single_frames']}"
        )
    else:
        reads_txt = (
            f"未记录 read.image（可用 cutlens read-log 批量记账）· "
            f"可用拼图 {reads['available_sheets']} 张 / "
            f"单帧候选 {reads['available_single_frames']}"
        )
    lines = [
        "# cutlens 记分卡（只读 · 从工作区重建）",
        (
            f"素材 {card['videos']} 条 · 总长 {card['total_duration_sec']:.1f}s · "
            f"抽帧 {card['frames']} · 镜头 {card['shots']}"
        ),
        (
            f"token 估算：按张口径 ≈ {tk['content_est']:,} token"
            f"（视觉 {tk['vision_est']:,} + 文本 {tk['text_est']:,} + ASR {tk['asr_est']:,}）｜"
            f"按像素口径 ≈ {tk['content_pixel_est']:,} token（视觉 {tk['vision_pixel_est']:,}）"
        ),
        (
            f"同素材基线 {tk['same_footage_baseline']:,} token → R_est = {r_txt}"
            f" · R_pixel_est = {r_px_txt}"
            "（目标 ≤0.25 · 硬底线 <1；两口径均未标定）"
        ),
        f"实测台账：R_meas 未接入（{tk['R_meas_status']}）",
        f"读图计量：{reads_txt}",
        (
            f"耗时：analyze 合计 {tm['analyze_seconds']:.1f}s（{tm['analyze_runs']} 次）· "
            f"render 合计 {tm['render_seconds']:.1f}s（{tm['render_runs']} 次）· "
            f"事件跨度 {tm['event_span_seconds']:.1f}s（含导演/等人/返工）"
        ),
        (
            f"抠像：{tm.get('matte_runs', 0)} 次 · {tm.get('matte_seconds', 0.0):.1f}s · "
            f"{tm.get('matte_frames', 0)} 帧（模型 {tm.get('matte_model') or '-'} / "
            f"设备 {tm.get('matte_device') or '-'}；本地 0 token，耗时计入耗时账）"
        ),
        (
            f"覆盖：镜头场记 {cv['shots_with_note']}/{cv['shots_total']} · "
            f"章摘要 {cv['chapters_with_summary']}/{cv['chapters_total']}"
        ),
        "提示：",
    ]
    for h in card["hints"]:
        lines.append(f"  - {h}")
    return "\n".join(lines)
