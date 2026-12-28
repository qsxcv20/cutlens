"""消耗账单 v2：把账算在「同一批素材、同一个意图」上，并且只把估算标成估算。

口径（2026-12-24 团队研究后改，取代旧的固定 30min 参考线）：
- 分母 = 同素材基线 B(S) = Σ源时长(秒) × 1fps × 800 token/帧（"正常把一堆视频抽帧喂给 AI"）；
  另给「原生视频直喂」参考线（按公开口径 ~290 token/秒估算，未标定）。
- 分子 = 内容账估算：视觉（读图/拼图）+ 场记文本 + ASR 估算，三项分开列。
- 这是**估算上界**，不是实测账单：每轮工具往返/历史上下文重发（会话账）、系统提示、导演输出、
  失败重试都未计；验收成绩只认实测台账（R_meas）。
- 假设单价（800/帧、0.6/字、32/音频秒、290/视频秒）均未标定，已写进返回值 assumptions 供复核。
"""

from __future__ import annotations

import json
from typing import Any

from cutlens.index import FrameIndex
from cutlens.notes import get_chapter_notes, get_notes
from cutlens.reads import read_meter
from cutlens.shots import build_shot_table
from cutlens.workspace import Workspace

VISION_TOKEN_PER_FRAME = 800  # 单张代表帧的视觉读取成本（保守估算，只用于可比性）
SHEET_TOKEN = 800  # 一张拼图 ≈ 一张图的读取成本（未标定：按像素计费可能更贵）
SHEET_COVER_FRAMES = 6  # 拼图格数读不到时的兜底上限
TEXT_TOKEN_PER_CHAR = 0.6  # 中文约 0.5–1 token/字（估算，未标定；旧值 1/3 偏低）
ASR_TOKEN_PER_AUDIO_SEC = 32  # 音频输入 token/秒（公开口径估算，未标定）
NATIVE_VIDEO_TOKEN_PER_SEC = 290  # 原生视频直喂 ~1fps×258 + 音频 32（公开口径估算，未标定）
DENSE_FPS = 1.0  # "别人"的密集看帧节奏

ASSUMPTIONS: dict[str, Any] = {
    "vision_token_per_frame": VISION_TOKEN_PER_FRAME,
    "sheet_token_per_image": SHEET_TOKEN,
    "text_token_per_char": TEXT_TOKEN_PER_CHAR,
    "asr_token_per_audio_sec": ASR_TOKEN_PER_AUDIO_SEC,
    "native_video_token_per_sec": NATIVE_VIDEO_TOKEN_PER_SEC,
    "dense_fps": DENSE_FPS,
    "calibrated": False,
    "sheet_pricing": "双口径：按张=800/张（偏乐观）；按像素=拼图像素/该视频单帧像素×800",
    "note": "全部为估算假设（未用实测账单标定）；拼图分辨率可见 audit 字段，真实视觉计费待 usage 实测",
}


def dense_baseline_tokens(minutes: float = 30.0, fps: float = DENSE_FPS) -> int:
    """旧「半小时参考线」公式（=分钟×60×fps×单价）——保留作可复算参照，不再用作验收分母。"""
    return int(minutes * 60 * fps * VISION_TOKEN_PER_FRAME)


def same_footage_baseline_tokens(duration_sec: float, fps: float = DENSE_FPS) -> int:
    """同素材基线 B(S) = 源时长(秒) × fps × 单价。"""
    return round(max(0.0, duration_sec) * fps * VISION_TOKEN_PER_FRAME)


def native_video_baseline_tokens(duration_sec: float) -> int:
    """原生视频直喂参考线（按公开口径估算，未标定）。"""
    return round(max(0.0, duration_sec) * NATIVE_VIDEO_TOKEN_PER_SEC)


def workspace_bill(ws: Workspace) -> dict[str, Any]:
    index = FrameIndex(ws)
    videos = index.list_videos()
    total_frames = 0
    shots = 0
    note_chars = 0
    audio_chars = 0
    vision_frames = 0
    duration_sec = 0.0
    shots_by_video: dict[str, int] = {}
    for v in videos:
        vid = str(v["id"])
        total_frames += int(v["frame_count"])
        duration_sec += float(v["duration"] or 0.0)
        try:
            table = build_shot_table(ws, vid)
        except (KeyError, FileNotFoundError, ValueError, OSError):
            continue
        shots += len(table["shots"])
        shots_by_video[vid] = len(table["shots"])
        vision_frames += len(table["shots"])  # 每镜 1 张代表帧（读图上限）
        for nt in get_notes(ws, vid):
            note_chars += len(nt.text) + len(nt.audio)
            audio_chars += len(nt.audio)
        for cn in get_chapter_notes(ws, vid):
            note_chars += len(cn.text)

    # 拼图账目：按视频分别计；同一视频多张拼图逐张计费，格数封顶该视频镜头数
    sheets = 0
    sheets_by_video: dict[str, list[dict[str, Any]]] = {}
    sheets_dir = ws.root / "sheets"
    if sheets_dir.is_dir():
        for f in sorted(sheets_dir.glob("*.jpg")):
            stem = f.stem
            if "_" not in stem:
                continue
            vid_s, cells_s = stem.rsplit("_", 1)
            if "_ch" in vid_s:
                vid_s = vid_s.split("_ch", 1)[0]
            try:
                cells = int(cells_s)
            except ValueError:
                cells = SHEET_COVER_FRAMES
            pixels = 0
            man = f.with_suffix(".json")
            if man.is_file():
                try:
                    m = json.loads(man.read_text(encoding="utf-8"))
                    if isinstance(m, dict):
                        cells = int(m.get("cells") or cells)
                        pixels = int(m.get("width") or 0) * int(m.get("height") or 0)
                except (OSError, ValueError):
                    pixels = 0
            if pixels <= 0:
                from cutlens.sheet import LAYOUTS

                if cells in LAYOUTS:
                    cw, ch = LAYOUTS[cells][2]
                    pixels = int(cw) * int(ch)
            sheets += 1
            sheets_by_video.setdefault(vid_s, []).append(
                {"cells": cells, "pixels": pixels, "path": str(f)}
            )

    frame_px_by_video: dict[str, int] = {}
    for v in videos:
        w = int(v.get("width") or 0)
        h = int(v.get("height") or 0)
        if w > 0 and h > 0:
            fh = max(2, round(480.0 * h / w / 2.0) * 2)
            frame_px_by_video[str(v["id"])] = 480 * fh
        else:
            frame_px_by_video[str(v["id"])] = 480 * 270

    vision_tokens = 0
    vision_tokens_pixel = 0
    sheet_pixels_total = 0
    sheet_cells_total = 0
    for vid_s, entries in sheets_by_video.items():
        for e in entries:
            sheet_pixels_total += int(e["pixels"])
            sheet_cells_total += int(e["cells"])
    for vid_s, s in shots_by_video.items():
        entries = sheets_by_video.get(vid_s, [])
        if entries:
            cover = min(sum(int(e["cells"]) for e in entries), s)
            vision_tokens += len(entries) * SHEET_TOKEN + max(0, s - cover) * (
                VISION_TOKEN_PER_FRAME
            )
            frame_px = frame_px_by_video.get(vid_s) or (480 * 270)
            sheet_cost = 0.0
            for e in entries:
                px = int(e["pixels"])
                cost = (px / frame_px * VISION_TOKEN_PER_FRAME) if px > 0 else SHEET_TOKEN
                sheet_cost += cost
            vision_tokens_pixel += round(sheet_cost) + max(0, s - cover) * (
                VISION_TOKEN_PER_FRAME
            )
        else:
            vision_tokens += s * VISION_TOKEN_PER_FRAME
            vision_tokens_pixel += s * VISION_TOKEN_PER_FRAME

    text_tokens = round(note_chars * TEXT_TOKEN_PER_CHAR)
    # ASR 上限估算：按整段素材都有语音估（不是"已转写"的实测；输出按已固化语音字数估）
    asr_input = round(duration_sec * ASR_TOKEN_PER_AUDIO_SEC)
    asr_output = round(audio_chars * TEXT_TOKEN_PER_CHAR)
    asr_tokens = asr_input + asr_output
    total = vision_tokens + text_tokens + asr_tokens
    total_pixel = vision_tokens_pixel + text_tokens + asr_tokens

    baseline = same_footage_baseline_tokens(duration_sec)
    native_baseline = native_video_baseline_tokens(duration_sec)
    duration_min = duration_sec / 60.0

    # 2h 投影：按实测镜头密度与当前单价；分母用同素材 2h 基线（不再拿 2h 比 30min）
    rate = shots / duration_min if duration_min > 0 else 0.0
    proj_shots = rate * 120.0
    unit = (
        vision_tokens / vision_frames
        if vision_frames
        else float(VISION_TOKEN_PER_FRAME)
    )
    proj_vision = int(proj_shots * unit)
    text_per_shot = note_chars / shots if shots else 0.0
    proj_text = int(proj_shots * text_per_shot * TEXT_TOKEN_PER_CHAR)
    asr_per_min = asr_tokens / duration_min if duration_min > 0 else 0.0
    proj_asr = round(asr_per_min * 120.0)
    proj_total = proj_vision + proj_text + proj_asr
    baseline_2h = same_footage_baseline_tokens(7200.0)

    from cutlens.matte import matte_usage

    matte = matte_usage(ws)
    reads = read_meter(
        ws,
        available_sheets=sheets,
        available_single_frames=vision_frames,
    )
    hints: list[str] = []
    if not reads["measured"]:
        hints.append(
            f"读图计量：未记录 read.image（read-log 未记账，0 不代表真没读图）；"
            f"记账：{reads['read_log_command']}（本地 0 token）"
        )
    return {
        "estimate_scope": "content_only",
        "matte": matte,
        "measured": False,
        "reads": reads,
        "hints": hints,
        "videos": len(videos),
        "total_duration_sec": round(duration_sec, 2),
        "extracted_frames": total_frames,  # 本地指纹化，0 token
        "vision_frames_read": vision_frames,
        "sheets": sheets,
        "sheets_cells": sheet_cells_total,
        "sheets_pixels": sheet_pixels_total,
        "vision_tokens_est": vision_tokens,
        "vision_tokens_pixel_est": vision_tokens_pixel,
        "vision_accounting": {
            "image_basis_est": vision_tokens,
            "pixel_basis_est": vision_tokens_pixel,
            "sheet_pixels": sheet_pixels_total,
            "sheet_cells": sheet_cells_total,
            "sheet_pricing": "按张=800/张；按像素=拼图像素/该视频单帧像素×800",
            "capped_coverage": True,
            "calibrated": False,
            "note": "MiMo 视觉按张/分块/像素计费未标定：两口径并列，真实账以 usage 实测 R_meas 为准",
        },
        "notes_chars": note_chars,
        "audio_chars": audio_chars,
        "text_tokens_est": text_tokens,
        "asr_audio_seconds": round(duration_sec, 2),
        "asr_input_tokens_est": asr_input,
        "asr_output_tokens_est": asr_output,
        "asr_tokens_est": asr_tokens,
        "total_tokens_est": total,
        "total_tokens_pixel_est": total_pixel,
        "shots": shots,
        "shots_per_min": round(rate, 2),
        "same_footage_baseline_tokens": baseline,
        "ratio_same_footage_est": (
            round(total / baseline, 4) if baseline > 0 else None
        ),
        "ratio_same_footage_pixel_est": (
            round(total_pixel / baseline, 4) if baseline > 0 else None
        ),
        "native_video_baseline_tokens": native_baseline,
        "ratio_native_video_est": (
            round(total / native_baseline, 4) if native_baseline > 0 else None
        ),
        "ratio_native_video_pixel_est": (
            round(total_pixel / native_baseline, 4) if native_baseline > 0 else None
        ),
        "projection_2h_tokens": proj_total,
        "baseline_2h_tokens": baseline_2h,
        "ratio_2h_projection_vs_baseline": (
            round(proj_total / baseline_2h, 4) if baseline_2h > 0 else None
        ),
        "assumptions": dict(ASSUMPTIONS),
    }


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}×"


def _read_lines(bill: dict[str, Any]) -> list[str]:
    reads = bill.get("reads") or {}
    if reads.get("measured"):
        return [
            (
                f"读图：已记账 {int(reads.get('recorded') or 0)} 张"
                f"（拼图 {reads.get('sheet_reads', 0)} / 单帧 {reads.get('frame_reads', 0)} / "
                f"其他 {reads.get('other_reads', 0)}；去重 {reads.get('distinct_images', 0)}；"
                "自报账·非实测，read-log）"
            )
        ]
    cmd = reads.get("read_log_command") or (
        "cutlens read-log <拼图/单帧路径...> -w <ws>"
    )
    return [
        "读图：未记录（read-log 未记账，0 不代表真没读图；用 cutlens read-log 记账）",
        f"  命令示例：{cmd}（本地 0 token；记账后 scorecard/bill 才显示真实读图数）",
    ]


def format_bill(bill: dict[str, Any]) -> str:
    lines = ["# 消耗账单（内容账估算 · 不是实测账单）"]
    if not bill["videos"]:
        lines.append("（空工作区：还没有视频；先 cutlens prep <视频...> -w <ws>）")
        lines.extend(_read_lines(bill))
        return "\n".join(lines)
    lines.append(
        f"素材 {bill['videos']} 条 · 总长 {bill['total_duration_sec']:.1f}s · "
        f"抽帧 {bill['extracted_frames']} 张（本地指纹化，0 token）"
    )
    mu = bill.get("matte") or {}
    if mu.get("matte_runs"):
        lines.append(
            f"本地抠像 {mu.get('matte_runs', 0)} 次 · {mu.get('matte_seconds', 0):.1f}s · "
            f"{mu.get('matte_frames', 0)} 帧（模型 {mu.get('matte_model') or '-'} / "
            f"设备 {mu.get('matte_device') or '-'}；0 token，耗时计入本地耗时账，不入 token 账）"
        )
    else:
        lines.append("本地抠像 0 次（未生成蒙版；抠像本地 0 token，耗时只计入本地耗时账）")
    lines.append(
        f"读图 ≤{bill['vision_frames_read']} 帧 / 拼图 {bill['sheets']} 张："
        f"按张估 ≈ {bill['vision_tokens_est']:,} token（{SHEET_TOKEN}/张，偏乐观）｜"
        f"按像素估 ≈ {bill['vision_tokens_pixel_est']:,} token"
        f"（拼图 {bill['sheets_cells']} 格 / {bill['sheets_pixels'] / 1e6:.2f}MP，"
        "折算=拼图像素/单帧像素×800，未标定）"
    )
    lines.extend(_read_lines(bill))
    lines.append(
        f"场记文本 {bill['notes_chars']:,} 字 ≈ {bill['text_tokens_est']:,} 文本 token"
        f"（按 {TEXT_TOKEN_PER_CHAR:g}/字）"
    )
    lines.append(
        f"ASR 上限 ≈ {bill['asr_audio_seconds']:.1f}s：{bill['asr_input_tokens_est']:,} 输入 + "
        f"{bill['asr_output_tokens_est']:,} 输出 ≈ {bill['asr_tokens_est']:,} token"
        f"（按 {ASR_TOKEN_PER_AUDIO_SEC}/音频秒；按整段有语音估上限）"
    )
    lines.append(
        f"内容账合计 ≈ {bill['total_tokens_est']:,} token（按张口径）｜"
        f" ≈ {bill['total_tokens_pixel_est']:,} token（按像素口径）"
    )
    ratio = bill["ratio_same_footage_est"]
    ratio_px = bill.get("ratio_same_footage_pixel_est")
    verdict = (
        "达标（<1）"
        if ratio is not None and ratio < 1
        else ("超标" if ratio is not None else "—")
    )
    lines.append(
        f"同素材基线 B = {bill['total_duration_sec']:.1f}s × {DENSE_FPS:g}fps × "
        f"{VISION_TOKEN_PER_FRAME} = {bill['same_footage_baseline_tokens']:,} token → "
        f"R_est(按张) = {_pct(ratio)} · R_pixel_est(按像素) = {_pct(ratio_px)}"
        f"（目标 ≤0.25 · 硬底线 <1；按张口径{verdict}）"
    )
    lines.append(
        f"原生视频直喂参考 ≈ {bill['total_duration_sec']:.1f}s × {NATIVE_VIDEO_TOKEN_PER_SEC}/s = "
        f"{bill['native_video_baseline_tokens']:,} token → {_pct(bill['ratio_native_video_est'])}"
        f"（公开口径估算，未标定）"
    )
    lines.append(
        f"2h 投影（同镜头密度 {bill['shots_per_min']}/min）≈ {bill['projection_2h_tokens']:,} token → "
        f"对 2h 同素材基线 {bill['baseline_2h_tokens']:,} = "
        f"{_pct(bill['ratio_2h_projection_vs_baseline'])}"
    )
    lines.append(
        "未计（所以只是上界不是实账）：每轮工具往返/历史上下文重发（会话账）、系统提示与工具 schema、"
        "导演输出、失败重试；验收成绩只认实测台账 R_meas"
    )
    lines.append(
        f"单价假设（均未标定）：视觉 {VISION_TOKEN_PER_FRAME}/帧 · 文本 {TEXT_TOKEN_PER_CHAR:g}/字 · "
        f"ASR {ASR_TOKEN_PER_AUDIO_SEC}/音频秒 · 原生视频 {NATIVE_VIDEO_TOKEN_PER_SEC}/秒"
    )
    return "\n".join(lines)
