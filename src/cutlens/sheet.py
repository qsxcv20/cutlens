"""拼图故事板：多帧拼进一张图，AI 一眼看一段（细看层的高效压缩）。

一张拼图 ≈ 1 张图的读取动作，抵 4~16 帧逐帧看的工具往返；
章级故事板（make_storyboard）默认 4–12 格、单格 ≥300px、烧时间码，
按快切点分段取帧（burst 合并 + 清晰度选帧 + 邻格近似去重），带清单缓存。
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cutlens.index import FrameIndex, FrameRef
from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace

LAYOUTS = {
    4: (2, 2, (1080, 1920)),  # 竖版细看：每格 540×960
    8: (4, 2, (1920, 1080)),  # 横版快看
    16: (4, 4, (1920, 1920)),  # 章节级全览
}

STORYBOARD_SCHEMA_VERSION = 2
STORYBOARD_MAX_CELLS = 16
STORYBOARD_LABEL_H = 30
STORYBOARD_LABEL_FONT = 18
STORYBOARD_INDEX_TOL = 0.12  # 已索引帧与目标时间差在此内才直接复用，否则现抽真帧
STORYBOARD_BURST_GAP = 0.25  # 间隔小于此的快切点视为同一 burst，规划时合并
STORYBOARD_SHARP_GOOD = 125.0  # 格内容（360×640 基准）锐度达标线，低于则多探几帧
STORYBOARD_SHARP_BASE_AREA = 360 * 640
STORYBOARD_ADJ_DIFF_MIN = 24.0  # 跨相邻快切段两格过像（0–255 均值差）→ 尝试换帧/裁格
STORYBOARD_SIG_SIZE = 48
LANDSCAPE_CELL = (480, 270)
PORTRAIT_CELL = (360, 640)
FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_RANGE_RE = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)?\s*[-:~]\s*(-?\d+(?:\.\d+)?)?\s*$"
)


def _load_font(size: int = 16) -> Any:
    for cand in FONT_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                continue
    return ImageFont.load_default()


def make_sheet(
    ws: Workspace,
    video_id: str,
    *,
    start_t: float | None = None,
    end_t: float | None = None,
    cells: int = 4,
    out_path: Path | None = None,
) -> Path:
    if cells not in LAYOUTS:
        raise ValueError(f"cells 只能是 {sorted(LAYOUTS)}")
    cols, rows, canvas_size = LAYOUTS[cells]
    index = FrameIndex(ws)
    frames = [
        f
        for f in index.frames(video_id)
        if (start_t is None or f.t >= start_t - 1e-6)
        and (end_t is None or f.t <= end_t + 1e-6)
    ]
    if not frames:
        raise ValueError("该时间范围内没有帧")

    # 均匀取 cells 张（保留顺序）
    if len(frames) > cells:
        step = (len(frames) - 1) / (cells - 1)
        picked = [frames[round(i * step)] for i in range(cells)]
    else:
        picked = frames

    cw, ch = canvas_size[0] // cols, canvas_size[1] // rows
    canvas = Image.new("RGB", canvas_size, (10, 10, 14))
    draw = ImageDraw.Draw(canvas)
    for i, fr in enumerate(picked):
        # 行优先排布
        r, c = divmod(i, cols)
        x, y = c * cw, r * ch
        with Image.open(fr.path) as im:
            im = im.convert("RGB")
            # 等比缩放 + 居中留边
            scale = min(cw / im.width, (ch - 28) / im.height)
            nw, nh = int(im.width * scale), int(im.height * scale)
            thumb = im.resize((nw, nh), Image.Resampling.BILINEAR)
            canvas.paste(thumb, (x + (cw - nw) // 2, y + (ch - 28 - nh) // 2))
        label = f"#{i + 1}  t={fr.t:.2f}s"
        draw.text((x + 8, y + ch - 24), label, fill=(240, 240, 240))

    out = out_path or (ws.root / "sheets" / f"{video_id}_{cells}.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=88)
    return out


def parse_range_spec(spec: str) -> tuple[float | None, float | None]:
    """解析 --range：START-END，分隔符可用 - : ~，首尾可省略（如 '10-' 或 '-20'）。"""
    m = _RANGE_RE.match(spec or "")
    if not m or (m.group(1) is None and m.group(2) is None):
        raise ValueError(
            f"--range 格式无效：{spec!r}（应为 START-END，如 0-54、10:20、5~15）"
        )
    start = float(m.group(1)) if m.group(1) is not None else None
    end = float(m.group(2)) if m.group(2) is not None else None
    return start, end


def _plan_range_times(
    start_t: float, end_t: float, fps: float, cells: int
) -> tuple[list[float], float, bool]:
    """返回 (采样时间列表, 实际 fps, 是否自动降采样)。

    请求采样数 = floor(span*fps)+1（含起点）；超过 cells 时自动均匀降为 cells 格，
    有效 fps=(cells-1)/span（首尾都取到），避免长段一张图塞几十格糊成白花图。
    """
    span = end_t - start_t
    requested_count = math.floor(span * fps + 1e-9) + 1
    if requested_count <= cells:
        n = max(1, requested_count)
        times = [min(end_t, start_t + i / fps) for i in range(n)]
        return times, fps, False
    if cells <= 1:
        return [start_t + span / 2.0], fps, True
    eff = (cells - 1) / span
    times = [start_t + span * i / (cells - 1) for i in range(cells)]
    return times, eff, True


def make_range_sheet(
    ws: Workspace,
    video_id: str,
    *,
    start_t: float | None = None,
    end_t: float | None = None,
    fps: float | None = None,
    cells: int | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """自定义 fps / 源时间范围的联系表（新路径，不影响 make_sheet 的旧默认）。

    - 默认 4×4=16 格、格宽 ≥240px（横 480×270 / 竖 270×480）、烧源时间码、同名 .json 清单；
    - 长段请求帧数 > cells 时自动降 fps（auto_downsampled=true，保留 requested_fps）；
    - 越界/非法 fps/cells/range 一律报可行动的错，不静默截断。
    """
    index = FrameIndex(ws)
    video = index.get_video(video_id)
    if video is None:
        raise KeyError(f"视频未入索引：{video_id}（先运行 cutlens analyze）")
    duration = float(video.get("duration") or 0.0)
    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    if duration <= 0:
        raise ValueError("视频时长无效，无法生成联系表")
    if fps is None:
        fps = 1.0
    if not (0 < fps <= 120):
        raise ValueError(f"--fps 需在 (0, 120] 之间（收到 {fps:g}）")
    if cells is None:
        cells = 16
    if not (1 <= cells <= 36):
        raise ValueError(f"--cells 联系表模式支持 1–36（收到 {cells}）")
    if start_t is None:
        start_t = 0.0
    if end_t is None:
        end_t = duration
    if start_t < 0 or start_t >= duration:
        raise ValueError(
            f"--range 起点 {start_t:g}s 越界（视频范围 0–{duration:.2f}s）"
        )
    if end_t <= start_t:
        raise ValueError(
            f"--range 终点 {end_t:g}s 必须大于起点 {start_t:g}s"
        )
    if end_t > duration + 0.05:
        raise ValueError(
            f"--range 终点 {end_t:g}s 超出视频时长 {duration:.2f}s（可用范围 0–{duration:.2f}s）"
        )
    end_t = min(end_t, duration)
    times, eff_fps, auto_down = _plan_range_times(start_t, end_t, fps, cells)
    n = len(times)

    cols = 1 if n == 1 else (2 if n in (2, 4) else (3 if n == 3 else 4))
    rows = math.ceil(n / cols)
    portrait = height > width
    cell_w, cell_h = (270, 480) if portrait else (480, 270)
    label_h = STORYBOARD_LABEL_H
    font = _load_font(STORYBOARD_LABEL_FONT)
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h)), (10, 10, 14))
    draw = ImageDraw.Draw(canvas)

    frames_dir = index.frames(video_id)
    idx_times = np.asarray([f.t for f in frames_dir], dtype=np.float64)
    src = Path(str(video["path"]))
    out = out_path or (
        ws.root / "sheets" / f"{video_id}_rng_{start_t:g}-{end_t:g}s_{n}c.jpg"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    man_path = out.with_suffix(".json")
    cell_meta: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cutlens_range_sheet_") as td:
        for i, t_target in enumerate(times):
            frame_path: Path | None = None
            actual_t = float(t_target)
            source = "grab"
            if idx_times.size:
                k = int(np.argmin(np.abs(idx_times - float(t_target))))
                if abs(float(idx_times[k]) - float(t_target)) <= STORYBOARD_INDEX_TOL:
                    frame_path = frames_dir[k].path
                    actual_t = float(frames_dir[k].t)
                    source = "index"
            if frame_path is None:
                base = max(0.0, min(float(t_target), duration - 0.06))
                dest = Path(td) / f"cell_{i:02d}.jpg"
                grabbed = False
                grab_t = base
                # 末尾 -ss 可能落在最后一帧之后（输出为空）：逐步往前退一点重试
                for back in (0.0, 0.25, 0.6, 1.2):
                    grab_t = max(0.0, base - back)
                    if _grab_frame(src, grab_t, dest):
                        grabbed = True
                        break
                if not grabbed and _grab_frame(src, 0.0, dest):
                    grabbed = True
                    grab_t = 0.0
                if not grabbed:
                    raise RuntimeError(f"联系表取帧失败：t={float(t_target):.2f}s")
                frame_path = dest
                actual_t = grab_t
            r, c = divmod(i, cols)
            x = c * cell_w
            y = r * (cell_h + label_h)
            draw.rectangle(
                [x, y, x + cell_w - 1, y + cell_h - 1], fill=(18, 18, 24)
            )
            with Image.open(frame_path) as im:
                rgb = im.convert("RGB")
                thumb = _fit_image(rgb, cell_w, cell_h)
                canvas.paste(
                    thumb,
                    (x + (cell_w - thumb.width) // 2, y + (cell_h - thumb.height) // 2),
                )
            label = f"#{i + 1} t={actual_t:.2f}s"
            draw.text((x + 8, y + cell_h + 5), label, font=font, fill=(235, 235, 240))
            cell_meta.append(
                {
                    "cell": i + 1,
                    "t": round(float(t_target), 3),
                    "frame_t": round(actual_t, 3),
                    "source": source,
                }
            )
    canvas.save(out, quality=88)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "video_id": video_id,
        "sheet": str(out.resolve()),
        "manifest": str(man_path.resolve()),
        "range": {"start": round(start_t, 3), "end": round(end_t, 3)},
        "requested_fps": round(fps, 3),
        "effective_fps": round(eff_fps, 3),
        "auto_downsampled": auto_down,
        "cells": n,
        "cols": cols,
        "rows": rows,
        "cell": [cell_w, cell_h],
        "label_height": label_h,
        "frames": cell_meta,
        "saved_reads": max(0, n - 1),
        "saved_reads_estimated": True,
    }
    man_path.write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def merge_scene_bursts(
    cuts: Sequence[float], *, min_gap: float = STORYBOARD_BURST_GAP
) -> list[float]:
    """把 0.25s 内的密集快切合并成一个 burst 代表点（取 burst 末端）。"""
    merged: list[float] = []
    for c in sorted(round(float(x), 3) for x in cuts):
        if merged and c - merged[-1] < min_gap:
            merged[-1] = c
        else:
            merged.append(c)
    return merged


def default_storyboard_cells(
    start_t: float, end_t: float, scene_cuts: Sequence[float] = ()
) -> int:
    """章长决定基础格数（4~12）；章内快切段更多时升到切段数（上限 12）。"""
    dur = max(0.0, float(end_t) - float(start_t))
    if dur <= 1.2:
        base = 2
    elif dur <= 4:
        base = 4
    elif dur <= 8:
        base = 6
    elif dur <= 16:
        base = 8
    else:
        base = 12
    inner = merge_scene_bursts(
        [float(c) for c in scene_cuts if start_t + 0.05 < float(c) < end_t - 0.05]
    )
    n_seg = 1 + len(inner)
    if base < n_seg < STORYBOARD_MAX_CELLS:
        return n_seg
    return base


def plan_storyboard_slots(
    start_t: float,
    end_t: float,
    scene_cuts: Sequence[float] = (),
    cells: int | None = None,
) -> list[tuple[float, float, float, int]]:
    """返回每格的 (基准时间, 可调下界, 可调上界, 段号)。

    密集快切先合并成 burst；每段至少 1 格，多出的格给「格间距最大」的段。
    """
    start_t = float(start_t)
    end_t = float(end_t)
    if end_t <= start_t:
        return []
    inner = merge_scene_bursts(
        [float(c) for c in scene_cuts if start_t + 0.05 < float(c) < end_t - 0.05]
    )
    bounds = [start_t, *inner, end_t]
    intervals = [
        (bounds[i], bounds[i + 1])
        for i in range(len(bounds) - 1)
        if bounds[i + 1] - bounds[i] > 1e-6
    ]
    if not intervals:
        intervals = [(start_t, end_t)]
    if cells is None or cells <= 0:
        n = default_storyboard_cells(start_t, end_t, inner)
    else:
        n = int(cells)
    n = max(1, min(n, STORYBOARD_MAX_CELLS))
    m = len(intervals)
    slots: list[tuple[float, float, float, int]] = []

    if m >= n:
        if n == 1:
            best_i = max(range(m), key=lambda i: intervals[i][1] - intervals[i][0])
            idxs = [best_i]
        else:
            idxs = [round(i * (m - 1) / (n - 1)) for i in range(n)]
        for iv in idxs:
            a, b = intervals[iv]
            mid = round(min(max((a + b) / 2, start_t), max(start_t, end_t - 0.01)), 3)
            slots.append((mid, a, b, iv))
        return slots

    counts = [1] * m
    remaining = n - m
    while remaining > 0:
        best_i = max(
            range(m),
            key=lambda i: (intervals[i][1] - intervals[i][0]) / counts[i],
        )
        counts[best_i] += 1
        remaining -= 1
    for iv, ((a, b), k) in enumerate(zip(intervals, counts, strict=True)):
        span = b - a
        for j in range(k):
            lo = a + j * span / k
            hi = a + (j + 1) * span / k
            mid = min(max((lo + hi) / 2, start_t), max(start_t, end_t - 0.01))
            slots.append((round(mid, 3), lo, hi, iv))
    return slots


def plan_storyboard_times(
    start_t: float,
    end_t: float,
    scene_cuts: Sequence[float] = (),
    cells: int | None = None,
) -> list[float]:
    times: list[float] = []
    for mid, _lo, _hi, _iv in plan_storyboard_slots(start_t, end_t, scene_cuts, cells):
        t = round(float(mid), 3)
        if not times or t != times[-1]:
            times.append(t)
    return times


def _grab_frame(src: Path, t: float, dest: Path) -> bool:
    try:
        ffmpeg, _ = require_ffmpeg()
    except RuntimeError:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, t):.3f}",
            "-i",
            str(src),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(dest),
        ],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0 and dest.is_file() and dest.stat().st_size > 100


def _fit_image(rgb: Image.Image, cell_w: int, cell_h: int) -> Image.Image:
    scale = min(cell_w / rgb.width, cell_h / rgb.height)
    nw = max(1, int(rgb.width * scale))
    nh = max(1, int(rgb.height * scale))
    return rgb.resize((nw, nh), Image.Resampling.BILINEAR)


def _frame_quality(
    resized: Image.Image, cell_w: int, cell_h: int
) -> tuple[float, np.ndarray]:
    """返回（格内容锐度＝拉普拉斯方差，48×48 灰度指纹）。"""
    gray = resized.convert("L").resize(
        (max(8, cell_w), max(8, cell_h)), Image.Resampling.BILINEAR
    )
    g = np.asarray(gray, dtype=np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        sharp = 0.0
    else:
        lap = (
            -4 * g[1:-1, 1:-1]
            + g[:-2, 1:-1]
            + g[2:, 1:-1]
            + g[1:-1, :-2]
            + g[1:-1, 2:]
        )
        sharp = float(lap.var())
    # 指纹仍在原比例内容上取，避免留边影响近似度
    sig = np.asarray(
        resized.convert("L").resize(
            (STORYBOARD_SIG_SIZE, STORYBOARD_SIG_SIZE), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    return sharp, sig


def _sig_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def _candidate_times(lo: float, hi: float) -> list[float]:
    span = max(0.0, hi - lo)
    if span < 0.16:
        t = round(lo + span / 2, 3)
        return [t]
    out: list[float] = []
    for frac in (0.5, 0.25, 0.75, 0.12, 0.88):
        t = round(lo + span * frac, 3)
        t = min(max(t, lo), hi)
        if all(abs(t - x) >= 0.02 for x in out):
            out.append(t)
    return out


def _storyboard_grid(n: int, pose: str) -> tuple[int, int]:
    """按格数挑网格：先消灭空洞，再让画布长宽比接近可读目标。"""
    if n <= 1:
        return (1, 1)
    cell_w, cell_h = PORTRAIT_CELL if pose == "portrait" else LANDSCAPE_CELL
    label_h = STORYBOARD_LABEL_H
    target = 1.0 if pose == "portrait" else 1.6
    best: tuple[float, int, int] | None = None
    for cols in range(2, 7):
        if cols > n:
            continue
        rows = math.ceil(n / cols)
        holes = cols * rows - n
        aspect = (cols * cell_w) / (rows * (cell_h + label_h))
        score = holes * 100.0 + abs(math.log(aspect / target))
        key = (round(score, 6), -cols)
        if best is None or key < (round(best[0], 6), -best[1]):
            best = (score, cols, rows)
    if best is None:
        return (n, 1)
    return (best[1], best[2])


def _draw_center_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: Any,
    fill: tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text(
        (cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), text, font=font, fill=fill
    )


def _draw_end_card(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    cell_w: int,
    cell_h: int,
    end_t: float,
    title_font: Any,
    small_font: Any,
) -> None:
    """空隙占位：暗色「章尾 END」卡（绝不留下无标注的纯黑洞）。"""
    box = (x + 8, y + 8, x + cell_w - 8, y + cell_h - 8)
    draw.rounded_rectangle(box, radius=18, fill=(24, 26, 34), outline=(72, 74, 88), width=2)
    cx = x + cell_w / 2
    cy = y + cell_h / 2
    _draw_center_text(draw, cx, cy - 18, "章尾 END", title_font, (220, 222, 232))
    _draw_center_text(
        draw,
        cx,
        cy + 22,
        f"t={end_t:.2f}s",
        small_font,
        (160, 164, 178),
    )


def _cached_storyboard(
    ws: Workspace,
    video_id: str,
    chapter: int,
    requested_cells: int,
    start_t: float,
    end_t: float,
    cuts_norm: list[float],
) -> dict[str, Any] | None:
    sheets_dir = ws.root / "sheets"
    if not sheets_dir.is_dir():
        return None
    for man_path in sorted(sheets_dir.glob(f"{video_id}_ch{chapter}_*.json")):
        try:
            cached = json.loads(man_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(cached, dict):
            continue
        if int(cached.get("schema_version") or 0) < STORYBOARD_SCHEMA_VERSION:
            continue
        req = int(cached.get("requested_cells") or cached.get("cells") or 0)
        if req != requested_cells:
            continue
        if abs(float(cached.get("start_t") or 0.0) - start_t) >= 1e-3:
            continue
        if abs(float(cached.get("end_t") or 0.0) - end_t) >= 1e-3:
            continue
        if list(cached.get("scene_cuts") or []) != cuts_norm:
            continue
        jpg = Path(str(cached.get("path") or man_path.with_suffix(".jpg")))
        if not jpg.is_file():
            continue
        cached["path"] = str(jpg.resolve())
        cached["manifest"] = str(man_path.resolve())
        cached["cached"] = True
        return cached
    return None


def make_storyboard(
    ws: Workspace,
    video_id: str,
    *,
    chapter: int,
    start_t: float,
    end_t: float,
    scene_cuts: Sequence[float] = (),
    cells: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """生成/复用一章的故事板拼图，返回清单（含路径/格数/每格时间码）。"""
    start_t = float(start_t)
    end_t = float(end_t)
    if end_t <= start_t:
        raise ValueError(f"章 {chapter} 时间范围无效：{start_t}~{end_t}")
    index = FrameIndex(ws)
    video = index.get_video(video_id)
    if video is None:
        raise KeyError(f"视频未入索引：{video_id}")
    all_frames = index.frames(video_id)
    src = Path(str(video["path"]))
    cuts_norm = [round(float(c), 3) for c in scene_cuts]
    inner_cuts = [
        c for c in cuts_norm if start_t + 0.05 < c < end_t - 0.05
    ]
    n_requested = (
        max(1, min(int(cells), STORYBOARD_MAX_CELLS))
        if cells is not None
        else default_storyboard_cells(start_t, end_t, inner_cuts)
    )

    if not force:
        cached = _cached_storyboard(
            ws, video_id, int(chapter), n_requested, start_t, end_t, cuts_norm
        )
        if cached is not None:
            return cached

    width_px = int(video["width"] or 0)
    height_px = int(video["height"] or 0)
    pose = "portrait" if 0 < width_px < height_px else "landscape"
    cell_w, cell_h = PORTRAIT_CELL if pose == "portrait" else LANDSCAPE_CELL
    label_h = STORYBOARD_LABEL_H
    sharp_good = STORYBOARD_SHARP_GOOD * (
        (cell_w * cell_h) / STORYBOARD_SHARP_BASE_AREA
    )
    slots = plan_storyboard_slots(start_t, end_t, inner_cuts, n_requested)
    if not slots:
        raise ValueError(f"章 {chapter} 无法安排取帧时间")

    selected: list[dict[str, Any]] = []
    dropped: list[float] = []
    with tempfile.TemporaryDirectory(prefix="cutlens_sb_") as td:
        tmp = Path(td)
        fetch_cache: dict[float, tuple[Path, float]] = {}

        def fetch(t: float) -> tuple[Path, float]:
            key = round(float(t), 3)
            if key in fetch_cache:
                return fetch_cache[key]
            nearest: FrameRef | None = None
            if all_frames:
                nearest = min(all_frames, key=lambda f: abs(f.t - key))
            if nearest is not None and abs(nearest.t - key) <= STORYBOARD_INDEX_TOL:
                res = (nearest.path, round(float(nearest.t), 3))
            else:
                dest = tmp / f"grab_{len(fetch_cache):03d}.jpg"
                if _grab_frame(src, key, dest):
                    res = (dest, key)
                elif nearest is not None:
                    res = (nearest.path, round(float(nearest.t), 3))
                else:
                    raise ValueError(f"章 {chapter} 取帧失败：t={key:.2f}s")
            fetch_cache[key] = res
            return res

        def eval_candidate(t: float) -> tuple[Path, float, float, np.ndarray]:
            path, actual_t = fetch(t)
            if not path.is_file():
                raise ValueError(f"章 {chapter} 取帧失败：t={t:.2f}s")
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                resized = _fit_image(rgb, cell_w, cell_h)
                sharp, sig = _frame_quality(resized, cell_w, cell_h)
            return (path, actual_t, sharp, sig)

        prev_sig: np.ndarray | None = None
        prev_iv: int | None = None
        for mid, lo, hi, iv in slots:
            tried: list[tuple[Path, float, float, np.ndarray]] = []
            best: tuple[Path, float, float, np.ndarray] | None = None
            for t in _candidate_times(lo, hi):
                try:
                    cand = eval_candidate(t)
                except (OSError, ValueError):
                    continue
                tried.append(cand)
                if best is None or cand[2] > best[2]:
                    best = cand
                if cand[2] >= sharp_good or cand[2] <= 0.001:
                    break
            if best is None:
                raise ValueError(f"章 {chapter} 取帧失败：t={mid:.2f}s")
            chosen = best
            # 跨相邻快切段的近似重复格：先在本格候选里换，换不掉就裁掉
            if (
                prev_sig is not None
                and prev_iv is not None
                and iv != prev_iv
                and _sig_diff(prev_sig, chosen[3]) < STORYBOARD_ADJ_DIFF_MIN
            ):
                alt: tuple[Path, float, float, np.ndarray] | None = None
                for cand in tried:
                    if _sig_diff(prev_sig, cand[3]) >= STORYBOARD_ADJ_DIFF_MIN and (
                        alt is None or cand[2] > alt[2]
                    ):
                        alt = cand
                if alt is not None:
                    chosen = alt
                else:
                    dropped.append(round(float(mid), 3))
                    continue
            selected.append(
                {
                    "path": chosen[0],
                    "t": round(float(chosen[1]), 3),
                    "sharp": round(float(chosen[2]), 1),
                }
            )
            prev_sig = chosen[3]
            prev_iv = iv
        if not selected:
            raise ValueError(f"章 {chapter} 选帧后为空")

        n_actual = len(selected)
        cols, rows = _storyboard_grid(n_actual, pose)
        canvas_w = cols * cell_w
        canvas_h = rows * (cell_h + label_h)
        canvas = Image.new("RGB", (canvas_w, canvas_h), (10, 10, 14))
        draw = ImageDraw.Draw(canvas)
        font = _load_font(STORYBOARD_LABEL_FONT)
        title_font = _load_font(24)
        meta_frames: list[dict[str, Any]] = []
        holes = cols * rows - n_actual
        last_row_r = rows - 1
        last_row_count = n_actual - last_row_r * cols
        last_row_offset = (
            max(0, cols - last_row_count) * cell_w // 2 if holes > 1 else 0
        )

        for i, item in enumerate(selected):
            r, c = divmod(i, cols)
            x = c * cell_w + (last_row_offset if r == last_row_r and holes > 1 else 0)
            y = r * (cell_h + label_h)
            with Image.open(item["path"]) as im:
                rgb = im.convert("RGB")
                resized = _fit_image(rgb, cell_w, cell_h)
                canvas.paste(
                    resized,
                    (
                        x + (cell_w - resized.width) // 2,
                        y + (cell_h - resized.height) // 2,
                    ),
                )
            label = f"#{i + 1}  t={item['t']:.2f}s"
            draw.text(
                (x + 8, y + cell_h + 4), label, fill=(240, 240, 240), font=font
            )
            draw.line(
                [
                    (x, y + cell_h + label_h - 1),
                    (x + cell_w, y + cell_h + label_h - 1),
                ],
                fill=(45, 45, 56),
                width=1,
            )
            meta_frames.append(
                {
                    "cell": i + 1,
                    "t": item["t"],
                    "label": label,
                    "sharp": item["sharp"],
                }
            )
        if holes == 1:
            r, c = divmod(n_actual, cols)
            _draw_end_card(
                draw,
                c * cell_w,
                r * (cell_h + label_h),
                cell_w,
                cell_h,
                end_t,
                title_font,
                font,
            )

    out = ws.root / "sheets" / f"{video_id}_ch{chapter}_{n_actual}.jpg"
    man_path = out.with_suffix(".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=88)
    manifest: dict[str, Any] = {
        "schema_version": STORYBOARD_SCHEMA_VERSION,
        "video_id": video_id,
        "chapter": int(chapter),
        "start_t": round(start_t, 3),
        "end_t": round(end_t, 3),
        "requested_cells": n_requested,
        "cells": n_actual,
        "dropped_cells": dropped,
        "cols": cols,
        "rows": rows,
        "width": canvas_w,
        "height": canvas_h,
        "cell_w": cell_w,
        "cell_h": cell_h,
        "label_h": label_h,
        "pose": pose,
        "scene_cuts": cuts_norm,
        "path": str(out.resolve()),
        "manifest": str(man_path.resolve()),
        "frames": meta_frames,
    }
    man_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {**manifest, "cached": False}


def make_chapter_storyboards(
    ws: Workspace,
    video_id: str,
    chapters: Sequence[dict[str, Any]],
    scene_cuts: Sequence[float] = (),
    *,
    cells: int | None = None,
    force: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """逐章生成故事板（单章失败不拖垮其余）。返回 storyboards + errors。"""
    boards: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    total = len(chapters)
    for i, ch in enumerate(chapters, start=1):
        ci = int(ch.get("index") or len(boards) + len(errors) + 1)
        if on_progress is not None:
            on_progress(
                f"生成故事板 {i}/{total}：章{ci}（"
                f"{float(ch.get('start_t') or 0.0):.1f}~"
                f"{float(ch.get('end_t') or 0.0):.1f}s）…"
            )
        try:
            boards.append(
                make_storyboard(
                    ws,
                    video_id,
                    chapter=ci,
                    start_t=float(ch["start_t"]),
                    end_t=float(ch["end_t"]),
                    scene_cuts=scene_cuts,
                    cells=cells,
                    force=force,
                )
            )
        except Exception as e:  # noqa: BLE001 - 单章失败记下来继续其余章
            errors.append({"chapter": ci, "error": str(e)})
    if boards or errors:
        try:
            from cutlens.events import EventStore

            conn = ws.connect()
            try:
                new_count = sum(1 for b in boards if not b.get("cached"))
                cached_count = sum(1 for b in boards if b.get("cached"))
                dropped = sum(len(b.get("dropped_cells") or []) for b in boards)
                EventStore(conn).emit(
                    "sheets.ready",
                    f"章级故事板：新生成 {new_count} 张 · 缓存 {cached_count} 张 · "
                    f"共 {sum(int(b.get('cells') or 0) for b in boards)} 格"
                    + (f" · 裁掉重复格 {dropped}" if dropped else ""),
                    detail={
                        "video_id": video_id,
                        "new": new_count,
                        "cached": cached_count,
                        "dropped_cells": dropped,
                        "boards": [
                            {
                                "chapter": int(b.get("chapter") or 0),
                                "path": str(b.get("path") or ""),
                                "cells": int(b.get("cells") or 0),
                                "cached": bool(b.get("cached")),
                            }
                            for b in boards
                        ],
                        "errors": errors,
                    },
                )
            finally:
                conn.close()
        except Exception:  # noqa: BLE001, S110 - 事件记账失败不影响故事板产出
            pass
    return {"storyboards": boards, "storyboard_errors": errors}
