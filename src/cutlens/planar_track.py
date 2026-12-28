"""纯 numpy + PIL 的自动色键平面跟踪：HSV 阈值 → 最大连通域 → 四角四边形 → 时序平滑/插值。

不依赖 cv2 / scipy：色键掩膜用向量化 HSV 计算，连通域用按行游程 + 并查集，
角点用边界点凸包 + 最小面积删点降为 4 点。

默认阈值（DETECT_DEFAULTS）按真实绿板调校：key_color=#008000、hue_range=45
（覆盖 75°..165°，含真实绿板 #6b8155..#6f8456 的 87°..90°）、min_saturation=0.25、
min_value=0.25、min_area_fraction=0.001、smooth_window=5。最大连通域面积占帧面积
比例低于 min_area_fraction（默认 0.1%）时视为该帧未检出（返回 None，由上层插值/透传），
避免把零星噪点色块当成目标四边形。
"""

from __future__ import annotations

import colorsys
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from cutlens.effects import EffectError
from cutlens.video import require_ffmpeg

DETECT_DEFAULTS: dict[str, Any] = {
    "key_color": "#008000",
    "hue_range": 45.0,
    "min_saturation": 0.25,
    "min_value": 0.25,
    "min_area_fraction": 0.001,
    "smooth_window": 5,
}
_DETECT_MAX_W = 240
_MIN_COMPONENT_AREA = 4


def _param(params: dict[str, Any] | None, key: str) -> Any:
    if params is not None and key in params and params[key] is not None:
        return params[key]
    return DETECT_DEFAULTS[key]


def key_hue_deg(color: str) -> float:
    """颜色（#rrggbb/颜色名）→ HSV 色相（度，0..360）。"""
    from PIL import ImageColor

    r, g, b = ImageColor.getrgb(str(color))[:3]
    h, _s, _v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    return float(h) * 360.0


def color_mask(frame: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """返回 RGB 帧中落在 key_color 色相/饱和度/明度阈值内的布尔掩膜。"""
    arr = np.asarray(frame, dtype=np.float32) / 255.0
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise EffectError(f"自动跟踪需要 RGB 帧（当前形状 {arr.shape}）")
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    delta = mx - mn
    delta_safe = np.where(delta > 1e-6, delta, 1.0)
    rc = (mx - r) / delta_safe
    gc = (mx - g) / delta_safe
    bc = (mx - b) / delta_safe
    hue = np.where(
        mx == r,
        bc - gc,
        np.where(mx == g, 2.0 + rc - bc, 4.0 + gc - rc),
    )
    hue = (hue / 6.0) % 1.0 * 360.0
    hue = np.where(delta > 1e-6, hue, 0.0)
    saturation = np.where(mx > 1e-6, delta / np.where(mx > 1e-6, mx, 1.0), 0.0)
    value = mx
    key_hue = key_hue_deg(str(_param(params, "key_color")))
    hue_range = float(_param(params, "hue_range"))
    min_sat = float(_param(params, "min_saturation"))
    min_val = float(_param(params, "min_value"))
    dh = np.abs(hue - key_hue)
    dh = np.minimum(dh, 360.0 - dh)
    return (dh <= hue_range) & (saturation >= min_sat) & (value >= min_val)


def _largest_component(mask: np.ndarray) -> np.ndarray | None:
    """按行游程并查集求最大 4-连通域，返回同尺寸布尔掩膜（无前景返回 None）。"""
    h, w = mask.shape
    parent: list[int] = []
    weights: list[int] = []
    all_runs: list[tuple[int, int, int, int]] = []  # (y, s, e, id)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if weights[ra] < weights[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        weights[ra] += weights[rb]

    prev: list[tuple[int, int, int]] = []
    for y in range(h):
        row = mask[y]
        if not row.any():
            prev = []
            continue
        padded = np.empty(w + 2, dtype=bool)
        padded[0] = False
        padded[1:-1] = row
        padded[-1] = False
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        cur: list[tuple[int, int, int]] = []
        for k in range(0, len(edges), 2):
            s = int(edges[k])
            e = int(edges[k + 1])
            rid = len(parent)
            parent.append(rid)
            weights.append(e - s)
            cur.append((s, e, rid))
            all_runs.append((y, s, e, rid))
        i = j = 0
        while i < len(prev) and j < len(cur):
            ps, pe, pid = prev[i]
            cs, ce, cid = cur[j]
            if pe <= cs:
                i += 1
                continue
            if ce <= ps:
                j += 1
                continue
            union(pid, cid)
            if pe <= ce:
                i += 1
            if ce <= pe:
                j += 1
        prev = cur
    if not parent:
        return None
    best_root = -1
    best_size = 0
    for rid in range(len(parent)):
        root = find(rid)
        if root == rid and weights[root] > best_size:
            best_size = weights[root]
            best_root = root
    if best_root < 0:
        return None
    comp = np.zeros((h, w), dtype=bool)
    for y, s, e, rid in all_runs:
        if find(rid) == best_root:
            comp[y, s:e] = True
    return comp


def _boundary_points(mask: np.ndarray) -> np.ndarray:
    pts: list[tuple[float, float]] = []
    ys, xs = np.nonzero(mask)
    rows = np.unique(ys)
    cols = np.unique(xs)
    for y in rows.tolist():
        xrow = np.flatnonzero(mask[y])
        pts.append((float(xrow[0]), float(y)))
        pts.append((float(xrow[-1]), float(y)))
    for x in cols.tolist():
        ycol = np.flatnonzero(mask[:, x])
        pts.append((float(x), float(ycol[0])))
        pts.append((float(x), float(ycol[-1])))
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return arr + 0.5  # 像素中心连续坐标


def _convex_hull(points: np.ndarray) -> np.ndarray:
    pts = sorted({(float(x), float(y)) for x, y in points})
    if len(pts) <= 1:
        return np.asarray(pts, dtype=np.float64).reshape(-1, 2)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=np.float64).reshape(-1, 2)


def _reduce_to_quad(hull: np.ndarray) -> np.ndarray | None:
    pts = [(float(p[0]), float(p[1])) for p in hull]
    while len(pts) > 4:
        n = len(pts)
        best_i = 0
        best_area = math.inf
        for i in range(n):
            ax, ay = pts[i - 1]
            bx, by = pts[i]
            cx, cy = pts[(i + 1) % n]
            area = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
            if area < best_area:
                best_area = area
                best_i = i
        pts.pop(best_i)
    if len(pts) < 4:
        return None
    quad = np.asarray(pts, dtype=np.float64)
    shoelace = 0.0
    for i in range(4):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % 4]
        shoelace += x1 * y2 - x2 * y1
    if abs(shoelace) < 1e-6:
        return None
    if shoelace < 0:
        quad = quad[::-1].copy()
    start = int(np.argmin(quad[:, 0] + quad[:, 1]))
    return np.roll(quad, -start, axis=0)


def detect_quad(
    frame: np.ndarray, params: dict[str, Any] | None = None
) -> list[list[float]] | None:
    """单帧自动色键：返回 [[x,y] × 4]（TL,TR,BR,BL 连续像素坐标，与帧同尺度）或 None。

    最大连通域面积须不小于 max(4 像素, min_area_fraction × 帧面积)，否则视为未检出
    （返回 None，由上层按缺失帧插值/透传），避免返回噪点碎块四边形。
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise EffectError(f"自动跟踪需要 RGB 帧（当前形状 {arr.shape}）")
    h, w = arr.shape[:2]
    if h < 2 or w < 2:
        return None
    scale = min(1.0, _DETECT_MAX_W / float(max(h, w)))
    if scale < 1.0:
        dw = max(8, round(w * scale))
        dh = max(8, round(h * scale))
        rgb = np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
        small = np.asarray(Image.fromarray(rgb).resize((dw, dh), Image.Resampling.BILINEAR))
    else:
        small = arr[..., :3]
    mask = color_mask(small, params)
    if not mask.any():
        return None
    comp = _largest_component(mask)
    if comp is None:
        return None
    min_area_fraction = max(0.0, float(_param(params, "min_area_fraction")))
    min_area = max(float(_MIN_COMPONENT_AREA), min_area_fraction * float(comp.size))
    if int(comp.sum()) < min_area:
        return None
    hull = _convex_hull(_boundary_points(comp))
    quad = _reduce_to_quad(hull)
    if quad is None:
        return None
    sx = w / float(comp.shape[1])
    sy = h / float(comp.shape[0])
    quad = quad * np.array([sx, sy], dtype=np.float64)
    if not np.all(np.isfinite(quad)):
        return None
    return [[float(x), float(y)] for x, y in quad]


def _interp_and_smooth(
    quads: list[list[list[float]] | None], smooth_window: int
) -> list[list[list[float]] | None]:
    n = len(quads)
    if n == 0:
        return []
    valid_idx = [i for i, q in enumerate(quads) if q is not None]
    if not valid_idx:
        return [None] * n
    valid = np.asarray([quads[i] for i in valid_idx], dtype=np.float64)
    arr = np.empty((n, 4, 2), dtype=np.float64)
    for c in range(4):
        for d in range(2):
            arr[:, c, d] = np.interp(np.arange(n, dtype=np.float64), valid_idx, valid[:, c, d])
    w = max(1, int(smooth_window))
    if w > 1:
        half_lo = (w - 1) // 2
        half_hi = w // 2
        idx = np.arange(n)
        acc = np.zeros_like(arr)
        for off in range(-half_lo, half_hi + 1):
            acc += arr[np.clip(idx + off, 0, n - 1)]
        arr = acc / float(half_lo + half_hi + 1)
    return [[[float(x), float(y)] for x, y in quad] for quad in arr]


def track_quads(
    frames: list[np.ndarray], params: dict[str, Any] | None = None
) -> list[list[list[float]] | None]:
    """对连续帧逐帧检测四角，再按 smooth_window 做缺失插值 + 时序平滑；全缺失返回全 None。

    面积小于 min_area_fraction 的噪点帧按缺失处理（同帧单帧 detect_quad 已返回 None），
    由相邻帧插值补齐。
    """
    dets = [detect_quad(f, params) for f in frames]
    smooth_window = int(_param(params, "smooth_window"))
    return _interp_and_smooth(dets, smooth_window)


def decode_small_frames(
    source: Path, start_t: float, count: int, canvas: tuple[int, int], fps: float
) -> list[np.ndarray]:
    """用 ffmpeg 解码低分辨率连续帧（仅供自动跟踪检测，不落盘）。"""
    if count <= 0:
        return []
    cw = max(2, int(canvas[0]))
    ch = max(2, int(canvas[1]))
    if cw >= ch:
        dw = min(_DETECT_MAX_W, max(16, cw))
        dh = max(2, round(ch * dw / float(max(1, cw))))
    else:
        dh = min(_DETECT_MAX_W, max(16, ch))
        dw = max(2, round(cw * dh / float(max(1, ch))))
    try:
        ffmpeg, _ = require_ffmpeg()
    except Exception as e:
        raise EffectError(f"自动跟踪需要 ffmpeg：{e}") from e
    vf = (
        f"scale={dw}:{dh},fps={fps:g},setpts=PTS-STARTPTS,"
        "tpad=stop_mode=clone:stop_duration=2"
    )
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, float(start_t)):.6f}",
        "-i",
        str(source),
        "-an",
        "-vf",
        vf,
        "-frames:v",
        str(int(count)),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=180, check=False)
    except FileNotFoundError as e:
        raise EffectError("未找到 ffmpeg，无法自动跟踪色键目标") from e
    except subprocess.TimeoutExpired as e:
        raise EffectError(f"自动跟踪解码超时：{Path(source).name}") from e
    data = proc.stdout or b""
    frame_bytes = dw * dh * 3
    frames: list[np.ndarray] = []
    for k in range(int(count)):
        chunk = data[k * frame_bytes : (k + 1) * frame_bytes]
        if len(chunk) < frame_bytes:
            break
        frames.append(np.frombuffer(chunk, dtype=np.uint8).reshape(dh, dw, 3).copy())
    if not frames:
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()[:200]
        raise EffectError(f"自动跟踪解码失败：{Path(source).name}（{err or '没有解出帧'}）")
    while len(frames) < int(count):
        frames.append(frames[-1].copy())
    return frames


def track_source_range(
    source: Path,
    *,
    start_t: float,
    count: int,
    li_start: int,
    key_offset: int,
    canvas: tuple[int, int],
    fps: float,
    params: dict[str, Any] | None = None,
) -> dict[int, list[list[float]] | None]:
    """解码源视频一段连续帧做自动跟踪，返回 {hook 查找键: quad|None}。

    解码 j=0..count-1 对应效果局部帧 li_start+j，查找键 = key_offset + li_start + j。
    """
    frames = decode_small_frames(source, start_t, count, canvas, fps)
    cw, ch = float(canvas[0]), float(canvas[1])
    scaled: list[list[list[float]] | None] = []
    for fr in frames:
        fh, fw = fr.shape[:2]
        q = detect_quad(fr, params)
        if q is None:
            scaled.append(None)
        else:
            scaled.append([[x * cw / fw, y * ch / fh] for x, y in q])
    smooth_window = int(_param(params, "smooth_window"))
    quads = _interp_and_smooth(scaled, smooth_window)
    return {key_offset + li_start + j: quads[j] for j in range(len(quads))}
