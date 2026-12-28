"""平面替换（planar_replace）：把海报图片透视贴到移动/倾斜的四角四边形区域。

执行入口（由 effects.resolve_segment_hook 调用）：
- build_planar_replace_hook(effect, plan_dir)：返回段内效果回调 fn(frame, t, u, ctx)；
- check_planar_resources(effect, plan_dir)：lint R9 / dry-run 用的资源校验；
- prepare_track_quads(...)：渲染前按效果帧范围预扫自动色键跟踪（fxrender 调用）。

两种定位模式：
1. track JSON（{"quads": {"<int frame>": [[x,y] × 4]}} 或扁平写法
   {"quads": {"<int frame>": [x1,y1,x2,y2,x3,y3,x4,y4]}}）：两种写法等价，均可为
   list/tuple/numpy 数组；按效果局部帧号
   idx = round(t*fps - 0.5) + frame_offset 查表；缺失帧原样透传。
   quad 必须是凸四边形（不能凹陷/自交/三点共线，且透视单应可逆）；四个角点可写任意
   循环或顺/逆时针顺序，校验时统一归一化为 TL→TR→BR→BL（左上→右上→右下→左下，
   屏幕坐标正绕向且起点取 x+y 最小的角点，与自动跟踪输出一致）。
2. 省略 track：自动色键跟踪（纯 numpy + PIL，算法在 planar_track.py，经本模块导出）。
   默认参数见 planar_track.DETECT_DEFAULTS（key_color=#008000、hue_range=45、
   min_saturation=0.25、min_value=0.25、min_area_fraction=0.001、smooth_window=5）；
   最大连通域面积占帧比例小于 min_area_fraction 的噪点视为未检出（不返回碎色块）。
   ctx 带 "planar_quads" 时按预扫结果查表（同 track 一样兼容两种 quad 写法并归一化，
   缺失插值 / 全缺失透传）；否则对当前帧单帧检测。

贴图合成：海报先按 fit（contain/cover/stretch）+ padding + image_offset 排到
「以四边形平均边长为画布的」poster 画布上，背景可为纯色或上下渐变色（缺省透明），
RGBA 透明度保留；再以四边形 4 角求透视单应矩阵，反向映射目标像素双线性采样 + alpha 合成。
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageColor

from cutlens.effects import (
    PLANAR_FITS,
    EffectError,
    EffectSpec,
    resolve_plan_file,
)
from cutlens.planar_track import (
    DETECT_DEFAULTS,
    color_mask,
    decode_small_frames,
    detect_quad,
    key_hue_deg,
    track_quads,
    track_source_range,
)

__all__ = [
    "DETECT_DEFAULTS",
    "PLANAR_FITS",
    "build_planar_replace_hook",
    "canonical_quad",
    "check_planar_resources",
    "color_mask",
    "compute_homography",
    "decode_small_frames",
    "detect_quad",
    "expand_quad",
    "key_hue_deg",
    "load_track_quads",
    "prepare_track_quads",
    "track_quads",
    "track_source_range",
    "validate_track_data",
]

_INT_KEY_RE = re.compile(r"^[+-]?\d+$")
_QUAD_FORMAT_HINT = (
    "quad 支持 4 个 [x,y] 角点的数组或 8 个数字的扁平数组 [x1,y1,x2,y2,x3,y3,x4,y4]"
)
_QUAD_FORMAT_ERROR = (
    "必须是 4 个 [x,y] 角点的数组（TL→TR→BR→BL）"
    "或 8 个数字的扁平数组 [x1,y1,x2,y2,x3,y3,x4,y4]"
)


# ---------------------------------------------------------------------------
# 资源加载 / 校验
# ---------------------------------------------------------------------------


def _open_poster(path: Path, label: str, what: str) -> Image.Image:
    prefix = f"{what}：" if what else ""
    try:
        with Image.open(path) as img:
            img.load()
            return img.convert("RGBA")
    except Exception as e:
        raise EffectError(f"{prefix}planar_replace 图片无法读取：{label}（{type(e).__name__}: {e}）") from e


def _quad_area(quad: np.ndarray) -> float:
    s = 0.0
    for i in range(4):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % 4]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _signed_area(quad: np.ndarray) -> float:
    s = 0.0
    for i in range(4):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % 4]
        s += float(x1 * y2 - x2 * y1)
    return 0.5 * s


def canonical_quad(quad: Any) -> np.ndarray:
    """归一化凸四边形角点顺序：屏幕坐标正绕向（TL→TR→BR→BL），起点取 x+y 最小角点。

    同时接受 4 个 [x,y] 角点与扁平 8 数字 [x1,y1,x2,y2,x3,y3,x4,y4]（reshape(4,2)）。
    """
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    if _signed_area(q) < 0:
        q = q[::-1].copy()
    start = int(np.argmin(q[:, 0] + q[:, 1]))
    return np.roll(q, -start, axis=0)


def _check_quad_geometry(pts: list[list[float]], where: str) -> np.ndarray:
    """校验凸/简单/可逆并返回归一化 TL→TR→BR→BL 顺序的四边形。"""
    q = np.asarray(pts, dtype=np.float64)
    if _quad_area(q) < 1e-6:
        raise EffectError(f"{where} 四点退化（面积≈0，可能共线/重合）")
    crosses: list[float] = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        crosses.append(
            float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
        )
    if any(abs(z) <= 1e-9 for z in crosses) or not (
        all(z > 0.0 for z in crosses) or all(z < 0.0 for z in crosses)
    ):
        raise EffectError(
            f"{where} 必须构成凸四边形（不能凹陷/自交/三点共线；"
            "角点请按 TL→TR→BR→BL 环绕给出，任意循环/反向顺序会归一化）"
        )
    ordered = canonical_quad(q)
    unit = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    try:
        h = compute_homography(unit, ordered)
        h_inv = np.linalg.inv(h)
    except (EffectError, np.linalg.LinAlgError) as e:
        raise EffectError(f"{where} 无法求解可逆透视变换（四点共线或退化）") from e
    det = float(np.linalg.det(h))
    if not np.all(np.isfinite(h_inv)) or not math.isfinite(det) or abs(det) < 1e-12:
        raise EffectError(f"{where} 无法求解可逆透视变换（四点共线或退化）")
    return ordered


def _quad_number(v: Any, where: str) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(
        v, (int, float, np.integer, np.floating)
    ):
        raise EffectError(f"{where} 必须是有限数字（当前 {v!r}）；{_QUAD_FORMAT_HINT}")
    f = float(v)
    if not math.isfinite(f):
        raise EffectError(f"{where} 必须是有限数字（当前 {v!r}）；{_QUAD_FORMAT_HINT}")
    return f


def _validate_quad_value(raw: Any, where: str) -> list[list[float]]:
    """校验 quad 的两种等价写法并归一化为 TL→TR→BR→BL 的 [[x,y] × 4]。

    支持 4 个 [x,y] 角点（[(x,y) × 4] / (4,2) numpy 数组）与扁平 8 数字
    [x1,y1,x2,y2,x3,y3,x4,y4]（flat list/tuple/(8,) numpy 数组）；其余长度/类型拒绝。
    """
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_ or raw.dtype.kind not in "iufO":
            raise EffectError(f"{where} {_QUAD_FORMAT_ERROR}（当前 {raw!r}）")
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        raise EffectError(f"{where} {_QUAD_FORMAT_ERROR}（当前 {raw!r}）")
    pts: list[list[float]] = []
    if len(raw) == 8 and not any(
        isinstance(v, (list, tuple, np.ndarray)) for v in raw
    ):
        nums = [_quad_number(v, f"{where}[{i}]") for i, v in enumerate(raw)]
        pts = [
            [nums[0], nums[1]],
            [nums[2], nums[3]],
            [nums[4], nums[5]],
            [nums[6], nums[7]],
        ]
    elif len(raw) == 4:
        for i, pt in enumerate(raw):
            if isinstance(pt, np.ndarray):
                seq: Any = pt.tolist() if pt.ndim == 1 else None
            elif isinstance(pt, (list, tuple)):
                seq = pt
            else:
                seq = None
            if not isinstance(seq, (list, tuple)) or len(seq) != 2:
                raise EffectError(
                    f"{where}[{i}] 必须是 [x,y]（当前 {pt!r}）；{_QUAD_FORMAT_HINT}"
                )
            pts.append(
                [
                    _quad_number(seq[0], f"{where}[{i}][0]"),
                    _quad_number(seq[1], f"{where}[{i}][1]"),
                ]
            )
    else:
        raise EffectError(f"{where} {_QUAD_FORMAT_ERROR}（当前 {raw!r}）")
    ordered = _check_quad_geometry(pts, where)
    return [[float(x), float(y)] for x, y in ordered]


def validate_track_data(
    data: Any, what: str = "planar_replace"
) -> dict[int, list[list[float]]]:
    """校验 track JSON 对象结构，返回 {int frame: 归一化为 TL→TR→BR→BL 的 [[x,y] × 4]}。"""
    prefix = f"{what} track 数据无效："
    if not isinstance(data, dict):
        raise EffectError(f"{prefix}顶层必须是对象（含 quads）")
    quads_raw = data.get("quads")
    if not isinstance(quads_raw, dict):
        hint = (
            '{"quads": {"0": [[x,y]×4]}} 或 '
            '{"quads": {"0": [x1,y1,x2,y2,x3,y3,x4,y4]}}'
        )
        raise EffectError(f"{prefix}缺少 quads 对象（形如 {hint}）")
    out: dict[int, list[list[float]]] = {}
    for k, v in quads_raw.items():
        if isinstance(k, bool) or not isinstance(k, (str, int)):
            raise EffectError(f"{prefix}帧号键必须是整数字符串（当前 {k!r}）")
        ks = str(k).strip()
        if not _INT_KEY_RE.match(ks):
            raise EffectError(f"{prefix}帧号键 {k!r} 不是整数")
        frame = int(ks)
        out[frame] = _validate_quad_value(v, f"{prefix}第 {ks} 帧 quad")
    return out


def load_track_quads(path: Path, what: str = "planar_replace") -> dict[int, list[list[float]]]:
    prefix = f"{what} " if what else ""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as e:
        raise EffectError(f"{prefix}track JSON 无法读取：{path}（{e}）") from e
    try:
        data = json.loads(text)
    except ValueError as e:
        raise EffectError(f"{prefix}track JSON 解析失败：{path.name}（{e}）") from e
    return validate_track_data(data, what=what.strip() or "planar_replace")


def _image_path(effect: EffectSpec, plan_dir: Path | None) -> tuple[str, Path]:
    rel = str(effect.params.get("image") or "").strip()
    if not rel:
        raise EffectError("planar_replace 需要 image 路径（相对计划目录的 PNG/JPG）")
    path = resolve_plan_file(rel, plan_dir, "planar_replace.image")
    return rel, path


def _track_path(effect: EffectSpec, plan_dir: Path | None) -> tuple[str, Path] | None:
    rel_raw = effect.params.get("track")
    if rel_raw is None or rel_raw == "":
        return None
    rel = str(rel_raw)
    path = resolve_plan_file(rel, plan_dir, "planar_replace.track")
    return rel, path


def check_planar_resources(effect: EffectSpec, plan_dir: Path | None) -> None:
    """校验 image 可读、track 文件存在且 JSON/quad 合法（不执行逐帧效果）。"""
    rel, path = _image_path(effect, plan_dir)
    if not path.is_file():
        raise EffectError(f"planar_replace 图片不存在：{rel}")
    _open_poster(path, rel, "")
    track = _track_path(effect, plan_dir)
    if track is not None:
        trel, tpath = track
        if not tpath.is_file():
            raise EffectError(f"planar_replace track 文件不存在：{trel}")
        load_track_quads(tpath, "planar_replace")


# ---------------------------------------------------------------------------
# 几何 / 贴图画布 / 透视变形
# ---------------------------------------------------------------------------


def compute_homography(src: Any, dst: Any) -> np.ndarray:
    """求把 4 个源点映射到 4 个目标点的 3×3 透视单应矩阵（src[i] → dst[i]）。"""
    a = np.asarray(src, dtype=np.float64).reshape(4, 2)
    b = np.asarray(dst, dtype=np.float64).reshape(4, 2)
    rows: list[list[float]] = []
    rhs: list[float] = []
    for (x, y), (u, v) in zip(a, b, strict=True):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.append(v)
    try:
        h = np.linalg.solve(np.asarray(rows, dtype=np.float64), np.asarray(rhs, dtype=np.float64))
    except np.linalg.LinAlgError as e:
        raise EffectError("planar_replace quad 无法求解透视变换（四点可能共线/退化）") from e
    m = np.array(
        [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64
    )
    if not np.all(np.isfinite(m)):
        raise EffectError("planar_replace quad 透视变换结果无效（含非有限值）")
    return m


def expand_quad(quad: Any, expand: float) -> np.ndarray:
    """围绕四边形质心按 expand 缩放四个角点。"""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    if abs(expand - 1.0) < 1e-9:
        return q.copy()
    center = q.mean(axis=0)
    return center + (q - center) * float(expand)


def _rgb255(color: str) -> np.ndarray:
    rgb = ImageColor.getrgb(str(color))
    return np.array(rgb[:3], dtype=np.float32)


def _build_poster_canvas(
    poster: Image.Image, wc: int, hc: int, params: dict[str, Any]
) -> np.ndarray:
    """生成 (hc, wc, 4) float32 预乘画布：rgb 0..255 已乘 alpha，末通道 alpha 0..1。"""
    bg = params.get("background")
    rgb: np.ndarray
    alpha: np.ndarray
    if bg is None:
        rgb = np.zeros((hc, wc, 3), dtype=np.float32)
        alpha = np.zeros((hc, wc), dtype=np.float32)
    elif isinstance(bg, str):
        c = _rgb255(bg)
        rgb = np.broadcast_to(c, (hc, wc, 3)).astype(np.float32).copy()
        alpha = np.ones((hc, wc), dtype=np.float32)
    else:
        top = _rgb255(bg[0])
        bot = _rgb255(bg[1])
        t = np.linspace(0.0, 1.0, hc, dtype=np.float32)[:, None, None]
        grad = top[None, None, :] * (1.0 - t) + bot[None, None, :] * t
        rgb = np.broadcast_to(grad, (hc, wc, 3)).astype(np.float32).copy()
        alpha = np.ones((hc, wc), dtype=np.float32)
    fit = str(params.get("fit", "contain"))
    pad = float(params.get("padding", 0.02))
    offs = params.get("image_offset") or [0.0, 0.0]
    iw, ih = poster.size
    if iw <= 0 or ih <= 0:
        return np.concatenate([rgb, alpha[..., None]], axis=2)
    if fit == "contain":
        aw = max(1.0, wc - 2.0 * pad * wc)
        ah = max(1.0, hc - 2.0 * pad * hc)
        s = min(aw / iw, ah / ih)
        tw, th = max(1, round(iw * s)), max(1, round(ih * s))
    elif fit == "cover":
        s = max(wc / iw, hc / ih)
        tw, th = max(1, round(iw * s)), max(1, round(ih * s))
    else:  # stretch
        aw = max(1.0, wc - 2.0 * pad * wc)
        ah = max(1.0, hc - 2.0 * pad * hc)
        tw, th = max(1, round(aw)), max(1, round(ah))
    resized = poster.resize((tw, th), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    src_rgb = arr[..., :3]
    src_a = arr[..., 3] / 255.0
    x0 = round((wc - tw) / 2.0 + float(offs[0]) * wc)
    y0 = round((hc - th) / 2.0 + float(offs[1]) * hc)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(wc, x0 + tw), min(hc, y0 + th)
    if sx1 > sx0 and sy1 > sy0:
        ix0, iy0 = sx0 - x0, sy0 - y0
        cw_dst, ch_dst = sx1 - sx0, sy1 - sy0
        sa = src_a[iy0 : iy0 + ch_dst, ix0 : ix0 + cw_dst][..., None]
        srgb = src_rgb[iy0 : iy0 + ch_dst, ix0 : ix0 + cw_dst]
        dst_rgb = rgb[sy0:sy1, sx0:sx1]
        dst_a = alpha[sy0:sy1, sx0:sx1]
        dst_rgb[:] = srgb * sa + dst_rgb * (1.0 - sa)
        dst_a[:] = sa[..., 0] + dst_a * (1.0 - sa[..., 0])
    return np.concatenate([rgb, alpha[..., None]], axis=2)


def _quad_metrics(quad: np.ndarray) -> tuple[float, float]:
    len_u = 0.5 * (
        float(np.linalg.norm(quad[1] - quad[0])) + float(np.linalg.norm(quad[2] - quad[3]))
    )
    len_v = 0.5 * (
        float(np.linalg.norm(quad[3] - quad[0])) + float(np.linalg.norm(quad[2] - quad[1]))
    )
    return len_u, len_v


def warp_quad(
    frame: np.ndarray, canvas_tex: np.ndarray, quad: np.ndarray, feather: float
) -> np.ndarray:
    """把预乘海报画布按透视单应矩阵双线性映射到 quad 内并 alpha 合成回 frame。"""
    h_frame, w_frame = frame.shape[:2]
    hc, wc = canvas_tex.shape[:2]
    poster_corners = np.array(
        [[0.0, 0.0], [float(wc), 0.0], [float(wc), float(hc)], [0.0, float(hc)]],
        dtype=np.float64,
    )
    h_p2q = compute_homography(poster_corners, quad)
    try:
        h_inv = np.linalg.inv(h_p2q)
    except np.linalg.LinAlgError as e:
        raise EffectError("planar_replace quad 无法求逆（四点可能退化）") from e
    if not np.all(np.isfinite(h_inv)):
        raise EffectError("planar_replace quad 透视变换求逆无效")
    x0 = max(0, math.floor(float(quad[:, 0].min())))
    x1 = min(w_frame, math.ceil(float(quad[:, 0].max())))
    y0 = max(0, math.floor(float(quad[:, 1].min())))
    y1 = min(h_frame, math.ceil(float(quad[:, 1].max())))
    if x1 <= x0 or y1 <= y0:
        return frame
    xs = np.arange(x0, x1, dtype=np.float64) + 0.5
    ys = np.arange(y0, y1, dtype=np.float64) + 0.5
    gx, gy = np.meshgrid(xs, ys)
    denom = h_inv[2, 0] * gx + h_inv[2, 1] * gy + h_inv[2, 2]
    ok = np.abs(denom) > 1e-12
    safe = np.where(ok, denom, 1.0)
    sx = (h_inv[0, 0] * gx + h_inv[0, 1] * gy + h_inv[0, 2]) / safe
    sy = (h_inv[1, 0] * gx + h_inv[1, 1] * gy + h_inv[1, 2]) / safe
    inside = ok & (sx >= 0.0) & (sx <= wc) & (sy >= 0.0) & (sy <= hc)
    if not inside.any():
        return frame
    sx_c = np.clip(sx, 0.0, float(wc))
    sy_c = np.clip(sy, 0.0, float(hc))
    fx = np.clip(sx_c - 0.5, 0.0, float(wc - 1))
    fy = np.clip(sy_c - 0.5, 0.0, float(hc - 1))
    ix0 = np.floor(fx).astype(np.int32)
    iy0 = np.floor(fy).astype(np.int32)
    ix1 = np.minimum(ix0 + 1, wc - 1)
    iy1 = np.minimum(iy0 + 1, hc - 1)
    tx = (fx - ix0).astype(np.float32)[..., None]
    ty = (fy - iy0).astype(np.float32)[..., None]
    c00 = canvas_tex[iy0, ix0]
    c01 = canvas_tex[iy0, ix1]
    c10 = canvas_tex[iy1, ix0]
    c11 = canvas_tex[iy1, ix1]
    top = c00 * (1.0 - tx) + c01 * tx
    bottom = c10 * (1.0 - tx) + c11 * tx
    sampled = top * (1.0 - ty) + bottom * ty
    f = float(feather)
    if f > 0.0:
        len_u, len_v = _quad_metrics(quad)
        min_edge = max(1e-3, min(len_u, len_v))
        fw = f if f >= 1.0 else f * min_edge
        u = sx_c / float(wc)
        v = sy_c / float(hc)
        edge_px = np.minimum(np.minimum(u, 1.0 - u) * len_u, np.minimum(v, 1.0 - v) * len_v)
        ramp = np.clip(edge_px / fw, 0.0, 1.0)
        edge = (ramp * ramp * (3.0 - 2.0 * ramp)).astype(np.float32)
    else:
        edge = np.ones(gx.shape, dtype=np.float32)
    mask = inside.astype(np.float32) * edge
    a = np.clip(sampled[..., 3] * mask, 0.0, 1.0)
    premult_rgb = sampled[..., :3] * mask[..., None]
    region = frame[y0:y1, x0:x1].astype(np.float32)
    out_region = region * (1.0 - a[..., None]) + premult_rgb
    out = frame.copy()
    out[y0:y1, x0:x1] = np.clip(np.rint(out_region), 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# 回调与预扫
# ---------------------------------------------------------------------------


def build_planar_replace_hook(
    effect: EffectSpec, plan_dir: Path | None, *, what: str = "段内效果"
):
    """构造 planar_replace 段内效果回调 fn(frame, t, u, ctx) -> uint8 RGB。"""
    prefix = f"{what}：" if what else ""
    p = effect.params
    try:
        rel, ipath = _image_path(effect, plan_dir)
        if not ipath.is_file():
            raise EffectError(f"planar_replace 图片不存在：{rel}")
        poster = _open_poster(ipath, rel, "")
        track_quads_map: dict[int, list[list[float]]] | None = None
        track = _track_path(effect, plan_dir)
        if track is not None:
            trel, tpath = track
            if not tpath.is_file():
                raise EffectError(f"planar_replace track 文件不存在：{trel}")
            track_quads_map = load_track_quads(tpath, "planar_replace")
    except EffectError as e:
        raise EffectError(f"{prefix}{e}") from e

    expand = float(p.get("expand", 1.0))
    feather = float(p.get("feather", 1.0))
    frame_offset = int(p.get("frame_offset", 0))
    detect_params = {
        "key_color": p.get("key_color", DETECT_DEFAULTS["key_color"]),
        "hue_range": p.get("hue_range", DETECT_DEFAULTS["hue_range"]),
        "min_saturation": p.get("min_saturation", DETECT_DEFAULTS["min_saturation"]),
        "min_value": p.get("min_value", DETECT_DEFAULTS["min_value"]),
        "min_area_fraction": p.get(
            "min_area_fraction", DETECT_DEFAULTS["min_area_fraction"]
        ),
        "smooth_window": p.get("smooth_window", DETECT_DEFAULTS["smooth_window"]),
    }
    tex_cache: dict[tuple[int, int], np.ndarray] = {}

    def _get_texture(wc: int, hc: int) -> np.ndarray:
        key = (wc, hc)
        tex = tex_cache.get(key)
        if tex is None:
            if len(tex_cache) >= 16:
                tex_cache.clear()
            tex = _build_poster_canvas(poster, wc, hc, p)
            tex_cache[key] = tex
        return tex

    def fn(frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]) -> np.ndarray:
        fps = float(ctx.get("fps") or 0.0)
        if fps <= 0.0:
            return frame
        loc = round(float(t) * fps - 0.5)
        idx = loc + frame_offset
        quad_raw: Any
        from_ctx = False
        if track_quads_map is not None:
            quad_raw = track_quads_map.get(idx)
            if quad_raw is None:
                return frame
        else:
            prepared = ctx.get("planar_quads")
            if isinstance(prepared, dict):
                quad_raw = prepared.get(idx)
                if quad_raw is None:
                    return frame
                from_ctx = True
            else:
                quad_raw = detect_quad(frame, detect_params)
                if quad_raw is None:
                    return frame
        try:
            if from_ctx:
                quad_raw = _validate_quad_value(quad_raw, "planar_replace ctx planar_quads")
            quad = expand_quad(quad_raw, expand)
            if not np.all(np.isfinite(quad)) or _quad_area(quad) < 1e-6:
                raise EffectError("planar_replace quad 无效（退化或含非有限值）")
            len_u, len_v = _quad_metrics(quad)
            wc = min(4096, max(2, round(len_u)))
            hc = min(4096, max(2, round(len_v)))
            tex = _get_texture(wc, hc)
            return warp_quad(frame, tex, quad, feather)
        except EffectError as e:
            raise EffectError(f"{prefix}{e}") from e

    return fn


def prepare_track_quads(
    effect: EffectSpec,
    *,
    source: Path,
    start_t: float,
    count: int,
    li_start: int,
    canvas: tuple[int, int],
    fps: float,
    what: str = "planar_replace",
) -> dict[int, list[list[float]] | None]:
    """为自动跟踪的 planar_replace 预扫一段连续帧并返回 {hook 查找键: quad|None}。"""
    p = effect.params
    key_offset = int(p.get("frame_offset", 0))
    prefix = f"{what}：" if what else ""
    try:
        return track_source_range(
            Path(source),
            start_t=start_t,
            count=count,
            li_start=li_start,
            key_offset=key_offset,
            canvas=canvas,
            fps=fps,
            params=p,
        )
    except EffectError as e:
        raise EffectError(f"{prefix}{e}") from e
