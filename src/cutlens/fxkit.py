"""自定义特效工具箱（fxkit）：只依赖 numpy 的向量化小工具集合。

供段内/转场 custom 效果模块（fn(frame, t, u, ctx)）复用，避免每次从零手写：
- 缓动/包络：easing、smoothstep、envelope
- 坐标与采样：coords（按尺寸缓存）、sample_bilinear、remap、warp
- 几何变换：shift/translate（平移）、scale（绕中心缩放）
- 遮罩：radial_weight、vignette_mask、linear_gradient
- 颜色与合成：parse_color、blend_add、blend_screen
- 噪声与量化：noise、to_uint8
- HELP：{函数名: 一行说明}，供 CLI/提示词列出可用工具

约定：像素坐标 (x, y) 以左上角像素中心为 (0, 0)，x 向右、y 向下；RGB 帧为
uint8 (h, w, 3)。所有函数都不修改输入数组，越界坐标按边缘像素钳制。
"""

from __future__ import annotations

import functools
import math

import numpy as np

EASINGS = (
    "linear",
    "smoothstep",
    "ease_in",
    "ease_out",
    "ease_in_out",
    "ease_out_back",
)

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _dims(w: float, h: float) -> tuple[int, int]:
    w_i, h_i = int(w), int(h)
    if w_i <= 0 or h_i <= 0:
        raise ValueError(f"尺寸必须为正整数，得到 w={w!r}, h={h!r}")
    return w_i, h_i


def _norm_center(center) -> tuple[float, float]:
    if center is None:
        return (0.5, 0.5)
    if isinstance(center, (str, bytes)):
        raise TypeError(f"center 应为 [x, y] 归一化坐标，得到 {center!r}")
    try:
        cx, cy = center[0], center[1]
    except (TypeError, IndexError, KeyError) as exc:
        raise ValueError(
            f"center 应为 [x, y] 归一化坐标，得到 {center!r}"
        ) from exc
    return (float(cx), float(cy))


def _check_mode(mode: str) -> str:
    mode_s = str(mode)
    if mode_s not in EASINGS:
        raise ValueError(f"easing 未知模式 {mode!r}（可选 {'/'.join(EASINGS)}）")
    return mode_s


def _curve(v: np.ndarray, mode: str) -> np.ndarray:
    if mode == "linear":
        return v
    if mode == "smoothstep":
        return v * v * (3.0 - 2.0 * v)
    if mode == "ease_in":
        return v * v * v
    if mode == "ease_out":
        return 1.0 - (1.0 - v) ** 3
    if mode == "ease_in_out":
        return 0.5 - 0.5 * np.cos(math.pi * v)
    c1 = 1.70158
    c3 = c1 + 1.0
    w = v - 1.0
    return 1.0 + c3 * w * w * w + c1 * w * w


def easing(x, mode: str = "linear"):
    """把 0..1 进度 x 映射为缓动曲线值（标量返回 float，数组返回 float32）。

    mode：linear / smoothstep / ease_in / ease_out / ease_in_out / ease_out_back。
    ease_out_back 会短暂超过 1（回弹），其余模式值域 [0, 1]；输入越界先钳制。
    """
    mode_s = _check_mode(mode)
    arr = np.asarray(x, dtype=np.float64)
    out = _curve(np.clip(arr, 0.0, 1.0), mode_s)
    if arr.ndim == 0:
        return float(out)
    return np.asarray(out, dtype=np.float32)


def smoothstep(edge0: float, edge1: float, x):
    """经典 Hermite smoothstep：x 在 edge0..edge1 间从 0 平滑过渡到 1。

    edge1 <= edge0 时退化为 0（与参考实现一致）；标量返回 float，数组返回 float32。
    """
    arr = np.asarray(x, dtype=np.float64)
    e0, e1 = float(edge0), float(edge1)
    if e1 <= e0:
        return 0.0 if arr.ndim == 0 else np.zeros(arr.shape, dtype=np.float32)
    t = np.clip((arr - e0) / (e1 - e0), 0.0, 1.0)
    out = t * t * (3.0 - 2.0 * t)
    if arr.ndim == 0:
        return float(out)
    return out.astype(np.float32)


def envelope(
    t,
    duration: float,
    peak_t: float | None = None,
    *,
    attack: float | None = None,
    release: float | None = None,
    mode: str = "smoothstep",
):
    """0→1→0 平滑包络：t=0 为 0，peak_t 处升到 1，duration 处回落到 0。

    peak_t 缺省为 duration * 0.5；attack/release（秒）可缩窄上升/回落段；
    duration <= 0、t 落在 [0, duration] 外都返回 0；mode 同 easing。
    """
    mode_s = _check_mode(mode)
    arr = np.asarray(t, dtype=np.float64)
    scalar = arr.ndim == 0
    dur = float(duration)
    if dur <= 0.0:
        zero = np.zeros(arr.shape, dtype=np.float32)
        return 0.0 if scalar else zero
    peak = dur * 0.5 if peak_t is None else float(peak_t)
    peak = min(max(peak, 0.0), dur)
    if attack is None:
        rise_start = 0.0
    else:
        rise_start = max(0.0, peak - max(0.0, float(attack)))
    if release is None:
        fall_end = dur
    else:
        fall_end = min(dur, peak + max(0.0, float(release)))
    tt = np.clip(arr, 0.0, dur)
    if peak > rise_start:
        prog = (tt - rise_start) / (peak - rise_start)
        rise = _curve(np.clip(prog, 0.0, 1.0), mode_s)
    else:
        rise = (tt >= peak).astype(np.float64)
    if fall_end > peak:
        prog2 = (tt - peak) / (fall_end - peak)
        fall = 1.0 - _curve(np.clip(prog2, 0.0, 1.0), mode_s)
    else:
        fall = (tt <= peak).astype(np.float64)
    env = rise * fall
    inside = (arr >= 0.0) & (arr <= dur)
    env = np.clip(np.where(inside, env, 0.0), 0.0, 1.0)
    if scalar:
        return float(env)
    return env.astype(np.float32)


@functools.lru_cache(maxsize=64)
def _coords_cached(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    xx = np.empty((h, w), dtype=np.float32)
    yy = np.empty((h, w), dtype=np.float32)
    xx[:] = xs[None, :]
    yy[:] = ys[:, None]
    xx.flags.writeable = False
    yy.flags.writeable = False
    return xx, yy


def coords(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 (xx, yy) float32 坐标网格，形状 (h, w)，按 (w, h) 缓存且只读。"""
    w_i, h_i = _dims(w, h)
    return _coords_cached(w_i, h_i)


def sample_bilinear(frame, x, y) -> np.ndarray:
    """双线性采样：在浮点像素坐标 (x, y) 处读取 frame，越界按边缘钳制。

    frame 为 (h, w) 或 (h, w, c)；x/y 可广播，返回 float32（数值范围与输入一致，
    uint8 帧即 0..255）。不修改输入。
    """
    f = np.asarray(frame, dtype=np.float32)
    if f.ndim == 2:
        f = f[..., None]
        squeeze = True
    elif f.ndim == 3:
        squeeze = False
    else:
        raise ValueError(f"sample_bilinear 需要 (h,w) 或 (h,w,c) 帧，得到 {f.shape}")
    h, w = f.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("sample_bilinear 不接受空帧")
    xa, ya = np.broadcast_arrays(
        np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)
    )
    xc = np.clip(xa, 0.0, float(w - 1))
    yc = np.clip(ya, 0.0, float(h - 1))
    x0 = np.floor(xc).astype(np.intp)
    y0 = np.floor(yc).astype(np.intp)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = xc - x0.astype(np.float32)
    fy = yc - y0.astype(np.float32)
    c = f.shape[2]
    w00 = ((1.0 - fx) * (1.0 - fy)).ravel()
    w01 = (fx * (1.0 - fy)).ravel()
    w10 = ((1.0 - fx) * fy).ravel()
    w11 = (fx * fy).ravel()
    i00 = (y0 * w + x0).ravel()
    i01 = (y0 * w + x1).ravel()
    i10 = (y1 * w + x0).ravel()
    i11 = (y1 * w + x1).ravel()
    out = np.empty((xa.size, c), dtype=np.float32)
    for ch in range(c):
        col = np.ascontiguousarray(f[..., ch]).ravel()
        out[:, ch] = (
            col[i00] * w00
            + col[i01] * w01
            + col[i10] * w10
            + col[i11] * w11
        )
    out = out.reshape(xa.shape + (c,))
    return out[..., 0] if squeeze else out


def remap(frame, map_x, map_y) -> np.ndarray:
    """按绝对坐标映射重采样 frame（map_x/map_y 为像素坐标），返回 uint8 同形状帧。"""
    return to_uint8(sample_bilinear(frame, map_x, map_y))


def _channel_disp(d, h: int, w: int, c: int) -> np.ndarray:
    a = np.asarray(d, dtype=np.float32)
    if a.ndim == 0:
        a = a.reshape(1, 1, 1)
    elif a.ndim == 1:
        if a.shape[0] == c:
            a = a.reshape(1, 1, c)
        elif a.shape[0] == 1:
            a = a.reshape(1, 1, 1)
        else:
            raise ValueError(f"逐通道位移长度应为 {c}，得到 {a.shape}")
    elif a.ndim == 2:
        if a.shape != (h, w):
            raise ValueError(f"位移尺寸 {(h, w)} 不符：{a.shape}")
        a = a[..., None]
    elif a.ndim == 3:
        if a.shape != (h, w, c):
            raise ValueError(f"逐通道位移尺寸 {(h, w, c)} 不符：{a.shape}")
    else:
        raise ValueError(f"warp 位移最多 3 维，得到 {a.shape}")
    return np.broadcast_to(a, (h, w, c))


def warp(frame, dx, dy) -> np.ndarray:
    """位移重映射：out[y, x] = frame[y + dy, x + dx]（双线性、边缘钳制），返回 uint8。

    dx/dy 可为标量、(h, w) 或逐通道 (h, w, c)（也接受长度 c 的 1D 位移），
    逐通道模式可做 RGB 色散。不修改输入。
    """
    arr = np.asarray(frame)
    if arr.ndim not in (2, 3):
        raise ValueError(f"warp 需要 (h,w) 或 (h,w,c) 帧，得到 {arr.shape}")
    h, w = arr.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("warp 不接受空帧")
    xx, yy = coords(w, h)
    dxa = np.asarray(dx, dtype=np.float32)
    dya = np.asarray(dy, dtype=np.float32)
    c = arr.shape[2] if arr.ndim == 3 else 1
    per_channel = dxa.ndim == 3 or dya.ndim == 3
    dx1 = dxa.ndim == 1 and dxa.shape[0] == c
    dy1 = dya.ndim == 1 and dya.shape[0] == c
    if arr.ndim == 3 and not per_channel and (dx1 or dy1):
        per_channel = True
    if not per_channel:
        return to_uint8(sample_bilinear(arr, xx + dxa, yy + dya))
    if arr.ndim != 3:
        raise ValueError("warp 的逐通道位移需要 (h,w,c) 帧")
    dx3 = _channel_disp(dxa, h, w, c)
    dy3 = _channel_disp(dya, h, w, c)
    channels: list[np.ndarray] = []
    for ch in range(c):
        dx_c = dx3[..., ch]
        dy_c = dy3[..., ch]
        if not dx_c.any() and not dy_c.any():
            channels.append(to_uint8(arr[..., ch]))
            continue
        ch_out = sample_bilinear(arr[..., ch], xx + dx_c, yy + dy_c)
        channels.append(to_uint8(ch_out))
    return np.stack(channels, axis=-1)


def shift(frame, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    """平移画面：正 dx 向右、正 dy 向下移动内容（双线性、边缘钳制），返回 uint8。"""
    return warp(frame, -float(dx), -float(dy))


def translate(frame, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    """shift 的别名：正 dx 向右、正 dy 向下平移画面。"""
    return shift(frame, dx, dy)


def scale(
    frame,
    factor: float,
    center=None,
    factor_y: float | None = None,
) -> np.ndarray:
    """绕 center（归一化 [x, y]，默认画面中心）缩放，返回 uint8 同尺寸帧。

    factor > 1 放大（内容变大、边缘被裁），factor < 1 缩小（四周按边缘钳制延展）；
    factor_y 可单独指定纵向缩放，缺省等于 factor。缩放倍数必须 > 0。
    """
    fx_factor = float(factor)
    fy_factor = fx_factor if factor_y is None else float(factor_y)
    if fx_factor <= 0.0 or fy_factor <= 0.0:
        raise ValueError(f"scale 的缩放倍数必须 > 0，得到 {factor!r}/{factor_y!r}")
    arr = np.asarray(frame)
    if arr.ndim not in (2, 3):
        raise ValueError(f"scale 需要 (h,w) 或 (h,w,c) 帧，得到 {arr.shape}")
    h, w = arr.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("scale 不接受空帧")
    cx_n, cy_n = _norm_center(center)
    cx = cx_n * (w - 1)
    cy = cy_n * (h - 1)
    xx, yy = coords(w, h)
    map_x = cx + (xx - cx) / fx_factor
    map_y = cy + (yy - cy) / fy_factor
    return to_uint8(sample_bilinear(arr, map_x, map_y))


def radial_weight(
    w: int,
    h: int,
    center=None,
    radius: float | None = None,
    *,
    inner: float = 0.0,
    power: float = 1.0,
) -> np.ndarray:
    """径向权重遮罩 (h, w) float32：中心为 1，到 radius（像素）平滑降到 0。

    center 为归一化 [x, y]；radius 缺省为到最远角点的距离；inner（0..1）为
    保持 1 的内圈比例；power 对结果取幂。radius <= 0 时全 0。
    """
    w_i, h_i = _dims(w, h)
    xx, yy = coords(w_i, h_i)
    cx_n, cy_n = _norm_center(center)
    cx = cx_n * (w_i - 1)
    cy = cy_n * (h_i - 1)
    dx = xx - cx
    dy = yy - cy
    r = np.sqrt(dx * dx + dy * dy)
    if radius is None:
        rad = max(
            math.hypot(cx, cy),
            math.hypot(w_i - 1 - cx, cy),
            math.hypot(cx, h_i - 1 - cy),
            math.hypot(w_i - 1 - cx, h_i - 1 - cy),
        )
    else:
        rad = float(radius)
    if rad <= 0.0:
        return np.zeros((h_i, w_i), dtype=np.float32)
    inner_c = min(max(float(inner), 0.0), 0.999)
    span = max(1e-6, (1.0 - inner_c) * rad)
    t = np.clip((r - inner_c * rad) / span, 0.0, 1.0)
    weight = 1.0 - t * t * (3.0 - 2.0 * t)
    if float(power) != 1.0:
        weight = np.power(weight, float(power))
    return np.clip(weight, 0.0, 1.0).astype(np.float32)


def vignette_mask(
    w: int,
    h: int,
    radius: float = 0.65,
    softness: float = 0.45,
    center=None,
) -> np.ndarray:
    """暗角遮罩 (h, w) float32：中心 0、远处渐升到 1（radius 处开始变暗）。

    距离按中心到最远角点归一化（角点 d=1）；radius 为开始变暗的归一化半径，
    softness 为过渡带宽度（<=0 时在 radius 处硬切换）。center 默认画面中心。
    """
    w_i, h_i = _dims(w, h)
    xx, yy = coords(w_i, h_i)
    cx_n, cy_n = _norm_center(center)
    cx = cx_n * (w_i - 1)
    cy = cy_n * (h_i - 1)
    dx = xx - cx
    dy = yy - cy
    r = np.sqrt(dx * dx + dy * dy)
    rcorner = max(
        math.hypot(cx, cy),
        math.hypot(w_i - 1 - cx, cy),
        math.hypot(cx, h_i - 1 - cy),
        math.hypot(w_i - 1 - cx, h_i - 1 - cy),
    )
    if rcorner <= 0.0:
        return np.zeros((h_i, w_i), dtype=np.float32)
    d = r / np.float32(rcorner)
    rad = float(radius)
    soft = float(softness)
    if soft <= 0.0:
        return (d >= rad).astype(np.float32)
    t = np.clip((d - rad) / soft, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def linear_gradient(
    w: int,
    h: int,
    angle: float = 0.0,
    start: float = 0.0,
    stop: float = 1.0,
) -> np.ndarray:
    """线性渐变 (h, w) float32（0..1）：angle 为角度（0 左→右，90 上→下）。

    投影按画面在该方向上的跨度归一化到 0..1，再按 start→stop 线性映射并钳制。
    """
    w_i, h_i = _dims(w, h)
    xx, yy = coords(w_i, h_i)
    th = math.radians(float(angle))
    dx = math.cos(th)
    dy = math.sin(th)
    cx = (w_i - 1) * 0.5
    cy = (h_i - 1) * 0.5
    ext = abs(dx) * (w_i - 1) * 0.5 + abs(dy) * (h_i - 1) * 0.5
    if ext <= 1e-9:
        proj = np.zeros((h_i, w_i), dtype=np.float32)
    else:
        proj = 0.5 + ((xx - cx) * dx + (yy - cy) * dy) / (2.0 * ext)
    s0, s1 = float(start), float(stop)
    if abs(s1 - s0) < 1e-9:
        return (proj >= s0).astype(np.float32)
    t = np.clip((proj - s0) / (s1 - s0), 0.0, 1.0)
    return t.astype(np.float32)


def parse_color(color) -> tuple[float, float, float]:
    """解析颜色为 (r, g, b) float 三元组（0..255）。

    支持 '#rgb'/'#rgba'/'#rrggbb'/'#rrggbbaa'（'#' 可省，alpha 忽略）与 3/4 元
    数字序列（0..255，超界钳制）。非法输入抛 ValueError。
    """
    if isinstance(color, str):
        s = color.strip().removeprefix("#")
        if len(s) in (3, 4):
            s = "".join(ch * 2 for ch in s)
        if len(s) not in (6, 8) or any(ch not in _HEX_DIGITS for ch in s):
            raise ValueError(f"无法解析颜色 {color!r}（应形如 #rgb/#rrggbb）")
        r = float(int(s[0:2], 16))
        g = float(int(s[2:4], 16))
        b = float(int(s[4:6], 16))
        return (r, g, b)
    if isinstance(color, (tuple, list, np.ndarray)):
        try:
            vals = [float(v) for v in np.asarray(color, dtype=np.float64).ravel()]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"无法解析颜色 {color!r}（应为 3 个 0..255 数字）"
            ) from exc
        if len(vals) in (3, 4):
            out: list[float] = []
            for v in vals[:3]:
                if not math.isfinite(v):
                    raise ValueError(f"颜色分量非法：{color!r}")
                out.append(min(255.0, max(0.0, v)))
            return (out[0], out[1], out[2])
    raise ValueError(
        f"无法解析颜色 {color!r}（应形如 #rgb/#rrggbb 或 (r, g, b)）"
    )


def _as_layer(layer, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(layer, dtype=np.float32)
    if arr.ndim == 2 and len(shape) == 3:
        arr = arr[..., None]
    return arr


def blend_add(base, layer, strength: float = 1.0) -> np.ndarray:
    """加法混合（0..255 浮点域）：base + layer * strength，结果钳制到 0..255。

    base 为 (h,w) 或 (h,w,c)；layer 可为同形状、单通道遮罩 (h,w)、颜色 (c,) 或标量。
    返回 float32，不修改输入。
    """
    b = np.asarray(base, dtype=np.float32)
    layer_f = _as_layer(layer, b.shape)
    out = b + layer_f * float(strength)
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def blend_screen(base, layer, strength: float = 1.0) -> np.ndarray:
    """滤色混合（0..255 浮点域）：按 strength(0..1) 向 screen 结果插值，返回 float32。

    screen = 255 - (255-base)*(255-layer)/255；layer 支持同形状/遮罩/颜色/标量。
    不修改输入。
    """
    b = np.asarray(base, dtype=np.float32)
    layer_f = np.clip(_as_layer(layer, b.shape), 0.0, 255.0)
    k = min(1.0, max(0.0, float(strength)))
    scr = 255.0 - (255.0 - b) * (255.0 - layer_f) / 255.0
    out = b + (scr - b) * k
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def noise(w: int, h: int, seed: int = 0, *, channels: int = 1) -> np.ndarray:
    """确定性均匀噪声：float32，值域 [-1, 1)。

    channels=1 返回 (h, w)，>1 返回 (h, w, channels)（各通道独立）。
    """
    w_i, h_i = _dims(w, h)
    ch = int(channels)
    if ch < 1:
        raise ValueError(f"noise 的 channels 必须 >= 1，得到 {channels!r}")
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
    shape = (h_i, w_i) if ch == 1 else (h_i, w_i, ch)
    return rng.random(shape, dtype=np.float32) * 2.0 - 1.0


def to_uint8(arr) -> np.ndarray:
    """浮点数组四舍五入并钳制到 0..255 后转 uint8（NaN 记 0，不修改输入）。"""
    a = np.asarray(arr, dtype=np.float32)
    a = np.nan_to_num(a, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(np.rint(a), 0.0, 255.0).astype(np.uint8)


HELP: dict[str, str] = {
    "easing": "0..1 缓动曲线：linear/smoothstep/ease_in/ease_out/ease_in_out/ease_out_back。",
    "smoothstep": "Hermite smoothstep：x 在 edge0..edge1 间从 0 平滑过渡到 1。",
    "envelope": "0→1→0 包络：t=0 为 0，peak_t 到 1，duration 回 0；可设 attack/release。",
    "coords": "缓存只读的 (xx, yy) float32 像素坐标网格，形状 (h, w)。",
    "sample_bilinear": "在浮点坐标 (x, y) 双线性采样 frame（边缘钳制），返回 float32。",
    "remap": "按绝对坐标 map_x/map_y 重采样 frame，返回 uint8 同形状帧。",
    "warp": "按位移 dx/dy 重采样（支持逐通道色散），返回 uint8；越界按边缘钳制。",
    "shift": "平移画面：正 dx 向右、正 dy 向下，双线性、边缘钳制，返回 uint8。",
    "translate": "shift 的别名：按 (dx, dy) 平移画面。",
    "scale": "绕归一化 center 缩放画面（factor>1 放大，<1 缩小），返回 uint8。",
    "radial_weight": "径向权重遮罩：中心 1、半径处平滑降到 0，返回 (h,w) float32。",
    "vignette_mask": "暗角遮罩：中心 0、边缘渐升到 1（radius/softness 控制过渡）。",
    "linear_gradient": "线性渐变遮罩（0..1）：angle 度方向、start→stop 映射。",
    "parse_color": "解析 #rgb/#rrggbb（或 3 元数字）为 (r, g, b) 0..255 三元组。",
    "blend_add": "加法混合 base + layer * strength（0..255 浮点域），返回 float32。",
    "blend_screen": "滤色混合（0..255 浮点域，按 strength 插值），返回 float32。",
    "noise": "确定性均匀噪声 float32（[-1, 1)），可生成单通道或逐通道噪声。",
    "to_uint8": "四舍五入并钳制到 0..255 后转 uint8（NaN 记 0，不修改输入）。",
}

__all__ = [
    "EASINGS",
    "HELP",
    "blend_add",
    "blend_screen",
    "coords",
    "easing",
    "envelope",
    "linear_gradient",
    "noise",
    "parse_color",
    "radial_weight",
    "remap",
    "sample_bilinear",
    "scale",
    "shift",
    "smoothstep",
    "to_uint8",
    "translate",
    "vignette_mask",
    "warp",
]
