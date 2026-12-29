"""现成的自定义特效预设（fxpresets）：遵循段内 custom 契约 fn(frame, t, u, ctx)。

每个预设都是可直接使用的段内效果回调：从 ctx["params"] 读取覆盖参数（缺省见
PRESETS[name]["params"] 的 default），返回同形状 uint8 RGB 帧；参数为中性值
（如 strength=0）时原样返回 frame；输出完全确定（随机项由 seed/ctx.frame_index 决定）。

两种用法：
1. 计划里直接当 custom 效果引用已安装模块：
   {"type": "custom", "params": {"module": "cutlens.fxpresets",
                                 "callable": "ripple", "amplitude_px": 12}}
2. 代码里取注册表：spec = get_preset("ripple")；out = spec["fn"](frame, t, u, ctx)。

PRESETS = {name: {"summary": 一行说明, "params": {key: {"default": ..., "doc": ...}},
                  "fn": callable}}；get_preset(name) 返回该字典（未知名称抛 KeyError）。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from cutlens import fxkit

_RGB_DIRECTIONS = ("radial", "horizontal", "vertical")

_PRESET_PARAMS: dict[str, dict[str, dict[str, Any]]] = {
    "ripple": {
        "center": {
            "default": [0.5, 0.5],
            "doc": "波纹中心，归一化 [x, y]（按画面宽高取比例）。",
        },
        "amplitude_px": {
            "default": 9.0,
            "doc": "径向位移幅度（像素，按 1280p 高度计，实际乘 frame_h/1280）。",
        },
        "wavelength_px": {
            "default": 90.0,
            "doc": "波纹环波长（像素，按 1280p 高度计）。",
        },
        "speed_hz": {
            "default": 1.6,
            "doc": "径向行波频率（每秒环数，负值向内收）。",
        },
        "chroma_px": {
            "default": 1.2,
            "doc": "RGB 径向色散像素（R 外扩、B 内收，按 1280p 高度计）。",
        },
        "shimmer": {
            "default": 0.045,
            "doc": "波峰高光强度（占满幅比例 0..1）。",
        },
        "falloff": {
            "default": 0.55,
            "doc": "高斯衰减半径（占画面半对角线比例）。",
        },
        "peak_t": {
            "default": None,
            "doc": "幅度峰值时刻（秒）；None 取 effect 时长的 55%。",
        },
    },
    "shake": {
        "amplitude_px": {
            "default": 8.0,
            "doc": "平移抖动峰值幅度（像素）。",
        },
        "frequency_hz": {
            "default": 8.0,
            "doc": "抖动基础频率（Hz）。",
        },
        "seed": {
            "default": 0,
            "doc": "整数随机种子，决定平滑运动的相位组合。",
        },
        "rotation_deg": {
            "default": 0.0,
            "doc": "可选旋转抖动峰值角度（度）；0 只平移不旋转。",
        },
    },
    "zoom_pulse": {
        "amount": {
            "default": 0.06,
            "doc": "缩放脉冲幅度（0.06 即最大放大 6%）。",
        },
        "cycles_hz": {
            "default": 1.0,
            "doc": "每秒脉冲次数（count 未设置时生效）。",
        },
        "count": {
            "default": None,
            "doc": "整个 effect 时长内的脉冲次数；设置后覆盖 cycles_hz。",
        },
        "center": {
            "default": [0.5, 0.5],
            "doc": "缩放中心，归一化 [x, y]。",
        },
        "phase": {
            "default": 0.0,
            "doc": "相位偏移（周期数）。",
        },
    },
    "flash": {
        "color": {
            "default": "#ffffff",
            "doc": "闪光颜色（#rrggbb 或 (r, g, b)）。",
        },
        "strength": {
            "default": 0.6,
            "doc": "峰值滤色强度（0..1）。",
        },
        "peak_t": {
            "default": None,
            "doc": "峰值时刻（秒）；None 取 effect 时长的 50%。",
        },
        "attack": {
            "default": None,
            "doc": "上升段时长（秒）；None 从 t=0 开始升。",
        },
        "release": {
            "default": None,
            "doc": "回落段时长（秒）；None 一直降到 effect 结束。",
        },
        "easing": {
            "default": "smoothstep",
            "doc": "包络缓动名（同 fxkit.easing 的模式）。",
        },
    },
    "vignette": {
        "strength": {
            "default": 0.6,
            "doc": "暗角强度（0..1）。",
        },
        "radius": {
            "default": 0.65,
            "doc": "开始变暗的归一化半径（角点为 1）。",
        },
        "softness": {
            "default": 0.45,
            "doc": "暗角过渡带宽度（归一化单位）。",
        },
        "color": {
            "default": "#000000",
            "doc": "暗角颜色（#rrggbb 或 (r, g, b)）。",
        },
    },
    "grain": {
        "strength": {
            "default": 0.1,
            "doc": "颗粒噪声幅度（占满幅 0..1）。",
        },
        "seed": {
            "default": 0,
            "doc": "整数种子，与 ctx.frame_index 混合生成逐帧噪声。",
        },
        "colorful": {
            "default": False,
            "doc": "True 为独立 RGB 彩噪，False 为单色颗粒。",
        },
    },
    "rgb_split": {
        "amount_px": {
            "default": 4.0,
            "doc": "通道分离像素（R/B 反向错位）。",
        },
        "direction": {
            "default": "radial",
            "doc": "分离方向：radial / horizontal / vertical。",
        },
    },
    "glitch": {
        "intensity": {
            "default": 0.6,
            "doc": "故障强度（0..1）；0 关闭。",
        },
        "seed": {
            "default": 0,
            "doc": "整数种子，与 ctx.frame_index 决定逐帧故障状态。",
        },
        "band_height_px": {
            "default": 12.0,
            "doc": "水平撕裂带高度（像素）。",
        },
        "rgb_shift_px": {
            "default": 6.0,
            "doc": "RGB 水平错位峰值（像素）。",
        },
    },
    "soft_glow": {
        "radius_px": {
            "default": 12.0,
            "doc": "辉光模糊半径（像素）；<= 0 关闭。",
        },
        "strength": {
            "default": 0.5,
            "doc": "辉光滤色强度（0..1）。",
        },
        "threshold": {
            "default": 0.65,
            "doc": "起辉亮度阈值（0..1，按亮度百分比）。",
        },
    },
}


def _params(ctx: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(ctx, dict):
        return {}
    p = ctx.get("params")
    return p if isinstance(p, dict) else {}


def _opt(preset: str, p: dict[str, Any], key: str):
    val = p.get(key)
    if val is None:
        return _PRESET_PARAMS[preset][key]["default"]
    return val


def _duration(ctx: dict[str, Any]) -> float:
    if not isinstance(ctx, dict):
        return 0.0
    dur = float(ctx.get("duration") or 0.0)
    if dur > 0.0:
        return dur
    fps = float(ctx.get("fps") or 0.0)
    frames = int(ctx.get("effect_frame_count") or ctx.get("frame_count") or 0)
    if fps > 0.0 and frames > 0:
        return frames / fps
    return 0.0


def _ctx_index(ctx: dict[str, Any]) -> int:
    if not isinstance(ctx, dict):
        return 0
    val = ctx.get("frame_index")
    if val is None:
        val = ctx.get("effect_frame_index")
    try:
        return int(val or 0)
    except (TypeError, ValueError):
        return 0


def _center(value: Any) -> tuple[float, float]:
    if value is None:
        return (0.5, 0.5)
    if isinstance(value, (str, bytes)):
        raise TypeError(f"center 应为 [x, y] 归一化坐标，得到 {value!r}")
    try:
        cx, cy = value[0], value[1]
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError(
            f"center 应为 [x, y] 归一化坐标，得到 {value!r}"
        ) from exc
    return (float(cx), float(cy))


def _rng(seed: Any, *extra: Any) -> np.random.Generator:
    entropy = [int(seed) & 0xFFFFFFFF]
    for item in extra:
        entropy.append(int(item) & 0xFFFFFFFF)
    return np.random.default_rng(entropy)


def ripple(
    frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]
) -> np.ndarray:
    """径向水波纹折射：平滑包络内径向行波位移 + RGB 色散 + 波峰高光。"""
    p = _params(ctx)
    amp_px = float(_opt("ripple", p, "amplitude_px"))
    chroma_px = float(_opt("ripple", p, "chroma_px"))
    shimmer = float(_opt("ripple", p, "shimmer"))
    if amp_px <= 0.0 and chroma_px <= 0.0 and shimmer <= 0.0:
        return frame
    dur = _duration(ctx)
    if dur <= 0.0:
        return frame
    raw_peak = _opt("ripple", p, "peak_t")
    peak_t = dur * 0.55 if raw_peak is None else min(max(float(raw_peak), 0.0), dur)
    env = fxkit.envelope(t, dur, peak_t)
    if env <= 1e-4:
        return frame
    arr = np.asarray(frame)
    h, w = arr.shape[:2]
    scale = h / 1280.0
    cx_n, cy_n = _center(_opt("ripple", p, "center"))
    cx = cx_n * w
    cy = cy_n * h
    wavelength = float(_opt("ripple", p, "wavelength_px"))
    speed = float(_opt("ripple", p, "speed_hz"))
    falloff = max(1e-3, float(_opt("ripple", p, "falloff")))
    xx, yy = fxkit.coords(w, h)
    dxp = xx - cx
    dyp = yy - cy
    r = np.sqrt(dxp * dxp + dyp * dyp)
    rmax = math.hypot(w * 0.5, h * 0.5)
    weight = 0.30 + 0.70 * np.exp(-((r / (falloff * rmax)) ** 2))
    weight = weight * fxkit.smoothstep(0.0, 0.05 * rmax, r)
    amp = amp_px * scale * env
    wl = max(1.0, wavelength * scale)
    chroma = chroma_px * scale * env
    shimmer_amt = shimmer * env
    phase = (2.0 * math.pi) * (r / wl - speed * t)
    wave = np.sin(phase) * weight
    inv_r = 1.0 / np.maximum(r, 1e-3)
    uxw = (dxp * inv_r) * wave
    uyw = (dyp * inv_r) * wave
    if chroma == 0.0:
        warped = fxkit.warp(arr, uxw * amp, uyw * amp)
    else:
        dx_ch = np.stack(
            [uxw * (amp + chroma), uxw * amp, uxw * (amp - chroma)], axis=-1
        )
        dy_ch = np.stack(
            [uyw * (amp + chroma), uyw * amp, uyw * (amp - chroma)], axis=-1
        )
        warped = fxkit.warp(arr, dx_ch, dy_ch)
    if shimmer_amt > 0.0:
        crest = np.clip(np.sin(phase + 1.15), 0.0, 1.0) ** 3 * weight
        out = warped.astype(np.float32) + (crest * (shimmer_amt * 255.0))[..., None]
        return fxkit.to_uint8(out)
    return warped


def shake(frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]) -> np.ndarray:
    """确定性平滑抖动：多频正弦叠加的平移（可选旋转），由 seed 决定相位。"""
    p = _params(ctx)
    amp = float(_opt("shake", p, "amplitude_px"))
    rot_deg = float(_opt("shake", p, "rotation_deg"))
    if amp <= 0.0 and rot_deg <= 0.0:
        return frame
    freq = float(_opt("shake", p, "frequency_hz"))
    seed = int(_opt("shake", p, "seed") or 0)
    rng = _rng(seed, 0x51A4E)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=5)
    ang = 2.0 * math.pi * freq * float(t)
    tx = amp * (0.62 * math.sin(ang + ph[0]) + 0.38 * math.sin(1.73 * ang + ph[1]))
    ty = amp * (
        0.62 * math.sin(1.31 * ang + ph[2]) + 0.38 * math.sin(2.17 * ang + ph[3])
    )
    rot = rot_deg * (
        0.70 * math.sin(0.91 * ang + ph[4])
        + 0.30 * math.sin(1.57 * ang + ph[4] + 1.0)
    )
    arr = np.asarray(frame)
    if abs(rot) < 1e-6:
        return fxkit.warp(arr, -tx, -ty)
    h, w = arr.shape[:2]
    xx, yy = fxkit.coords(w, h)
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    th = math.radians(rot)
    cos_t = math.cos(th)
    sin_t = math.sin(th)
    ux = xx - cx - tx
    uy = yy - cy - ty
    map_x = cx + ux * cos_t + uy * sin_t
    map_y = cy - ux * sin_t + uy * cos_t
    return fxkit.remap(arr, map_x, map_y)


def zoom_pulse(
    frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]
) -> np.ndarray:
    """缩放脉冲：围绕 center 做 0→amount 的平滑放大（余弦脉冲，无边缘露底）。"""
    p = _params(ctx)
    amount = float(_opt("zoom_pulse", p, "amount"))
    if amount == 0.0:
        return frame
    phase = float(_opt("zoom_pulse", p, "phase"))
    raw_count = p.get("count")
    if raw_count is None:
        hz = float(_opt("zoom_pulse", p, "cycles_hz"))
    else:
        count = float(raw_count)
        if count == 0.0:
            return frame
        dur = _duration(ctx)
        hz = count / dur if dur > 0.0 else count
    wave = 0.5 - 0.5 * math.cos(2.0 * math.pi * (hz * float(t) + phase))
    factor = max(1e-3, 1.0 + amount * wave)
    if abs(factor - 1.0) < 1e-6:
        return frame
    center = _center(_opt("zoom_pulse", p, "center"))
    return fxkit.scale(frame, factor, center=center)


def flash(frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]) -> np.ndarray:
    """闪光：按 0→1→0 平滑包络把画面滤色到指定颜色（默认白色）。"""
    p = _params(ctx)
    strength = float(_opt("flash", p, "strength"))
    if strength <= 0.0:
        return frame
    dur = _duration(ctx)
    if dur <= 0.0:
        return frame
    raw_peak = _opt("flash", p, "peak_t")
    peak = dur * 0.5 if raw_peak is None else min(max(float(raw_peak), 0.0), dur)
    raw_attack = _opt("flash", p, "attack")
    raw_release = _opt("flash", p, "release")
    ease_mode = str(_opt("flash", p, "easing") or "smoothstep")
    env = fxkit.envelope(
        t,
        dur,
        peak,
        attack=None if raw_attack is None else float(raw_attack),
        release=None if raw_release is None else float(raw_release),
        mode=ease_mode,
    )
    if env <= 1e-4:
        return frame
    color = np.asarray(fxkit.parse_color(_opt("flash", p, "color")), dtype=np.float32)
    out = fxkit.blend_screen(
        np.asarray(frame, dtype=np.float32), color, min(1.0, env * strength)
    )
    return fxkit.to_uint8(out)


def vignette(
    frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]
) -> np.ndarray:
    """暗角：按径向遮罩把画面边缘向指定颜色压暗。"""
    p = _params(ctx)
    strength = float(_opt("vignette", p, "strength"))
    if strength <= 0.0:
        return frame
    radius = float(_opt("vignette", p, "radius"))
    softness = float(_opt("vignette", p, "softness"))
    color = np.asarray(
        fxkit.parse_color(_opt("vignette", p, "color")), dtype=np.float32
    )
    arr = np.asarray(frame)
    h, w = arr.shape[:2]
    mask = fxkit.vignette_mask(w, h, radius=radius, softness=softness)
    k = np.clip(mask * strength, 0.0, 1.0)[..., None]
    out = arr.astype(np.float32) * (1.0 - k) + color[None, None, :] * k
    return fxkit.to_uint8(out)


def grain(frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]) -> np.ndarray:
    """胶片颗粒：按 seed+frame_index 确定性的均匀噪声叠加（单色或彩色）。"""
    p = _params(ctx)
    strength = float(_opt("grain", p, "strength"))
    if strength <= 0.0:
        return frame
    seed = int(_opt("grain", p, "seed") or 0)
    colorful = bool(_opt("grain", p, "colorful"))
    idx = _ctx_index(ctx)
    eff_seed = ((seed & 0xFFFFFFFF) * 2654435761 + idx * 40503 + 17) & 0xFFFFFFFF
    arr = np.asarray(frame)
    h, w = arr.shape[:2]
    n = fxkit.noise(w, h, seed=eff_seed, channels=3 if colorful else 1)
    if n.ndim == 2:
        n = n[..., None]
    out = arr.astype(np.float32) + n * (strength * 255.0)
    return fxkit.to_uint8(out)


def rgb_split(
    frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]
) -> np.ndarray:
    """RGB 色散错位：R/B 通道按方向反向偏移（radial 为径向扩散/收缩）。"""
    p = _params(ctx)
    amount = float(_opt("rgb_split", p, "amount_px"))
    if amount == 0.0:
        return frame
    direction = str(_opt("rgb_split", p, "direction") or "radial").strip().lower()
    if direction not in _RGB_DIRECTIONS:
        raise ValueError(
            f"rgb_split.direction 未知：{direction!r}"
            f"（可选 {'/'.join(_RGB_DIRECTIONS)}）"
        )
    arr = np.asarray(frame)
    h, w = arr.shape[:2]
    if direction == "horizontal":
        dx_ch = np.array([-amount, 0.0, amount], dtype=np.float32)
        return fxkit.warp(arr, dx_ch, np.zeros(3, dtype=np.float32))
    if direction == "vertical":
        dy_ch = np.array([-amount, 0.0, amount], dtype=np.float32)
        return fxkit.warp(arr, np.zeros(3, dtype=np.float32), dy_ch)
    xx, yy = fxkit.coords(w, h)
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    ux = xx - cx
    uy = yy - cy
    rmax = max(1.0, math.hypot(cx, cy))
    inv = np.float32(amount / rmax)
    zeros = np.zeros_like(ux)
    dx_ch = np.stack([-ux * inv, zeros, ux * inv], axis=-1)
    dy_ch = np.stack([-uy * inv, zeros, uy * inv], axis=-1)
    return fxkit.warp(arr, dx_ch, dy_ch)


def glitch(frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]) -> np.ndarray:
    """故障撕裂：按 ctx.frame_index 确定性生成水平条带错位 + RGB 水平错位。"""
    p = _params(ctx)
    intensity = float(_opt("glitch", p, "intensity"))
    if intensity <= 0.0:
        return frame
    intensity = min(1.0, intensity)
    seed = int(_opt("glitch", p, "seed") or 0)
    band_raw = float(_opt("glitch", p, "band_height_px"))
    band_h = max(1, round(band_raw)) if band_raw > 0 else 1
    rgb_shift = max(0.0, float(_opt("glitch", p, "rgb_shift_px")))
    idx = _ctx_index(ctx)
    rng = _rng(seed, idx, 0x617C)
    arr = np.asarray(frame)
    h, w = arr.shape[:2]
    n_bands = (h + band_h - 1) // band_h
    active = rng.random(n_bands) < intensity
    if not bool(active.any()):
        active[int(rng.integers(0, n_bands))] = True
    signs = np.where(rng.random(n_bands) < 0.5, -1.0, 1.0)
    mags = rng.uniform(0.35, 1.0, n_bands)
    max_shift = intensity * max(4.0, rgb_shift * 3.0)
    offsets = np.where(active, signs * mags * max_shift, 0.0).astype(np.float32)
    row_dx = np.repeat(offsets, band_h)[:h]
    shift = np.float32(rgb_shift * intensity)
    dx = np.empty((h, w, 3), dtype=np.float32)
    dx[..., 0] = row_dx[:, None] - shift
    dx[..., 1] = row_dx[:, None]
    dx[..., 2] = row_dx[:, None] + shift
    return fxkit.warp(arr, dx, 0.0)


def _box_pass(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    n = arr.shape[axis]
    if n <= 1 or radius <= 0:
        return arr.astype(np.float32, copy=True)
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(arr, pad, mode="edge")
    cs = np.cumsum(padded, axis=axis, dtype=np.float32)
    zshape = list(cs.shape)
    zshape[axis] = 1
    cs = np.concatenate([np.zeros(zshape, dtype=np.float32), cs], axis=axis)
    hi = np.take(cs, np.arange(2 * radius + 1, 2 * radius + 1 + n), axis=axis)
    lo = np.take(cs, np.arange(0, n), axis=axis)
    out = (hi - lo) * np.float32(1.0 / (2 * radius + 1))
    return out.astype(np.float32)


def _soft_blur(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return arr.astype(np.float32, copy=True)
    out = arr.astype(np.float32, copy=True)
    for _ in range(2):
        out = _box_pass(out, radius, 0)
        out = _box_pass(out, radius, 1)
    return out


def soft_glow(
    frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]
) -> np.ndarray:
    """柔光：提取高于阈值的亮部，盒式模糊成柔光层后滤色叠回画面。"""
    p = _params(ctx)
    strength = float(_opt("soft_glow", p, "strength"))
    if strength <= 0.0:
        return frame
    radius = float(_opt("soft_glow", p, "radius_px"))
    threshold = float(_opt("soft_glow", p, "threshold"))
    if threshold >= 1.0 or radius <= 0.0:
        return frame
    arr = np.asarray(frame)
    f = arr.astype(np.float32)
    lum = (0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]) / 255.0
    t0 = max(0.0, threshold)
    mask = np.clip((lum - t0) / max(1e-3, 1.0 - t0), 0.0, 1.0)
    if float(mask.max()) <= 0.0:
        return frame
    bright = f * mask[..., None]
    glow = _soft_blur(bright, round(radius)) * strength
    if float(glow.max()) <= 1e-4:
        return frame
    return fxkit.to_uint8(fxkit.blend_screen(f, glow, 1.0))


PRESETS: dict[str, dict[str, Any]] = {
    "ripple": {
        "summary": "径向水波纹折射：平滑包络内径向行波位移 + RGB 色散 + 波峰高光。",
        "params": _PRESET_PARAMS["ripple"],
        "fn": ripple,
    },
    "shake": {
        "summary": "确定性平滑抖动：多频正弦叠加的平移抖动，可选轻微旋转。",
        "params": _PRESET_PARAMS["shake"],
        "fn": shake,
    },
    "zoom_pulse": {
        "summary": "缩放脉冲：围绕中心平滑放大再回落的余弦脉冲。",
        "params": _PRESET_PARAMS["zoom_pulse"],
        "fn": zoom_pulse,
    },
    "flash": {
        "summary": "闪光：按 0→1→0 平滑包络把画面滤色到指定颜色。",
        "params": _PRESET_PARAMS["flash"],
        "fn": flash,
    },
    "vignette": {
        "summary": "暗角：径向遮罩把画面边缘压暗/着色。",
        "params": _PRESET_PARAMS["vignette"],
        "fn": vignette,
    },
    "grain": {
        "summary": "胶片颗粒：确定性逐帧均匀噪声（单色或彩色）。",
        "params": _PRESET_PARAMS["grain"],
        "fn": grain,
    },
    "rgb_split": {
        "summary": "RGB 色散错位：R/B 通道反向偏移（径向/水平/垂直）。",
        "params": _PRESET_PARAMS["rgb_split"],
        "fn": rgb_split,
    },
    "glitch": {
        "summary": "故障撕裂：逐帧水平条带错位 + RGB 水平错位（由 frame_index 决定）。",
        "params": _PRESET_PARAMS["glitch"],
        "fn": glitch,
    },
    "soft_glow": {
        "summary": "柔光：亮部阈值提取 + 柔化模糊 + 滤色叠回。",
        "params": _PRESET_PARAMS["soft_glow"],
        "fn": soft_glow,
    },
}


def get_preset(name: str) -> dict[str, Any]:
    """按名称取预设定义 {summary, params, fn}；未知名称抛 KeyError 并列出可选预设。"""
    key = str(name).strip().lower().replace("-", "_")
    if key not in PRESETS:
        raise KeyError(f"未知特效预设 {name!r}（可选 {'/'.join(PRESETS)}）")
    return PRESETS[key]


__all__ = [
    "PRESETS",
    "flash",
    "get_preset",
    "glitch",
    "grain",
    "rgb_split",
    "ripple",
    "shake",
    "soft_glow",
    "vignette",
    "zoom_pulse",
]
