"""通用后期特效：重叠转场 + 段内逐帧效果（内建 + 自定义插件）。

计划里的两种写法（旧字符串 additive 转场保持兼容）：

1. 重叠转场（transition_after 为对象）：两段在时间线上真实重叠 overlap 秒，
   A 尾窗口与 B 头窗口逐帧合成，成片总时长相应缩短：
       {"transition_after": {"overlap": 0.5, "effect": "dissolve"}}
       {"transition_after": {"overlap": 0.5, "effect": "slide", "direction": "left"}}
       {"transition_after": {"overlap": 0.6, "effect": {"type": "shrink_swap", "params": {...}}}}

2. 段内逐帧效果（每段可选 effects 列表，start_t/end_t 相对该段源入点秒数）：
       "effects": [{"type": "mask_focus", "start_t": 0.0, "end_t": 1.2,
                    "params": {"shape": "heart", "keyframes": [...], ...}}]

内建效果：
- 转场：dissolve（叠化）、slide（整屏滑动）、wipe（羽化划像）、shrink_swap（圆角小卡互换）
- 段内：mask_focus（心形/圆/椭圆/矩形/圆角矩形/文字/图片蒙版聚焦，带关键帧、
  keyframe_mode=per_segment|global|continuous 关键帧缓动、淡入淡出、圈外压暗/着色、
  暖金光晕、内描边、呼吸脉冲）
- 段内：planar_replace（把海报图片透视贴到移动/倾斜的四角四边形：track JSON
  指定每帧 quad，支持 4 个 [x,y] 角点数组 [[x,y]×4] 或 8 个数字扁平数组
  [x1,y1,x2,y2,x3,y3,x4,y4] 两种等价写法（亦可为 numpy 数组）；quad 须构成凸四边形，
  角点可写任意循环/顺逆顺序，校验时统一归一化为 TL→TR→BR→BL 左上→右上→右下→左下；
  凹陷/自交/共线在 lint/预检即报错。省略 track 时用自动色键跟踪，默认
  key_color=#008000、hue_range=45、min_saturation=0.25、min_value=0.25、
  min_area_fraction=0.001、smooth_window=5；最大连通域面积占帧比例低于
  min_area_fraction 的噪点视为未检出（缺失帧插值/透传）。支持 expand/feather/
  background/fit/padding/image_offset/frame_offset；RGBA 透明度与背景透明处原样透传）

自定义插件：{"type": "custom", "params": {"module": "fx.py", "callable": "apply", ...}}
module 相对计划目录（.py 文件）或已安装模块名；转场回调 fn(out_frame, in_frame, u, ctx)
返回 RGB uint8 同尺寸帧；段内回调 fn(frame, t, u, ctx) 返回同尺寸帧。
段内预设简写：{"type": "custom", "params": {"preset": "ripple", "amplitude_px": 12}}
（无需 module/callable）自动规范为 module="cutlens.fxpresets"、callable=预设名，
其余键原样进 ctx["params"] 传给预设函数；preset 与 module/callable 互斥。
module 指向 cutlens.fxpresets（预设简写或显式 module+callable）时，预检/加载会按
fxpresets 参数模式校验类型/范围/枚举（未知参数列可用列表），错误即 EffectError；
自写 module/callable 插件不做此校验。
自定义插件会在渲染时执行本地 Python 代码，只应运行可信的计划。
"""

from __future__ import annotations

import bisect
import importlib
import importlib.util
import itertools
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont

TRANSITION_TYPES = ("dissolve", "slide", "wipe", "shrink_swap")
SEGMENT_TYPES = ("mask_focus", "planar_replace")
TRANSITION_ALIASES = {"crossfade": "dissolve", "push": "slide", "shrink": "shrink_swap"}
SEGMENT_ALIASES: dict[str, str] = {}
EASINGS = ("linear", "smoothstep", "ease_in_out", "ease_out", "ease_in")
KEYFRAME_MODES = ("per_segment", "global", "continuous")
_KEYFRAME_MODE_ALIASES = {"segment": "per_segment"}
MASK_SHAPES = ("circle", "ellipse", "rect", "rounded_rect", "heart", "text", "image")
DIRECTIONS = ("left", "right", "up", "down")
PLANAR_FITS = ("contain", "cover", "stretch")

_DEFAULT_RADIUS_PX = 28.0
_DEFAULT_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)


class EffectError(ValueError):
    """特效规格/插件错误（消息面向计划作者，可直接行动）。"""


@dataclass(frozen=True)
class EffectSpec:
    type: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "params": dict(self.params)}


@dataclass(frozen=True)
class OverlapSpec:
    overlap: float
    effect: EffectSpec

    def to_dict(self) -> dict[str, Any]:
        return {"overlap": round(self.overlap, 6), "effect": self.effect.to_dict()}


@dataclass(frozen=True)
class SegmentEffect:
    start_t: float
    end_t: float | None
    effect: EffectSpec

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_t": round(self.start_t, 6),
            "end_t": round(self.end_t, 6) if self.end_t is not None else None,
            "effect": self.effect.to_dict(),
        }


# ---------------------------------------------------------------------------
# 规范化与校验
# ---------------------------------------------------------------------------


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num(
    v: Any,
    what: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    lo_open: bool = False,
) -> float:
    if not _is_number(v) or not math.isfinite(float(v)):
        raise EffectError(f"{what} 必须是有限数字（当前 {v!r}）")
    f = float(v)
    if lo is not None and (f <= lo if lo_open else f < lo):
        raise EffectError(f"{what} 必须{'大于' if lo_open else '不小于'} {lo:g}（当前 {f:g}）")
    if hi is not None and f > hi:
        raise EffectError(f"{what} 不能超过 {hi:g}（当前 {f:g}）")
    return f


def _check_keys(params: dict[str, Any], allowed: set[str], what: str) -> None:
    unknown = sorted(k for k in params if k not in allowed)
    if unknown:
        raise EffectError(
            f"{what} 不支持的参数：{', '.join(unknown)}（可用：{', '.join(sorted(allowed))}）"
        )


def _color(v: Any, what: str) -> tuple[int, int, int]:
    if isinstance(v, str):
        try:
            rgb = ImageColor.getrgb(v.strip())
        except ValueError as e:
            raise EffectError(f"{what} 不是合法颜色：{v!r}（用 #rrggbb 或颜色名）") from e
        return int(rgb[0]), int(rgb[1]), int(rgb[2])
    if isinstance(v, (list, tuple)) and len(v) == 3:
        vals = []
        for x in v:
            vals.append(int(_num(x, what, lo=0, hi=255)))
        return vals[0], vals[1], vals[2]
    raise EffectError(f"{what} 必须是 #rrggbb / 颜色名 / [r,g,b]（当前 {v!r}）")


def _color_hex(v: Any, what: str) -> str:
    r, g, b = _color(v, what)
    return f"#{r:02x}{g:02x}{b:02x}"


def _validate_common(params: dict[str, Any], what: str, allowed: set[str]) -> dict[str, Any]:
    p = dict(params)
    _check_keys(p, allowed, what)
    if "easing" in p:
        e = str(p["easing"]).strip().lower()
        if e not in EASINGS:
            raise EffectError(f"{what}.easing 未知：{p['easing']!r}（可选 {'/'.join(EASINGS)}）")
        p["easing"] = e
    if "direction" in p:
        d = str(p["direction"]).strip().lower()
        if d not in DIRECTIONS:
            raise EffectError(
                f"{what}.direction 未知：{p['direction']!r}（可选 {'/'.join(DIRECTIONS)}）"
            )
        p["direction"] = d
    for key in ("shadow_px", "motion_blur", "radius", "shadow_blur", "rim_px"):
        if key in p:
            p[key] = _num(p[key], f"{what}.{key}", lo=0)
    for key in ("shadow_strength", "rim_strength", "vignette"):
        if key in p:
            p[key] = _num(p[key], f"{what}.{key}", lo=0, hi=1)
    for key in ("shadow_color", "rim_color", "bg"):
        if key in p:
            p[key] = _color_hex(p[key], f"{what}.{key}")
    if "feather" in p:
        p["feather"] = _num(p["feather"], f"{what}.feather", lo=0, hi=1)
    return p


def _validate_transition_builtin(kind: str, params: dict[str, Any]) -> dict[str, Any]:
    what = f"转场 {kind}"
    if kind == "dissolve":
        return _validate_common(params, what, {"easing"})
    if kind == "slide":
        p = _validate_common(
            params,
            what,
            {"direction", "easing", "shadow_px", "shadow_strength", "shadow_color", "motion_blur"},
        )
        if "motion_blur" in p and float(p["motion_blur"]) > 16:
            raise EffectError(f"{what}.motion_blur 最多 16 帧")
        return p
    if kind == "wipe":
        return _validate_common(params, what, {"direction", "easing", "feather"})
    if kind == "shrink_swap":
        p = _validate_common(
            params,
            what,
            {
                "easing",
                "min_scale",
                "slot_span",
                "arc",
                "radius",
                "shadow_px",
                "shadow_strength",
                "shadow_blur",
                "shadow_color",
                "rim_px",
                "rim_strength",
                "rim_color",
                "bg",
                "vignette",
            },
        )
        if "min_scale" in p:
            p["min_scale"] = _num(p["min_scale"], f"{what}.min_scale", lo=0.1, hi=1.0)
        if "slot_span" in p:
            p["slot_span"] = _num(p["slot_span"], f"{what}.slot_span", lo=0.0, hi=0.5)
        if "arc" in p:
            p["arc"] = _num(p["arc"], f"{what}.arc", lo=0.0, hi=0.5)
        return p
    raise EffectError(f"未知转场类型：{kind}")


def _validate_mask_keyframes(
    kfs: Any, what: str, width: float, center: list[float], height: float | None
) -> list[dict[str, Any]]:
    if not isinstance(kfs, list) or not kfs:
        raise EffectError(f"{what}.keyframes 必须是非空数组")
    out: list[dict[str, Any]] = []
    for j, kf in enumerate(kfs):
        if not isinstance(kf, dict):
            raise EffectError(f"{what}.keyframes[{j}] 必须是对象")
        _check_keys(
            kf,
            {"t", "width", "height", "center", "scale"},
            f"{what}.keyframes[{j}]",
        )
        if "t" not in kf:
            raise EffectError(f"{what}.keyframes[{j}] 缺少 t（相对效果起点秒数）")
        t = _num(kf["t"], f"{what}.keyframes[{j}].t", lo=0)
        w = width
        if "scale" in kf:
            sc = _num(kf["scale"], f"{what}.keyframes[{j}].scale", lo=0.01, lo_open=True)
            w = width * sc
        if "width" in kf:
            w = _num(kf["width"], f"{what}.keyframes[{j}].width", lo=0.01, lo_open=True)
            if w > 2:
                raise EffectError(f"{what}.keyframes[{j}].width 是画布宽度比例（如 0.6），不是像素")
        h = height
        if "height" in kf:
            h = _num(kf["height"], f"{what}.keyframes[{j}].height", lo=0.01, lo_open=True)
            if h > 2:
                raise EffectError(f"{what}.keyframes[{j}].height 是画布高度比例（如 0.6），不是像素")
        c = center
        if "center" in kf:
            c = _validate_center(kf["center"], f"{what}.keyframes[{j}].center")
        out.append({"t": t, "width": w, "height": h, "center": [c[0], c[1]]})
    out.sort(key=lambda x: x["t"])
    return out


def _validate_center(v: Any, what: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise EffectError(f"{what} 必须是 [x, y]（画布归一化坐标 0~1，可略超出边缘）")
    return [
        _num(v[0], f"{what}[0]", lo=-1.0, hi=2.0),
        _num(v[1], f"{what}[1]", lo=-1.0, hi=2.0),
    ]


def _validate_mask_focus(params: dict[str, Any]) -> dict[str, Any]:
    what = "段内效果 mask_focus"
    allowed = {
        "shape",
        "easing",
        "width",
        "height",
        "center",
        "keyframes",
        "keyframe_mode",
        "keyframe_easing",
        "fade_in",
        "fade_out",
        "feather",
        "outside_opacity",
        "outside_color",
        "halo_color",
        "halo_blur",
        "halo_strength",
        "rim_color",
        "rim_blur",
        "rim_strength",
        "pulse",
        "invert",
        "strength",
        "text",
        "font",
        "font_size",
        "line_spacing",
        "image",
        "radius",
    }
    p = dict(params)
    _check_keys(p, allowed, what)
    shape = str(p.get("shape", "circle")).strip().lower()
    if shape not in MASK_SHAPES:
        raise EffectError(f"{what}.shape 未知：{p.get('shape')!r}（可选 {'/'.join(MASK_SHAPES)}）")
    p["shape"] = shape
    easing = str(p.get("easing", "smoothstep")).strip().lower()
    if easing not in EASINGS:
        raise EffectError(f"{what}.easing 未知：{p.get('easing')!r}（可选 {'/'.join(EASINGS)}）")
    p["easing"] = easing
    if "keyframe_mode" in p or "keyframe_easing" in p:
        if "keyframe_mode" in p and "keyframe_easing" in p:
            m1 = _normalize_keyframe_mode(p["keyframe_mode"], what)
            m2 = _normalize_keyframe_mode(p["keyframe_easing"], what)
            if m1 != m2:
                raise EffectError(
                    f"{what}: keyframe_mode={m1!r} 与 keyframe_easing={m2!r} 冲突，只保留一个"
                )
            p["keyframe_mode"] = m1
        elif "keyframe_easing" in p:
            p["keyframe_mode"] = _normalize_keyframe_mode(p["keyframe_easing"], what)
        else:
            p["keyframe_mode"] = _normalize_keyframe_mode(p["keyframe_mode"], what)
        p.pop("keyframe_easing", None)
    width = _num(p.get("width", 0.5), f"{what}.width", lo=0.01, lo_open=True)
    if width > 2:
        raise EffectError(f"{what}.width 是画布宽度比例（如 0.5），不是像素")
    center = _validate_center(p.get("center", [0.5, 0.5]), f"{what}.center")
    height: float | None = None
    if p.get("height") is not None:
        height = _num(p["height"], f"{what}.height", lo=0.01, lo_open=True)
        if height > 2:
            raise EffectError(f"{what}.height 是画布高度比例（如 0.6），不是像素")
    if p.get("keyframes") is not None:
        p["keyframes"] = _validate_mask_keyframes(p["keyframes"], what, width, center, height)
    p["width"] = width
    p["center"] = center
    if height is not None:
        p["height"] = height
    for key in ("fade_in", "fade_out", "feather", "halo_blur", "rim_blur", "font_size", "line_spacing"):
        if key in p:
            p[key] = _num(p[key], f"{what}.{key}", lo=0)
    for key in ("halo_strength", "rim_strength", "strength"):
        if key in p:
            p[key] = _num(p[key], f"{what}.{key}", lo=0, hi=1)
    if "outside_opacity" in p:
        p["outside_opacity"] = _num(p["outside_opacity"], f"{what}.outside_opacity", lo=0, hi=1)
    for key in ("outside_color", "halo_color", "rim_color"):
        if key in p:
            p[key] = _color_hex(p[key], f"{what}.{key}")
    if "radius" in p:
        p["radius"] = _num(p["radius"], f"{what}.radius", lo=0)
    if "invert" in p and not isinstance(p["invert"], bool):
        raise EffectError(f"{what}.invert 必须是 true/false")
    if "pulse" in p:
        pu = p["pulse"]
        if not isinstance(pu, dict):
            raise EffectError(f"{what}.pulse 必须是对象 {{amount, hz, phase}}")
        _check_keys(pu, {"amount", "hz", "phase"}, f"{what}.pulse")
        pulse = {
            "amount": _num(pu.get("amount", 0.03), f"{what}.pulse.amount", lo=0, hi=0.5),
            "hz": _num(pu.get("hz", 1.6), f"{what}.pulse.hz", lo=0, hi=20),
            "phase": _num(pu.get("phase", 0.0), f"{what}.pulse.phase"),
        }
        p["pulse"] = pulse
    if shape == "text":
        if not str(p.get("text") or "").strip():
            raise EffectError(f"{what}: shape=text 需要非空 text（可用 \\n 换行）")
        if "font" in p:
            p["font"] = str(p["font"])
    if shape == "image":
        if not str(p.get("image") or "").strip():
            raise EffectError(f"{what}: shape=image 需要 image 路径（相对计划目录）")
        p["image"] = str(p["image"])
    return p


def _validate_int(
    v: Any, what: str, *, lo: int | None = None, hi: int | None = None
) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise EffectError(f"{what} 必须是整数（当前 {v!r}）")
    if lo is not None and v < lo:
        raise EffectError(f"{what} 必须不小于 {lo}（当前 {v}）")
    if hi is not None and v > hi:
        raise EffectError(f"{what} 不能超过 {hi}（当前 {v}）")
    return int(v)


def _validate_planar_replace(params: dict[str, Any]) -> dict[str, Any]:
    what = "段内效果 planar_replace"
    allowed = {
        "image",
        "track",
        "frame_offset",
        "expand",
        "feather",
        "background",
        "fit",
        "padding",
        "image_offset",
        "key_color",
        "hue_range",
        "min_saturation",
        "min_value",
        "min_area_fraction",
        "smooth_window",
    }
    p = dict(params)
    _check_keys(p, allowed, what)
    image = p.get("image")
    if not isinstance(image, str) or not image.strip():
        raise EffectError(f"{what} 需要 image 路径（相对计划目录的 PNG/JPG）：{image!r}")
    p["image"] = image.strip()
    if "track" in p and p["track"] is not None:
        track = p["track"]
        if not isinstance(track, str) or not track.strip():
            raise EffectError(f"{what}.track 必须是 JSON 文件路径字符串（当前 {track!r}）")
        p["track"] = track.strip()
    else:
        p["track"] = None
    p["frame_offset"] = _validate_int(p.get("frame_offset", 0), f"{what}.frame_offset")
    p["expand"] = _num(p.get("expand", 1.0), f"{what}.expand", lo=0.0, lo_open=True, hi=100.0)
    p["feather"] = _num(p.get("feather", 1.0), f"{what}.feather", lo=0.0)
    bg = p.get("background")
    if bg is None:
        p["background"] = None
    elif isinstance(bg, (list, tuple)):
        if len(bg) != 2:
            raise EffectError(
                f"{what}.background 渐变色必须是 [top_hex, bottom_hex] 两个颜色（当前 {bg!r}）"
            )
        p["background"] = [
            _color_hex(bg[0], f"{what}.background[0]"),
            _color_hex(bg[1], f"{what}.background[1]"),
        ]
    else:
        p["background"] = _color_hex(bg, f"{what}.background")
    fit = str(p.get("fit", "contain")).strip().lower()
    if fit not in PLANAR_FITS:
        raise EffectError(
            f"{what}.fit 未知：{p.get('fit')!r}（可选 {'/'.join(PLANAR_FITS)}）"
        )
    p["fit"] = fit
    p["padding"] = _num(p.get("padding", 0.02), f"{what}.padding", lo=0.0, hi=0.45)
    offs = p.get("image_offset", [0.0, 0.0])
    if not isinstance(offs, (list, tuple)) or len(offs) != 2:
        raise EffectError(f"{what}.image_offset 必须是 [dx, dy]（当前 {offs!r}）")
    p["image_offset"] = [
        _num(offs[0], f"{what}.image_offset[0]", lo=-1.0, hi=1.0),
        _num(offs[1], f"{what}.image_offset[1]", lo=-1.0, hi=1.0),
    ]
    p["key_color"] = _color_hex(p.get("key_color", "green"), f"{what}.key_color")
    p["hue_range"] = _num(
        p.get("hue_range", 45.0), f"{what}.hue_range", lo=0.0, lo_open=True, hi=180.0
    )
    p["min_saturation"] = _num(
        p.get("min_saturation", 0.25), f"{what}.min_saturation", lo=0.0, hi=1.0
    )
    p["min_value"] = _num(p.get("min_value", 0.25), f"{what}.min_value", lo=0.0, hi=1.0)
    p["min_area_fraction"] = _num(
        p.get("min_area_fraction", 0.001), f"{what}.min_area_fraction", lo=0.0, hi=1.0
    )
    p["smooth_window"] = _validate_int(
        p.get("smooth_window", 5), f"{what}.smooth_window", lo=1, hi=999
    )
    return p


def normalize_effect_spec(
    raw: Any, *, kind: str, what: str = "特效"
) -> EffectSpec:
    """把字符串或对象规范成 EffectSpec；kind 为 transition / segment。"""
    if isinstance(raw, EffectSpec):
        etype, params = raw.type, dict(raw.params)
    elif isinstance(raw, str):
        etype, params = raw.strip().lower(), {}
    elif isinstance(raw, dict):
        type_val = raw.get("type", raw.get("effect"))
        if not isinstance(type_val, str) or not type_val.strip():
            raise EffectError(f"{what} 缺少 type（字符串）")
        etype = type_val.strip().lower()
        params = raw.get("params")
        if params is None:
            params = {k: v for k, v in raw.items() if k not in ("type", "effect", "params")}
        elif not isinstance(params, dict):
            raise EffectError(f"{what}.params 必须是对象")
        else:
            merged = {k: v for k, v in raw.items() if k not in ("type", "effect", "params")}
            merged.update(params)
            params = merged
    else:
        raise EffectError(f"{what} 必须是字符串或对象（当前 {raw!r}）")
    etype = etype.strip().lower()
    if not isinstance(params, dict):
        raise EffectError(f"{what}.params 必须是对象")
    if kind == "transition":
        etype = TRANSITION_ALIASES.get(etype, etype)
        if etype == "custom":
            return _normalize_custom(params, what, kind="transition")
        if etype not in TRANSITION_TYPES:
            raise EffectError(
                f"{what}: 未知转场类型 {etype!r}（内建：{'/'.join(TRANSITION_TYPES)}；"
                "自定义用 custom）"
            )
        return EffectSpec(etype, _validate_transition_builtin(etype, params))
    if kind == "segment":
        etype = SEGMENT_ALIASES.get(etype, etype)
        if etype == "custom":
            return _normalize_custom(params, what, kind="segment")
        if etype not in SEGMENT_TYPES:
            raise EffectError(
                f"{what}: 未知段内效果类型 {etype!r}（内建：{'/'.join(SEGMENT_TYPES)}；"
                "自定义用 custom）"
            )
        if etype == "planar_replace":
            return EffectSpec(etype, _validate_planar_replace(params))
        return EffectSpec(etype, _validate_mask_focus(params))
    raise EffectError(f"未知特效种类：{kind}")


_PRESET_MODULE = "cutlens.fxpresets"


def _normalize_preset_name(preset: Any, what: str) -> str:
    from cutlens.fxpresets import PRESETS

    names = "/".join(PRESETS)
    if not isinstance(preset, str) or not preset.strip():
        raise EffectError(f"{what}: custom 的 params.preset 必须是非空预设名（可选 {names}）")
    key = preset.strip().lower().replace("-", "_")
    if key not in PRESETS:
        raise EffectError(
            f"{what}: 未知特效预设 {preset!r}（可选 {names}；"
            "查看参数用 cutlens fx list）"
        )
    return key


def _normalize_custom(
    params: dict[str, Any], what: str, *, kind: str = "segment"
) -> EffectSpec:
    p = dict(params)
    module = p.get("module")
    preset = p.get("preset")
    if preset is not None:
        has_module = (isinstance(module, str) and bool(module.strip())) or (
            module is not None and not isinstance(module, str)
        )
        if has_module:
            raise EffectError(
                f"{what}: custom 的 params.preset 不能与 params.module 同时写"
                "（preset 是简写，自动用 cutlens.fxpresets；二选一）"
            )
        fn_override = p.get("callable")
        if fn_override is not None and not (
            isinstance(fn_override, str) and not fn_override.strip()
        ):
            raise EffectError(
                f"{what}: custom 的 params.preset 不能与 params.callable 同时写"
                "（callable 固定为预设名，如 preset=ripple → callable=ripple）"
            )
        if kind != "segment":
            raise EffectError(
                f"{what}: params.preset 仅用于段内 effects（fxpresets 为段内特效）；"
                "转场 custom 请写 params.module/callable"
            )
        preset_name = _normalize_preset_name(preset, what)
        p.pop("preset", None)
        p.pop("callable", None)
        p["module"] = _PRESET_MODULE
        p["callable"] = preset_name
        return EffectSpec("custom", p)
    if not isinstance(module, str) or not module.strip():
        raise EffectError(
            f"{what}: custom 需要 params.module（相对计划目录的 .py 文件或模块名）"
            "或 params.preset（现成预设，cutlens fx list 查看）"
        )
    fn_name = p.get("callable", "apply")
    if not isinstance(fn_name, str) or not fn_name.strip():
        raise EffectError(f"{what}: custom 的 params.callable 必须是非空字符串")
    p["module"] = module.strip()
    p["callable"] = fn_name.strip()
    return EffectSpec("custom", p)


def _custom_spec_with_preset(
    effect: EffectSpec, *, kind: str, what: str = "自定义特效"
) -> EffectSpec:
    """兼容未经 normalize_effect_spec 的 EffectSpec(preset=...)：就地解析成 fxpresets。"""
    if effect.type == "custom" and effect.params.get("preset") is not None:
        return _normalize_custom(dict(effect.params), what, kind=kind)
    return effect


def normalize_overlap_spec(raw: Any, *, index: int) -> OverlapSpec:
    """解析对象形式的 transition_after（重叠转场）。"""
    what = f"segments[{index}].transition_after"
    if not isinstance(raw, dict):
        raise EffectError(
            f"{what} 必须是对象（重叠转场，如 {{\"overlap\": 0.5, \"effect\": \"dissolve\"}}）；"
            "素材 id 字符串仍按旧版插入转场处理"
        )
    ov_raw = raw.get("overlap", raw.get("duration"))
    if ov_raw is None:
        raise EffectError(f"{what} 缺少 overlap（与下一段的重叠秒数，>0）")
    overlap = _num(ov_raw, f"{what}.overlap", lo=0.0, lo_open=True)
    eff_raw: Any
    if "effect" in raw:
        eff_raw = raw["effect"]
    else:
        eff_raw = "dissolve"
    # effect 可以是字符串，或 {"type": ..., "params": {...}}；顶层其他键作为 effect 参数
    eff_params: dict[str, Any] = {}
    if isinstance(eff_raw, dict):
        block = eff_raw.get("params")
        if block is not None and not isinstance(block, dict):
            raise EffectError(f"{what}.effect.params 必须是对象")
        eff_params.update(block or {})
        for k, v in eff_raw.items():
            if k not in ("type", "effect", "params"):
                eff_params[k] = v
        eff_type = eff_raw.get("type", eff_raw.get("effect"))
        for k, v in raw.items():
            if k not in ("overlap", "duration", "effect", "params"):
                eff_params.setdefault(k, v)
        try:
            eff = normalize_effect_spec(
                {"type": eff_type, "params": eff_params}, kind="transition", what=f"{what}.effect"
            )
        except EffectError as e:
            raise EffectError(f"{what} 无效：{e}") from e
    elif isinstance(eff_raw, str):
        for k, v in raw.items():
            if k not in ("overlap", "duration", "effect", "params"):
                eff_params[k] = v
        if isinstance(raw.get("params"), dict):
            eff_params.update(raw["params"])
        elif raw.get("params") is not None:
            raise EffectError(f"{what}.params 必须是对象")
        try:
            eff = normalize_effect_spec(
                {"type": eff_raw, "params": eff_params}, kind="transition", what=f"{what}.effect"
            )
        except EffectError as e:
            raise EffectError(f"{what} 无效：{e}") from e
    else:
        raise EffectError(f"{what}.effect 必须是字符串或对象")
    return OverlapSpec(overlap=overlap, effect=eff)


def normalize_segment_effects(raw: Any, *, index: int) -> list[SegmentEffect]:
    """解析段内 effects 列表（start_t/end_t 相对该段源入点秒数）。"""
    what = f"segments[{index}].effects"
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise EffectError(f"{what} 必须是数组")
    out: list[SegmentEffect] = []
    for j, item in enumerate(raw):
        w = f"{what}[{j}]"
        if not isinstance(item, dict):
            raise EffectError(f"{w} 必须是对象（含 type/start_t/可选 end_t/params）")
        if "start_t" not in item:
            raise EffectError(f"{w} 缺少 start_t（相对段起点的秒数）")
        start = _num(item["start_t"], f"{w}.start_t", lo=0)
        end: float | None = None
        if item.get("end_t") is not None:
            end = _num(item["end_t"], f"{w}.end_t", lo=0)
            if end <= start:
                raise EffectError(f"{w}.end_t 必须大于 start_t（当前 {end:g} <= {start:g}）")
        params = item.get("params")
        if params is not None and not isinstance(params, dict):
            raise EffectError(f"{w}.params 必须是对象")
        merged = {k: v for k, v in item.items() if k not in ("type", "start_t", "end_t", "params", "effect")}
        eff_block = item.get("effect")
        if eff_block is not None:
            # effect 块里写 type/params；顶层 params 覆盖其 params
            block = dict(eff_block) if isinstance(eff_block, dict) else {"type": eff_block}
            inner_params = dict(block.get("params") or {})
            for k, v in block.items():
                if k not in ("type", "params"):
                    inner_params.setdefault(k, v)
            inner_params.update(merged)
            inner_params.update(params or {})
            eff_raw = {"type": block.get("type"), "params": inner_params}
        else:
            if "type" not in item:
                raise EffectError(f"{w} 缺少 type")
            merged.update(params or {})
            eff_raw = {"type": item["type"], "params": merged}
        try:
            eff = normalize_effect_spec(eff_raw, kind="segment", what=f"{w}.effect")
        except EffectError as e:
            raise EffectError(f"{w} 无效：{e}") from e
        out.append(SegmentEffect(start_t=start, end_t=end, effect=eff))
    return out


# ---------------------------------------------------------------------------
# 自定义插件加载
# ---------------------------------------------------------------------------

_MODULE_CACHE: dict[str, tuple[float, Any]] = {}


def resolve_plan_file(rel: str, plan_dir: Path | None, what: str) -> Path:
    p = Path(rel)
    if not p.is_absolute():
        if plan_dir is None:
            raise EffectError(f"{what} 使用相对路径 {rel!r}，但计划路径未知（请检查 plan_path）")
        p = plan_dir / p
    return p


def _load_module(module: str, plan_dir: Path | None) -> Any:
    """按相对 .py 文件加载（相对计划目录）或按模块名导入；缓存按 mtime 失效。"""
    p = Path(module)
    looks_file = p.is_absolute() or p.suffix.lower() == ".py" or "/" in module or "\\" in module
    path: Path | None = None
    if looks_file:
        if p.is_absolute():
            path = p
        elif plan_dir is None:
            raise EffectError(
                f"自定义特效模块 {module!r} 使用相对路径，但计划路径未知（请通过 --plan 或 plan_path 指定）"
            )
        else:
            path = plan_dir / p
    elif plan_dir is not None:
        cand = plan_dir / (module.replace(".", "/") + ".py")
        if cand.is_file():
            path = cand
        else:
            local_pkg = plan_dir / module.replace(".", "/") / "__init__.py"
            if local_pkg.is_file():
                path = local_pkg
    if path is not None:
        if not path.is_file():
            raise EffectError(f"自定义特效模块不存在：{module}（解析为 {path}）")
        key = str(path.resolve())
        mtime = path.stat().st_mtime
        cached = _MODULE_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        name = "cutlens_fx_" + "".join(ch if ch.isalnum() else "_" for ch in key[-60:])
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise EffectError(f"无法加载自定义特效模块：{path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            sys.modules.pop(name, None)
            raise EffectError(f"加载自定义特效模块 {path.name} 失败：{type(e).__name__}: {e}") from e
        _MODULE_CACHE[key] = (mtime, mod)
        return mod
    key = "mod:" + module
    cached = _MODULE_CACHE.get(key)
    if cached is not None:
        return cached[1]
    try:
        mod = importlib.import_module(module)
    except Exception as e:
        raise EffectError(f"导入自定义特效模块 {module!r} 失败：{type(e).__name__}: {e}") from e
    _MODULE_CACHE[key] = (0.0, mod)
    return mod


def _load_fxpreset_callable(
    effect: EffectSpec, *, what: str = ""
) -> Callable[..., Any] | None:
    """module 为 cutlens.fxpresets 时校验预设名与参数并返回封装后的预设回调。"""
    module = effect.params.get("module")
    if not isinstance(module, str) or module.strip() != _PRESET_MODULE:
        return None
    from cutlens.fxpresets import PRESETS, PresetParamError, validate_preset

    prefix = f"{what}：" if what else ""
    raw_name = effect.params.get("callable") or "apply"
    key = (
        raw_name.strip().lower().replace("-", "_")
        if isinstance(raw_name, str)
        else ""
    )
    if not key or key not in PRESETS:
        raise EffectError(
            f"{prefix}未知特效预设 {raw_name!r}（可选 {'/'.join(PRESETS)}；"
            "查看参数用 cutlens fx list）"
        )
    try:
        normalized = validate_preset(key, effect.params)
    except PresetParamError as e:
        raise EffectError(f"{prefix}{e}") from e
    preset_fn = PRESETS[key]["fn"]

    def call(frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]) -> np.ndarray:
        call_ctx = dict(ctx) if isinstance(ctx, dict) else {}
        raw_params = call_ctx.get("params")
        if isinstance(raw_params, dict):
            try:
                params = validate_preset(key, raw_params)
            except PresetParamError as e:
                raise EffectError(f"{prefix}{e}") from e
        else:
            params = dict(normalized)
        call_ctx["params"] = params
        return preset_fn(frame, t, u, call_ctx)

    return call


def load_custom_callable(
    effect: EffectSpec, plan_dir: Path | None, *, kind: str, what: str = ""
) -> Callable[..., Any]:
    if effect.type != "custom":
        raise EffectError("load_custom_callable 只接受 custom 效果")
    effect = _custom_spec_with_preset(effect, kind=kind, what=what or "自定义特效")
    preset_fn = _load_fxpreset_callable(effect, what=what)
    if preset_fn is not None:
        return preset_fn
    module = str(effect.params.get("module") or "")
    fn_name = str(effect.params.get("callable") or "apply")
    mod = _load_module(module, plan_dir)
    fn = getattr(mod, fn_name, None)
    if fn is None or not callable(fn):
        raise EffectError(
            f"自定义特效 {module} 中找不到可调用对象 {fn_name!r}"
            f"（转场签名 fn(out_frame, in_frame, u, ctx)；段内签名 fn(frame, t, u, ctx)）"
        )
    return fn


def check_effect_available(
    effect: EffectSpec, plan_dir: Path | None, *, kind: str, what: str = ""
) -> None:
    """浅校验自定义插件可加载、可调用、资源文件存在（不执行逐帧回调）。"""
    prefix = f"{what}：" if what else ""
    if effect.type == "custom":
        try:
            load_custom_callable(effect, plan_dir, kind=kind)
        except EffectError as e:
            raise EffectError(f"{prefix}{e}") from e
        return
    if kind == "segment" and effect.type == "planar_replace":
        from cutlens.planar import check_planar_resources

        try:
            check_planar_resources(effect, plan_dir)
        except EffectError as e:
            raise EffectError(f"{prefix}{e}") from e
        return
    if kind == "segment" and effect.type == "mask_focus":
        p = effect.params
        if p.get("shape") == "text" and p.get("font"):
            fp = resolve_plan_file(str(p["font"]), plan_dir, f"{prefix}mask_focus.font")
            if not fp.is_file():
                raise EffectError(f"{prefix}mask_focus 字体文件不存在：{p['font']}")
        if p.get("shape") == "image":
            ip = resolve_plan_file(str(p["image"]), plan_dir, f"{prefix}mask_focus.image")
            if not ip.is_file():
                raise EffectError(f"{prefix}mask_focus 图片不存在：{p['image']}")


# ---------------------------------------------------------------------------
# 缓动与几何工具
# ---------------------------------------------------------------------------


def _ease(u: float, name: str) -> float:
    x = min(1.0, max(0.0, u))
    if name == "linear":
        return x
    if name == "smoothstep":
        return x * x * (3.0 - 2.0 * x)
    if name == "ease_in_out":
        return 0.5 - 0.5 * math.cos(math.pi * x)
    if name == "ease_out":
        return 1.0 - (1.0 - x) ** 3
    if name == "ease_in":
        return x**3
    return x


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


# ---------------------------------------------------------------------------
# 关键帧求值（mask_focus）
# ---------------------------------------------------------------------------

_ChannelCurve = tuple[list[float], list[float], list[float]]
_KF_EPS = 1e-9


def _normalize_keyframe_mode(v: Any, what: str = "mask_focus") -> str:
    mode = v.strip().lower() if isinstance(v, str) else ""
    mode = _KEYFRAME_MODE_ALIASES.get(mode, mode)
    if mode not in KEYFRAME_MODES:
        raise EffectError(
            f"{what}.keyframe_mode 未知：{v!r}（可选 {'/'.join(KEYFRAME_MODES)}）"
        )
    return mode


def _dedupe_keyframes(kfs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """合并同一时刻的重复关键帧：按原列表顺序保留后出现的一个（覆盖先前的）。"""
    out: list[dict[str, Any]] = []
    for k in kfs:
        if out and abs(float(out[-1]["t"]) - float(k["t"])) <= _KF_EPS:
            out[-1] = k
        else:
            out.append(k)
    return out


def _kf_point(k: dict[str, Any]) -> tuple[float, float | None, float, float]:
    h = float(k["height"]) if k["height"] is not None else None
    return float(k["width"]), h, float(k["center"][0]), float(k["center"][1])


def _kf_interp(
    a: dict[str, Any], b: dict[str, Any], q: float
) -> tuple[float, float | None, float, float]:
    w = _lerp(float(a["width"]), float(b["width"]), q)
    h = (
        _lerp(float(a["height"]), float(b["height"]), q)
        if a["height"] is not None and b["height"] is not None
        else (a["height"] if a["height"] is not None else b["height"])
    )
    cx = _lerp(float(a["center"][0]), float(b["center"][0]), q)
    cy = _lerp(float(a["center"][1]), float(b["center"][1]), q)
    return w, h, cx, cy


def _pchip_slopes(xs: list[float], ys: list[float]) -> list[float]:
    """Fritsch–Carlson 单调三次 Hermite（PCHIP）节点斜率。"""
    n = len(xs)
    if n <= 1:
        return [0.0] * n
    hs = [xs[i + 1] - xs[i] for i in range(n - 1)]
    ds = [(ys[i + 1] - ys[i]) / hs[i] for i in range(n - 1)]
    if n == 2:
        return [ds[0], ds[0]]
    m = [0.0] * n
    for i in range(1, n - 1):
        d0, d1 = ds[i - 1], ds[i]
        if d0 == 0.0 or d1 == 0.0 or (d0 > 0.0) != (d1 > 0.0):
            m[i] = 0.0
        else:
            h0, h1 = hs[i - 1], hs[i]
            w1 = 2.0 * h1 + h0
            w2 = h1 + 2.0 * h0
            m[i] = (w1 + w2) / (w1 / d0 + w2 / d1)

    def _edge(h0: float, h1: float, d0: float, d1: float) -> float:
        d = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if d * d0 <= 0.0:
            return 0.0
        if (d0 > 0.0) != (d1 > 0.0) and abs(d) > 3.0 * abs(d0):
            return 3.0 * d0
        return d

    m[0] = _edge(hs[0], hs[1], ds[0], ds[1])
    m[-1] = _edge(hs[-1], hs[-2], ds[-1], ds[-2])
    return m


def _pchip_eval(xs: list[float], ys: list[float], ms: list[float], t: float) -> float:
    n = len(xs)
    if n == 1 or t <= xs[0]:
        return ys[0]
    if t >= xs[-1]:
        return ys[-1]
    i = min(max(bisect.bisect_right(xs, t) - 1, 0), n - 2)
    h = xs[i + 1] - xs[i]
    s = 0.0 if h <= _KF_EPS else (t - xs[i]) / h
    s = min(1.0, max(0.0, s))
    s2 = s * s
    s3 = s2 * s
    y = (
        (2.0 * s3 - 3.0 * s2 + 1.0) * ys[i]
        + (s3 - 2.0 * s2 + s) * h * ms[i]
        + (-2.0 * s3 + 3.0 * s2) * ys[i + 1]
        + (s3 - s2) * h * ms[i + 1]
    )
    lo, hi = (ys[i], ys[i + 1]) if ys[i] <= ys[i + 1] else (ys[i + 1], ys[i])
    return min(hi, max(lo, y))


def _mask_continuous_curves(kfs: list[dict[str, Any]]) -> dict[str, _ChannelCurve]:
    def _curve(points: list[tuple[float, float]]) -> _ChannelCurve:
        xs = [pt[0] for pt in points]
        ys = [pt[1] for pt in points]
        return xs, ys, _pchip_slopes(xs, ys)

    curves = {
        "width": _curve([(float(k["t"]), float(k["width"])) for k in kfs]),
        "cx": _curve([(float(k["t"]), float(k["center"][0])) for k in kfs]),
        "cy": _curve([(float(k["t"]), float(k["center"][1])) for k in kfs]),
    }
    height_pts = [(float(k["t"]), float(k["height"])) for k in kfs if k["height"] is not None]
    if height_pts:
        curves["height"] = _curve(height_pts)
    return curves


def _mask_params_global(
    kfs: list[dict[str, Any]], t: float, easing: str
) -> tuple[float, float | None, float, float]:
    """global：easing 在整个关键帧首尾区间只应用一次，再按归一化关键帧位置插值。

    返回 (width, height, cx, cy)。中间关键帧不再把速度归零；关键帧首尾之外的 t
    夹到首/尾关键帧。
    """
    if len(kfs) == 1 or t <= kfs[0]["t"]:
        k = kfs[0]
        return float(k["width"]), k["height"], float(k["center"][0]), float(k["center"][1])
    if t >= kfs[-1]["t"]:
        k = kfs[-1]
        return float(k["width"]), k["height"], float(k["center"][0]), float(k["center"][1])
    t0 = float(kfs[0]["t"])
    span = float(kfs[-1]["t"]) - t0
    if span <= _KF_EPS:
        k = kfs[-1]
        return float(k["width"]), k["height"], float(k["center"][0]), float(k["center"][1])
    e = _ease((t - t0) / span, easing)
    last_idx = len(kfs) - 2
    for i, (a, b) in enumerate(itertools.pairwise(kfs)):
        pa = (float(a["t"]) - t0) / span
        pb = (float(b["t"]) - t0) / span
        if e <= pb or i == last_idx:
            seg_span = pb - pa
            q = 0.0 if seg_span <= _KF_EPS else (e - pa) / seg_span
            q = min(1.0, max(0.0, q))
            return _kf_interp(a, b, q)
    k = kfs[-1]
    return float(k["width"]), k["height"], float(k["center"][0]), float(k["center"][1])


def _mask_params_continuous(
    kfs: list[dict[str, Any]],
    t: float,
    curves: dict[str, _ChannelCurve] | None,
) -> tuple[float, float | None, float, float]:
    """continuous：逐通道 PCHIP，跨关键帧速度 C1 连续；首尾外保持首/尾关键帧值。"""
    if len(kfs) == 1 or t <= kfs[0]["t"]:
        k = kfs[0]
        return float(k["width"]), k["height"], float(k["center"][0]), float(k["center"][1])
    if t >= kfs[-1]["t"]:
        k = kfs[-1]
        return float(k["width"]), k["height"], float(k["center"][0]), float(k["center"][1])
    if curves is None:
        curves = _mask_continuous_curves(kfs)
    w = _pchip_eval(*curves["width"], t)
    cx = _pchip_eval(*curves["cx"], t)
    cy = _pchip_eval(*curves["cy"], t)
    h: float | None = _pchip_eval(*curves["height"], t) if "height" in curves else None
    return w, h, cx, cy


def _mask_keyframe_params(
    kfs: list[dict[str, Any]] | None,
    t: float,
    *,
    mode: str = "per_segment",
    easing: str = "smoothstep",
    width: float = 0.5,
    height: float | None = None,
    center: list[float] | None = None,
    curves: dict[str, _ChannelCurve] | None = None,
) -> tuple[float, float | None, float, float]:
    """按 keyframe_mode 求 t 时刻的 (width, height, cx, cy)。"""
    c = center if center is not None else [0.5, 0.5]
    if not kfs:
        return width, height, float(c[0]), float(c[1])
    if mode == "global":
        return _mask_params_global(kfs, t, easing)
    if mode == "continuous":
        return _mask_params_continuous(kfs, t, curves)
    # per_segment：旧行为（逐段 easing，区间外保持首/尾值）
    if t <= kfs[0]["t"]:
        return _kf_point(kfs[0])
    if t >= kfs[-1]["t"]:
        return _kf_point(kfs[-1])
    for a, b in itertools.pairwise(kfs):
        if a["t"] <= t <= b["t"]:
            span = b["t"] - a["t"]
            q = 0.0 if span <= _KF_EPS else _ease((t - a["t"]) / span, easing)
            return _kf_interp(a, b, q)
    return _kf_point(kfs[-1])


def _as_rgb(frame: np.ndarray) -> np.ndarray:
    return np.asarray(frame, dtype=np.float32)


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _rgba_tuple(hex_color: str) -> tuple[int, int, int]:
    return _color(hex_color, "color")


# ---------------------------------------------------------------------------
# 转场 hooks（fn(out_frame, in_frame, u, ctx)）
# ---------------------------------------------------------------------------


def _hook_dissolve(effect: EffectSpec) -> Callable[..., np.ndarray]:
    easing = effect.params.get("easing", "linear")

    def fn(out_frame: np.ndarray, in_frame: np.ndarray, u: float, ctx: dict[str, Any]) -> np.ndarray:
        p = _ease(u, easing)
        out = _as_rgb(out_frame) * (1.0 - p) + _as_rgb(in_frame) * p
        return _to_uint8(out)

    return fn


def _hook_slide(effect: EffectSpec) -> Callable[..., np.ndarray]:
    p_cfg = effect.params
    direction = p_cfg.get("direction", "left")
    easing = p_cfg.get("easing", "ease_in_out")
    mb_frames = int(p_cfg.get("motion_blur", 0) or 0)
    shadow_strength = float(p_cfg.get("shadow_strength", 0.55))

    def _composite(a: np.ndarray, b: np.ndarray, p: float, shadow_px: int) -> np.ndarray:
        h, w = a.shape[:2]
        out = np.empty_like(a)
        af = _as_rgb(a)
        bf = _as_rgb(b)
        if direction == "left":
            s = round(p * w)
            out[:, : w - s] = af[:, s:]
            out[:, w - s :] = bf[:, :s]
            boundary = w - s
        elif direction == "right":
            s = round(p * w)
            out[:, s:] = af[:, : w - s]
            out[:, :s] = bf[:, w - s :]
            boundary = s
        elif direction == "up":
            s = round(p * h)
            out[: h - s] = af[s:]
            out[h - s :] = bf[:s]
            boundary = h - s
        else:  # down
            s = round(p * h)
            out[s:] = af[: h - s]
            out[:s] = bf[h - s :]
            boundary = s
        if shadow_strength > 0 and shadow_px > 0:
            # 阴影只落在滑出的 A 一侧，且紧贴边界最强、远离边界衰减到 0
            if direction in ("left", "right"):
                if direction == "left":
                    lo, hi = max(0, boundary - shadow_px), min(w, boundary)
                    dist = (hi - 1) - np.arange(lo, hi, dtype=np.float32)
                else:
                    lo, hi = max(0, boundary), min(w, boundary + shadow_px)
                    dist = np.arange(lo, hi, dtype=np.float32) - lo
                if hi > lo:
                    ramp = np.clip(1.0 - dist / float(shadow_px), 0.0, 1.0)
                    shade = 1.0 - shadow_strength * (ramp**1.6)
                    seg = out[:, lo:hi].astype(np.float32)
                    out[:, lo:hi] = _to_uint8(seg * shade[None, :, None])
            else:
                if direction == "up":
                    lo, hi = max(0, boundary - shadow_px), min(h, boundary)
                    dist = (hi - 1) - np.arange(lo, hi, dtype=np.float32)
                else:
                    lo, hi = max(0, boundary), min(h, boundary + shadow_px)
                    dist = np.arange(lo, hi, dtype=np.float32) - lo
                if hi > lo:
                    ramp = np.clip(1.0 - dist / float(shadow_px), 0.0, 1.0)
                    shade = 1.0 - shadow_strength * (ramp**1.6)
                    seg = out[lo:hi].astype(np.float32)
                    out[lo:hi] = _to_uint8(seg * shade[:, None, None])
        return out

    def fn(out_frame: np.ndarray, in_frame: np.ndarray, u: float, ctx: dict[str, Any]) -> np.ndarray:
        h, w = out_frame.shape[:2]
        scale = h / 720.0
        shadow_px = round(float(p_cfg.get("shadow_px", 96)) * scale)
        p = _ease(u, easing)
        if mb_frames <= 0:
            return _composite(out_frame, in_frame, p, shadow_px)
        # 运动模糊：沿运动方向对邻近时间位置求平均（帧内合成，无需邻帧）
        n = mb_frames + 1
        acc = np.zeros((h, w, 3), dtype=np.float32)
        for k in range(n):
            q = p + ((k / max(1, n - 1)) - 0.5) * (mb_frames / float(ctx["frame_count"]))
            q = min(1.0, max(0.0, q))
            acc += _composite(out_frame, in_frame, q, shadow_px).astype(np.float32)
        return _to_uint8(acc / n)

    return fn


def _hook_wipe(effect: EffectSpec) -> Callable[..., np.ndarray]:
    p_cfg = effect.params
    direction = p_cfg.get("direction", "left")
    easing = p_cfg.get("easing", "ease_in_out")
    feather = float(p_cfg.get("feather", 0.04))

    def fn(out_frame: np.ndarray, in_frame: np.ndarray, u: float, ctx: dict[str, Any]) -> np.ndarray:
        h, w = out_frame.shape[:2]
        p = _ease(u, easing)
        if direction in ("left", "right"):
            fw = max(1.0, feather * w)
            if direction == "left":
                edge = p * (w + fw)
                coord = np.arange(w, dtype=np.float32)[None, :]
                m = np.clip((edge - coord) / fw + 0.5, 0.0, 1.0)
            else:
                edge = p * (w + fw)
                coord = np.arange(w, dtype=np.float32)[None, :]
                m = np.clip((coord - (w - edge)) / fw + 0.5, 0.0, 1.0)
            m = np.broadcast_to(m, (h, w))[..., None]
        else:
            fh = max(1.0, feather * h)
            if direction == "up":
                edge = p * (h + fh)
                coord = np.arange(h, dtype=np.float32)[:, None]
                m = np.clip((edge - coord) / fh + 0.5, 0.0, 1.0)
            else:
                edge = p * (h + fh)
                coord = np.arange(h, dtype=np.float32)[:, None]
                m = np.clip((coord - (h - edge)) / fh + 0.5, 0.0, 1.0)
            m = np.broadcast_to(m, (h, w))[..., None]
        out = _as_rgb(out_frame) * (1.0 - m) + _as_rgb(in_frame) * m
        return _to_uint8(out)

    return fn


def _warm_background(w: int, h: int, bg: tuple[int, int, int], vignette: float) -> np.ndarray:
    base = np.array(bg, dtype=np.float32)
    if vignette <= 0:
        return np.broadcast_to(base, (h, w, 3)).astype(np.float32).copy()
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1, w - 1) - 0.5) * 2.0
    ny = (yy / max(1, h - 1) - 0.5) * 2.0
    r2 = np.clip((nx * nx + ny * ny) / 2.0, 0.0, 1.0)
    v = 1.16 - vignette * (r2**0.85)
    arr = base[None, None, :] * v[..., None]
    return np.clip(arr, 0, 255)


def _rounded_mask(w: int, h: int, radius: float) -> Image.Image:
    m = Image.new("L", (max(1, w), max(1, h)), 0)
    d = ImageDraw.Draw(m)
    r = max(0.0, min(radius, w / 2.0, h / 2.0))
    if r <= 0.5:
        d.rectangle([0, 0, w - 1, h - 1], fill=255)
    else:
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=round(r), fill=255)
    return m


def _blit_layer(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    rgb: np.ndarray,
    alpha: np.ndarray,
) -> None:
    """把 uint8 rgb + float alpha(0..1) 裁切贴到 float32 画布（原地）。"""
    ch, cw = canvas.shape[:2]
    sh, sw = rgb.shape[:2]
    ax0, ay0 = max(0, -x0), max(0, -y0)
    ax1, ay1 = min(sw, cw - x0), min(sh, ch - y0)
    if ax1 <= ax0 or ay1 <= ay0:
        return
    dx0, dy0 = x0 + ax0, y0 + ay0
    dx1, dy1 = x0 + ax1, y0 + ay1
    a = alpha[ay0:ay1, ax0:ax1, None]
    dst = canvas[dy0:dy1, dx0:dx1]
    dst[:] = dst * (1.0 - a) + rgb[ay0:ay1, ax0:ax1].astype(np.float32) * a


def _hook_shrink_swap(effect: EffectSpec) -> Callable[..., np.ndarray]:
    p_cfg = effect.params
    easing = p_cfg.get("easing", "smoothstep")
    s_min = float(p_cfg.get("min_scale", 0.46))
    slot = float(p_cfg.get("slot_span", 0.235))
    arc = float(p_cfg.get("arc", 0.125))
    radius_px = float(p_cfg.get("radius", _DEFAULT_RADIUS_PX))
    rim_px = float(p_cfg.get("rim_px", 2.0))
    rim_strength = float(p_cfg.get("rim_strength", 0.7))
    rim_color = np.array(_rgba_tuple(str(p_cfg.get("rim_color", "#f2c87a"))), dtype=np.float32)
    shadow_px = float(p_cfg.get("shadow_px", 22.0))
    shadow_strength = float(p_cfg.get("shadow_strength", 0.5))
    shadow_blur = float(p_cfg.get("shadow_blur", 14.0))
    bg_color = _rgba_tuple(str(p_cfg.get("bg", "#14100c")))
    vignette = float(p_cfg.get("vignette", 0.75))

    cache: dict[Any, Any] = {}

    def _get_bg(w: int, h: int) -> np.ndarray:
        key = f"bg_{w}x{h}"
        if key not in cache:
            cache[key] = _warm_background(w, h, bg_color, vignette)
        return cache[key]

    def _card_assets(w: int, h: int, sx: float, radius: float, want_shadow: bool):
        key = (w, h, sx, round(radius, 2), want_shadow)
        if key in cache:
            return cache[key]
        cw = max(2, round(w * sx))
        chh = max(2, round(h * sx))
        r = max(0.0, radius)
        alpha = np.asarray(_rounded_mask(cw, chh, r), dtype=np.float32) / 255.0
        if rim_strength > 0 and rim_px > 0:
            rim_img = Image.new("L", (cw, chh), 0)
            d = ImageDraw.Draw(rim_img)
            rr = max(0.0, min(r, cw / 2.0, chh / 2.0))
            ow = max(1, round(rim_px * h / 720.0))
            if rr > 0.5:
                d.rounded_rectangle([0, 0, cw - 1, chh - 1], radius=round(rr), outline=255, width=ow)
            else:
                d.rectangle([0, 0, cw - 1, chh - 1], outline=255, width=ow)
            rim_a = np.minimum(np.asarray(rim_img, dtype=np.float32) / 255.0, alpha)
        else:
            rim_a = np.zeros((chh, cw), dtype=np.float32)
        shadow_a: np.ndarray | None = None
        shadow_rgb: np.ndarray | None = None
        pad = 0
        if want_shadow and shadow_strength > 0:
            sp = max(0, round(shadow_px * h / 720.0))
            sb = max(0.0, shadow_blur * h / 720.0)
            pad = round(sb * 3) + sp + 2
            sw, sh = cw + 2 * pad, chh + 2 * pad + sp
            sh_img = Image.new("L", (sw, sh), 0)
            d = ImageDraw.Draw(sh_img)
            rr = max(0.0, min(r, cw / 2.0, chh / 2.0))
            if rr > 0.5:
                d.rounded_rectangle(
                    [pad, pad + sp, pad + cw - 1, pad + sp + chh - 1], radius=round(rr), fill=255
                )
            else:
                d.rectangle([pad, pad + sp, pad + cw - 1, pad + sp + chh - 1], fill=255)
            if sb > 0:
                sh_img = sh_img.filter(ImageFilter.GaussianBlur(radius=sb))
            shadow_a = np.asarray(sh_img, dtype=np.float32) / 255.0 * shadow_strength
            shadow_rgb = np.zeros((sh, sw, 3), dtype=np.uint8)
        assets = {
            "cw": cw,
            "ch": chh,
            "alpha": alpha,
            "rim_a": rim_a,
            "shadow_a": shadow_a,
            "shadow_rgb": shadow_rgb,
            "shadow_pad": pad,
        }
        cache[key] = assets
        return assets

    def _resize_rgb(arr: np.ndarray, cw: int, chh: int) -> np.ndarray:
        img = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8))
        return np.asarray(img.resize((cw, chh), Image.Resampling.BILINEAR), dtype=np.uint8)

    def _draw_card(
        canvas: np.ndarray,
        frame: np.ndarray,
        cx_frac: float,
        cy_frac: float,
        sx: float,
        opacity: float,
        radius: float,
        *,
        shadow: bool = True,
    ) -> None:
        if opacity <= 0.004 or sx <= 0.01:
            return
        h, w = canvas.shape[:2]
        want_shadow = shadow and sx < 0.85
        assets = _card_assets(w, h, round(sx, 4), radius, want_shadow)
        cw, chh = assets["cw"], assets["ch"]
        x0 = round(cx_frac * w - cw / 2.0)
        y0 = round(cy_frac * h - chh / 2.0)
        if want_shadow and assets["shadow_a"] is not None and assets["shadow_rgb"] is not None:
            pad = assets["shadow_pad"]
            _blit_layer(
                canvas,
                x0 - pad,
                y0 - pad,
                assets["shadow_rgb"],
                assets["shadow_a"] * opacity,
            )
        rgb = _resize_rgb(frame, cw, chh)
        _blit_layer(canvas, x0, y0, rgb, assets["alpha"] * opacity)
        if rim_strength > 0 and assets["rim_a"] is not None:
            rim_layer = np.broadcast_to(rim_color.astype(np.uint8), (chh, cw, 3))
            _blit_layer(canvas, x0, y0, rim_layer, assets["rim_a"] * rim_strength * opacity)

    def fn(out_frame: np.ndarray, in_frame: np.ndarray, u: float, ctx: dict[str, Any]) -> np.ndarray:
        h, w = out_frame.shape[:2]
        unit = h / 720.0
        radius = radius_px * unit
        p = min(1.0, max(0.0, u))
        canvas = _get_bg(w, h).copy()
        if p < 1.0 / 3.0:
            q = _ease(p * 3.0, easing)
            sc_a = _lerp(1.0, s_min, q)
            cx_a = _lerp(0.5, 0.5 - slot, q)
            # A 从满屏（圆角 0）缩成左侧小卡（圆角全值）
            _draw_card(canvas, out_frame, cx_a, 0.5, sc_a, 1.0, radius * q, shadow=True)
            _draw_card(canvas, in_frame, 0.5 + slot, 0.5, s_min, q, radius, shadow=True)
        elif p < 2.0 / 3.0:
            q = _ease((p - 1.0 / 3.0) * 3.0, easing)
            ax = _lerp(0.5 - slot, 0.5 + slot, q)
            bx = _lerp(0.5 + slot, 0.5 - slot, q)
            ay = 0.5 - arc * math.sin(math.pi * q)
            by = 0.5 + arc * math.sin(math.pi * q)
            _draw_card(canvas, out_frame, ax, ay, s_min, 1.0, radius, shadow=True)
            _draw_card(canvas, in_frame, bx, by, s_min, 1.0, radius, shadow=True)
        else:
            q = _ease((p - 2.0 / 3.0) * 3.0, easing)
            # B 从左侧小卡放大到满屏；A 在右侧小卡位置淡出
            sc_b = _lerp(s_min, 1.0, q)
            cx_b = _lerp(0.5 - slot, 0.5, q)
            _draw_card(canvas, out_frame, 0.5 + slot, 0.5, s_min, 1.0 - q, radius, shadow=True)
            _draw_card(canvas, in_frame, cx_b, 0.5, sc_b, 1.0, radius * (1.0 - q), shadow=q > 0.02)
        return _to_uint8(canvas)

    return fn


# ---------------------------------------------------------------------------
# 段内效果 hooks（fn(frame, t, u, ctx)）
# ---------------------------------------------------------------------------


_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _load_font(path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(1, int(size))
    key = (str(path) if path is not None else "", size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
    if path is not None and path.is_file():
        try:
            font = ImageFont.truetype(str(path), size)
        except OSError:
            font = None
    if font is None:
        for cand in _DEFAULT_FONT_CANDIDATES:
            cp = Path(cand)
            if cp.is_file():
                try:
                    font = ImageFont.truetype(str(cp), size)
                    break
                except OSError:
                    continue
    if font is None:
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:  # 老版本 Pillow 默认位图字体
            font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _heart_polygon(n: int = 180) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(n):
        a = 2.0 * math.pi * k / n
        x = 16.0 * math.sin(a) ** 3
        y = 13.0 * math.cos(a) - 5.0 * math.cos(2 * a) - 2.0 * math.cos(3 * a) - math.cos(4 * a)
        pts.append((x, -y))  # 图像坐标 y 向下 → 翻转
    return pts


_HEART_PTS = _heart_polygon()
# 心形方程自然范围：x ∈ [-16,16], y ∈ [-17,12] 左右（翻转后）
_HEART_W = 32.0
_HEART_H = 29.0


def _render_text_mask(
    text: str, font_path: Path | None, font_size: int, line_spacing: float
) -> Image.Image | None:
    lines = text.split("\n")
    font = _load_font(font_path, font_size)
    probe = ImageDraw.Draw(Image.new("L", (8, 8), 0))
    boxes = []
    widths = []
    heights = []
    for ln in lines:
        try:
            bb = probe.textbbox((0, 0), ln or " ", font=font)
        except Exception:  # noqa: BLE001 - 字体缺少字形时退回估算宽度
            bb = (0, 0, max(1, len(ln) * font_size // 2), font_size)
        boxes.append(bb)
        widths.append(max(1, bb[2] - bb[0]))
        heights.append(max(1, bb[3] - bb[1]))
    gap = round(font_size * line_spacing)
    total_w = max(widths) + 8
    total_h = sum(heights) + gap * (len(lines) - 1) + 8
    img = Image.new("L", (int(max(1, total_w)), int(max(1, total_h))), 0)
    d = ImageDraw.Draw(img)
    y = 4
    for ln, bb, hh in zip(lines, boxes, heights, strict=True):
        x = (total_w - (bb[2] - bb[0])) // 2 - bb[0]
        d.text((x, y - bb[1]), ln, fill=255, font=font)
        y += hh + gap
    bbox = img.getbbox()
    if bbox is None:
        return None
    return img.crop(bbox)


def _render_image_mask(path: Path) -> Image.Image:
    try:
        img = Image.open(path)
        img.load()
    except Exception as e:
        raise EffectError(f"mask_focus 图片无法读取：{path}（{type(e).__name__}: {e}）") from e
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        arr = np.asarray(img.convert("RGBA"), dtype=np.float32)
        alpha = arr[..., 3] / 255.0
        if float(alpha.min()) < 0.999:
            return Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8), "L")
    return img.convert("L")


def _hook_mask_focus(effect: EffectSpec, plan_dir: Path | None) -> Callable[..., np.ndarray]:
    p_cfg = effect.params
    keyframe_mode = _normalize_keyframe_mode(p_cfg.get("keyframe_mode", "per_segment"))
    shape = str(p_cfg.get("shape", "circle"))
    easing = str(p_cfg.get("easing", "smoothstep"))
    width_def = float(p_cfg.get("width", 0.5))
    height_def: float | None = float(p_cfg["height"]) if p_cfg.get("height") is not None else None
    center_def = [float(p_cfg["center"][0]), float(p_cfg["center"][1])]
    kfs: list[dict[str, Any]] | None = p_cfg.get("keyframes")
    kfs_eval = (
        _dedupe_keyframes(kfs) if kfs and keyframe_mode != "per_segment" else kfs
    )
    kf_curves = (
        _mask_continuous_curves(kfs_eval)
        if kfs_eval and keyframe_mode == "continuous"
        else None
    )
    fade_in = float(p_cfg.get("fade_in", 0.0))
    fade_out = float(p_cfg.get("fade_out", 0.0))
    feather = float(p_cfg.get("feather", 0.0))
    outside_opacity = float(p_cfg.get("outside_opacity", 0.35))
    outside_color_hex = str(p_cfg.get("outside_color", "#000000"))
    outside_color = np.array(_rgba_tuple(outside_color_hex), dtype=np.float32)
    halo_color = np.array(_rgba_tuple(str(p_cfg.get("halo_color", "#ffc56b"))), dtype=np.float32)
    halo_blur = float(p_cfg.get("halo_blur", 0.0))
    halo_strength = float(p_cfg.get("halo_strength", 0.0))
    rim_color = np.array(_rgba_tuple(str(p_cfg.get("rim_color", "#ffd98a"))), dtype=np.float32)
    rim_blur = float(p_cfg.get("rim_blur", 0.0))
    rim_strength = float(p_cfg.get("rim_strength", 0.0))
    pulse = p_cfg.get("pulse")
    invert = bool(p_cfg.get("invert", False))
    strength = float(p_cfg.get("strength", 1.0))
    radius_px = p_cfg.get("radius")
    font_path: Path | None = None
    if shape == "text" and p_cfg.get("font"):
        cand = resolve_plan_file(str(p_cfg["font"]), plan_dir, "mask_focus.font")
        if not cand.is_file():
            raise EffectError(f"mask_focus 字体文件不存在：{cand}")
        font_path = cand
    text_mask: Image.Image | None = None
    if shape == "text":
        font_size = round(float(p_cfg.get("font_size", 140)))
        text_mask = _render_text_mask(
            str(p_cfg.get("text", "")), font_path, font_size, float(p_cfg.get("line_spacing", 0.08))
        )
        if text_mask is None:
            raise EffectError("mask_focus: text 渲染结果为空（检查字体是否支持该文字）")
    image_mask: Image.Image | None = None
    if shape == "image":
        ip = resolve_plan_file(str(p_cfg["image"]), plan_dir, "mask_focus.image")
        if not ip.is_file():
            raise EffectError(f"mask_focus 图片不存在：{ip}")
        image_mask = _render_image_mask(ip)

    def _params_at(t: float) -> tuple[float, float | None, float, float]:
        return _mask_keyframe_params(
            kfs_eval,
            t,
            mode=keyframe_mode,
            easing=easing,
            width=width_def,
            height=height_def,
            center=center_def,
            curves=kf_curves,
        )

    def _draw_mask(
        w: int, h: int, box_w: float, box_h: float | None, cx: float, cy: float
    ) -> Image.Image:
        img = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(img)
        cxp, cyp = cx * w, cy * h
        bw = max(1.0, box_w)
        if shape in ("circle", "ellipse", "rect", "rounded_rect", "heart"):
            if box_h is not None:
                bh = max(1.0, box_h)
            elif shape == "circle":
                bh = bw
            elif shape == "heart":
                bh = bw * (_HEART_H / _HEART_W)
            else:
                bh = bw * 0.75
            x0, y0 = cxp - bw / 2.0, cyp - bh / 2.0
            if shape in ("circle", "ellipse"):
                d.ellipse([x0, y0, x0 + bw, y0 + bh], fill=255)
            elif shape == "rect":
                d.rectangle([x0, y0, x0 + bw, y0 + bh], fill=255)
            elif shape == "rounded_rect":
                r = float(radius_px) if radius_px is not None else bh * 0.18
                r = max(0.0, min(r, bw / 2.0, bh / 2.0))
                d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=round(r), fill=255)
            else:  # heart
                sx = bw / _HEART_W
                sy = bh / _HEART_H
                pts = [(cxp + px * sx, cyp + py * sy) for px, py in _HEART_PTS]
                d.polygon(pts, fill=255)
            if feather > 0:
                img = img.filter(ImageFilter.GaussianBlur(radius=feather))
            return img
        src = text_mask if shape == "text" else image_mask
        assert src is not None
        sw, sh = src.size
        scale = bw / max(1, sw)
        if box_h is not None:
            scale = min(scale, max(1.0, box_h) / max(1, sh))
        tw, th = max(1, round(sw * scale)), max(1, round(sh * scale))
        resized = src.resize((tw, th), Image.Resampling.BILINEAR)
        if feather > 0:
            resized = resized.filter(ImageFilter.GaussianBlur(radius=feather))
        x0 = round(cxp - tw / 2.0)
        y0 = round(cyp - th / 2.0)
        # 黑色背景上贴入（裁切超出画布部分）
        ax0, ay0 = max(0, -x0), max(0, -y0)
        ax1, ay1 = min(tw, w - x0), min(th, h - y0)
        if ax1 > ax0 and ay1 > ay0:
            img.paste(resized.crop((ax0, ay0, ax1, ay1)), (x0 + ax0, y0 + ay0))
        return img

    def _blur_L(img: Image.Image, radius: float) -> np.ndarray:
        if radius <= 0:
            return np.asarray(img, dtype=np.float32) / 255.0
        return np.asarray(img.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32) / 255.0

    def fn(frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]) -> np.ndarray:
        h, w = frame.shape[:2]
        dur = float(ctx.get("duration") or 0.0)
        env = strength
        if fade_in > 0:
            env *= min(1.0, max(0.0, t / fade_in))
        if fade_out > 0 and dur > 0:
            env *= min(1.0, max(0.0, (dur - t) / fade_out))
        env = min(1.0, max(0.0, env))
        if env <= 1e-4:
            return frame
        wf, hf, cx, cy = _params_at(t)
        pulse_scale = 1.0
        if pulse:
            pulse_scale = 1.0 + float(pulse.get("amount", 0.03)) * math.sin(
                2.0 * math.pi * float(pulse.get("hz", 1.6)) * t + float(pulse.get("phase", 0.0))
            )
        box_w = wf * w * pulse_scale
        box_h = (hf * h * pulse_scale) if hf is not None else None
        mask_img = _draw_mask(w, h, box_w, box_h, cx, cy)
        m0 = np.asarray(mask_img, dtype=np.float32) / 255.0
        m = (1.0 - m0) if invert else m0
        f = _as_rgb(frame)
        res = f.copy()
        m3 = m[..., None]
        if outside_opacity < 0.999 or outside_color_hex != "#000000":
            outside = f * outside_opacity + outside_color[None, None, :] * (1.0 - outside_opacity)
            base = outside + (f - outside) * m3
            res = f + (base - f) * env
        if halo_strength > 0 and halo_blur > 0:
            blurred = _blur_L(mask_img, halo_blur)
            ring = np.clip(blurred * (1.0 - m0) * 2.0, 0.0, 1.0) * (env * halo_strength)
            res = res + halo_color[None, None, :] * ring[..., None]
        if rim_strength > 0 and rim_blur > 0:
            blurred2 = _blur_L(mask_img, rim_blur)
            ring2 = np.clip((m0 - blurred2) * 2.0, 0.0, 1.0) * (env * rim_strength)
            ring3 = ring2[..., None]
            res = res * (1.0 - ring3) + rim_color[None, None, :] * ring3
        return _to_uint8(res)

    return fn


# ---------------------------------------------------------------------------
# 统一解析入口
# ---------------------------------------------------------------------------


def resolve_transition_hook(
    effect: EffectSpec, plan_dir: Path | None, *, what: str = "转场"
) -> Callable[..., np.ndarray]:
    """返回 fn(out_frame, in_frame, u, ctx) -> uint8 RGB；自定义插件在调用期校验输出。"""
    if effect.type == "custom":
        effect = _custom_spec_with_preset(effect, kind="transition", what=what)
        fn = load_custom_callable(effect, plan_dir, kind="transition", what=what)

        def custom(out_frame: np.ndarray, in_frame: np.ndarray, u: float, ctx: dict[str, Any]) -> np.ndarray:
            try:
                out = fn(out_frame, in_frame, u, ctx)
            except EffectError:
                raise
            except Exception as e:
                raise EffectError(
                    f"{what}：自定义转场 {effect.params.get('module')}::"
                    f"{effect.params.get('callable', 'apply')} 执行失败：{type(e).__name__}: {e}"
                ) from e
            try:
                return _check_frame(out, out_frame.shape, f"{what} 自定义转场返回值")
            except EffectError as e:
                raise EffectError(
                    f"{what}：自定义转场 {effect.params.get('module')}::"
                    f"{effect.params.get('callable', 'apply')} {e}"
                ) from e

        return custom
    if effect.type == "dissolve":
        return _hook_dissolve(effect)
    if effect.type == "slide":
        return _hook_slide(effect)
    if effect.type == "wipe":
        return _hook_wipe(effect)
    if effect.type == "shrink_swap":
        return _hook_shrink_swap(effect)
    raise EffectError(f"{what}: 未知转场类型 {effect.type!r}")


def resolve_segment_hook(
    effect: EffectSpec, plan_dir: Path | None, *, what: str = "段内效果"
) -> Callable[..., np.ndarray]:
    """返回 fn(frame, t, u, ctx) -> uint8 RGB；自定义插件在调用期校验输出。"""
    if effect.type == "custom":
        effect = _custom_spec_with_preset(effect, kind="segment", what=what)
        fn = load_custom_callable(effect, plan_dir, kind="segment", what=what)

        def custom(frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]) -> np.ndarray:
            try:
                out = fn(frame, t, u, ctx)
            except EffectError:
                raise
            except Exception as e:
                raise EffectError(
                    f"{what}：自定义段内效果 {effect.params.get('module')}::"
                    f"{effect.params.get('callable', 'apply')} 执行失败：{type(e).__name__}: {e}"
                ) from e
            try:
                return _check_frame(out, frame.shape, f"{what} 自定义段内效果返回值")
            except EffectError as e:
                raise EffectError(
                    f"{what}：自定义段内效果 {effect.params.get('module')}::"
                    f"{effect.params.get('callable', 'apply')} {e}"
                ) from e

        return custom
    if effect.type == "mask_focus":
        return _hook_mask_focus(effect, plan_dir)
    if effect.type == "planar_replace":
        from cutlens.planar import build_planar_replace_hook

        return build_planar_replace_hook(effect, plan_dir, what=what)
    raise EffectError(f"{what}: 未知段内效果类型 {effect.type!r}")


def _check_frame(out: Any, shape: tuple[int, ...], what: str) -> np.ndarray:
    if not isinstance(out, np.ndarray):
        try:
            out = np.asarray(out)
        except Exception as e:
            raise EffectError(f"{what} 必须是 numpy uint8 RGB 数组（得到 {type(out).__name__}）") from e
    if out.dtype != np.uint8:
        raise EffectError(f"{what} dtype 必须为 uint8（当前 {out.dtype}）")
    want = (shape[0], shape[1], 3)
    if out.shape != want:
        raise EffectError(f"{what} 尺寸/通道不符：应为 {want}，得到 {out.shape}")
    return out
