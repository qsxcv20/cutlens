"""现成的自定义特效预设（fxpresets）：遵循段内 custom 契约 fn(frame, t, u, ctx)。

每个预设都是可直接使用的段内效果回调：从 ctx["params"] 读取覆盖参数（缺省见
PRESETS[name]["params"] 的 default），返回同形状 uint8 RGB 帧；参数为中性值
（如 strength=0）时原样返回 frame；输出完全确定（随机项由 seed/ctx.frame_index 决定）。

两种用法：
1. 计划里直接当 custom 效果引用已安装模块：
   {"type": "custom", "params": {"module": "cutlens.fxpresets",
                                 "callable": "ripple", "amplitude_px": 12}}
2. 代码里取注册表：spec = get_preset("ripple")；out = spec["fn"](frame, t, u, ctx)。

PRESETS = {name: {"summary": 一行说明, "params": {key: {"default": ..., "doc": ...,
                  "type": ..., ...约束}}, "fn": callable}}；get_preset(name) 返回该
字典（未知名称抛 KeyError）。validate_preset(name, params) 校验计划参数并返回规范化
副本（补齐默认值；未知键/类型/范围/枚举错误抛 PresetParamError，中文消息）。
chain 为组合预设：steps 必填非空，按顺序在同一 t/u/duration 窗口内执行子预设并递归
校验子参数（禁止嵌套 chain）。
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
            "type": "list2",
        },
        "amplitude_px": {
            "default": 9.0,
            "doc": "径向位移幅度（像素，按 1280p 高度计，实际乘 frame_h/1280）。",
            "type": "number",
            "min": 0.0,
        },
        "wavelength_px": {
            "default": 90.0,
            "doc": "波纹环波长（像素，按 1280p 高度计）。",
            "type": "number",
            "min": 0.0,
            "min_exclusive": True,
        },
        "speed_hz": {
            "default": 1.6,
            "doc": "径向行波频率（每秒环数，负值向内收）。",
            "type": "number",
        },
        "chroma_px": {
            "default": 1.2,
            "doc": "RGB 径向色散像素（R 外扩、B 内收，按 1280p 高度计）。",
            "type": "number",
            "min": 0.0,
        },
        "shimmer": {
            "default": 0.045,
            "doc": "波峰高光强度（占满幅比例 0..1）。",
            "type": "number",
            "min": 0.0,
            "max": 1.0,
        },
        "falloff": {
            "default": 0.55,
            "doc": "高斯衰减半径（占画面半对角线比例）。",
            "type": "number",
            "min": 0.0,
            "min_exclusive": True,
        },
        "peak_t": {
            "default": None,
            "doc": "幅度峰值时刻（秒）；None 取 effect 时长的 55%。",
            "type": "number",
            "min": 0.0,
            "nullable": True,
        },
    },
    "shake": {
        "amplitude_px": {
            "default": 8.0,
            "doc": "平移抖动峰值幅度（像素）。",
            "type": "number",
            "min": 0.0,
        },
        "frequency_hz": {
            "default": 8.0,
            "doc": "抖动基础频率（Hz）。",
            "type": "number",
            "min": 0.0,
        },
        "seed": {
            "default": 0,
            "doc": "整数随机种子，决定平滑运动的相位组合。",
            "type": "int",
        },
        "rotation_deg": {
            "default": 0.0,
            "doc": "可选旋转抖动峰值角度（度）；0 只平移不旋转。",
            "type": "number",
        },
    },
    "zoom_pulse": {
        "amount": {
            "default": 0.06,
            "doc": "缩放脉冲幅度（0.06 即最大放大 6%，允许 -1..5）。",
            "type": "number",
            "min": -1.0,
            "max": 5.0,
        },
        "cycles_hz": {
            "default": 1.0,
            "doc": "每秒脉冲次数（count 未设置时生效）。",
            "type": "number",
            "min": 0.0,
            "min_exclusive": True,
        },
        "count": {
            "default": None,
            "doc": "整个 effect 时长内的脉冲次数；设置后覆盖 cycles_hz。",
            "type": "number",
            "min": 0.0,
            "min_exclusive": True,
            "nullable": True,
        },
        "center": {
            "default": [0.5, 0.5],
            "doc": "缩放中心，归一化 [x, y]。",
            "type": "list2",
        },
        "phase": {
            "default": 0.0,
            "doc": "相位偏移（周期数）。",
            "type": "number",
        },
    },
    "flash": {
        "color": {
            "default": "#ffffff",
            "doc": "闪光颜色（#rrggbb 或 (r, g, b)）。",
            "type": "color",
        },
        "strength": {
            "default": 0.6,
            "doc": "峰值滤色强度（0..1）。",
            "type": "number",
            "min": 0.0,
            "max": 1.0,
        },
        "peak_t": {
            "default": None,
            "doc": "峰值时刻（秒）；None 取 effect 时长的 50%。",
            "type": "number",
            "min": 0.0,
            "nullable": True,
        },
        "attack": {
            "default": None,
            "doc": "上升段时长（秒）；None 从 t=0 开始升。",
            "type": "number",
            "min": 0.0,
            "nullable": True,
        },
        "release": {
            "default": None,
            "doc": "回落段时长（秒）；None 一直降到 effect 结束。",
            "type": "number",
            "min": 0.0,
            "nullable": True,
        },
        "easing": {
            "default": "smoothstep",
            "doc": "包络缓动名（同 fxkit.easing 的模式）。",
            "type": "str-enum",
            "choices": fxkit.EASINGS,
        },
    },
    "vignette": {
        "strength": {
            "default": 0.6,
            "doc": "暗角强度（0..1）。",
            "type": "number",
            "min": 0.0,
            "max": 1.0,
        },
        "radius": {
            "default": 0.65,
            "doc": "开始变暗的归一化半径（角点为 1）。",
            "type": "number",
            "min": 0.0,
        },
        "softness": {
            "default": 0.45,
            "doc": "暗角过渡带宽度（归一化单位）。",
            "type": "number",
            "min": 0.0,
        },
        "color": {
            "default": "#000000",
            "doc": "暗角颜色（#rrggbb 或 (r, g, b)）。",
            "type": "color",
        },
    },
    "grain": {
        "strength": {
            "default": 0.1,
            "doc": "颗粒噪声幅度（占满幅 0..1）。",
            "type": "number",
            "min": 0.0,
            "max": 1.0,
        },
        "seed": {
            "default": 0,
            "doc": "整数种子，与 ctx.frame_index 混合生成逐帧噪声。",
            "type": "int",
        },
        "colorful": {
            "default": False,
            "doc": "True 为独立 RGB 彩噪，False 为单色颗粒。",
            "type": "bool",
        },
    },
    "rgb_split": {
        "amount_px": {
            "default": 4.0,
            "doc": "通道分离像素（R/B 反向错位）。",
            "type": "number",
            "min": 0.0,
        },
        "direction": {
            "default": "radial",
            "doc": "分离方向：radial / horizontal / vertical。",
            "type": "str-enum",
            "choices": _RGB_DIRECTIONS,
        },
    },
    "glitch": {
        "intensity": {
            "default": 0.6,
            "doc": "故障强度（0..1）；0 关闭。",
            "type": "number",
            "min": 0.0,
            "max": 1.0,
        },
        "seed": {
            "default": 0,
            "doc": "整数种子，与 ctx.frame_index 决定逐帧故障状态。",
            "type": "int",
        },
        "band_height_px": {
            "default": 12.0,
            "doc": "水平撕裂带高度（像素）。",
            "type": "number",
            "min": 0.0,
            "min_exclusive": True,
        },
        "rgb_shift_px": {
            "default": 6.0,
            "doc": "RGB 水平错位峰值（像素）。",
            "type": "number",
            "min": 0.0,
        },
    },
    "soft_glow": {
        "radius_px": {
            "default": 12.0,
            "doc": "辉光模糊半径（像素）；<= 0 关闭。",
            "type": "number",
            "min": 0.0,
        },
        "strength": {
            "default": 0.5,
            "doc": "辉光滤色强度（0..1）。",
            "type": "number",
            "min": 0.0,
            "max": 1.0,
        },
        "threshold": {
            "default": 0.65,
            "doc": "起辉亮度阈值（0..1，按亮度百分比）。",
            "type": "number",
            "min": 0.0,
            "max": 1.0,
        },
    },
    "chain": {
        "steps": {
            "default": [],
            "doc": "按顺序执行的步骤列表（必填非空）：每项仅含 preset（子预设名，禁 chain）"
            "与可选 params 对象；子参数按对应预设模式递归校验。",
            "type": "steps",
            "required": True,
        },
    },
}


class PresetParamError(ValueError):
    """预设参数校验错误（消息面向计划作者，可直接行动）。"""


_CONTROL_KEYS = ("module", "callable", "preset")
_TYPE_EXPECTATIONS = {
    "number": "数字（number）",
    "int": "整数（int）",
    "bool": "布尔值 true/false",
    "list2": " [x, y] 两个数字",
    "color": "合法颜色（#rrggbb 或 [r, g, b]）",
    "steps": "步骤列表（非空数组，每项 {preset, params?}）",
}


def _type_error(label: str, meta: dict[str, Any], value: Any) -> PresetParamError:
    typ = meta.get("type", "number")
    if typ in ("enum", "str-enum"):
        expected = f"字符串选项（可选 {'/'.join(meta.get('choices', ()))}）"
    else:
        expected = _TYPE_EXPECTATIONS.get(typ, str(typ))
    return PresetParamError(
        f"{label} 必须是{expected}，当前 {type(value).__name__} {value!r}"
    )


def _range_text(meta: dict[str, Any]) -> str:
    lo, hi = meta.get("min"), meta.get("max")
    lo_open = bool(meta.get("min_exclusive"))
    if lo is not None and hi is not None:
        return f"{'(' if lo_open else '['}{float(lo):g}, {float(hi):g}]"
    if lo is not None:
        return f"{'>' if lo_open else '>='} {float(lo):g}"
    if hi is not None:
        return f"<= {float(hi):g}"
    return ""


def _check_number_range(label: str, meta: dict[str, Any], value: float) -> None:
    lo, hi = meta.get("min"), meta.get("max")
    lo_open = bool(meta.get("min_exclusive"))
    bad = False
    if lo is not None:
        bad = value <= lo if lo_open else value < lo
    if not bad and hi is not None:
        bad = value > hi
    if bad:
        raise PresetParamError(
            f"{label} 超出允许范围 {_range_text(meta)}（当前 {value:g}）"
        )


def _validate_number(label: str, meta: dict[str, Any], value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _type_error(label, meta, value)
    f = float(value)
    if not math.isfinite(f):
        raise PresetParamError(f"{label} 必须是有限数字（当前 {value!r}）")
    _check_number_range(label, meta, f)
    return f


def _validate_int(label: str, meta: dict[str, Any], value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _type_error(label, meta, value)
    _check_number_range(label, meta, float(value))
    return int(value)


def _validate_bool(label: str, meta: dict[str, Any], value: Any) -> bool:
    if not isinstance(value, bool):
        raise _type_error(label, meta, value)
    return value


def _validate_list2(label: str, meta: dict[str, Any], value: Any) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise _type_error(label, meta, value)
    out: list[float] = []
    for idx, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise PresetParamError(
                f"{label}[{idx}] 必须是数字，当前 {type(item).__name__} {item!r}"
            )
        f = float(item)
        if not math.isfinite(f):
            raise PresetParamError(
                f"{label}[{idx}] 必须是有限数字（当前 {item!r}）"
            )
        out.append(f)
    return out


def _validate_color(label: str, meta: dict[str, Any], value: Any) -> str:
    if isinstance(value, bool):
        raise _type_error(label, meta, value)
    try:
        r, g, b = fxkit.parse_color(value)
    except (TypeError, ValueError) as exc:
        raise PresetParamError(
            f"{label} 必须是合法颜色（#rrggbb 或 [r, g, b]），"
            f"当前 {type(value).__name__} {value!r}：{exc}"
        ) from exc
    channels = [min(255, max(0, round(c))) for c in (r, g, b)]
    return f"#{channels[0]:02x}{channels[1]:02x}{channels[2]:02x}"


def _validate_enum(label: str, meta: dict[str, Any], value: Any) -> str:
    choices = tuple(meta.get("choices") or ())
    if not isinstance(value, str):
        raise _type_error(label, meta, value)
    s = value.strip().lower()
    if s not in choices:
        raise PresetParamError(
            f"{label} 未知选项 {value!r}（可选 {'/'.join(choices)}）"
        )
    return s


def _validate_steps(
    label: str, meta: dict[str, Any], value: Any
) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        raise _type_error(label, meta, value)
    if not value:
        raise PresetParamError(
            f"{label} 不能为空：至少 1 个步骤（[{{preset, params?}}, ...]）"
        )
    sub_names = "/".join(name for name in PRESETS if name != "chain")
    out: list[dict[str, Any]] = []
    for idx, step in enumerate(value):
        slabel = f"{label}[{idx}]"
        if not isinstance(step, dict):
            raise PresetParamError(
                f"{slabel} 必须是对象（{{\"preset\": 预设名, \"params\": {{...}}}}），"
                f"当前 {type(step).__name__} {step!r}"
            )
        raw_preset = step.get("preset")
        if raw_preset is None:
            unknown = sorted(str(k) for k in step if k not in ("preset", "params"))
            if unknown:
                raise PresetParamError(
                    f"{slabel} 缺少 preset 且含未知键 {', '.join(unknown)}"
                    "（可用：preset, params）"
                )
            raise PresetParamError(
                f"{slabel} 缺少必填键 preset（子预设名，可选 {sub_names}）"
            )
        if not isinstance(raw_preset, str) or not raw_preset.strip():
            raise PresetParamError(
                f"{slabel}.preset 必须是非空字符串（可选 {sub_names}）"
            )
        key = raw_preset.strip().lower().replace("-", "_")
        if key == "chain":
            raise PresetParamError(
                f"{slabel} 禁止嵌套 chain：步骤 preset 不能再是 chain"
                f"（请展开子步骤，可选 {sub_names}）"
            )
        unknown = sorted(str(k) for k in step if k not in ("preset", "params"))
        if unknown:
            raise PresetParamError(
                f"{slabel} 未知键 {', '.join(unknown)}（可用：preset, params）"
            )
        if key not in PRESETS:
            raise PresetParamError(
                f"{slabel} 未知预设 {raw_preset!r}（可选 {sub_names}）"
            )
        raw_params = step.get("params", {})
        if not isinstance(raw_params, dict):
            raise PresetParamError(
                f"{slabel}.params 必须是对象（dict），"
                f"当前 {type(raw_params).__name__} {raw_params!r}"
            )
        try:
            sub_params = validate_preset(key, raw_params)
        except PresetParamError as exc:
            raise PresetParamError(f"{slabel}（{key}）：{exc}") from exc
        out.append({"preset": key, "params": sub_params})
    return out


_VALIDATORS = {
    "number": _validate_number,
    "int": _validate_int,
    "bool": _validate_bool,
    "list2": _validate_list2,
    "color": _validate_color,
    "enum": _validate_enum,
    "str-enum": _validate_enum,
    "steps": _validate_steps,
}


def validate_preset(name: str, params: Any = None) -> dict[str, Any]:
    """校验预设参数并返回规范化副本（补齐默认值；数值转 float、枚举转小写）。

    params 可省略/为 None；其中的控制键 module/callable/preset 会被忽略。
    未知参数、类型错误、越界、非法颜色/枚举抛 PresetParamError（ValueError 子类）。
    """
    key = str(name).strip().lower().replace("-", "_")
    if key not in PRESETS:
        raise PresetParamError(
            f"未知特效预设 {name!r}（可选 {'/'.join(PRESETS)}）"
        )
    schema = _PRESET_PARAMS[key]
    if params is None:
        given: dict[str, Any] = {}
    elif isinstance(params, dict):
        given = params
    else:
        raise PresetParamError(
            f"预设 {key} 的 params 必须是对象（dict），"
            f"当前 {type(params).__name__} {params!r}"
        )
    unknown = sorted(
        str(k) for k in given if k not in schema and k not in _CONTROL_KEYS
    )
    if unknown:
        raise PresetParamError(
            f"预设 {key}：未知参数 {', '.join(unknown)}"
            f"（可用：{', '.join(schema)}）"
        )
    normalized: dict[str, Any] = {}
    for pname, meta in schema.items():
        label = f"预设 {key} 参数 {pname}"
        if pname in given:
            value = given[pname]
            if value is None:
                if meta.get("nullable"):
                    normalized[pname] = None
                    continue
                raise _type_error(label, meta, value)
        else:
            if meta.get("required"):
                if meta.get("type") == "steps":
                    raise PresetParamError(
                        f"{label} 必填且不能为空（至少 1 个步骤："
                        "[{preset, params?}, ...]）"
                    )
                raise PresetParamError(f"{label} 必填")
            value = meta["default"]
            if value is None:
                normalized[pname] = None
                continue
        normalized[pname] = _VALIDATORS[meta["type"]](label, meta, value)
    return normalized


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


def chain(
    frame: np.ndarray, t: float, u: float, ctx: dict[str, Any]
) -> np.ndarray:
    """组合链：同一时间窗口内按 steps 顺序套用预设，前一步输出作为后一步输入。"""
    p = _params(ctx)
    if not p.get("steps"):
        return frame
    normalized = validate_preset("chain", p)
    base_ctx = ctx if isinstance(ctx, dict) else {}
    out = frame
    for step in normalized["steps"]:
        step_ctx = dict(base_ctx)
        step_ctx["params"] = step["params"]
        out = PRESETS[step["preset"]]["fn"](out, t, u, step_ctx)
    return out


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
    "chain": {
        "summary": "组合链：同一时间窗口内按 steps 顺序依次执行多个预设（禁止嵌套 chain）。",
        "params": _PRESET_PARAMS["chain"],
        "fn": chain,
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
    "PresetParamError",
    "chain",
    "flash",
    "get_preset",
    "glitch",
    "grain",
    "rgb_split",
    "ripple",
    "shake",
    "soft_glow",
    "validate_preset",
    "vignette",
    "zoom_pulse",
]
