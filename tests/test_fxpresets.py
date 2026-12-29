"""fxpresets 预设注册表与九个现成特效的单测。

覆盖：元数据完整性（summary/params/default/doc/fn）、get_preset、契约兼容（真实
custom 钩子路径）、默认可见变化、形状/dtype、确定性、中性参数原样返回、不修改输入、
关键参数覆盖与边界行为。
"""

from __future__ import annotations

import numpy as np
import pytest

from cutlens.effects import normalize_effect_spec, resolve_segment_hook
from cutlens.fxpresets import PRESETS, get_preset

W, H = 160, 90

REQUIRED_PRESETS = {
    "ripple",
    "shake",
    "zoom_pulse",
    "flash",
    "vignette",
    "grain",
    "rgb_split",
    "glitch",
    "soft_glow",
}

REQUIRED_PARAMS = {
    "ripple": {
        "center",
        "amplitude_px",
        "wavelength_px",
        "speed_hz",
        "chroma_px",
        "shimmer",
        "falloff",
        "peak_t",
    },
    "shake": {"amplitude_px", "frequency_hz", "seed"},
    "zoom_pulse": {"amount", "center", "phase"},
    "flash": {"color", "strength", "peak_t"},
    "vignette": {"strength", "radius", "softness", "color"},
    "grain": {"strength", "seed", "colorful"},
    "rgb_split": {"amount_px", "direction"},
    "glitch": {"intensity", "seed", "band_height_px", "rgb_shift_px"},
    "soft_glow": {"radius_px", "strength", "threshold"},
}

NEUTRAL_OVERRIDES = {
    "ripple": {"amplitude_px": 0.0, "chroma_px": 0.0, "shimmer": 0.0},
    "shake": {"amplitude_px": 0.0, "rotation_deg": 0.0},
    "zoom_pulse": {"amount": 0.0},
    "flash": {"strength": 0.0},
    "vignette": {"strength": 0.0},
    "grain": {"strength": 0.0},
    "rgb_split": {"amount_px": 0.0},
    "glitch": {"intensity": 0.0},
    "soft_glow": {"strength": 0.0},
}


def _frame(w: int = W, h: int = H) -> np.ndarray:
    """带渐变、棋盘格与细噪点的测试帧（高对比纹理，便于观察亚像素位移）。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((h, w, 3), dtype=np.float32)
    out[..., 0] = xx * 255.0 / max(1, w - 1)
    out[..., 1] = yy * 255.0 / max(1, h - 1)
    out[..., 2] = (((xx // 5 + yy // 4) % 2) * 190.0) + 30.0 * ((xx + yy) % 3) / 2.0
    rng = np.random.default_rng(42)
    speck = rng.integers(-25, 26, size=(h, w, 1))
    return np.rint(np.clip(out + speck, 0.0, 255.0)).astype(np.uint8)


def _ctx(
    params=None,
    *,
    duration: float = 1.0,
    t: float = 0.5,
    u: float = 0.5,
    frame_index: int = 0,
    w: int = W,
    h: int = H,
    fps: float = 25.0,
    effect_frame_count: int = 25,
) -> dict:
    return {
        "width": w,
        "height": h,
        "fps": fps,
        "frame_count": effect_frame_count,
        "effect_frame_count": effect_frame_count,
        "effect_frame_index": frame_index,
        "frame_index": frame_index,
        "duration": duration,
        "t": t,
        "u": u,
        "params": {} if params is None else params,
        "plan_dir": None,
    }


def test_presets_registry_metadata_complete():
    assert REQUIRED_PRESETS <= set(PRESETS)
    for name, spec in PRESETS.items():
        assert set(spec) >= {"summary", "params", "fn"}
        assert isinstance(spec["summary"], str) and spec["summary"].strip()
        assert "\n" not in spec["summary"]
        assert callable(spec["fn"])
        assert isinstance(spec["params"], dict) and spec["params"]
        for key, meta in spec["params"].items():
            assert isinstance(meta, dict), (name, key)
            assert "default" in meta, (name, key)
            assert isinstance(meta["doc"], str) and meta["doc"].strip(), (name, key)
        assert REQUIRED_PARAMS[name] <= set(spec["params"]), name


def test_get_preset_lookup_and_unknown():
    assert get_preset("ripple") is PRESETS["ripple"]
    assert get_preset("RIPPLE") is PRESETS["ripple"]
    assert get_preset("rgb-split") is PRESETS["rgb_split"]
    with pytest.raises(KeyError) as excinfo:
        get_preset("no_such_preset")
    assert "ripple" in str(excinfo.value)


@pytest.mark.parametrize("name", sorted(REQUIRED_PRESETS))
def test_preset_default_visible_shape_dtype_deterministic(name):
    frame = _frame()
    before = frame.copy()
    fn = PRESETS[name]["fn"]
    ctx = _ctx(frame_index=3)
    out1 = fn(frame, 0.5, 0.5, ctx)
    out2 = fn(frame, 0.5, 0.5, ctx)
    assert isinstance(out1, np.ndarray)
    assert out1.shape == frame.shape
    assert out1.dtype == np.uint8
    np.testing.assert_array_equal(out1, out2)
    assert not np.array_equal(out1, frame)
    np.testing.assert_array_equal(frame, before)


@pytest.mark.parametrize("name", sorted(REQUIRED_PRESETS))
def test_preset_small_frames_visible_and_neutral_returns_frame(name):
    fn = PRESETS[name]["fn"]
    for w, h in ((96, 64), (160, 90)):
        frame = _frame(w, h)
        out = fn(frame, 0.5, 0.5, _ctx(w=w, h=h, duration=1.0))
        assert out.shape == frame.shape and out.dtype == np.uint8
        assert not np.array_equal(out, frame), name
        neutral = fn(
            frame,
            0.5,
            0.5,
            _ctx(params=dict(NEUTRAL_OVERRIDES[name]), w=w, h=h),
        )
        assert neutral is frame


def test_ripple_and_flash_envelope_zero_at_effect_edges():
    frame = _frame()
    for name in ("ripple", "flash"):
        fn = PRESETS[name]["fn"]
        start = fn(frame, 0.0, 0.0, _ctx(t=0.0))
        end = fn(frame, 1.0, 1.0, _ctx(t=1.0))
        np.testing.assert_array_equal(start, frame)
        np.testing.assert_array_equal(end, frame)


def test_presets_tolerate_minimal_ctx_and_missing_params():
    frame = _frame(96, 64)
    for name in sorted(REQUIRED_PRESETS):
        fn = PRESETS[name]["fn"]
        for ctx in ({}, {"duration": 1.0, "frame_index": 0, "params": None}):
            out = fn(frame, 0.5, 0.5, ctx)
            assert out.shape == frame.shape and out.dtype == np.uint8


def test_preset_works_as_custom_effect_hook_via_effects_registry():
    frame = _frame(96, 64)
    spec = normalize_effect_spec(
        {
            "type": "custom",
            "params": {
                "module": "cutlens.fxpresets",
                "callable": "flash",
                "strength": 0.8,
            },
        },
        kind="segment",
    )
    hook = resolve_segment_hook(spec, None)
    ctx = _ctx(w=96, h=64, duration=1.0)
    ctx["params"] = spec.params
    ctx["effect_type"] = "custom"
    out = hook(frame, 0.5, 0.5, ctx)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert not np.array_equal(out, frame)


# ---------------------------------------------------------------------------
# ripple
# ---------------------------------------------------------------------------


def test_ripple_params_override_peak_and_center():
    frame = _frame()
    fn = PRESETS["ripple"]["fn"]
    default = fn(frame, 0.5, 0.5, _ctx())
    strong = fn(
        frame, 0.55, 0.5, _ctx(params={"amplitude_px": 30.0, "chroma_px": 4.0})
    )
    assert not np.array_equal(strong, default)
    assert np.abs(strong.astype(int) - frame.astype(int)).mean() > 1.0
    # peak_t=0：t=0 即达峰值，立刻可见
    at_zero = fn(frame, 0.0, 0.0, _ctx(params={"peak_t": 0.0}))
    assert not np.array_equal(at_zero, frame)
    # 中心位置影响变形区域
    left = fn(frame, 0.5, 0.5, _ctx(params={"center": [0.2, 0.5]}))
    right = fn(frame, 0.5, 0.5, _ctx(params={"center": [0.8, 0.5]}))
    assert not np.array_equal(left, right)
    # 仅 shimmer 也能生效；仅 wavelength 变化不同输出
    shimmer_only = fn(
        frame,
        0.5,
        0.5,
        _ctx(params={"amplitude_px": 0.0, "chroma_px": 0.0, "shimmer": 0.2}),
    )
    assert not np.array_equal(shimmer_only, frame)


# ---------------------------------------------------------------------------
# shake
# ---------------------------------------------------------------------------


def test_shake_seed_rotation_and_frequency():
    frame = _frame()
    fn = PRESETS["shake"]["fn"]
    a = fn(frame, 0.3, 0.3, _ctx(params={"seed": 1}))
    b = fn(frame, 0.3, 0.3, _ctx(params={"seed": 2}))
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(a, fn(frame, 0.3, 0.3, _ctx(params={"seed": 1})))
    rot = fn(
        frame,
        0.3,
        0.3,
        _ctx(params={"amplitude_px": 0.0, "rotation_deg": 10.0}),
    )
    assert not np.array_equal(rot, frame)
    assert not np.array_equal(rot, a)
    fast = fn(frame, 0.3, 0.3, _ctx(params={"frequency_hz": 20.0}))
    assert not np.array_equal(fast, fn(frame, 0.3, 0.3, _ctx()))
    # 只把 amplitude_px 调 0（rotation 默认 0）即中性
    assert fn(frame, 0.3, 0.3, _ctx(params={"amplitude_px": 0.0})) is frame


# ---------------------------------------------------------------------------
# zoom_pulse
# ---------------------------------------------------------------------------


def test_zoom_pulse_amount_count_phase_center():
    frame = _frame()
    fn = PRESETS["zoom_pulse"]["fn"]
    peak = fn(frame, 0.5, 0.5, _ctx())
    assert not np.array_equal(peak, frame)
    # t=0 时余弦脉冲为 0 → 原样返回
    assert fn(frame, 0.0, 0.0, _ctx()) is frame
    bigger = fn(frame, 0.5, 0.5, _ctx(params={"amount": 0.15}))
    peak_diff = np.abs(peak.astype(int) - frame.astype(int)).mean()
    big_diff = np.abs(bigger.astype(int) - frame.astype(int)).mean()
    assert big_diff > peak_diff
    # count 覆盖 cycles_hz：1s 内 2 次脉冲 → t=0.25 到峰值
    counted = fn(frame, 0.25, 0.25, _ctx(params={"count": 2.0}))
    assert not np.array_equal(counted, frame)
    # phase=0.5：t=0 即处于峰值
    shifted = fn(frame, 0.0, 0.0, _ctx(params={"phase": 0.5}))
    assert not np.array_equal(shifted, frame)
    # 缩放中心影响输出
    c1 = fn(frame, 0.5, 0.5, _ctx(params={"center": [0.25, 0.5]}))
    c2 = fn(frame, 0.5, 0.5, _ctx(params={"center": [0.75, 0.5]}))
    assert not np.array_equal(c1, c2)
    assert fn(frame, 0.5, 0.5, _ctx(params={"count": 0})) is frame


# ---------------------------------------------------------------------------
# flash
# ---------------------------------------------------------------------------


def test_flash_color_strength_peak_and_envelope_params():
    frame = _frame()
    fn = PRESETS["flash"]["fn"]
    white = fn(frame, 0.5, 0.5, _ctx())
    assert white.astype(int).mean() > frame.astype(int).mean()
    red = fn(frame, 0.5, 0.5, _ctx(params={"color": "#ff0000"}))
    assert not np.array_equal(red, white)
    red_diff = red[..., 0].astype(int).mean() - frame[..., 0].astype(int).mean()
    blue_diff = red[..., 2].astype(int).mean() - frame[..., 2].astype(int).mean()
    assert red_diff > blue_diff
    cool = fn(frame, 0.5, 0.5, _ctx(params={"color": "#0044ff"}))
    assert cool[..., 2].astype(int).mean() > frame[..., 2].astype(int).mean()
    # peak_t 移动峰值时刻
    early = fn(frame, 0.25, 0.25, _ctx(params={"peak_t": 0.25}))
    late = fn(frame, 0.25, 0.25, _ctx(params={"peak_t": 0.75}))
    assert early.astype(int).mean() > late.astype(int).mean()
    # attack/release 缩窄斜坡：同 t 强度更低
    narrow_attack = fn(frame, 0.45, 0.45, _ctx(params={"attack": 0.1}))
    default_attack = fn(frame, 0.45, 0.45, _ctx())
    assert narrow_attack.astype(int).mean() < default_attack.astype(int).mean()
    narrow_release = fn(frame, 0.55, 0.55, _ctx(params={"release": 0.1}))
    default_release = fn(frame, 0.55, 0.55, _ctx())
    assert narrow_release.astype(int).mean() < default_release.astype(int).mean()
    # easing=linear 比 smoothstep 更早更亮
    lin = fn(frame, 0.125, 0.125, _ctx(params={"easing": "linear"}))
    smooth = fn(frame, 0.125, 0.125, _ctx())
    assert lin.astype(int).mean() > smooth.astype(int).mean()
    # strength 越大越亮
    weak = fn(frame, 0.5, 0.5, _ctx(params={"strength": 0.2}))
    assert weak.astype(int).mean() < white.astype(int).mean()


# ---------------------------------------------------------------------------
# vignette
# ---------------------------------------------------------------------------


def test_vignette_strength_radius_color_and_center_preserved():
    frame = _frame()
    fn = PRESETS["vignette"]["fn"]
    out = fn(frame, 0.5, 0.5, _ctx())
    assert not np.array_equal(out, frame)
    # 画面中心不压暗，角点变暗
    cy, cx = H // 2, W // 2
    np.testing.assert_array_equal(out[cy, cx], frame[cy, cx])
    corner_drop = frame[0, -1].astype(int).sum() - out[0, -1].astype(int).sum()
    assert corner_drop > 0
    stronger = fn(frame, 0.5, 0.5, _ctx(params={"strength": 0.95}))
    assert stronger.astype(int).mean() < out.astype(int).mean()
    red = fn(
        frame, 0.5, 0.5, _ctx(params={"color": "#ff0000", "strength": 0.9})
    )
    assert red[0, 0, 0].astype(int) > out[0, 0, 0].astype(int)
    tight = fn(
        frame, 0.5, 0.5, _ctx(params={"radius": 0.2, "softness": 0.2})
    )
    assert tight.astype(int).mean() < out.astype(int).mean()


# ---------------------------------------------------------------------------
# grain
# ---------------------------------------------------------------------------


def test_grain_strength_seed_colorful_and_frame_index():
    frame = _frame()
    fn = PRESETS["grain"]["fn"]
    base = frame.astype(int)
    g0 = fn(frame, 0.5, 0.5, _ctx(params={"seed": 5}, frame_index=0))
    assert not np.array_equal(g0, frame)
    np.testing.assert_array_equal(
        g0, fn(frame, 0.5, 0.5, _ctx(params={"seed": 5}, frame_index=0))
    )
    assert not np.array_equal(
        g0, fn(frame, 0.5, 0.5, _ctx(params={"seed": 6}, frame_index=0))
    )
    assert not np.array_equal(
        g0, fn(frame, 0.5, 0.5, _ctx(params={"seed": 5}, frame_index=4))
    )
    # 单色颗粒：未截断像素上三通道增量相同
    diff = g0.astype(int) - base
    ok = (base > 40) & (base < 215)
    mask = ok.all(axis=-1)
    assert int(mask.sum()) > 100
    np.testing.assert_array_equal(diff[..., 0][mask], diff[..., 1][mask])
    np.testing.assert_array_equal(diff[..., 1][mask], diff[..., 2][mask])
    # 彩色颗粒：三通道噪声彼此独立
    colorful = fn(
        frame,
        0.5,
        0.5,
        _ctx(params={"colorful": True, "strength": 0.3}, frame_index=0),
    )
    cd = colorful.astype(int) - base
    assert not np.array_equal(cd[..., 0], cd[..., 1])
    weak = fn(frame, 0.5, 0.5, _ctx(params={"strength": 0.02}))
    strong = fn(frame, 0.5, 0.5, _ctx(params={"strength": 0.3}))
    weak_diff = np.abs(weak.astype(int) - base).mean()
    strong_diff = np.abs(strong.astype(int) - base).mean()
    assert strong_diff > weak_diff


# ---------------------------------------------------------------------------
# rgb_split
# ---------------------------------------------------------------------------


def test_rgb_split_directions_errors_and_amount():
    frame = _frame()
    fn = PRESETS["rgb_split"]["fn"]
    radial = fn(frame, 0.5, 0.5, _ctx())
    horizontal = fn(frame, 0.5, 0.5, _ctx(params={"direction": "horizontal"}))
    vertical = fn(frame, 0.5, 0.5, _ctx(params={"direction": "vertical"}))
    for out in (radial, horizontal, vertical):
        assert out.shape == frame.shape and out.dtype == np.uint8
        assert not np.array_equal(out, frame)
    assert not np.array_equal(radial, horizontal)
    assert not np.array_equal(horizontal, vertical)
    # 水平：G 不动，默认 amount_px=4：R 右移 4px、B 左移 4px
    np.testing.assert_array_equal(horizontal[..., 1], frame[..., 1])
    np.testing.assert_array_equal(horizontal[..., 0][:, 4:], frame[..., 0][:, :-4])
    np.testing.assert_array_equal(horizontal[..., 2][:, :-4], frame[..., 2][:, 4:])
    # 径向：G 不动，中心附近变化小于角落
    np.testing.assert_array_equal(radial[..., 1], frame[..., 1])
    cy, cx = H // 2, W // 2
    cd = np.abs(radial.astype(int) - frame.astype(int))
    center_diff = cd[cy - 3 : cy + 4, cx - 3 : cx + 4].mean()
    corner_diff = cd[0:10, 0:10].mean()
    assert center_diff < corner_diff
    # 竖直：G 不动
    np.testing.assert_array_equal(vertical[..., 1], frame[..., 1])
    # amount 越大差异越大
    tiny = fn(
        frame,
        0.5,
        0.5,
        _ctx(params={"amount_px": 1.0, "direction": "horizontal"}),
    )
    big = fn(
        frame,
        0.5,
        0.5,
        _ctx(params={"amount_px": 12.0, "direction": "horizontal"}),
    )
    assert np.abs(big.astype(int) - frame.astype(int)).mean() > np.abs(
        tiny.astype(int) - frame.astype(int)
    ).mean()
    with pytest.raises(ValueError):
        fn(frame, 0.5, 0.5, _ctx(params={"direction": "diagonal"}))


# ---------------------------------------------------------------------------
# glitch
# ---------------------------------------------------------------------------


def test_glitch_frame_index_seed_intensity_and_params():
    frame = _frame()
    fn = PRESETS["glitch"]["fn"]
    g0 = fn(frame, 0.5, 0.5, _ctx(frame_index=0))
    g0b = fn(frame, 0.5, 0.5, _ctx(frame_index=0))
    np.testing.assert_array_equal(g0, g0b)
    assert not np.array_equal(g0, frame)
    # 逐帧确定性：不同 frame_index 不同；同一 frame_index 与 t/u 无关
    g1 = fn(frame, 0.5, 0.5, _ctx(frame_index=1))
    assert not np.array_equal(g0, g1)
    np.testing.assert_array_equal(g0, fn(frame, 0.2, 0.2, _ctx(frame_index=0)))
    # seed 改变图案
    assert not np.array_equal(
        g0, fn(frame, 0.5, 0.5, _ctx(params={"seed": 9}, frame_index=0))
    )
    # 带高改变条带划分
    stripes = fn(
        frame, 0.5, 0.5, _ctx(params={"band_height_px": 4.0}, frame_index=0)
    )
    assert not np.array_equal(g0, stripes)
    # intensity 提高整体差异更大
    weak = fn(frame, 0.5, 0.5, _ctx(params={"intensity": 0.2}, frame_index=0))
    strong = fn(frame, 0.5, 0.5, _ctx(params={"intensity": 1.0}, frame_index=0))
    weak_diff = np.abs(weak.astype(int) - frame.astype(int)).mean()
    strong_diff = np.abs(strong.astype(int) - frame.astype(int)).mean()
    assert strong_diff > weak_diff
    # 关闭 RGB 错位仍保留条带错位
    no_rgb = fn(
        frame, 0.5, 0.5, _ctx(params={"rgb_shift_px": 0.0}, frame_index=0)
    )
    assert not np.array_equal(no_rgb, frame)


# ---------------------------------------------------------------------------
# soft_glow
# ---------------------------------------------------------------------------


def test_soft_glow_threshold_radius_strength_and_dark_frame():
    frame = _frame()
    fn = PRESETS["soft_glow"]["fn"]
    out = fn(frame, 0.5, 0.5, _ctx())
    assert not np.array_equal(out, frame)
    assert out.astype(int).mean() > frame.astype(int).mean()
    # 暗帧低于阈值：无变化
    dark = np.full((H, W, 3), 20, dtype=np.uint8)
    np.testing.assert_array_equal(fn(dark, 0.5, 0.5, _ctx()), dark)
    # threshold >= 1 / radius <= 0 关闭
    assert fn(frame, 0.5, 0.5, _ctx(params={"threshold": 1.0})) is frame
    assert fn(frame, 0.5, 0.5, _ctx(params={"radius_px": 0.0})) is frame
    # strength 越大亮部提升越多
    weak = fn(frame, 0.5, 0.5, _ctx(params={"strength": 0.1}))
    weak_diff = np.abs(weak.astype(int) - frame.astype(int)).mean()
    out_diff = np.abs(out.astype(int) - frame.astype(int)).mean()
    assert weak_diff < out_diff
    # radius 改变辉光扩散范围
    wide = fn(frame, 0.5, 0.5, _ctx(params={"radius_px": 24.0}))
    assert not np.array_equal(wide, out)
    # 阈值越高，参与泛光的亮部越少
    high = fn(frame, 0.5, 0.5, _ctx(params={"threshold": 0.85}))
    assert high.astype(int).mean() <= out.astype(int).mean()
