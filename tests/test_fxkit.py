"""fxkit 工具箱单测：缓动/包络、坐标采样、变换、遮罩、颜色/混合、噪声、HELP 完整性。"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from cutlens import fxkit

W, H = 160, 90


def _gradient_frame(w: int = W, h: int = H) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[..., 0] = np.rint(xx * 255.0 / max(1, w - 1)).astype(np.uint8)
    frame[..., 1] = np.rint(yy * 255.0 / max(1, h - 1)).astype(np.uint8)
    frame[..., 2] = (((xx // 8 + yy // 8) % 2) * 255).astype(np.uint8)
    return frame


# ---------------------------------------------------------------------------
# easing / smoothstep / envelope
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode", ["linear", "smoothstep", "ease_in", "ease_out", "ease_in_out"]
)
def test_easing_standard_modes_endpoints_bounds_monotonic(mode):
    assert fxkit.easing(0.0, mode) == pytest.approx(0.0)
    assert fxkit.easing(1.0, mode) == pytest.approx(1.0)
    xs = np.linspace(0.0, 1.0, 41)
    ys = fxkit.easing(xs, mode)
    assert ys.dtype == np.float32
    assert np.all(np.diff(ys) >= -1e-6)
    assert ys.min() >= -1e-6 and ys.max() <= 1.0 + 1e-6
    assert fxkit.easing(-0.5, mode) == pytest.approx(0.0)
    assert fxkit.easing(2.5, mode) == pytest.approx(1.0)


def test_easing_known_values_and_back_overshoot():
    assert fxkit.easing(0.5, "linear") == pytest.approx(0.5)
    assert fxkit.easing(0.5, "smoothstep") == pytest.approx(0.5)
    assert fxkit.easing(0.5, "ease_in") == pytest.approx(0.125)
    assert fxkit.easing(0.5, "ease_out") == pytest.approx(0.875)
    assert fxkit.easing(0.5, "ease_in_out") == pytest.approx(0.5)
    assert fxkit.easing(0.0, "ease_out_back") == pytest.approx(0.0, abs=1e-6)
    assert fxkit.easing(1.0, "ease_out_back") == pytest.approx(1.0)
    vals = [fxkit.easing(x, "ease_out_back") for x in np.linspace(0.0, 1.0, 101)]
    assert max(vals) > 1.0
    with pytest.raises(ValueError):
        fxkit.easing(0.5, "no_such_mode")


def test_smoothstep_edges_and_arrays():
    assert fxkit.smoothstep(0.0, 1.0, 0.0) == pytest.approx(0.0)
    assert fxkit.smoothstep(0.0, 1.0, 0.5) == pytest.approx(0.5)
    assert fxkit.smoothstep(0.0, 1.0, 1.0) == pytest.approx(1.0)
    assert fxkit.smoothstep(0.0, 1.0, -2.0) == pytest.approx(0.0)
    assert fxkit.smoothstep(0.0, 1.0, 3.0) == pytest.approx(1.0)
    arr = fxkit.smoothstep(0.0, 1.0, np.array([-1.0, 0.5, 2.0], dtype=np.float32))
    assert arr.dtype == np.float32
    np.testing.assert_allclose(arr, [0.0, 0.5, 1.0], atol=1e-6)
    assert fxkit.smoothstep(1.0, 1.0, 0.7) == 0.0
    assert fxkit.smoothstep(2.0, 1.0, 1.5) == 0.0
    zeros = fxkit.smoothstep(1.0, 1.0, np.ones((2, 3), dtype=np.float32))
    np.testing.assert_array_equal(zeros, np.zeros((2, 3), dtype=np.float32))


def test_envelope_basic_shape_and_clamps():
    dur, peak = 2.0, 1.1
    assert fxkit.envelope(0.0, dur, peak) == pytest.approx(0.0)
    assert fxkit.envelope(-0.5, dur, peak) == 0.0
    assert fxkit.envelope(peak, dur, peak) == pytest.approx(1.0)
    assert fxkit.envelope(dur, dur, peak) == pytest.approx(0.0)
    assert fxkit.envelope(dur + 1.0, dur, peak) == 0.0
    ts = np.linspace(0.0, dur, 101)
    env = fxkit.envelope(ts, dur, peak)
    assert env.dtype == np.float32
    assert env.min() >= 0.0 and env.max() <= 1.0 + 1e-6
    assert env.max() == pytest.approx(1.0, abs=1e-5)
    assert abs(int(env.argmax()) - 55) <= 2
    assert fxkit.envelope(0.5, 0.0) == 0.0
    assert fxkit.envelope(0.5, -1.0) == 0.0
    assert np.all(fxkit.envelope(ts, 0.0) == 0.0)


def test_envelope_default_peak_attack_release_and_edges():
    ts = np.linspace(0.0, 1.0, 201)
    env = fxkit.envelope(ts, 1.0)
    assert ts[int(env.argmax())] == pytest.approx(0.5, abs=0.01)
    assert fxkit.envelope(0.5, 1.0) == pytest.approx(1.0)
    tight = fxkit.envelope(ts, 1.0, 0.5, attack=0.1, release=0.2)
    assert tight[0] == pytest.approx(0.0)
    assert tight[-1] == pytest.approx(0.0)
    assert tight[int(0.4 * 200)] == pytest.approx(0.0, abs=1e-6)
    assert tight[int(0.45 * 200)] == pytest.approx(0.5, abs=1e-5)
    assert tight[int(0.5 * 200)] == pytest.approx(1.0)
    assert tight[int(0.6 * 200)] == pytest.approx(0.5, abs=1e-4)
    assert tight[int(0.7 * 200)] == pytest.approx(0.0, abs=1e-6)
    assert tight[int(0.8 * 200)] == pytest.approx(0.0, abs=1e-6)
    assert np.all(tight >= 0.0) and np.all(tight <= 1.0 + 1e-6)
    # peak at 0 starts at 1 and decays; peak clamped to duration
    assert fxkit.envelope(0.0, 1.0, 0.0) == pytest.approx(1.0)
    assert fxkit.envelope(0.5, 1.0, 0.0) == pytest.approx(0.5)
    assert fxkit.envelope(1.0, 1.0, 5.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        fxkit.envelope(0.5, 1.0, mode="bogus")


# ---------------------------------------------------------------------------
# coords / sampling / warp
# ---------------------------------------------------------------------------


def test_coords_shape_values_cache_and_readonly():
    xx, yy = fxkit.coords(7, 5)
    assert xx.shape == (5, 7) and yy.shape == (5, 7)
    assert xx.dtype == np.float32 and yy.dtype == np.float32
    np.testing.assert_array_equal(xx[0], np.arange(7, dtype=np.float32))
    np.testing.assert_array_equal(yy[:, 0], np.arange(5, dtype=np.float32))
    assert float(yy[3, 4]) == 3.0 and float(xx[3, 4]) == 4.0
    xx2, yy2 = fxkit.coords(7, 5)
    assert xx2 is xx and yy2 is yy
    with pytest.raises(ValueError):
        xx[0, 0] = 99.0
    with pytest.raises(ValueError):
        fxkit.coords(0, 5)
    with pytest.raises(ValueError):
        fxkit.coords(5, -1)


def test_sample_bilinear_identity_edges_and_broadcast():
    frame = _gradient_frame(32, 16)
    before = frame.copy()
    xx, yy = fxkit.coords(32, 16)
    out = fxkit.sample_bilinear(frame, xx, yy)
    assert out.dtype == np.float32
    assert out.shape == frame.shape
    np.testing.assert_array_equal(out, frame.astype(np.float32))
    # 越界坐标钳制到边缘
    far = fxkit.sample_bilinear(
        frame, np.full((16, 32), -50.0), np.full((16, 32), 500.0)
    )
    expect = frame[15, 0].astype(np.float32)
    np.testing.assert_allclose(far[0, 0], expect)
    np.testing.assert_allclose(far[-1, -1], expect)
    # 标量坐标返回该点颜色向量
    px = fxkit.sample_bilinear(frame, np.float32(3.0), np.float32(4.0))
    np.testing.assert_allclose(px, frame[4, 3].astype(np.float32))
    # 两像素中点取平均
    mid = fxkit.sample_bilinear(frame, np.float32(0.5), np.float32(0.0))
    np.testing.assert_allclose(
        mid,
        (frame[0, 0].astype(np.float32) + frame[0, 1].astype(np.float32)) / 2.0,
    )
    # 2D 灰度帧
    gray = frame[..., 0].copy()
    gout = fxkit.sample_bilinear(gray, xx, yy)
    assert gout.shape == gray.shape
    np.testing.assert_array_equal(gout, gray.astype(np.float32))
    np.testing.assert_array_equal(frame, before)
    with pytest.raises(ValueError):
        fxkit.sample_bilinear(np.zeros((2, 2, 3, 1), dtype=np.uint8), xx, yy)


def test_remap_identity_and_clamp():
    frame = _gradient_frame(32, 16)
    before = frame.copy()
    xx, yy = fxkit.coords(32, 16)
    out = fxkit.remap(frame, xx, yy)
    assert out.dtype == np.uint8 and out.shape == frame.shape
    np.testing.assert_array_equal(out, frame)
    clamped = fxkit.remap(frame, xx - 1000.0, yy + 1000.0)
    assert clamped.dtype == np.uint8
    np.testing.assert_array_equal(
        clamped, np.broadcast_to(frame[15, 0], frame.shape)
    )
    np.testing.assert_array_equal(frame, before)


def test_warp_zero_integer_shift_and_clamp():
    frame = _gradient_frame(32, 16)
    before = frame.copy()
    zero = fxkit.warp(frame, 0.0, 0.0)
    assert zero.dtype == np.uint8
    np.testing.assert_array_equal(zero, frame)
    # out[y, x] = frame[y + dy, x + dx]
    shifted = fxkit.warp(frame, 2.0, 1.0)
    np.testing.assert_array_equal(shifted[:-1, :-2], frame[1:, 2:])
    ys = np.minimum(np.arange(16) + 1, 15)
    np.testing.assert_array_equal(
        shifted[:, -2:], np.repeat(frame[ys, -1:], 2, axis=1)
    )
    np.testing.assert_array_equal(shifted[-1, :-2], frame[-1, 2:])
    np.testing.assert_array_equal(
        shifted[-1, -2:], np.repeat(frame[-1, -1:], 2, axis=0)
    )
    np.testing.assert_array_equal(frame, before)


def test_warp_per_channel_and_2d():
    frame = np.zeros((12, 16, 3), dtype=np.uint8)
    frame[..., 0] = 200
    frame[..., 1] = 100
    frame[..., 2] = 50
    before = frame.copy()
    dx = np.stack(
        [np.full((12, 16), 3.0), np.zeros((12, 16)), np.full((12, 16), -2.0)],
        axis=-1,
    )
    out = fxkit.warp(frame, dx, np.zeros_like(dx))
    assert out.shape == frame.shape and out.dtype == np.uint8
    np.testing.assert_array_equal(out, frame)
    # 1D 逐通道位移也接受
    out2 = fxkit.warp(frame, np.array([3.0, 0.0, -2.0], dtype=np.float32), 0.0)
    np.testing.assert_array_equal(out2, frame)
    # 逐通道位移在渐变帧上按通道取不同列
    grad = _gradient_frame(32, 16)
    dxg = np.stack(
        [np.full((16, 32), 2.0), np.zeros((16, 32)), np.full((16, 32), -2.0)],
        axis=-1,
    )
    outg = fxkit.warp(grad, dxg, np.zeros_like(dxg))
    np.testing.assert_array_equal(outg[..., 0][:, :-2], grad[..., 0][:, 2:])
    np.testing.assert_array_equal(outg[..., 2][:, 2:], grad[..., 2][:, :-2])
    np.testing.assert_array_equal(outg[..., 1], grad[..., 1])
    # 2D 灰度帧
    gray = grad[..., 0].copy()
    gout = fxkit.warp(gray, 1.0, 0.0)
    assert gout.shape == gray.shape and gout.dtype == np.uint8
    np.testing.assert_array_equal(gout[:, :-1], gray[:, 1:])
    np.testing.assert_array_equal(frame, before)
    with pytest.raises(ValueError):
        fxkit.warp(frame, np.zeros((12, 16, 3)), np.zeros((3, 4)))
    with pytest.raises(ValueError):
        fxkit.warp(np.zeros((4, 4), dtype=np.uint8), np.ones((4, 4, 3)), 0.0)
    with pytest.raises(ValueError):
        fxkit.warp(np.zeros((12, 16, 3, 1), dtype=np.uint8), 0.0, 0.0)


# ---------------------------------------------------------------------------
# shift / translate / scale
# ---------------------------------------------------------------------------


def test_shift_translate_direction_and_clamp():
    frame = _gradient_frame(32, 16)
    before = frame.copy()
    out = fxkit.shift(frame, 1.0, 0.0)
    assert out.dtype == np.uint8 and out.shape == frame.shape
    # 正 dx 向右：第 1 列变原第 0 列，首列钳制
    np.testing.assert_array_equal(out[:, 1:], frame[:, :-1])
    np.testing.assert_array_equal(out[:, 0], frame[:, 0])
    down = fxkit.shift(frame, 0.0, 2.0)
    np.testing.assert_array_equal(down[2:, :], frame[:-2, :])
    np.testing.assert_array_equal(
        down[:2, :], np.repeat(frame[:1, :], 2, axis=0)
    )
    np.testing.assert_array_equal(fxkit.translate(frame, 1.0, 0.0), out)
    np.testing.assert_array_equal(fxkit.shift(frame, 0.0, 0.0), frame)
    np.testing.assert_array_equal(frame, before)


def test_scale_identity_zoom_center_and_errors():
    frame = _gradient_frame(32, 16)
    before = frame.copy()
    np.testing.assert_array_equal(fxkit.scale(frame, 1.0), frame)
    solid = np.full((16, 32, 3), 77, dtype=np.uint8)
    np.testing.assert_array_equal(fxkit.scale(solid, 2.0), solid)
    np.testing.assert_array_equal(fxkit.scale(solid, 0.5, center=[0.25, 0.75]), solid)
    yy, xx = np.mgrid[0:16, 0:32].astype(np.float32)
    ramp = np.zeros((16, 32, 3), dtype=np.uint8)
    ramp[..., 0] = np.clip(xx * 4.0, 0.0, 255.0).astype(np.uint8)
    ramp[..., 1] = np.clip(yy * 6.0, 0.0, 255.0).astype(np.uint8)
    zoom = fxkit.scale(ramp, 2.0)
    # 关于中心放大 2 倍：屏幕位移 2px 对应源位移 1px（斜率减半）
    d1 = int(zoom[8, 18, 0]) - int(zoom[8, 16, 0])
    d0 = int(ramp[8, 18, 0]) - int(ramp[8, 16, 0])
    assert d0 > 0
    assert abs(d1 - d0 / 2.0) <= 2.0
    # 中心列 16.75/15.75 的线性插值结果
    assert int(zoom[8, 18, 0]) == pytest.approx(16.75 * 4.0, abs=1.0)
    wide = fxkit.scale(frame, 0.5)
    assert wide.shape == frame.shape and wide.dtype == np.uint8
    assert not np.array_equal(wide, frame)
    left = fxkit.scale(ramp, 2.0, center=[0.0, 0.5])
    right = fxkit.scale(ramp, 2.0, center=[1.0, 0.5])
    assert not np.array_equal(left, right)
    tall = fxkit.scale(frame, 1.0, factor_y=2.0)
    assert tall.shape == frame.shape and not np.array_equal(tall, frame)
    with pytest.raises(ValueError):
        fxkit.scale(frame, 0.0)
    with pytest.raises(ValueError):
        fxkit.scale(frame, 1.0, factor_y=-1.0)
    with pytest.raises(TypeError):
        fxkit.scale(frame, 1.0, center="middle")
    np.testing.assert_array_equal(frame, before)


# ---------------------------------------------------------------------------
# masks
# ---------------------------------------------------------------------------


def test_radial_weight_properties():
    wgt = fxkit.radial_weight(64, 32)
    assert wgt.shape == (32, 64) and wgt.dtype == np.float32
    assert wgt.min() >= 0.0 and wgt.max() <= 1.0 + 1e-6
    assert wgt[16, 32] == pytest.approx(1.0, abs=0.02)
    assert wgt[0, 0] == pytest.approx(0.0, abs=0.02)
    assert wgt[0, 63] == pytest.approx(0.0, abs=0.02)
    assert wgt[16, 40] < wgt[16, 32]
    assert wgt[16, 60] < wgt[16, 40]
    small = fxkit.radial_weight(64, 32, center=[0.5, 0.5], radius=5.0)
    cx, cy = 0.5 * 63, 0.5 * 31
    r = np.hypot(np.arange(64)[None, :] - cx, np.arange(32)[:, None] - cy)
    assert np.all(small[r >= 5.0] == 0.0)
    assert wgt.dtype == np.float32 and small.dtype == np.float32
    assert np.all(small[16, 32] > 0.9)
    plateau = fxkit.radial_weight(64, 32, radius=20.0, inner=0.5)
    assert plateau[16, 32] == pytest.approx(1.0)
    assert plateau[16, 36] == pytest.approx(1.0, abs=1e-6)
    base = fxkit.radial_weight(64, 32)
    powered = fxkit.radial_weight(64, 32, power=2.0)
    np.testing.assert_allclose(powered, base * base, atol=1e-5)
    assert np.all(fxkit.radial_weight(32, 16, radius=0.0) == 0.0)
    with pytest.raises(ValueError):
        fxkit.radial_weight(0, 16)


def test_vignette_mask_properties():
    mask = fxkit.vignette_mask(64, 32)
    assert mask.shape == (32, 64) and mask.dtype == np.float32
    assert mask.min() >= 0.0 and mask.max() <= 1.0 + 1e-6
    assert mask[16, 32] == pytest.approx(0.0, abs=1e-6)
    assert mask[0, 0] > 0.3 and mask[0, 63] > 0.3
    ray = [mask[y, x] for x, y in [(32, 16), (40, 16), (50, 16), (60, 16), (63, 16)]]
    assert all(b >= a - 1e-6 for a, b in itertools.pairwise(ray))
    hard = fxkit.vignette_mask(64, 32, radius=0.5, softness=0.0)
    assert set(np.unique(hard)).issubset({0.0, 1.0})
    assert hard[16, 32] == 0.0 and hard[0, 0] == 1.0
    wide = fxkit.vignette_mask(64, 32, radius=0.9)
    assert wide[0, 0] <= mask[0, 0]
    off = fxkit.vignette_mask(64, 32, center=[0.0, 0.0])
    assert off[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert off[16, 63] > mask[16, 63]
    tiny = fxkit.vignette_mask(1, 1)
    assert tiny.shape == (1, 1) and tiny[0, 0] == 0.0


def test_linear_gradient_angles_ranges_and_clamp():
    g0 = fxkit.linear_gradient(64, 32, angle=0.0)
    assert g0.shape == (32, 64) and g0.dtype == np.float32
    assert g0.min() == pytest.approx(0.0, abs=1e-6)
    assert g0.max() == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(g0[0]) >= 0.0)
    assert g0[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert g0[0, -1] == pytest.approx(1.0, abs=1e-6)
    g90 = fxkit.linear_gradient(64, 32, angle=90.0)
    assert g90[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert g90[-1, 0] == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(g90[:, 0]) >= 0.0)
    g180 = fxkit.linear_gradient(64, 32, angle=180.0)
    assert g180[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert g180[0, -1] == pytest.approx(0.0, abs=1e-6)
    g270 = fxkit.linear_gradient(64, 32, angle=270.0)
    assert g270[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert g270[-1, 0] == pytest.approx(0.0, abs=1e-6)
    mid = fxkit.linear_gradient(64, 32, angle=0.0, start=0.25, stop=0.75)
    assert mid[0, 0] == 0.0 and mid[0, -1] == 1.0
    assert mid[0, 15] == pytest.approx(0.0, abs=1e-6)
    assert mid[0, 48] == pytest.approx(1.0, abs=1e-6)
    step = fxkit.linear_gradient(64, 32, angle=0.0, start=0.5, stop=0.5)
    assert set(np.unique(step)).issubset({0.0, 1.0})
    assert np.all(np.isfinite(step))


# ---------------------------------------------------------------------------
# colour / blend
# ---------------------------------------------------------------------------


def test_parse_color_hex_and_sequences():
    assert fxkit.parse_color("#ff8000") == (255.0, 128.0, 0.0)
    assert fxkit.parse_color("ff8000") == (255.0, 128.0, 0.0)
    assert fxkit.parse_color("  #FF8000 ") == (255.0, 128.0, 0.0)
    assert fxkit.parse_color("#f80") == (255.0, 136.0, 0.0)
    assert fxkit.parse_color("#11223344") == (17.0, 34.0, 51.0)
    assert fxkit.parse_color("#f80a") == (255.0, 136.0, 0.0)
    assert fxkit.parse_color((10, 20, 30)) == (10.0, 20.0, 30.0)
    assert fxkit.parse_color([10, 20, 30]) == (10.0, 20.0, 30.0)
    assert fxkit.parse_color(np.array([10, 20, 30], dtype=np.uint8)) == (
        10.0,
        20.0,
        30.0,
    )
    assert fxkit.parse_color((300, -5, 128, 7)) == (255.0, 0.0, 128.0)
    for bad in ("", "#12", "#12345", "#gggggg", "red", (1, 2), (1, 2, "x"), None, 12):
        with pytest.raises(ValueError):
            fxkit.parse_color(bad)


def test_blend_add_broadcast_clip_and_no_mutation():
    base = np.full((4, 5, 3), 200, dtype=np.uint8)
    before = base.copy()
    out = fxkit.blend_add(base, np.array([100.0, 0.0, -50.0]), 1.0)
    assert out.dtype == np.float32 and out.shape == base.shape
    np.testing.assert_allclose(out[0, 0], [255.0, 200.0, 150.0])
    mask = np.zeros((4, 5), dtype=np.float32)
    mask[1, 2] = 0.5
    dark = np.zeros((4, 5, 3), dtype=np.uint8)
    out2 = fxkit.blend_add(dark, mask * 255.0, 1.0)
    assert out2[1, 2, 0] == pytest.approx(127.5)
    assert out2[0, 0, 0] == pytest.approx(0.0)
    zero = fxkit.blend_add(base, np.full_like(base, 50), 0.0)
    np.testing.assert_allclose(zero, base.astype(np.float32))
    np.testing.assert_array_equal(base, before)


def test_blend_screen_formula_strength_and_broadcast():
    base = np.full((3, 3, 3), 100, dtype=np.uint8)
    before = base.copy()
    out = fxkit.blend_screen(base, np.full((3, 3, 3), 150, dtype=np.uint8), 1.0)
    expected = 255.0 - (255.0 - 100.0) * (255.0 - 150.0) / 255.0
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, expected, atol=1e-4)
    black = fxkit.blend_screen(base, np.zeros((3, 3, 3)), 1.0)
    np.testing.assert_allclose(black, base.astype(np.float32))
    white = fxkit.blend_screen(base, np.full((3, 3, 3), 255.0), 1.0)
    np.testing.assert_allclose(white, 255.0)
    half = fxkit.blend_screen(base, np.full((3, 3, 3), 150.0), 0.5)
    np.testing.assert_allclose(half, (100.0 + expected) / 2.0, atol=1e-4)
    none = fxkit.blend_screen(base, np.full((3, 3, 3), 150.0), 0.0)
    np.testing.assert_allclose(none, base.astype(np.float32))
    col = fxkit.blend_screen(base, np.array([255.0, 0.0, 0.0]), 1.0)
    np.testing.assert_allclose(col[0, 0], [255.0, 100.0, 100.0])
    mask = np.zeros((3, 3), dtype=np.float32)
    mask[0, 1] = 1.0
    masked = fxkit.blend_screen(base, 255.0 * mask, 1.0)
    np.testing.assert_allclose(masked[0, 1], 255.0)
    np.testing.assert_allclose(masked[0, 0], 100.0)
    np.testing.assert_array_equal(base, before)


# ---------------------------------------------------------------------------
# noise / to_uint8 / HELP
# ---------------------------------------------------------------------------


def test_noise_determinism_range_and_channels():
    a = fxkit.noise(32, 16, seed=7)
    b = fxkit.noise(32, 16, seed=7)
    c = fxkit.noise(32, 16, seed=8)
    assert a.shape == (16, 32) and a.dtype == np.float32
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.min() >= -1.0 and a.max() < 1.0
    assert float(a.mean()) == pytest.approx(0.0, abs=0.1)
    rgb = fxkit.noise(32, 16, seed=7, channels=3)
    assert rgb.shape == (16, 32, 3) and rgb.dtype == np.float32
    assert rgb.min() >= -1.0 and rgb.max() < 1.0
    assert not np.array_equal(rgb[..., 0], rgb[..., 1])
    np.testing.assert_array_equal(rgb, fxkit.noise(32, 16, seed=7, channels=3))
    neg = fxkit.noise(8, 8, seed=-5)
    np.testing.assert_array_equal(neg, fxkit.noise(8, 8, seed=-5))
    with pytest.raises(ValueError):
        fxkit.noise(8, 8, channels=0)
    with pytest.raises(ValueError):
        fxkit.noise(0, 8)


def test_to_uint8_round_clip_nan_and_no_mutation():
    src = np.array(
        [-5.0, 0.0, 0.4, 1.5, 2.5, 254.6, 300.0, np.nan, np.inf, -np.inf],
        dtype=np.float32,
    )
    snapshot = src.copy()
    out = fxkit.to_uint8(src)
    assert out.dtype == np.uint8
    assert out.tolist() == [0, 0, 0, 2, 2, 255, 255, 0, 255, 0]
    np.testing.assert_array_equal(src, snapshot)
    ints = np.array([[0, 128, 255]], dtype=np.uint8)
    assert fxkit.to_uint8(ints)[0].tolist() == [0, 128, 255]


def test_help_matches_public_callables_and_all():
    public = {
        name
        for name, obj in vars(fxkit).items()
        if not name.startswith("_") and callable(obj)
    }
    assert set(fxkit.HELP) == public
    for name, desc in fxkit.HELP.items():
        assert isinstance(desc, str) and desc.strip()
        assert "\n" not in desc
        assert callable(getattr(fxkit, name))
    assert set(fxkit.__all__) >= set(fxkit.HELP)
    for name in fxkit.__all__:
        assert hasattr(fxkit, name)
    for mode in (
        "linear",
        "smoothstep",
        "ease_in",
        "ease_out",
        "ease_in_out",
        "ease_out_back",
    ):
        assert mode in fxkit.EASINGS
