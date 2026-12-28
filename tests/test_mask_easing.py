"""mask_focus keyframe_mode：默认逐段兼容、global 整体缓动、continuous PCHIP 连续速度。"""

from __future__ import annotations

import numpy as np
import pytest

from cutlens import effects as fx
from cutlens.effects import (
    EffectError,
    EffectSpec,
    normalize_effect_spec,
    resolve_segment_hook,
)

W, H = 160, 90
GRAY = np.array([120, 120, 120], dtype=np.uint8)


def _solid(color: np.ndarray = GRAY) -> np.ndarray:
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[:] = color
    return img


def _sctx(duration: float = 1.0) -> dict:
    return {
        "width": W,
        "height": H,
        "fps": 25.0,
        "frame_count": 25,
        "effect_frame_count": 25,
        "effect_frame_index": 0,
        "frame_index": 0,
        "duration": duration,
        "t": 0.0,
        "u": 0.0,
        "params": {},
        "plan_dir": None,
    }


def _params_at(raw_params: dict, t: float) -> tuple[float, float | None, float, float]:
    """按规范化和 hook 相同的规则求 (width, height, cx, cy)。"""
    spec = normalize_effect_spec({"type": "mask_focus", "params": raw_params}, kind="segment")
    p = spec.params
    kfs = p.get("keyframes")
    mode = p.get("keyframe_mode", "per_segment")
    if kfs and mode != "per_segment":
        kfs = fx._dedupe_keyframes(kfs)
    return fx._mask_keyframe_params(
        kfs,
        t,
        mode=mode,
        easing=p.get("easing", "smoothstep"),
        width=p.get("width", 0.5),
        height=p.get("height"),
        center=p.get("center", [0.5, 0.5]),
    )


def _hook(raw_params: dict):
    spec = normalize_effect_spec({"type": "mask_focus", "params": raw_params}, kind="segment")
    return resolve_segment_hook(spec, None)


_THREE_LINEAR = {
    "shape": "circle",
    "outside_opacity": 0.08,
    "easing": "ease_in",
    "keyframes": [
        {"t": 0.0, "width": 0.2, "center": [0.2, 0.5]},
        {"t": 0.5, "width": 0.5, "center": [0.5, 0.5]},
        {"t": 1.0, "width": 0.8, "center": [0.8, 0.5]},
    ],
}


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------


def test_keyframe_mode_validation_and_old_plan_params_unchanged():
    old = normalize_effect_spec(
        {"type": "mask_focus", "params": {"shape": "circle", "keyframes": [{"t": 0}]}},
        kind="segment",
    )
    assert "keyframe_mode" not in old.params

    for raw, expect in (
        ("per_segment", "per_segment"),
        ("segment", "per_segment"),
        ("global", "global"),
        (" GLOBAL ", "global"),
        ("continuous", "continuous"),
        ("Continuous", "continuous"),
    ):
        spec = normalize_effect_spec(
            {"type": "mask_focus", "params": {"keyframe_mode": raw}}, kind="segment"
        )
        assert spec.params["keyframe_mode"] == expect

    # 无 keyframes 时也允许指定（仅校验取值）；keyframe_easing 作为同义字段
    spec = normalize_effect_spec(
        {"type": "mask_focus", "params": {"keyframe_mode": "continuous"}}, kind="segment"
    )
    assert spec.params["keyframe_mode"] == "continuous"
    alias = normalize_effect_spec(
        {"type": "mask_focus", "params": {"keyframe_easing": "global"}}, kind="segment"
    )
    assert alias.params["keyframe_mode"] == "global"
    assert "keyframe_easing" not in alias.params
    same = normalize_effect_spec(
        {
            "type": "mask_focus",
            "params": {"keyframe_mode": "global", "keyframe_easing": "global"},
        },
        kind="segment",
    )
    assert same.params["keyframe_mode"] == "global"
    with pytest.raises(EffectError) as ei:
        normalize_effect_spec(
            {
                "type": "mask_focus",
                "params": {"keyframe_mode": "global", "keyframe_easing": "continuous"},
            },
            kind="segment",
        )
    assert "冲突" in str(ei.value)


@pytest.mark.parametrize("bad", ["bogus", "pchip", "", None, 123, ["global"]])
def test_keyframe_mode_invalid_raises_clear_error(bad):
    with pytest.raises(EffectError) as ei:
        normalize_effect_spec(
            {"type": "mask_focus", "params": {"keyframe_mode": bad}}, kind="segment"
        )
    msg = str(ei.value)
    assert "keyframe_mode" in msg
    assert "per_segment" in msg and "global" in msg and "continuous" in msg


def test_keyframe_mode_invalid_in_direct_hook_raises():
    spec = EffectSpec("mask_focus", {"keyframe_mode": "bogus"})
    with pytest.raises(EffectError) as ei:
        resolve_segment_hook(spec, None)
    assert "keyframe_mode" in str(ei.value)


# ---------------------------------------------------------------------------
# 默认 per_segment：旧行为完全保留
# ---------------------------------------------------------------------------


def test_default_per_segment_formula_and_zero_speed_at_middle_keyframe():
    easing = "ease_in"
    # t=0.25 在首段 q=ease(0.25/0.5=0.5)=0.125 → width=0.2+0.3*0.125
    w, h, cx, cy = _params_at({**_THREE_LINEAR, "keyframes": _THREE_LINEAR["keyframes"]}, 0.25)
    assert w == pytest.approx(0.2375)
    assert cx == pytest.approx(0.2375)
    assert cy == pytest.approx(0.5)
    assert h is None

    # t=0.75 在第二段：q=ease(0.5)=0.125 → 0.5+0.3*0.125
    w2, _, cx2, _ = _params_at(_THREE_LINEAR, 0.75)
    assert w2 == pytest.approx(0.5375)
    assert cx2 == pytest.approx(0.5375)

    # 区间外夹到首/尾关键帧；中间关键帧本身取精确关键帧值
    assert _params_at(_THREE_LINEAR, -2.0)[0] == pytest.approx(0.2)
    assert _params_at(_THREE_LINEAR, 5.0)[0] == pytest.approx(0.8)
    assert _params_at(_THREE_LINEAR, 0.5)[0] == pytest.approx(0.5)

    # 默认（不传 keyframe_mode）/显式 per_segment/别名 segment 三者逐像素一致
    ctx = _sctx()
    frame = _solid()
    base = _hook(_THREE_LINEAR)
    explicit = _hook({**_THREE_LINEAR, "keyframe_mode": "per_segment"})
    alias = _hook({**_THREE_LINEAR, "keyframe_mode": "segment"})
    for t in (0.0, 0.13, 0.25, 0.5, 0.74, 1.0):
        u = min(1.0, max(0.0, t))
        out = base(frame, t, u, dict(ctx))
        assert np.array_equal(out, explicit(frame, t, u, dict(ctx)))
        assert np.array_equal(out, alias(frame, t, u, dict(ctx)))

    # 旧模式每段单独 ease_in：第二关键帧右侧速度归零
    dt = 1e-4
    v_right = (_params_at(_THREE_LINEAR, 0.5 + dt)[0] - _params_at(_THREE_LINEAR, 0.5)[0]) / dt
    assert abs(v_right) < 1e-6
    assert fx._ease(0.5, easing) == pytest.approx(0.125)


# ---------------------------------------------------------------------------
# global：整体只应用一次 easing
# ---------------------------------------------------------------------------


def test_global_ease_in_nonzero_velocity_at_second_keyframe():
    params = {**_THREE_LINEAR, "keyframe_mode": "global"}
    # t=0.25：全局 u=0.25, e=0.25^3=0.015625，落在首段 q=0.03125
    w, _, cx, _ = _params_at(params, 0.25)
    assert w == pytest.approx(0.209375)
    assert cx == pytest.approx(0.209375)

    # 第二关键帧 t=0.5 右侧速度非 0（≈ 0.6 * 3*0.5^2 = 0.45）
    t2 = 0.5
    dt = 1e-4
    v_right = (_params_at(params, t2 + dt)[0] - _params_at(params, t2)[0]) / dt
    assert v_right > 0.4
    assert v_right == pytest.approx(0.45, abs=0.01)
    vx_right = (_params_at(params, t2 + dt)[2] - _params_at(params, t2)[2]) / dt
    assert vx_right > 0.4
    assert vx_right == pytest.approx(0.45, abs=0.01)

    # 对比旧默认：同一时刻右侧速度 ≈ 0
    old_v = (_params_at(_THREE_LINEAR, t2 + dt)[0] - _params_at(_THREE_LINEAR, t2)[0]) / dt
    assert abs(old_v) < 1e-6

    # 端点与区间外仍夹到首/尾关键帧
    assert _params_at(params, 0.0)[0] == pytest.approx(0.2)
    assert _params_at(params, 1.0)[0] == pytest.approx(0.8)
    assert _params_at(params, -1.0)[0] == pytest.approx(0.2)
    assert _params_at(params, 4.0)[0] == pytest.approx(0.8)
    assert _params_at(params, 0.0)[2] == pytest.approx(0.2)
    assert _params_at(params, 1.0)[2] == pytest.approx(0.8)


def test_global_two_keyframes_identical_to_legacy_per_segment():
    base_kfs = [
        {"t": 0.1, "width": 0.25, "height": 0.3, "center": [0.2, 0.4]},
        {"t": 0.9, "width": 0.7, "height": 0.6, "center": [0.8, 0.7]},
    ]
    for easing in fx.EASINGS:
        legacy = {"easing": easing, "keyframes": base_kfs}
        glob = {"easing": easing, "keyframe_mode": "global", "keyframes": base_kfs}
        for t in (0.0, 0.1, 0.3, 0.5, 0.77, 0.9, 1.5):
            assert _params_at(glob, t) == pytest.approx(_params_at(legacy, t))


def test_global_linear_uneven_keyframes_interpolates_path():
    params = {
        "shape": "circle",
        "easing": "linear",
        "keyframe_mode": "global",
        "keyframes": [
            {"t": 0.0, "width": 0.2, "center": [0.1, 0.2]},
            {"t": 0.2, "width": 0.4, "center": [0.3, 0.6]},
            {"t": 1.0, "width": 1.0, "center": [0.9, 0.4]},
        ],
    }
    # linear 时 global 在关键帧时刻精确命中，且非均匀间距按归一化位置线性插值
    assert _params_at(params, 0.2) == pytest.approx((0.4, None, 0.3, 0.6))
    # t=0.6 → e=0.6，位于归一化位置 0.2 与 1.0 之间，比例 (0.6-0.2)/0.8=0.5
    assert _params_at(params, 0.6) == pytest.approx((0.7, None, 0.6, 0.5))
    # 第二段内 t=0.1 → e=0.1，位于 0 与 0.2 中间
    assert _params_at(params, 0.1) == pytest.approx((0.3, None, 0.2, 0.4))


# ---------------------------------------------------------------------------
# continuous：PCHIP 逐通道 C1 连续
# ---------------------------------------------------------------------------


def test_continuous_pchip_exact_value_and_velocity_continuity():
    params = {
        "shape": "circle",
        "easing": "ease_in",  # continuous 不应受 easing 影响
        "keyframe_mode": "continuous",
        "keyframes": [
            {"t": 0.0, "width": 0.2, "center": [0.2, 0.2]},
            {"t": 0.5, "width": 0.6, "center": [0.5, 0.4]},
            {"t": 1.0, "width": 0.65, "center": [0.8, 0.8]},
        ],
    }
    assert _params_at(params, 0.0) == pytest.approx((0.2, None, 0.2, 0.2))
    assert _params_at(params, 0.5) == pytest.approx((0.6, None, 0.5, 0.4))
    assert _params_at(params, 1.0) == pytest.approx((0.65, None, 0.8, 0.8))

    # width 参考值：t=0,.5,1 与 y=.2,.6,.65 的 PCHIP 在 t=0.25 应为 0.4607639
    w25, _, _, _ = _params_at(params, 0.25)
    assert w25 == pytest.approx(0.4607638888888889, abs=1e-9)

    # 中间关键帧左右数值导数一致（C1 连续）且非零
    dt = 1e-4
    for idx in (0, 2, 3):
        left = (_params_at(params, 0.5)[idx] - _params_at(params, 0.5 - dt)[idx]) / dt
        right = (_params_at(params, 0.5 + dt)[idx] - _params_at(params, 0.5)[idx]) / dt
        assert left == pytest.approx(right, abs=1e-3), idx
        assert abs(right) > 0.05, idx

    # 单调递增通道不越界（不超过相邻关键帧值）
    for t in np.linspace(0.0, 1.0, 21):
        w, _, cx, cy = _params_at(params, float(t))
        assert 0.2 <= w <= 0.65
        assert 0.2 <= cx <= 0.8
        assert 0.2 <= cy <= 0.8


def test_continuous_slope_matches_hermite_at_knot_and_nonuniform_points():
    params = {
        "keyframe_mode": "continuous",
        "keyframes": [
            {"t": 0.0, "width": 0.2},
            {"t": 0.5, "width": 0.5},
            {"t": 1.0, "width": 0.9},
        ],
    }
    dt = 1e-4
    v = (_params_at(params, 0.5 + dt)[0] - _params_at(params, 0.5)[0]) / dt
    # 内部节点单调斜率（三点等距）：m1 = 3/(1.5/0.6 + 1.5/0.8)
    assert v == pytest.approx(0.6857142857142857, abs=5e-3)

    four = {
        "keyframe_mode": "continuous",
        "keyframes": [
            {"t": 0.0, "width": 0.1},
            {"t": 0.3, "width": 0.2},
            {"t": 0.6, "width": 0.7},
            {"t": 1.0, "width": 0.8},
        ],
    }
    for t, expect in ((0.0, 0.1), (0.3, 0.2), (0.6, 0.7), (1.0, 0.8)):
        assert _params_at(four, t)[0] == pytest.approx(expect)
    dt_c1 = 1e-5
    for t in (0.3, 0.6):
        left = (_params_at(four, t)[0] - _params_at(four, t - dt_c1)[0]) / dt_c1
        right = (_params_at(four, t + dt_c1)[0] - _params_at(four, t)[0]) / dt_c1
        assert left == pytest.approx(right, abs=5e-4)
    prev = 0.1
    for t in np.linspace(0.0, 1.0, 41):
        val = _params_at(four, float(t))[0]
        assert val >= prev - 1e-9
        assert 0.1 - 1e-9 <= val <= 0.8 + 1e-9
        prev = val


def test_continuous_two_keyframes_is_linear_and_optional_height_center():
    two = {
        "keyframe_mode": "continuous",
        "easing": "ease_in",
        "keyframes": [
            {"t": 0.0, "width": 0.2, "center": [0.2, 0.4]},
            {"t": 1.0, "width": 0.8, "center": [0.8, 0.6]},
        ],
    }
    assert _params_at(two, 0.25) == pytest.approx((0.35, None, 0.35, 0.45))

    # 逐通道 PCHIP：center x 单调线性、y 中间峰值为 0.9（峰值处斜率为 0）
    peak = {
        "keyframe_mode": "continuous",
        "keyframes": [
            {"t": 0.0, "width": 0.4, "center": [0.2, 0.1]},
            {"t": 0.5, "width": 0.4, "center": [0.5, 0.9]},
            {"t": 1.0, "width": 0.4, "center": [0.8, 0.1]},
        ],
    }
    _, _, cx25, cy25 = _params_at(peak, 0.25)
    assert cx25 == pytest.approx(0.35)
    assert cy25 == pytest.approx(0.7)

    # 显式 height 三关键帧：PCHIP 在 t=0.25 为 0.4875（线性会是 0.4）
    heights = {
        "keyframe_mode": "continuous",
        "keyframes": [
            {"t": 0.0, "width": 0.4, "height": 0.2, "center": [0.5, 0.5]},
            {"t": 0.5, "width": 0.4, "height": 0.6, "center": [0.5, 0.5]},
            {"t": 1.0, "width": 0.4, "height": 0.4, "center": [0.5, 0.5]},
        ],
    }
    assert _params_at(heights, 0.25)[1] == pytest.approx(0.4875, abs=1e-9)
    assert _params_at(heights, 0.5)[1] == pytest.approx(0.6)
    assert _params_at(heights, 1.0)[1] == pytest.approx(0.4)

    # 部分关键帧带 height：内部按已定义点插值，端点与旧行为一致夹到首/尾关键帧
    partial = {
        "keyframe_mode": "continuous",
        "keyframes": [
            {"t": 0.0, "width": 0.2},
            {"t": 0.5, "width": 0.4, "height": 0.5},
            {"t": 1.0, "width": 0.6},
        ],
    }
    assert _params_at(partial, 0.0)[1] is None
    assert _params_at(partial, 0.25)[1] == pytest.approx(0.5)
    assert _params_at(partial, 0.75)[1] == pytest.approx(0.5)
    assert _params_at(partial, 1.0)[1] is None


def test_global_and_continuous_without_any_height_return_none():
    kfs = [{"t": 0.0, "width": 0.2}, {"t": 1.0, "width": 0.8}]
    for mode in ("global", "continuous"):
        params = {"keyframe_mode": mode, "keyframes": kfs}
        assert _params_at(params, 0.5)[1] is None


# ---------------------------------------------------------------------------
# 边界、单关键帧、重复 t
# ---------------------------------------------------------------------------


def test_single_keyframe_and_out_of_range_and_duplicate_t():
    single = [
        {"t": 0.3, "width": 0.4, "height": 0.5, "center": [0.6, 0.7]},
    ]
    for mode in ("per_segment", "global", "continuous"):
        params = {"keyframe_mode": mode, "keyframes": single}
        for t in (-1.0, 0.0, 0.3, 0.9, 9.0):
            assert _params_at(params, t) == pytest.approx((0.4, 0.5, 0.6, 0.7)), (mode, t)

    # 重复 t：新模式下按原顺序保留后出现的关键帧（覆盖先前的）
    dup = {
        "easing": "linear",
        "keyframes": [
            {"t": 0.0, "width": 0.2},
            {"t": 0.5, "width": 0.8},
            {"t": 0.5, "width": 0.4},
            {"t": 1.0, "width": 0.8},
        ],
    }
    for mode in ("global", "continuous"):
        params = {**dup, "keyframe_mode": mode}
        assert _params_at(params, 0.5)[0] == pytest.approx(0.4)
        assert _params_at(params, 0.25)[0] < 0.4
    # global 在等距/不均匀关键帧间为归一化位置的折线；continuous 为 PCHIP 曲线
    assert _params_at({**dup, "keyframe_mode": "global"}, 0.75)[0] == pytest.approx(0.6)
    assert _params_at({**dup, "keyframe_mode": "continuous"}, 0.75)[0] == pytest.approx(
        0.5708333333333333
    )
    # 旧默认行为不变：恰好落在重复时刻时逐段首对命中，取先出现的关键帧值
    legacy = _params_at(dup, 0.5)[0]
    assert legacy == pytest.approx(0.8)
    assert _params_at(dup, 0.6)[0] == pytest.approx(0.48)

    # 全部关键帧 t 相同：新模式合并为单个关键帧，不除零
    all_same = [{"t": 0.3, "width": 0.2}, {"t": 0.3, "width": 0.7}]
    for mode in ("global", "continuous"):
        params = {"keyframe_mode": mode, "keyframes": all_same}
        for t in (0.0, 0.3, 1.0):
            assert _params_at(params, t) == pytest.approx((0.7, None, 0.5, 0.5))


def test_out_of_range_continuous_holds_first_and_last_keyframe():
    params = {
        "keyframe_mode": "continuous",
        "keyframes": [
            {"t": 0.2, "width": 0.3, "height": 0.4, "center": [0.3, 0.4]},
            {"t": 0.6, "width": 0.7, "height": 0.5, "center": [0.7, 0.6]},
        ],
    }
    assert _params_at(params, -3.0) == pytest.approx((0.3, 0.4, 0.3, 0.4))
    assert _params_at(params, 0.05) == pytest.approx((0.3, 0.4, 0.3, 0.4))
    assert _params_at(params, 3.0) == pytest.approx((0.7, 0.5, 0.7, 0.6))


# ---------------------------------------------------------------------------
# hook 端到端：像素与参数一致、效果时长裁剪
# ---------------------------------------------------------------------------


def _direct_hook(params: dict):
    """把某一时刻求出的 (w,h,cx,cy) 与其它样式拼成无关键帧的直接渲染 hook。"""
    w, h, cx, cy = params["point"]
    raw = {
        "shape": "rect",
        "outside_opacity": 0.1,
        "width": w,
        "center": [cx, cy],
    }
    if h is not None:
        raw["height"] = h
    if "fade_out" in params:
        raw["fade_out"] = params["fade_out"]
    return _hook(raw)


@pytest.mark.parametrize(
    ("mode", "t"),
    [("per_segment", 0.25), ("global", 0.25), ("global", 0.5), ("continuous", 0.37)],
)
def test_hook_pixels_match_params_at_t(mode, t):
    raw = {
        "shape": "rect",
        "outside_opacity": 0.1,
        "easing": "ease_in",
        "keyframe_mode": mode,
        "keyframes": [
            {"t": 0.0, "width": 0.2, "height": 0.3, "center": [0.2, 0.5]},
            {"t": 0.5, "width": 0.5, "height": 0.5, "center": [0.5, 0.5]},
            {"t": 1.0, "width": 0.8, "height": 0.4, "center": [0.8, 0.5]},
        ],
    }
    ctx = _sctx(duration=1.0)
    frame = _solid()
    out = _hook(raw)(frame, t, t, dict(ctx))
    point = _params_at(raw, t)
    expected = _direct_hook({"point": point})(frame, t, t, dict(ctx))
    assert np.array_equal(out, expected), (mode, t)


def test_hook_global_differs_from_per_segment_pixels():
    frame = _solid()
    ctx = _sctx()
    t = 0.25
    a = _hook(_THREE_LINEAR)(frame, t, t, dict(ctx))
    b = _hook({**_THREE_LINEAR, "keyframe_mode": "global"})(frame, t, t, dict(ctx))
    assert not np.array_equal(a, b)
    assert int(np.abs(a.astype(np.int32) - b.astype(np.int32)).sum()) > 100


def test_hook_effect_duration_clip_and_out_of_keyframe_range_render():
    raw = {
        "shape": "rect",
        "outside_opacity": 0.1,
        "keyframe_mode": "continuous",
        "fade_out": 0.1,
        "keyframes": [
            {"t": 0.0, "width": 0.2, "center": [0.2, 0.5]},
            {"t": 0.5, "width": 0.6, "center": [0.5, 0.5]},
            {"t": 1.0, "width": 0.4, "center": [0.8, 0.5]},
        ],
    }
    frame = _solid()
    # 效果被时长裁剪到 0.4s：t 仍按关键帧绝对时刻求值，不重标定
    ctx_clip = _sctx(duration=0.4)
    for t in (0.05, 0.2, 0.35):
        out = _hook(raw)(frame, t, t / 0.4, dict(ctx_clip))
        point = _params_at(raw, t)
        direct = _hook(
            {
                "shape": "rect",
                "outside_opacity": 0.1,
                "width": point[0],
                "height": point[1] if point[1] is not None else None,
                "center": [point[2], point[3]],
                "fade_out": 0.1,
            }
        )
        assert np.array_equal(out, direct(frame, t, t / 0.4, dict(ctx_clip)))

    # 关键帧范围外渲染不报错，保持首/尾关键帧形状（时长足够不触发淡出环境降为 0）
    ctx = _sctx(duration=5.0)
    hook = _hook(raw)
    for t in (-1.0, 2.0):
        u = min(1.0, max(0.0, t))
        out = hook(frame, t, u, dict(ctx))
        point = _params_at(raw, t)
        direct = _hook(
            {
                "shape": "rect",
                "outside_opacity": 0.1,
                "width": point[0],
                "center": [point[2], point[3]],
                "fade_out": 0.1,
            }
        )
        assert np.array_equal(out, direct(frame, t, u, dict(ctx)))
