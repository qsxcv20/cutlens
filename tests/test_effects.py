"""通用特效内核单测：规范化校验、内建转场/蒙版聚焦逐帧效果、自定义插件加载。"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from cutlens import effects as fx
from cutlens.effects import (
    EffectError,
    EffectSpec,
    OverlapSpec,
    SegmentEffect,
    check_effect_available,
    load_custom_callable,
    normalize_effect_spec,
    normalize_overlap_spec,
    normalize_segment_effects,
    resolve_segment_hook,
    resolve_transition_hook,
)

W, H = 160, 90
RED = np.array([220, 30, 30], dtype=np.uint8)
BLUE = np.array([30, 60, 220], dtype=np.uint8)
GRAY = np.array([120, 120, 120], dtype=np.uint8)


def _solid(color: np.ndarray) -> np.ndarray:
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[:] = color
    return img


def _tctx() -> dict:
    return {
        "width": W,
        "height": H,
        "fps": 25.0,
        "frame_count": 10,
        "duration": 0.4,
        "params": {},
        "plan_dir": None,
    }


def _sctx() -> dict:
    return {
        "width": W,
        "height": H,
        "fps": 25.0,
        "frame_count": 10,
        "effect_frame_count": 10,
        "effect_frame_index": 0,
        "frame_index": 0,
        "duration": 0.4,
        "t": 0.02,
        "u": 0.05,
        "params": {},
        "plan_dir": None,
        "segment_index": 1,
        "effect_index": 0,
        "effect_type": "custom",
    }


def _thook(raw, plan_dir=None):
    spec = normalize_effect_spec(raw, kind="transition")
    return resolve_transition_hook(spec, plan_dir)


def _shook(raw, plan_dir=None):
    spec = normalize_effect_spec(raw, kind="segment")
    return resolve_segment_hook(spec, plan_dir)


# ---------------------------------------------------------------------------
# 规范化 / 校验
# ---------------------------------------------------------------------------


def test_overlap_spec_normalization_forms():
    ov = normalize_overlap_spec(
        {"overlap": 0.5, "effect": "slide", "direction": "left"}, index=0
    )
    assert isinstance(ov, OverlapSpec)
    assert ov.overlap == 0.5 and ov.effect.type == "slide"
    assert ov.effect.params["direction"] == "left"
    d = ov.to_dict()
    assert d["overlap"] == 0.5 and d["effect"]["type"] == "slide"

    ov2 = normalize_overlap_spec(
        {"overlap": 0.4, "effect": {"type": "dissolve", "params": {"easing": "linear"}}},
        index=1,
    )
    assert ov2.effect.type == "dissolve" and ov2.effect.params["easing"] == "linear"

    ov3 = normalize_overlap_spec(
        {"overlap": 0.3, "effect": {"type": "wipe", "direction": "up", "feather": 0.1}},
        index=2,
    )
    assert ov3.effect.params == {"direction": "up", "feather": 0.1}

    ov4 = normalize_overlap_spec({"duration": 0.2}, index=3)
    assert ov4.overlap == 0.2 and ov4.effect.type == "dissolve"

    ov5 = normalize_overlap_spec(
        {"overlap": 0.2, "effect": "shrink_swap", "params": {"min_scale": 0.5}},
        index=4,
    )
    assert ov5.effect.params["min_scale"] == 0.5


@pytest.mark.parametrize(
    ("raw", "needle"),
    [
        ({"overlap": 0.0, "effect": "dissolve"}, "大于 0"),
        ({"overlap": -1, "effect": "dissolve"}, "大于 0"),
        ({"overlap": "x", "effect": "dissolve"}, "有限数字"),
        ({"effect": "dissolve"}, "缺少 overlap"),
        ({"overlap": 0.5, "effect": "zoom"}, "未知转场类型"),
        ({"overlap": 0.5, "effect": "slide", "direction": "diagonal"}, "direction"),
        ({"overlap": 0.5, "effect": "slide", "shadow_pxx": 3}, "不支持的参数"),
        ({"overlap": 0.5, "effect": {"type": "slide", "params": []}}, "params"),
        ({"overlap": 0.5, "effect": 123}, "字符串或对象"),
        ({"overlap": 0.5, "effect": "custom", "params": {}}, "module"),
    ],
)
def test_overlap_spec_errors(raw, needle):
    with pytest.raises(EffectError) as ei:
        normalize_overlap_spec(raw, index=0)
    assert needle in str(ei.value)
    assert "segments[0].transition_after" in str(ei.value)


@pytest.mark.parametrize(
    ("raw", "needle"),
    [
        ({"type": "mask_focus", "start_t": 0, "params": {"shape": "star"}}, "shape"),
        ({"type": "mask_focus", "start_t": 0, "params": {"fade_in": -0.1}}, "fade_in"),
        (
            {"type": "mask_focus", "start_t": 0, "params": {"keyframes": [{"width": 0.4}]}},
            "缺少 t",
        ),
        (
            {
                "type": "mask_focus",
                "start_t": 0,
                "params": {"keyframes": [{"t": 0, "width": 3.0}]},
            },
            "比例",
        ),
        ({"type": "mask_focus", "start_t": 0, "params": {"shape": "text"}}, "text"),
        ({"type": "mask_focus", "start_t": 0, "params": {"shape": "image"}}, "image"),
        ({"type": "custom", "start_t": 0, "params": {}}, "module"),
        ({"type": "sparkle", "start_t": 0}, "未知段内效果类型"),
        ({"type": "mask_focus"}, "start_t"),
        ({"type": "mask_focus", "start_t": 1, "end_t": 1}, "必须大于 start_t"),
    ],
)
def test_segment_effect_errors(raw, needle):
    with pytest.raises(EffectError) as ei:
        normalize_segment_effects([raw], index=1)
    assert needle in str(ei.value)
    assert "segments[1].effects[0]" in str(ei.value)


def test_segment_effect_alternate_shape_and_effect_block():
    out = normalize_segment_effects(
        [
            {"start_t": 0, "effect": "mask_focus", "params": {"shape": "circle"}},
            {
                "start_t": 0.2,
                "end_t": 0.5,
                "effect": {"type": "mask_focus", "shape": "rect", "params": {"width": 0.3}},
            },
        ],
        index=0,
    )
    assert [e.effect.type for e in out] == ["mask_focus", "mask_focus"]
    assert isinstance(out[0], SegmentEffect)
    assert out[0].end_t is None and out[1].end_t == 0.5
    assert out[1].effect.params["shape"] == "rect"
    assert out[1].effect.params["width"] == 0.3
    assert out[0].to_dict()["end_t"] is None


# ---------------------------------------------------------------------------
# 转场 hooks
# ---------------------------------------------------------------------------


def test_dissolve_half_is_midpoint():
    hook = _thook("dissolve")
    a, b = _solid(RED), _solid(BLUE)
    mid = hook(a, b, 0.5, _tctx())
    assert mid.dtype == np.uint8 and mid.shape == (H, W, 3)
    expect = (RED.astype(np.float32) + BLUE.astype(np.float32)) / 2
    assert np.abs(mid.astype(np.float32) - expect).max() <= 1.5
    assert np.array_equal(hook(a, b, 0.0, _tctx()), a)
    assert np.array_equal(hook(a, b, 1.0, _tctx()), b)


def test_slide_left_right_up_down_geometry_and_shadow():
    a, b = _solid(RED), _solid(BLUE)
    ctx = _tctx()
    left = _thook({"type": "slide", "direction": "left"})(a, b, 0.5, dict(ctx))
    # 左滑：A 从左侧滑出，B 从右侧滑入；边界左侧附近有阴影（贴边界最暗）
    assert left[45, 10, 0] == 220 and left[45, 10, 2] == 30
    assert left[45, 150, 2] > 140 and left[45, 150, 0] < 90
    assert int(left[45, 74, 0]) < 205  # 边界 x=80 左侧阴影带
    assert int(left[45, 10, 0]) == 220  # 远离边界无阴影
    right = _thook({"type": "slide", "direction": "right"})(a, b, 0.5, dict(ctx))
    assert right[45, 10, 2] > 140 and right[45, 150, 0] == 220
    assert int(right[45, 86, 0]) < 215  # 边界 x=80 右侧 A 上阴影
    up = _thook({"type": "slide", "direction": "up"})(a, b, 0.5, dict(ctx))
    assert up[5, 80, 0] == 220 and up[85, 80, 2] > 140
    assert int(up[40, 80, 0]) < 210  # 边界 y=45 上方阴影
    down = _thook({"type": "slide", "direction": "down"})(a, b, 0.5, dict(ctx))
    assert down[5, 80, 2] > 140 and down[85, 80, 0] == 220
    assert int(down[50, 80, 0]) < 210  # 边界 y=45 下方阴影
    noshadow = _thook(
        {"type": "slide", "direction": "left", "shadow_strength": 0.0}
    )(a, b, 0.5, dict(ctx))
    assert int(noshadow[45, 74, 0]) == 220  # 关阴影后边界不压暗
    assert int(noshadow[45, 10, 0]) == 220


def test_slide_motion_blur_changes_boundary_and_keeps_shape():
    a, b = _solid(RED), _solid(BLUE)
    ctx = _tctx()
    plain = _thook({"type": "slide", "direction": "left"})(a, b, 0.5, dict(ctx))
    blurred = _thook(
        {"type": "slide", "direction": "left", "motion_blur": 4, "shadow_strength": 0.0}
    )(a, b, 0.5, dict(ctx))
    assert blurred.dtype == np.uint8 and blurred.shape == (H, W, 3)
    assert not np.array_equal(plain, blurred)
    # 模糊后边界附近出现红蓝混合过渡带
    row = blurred[45, :, :].astype(np.int32)
    mixed = (row[:, 0] > 60) & (row[:, 0] < 190) & (row[:, 2] > 60) & (row[:, 2] < 190)
    assert int(mixed.sum()) >= 2


def test_wipe_direction_feather_and_shadow_not_applied():
    a, b = _solid(RED), _solid(BLUE)
    ctx = _tctx()
    wl = _thook({"type": "wipe", "direction": "left", "feather": 0.04})(
        a, b, 0.5, dict(ctx)
    )
    assert wl[45, 20, 2] > 180 and wl[45, 140, 0] > 180
    # 羽化带内是混合值
    mid_band = wl[45, 76:88, :].astype(np.int32)
    assert ((mid_band[:, 0] > 40) & (mid_band[:, 0] < 210)).any()
    assert ((mid_band[:, 2] > 40) & (mid_band[:, 2] < 210)).any()
    wr = _thook({"type": "wipe", "direction": "right", "feather": 0.04})(
        a, b, 0.5, dict(ctx)
    )
    assert wr[45, 20, 0] > 160 and wr[45, 140, 2] > 160
    wu = _thook({"type": "wipe", "direction": "up", "feather": 0.04})(
        a, b, 0.5, dict(ctx)
    )
    assert wu[10, 80, 2] > 160 and wu[80, 80, 0] > 160
    wd = _thook({"type": "wipe", "direction": "down", "feather": 0.04})(
        a, b, 0.5, dict(ctx)
    )
    assert wd[10, 80, 0] > 160 and wd[80, 80, 2] > 160


def test_shrink_swap_phases_cards_rim_and_background():
    a, b = _solid(RED), _solid(BLUE)
    ctx = _tctx()
    hook = _thook("shrink_swap")
    # 阶段1末（u≈0.33）：A 缩成左侧小卡、B 作为右侧小卡淡入；四角露出暖深色背景
    o1 = hook(a, b, 0.32, dict(ctx))
    assert o1[45, 42, 0] > 170 and o1[45, 42, 2] < 90  # 左卡红
    assert o1[45, 118, 2] > 150 and o1[45, 118, 0] < 90  # 右卡蓝
    assert int(o1[2, 2].max()) < 50  # 背景暗色
    # 阶段2中点：两卡仍都是小卡（背景可见），不是满屏
    o2 = hook(a, b, 0.5, dict(ctx))
    assert int(o2[2, 2].max()) < 50
    assert int(o2[86, 158].max()) < 60
    # 阶段3末：B 放大接近满屏，A 淡出
    o3 = hook(a, b, 0.995, dict(ctx))
    assert int(o3[45, 80, 2]) > 200 and int(o3[45, 80, 0]) < 60
    red_left = int(((o3[:, :, 0] > 150) & (o3[:, :, 2] < 100)).sum())
    assert red_left < 50

    # 参数可调：关描边/阴影、换背景色、最小缩放 0.7
    custom = _thook(
        {
            "type": "shrink_swap",
            "min_scale": 0.7,
            "slot_span": 0.18,
            "radius": 0.0,
            "rim_strength": 0.0,
            "shadow_strength": 0.0,
            "bg": "#2010A0",
            "vignette": 0.0,
        }
    )
    oc = custom(a, b, 0.32, dict(ctx))
    assert oc[2, 2, 2] > 120 and oc[2, 2, 0] > 15  # 自定义蓝紫背景
    assert oc[45, 42, 0] > 170  # 0.7 缩放左卡覆盖到 x≈42


# ---------------------------------------------------------------------------
# 段内 mask_focus
# ---------------------------------------------------------------------------


def test_mask_focus_heart_dim_glow_rim_and_fade():
    frame = _solid(GRAY)
    ctx = _sctx()
    base = _shook(
        {"type": "mask_focus", "params": {"shape": "heart", "width": 0.6, "center": [0.5, 0.5]}}
    )
    o = base(frame, 0.1, 0.1, dict(ctx))
    # 默认圈外压暗（outside_opacity 默认 0.35）：角暗、心形中心保持
    assert o[2, 2].mean() < GRAY.mean() * 0.5
    assert np.abs(o[45, 80].astype(np.float32) - GRAY).max() <= 2

    # 强压暗 + 暖黑 + 光晕 + 内描边
    rich = _shook(
        {
            "type": "mask_focus",
            "params": {
                "shape": "heart",
                "width": 0.55,
                "fade_in": 0.1,
                "fade_out": 0.1,
                "outside_opacity": 0.045,
                "outside_color": "#140c08",
                "halo_color": "#ffc56b",
                "halo_blur": 6,
                "halo_strength": 0.8,
                "rim_color": "#ffd98a",
                "rim_blur": 2,
                "rim_strength": 0.9,
            },
        }
    )
    # fade_in 起点的环境强度 ≈0 → 不改画面
    assert np.array_equal(rich(frame, 0.0, 0.0, dict(ctx)), frame)
    orich = rich(frame, 0.25, 0.5, {**ctx, "duration": 0.5})
    assert orich[2, 2].mean() < 26  # 深暖黑压暗（灰 120 → ~18）
    assert orich[2, 2, 1] < orich[2, 2, 0]  # 暖黑略偏红
    plain_dim = _shook(
        {
            "type": "mask_focus",
            "params": {"shape": "heart", "width": 0.55, "outside_opacity": 0.045, "outside_color": "#140c08"},
        }
    )(frame, 0.25, 0.5, {**ctx, "duration": 0.5})
    # 光晕/描边让心形边缘附近明显更亮
    assert float(orich.astype(np.float32).sum()) > float(plain_dim.astype(np.float32).sum()) + 5000
    rim_diff = np.abs(orich.astype(np.int32) - plain_dim.astype(np.int32)).sum(axis=2)
    assert int((rim_diff > 30).sum()) > 30

    # 淡出末尾 env→0 返回原图；invert 反转聚焦区
    assert np.array_equal(rich(frame, 0.4999, 0.9998, {**ctx, "duration": 0.5}), frame)
    inv = _shook(
        {"type": "mask_focus", "params": {"shape": "circle", "width": 0.4, "invert": True, "outside_opacity": 0.1}}
    )(frame, 0.1, 0.1, dict(ctx))
    assert inv[45, 80].mean() < 30  # 圆内变暗
    assert inv[2, 2].mean() > GRAY.mean() - 3  # 圆外保持


def test_mask_focus_keyframes_move_and_pulse():
    frame = _solid(GRAY)
    ctx = _sctx()
    hook = _shook(
        {
            "type": "mask_focus",
            "params": {
                "shape": "circle",
                "outside_opacity": 0.08,
                "easing": "linear",
                "keyframes": [
                    {"t": 0.0, "width": 0.25, "center": [0.25, 0.5]},
                    {"t": 0.4, "width": 0.25, "center": [0.75, 0.5]},
                ],
            },
        }
    )
    early = hook(frame, 0.0, 0.0, dict(ctx))
    late = hook(frame, 0.4, 1.0, dict(ctx))
    assert early[45, 40].mean() > 110 and early[45, 120].mean() < 30
    assert late[45, 120].mean() > 110 and late[45, 40].mean() < 30
    mid = hook(frame, 0.2, 0.5, dict(ctx))
    assert mid[45, 80].mean() > 100  # 中点聚焦居中
    assert mid[45, 40].mean() < 40 and mid[45, 120].mean() < 40

    pulsed = _shook(
        {
            "type": "mask_focus",
            "params": {
                "shape": "circle",
                "width": 0.3,
                "outside_opacity": 0.05,
                "pulse": {"amount": 0.15, "hz": 2.5, "phase": 0.0},
            },
        }
    )
    a = pulsed(frame, 0.0, 0.0, dict(ctx))
    b = pulsed(frame, 0.1, 0.25, dict(ctx))
    assert not np.array_equal(a, b)
    # 脉冲放大时聚焦区域（亮像素）变多
    bright_a = int((a.mean(axis=2) > 80).sum())
    bright_b = int((b.mean(axis=2) > 80).sum())
    assert bright_b > bright_a


def test_mask_focus_shapes_rect_text_image(tmp_path):
    frame = _solid(GRAY)
    ctx = _sctx()
    for shape in ("circle", "ellipse", "rect", "rounded_rect"):
        hook = _shook(
            {"type": "mask_focus", "params": {"shape": shape, "width": 0.45, "outside_opacity": 0.1}}
        )
        o = hook(frame, 0.1, 0.1, dict(ctx))
        assert o[45, 80].mean() > 110, shape
        assert o[2, 2].mean() < 30, shape

    # 文字蒙版：CUTLENS 居中，字内保留、字外压暗
    thook = _shook(
        {
            "type": "mask_focus",
            "params": {
                "shape": "text",
                "text": "CUT",
                "font_size": 60,
                "width": 0.9,
                "outside_opacity": 0.05,
            },
        }
    )
    ot = thook(frame, 0.1, 0.1, dict(ctx))
    diff = np.abs(ot.astype(np.int32) - frame.astype(np.int32)).sum(axis=2)
    assert int((diff < 12).sum()) > 20  # 字形内部保留
    assert ot[2, 2].mean() < 30  # 字外压暗
    assert diff.max() > 100

    # 图片蒙版：白圆黑底 PNG → 圆内保留、圆外压暗
    img_path = tmp_path / "mask.png"
    m = Image.new("L", (80, 80), 0)
    from PIL import ImageDraw

    ImageDraw.Draw(m).ellipse([10, 10, 69, 69], fill=255)
    m.save(img_path)
    ihook = _shook(
        {
            "type": "mask_focus",
            "params": {
                "shape": "image",
                "image": "mask.png",
                "width": 0.8,
                "outside_opacity": 0.1,
            },
        },
        plan_dir=tmp_path,
    )
    oi = ihook(frame, 0.1, 0.1, dict(ctx))
    assert oi[45, 80].mean() > 110
    assert oi[2, 2].mean() < 30
    # 检查资源可用性：不存在的图片/字体在 dry-run/lint 阶段即报错
    spec = normalize_effect_spec(
        {"type": "mask_focus", "params": {"shape": "image", "image": "nope.png"}},
        kind="segment",
    )
    with pytest.raises(EffectError) as ei:
        check_effect_available(spec, tmp_path, kind="segment", what="段 1")
    assert "图片不存在" in str(ei.value)


# ---------------------------------------------------------------------------
# 自定义插件
# ---------------------------------------------------------------------------

_PLUGIN = '''
import numpy as np

CALLS = []

def blend_avg(out_frame, in_frame, u, ctx):
    CALLS.append(("t", u, ctx["frame_index"], ctx["frame_count"], tuple(ctx["params"].items())))
    return ((out_frame.astype(np.uint16) + in_frame.astype(np.uint16)) // 2).astype(np.uint8)

def marker(frame, t, u, ctx):
    CALLS.append(("s", t, u, ctx["frame_index"], ctx["effect_frame_index"], ctx["effect_frame_count"], ctx["segment_index"], ctx["effect_index"], ctx["width"], ctx["height"], ctx["fps"]))
    out = frame.copy()
    out[:8, :8] = (7, 200, 33)
    return out

def bad_dtype(frame, t, u, ctx):
    return frame.astype(np.float32)

def bad_shape(frame, t, u, ctx):
    return frame[:-2]

def boom(frame, t, u, ctx):
    raise RuntimeError("kaboom")
'''


def _plugin_dir(tmp_path):
    (tmp_path / "fx_plugin.py").write_text(_PLUGIN, encoding="utf-8")
    return tmp_path


def test_custom_plugins_load_call_and_receive_ctx(tmp_path):
    _plugin_dir(tmp_path)
    tspec = normalize_effect_spec(
        {"type": "custom", "params": {"module": "fx_plugin.py", "callable": "blend_avg", "k": 3}},
        kind="transition",
    )
    thook = resolve_transition_hook(tspec, tmp_path)
    a, b = _solid(RED), _solid(BLUE)
    out = thook(a, b, 0.25, {**_tctx(), "frame_index": 4, "params": tspec.params})
    assert out.dtype == np.uint8 and out.shape == (H, W, 3)
    expect = ((RED.astype(np.uint16) + BLUE.astype(np.uint16)) // 2).astype(np.uint8)
    assert np.array_equal(out[0, 0], expect)
    mod = fx._load_module(str(tmp_path / "fx_plugin.py"), None)
    rec = mod.CALLS[-1]
    assert rec[0] == "t" and rec[1] == 0.25 and rec[2] == 4 and rec[3] == 10

    sspec = normalize_effect_spec(
        {"type": "custom", "params": {"module": "fx_plugin.py", "callable": "marker"}},
        kind="segment",
    )
    shook = resolve_segment_hook(sspec, tmp_path)
    frame = _solid(GRAY)
    ctx = {**_sctx(), "params": sspec.params}
    out2 = shook(frame, 0.12, 0.3, ctx)
    assert tuple(out2[0, 0]) == (7, 200, 33)
    assert np.array_equal(out2[10:, :], frame[10:, :])
    rec2 = mod.CALLS[-1]
    assert rec2[0] == "s" and rec2[1] == 0.12 and rec2[3] == 0
    # 自定义段内 hook 的 ctx 由调用方（fxrender）填充；单元直接调用时保留传入值
    assert rec2[8] == W and rec2[9] == H and rec2[10] == 25.0


@pytest.mark.parametrize(
    ("callable_name", "needle"),
    [
        ("bad_dtype", "uint8"),
        ("bad_shape", "尺寸"),
        ("boom", "kaboom"),
    ],
)
def test_custom_plugin_bad_return_or_exception_wrapped(tmp_path, callable_name, needle):
    _plugin_dir(tmp_path)
    spec = normalize_effect_spec(
        {"type": "custom", "params": {"module": "fx_plugin.py", "callable": callable_name}},
        kind="segment",
    )
    hook = resolve_segment_hook(spec, tmp_path)
    with pytest.raises(EffectError) as ei:
        hook(_solid(GRAY), 0.0, 0.0, _sctx())
    assert needle in str(ei.value)
    assert "fx_plugin.py" in str(ei.value)


def test_custom_plugin_missing_module_or_callable(tmp_path):
    _plugin_dir(tmp_path)
    for params, needle in (
        ({"module": "nope.py"}, "不存在"),
        ({"module": "fx_plugin.py", "callable": "missing"}, "找不到可调用对象"),
    ):
        spec = EffectSpec("custom", params)
        with pytest.raises(EffectError) as ei:
            check_effect_available(spec, tmp_path, kind="transition", what="段 1")
        assert needle in str(ei.value)

    broken_dir = tmp_path / "broken"
    broken_dir.mkdir()
    (broken_dir / "bad_fx.py").write_text("raise RuntimeError('load fail')\n", encoding="utf-8")
    spec2 = EffectSpec("custom", {"module": "bad_fx.py"})
    with pytest.raises(EffectError) as ei2:
        check_effect_available(spec2, broken_dir, kind="segment")
    assert "加载自定义特效模块 bad_fx.py 失败" in str(ei2.value)


def test_custom_plugin_relative_module_requires_plan_dir():
    spec = EffectSpec("custom", {"module": "fx_plugin.py"})
    with pytest.raises(EffectError) as ei:
        check_effect_available(spec, None, kind="transition")
    assert "计划路径未知" in str(ei.value)


def test_effect_alias_crossfade_maps_to_dissolve():
    spec = normalize_effect_spec("crossfade", kind="transition")
    assert spec.type == "dissolve"
    hook = resolve_transition_hook(spec, None)
    mid = hook(_solid(RED), _solid(BLUE), 0.5, _tctx())
    assert abs(int(mid[0, 0, 0]) - 125) <= 2


def test_mask_focus_hook_exports_helpers():
    # 缓动函数边界
    for name in fx.EASINGS:
        assert abs(fx._ease(0.0, name)) < 1e-9
        assert abs(fx._ease(1.0, name) - 1.0) < 1e-9
    assert fx._rgba_tuple("#ff8000") == (255, 128, 0)


def test_planar_replace_registered_as_segment_builtin(tmp_path):
    assert "planar_replace" in fx.SEGMENT_TYPES
    spec = normalize_effect_spec(
        {"type": "planar_replace", "params": {"image": "p.png"}}, kind="segment"
    )
    assert spec.type == "planar_replace"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(tmp_path / "p.png")
    check_effect_available(spec, tmp_path, kind="segment", what="段 1 effects[1]")
    with pytest.raises(EffectError) as ei:
        normalize_effect_spec({"type": "sparkle"}, kind="segment")
    assert "mask_focus/planar_replace" in str(ei.value)


# ---------------------------------------------------------------------------
# fxpresets 预设参数校验（module == cutlens.fxpresets）
# ---------------------------------------------------------------------------

_PRESET_NAMES = (
    "ripple",
    "shake",
    "zoom_pulse",
    "flash",
    "vignette",
    "grain",
    "rgb_split",
    "glitch",
    "soft_glow",
)


def test_fxpreset_shorthand_typo_param_fails_check_and_hook():
    spec = normalize_effect_spec(
        {"type": "custom", "params": {"preset": "ripple", "amplitude": 12}},
        kind="segment",
    )
    with pytest.raises(EffectError) as ei:
        check_effect_available(spec, None, kind="segment", what="段 1 effects[1]")
    msg = str(ei.value)
    assert "段 1 effects[1]" in msg
    assert "未知参数 amplitude" in msg
    assert "amplitude_px" in msg and "wavelength_px" in msg
    with pytest.raises(EffectError) as ei2:
        resolve_segment_hook(spec, None, what="段 1 effects[1]")
    msg2 = str(ei2.value)
    assert "段 1 effects[1]" in msg2
    assert "未知参数 amplitude" in msg2

    raw = EffectSpec("custom", {"preset": "ripple", "amplitude": 12})
    with pytest.raises(EffectError) as ei3:
        check_effect_available(raw, None, kind="segment", what="段 2")
    assert "段 2" in str(ei3.value) and "未知参数 amplitude" in str(ei3.value)


def test_explicit_fxpresets_module_validates_params():
    bad = EffectSpec(
        "custom",
        {
            "module": "cutlens.fxpresets",
            "callable": "ripple",
            "amplitude": 12,
        },
    )
    with pytest.raises(EffectError) as ei:
        check_effect_available(bad, None, kind="segment", what="段 2 effects[1]")
    msg = str(ei.value)
    assert "段 2 effects[1]" in msg
    assert "未知参数 amplitude" in msg
    assert "amplitude_px" in msg

    for params, needles in (
        ({"amplitude_px": -3}, ("amplitude_px", ">= 0", "-3")),
        ({"shimmer": 2}, ("shimmer", "[0, 1]")),
        ({"center": [0.5]}, ("[x, y]",)),
        ({"peak_t": "0.5"}, ("数字", "str")),
    ):
        spec = EffectSpec(
            "custom",
            {"module": "cutlens.fxpresets", "callable": "ripple", **params},
        )
        with pytest.raises(EffectError) as ei:
            check_effect_available(spec, None, kind="segment", what="段 1")
        for needle in needles:
            assert needle in str(ei.value), (needle, str(ei.value))

    good = EffectSpec(
        "custom",
        {
            "module": "cutlens.fxpresets",
            "callable": "ripple",
            "center": [0.2, 0.5],
            "amplitude_px": 12.0,
            "peak_t": 0.0,
        },
    )
    check_effect_available(good, None, kind="segment", what="段 1")
    hook = resolve_segment_hook(good, None, what="段 1")
    frame = _solid(GRAY)
    out = hook(frame, 0.0, 0.0, {**_sctx(), "params": good.params, "duration": 1.0})
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert not np.array_equal(out, frame)


def test_load_custom_callable_validates_fxpreset_params():
    spec = EffectSpec(
        "custom",
        {"module": "cutlens.fxpresets", "callable": "flash", "strength": 3},
    )
    with pytest.raises(EffectError) as ei:
        load_custom_callable(spec, None, kind="segment")
    msg = str(ei.value)
    assert "strength" in msg and "[0, 1]" in msg


def test_explicit_fxpresets_unknown_callable_lists_preset_names():
    spec = EffectSpec(
        "custom", {"module": "cutlens.fxpresets", "callable": "sparkle"}
    )
    with pytest.raises(EffectError) as ei:
        check_effect_available(spec, None, kind="segment", what="段 1")
    msg = str(ei.value)
    assert "sparkle" in msg and "未知特效预设" in msg
    for name in _PRESET_NAMES:
        assert name in msg, name


def test_handwritten_plugin_params_not_schema_validated(tmp_path):
    _plugin_dir(tmp_path)
    spec = normalize_effect_spec(
        {
            "type": "custom",
            "params": {
                "module": "fx_plugin.py",
                "callable": "marker",
                "anything": "goes",
                "amplitude": -5,
            },
        },
        kind="segment",
    )
    check_effect_available(spec, tmp_path, kind="segment", what="段 1")
    hook = resolve_segment_hook(spec, tmp_path, what="段 1")
    frame = _solid(GRAY)
    out = hook(frame, 0.12, 0.3, {**_sctx(), "params": spec.params})
    assert tuple(out[0, 0]) == (7, 200, 33)
