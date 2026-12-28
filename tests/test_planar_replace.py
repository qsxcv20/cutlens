"""planar_replace 平面替换特效：参数校验、资源校验、透视贴图、自动色键跟踪、渲染集成。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from cutlens import fxrender, planar_track
from cutlens import planar as planar_mod
from cutlens.effects import (
    EffectError,
    check_effect_available,
    normalize_effect_spec,
    normalize_segment_effects,
    resolve_segment_hook,
)

W, H = 160, 90
BASE = (40, 50, 80)
POSTER_RED = (230, 20, 20)
BOARD_GREEN = (107, 129, 85)  # #6b8155 真实绿板色（hue≈90°, sat≈0.34）
BOARD_GREEN2 = (111, 132, 86)  # #6f8456 真实绿板色（hue≈87.4°, sat≈0.35）

# 取自真实绿板板面跟踪数据的扁平 8 数字 quad 样本（只读内联，供测试用）
_REAL_BOARD_QUADS: dict[str, list[float]] = {
    "0": [304.2, 631.92, 442.72, 628.48, 438.59, 731.92, 300.12, 725.29],
    "45": [154.79, 85.26, 638.31, 87.5, 612.55, 432.62, 128.32, 421.56],
    "90": [142.93, 78.98, 625.51, 80.14, 608.67, 418.81, 124.52, 421.16],
    "258": [64.85, 96.08, 414.66, 64.71, 384.83, 368.38, 30.21, 382.34],
    "360": [60.72, 78.98, 418.33, 54.06, 397.92, 357.0, 27.43, 369.21],
}
_REAL_BOARD_TRACK: dict[str, Any] = {
    "fps": 24,
    "width": 720,
    "height": 1280,
    "note": "quads = green board face fitted lines offset outward by 8px normal (covers green bevel)",
    "quads": _REAL_BOARD_QUADS,
}


def _solid(color: tuple[int, int, int] = BASE, w: int = W, h: int = H) -> np.ndarray:
    return np.full((h, w, 3), color, dtype=np.uint8)


def _poster(path: Path, size: tuple[int, int] = (40, 40), color: tuple[int, int, int] = POSTER_RED) -> Path:
    Image.new("RGB", size, color).save(path)
    return path


def _track_file(path: Path, quads: dict[str, Any]) -> Path:
    path.write_text(json.dumps({"quads": quads}), encoding="utf-8")
    return path


def _spec(params: dict, kind: str = "segment"):
    return normalize_effect_spec({"type": "planar_replace", "params": params}, kind=kind)


def _hook(params: dict, plan_dir: Path):
    return resolve_segment_hook(_spec(params), plan_dir, what="段 1 effects[1]")


def _ctx(fps: float = 10.0, **extra):
    ctx = {"fps": fps, "width": W, "height": H}
    ctx.update(extra)
    return ctx


def _ffmpeg_or_skip() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    return ffmpeg


def _encode_frames(tmp_path: Path, frames: list[np.ndarray], fps: float, name: str) -> Path:
    ffmpeg = _ffmpeg_or_skip()
    h, w = frames[0].shape[:2]
    out = tmp_path / name
    raw = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames)
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:g}",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "10",
            str(out),
        ],
        input=raw,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")[:400]
    return out


def _green_motion_frames(n: int = 16, w: int = W, h: int = H) -> tuple[list[np.ndarray], list[list[tuple[float, float]]]]:
    frames: list[np.ndarray] = []
    quads: list[list[tuple[float, float]]] = []
    for i in range(n):
        im = Image.new("RGB", (w, h), (90, 95, 100))
        dr = ImageDraw.Draw(im)
        x0 = 20 + i * 5
        y0 = 20.0
        qw = 50.0
        qh = 40.0
        tilt = i * 1.2
        quad = [
            (x0 + tilt * 0.4, y0),
            (x0 + qw + tilt, y0 + tilt),
            (x0 + qw, y0 + qh),
            (x0, y0 + qh),
        ]
        dr.polygon(quad, fill=(0, 200, 0))
        frames.append(np.asarray(im))
        quads.append(quad)
    return frames, quads


# ---------------------------------------------------------------------------
# 规范化 / 校验
# ---------------------------------------------------------------------------


def test_planar_replace_defaults_and_full_params():
    spec = _spec({"image": " poster.png "})
    assert spec.type == "planar_replace"
    p = spec.params
    assert p["image"] == "poster.png"
    assert p["track"] is None
    assert p["frame_offset"] == 0
    assert p["expand"] == 1.0
    assert p["feather"] == 1.0
    assert p["background"] is None
    assert p["fit"] == "contain"
    assert p["padding"] == pytest.approx(0.02)
    assert p["image_offset"] == [0.0, 0.0]
    assert p["key_color"] == "#008000"
    assert p["hue_range"] == pytest.approx(45.0)
    assert p["min_saturation"] == pytest.approx(0.25)
    assert p["min_value"] == pytest.approx(0.25)
    assert p["min_area_fraction"] == pytest.approx(0.001)
    assert p["smooth_window"] == 5
    for key in (
        "key_color",
        "hue_range",
        "min_saturation",
        "min_value",
        "min_area_fraction",
        "smooth_window",
    ):
        assert p[key] == planar_track.DETECT_DEFAULTS[key], key

    full = _spec(
        {
            "image": "a.png",
            "track": "t.json",
            "frame_offset": 12,
            "expand": 1.05,
            "feather": 0,
            "background": ["#FF0000", "blue"],
            "fit": "Cover",
            "padding": 0.1,
            "image_offset": [0.1, -0.2],
            "key_color": "#00b140",
            "hue_range": 18,
            "min_saturation": 0.5,
            "min_value": 0.3,
            "min_area_fraction": 0.01,
            "smooth_window": 3,
        }
    ).params
    assert full["track"] == "t.json"
    assert full["frame_offset"] == 12
    assert full["expand"] == pytest.approx(1.05)
    assert full["feather"] == 0.0
    assert full["background"] == ["#ff0000", "#0000ff"]
    assert full["fit"] == "cover"
    assert full["image_offset"] == [0.1, -0.2]
    assert full["key_color"] == "#00b140"
    assert full["min_area_fraction"] == pytest.approx(0.01)
    assert full["smooth_window"] == 3

    # 通过段内 effects 写法规范化
    seg_effects = normalize_segment_effects(
        [{"type": "planar_replace", "start_t": 0.0, "params": {"image": "a.png"}}], index=2
    )
    assert seg_effects[0].effect.type == "planar_replace"
    assert seg_effects[0].effect.to_dict()["params"]["fit"] == "contain"


@pytest.mark.parametrize(
    ("params", "needle"),
    [
        ({}, "image"),
        ({"image": ""}, "image"),
        ({"image": 3}, "image"),
        ({"image": "a.png", "bogus": 1}, "不支持的参数"),
        ({"image": "a.png", "track": 123}, "track"),
        ({"image": "a.png", "track": "  "}, "track"),
        ({"image": "a.png", "frame_offset": 1.5}, "frame_offset"),
        ({"image": "a.png", "frame_offset": True}, "frame_offset"),
        ({"image": "a.png", "expand": 0}, "expand"),
        ({"image": "a.png", "expand": -1}, "expand"),
        ({"image": "a.png", "expand": "big"}, "expand"),
        ({"image": "a.png", "feather": -0.1}, "feather"),
        ({"image": "a.png", "fit": "fill"}, "fit"),
        ({"image": "a.png", "padding": -0.01}, "padding"),
        ({"image": "a.png", "padding": 0.6}, "padding"),
        ({"image": "a.png", "image_offset": [0.1]}, "image_offset"),
        ({"image": "a.png", "image_offset": "x"}, "image_offset"),
        ({"image": "a.png", "image_offset": [2, 0]}, "image_offset"),
        ({"image": "a.png", "background": "notacolor"}, "background"),
        ({"image": "a.png", "background": ["#ff0000"]}, "background"),
        ({"image": "a.png", "background": ["#ff0000", "nope"]}, "background"),
        ({"image": "a.png", "key_color": "zzz"}, "key_color"),
        ({"image": "a.png", "hue_range": 0}, "hue_range"),
        ({"image": "a.png", "hue_range": 181}, "hue_range"),
        ({"image": "a.png", "min_saturation": 1.2}, "min_saturation"),
        ({"image": "a.png", "min_value": -0.1}, "min_value"),
        ({"image": "a.png", "min_area_fraction": -0.01}, "min_area_fraction"),
        ({"image": "a.png", "min_area_fraction": 1.5}, "min_area_fraction"),
        ({"image": "a.png", "min_area_fraction": "x"}, "min_area_fraction"),
        ({"image": "a.png", "smooth_window": 0}, "smooth_window"),
        ({"image": "a.png", "smooth_window": 2.5}, "smooth_window"),
    ],
)
def test_planar_replace_param_errors(params, needle):
    with pytest.raises(EffectError) as ei:
        normalize_segment_effects(
            [{"type": "planar_replace", "start_t": 0.0, "params": params}], index=0
        )
    msg = str(ei.value)
    assert needle in msg
    assert "segments[0].effects[0]" in msg


def test_planar_replace_is_segment_only():
    with pytest.raises(EffectError) as ei:
        normalize_effect_spec({"type": "planar_replace", "params": {"image": "a.png"}}, kind="transition")
    assert "未知转场类型" in str(ei.value)


def test_planar_replace_resource_validation(tmp_path):
    _poster(tmp_path / "poster.png")
    valid = _spec({"image": "poster.png"})
    check_effect_available(valid, tmp_path, kind="segment", what="段 1 effects[1]")

    # 缺图片 / 坏图片
    with pytest.raises(EffectError) as ei:
        check_effect_available(_spec({"image": "missing.png"}), tmp_path, kind="segment", what="段 1 effects[1]")
    assert "段 1 effects[1]：planar_replace 图片不存在" in str(ei.value)

    (tmp_path / "bad.png").write_text("not an image", encoding="utf-8")
    with pytest.raises(EffectError) as ei:
        check_effect_available(_spec({"image": "bad.png"}), tmp_path, kind="segment")
    assert "无法读取" in str(ei.value)

    quad = [[10, 10], [60, 10], [60, 50], [10, 50]]
    _track_file(tmp_path / "ok.json", {"0": quad})
    check_effect_available(_spec({"image": "poster.png", "track": "ok.json"}), tmp_path, kind="segment")
    # 扁平 8 数字写法同样通过资源校验
    _track_file(tmp_path / "ok_flat.json", {"0": [10, 10, 60, 10, 60, 50, 10, 50]})
    check_effect_available(
        _spec({"image": "poster.png", "track": "ok_flat.json"}), tmp_path, kind="segment"
    )

    with pytest.raises(EffectError) as ei:
        check_effect_available(_spec({"image": "poster.png", "track": "nope.json"}), tmp_path, kind="segment")
    assert "track 文件不存在" in str(ei.value)

    bad_cases = [
        ("{not json", "JSON 解析失败"),
        (json.dumps({"quads": []}), "quads"),
        (json.dumps({"quads": {"abc": quad}}), "帧号"),
        (json.dumps({"quads": {"0": quad[:3]}}), "4 个"),
        (json.dumps({"quads": {"0": [[10, 10], [60], [60, 50], [10, 50]]}}), "[x,y]"),
        (json.dumps({"quads": {"0": [[10, 10], ["x", 10], [60, 50], [10, 50]]}}), "有限数字"),
        (json.dumps({"quads": {"0": [[10, 10], [10, 10], [10, 10], [10, 10]]}}), "退化"),
        # 三点共线（不可逆）/ 凹陷 / 自交：校验期即拒绝（lint R9 / dry-run 同路径）
        (json.dumps({"quads": {"0": [[0, 0], [1, 0], [2, 0], [1, 1]]}}), "凸四边形"),
        (json.dumps({"quads": {"0": [[0, 0], [100, 0], [100, 100], [20, 20]]}}), "凸四边形"),
        (json.dumps({"quads": {"0": [[0, 0], [100, 100], [90, 0], [0, 90]]}}), "凸四边形"),
        # 扁平 8 数字写法：错误长度/类型/退化/非凸/自交同样拒绝
        (json.dumps({"quads": {"0": [10, 10, 60, 10, 60, 50, 10]}}), "8 个"),
        (json.dumps({"quads": {"0": [10, 10, 60, 10, 60, 50, 10, 50, 1]}}), "8 个"),
        (json.dumps({"quads": {"0": [10, 20, 30, 40]}}), "[x,y]"),
        (json.dumps({"quads": {"0": [10, 10, 60, "x", 60, 50, 10, 50]}}), "有限数字"),
        (json.dumps({"quads": {"0": [10, 10, True, 10, 60, 50, 10, 50]}}), "有限数字"),
        (json.dumps({"quads": {"0": [5, 5, 5, 5, 5, 5, 5, 5]}}), "退化"),
        (json.dumps({"quads": {"0": [0, 0, 1, 0, 2, 0, 1, 1]}}), "凸四边形"),
        (json.dumps({"quads": {"0": [0, 0, 100, 0, 100, 100, 20, 20]}}), "凸四边形"),
        (json.dumps({"quads": {"0": [0, 0, 100, 100, 90, 0, 0, 90]}}), "凸四边形"),
    ]
    for i, (text, needle) in enumerate(bad_cases):
        f = tmp_path / f"bad_{i}.json"
        f.write_text(text, encoding="utf-8")
        with pytest.raises(EffectError) as ei:
            check_effect_available(
                _spec({"image": "poster.png", "track": f.name}), tmp_path, kind="segment", what="段 1 effects[1]"
            )
        assert needle in str(ei.value), (i, str(ei.value))

    # 相对资源路径需要计划目录
    with pytest.raises(EffectError) as ei:
        check_effect_available(_spec({"image": "poster.png"}), None, kind="segment")
    assert "计划路径未知" in str(ei.value)


def test_lint_r9_and_dry_run_validate_planar_files(tmp_path):
    from cutlens.lint import run_lint
    from cutlens.recipes import get_recipe

    _poster(tmp_path / "poster.png")
    plan_path = tmp_path / "plan.json"
    bad_plan = {
        "style": "full_clip",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "缺图片",
                "effects": [
                    {"type": "planar_replace", "start_t": 0.0, "params": {"image": "missing.png"}}
                ],
            },
            {
                "start_t": 1.0,
                "end_t": 2.0,
                "reason": "坏 track",
                "effects": [
                    {
                        "type": "planar_replace",
                        "start_t": 0.0,
                        "params": {"image": "poster.png", "track": "broken.json"},
                    }
                ],
            },
            {
                "start_t": 2.0,
                "end_t": 3.0,
                "reason": "凹 quad",
                "effects": [
                    {
                        "type": "planar_replace",
                        "start_t": 0.0,
                        "params": {"image": "poster.png", "track": "concave.json"},
                    }
                ],
            },
        ],
    }
    (tmp_path / "broken.json").write_text("{oops", encoding="utf-8")
    _track_file(
        tmp_path / "concave.json", {"0": [[0, 0], [100, 0], [100, 100], [20, 20]]}
    )
    rep_bad = run_lint(bad_plan, get_recipe("high-energy"), plan_path=plan_path)
    r9 = [f for f in rep_bad.errors if f.rule == "R9"]
    msgs = [f.message for f in r9]
    assert any("planar_replace 图片不存在" in m for m in msgs)
    assert any("track JSON 解析失败" in m for m in msgs)
    assert any("凸四边形" in m for m in msgs)

    _track_file(tmp_path / "track.json", {"0": [[10, 10], [100, 10], [100, 60], [10, 60]]})
    good_plan = {
        "style": "full_clip",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "正常",
                "effects": [
                    {
                        "type": "planar_replace",
                        "start_t": 0.0,
                        "params": {"image": "poster.png", "track": "track.json"},
                    }
                ],
            }
        ],
    }
    rep_good = run_lint(good_plan, get_recipe("high-energy"), plan_path=plan_path)
    assert [f for f in rep_good.errors if f.rule == "R9"] == []

    # dry-run 同样在预检期报 planar_replace 资源错误
    from cutlens.analyze import analyze_video
    from cutlens.render import dry_run_plan
    from cutlens.workspace import Workspace

    _ffmpeg_or_skip()
    clip = _encode_frames(tmp_path, [_solid((30, 40, 50)) for _ in range(10)], 10.0, "dry.mp4")
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, clip, fps=10.0, embedder_name="hash")
    dry_plan = {
        "video": vid,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "预检",
                "effects": [
                    {"type": "planar_replace", "start_t": 0.0, "params": {"image": "missing.png"}}
                ],
            }
        ],
    }
    report = dry_run_plan(ws, dry_plan, tmp_path / "out.mp4", plan_path=plan_path)
    assert report["ok"] is False
    assert any("planar_replace 图片不存在" in e for e in report["errors"])

    # dry-run 同样预检 quad 几何（凹陷/自交/共线）
    dry_quad_plan = {
        "video": vid,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "预检凹 quad",
                "effects": [
                    {
                        "type": "planar_replace",
                        "start_t": 0.0,
                        "params": {"image": "poster.png", "track": "concave.json"},
                    }
                ],
            }
        ],
    }
    report_q = dry_run_plan(ws, dry_quad_plan, tmp_path / "out_q.mp4", plan_path=plan_path)
    assert report_q["ok"] is False
    assert any("凸四边形" in e for e in report_q["errors"])


# ---------------------------------------------------------------------------
# 轨道 JSON 模式：透视 / 参数
# ---------------------------------------------------------------------------


def test_planar_replace_track_warp_basic_and_outside(tmp_path):
    _poster(tmp_path / "poster.png")
    quad = [[40, 5], [120, 5], [120, 85], [40, 85]]  # 80×80 方形，海报 40×40 正好铺满
    _track_file(tmp_path / "t.json", {"0": quad})
    hook = _hook({"image": "poster.png", "track": "t.json", "feather": 0, "padding": 0}, tmp_path)
    frame = _solid()
    out = hook(frame, 0.05, 0.5, _ctx())
    assert out.dtype == np.uint8 and out.shape == frame.shape
    assert out[45, 80].tolist() == list(POSTER_RED)
    assert out[25, 60].tolist() == list(POSTER_RED)
    assert out[65, 100].tolist() == list(POSTER_RED)
    # 外部像素原样保留
    assert np.array_equal(out[2, 5], frame[2, 5])
    assert np.array_equal(out[88, 150], frame[88, 150])
    assert np.array_equal(out[45, 10], frame[45, 10])
    # 默认 padding 0.02：四边形角落留出透明边（原帧透出），中心仍是海报
    hook_pad = _hook({"image": "poster.png", "track": "t.json", "feather": 0}, tmp_path)
    out_pad = hook_pad(frame, 0.05, 0.5, _ctx())
    assert out_pad[45, 80].tolist() == list(POSTER_RED)
    assert np.array_equal(out_pad[6, 41], frame[6, 41])


def test_planar_replace_perspective_homography_orientation(tmp_path):
    poster = Image.new("RGB", (64, 64), (0, 0, 0))
    dr = ImageDraw.Draw(poster)
    dr.rectangle([0, 0, 31, 31], fill=(255, 0, 0))  # TL 红
    dr.rectangle([32, 0, 63, 31], fill=(0, 255, 0))  # TR 绿
    dr.rectangle([32, 32, 63, 63], fill=(0, 0, 255))  # BR 蓝
    dr.rectangle([0, 32, 31, 63], fill=(255, 255, 0))  # BL 黄
    poster.save(tmp_path / "quad.png")
    quad = [[55, 8], [115, 18], [103, 82], [35, 70]]
    _track_file(tmp_path / "t.json", {"0": quad})
    frame = _solid((20, 20, 20))
    hook = _hook(
        {
            "image": "quad.png",
            "track": "t.json",
            "fit": "stretch",
            "padding": 0,
            "feather": 0,
        },
        tmp_path,
    )
    out = hook(frame, 0.05, 0.5, _ctx())
    h = planar_mod.compute_homography(
        [[0, 0], [64, 0], [64, 64], [0, 64]], quad
    )
    # homography 把海报四角映射到 quad 四角
    for src, dst in zip([[0, 0], [64, 0], [64, 64], [0, 64]], quad, strict=True):
        p = h @ np.array([src[0], src[1], 1.0])
        assert p[0] / p[2] == pytest.approx(dst[0], abs=1e-6)
        assert p[1] / p[2] == pytest.approx(dst[1], abs=1e-6)

    expectations = [
        ((16, 16), [0], [1, 2]),  # TL 红
        ((48, 16), [1], [0, 2]),  # TR 绿
        ((48, 48), [2], [0, 1]),  # BR 蓝
        ((16, 48), [0, 1], [2]),  # BL 黄
    ]
    for (sx, sy), highs, lows in expectations:
        tp = h @ np.array([sx, sy, 1.0])
        tx, ty = tp[0] / tp[2], tp[1] / tp[2]
        px = int(np.floor(tx))
        py = int(np.floor(ty))
        got = out[py, px].astype(np.int32)
        for ch in highs:
            assert got[ch] > 190, (sx, sy, tx, ty, got)
        # 其余通道应明显低于主色（透视插值可能略混色，仍应显著）
        for ch in lows:
            assert got[ch] < 90, (sx, sy, got)
    # 透视四边形外的像素不变
    assert np.array_equal(out[2, 150], frame[2, 150])


def test_planar_replace_expand_scales_quad_around_centroid(tmp_path):
    _poster(tmp_path / "poster.png")
    quad = [[60, 30], [100, 30], [100, 60], [60, 60]]
    _track_file(tmp_path / "t.json", {"0": quad})
    frame = _solid()
    plain = _hook(
        {"image": "poster.png", "track": "t.json", "feather": 0, "padding": 0, "fit": "stretch"},
        tmp_path,
    )(frame, 0.05, 0.5, _ctx())
    expanded = _hook(
        {
            "image": "poster.png",
            "track": "t.json",
            "feather": 0,
            "padding": 0,
            "fit": "stretch",
            "expand": 2.0,
        },
        tmp_path,
    )(frame, 0.05, 0.5, _ctx())
    # expand=1 时四边形 60..100 外的 (45,45) 原样；expand=2 后 40..120 → 覆盖 (45,45)/(115,45)
    assert np.array_equal(plain[45, 45], frame[45, 45])
    assert np.array_equal(plain[45, 115], frame[45, 115])
    assert expanded[45, 45].tolist() == list(POSTER_RED)
    assert expanded[45, 115].tolist() == list(POSTER_RED)
    # 扩展后仍保留四边形外 (25,45) 与 (5,5) 原样
    assert np.array_equal(expanded[45, 25], frame[45, 25])
    assert np.array_equal(expanded[5, 5], frame[5, 5])


def test_planar_replace_feather_px_and_fraction(tmp_path):
    _poster(tmp_path / "poster.png")
    quad = [[40, 5], [120, 5], [120, 85], [40, 85]]
    _track_file(tmp_path / "t.json", {"0": quad})
    frame = _solid((10, 10, 10))
    hard = _hook({"image": "poster.png", "track": "t.json", "feather": 0, "padding": 0}, tmp_path)(
        frame, 0.05, 0.5, _ctx()
    )
    assert hard[45, 44].tolist() == list(POSTER_RED)

    soft = _hook({"image": "poster.png", "track": "t.json", "feather": 8, "padding": 0}, tmp_path)(
        frame, 0.05, 0.5, _ctx()
    )
    edge_px = soft[45, 44].astype(np.int32)  # 距左边界 ~4.5px → 羽化带内混合
    assert 30 < edge_px[0] < 215
    assert edge_px[0] > edge_px[2] > 0  # 底色 (10,10,10) 与红混合
    assert soft[45, 80].tolist() == list(POSTER_RED)  # 内部不受影响
    assert np.array_equal(soft[45, 35], frame[45, 35])  # 外部不变

    # feather < 1 视为相对短边比例：短边 80px × 0.2 = 16px 羽化宽度
    frac = _hook({"image": "poster.png", "track": "t.json", "feather": 0.2, "padding": 0}, tmp_path)(
        frame, 0.05, 0.5, _ctx()
    )
    at2 = frac[45, 42].astype(np.int32)  # 距左边界 ~2.5px，10px 羽化带内
    assert 10 < at2[0] < 180
    assert frac[45, 80].tolist() == list(POSTER_RED)
    # 羽化分数 0.5 时距边 2.5px 的混合比例低于 feather=8 时？只验证明显比硬边更混合
    assert not np.array_equal(frac[45, 42], hard[45, 42])


def test_planar_replace_background_fit_padding_and_offset(tmp_path):
    poster = Image.new("RGB", (64, 32), POSTER_RED)  # 2:1 宽海报
    poster.save(tmp_path / "wide.png")
    quad = [[40, 20], [120, 20], [120, 70], [40, 70]]  # 80×50 画布（近方形）
    _track_file(tmp_path / "t.json", {"0": quad})
    frame = _solid()

    def render(**extra):
        params = {"image": "wide.png", "track": "t.json", "feather": 0, "padding": 0}
        params.update(extra)
        return _hook(params, tmp_path)(frame, 0.05, 0.5, _ctx())

    contain = render(background="#00ff00", fit="contain")
    assert contain[45, 80].tolist() == list(POSTER_RED)  # 中心海报
    assert contain[22, 80].tolist() == [0, 255, 0]  # 上下留背景条
    assert contain[67, 80].tolist() == [0, 255, 0]
    assert contain[45, 43].tolist() == list(POSTER_RED)  # 2:1 在 80 宽上铺满整宽

    cover = render(background="#00ff00", fit="cover")
    assert cover[45, 80].tolist() == list(POSTER_RED)
    assert cover[22, 80].tolist() == list(POSTER_RED)  # cover 铺满不留背景
    assert cover[67, 80].tolist() == list(POSTER_RED)

    stretch = render(background="#00ff00", fit="stretch")
    assert stretch[45, 80].tolist() == list(POSTER_RED)
    assert stretch[22, 80].tolist() == list(POSTER_RED)

    # padding 作用于 contain：20% 两边内缩，海报更小
    padded = render(background="#00ff00", fit="contain", padding=0.25)
    assert padded[45, 80].tolist() == list(POSTER_RED)
    assert padded[45, 44].tolist() == [0, 255, 0]  # 左侧露出背景

    # image_offset 平移：+0.25 右下移，左侧露出背景
    shifted = render(background="#00ff00", fit="contain", image_offset=[0.25, 0.0])
    assert shifted[45, 44].tolist() == [0, 255, 0]
    assert shifted[45, 80].tolist() == list(POSTER_RED)

    # 渐变背景 + 全透明海报 → 仅背景可见，上红下蓝
    transparent = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    transparent.save(tmp_path / "clear.png")
    grad = _hook(
        {
            "image": "clear.png",
            "track": "t.json",
            "feather": 0,
            "padding": 0,
            "background": ["#ff0000", "#0000ff"],
            "fit": "contain",
        },
        tmp_path,
    )(frame, 0.05, 0.5, _ctx())
    top = grad[22, 80].astype(np.int32)
    mid = grad[45, 80].astype(np.int32)
    bot = grad[67, 80].astype(np.int32)
    assert top[0] > 200 and top[2] < 60
    assert bot[2] > 200 and bot[0] < 60
    assert 70 < mid[0] < 185 and 70 < mid[2] < 185


def test_planar_replace_rgba_alpha_hole_and_semi_transparent(tmp_path):
    hole = Image.new("RGBA", (64, 64), (0, 0, 255, 255))
    ImageDraw.Draw(hole).rectangle([16, 16, 47, 47], fill=(0, 0, 0, 0))
    hole.save(tmp_path / "hole.png")
    quad = [[40, 20], [120, 20], [120, 70], [40, 70]]
    _track_file(tmp_path / "t.json", {"0": quad})
    frame = _solid((40, 50, 80))
    out = _hook(
        {"image": "hole.png", "track": "t.json", "fit": "stretch", "padding": 0, "feather": 0},
        tmp_path,
    )(frame, 0.05, 0.5, _ctx())
    # 中心落在透明洞内 → 原帧透出
    assert out[45, 80].tolist() == [40, 50, 80]
    # 外圈蓝色保留
    assert out[24, 60].tolist() == [0, 0, 255]
    assert np.array_equal(out[5, 5], frame[5, 5])

    # 半透明海报：alpha≈0.5 与原帧混合
    half = Image.new("RGBA", (32, 32), (230, 20, 20, 128))
    half.save(tmp_path / "half.png")
    out_half = _hook(
        {"image": "half.png", "track": "t.json", "fit": "stretch", "padding": 0, "feather": 0},
        tmp_path,
    )(frame, 0.05, 0.5, _ctx())
    px = out_half[45, 80].astype(np.int32)
    expect_r = 40 * (1 - 128 / 255) + 230 * (128 / 255)
    expect_g = 50 * (1 - 128 / 255) + 20 * (128 / 255)
    assert abs(int(px[0]) - expect_r) <= 3
    assert abs(int(px[1]) - expect_g) <= 3


def test_planar_replace_track_missing_passthrough_and_frame_offset(tmp_path):
    _poster(tmp_path / "poster.png")
    quad = [[40, 20], [120, 20], [120, 70], [40, 70]]
    _track_file(tmp_path / "t.json", {"10": quad, "11": quad})
    frame = _solid()

    hook = _hook(
        {"image": "poster.png", "track": "t.json", "frame_offset": 10, "feather": 0}, tmp_path
    )
    # t=0.05 @10fps → 效果局部帧 0 + frame_offset 10 → 命中 "10"
    hit0 = hook(frame, 0.05, 0.5, _ctx(10.0))
    assert hit0[45, 80].tolist() == list(POSTER_RED)
    hit1 = hook(frame, 0.15, 0.5, _ctx(10.0))
    assert hit1[45, 80].tolist() == list(POSTER_RED)
    # 缺失帧 12：原样透传（不修改原帧）
    miss = hook(frame, 0.25, 0.5, _ctx(10.0))
    assert miss is frame
    assert np.array_equal(miss, _solid())

    # 不带 frame_offset 时第 0 帧缺 "0" → 透传
    hook0 = _hook({"image": "poster.png", "track": "t.json"}, tmp_path)
    assert hook0(frame, 0.05, 0.5, _ctx(10.0)) is frame


def test_planar_replace_bad_quad_and_missing_files_raise_chinese(tmp_path):
    _poster(tmp_path / "poster.png")
    _track_file(tmp_path / "degen.json", {"0": [[5, 5], [5, 5], [5, 5], [5, 5]]})
    with pytest.raises(EffectError) as ei:
        _hook({"image": "poster.png", "track": "degen.json"}, tmp_path)
    assert "退化" in str(ei.value)
    assert "段 1 effects[1]" in str(ei.value)

    with pytest.raises(EffectError) as ei:
        _hook({"image": "nope.png"}, tmp_path)
    assert "图片不存在" in str(ei.value)
    assert "段 1 effects[1]" in str(ei.value)

    with pytest.raises(EffectError) as ei:
        _hook({"image": "poster.png", "track": "nope.json"}, tmp_path)
    assert "track 文件不存在" in str(ei.value)


# ---------------------------------------------------------------------------
# 自动色键跟踪
# ---------------------------------------------------------------------------


def test_color_mask_and_detect_quad(tmp_path):
    frame = _solid((110, 110, 110))
    frame[30:60, 50:100] = (0, 200, 0)
    mask = planar_track.color_mask(frame)
    assert mask[45, 75]
    assert not mask[10, 10]
    assert not mask[45, 20]
    quad = planar_track.detect_quad(frame)
    assert quad is not None and len(quad) == 4
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    assert min(xs) == pytest.approx(50, abs=2) and max(xs) == pytest.approx(100, abs=2)
    assert min(ys) == pytest.approx(30, abs=2) and max(ys) == pytest.approx(60, abs=2)
    # key_color 可换：默认绿色检测不到红块，改成 red 后可检测
    red = _solid((110, 110, 110))
    red[30:60, 50:100] = (200, 20, 20)
    assert planar_track.detect_quad(red) is None
    rq = planar_track.detect_quad(
        red,
        {"key_color": "red", "hue_range": 20, "min_saturation": 0.5, "min_value": 0.3},
    )
    assert rq is not None and len(rq) == 4
    # 无前景返回 None
    assert planar_track.detect_quad(_solid((120, 120, 120))) is None


def test_auto_green_tracking_moving_tilting_quad():
    frames, truth = _green_motion_frames(16)
    for idx in (2, 7, 12):
        quad = planar_track.detect_quad(frames[idx])
        assert quad is not None, idx
        det = np.asarray(quad, dtype=np.float64)
        exp = np.asarray(truth[idx], dtype=np.float64)
        diff = np.linalg.norm(det - exp, axis=1)
        assert float(diff.max()) <= 5.0, (idx, diff)
        # 凸四边形且角点顺序 TL/TR/BR/BL
        area = planar_mod._quad_area(det)
        assert area > 500
        assert det[0][0] < det[1][0] and det[3][0] < det[2][0]
        assert det[0][1] < det[3][1] and det[1][1] < det[2][1]

    tracked = planar_track.track_quads(frames, {"smooth_window": 3})
    assert len(tracked) == 16 and all(q is not None for q in tracked)
    mid = np.asarray(tracked[8], dtype=np.float64)
    exp = np.asarray(truth[8], dtype=np.float64)
    assert float(np.linalg.norm(mid - exp, axis=1).max()) <= 5.0


def test_auto_tracking_missing_detections_interpolate_and_all_missing(tmp_path):
    src_frames, truth = _green_motion_frames(7)
    frames = list(src_frames)
    blank = _solid((90, 95, 100))
    for gap in (2, 3, 4):
        frames[gap] = blank.copy()
    tracked = planar_track.track_quads(frames, {"smooth_window": 1})
    assert len(tracked) == 7
    for i in range(7):
        assert tracked[i] is not None, i
    # 缺失帧由相邻检测线性插值（默认窗口=1 不平滑）：帧 3 在帧1 与 帧5 中点
    q1 = np.asarray(truth[1], dtype=np.float64) + 0.5
    q5 = np.asarray(truth[5], dtype=np.float64) + 0.5
    expect3 = q1 + (q5 - q1) * 0.5
    got3 = np.asarray(tracked[3], dtype=np.float64)
    assert float(np.linalg.norm(got3 - expect3, axis=1).max()) <= 4.0

    blank_frames = [blank.copy() for _ in range(4)]
    assert planar_track.track_quads(blank_frames) == [None, None, None, None]

    # 自动跟踪回调：全缺失帧原样透传
    _poster(tmp_path / "poster.png")
    hook = _hook({"image": "poster.png", "feather": 0}, tmp_path)
    ctx = _ctx(10.0)
    assert hook(blank, 0.05, 0.5, dict(ctx)) is blank

    # 单帧自动检测生效：绿色四边形被替换
    green_frame = frames[0]
    out = hook(green_frame, 0.05, 0.5, dict(ctx))
    q0 = truth[0]
    cx = int(sum(p[0] for p in q0) / 4)
    cy = int(sum(p[1] for p in q0) / 4)
    assert out[cy, cx].tolist() == list(POSTER_RED)
    assert np.array_equal(out[3, 3], green_frame[3, 3])

    # ctx 带预扫 planar_quads：命中键 → 用预扫四边形；值为 None → 透传
    prepared = {0: [[60, 25], [110, 25], [110, 65], [60, 65]]}
    out_pre = hook(blank, 0.05, 0.5, {**ctx, "planar_quads": prepared})
    assert out_pre[45, 80].tolist() == list(POSTER_RED)
    assert hook(green_frame, 0.05, 0.5, {**ctx, "planar_quads": {0: None}}) is green_frame
    assert hook(green_frame, 0.05, 0.5, {**ctx, "planar_quads": {}}) is green_frame


# ---------------------------------------------------------------------------
# 渲染集成（tiny synthetic clip）
# ---------------------------------------------------------------------------


def _decode_frames(path: Path, n: int, canvas: tuple[int, int], fps: float) -> list[np.ndarray]:
    with fxrender.RawFrameReader(path, 0.0, n, canvas, fps) as rd:
        return [rd.read_frame() for _ in range(n)]


def test_render_integration_track_and_auto(tmp_path):
    _ffmpeg_or_skip()
    src_frames, truth = _green_motion_frames(16)
    clip = _encode_frames(tmp_path, src_frames, 10.0, "clip.mp4")
    _poster(tmp_path / "poster.png")
    quads = {
        str(i): [[float(x), float(y)] for x, y in truth[i]] for i in range(len(truth))
    }
    _track_file(tmp_path / "track.json", quads)

    def render(name: str, params: dict):
        spec = _spec(params)
        eff = {
            "effect": spec,
            "index": 0,
            "start_frame": 0,
            "end_frame": 16,
            "hook": resolve_segment_hook(spec, tmp_path, what="段 1 effects[1]"),
        }
        out_path = tmp_path / name
        fxrender.render_fx_segment(
            out_path,
            source=clip,
            src_start=0.0,
            frames=16,
            has_audio=False,
            canvas=(W, H),
            fps=10.0,
            effects=[eff],
            plan_dir=tmp_path,
            segment_index=1,
        )
        assert out_path.is_file() and out_path.stat().st_size > 0
        return out_path, eff

    def center_of(quad: list[tuple[float, float]]) -> tuple[int, int]:
        cx = round(sum(p[0] for p in quad) / 4)
        cy = round(sum(p[1] for p in quad) / 4)
        return cy, cx

    out_track, _ = render(
        "out_track.mp4", {"image": "poster.png", "track": "track.json", "feather": 0}
    )
    frames_track = _decode_frames(out_track, 16, (W, H), 10.0)
    for idx in (0, 8, 15):
        cy, cx = center_of(truth[idx])
        px = frames_track[idx][cy, cx].astype(np.int32)
        assert px[0] > 170 and px[1] < 90 and px[2] < 90, (idx, px)
        corner = frames_track[idx][3, 3].astype(np.int32)
        assert abs(int(corner[0]) - 90) < 30 and abs(int(corner[1]) - 95) < 30
    # 源视频该处仍是绿色（确证是效果替换）
    raw_src = _decode_frames(clip, 16, (W, H), 10.0)
    cy0, cx0 = center_of(truth[0])
    assert int(raw_src[0][cy0, cx0, 1]) > 150 and int(raw_src[0][cy0, cx0, 0]) < 80

    out_auto, eff_auto = render(
        "out_auto.mp4", {"image": "poster.png", "feather": 0, "smooth_window": 3}
    )
    assert set(eff_auto.get("planar_quads") or {}) == set(range(16))
    frames_auto = _decode_frames(out_auto, 16, (W, H), 10.0)
    for idx in (0, 5, 10, 15):
        cy, cx = center_of(truth[idx])
        px = frames_auto[idx][cy, cx].astype(np.int32)
        assert px[0] > 170 and px[1] < 90 and px[2] < 90, (idx, px)
        corner = frames_auto[idx][2, 155].astype(np.int32)
        assert abs(int(corner[0]) - 90) < 35 and abs(int(corner[1]) - 95) < 35


def test_planar_prepare_track_quads_keys_with_frame_offset(tmp_path):
    _ffmpeg_or_skip()
    src_frames, _truth = _green_motion_frames(8)
    clip = _encode_frames(tmp_path, src_frames, 10.0, "clip.mp4")
    spec = _spec({"image": "poster.png", "frame_offset": 5, "feather": 0})
    _poster(tmp_path / "poster.png")
    quads = planar_mod.prepare_track_quads(
        spec,
        source=clip,
        start_t=0.0,
        count=6,
        li_start=2,
        canvas=(W, H),
        fps=10.0,
        what="段 1 effects[1]",
    )
    assert set(quads) == {5 + 2 + j for j in range(6)}
    assert all(q is not None and len(q) == 4 for q in quads.values())


def test_quad_order_canonicalized_rotation_reversal_no_rotation_or_mirror(tmp_path):
    poster = Image.new("RGB", (64, 64), (0, 0, 0))
    dr = ImageDraw.Draw(poster)
    dr.rectangle([0, 0, 31, 31], fill=(255, 0, 0))  # TL 红
    dr.rectangle([32, 0, 63, 31], fill=(0, 255, 0))  # TR 绿
    dr.rectangle([32, 32, 63, 63], fill=(0, 0, 255))  # BR 蓝
    dr.rectangle([0, 32, 31, 63], fill=(255, 255, 0))  # BL 黄
    poster.save(tmp_path / "quad.png")
    quad = [[55, 8], [115, 18], [103, 82], [35, 70]]  # TL, TR, BR, BL
    canonical = [[55.0, 8.0], [115.0, 18.0], [103.0, 82.0], [35.0, 70.0]]
    assert planar_mod.validate_track_data({"quads": {"0": quad}})[0] == canonical
    assert planar_mod.canonical_quad(quad).tolist() == canonical

    orders = {
        "rot1": [quad[1], quad[2], quad[3], quad[0]],
        "rot2": [quad[2], quad[3], quad[0], quad[1]],
        "rot3": [quad[3], quad[0], quad[1], quad[2]],
        "rev": [quad[0], quad[3], quad[2], quad[1]],
        "revrot": [quad[2], quad[1], quad[0], quad[3]],
    }
    frame = _solid((20, 20, 20))
    baseline: np.ndarray | None = None
    for name, ordered in {"orig": quad, **orders}.items():
        data = planar_mod.validate_track_data({"quads": {"0": ordered}})
        assert data[0] == canonical, name
        _track_file(tmp_path / f"{name}.json", {"0": ordered})
        check_effect_available(
            _spec({"image": "quad.png", "track": f"{name}.json"}),
            tmp_path,
            kind="segment",
        )
        hook = _hook(
            {
                "image": "quad.png",
                "track": f"{name}.json",
                "fit": "stretch",
                "padding": 0,
                "feather": 0,
            },
            tmp_path,
        )
        out = hook(frame, 0.05, 0.5, _ctx())
        if baseline is None:
            baseline = out
        else:
            assert np.array_equal(out, baseline), name
    assert baseline is not None
    # 任意循环/反向顺序都不会把海报旋转或镜像：左上象限仍是红
    h = planar_mod.compute_homography([[0, 0], [64, 0], [64, 64], [0, 64]], quad)
    tp = h @ np.array([16.0, 16.0, 1.0])
    got = baseline[int(np.floor(tp[1] / tp[2])), int(np.floor(tp[0] / tp[2]))].astype(
        np.int32
    )
    assert got[0] > 190 and got[1] < 90 and got[2] < 90
    tp_br = h @ np.array([48.0, 48.0, 1.0])
    got_br = baseline[
        int(np.floor(tp_br[1] / tp_br[2])), int(np.floor(tp_br[0] / tp_br[2]))
    ].astype(np.int32)
    assert got_br[2] > 190 and got_br[0] < 90 and got_br[1] < 90


def test_non_convex_or_collinear_quad_rejected(tmp_path):
    _poster(tmp_path / "poster.png")
    bad_quads = {
        "collinear": [[0, 0], [1, 0], [2, 0], [1, 1]],  # 三点共线：单应不可逆
        "concave": [[0, 0], [100, 0], [100, 100], [20, 20]],
        "bowtie": [[0, 0], [100, 100], [90, 0], [0, 90]],  # 自交（面积非 0，靠凸性/叉积校验拒绝）
    }
    for name, quad in bad_quads.items():
        with pytest.raises(EffectError) as ei:
            planar_mod.validate_track_data({"quads": {"0": quad}})
        assert "凸四边形" in str(ei.value), (name, str(ei.value))
        _track_file(tmp_path / f"{name}.json", {"0": quad})
        with pytest.raises(EffectError) as ei2:
            check_effect_available(
                _spec({"image": "poster.png", "track": f"{name}.json"}),
                tmp_path,
                kind="segment",
                what="段 1 effects[1]",
            )
        msg2 = str(ei2.value)
        assert "凸四边形" in msg2 and "段 1 effects[1]" in msg2, (name, msg2)
        with pytest.raises(EffectError) as ei3:
            _hook({"image": "poster.png", "track": f"{name}.json"}, tmp_path)
        assert "凸四边形" in str(ei3.value), (name, str(ei3.value))


# ---------------------------------------------------------------------------
# 扁平 8 数字 quad 写法（与 4 个 [x,y] 等价）与真实 board_track 形状样本
# ---------------------------------------------------------------------------


def test_flat_quad_arrays_equivalent_to_pairs_and_real_board_sample():
    flat = [55, 8, 115, 18, 103, 82, 35, 70]
    pairs = [[55, 8], [115, 18], [103, 82], [35, 70]]
    canonical = [[55.0, 8.0], [115.0, 18.0], [103.0, 82.0], [35.0, 70.0]]
    got_pairs = planar_mod.validate_track_data({"quads": {"0": pairs}})
    got_flat = planar_mod.validate_track_data({"quads": {"0": flat}})
    assert got_flat == got_pairs == {0: canonical}
    # 扁平写法的任意循环/反向角点顺序归一化到同一 TL→TR→BR→BL
    for rotated in (
        flat[2:] + flat[:2],
        flat[4:] + flat[:4],
        flat[6:] + flat[:6],
        flat[6:8] + flat[4:6] + flat[2:4] + flat[0:2],
    ):
        assert planar_mod.validate_track_data({"quads": {"0": rotated}}) == {0: canonical}
    # list / tuple / numpy 数组（扁平 8 元素或 4×2）与 numpy 标量变体等价
    variants = (
        tuple(flat),
        tuple(tuple(p) for p in pairs),
        np.asarray(flat, dtype=np.float64),
        np.asarray(flat, dtype=np.int32),
        np.asarray(pairs, dtype=np.int32),
        [np.array(p, dtype=np.float64) for p in pairs],
        [np.float64(v) for v in flat],
    )
    for variant in variants:
        assert (
            planar_mod.validate_track_data({"quads": {"0": variant}}) == {0: canonical}
        ), type(variant)
    assert planar_mod.canonical_quad(flat).tolist() == canonical
    assert planar_mod.canonical_quad(np.asarray(flat)).tolist() == canonical

    # 真实 04 board_track.json 形状样本（扁平 8 数字 + 额外顶层字段），只读内联
    data = json.loads(json.dumps(_REAL_BOARD_TRACK))
    parsed = planar_mod.validate_track_data(data)
    assert set(parsed) == {0, 45, 90, 258, 360}
    for frame, flat_q in _REAL_BOARD_QUADS.items():
        pairs_q = [[flat_q[i], flat_q[i + 1]] for i in range(0, 8, 2)]
        expected = planar_mod.validate_track_data({"quads": {frame: pairs_q}})[
            int(frame)
        ]
        assert parsed[int(frame)] == expected
        # 样本本身已是 TL→TR→BR→BL，规范化后保持原序
        assert parsed[int(frame)] == [[float(x), float(y)] for x, y in pairs_q]
        q = np.asarray(parsed[int(frame)], dtype=np.float64)
        assert planar_mod._signed_area(q) > 0
        assert int(np.argmin(q[:, 0] + q[:, 1])) == 0


def test_flat_quad_track_hook_resources_and_ctx_normalization(tmp_path):
    Image.new("RGB", (64, 64), POSTER_RED).save(tmp_path / "poster.png")
    flat = [55, 8, 115, 18, 103, 82, 35, 70]
    pairs = [[55, 8], [115, 18], [103, 82], [35, 70]]
    _track_file(tmp_path / "flat.json", {"0": flat, "1": flat[2:] + flat[:2]})
    _track_file(
        tmp_path / "pairs.json",
        {"0": pairs, "1": [[115, 18], [103, 82], [35, 70], [55, 8]]},
    )
    for name in ("flat.json", "pairs.json"):
        check_effect_available(
            _spec({"image": "poster.png", "track": name}),
            tmp_path,
            kind="segment",
            what="段 1 effects[1]",
        )
    frame = _solid((20, 20, 20))
    params = {"image": "poster.png", "feather": 0, "padding": 0, "fit": "stretch"}
    hook_flat = _hook({**params, "track": "flat.json"}, tmp_path)
    hook_pairs = _hook({**params, "track": "pairs.json"}, tmp_path)
    out_flat0 = hook_flat(frame, 0.05, 0.5, _ctx())
    out_flat1 = hook_flat(frame, 0.15, 0.5, _ctx())
    assert np.array_equal(out_flat0, hook_pairs(frame, 0.05, 0.5, _ctx()))
    assert np.array_equal(out_flat1, hook_pairs(frame, 0.15, 0.5, _ctx()))
    assert out_flat0[45, 80].tolist() == list(POSTER_RED)

    # 真实 board_track 样本写成 track 文件后可直接通过校验并渲染（720×1280 帧）
    _track_file(tmp_path / "real_board.json", _REAL_BOARD_QUADS)
    check_effect_available(
        _spec({"image": "poster.png", "track": "real_board.json"}),
        tmp_path,
        kind="segment",
        what="段 1 effects[1]",
    )
    real_frame = np.full((1280, 720, 3), 40, dtype=np.uint8)
    real_hook = _hook(
        {
            "image": "poster.png",
            "track": "real_board.json",
            "feather": 0,
            "padding": 0,
            "fit": "stretch",
        },
        tmp_path,
    )
    # t=0.0 @24fps → 局部帧 0；frame_offset=45 精确命中 "45"
    real_hook_45 = _hook(
        {
            "image": "poster.png",
            "track": "real_board.json",
            "frame_offset": 45,
            "feather": 0,
            "padding": 0,
            "fit": "stretch",
        },
        tmp_path,
    )
    out_real = real_hook(real_frame, 0.0, 0.5, _ctx(24.0))
    q0 = np.asarray(planar_mod.validate_track_data(_REAL_BOARD_TRACK)[0])
    cx0 = round(float(q0[:, 0].mean()))
    cy0 = round(float(q0[:, 1].mean()))
    assert out_real[cy0, cx0].tolist() == list(POSTER_RED)
    assert np.array_equal(out_real[5, 5], real_frame[5, 5])
    out_real45 = real_hook_45(real_frame, 0.0, 0.5, _ctx(24.0))
    q45 = np.asarray(planar_mod.validate_track_data(_REAL_BOARD_TRACK)[45])
    cx45 = round(float(q45[:, 0].mean()))
    cy45 = round(float(q45[:, 1].mean()))
    assert out_real45[cy45, cx45].tolist() == list(POSTER_RED)
    assert np.array_equal(out_real45[1270, 700], real_frame[1270, 700])

    # hook ctx planar_quads：扁平数组 / 非规范角点顺序 / numpy 数组均归一化后生效
    auto = _hook(params, tmp_path)
    base = auto(frame, 0.05, 0.5, _ctx(planar_quads={0: pairs}))
    assert base[45, 80].tolist() == list(POSTER_RED)
    for ctx_quad in (
        flat,
        flat[2:] + flat[:2],
        flat[6:8] + flat[4:6] + flat[2:4] + flat[0:2],
        np.asarray(flat),
        np.asarray(pairs),
    ):
        out_ctx = auto(frame, 0.05, 0.5, _ctx(planar_quads={0: ctx_quad}))
        assert np.array_equal(out_ctx, base)
    with pytest.raises(EffectError) as ei:
        auto(frame, 0.05, 0.5, _ctx(planar_quads={0: [1, 2, 3]}))
    msg = str(ei.value)
    assert "4 个 [x,y]" in msg and "8 个数字" in msg
    assert "段 1 effects[1]" in msg


def test_flat_quad_invalid_inputs_rejected():
    good = [55, 8, 115, 18, 103, 82, 35, 70]
    bad = [
        ("wrong_len_7", good[:7], "4 个"),
        ("wrong_len_9", good + [1], "8 个"),
        ("four_scalars", [10, 20, 30, 40], "[x,y]"),
        ("pair_inside_flat", [[55, 8], 115, 18, 103, 82, 35, 70], "4 个"),
        ("str_elem", [55, "x", 115, 18, 103, 82, 35, 70], "有限数字"),
        ("bool_elem", [55, True, 115, 18, 103, 82, 35, 70], "有限数字"),
        ("none_elem", [55, None, 115, 18, 103, 82, 35, 70], "有限数字"),
        ("nan_elem", [float("nan"), 8, 115, 18, 103, 82, 35, 70], "有限数字"),
        ("inf_elem", [55, 8, float("inf"), 18, 103, 82, 35, 70], "有限数字"),
        ("degenerate", [5, 5] * 4, "退化"),
        ("collinear", [0, 0, 1, 0, 2, 0, 1, 1], "凸四边形"),
        ("concave", [0, 0, 100, 0, 100, 100, 20, 20], "凸四边形"),
        ("bowtie", [0, 0, 100, 100, 90, 0, 0, 90], "凸四边形"),
        ("scalar", 5, "4 个"),
        ("object", {"quad": good}, "4 个"),
    ]
    for name, raw, needle in bad:
        with pytest.raises(EffectError) as ei:
            planar_mod.validate_track_data({"quads": {"0": raw}})
        msg = str(ei.value)
        assert needle in msg, (name, msg)
        assert "planar_replace track 数据无效" in msg, (name, msg)
    # 顶层格式/长度错误的提示同时说明两种写法
    for raw in (
        good[:7],
        good + [1],
        [[55, 8], 115, 18, 103, 82, 35, 70],
        [10, 20, 30, 40],
        5,
    ):
        with pytest.raises(EffectError) as ei:
            planar_mod.validate_track_data({"quads": {"0": raw}})
        msg = str(ei.value)
        assert "4 个 [x,y]" in msg and "8 个数字" in msg, msg
    for arr in (
        np.zeros((3, 2)),
        np.zeros((4, 3)),
        np.asarray([1, 0, 1, 0, 1, 0, 1, 0], dtype=bool),
        np.asarray(["a"] * 8),
    ):
        with pytest.raises(EffectError):
            planar_mod.validate_track_data({"quads": {"0": arr}})


# ---------------------------------------------------------------------------
# 自动色键默认阈值（真实绿板）与最小面积过滤
# ---------------------------------------------------------------------------


def test_default_color_key_detects_real_green_board_colors():
    defaults = planar_track.DETECT_DEFAULTS
    assert defaults["key_color"] == "#008000"
    assert defaults["hue_range"] >= 40.0
    assert 0.22 <= defaults["min_saturation"] <= 0.28
    assert defaults["min_area_fraction"] == pytest.approx(0.001)
    old_strict = {"key_color": "#008000", "hue_range": 30.0, "min_saturation": 0.35}
    for rgb in (BOARD_GREEN, BOARD_GREEN2, (107, 129, 85), (109, 130, 86), (110, 131, 86)):
        pixel = np.array([[list(rgb)]], dtype=np.uint8)
        assert planar_track.color_mask(pixel)[0, 0], rgb
        # 旧默认（hue_range=30, min_saturation=0.35）会漏检真实绿板色
        assert not planar_track.color_mask(pixel, old_strict)[0, 0], rgb

    # 合成的真实色绿板（#6b8155..#6f8456 两段拼色）默认参数检出整块
    frame = _solid((120, 118, 112))
    board_quad = [(40, 15), (120, 20), (112, 76), (32, 70)]
    im = Image.fromarray(frame)
    dr = ImageDraw.Draw(im)
    dr.polygon(board_quad, fill=BOARD_GREEN)
    dr.polygon([(80, 17), (120, 20), (112, 76), (76, 72)], fill=BOARD_GREEN2)
    arr = np.asarray(im)
    quad = planar_track.detect_quad(arr)
    assert quad is not None and len(quad) == 4
    det = np.asarray(quad, dtype=np.float64)
    exp = np.asarray(board_quad, dtype=np.float64)
    assert float(np.linalg.norm(det - exp, axis=1).max()) <= 4.0, (det, exp)
    assert planar_mod._signed_area(det) > 0
    # 与旧严格阈值对比：旧阈值只漏到极小碎块或检不出
    old_quad = planar_track.detect_quad(arr, old_strict)
    assert old_quad is None


def test_min_area_fraction_rejects_tiny_noise_patch(tmp_path):
    blank = _solid((120, 120, 120))
    # 160×90 帧：0.001 × 14400 = 14.4 像素；3×3=9 像素绿色噪点应被拒
    tiny = blank.copy()
    tiny[40:43, 60:63] = (0, 200, 0)
    assert int(planar_track.color_mask(tiny).sum()) == 9
    assert planar_track.detect_quad(tiny) is None
    # 关闭面积门槛时旧行为会返回碎块四边形（证明是新门槛在拦截）
    tiny_quad = planar_track.detect_quad(tiny, {"min_area_fraction": 0.0})
    assert tiny_quad is not None
    xs = [p[0] for p in tiny_quad]
    ys = [p[1] for p in tiny_quad]
    assert max(xs) - min(xs) <= 4 and max(ys) - min(ys) <= 4
    # 显式门槛可调：8×8=64 像素（≈0.44%）默认通过、门槛 0.005 拒绝
    patch = blank.copy()
    patch[35:43, 55:63] = (0, 200, 0)
    assert planar_track.detect_quad(patch) is not None
    assert planar_track.detect_quad(patch, {"min_area_fraction": 0.005}) is None
    assert planar_track.detect_quad(patch, {"min_area_fraction": 0.004}) is not None
    # 足够大的真实绿板默认仍检出
    board = blank.copy()
    board[25:55, 50:105] = BOARD_GREEN
    quad = planar_track.detect_quad(board)
    assert quad is not None
    det = np.asarray(quad, dtype=np.float64)
    assert det[:, 0].min() == pytest.approx(50, abs=2)
    assert det[:, 0].max() == pytest.approx(105, abs=2)
    assert det[:, 1].min() == pytest.approx(25, abs=2)
    assert det[:, 1].max() == pytest.approx(55, abs=2)

    # 自动跟踪 hook：只有噪点的帧视为缺失 → 原样透传（不再贴出小块海报）
    Image.new("RGB", (64, 64), POSTER_RED).save(tmp_path / "poster.png")
    hook = _hook({"image": "poster.png", "feather": 0}, tmp_path)
    assert hook(tiny, 0.05, 0.5, _ctx(10.0)) is tiny
    out_patch = hook(patch, 0.05, 0.5, _ctx(10.0))
    cy, cx = 39, 59
    assert out_patch[cy, cx].tolist() == list(POSTER_RED)
    # min_area_fraction 可在效果参数里覆盖：抬高门槛后该帧也透传
    strict_hook = _hook(
        {"image": "poster.png", "feather": 0, "min_area_fraction": 0.005}, tmp_path
    )
    assert strict_hook(patch, 0.05, 0.5, _ctx(10.0)) is patch


def test_tiny_noise_frame_interpolated_as_missing_in_tracking(tmp_path):
    frames, truth = _green_motion_frames(7)
    noise = _solid((90, 95, 100))
    noise[8:11, 12:15] = (0, 200, 0)  # 9 像素噪点（< 0.1% 帧面积）
    frames = list(frames)
    frames[3] = noise.copy()
    assert planar_track.detect_quad(noise) is None
    assert planar_track.detect_quad(noise, {"min_area_fraction": 0.0}) is not None
    tracked = planar_track.track_quads(frames, {"smooth_window": 1})
    assert len(tracked) == 7 and all(q is not None for q in tracked)
    got3 = np.asarray(tracked[3], dtype=np.float64)
    exp3 = np.asarray(truth[3], dtype=np.float64) + 0.5
    assert float(np.linalg.norm(got3 - exp3, axis=1).max()) <= 5.0
    # 插值得到的是完整绿板四边形，而不是噪点处的小方块
    xs = got3[:, 0]
    ys = got3[:, 1]
    assert float(xs.max() - xs.min()) > 30 and float(ys.max() - ys.min()) > 20
