"""任意物体抠蒙版（matte）：规格/缓存/合成渲染/CLI 回归（不下载模型）。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from cutlens import matte as matte_mod
from cutlens.budget import format_bill, workspace_bill
from cutlens.cli import app
from cutlens.lint import lint_plan
from cutlens.matte import (
    MatteError,
    build_matte_id,
    build_preview_sheet,
    find_cached_matte,
    generate_matte,
    list_mattes,
    matte_geometry,
    normalize_matte_spec,
    parse_time_ranges,
    prompt_for_target,
    resolve_background,
    resolve_matte,
    resolve_source,
)
from cutlens.recipes import get_recipe
from cutlens.render import PlanError, dry_run_plan, render_plan
from cutlens.scorecard import format_scorecard, scorecard
from cutlens.video import VideoInfo, probe_video, require_ffmpeg
from cutlens.workspace import Workspace


@pytest.fixture()
def red_video(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path / "red.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x90:r=10:d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


def _write_gray_mask(
    path: Path, w: int, h: int, fps: float, frames: int, *, left_white: bool = True
) -> None:
    raw_frames = []
    for _ in range(frames):
        arr = np.zeros((h, w), dtype=np.uint8)
        if left_white:
            arr[:, : w // 2] = 255
        else:
            arr[:, w // 2 :] = 255
        raw_frames.append(arr.tobytes())
    ffmpeg, _ = require_ffmpeg()
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:g}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "12",
            "-pix_fmt",
            "gray",
            str(path),
        ],
        input=b"".join(raw_frames),
        check=True,
        capture_output=True,
    )


def _make_cache(
    ws: Workspace,
    src,
    *,
    target: str | None,
    w: int,
    h: int,
    fps: float,
    frames: int,
    left_white: bool = True,
    preview_bg: str = "#00ff00",
) -> str:
    mid = build_matte_id(
        video_id=src.video_id, source=src.path, info=src.info, target=target, model="auto"
    )
    mdir = ws.root / "mattes" / mid
    mdir.mkdir(parents=True, exist_ok=True)
    _write_gray_mask(
        mdir / "alpha.mp4", w, h, fps, frames, left_white=left_white
    )
    Image.new("RGB", (60, 30), (40, 80, 120)).save(mdir / "preview.jpg", quality=80)
    manifest = {
        "schema_version": 1,
        "cache_version": 1,
        "matte_id": mid,
        "video_id": src.video_id,
        "target": target,
        "target_mode": "auto" if target is None else "specified",
        "alpha_file": "alpha.mp4",
        "preview_file": "preview.jpg",
        "width": w,
        "height": h,
        "fps": fps,
        "frames": frames,
        "duration": round(frames / fps, 3),
    }
    (mdir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    return mid


def _first_rgb_frame(path: Path, w: int, h: int) -> np.ndarray:
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(h, w, 3)


def _all_rgb_frames(path: Path, w: int, h: int) -> np.ndarray:
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        capture_output=True, check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(-1, h, w, 3)


def _first_rgba_frame(
    path: Path, w: int, h: int, *, decoder: str | None = None
) -> np.ndarray:
    ffmpeg, _ = require_ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if decoder:
        cmd += ["-c:v", decoder]
    cmd += [
        "-i", str(path), "-frames:v", "1",
        "-f", "rawvideo", "-pix_fmt", "rgba", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(h, w, 4)


def _make_color_video(path: Path, color: str, *, w: int = 160, h: int = 90, fps: int = 10, dur: float = 0.4) -> None:
    ffmpeg, _ = require_ffmpeg()
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:r={fps}:d={dur:g}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True, capture_output=True,
    )


def _tracking_for(
    prob: np.ndarray, bbox: list[float], *, candidates: int = 1, multi_frames: int = 0
) -> dict:
    cand = [
        {"bbox": bbox, "area_frac": 0.5, "mean_prob": 0.9} for _ in range(candidates)
    ]
    return {
        "kf_fps": 2.0,
        "kf_count": 2,
        "prob_maps": [prob.astype(np.float16), prob.astype(np.float16)],
        "bboxes": [bbox, bbox],
        "peak": 0.9 if prob.max() >= 0.5 else float(prob.max()),
        "best_candidates": cand if prob.max() >= 0.5 else [],
        "multi_frames": multi_frames,
        "match_count": candidates if prob.max() >= 0.5 else 0,
    }


def test_matte_spec_prompt_and_background(tmp_path):
    assert normalize_matte_spec("  水果 ") == {
        "target": "水果",
        "targets": ["水果"],
        "exclude": [],
        "background": "#000000",
        "model": "auto",
        "feather": 0.0,
        "outline": None,
        "ranges": [],
        "hide": [],
    }
    assert normalize_matte_spec({"target": "", "background": "black"})["target"] is None
    assert normalize_matte_spec({"background": "#123456", "model": "isnet"})[
        "background"
    ] == "#123456"
    with pytest.raises(ValueError, match="不支持"):
        normalize_matte_spec({"mask": "rect"})
    with pytest.raises(ValueError, match="model"):
        normalize_matte_spec({"target": "apple", "model": "u2net"})
    with pytest.raises(ValueError, match="字符串"):
        normalize_matte_spec(123)

    assert prompt_for_target("白色花") == "white flowers"
    assert prompt_for_target("桌上的水果") == "fruit"
    assert prompt_for_target("white flowers on the desk") == "white flowers on the desk"

    assert resolve_background("#00aa55") == {
        "kind": "color",
        "color": "#00aa55",
        "value": "#00aa55",
    }
    assert resolve_background("green")["color"] == "#008000"
    img = tmp_path / "bg.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(img)
    bg = resolve_background(str(img))
    assert bg["kind"] == "image" and bg["path"].endswith("bg.png")
    with pytest.raises(MatteError) as ei:
        resolve_background("not_a_color_or_file")
    assert ei.value.code == "BACKGROUND_INVALID"


def test_matte_id_geometry_and_cache_invalidation(tmp_path, red_video):
    ws = Workspace(tmp_path / "ws_id").ensure()
    src = resolve_source(ws, str(red_video))
    assert src.registered_new is True
    w, h, fps = matte_geometry(src.info)
    assert (w, h, fps) == (160, 90, 10.0)
    big = VideoInfo(
        path=red_video, duration=1.0, width=3840, height=2160, fps=60.0
    )
    assert matte_geometry(big) == (1280, 720, 30.0)
    tall = VideoInfo(path=red_video, duration=1.0, width=720, height=1280, fps=24.0)
    assert matte_geometry(tall) == (720, 1280, 24.0)

    mid_auto = build_matte_id(
        video_id=src.video_id, source=src.path, info=src.info, target=None
    )
    mid_t1 = build_matte_id(
        video_id=src.video_id, source=src.path, info=src.info, target="white flowers"
    )
    mid_t2 = build_matte_id(
        video_id=src.video_id, source=src.path, info=src.info, target="WHITE   flowers"
    )
    assert mid_t1 == mid_t2
    assert mid_auto != mid_t1
    st = red_video.stat()
    os.utime(red_video, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    mid_touched = build_matte_id(
        video_id=src.video_id, source=src.path, info=src.info, target="white flowers"
    )
    assert mid_touched != mid_t1


def test_preview_sheet_three_columns_and_empty_row():
    samples = []
    for i in range(2):
        rgb = Image.new("RGB", (360, 180), (120, 60, 30))
        alpha = Image.new("L", (360, 180), 255 if i == 0 else 0)
        samples.append(
            {"t": float(i), "coverage": 1.0 if i == 0 else 0.0, "rgb": rgb, "alpha_img": alpha}
        )
    sheet = build_preview_sheet(
        samples,
        target="apple",
        target_mode="specified",
        model="isnet-general-fp16",
        provider="DmlExecutionProvider",
        coverage={"mean": 0.5, "min": 0.0, "max": 1.0},
        warnings=[{"code": "TARGET_EMPTY_FRAMES", "message": "x"}],
        prompt="apple",
    )
    assert sheet.size[0] == 12 * 2 + 3 * 360 + 2 * 8
    assert sheet.size[1] > 180 * 2


def test_fake_auto_matte_cache_and_force(tmp_path, red_video, monkeypatch):
    ws = Workspace(tmp_path / "ws").ensure()
    calls = {"models": 0, "infer": 0}

    def fake_ensure(name, *, on_status=None):
        calls["models"] += 1
        return {"model": tmp_path / f"{name}.onnx"}

    def fake_infer(sess, img):
        w, h = img.size
        a = np.zeros((h, w), dtype=np.float32)
        a[:, : w // 2] = 0.9
        calls["infer"] += 1
        return a

    monkeypatch.setattr(matte_mod, "ensure_model", fake_ensure)
    monkeypatch.setattr(
        matte_mod, "_create_isnet_session", lambda p, device="auto": (None, "FakeProvider", "test")
    )
    monkeypatch.setattr(matte_mod, "_isnet_predict", fake_infer)

    res = generate_matte(ws, ref=str(red_video))
    assert res["ok"] and res["cached"] is False
    assert res["needs_review"] is False and res["elapsed_s"] >= 0
    assert res["target_mode"] == "auto" and res["target"] is None
    assert res["width"] == 160 and res["height"] == 90 and res["frames"] == 10
    assert Path(res["mask_path"]).is_file()
    assert Path(res["preview_path"]).is_file()
    assert 0.45 <= res["coverage"]["mean"] <= 0.55
    assert calls["models"] == 1
    manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["source"]["size"] == red_video.stat().st_size
    assert manifest["provider"] == "FakeProvider"

    # 蒙版像素：左半白右半黑
    ffmpeg, _ = require_ffmpeg()
    raw = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-i", res["mask_path"],
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        capture_output=True, check=True,
    ).stdout
    frame = np.frombuffer(raw, dtype=np.uint8).reshape(90, 160)
    assert frame[45, 20] > 240 and frame[45, 140] < 15

    # 缓存命中：不重复加载模型/推理
    infer_before = calls["infer"]
    res2 = generate_matte(ws, ref=str(red_video))
    assert res2["cached"] is True and res2["matte_id"] == res["matte_id"]
    assert res2["elapsed_s"] == 0.0 and res2["generation_elapsed_s"] == res["elapsed_s"]
    assert calls["infer"] == infer_before
    assert len(list_mattes(ws)) == 1

    # --force 重算
    res3 = generate_matte(ws, ref=str(red_video), force=True)
    assert res3["cached"] is False and res3["matte_id"] == res["matte_id"]
    assert calls["infer"] > infer_before


def test_fake_target_matte_and_target_not_found(tmp_path, red_video, monkeypatch):
    ws = Workspace(tmp_path / "ws").ensure()
    monkeypatch.setattr(
        matte_mod,
        "ensure_model",
        lambda name, *, on_status=None: {
            "model": tmp_path / f"{name}.onnx",
            "tokenizer": tmp_path / f"{name}_tokenizer.json",
        },
    )
    monkeypatch.setattr(
        matte_mod, "_create_isnet_session", lambda p, device="auto": (None, "FakeProvider", "test")
    )
    monkeypatch.setattr(
        matte_mod,
        "_create_clipseg_session",
        lambda p: (None, "CPUExecutionProvider", "test"),
    )
    monkeypatch.setattr(matte_mod, "_make_tokenizer", lambda p: object())

    prob = np.zeros((352, 352), dtype=np.float32)
    prob[:, : 176] = 0.9
    tracking = {
        "kf_fps": 2.0,
        "kf_count": 2,
        "prob_maps": [prob.astype(np.float16), prob.astype(np.float16)],
        "bboxes": [[0.0, 0.0, 0.5, 1.0], [0.0, 0.0, 0.5, 1.0]],
        "peak": 0.9,
        "best_candidates": [{"bbox": [0, 0, 0.5, 1], "area_frac": 0.5, "mean_prob": 0.9}],
        "multi_frames": 0,
    }
    monkeypatch.setattr(
        matte_mod, "_target_tracking_plan", lambda *a, **k: tracking
    )

    def fake_infer(sess, img):
        w, h = img.size
        return np.ones((h, w), dtype=np.float32)

    monkeypatch.setattr(matte_mod, "_isnet_predict", fake_infer)
    res = generate_matte(ws, ref=str(red_video), target="白色花")
    assert res["ok"] and res["target"] == "白色花"
    assert res["prompt"] == "white flowers"
    assert res["coverage"]["mean"] >= 0.4
    assert res["refine"]["isnet_frames"] >= 1
    # 目标指引缓存与自动主体缓存相互独立
    assert list_mattes(ws)[0]["target"] == "白色花"

    bad = dict(tracking)
    bad["peak"] = 0.1
    monkeypatch.setattr(matte_mod, "_target_tracking_plan", lambda *a, **k: bad)
    with pytest.raises(MatteError) as ei:
        generate_matte(ws, ref=str(red_video), target="a purple elephant", force=True)
    assert ei.value.code == "TARGET_NOT_FOUND"
    assert ei.value.candidates and ei.value.candidates[0]["area_frac"] == 0.5
    # 失败不会静默退回自动主体：没有生成新缓存
    assert len(list_mattes(ws)) == 1


def test_render_matte_plan_composite_and_missing_cache(tmp_path, red_video):
    ws = Workspace(tmp_path / "ws").ensure()
    src = resolve_source(ws, str(red_video))
    mid = _make_cache(
        ws, src, target="left", w=160, h=90, fps=10.0, frames=10, left_white=True
    )
    plan = {
        "video": src.video_id,
        "intent": "只留左半边红场",
        "fade_out": 0,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "左半红保留",
                "matte": {"target": "left", "background": "#00ff00"},
            }
        ],
    }
    out = tmp_path / "out.mp4"
    report = dry_run_plan(ws, plan, out)
    assert report["ok"] is True
    assert report["segments"][0]["matte"]["cached"] is True
    assert report["segments"][0]["matte"]["matte_id"] == mid

    made = render_plan(ws, plan, out)
    assert made.is_file()
    frame = _first_rgb_frame(out, 160, 90)
    left = frame[45, 20].astype(int)
    right = frame[45, 140].astype(int)
    assert left[0] > 180 and left[1] < 90, left  # 左：源红场
    assert right[1] > 180 and right[0] < 90, right  # 右：绿色背景
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["mattes"][0]["matte_id"] == mid
    assert cuts["mattes"][0]["target"] == "left"

    # 图片背景：右半显示蓝色背景图
    bg_img = tmp_path / "bg.png"
    Image.new("RGB", (80, 45), (0, 0, 255)).save(bg_img)
    plan_img = {
        "video": src.video_id,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 0.5,
                "reason": "图片背景",
                "matte": {"target": "left", "background": str(bg_img)},
            }
        ],
    }
    out2 = tmp_path / "out_img.mp4"
    render_plan(ws, plan_img, out2)
    frame2 = _first_rgb_frame(out2, 160, 90)
    left2 = frame2[45, 20].astype(int)
    right2 = frame2[45, 140].astype(int)
    assert left2[0] > 180, left2
    assert right2[2] > 180 and right2[0] < 90, right2

    # 字符串简写也支持；缺缓存只报错不神秘计算
    missing_plan = {
        "video": src.video_id,
        "segments": [
            {"start_t": 0.0, "end_t": 1.0, "reason": "缺缓存", "matte": "a cat"}
        ],
    }
    rep2 = dry_run_plan(ws, missing_plan, tmp_path / "x.mp4")
    assert rep2["ok"] is False
    assert any("未缓存" in e and "cutlens matte" in e for e in rep2["errors"])
    assert rep2["segments"][0]["matte"]["cached"] is False
    assert "left" in " ".join(rep2["errors"])  # 列出已缓存 target

    with pytest.raises(PlanError, match="未缓存") as ei:
        render_plan(ws, missing_plan, tmp_path / "x.mp4")
    assert "已缓存" in str(ei.value) and mid in str(ei.value)
    assert not (tmp_path / "x.mp4").exists()

    bad_bg = {
        "video": src.video_id,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "坏背景",
                "matte": {"target": "left", "background": "notacolor"},
            }
        ],
    }
    rep3 = dry_run_plan(ws, bad_bg, tmp_path / "y.mp4")
    assert rep3["ok"] is False
    assert any("背景无效" in e for e in rep3["errors"])


def test_lint_r7_matte_syntax():
    base = {
        "video": "v",
        "segments": [
            {"start_t": 0, "end_t": 1, "reason": "ok", "matte": "apple"},
            {"start_t": 1, "end_t": 2, "reason": "bad", "matte": {"shape": "rect"}},
        ],
    }
    findings = lint_plan(base, get_recipe("high-energy"))
    r7 = [f for f in findings if f.rule == "R7"]
    assert len(r7) == 1 and r7[0].level == "error" and r7[0].segment == 2
    ok_plan = {
        "video": "v",
        "segments": [{"start_t": 0, "end_t": 1, "reason": "ok", "matte": "apple"}],
    }
    assert not [f for f in lint_plan(ok_plan, get_recipe("high-energy")) if f.rule == "R7"]


def test_cli_matte_out_and_mask_out_uses_render_cache(tmp_path, red_video, monkeypatch):
    ws = Workspace(tmp_path / "ws_cli").ensure()
    src = resolve_source(ws, str(red_video))
    _make_cache(ws, src, target="left", w=160, h=90, fps=10.0, frames=10)
    cached = matte_mod.resolve_matte(
        ws,
        video_id=src.video_id,
        source=src.path,
        info=src.info,
        target="left",
        model="auto",
    )
    assert cached is not None

    def fake_generate(
        workspace,
        *,
        ref,
        target=None,
        targets=None,
        exclude=None,
        model="auto",
        device="auto",
        force=False,
        status=None,
        start=0.0,
        end=None,
        preview_video=False,
    ):
        assert str(ws.root) == str(workspace.root)
        assert ref == str(red_video) and targets == ["left"] and exclude == []
        assert force is False
        return cached

    monkeypatch.setattr(matte_mod, "generate_matte", fake_generate)
    out = tmp_path / "cli_out.mp4"
    mask_out = tmp_path / "mask_copy.mp4"
    runner = CliRunner()
    r = runner.invoke(
        app,
        [
            "matte",
            str(red_video),
            "-w",
            str(ws.root),
            "--target",
            "left",
            "-o",
            str(out),
            "--background",
            "#0000ff",
            "--mask-out",
            str(mask_out),
            "--json",
        ],
    )
    assert r.exit_code == 0, r.output
    payload = json.loads(r.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True and payload["cached"] is True
    assert Path(payload["output"]) == out.resolve()
    assert Path(payload["mask_out"]) == mask_out.resolve()
    assert out.is_file() and mask_out.is_file()
    frame = _first_rgb_frame(out, 160, 90)
    assert frame[45, 20, 0] > 180  # 左红
    assert frame[45, 140, 2] > 180 and frame[45, 140, 0] < 90  # 右蓝背景

    # CLI 的 --outline / --background 会进入 plan matte，并真正渲染
    out_line = tmp_path / "cli_outline.mp4"
    r_line = runner.invoke(
        app,
        [
            "matte", str(red_video), "-w", str(ws.root), "-t", "left",
            "-o", str(out_line), "--background", "#00ff00",
            "--outline", "4", "--outline-color", "yellow", "--json",
        ],
    )
    assert r_line.exit_code == 0, r_line.output
    frame_l = _first_rgb_frame(out_line, 160, 90)
    assert frame_l[45, 20, 0] > 170 and frame_l[45, 20, 1] < 100
    ring = frame_l[45, 82].astype(int)
    assert ring[0] > 170 and ring[1] > 170 and ring[2] < 100
    assert frame_l[45, 95, 1] > 170 and frame_l[45, 95, 0] < 100

    # CLI 透明通道导出 .mov：右侧 alpha=0
    cut_mov = tmp_path / "cli_cut.mov"
    r_cut = runner.invoke(
        app,
        [
            "matte", str(red_video), "-w", str(ws.root), "-t", "left",
            "-o", str(cut_mov), "--background", "transparent", "--json",
        ],
    )
    assert r_cut.exit_code == 0, r_cut.output
    fr = _first_rgba_frame(cut_mov, 160, 90)
    assert fr[45, 20, 3] > 240 and fr[45, 20, 0] > 200
    assert fr[45, 120, 3] < 25


def test_cli_matte_structured_errors(tmp_path):
    runner = CliRunner()
    ws = tmp_path / "ws"
    r = runner.invoke(
        app, ["matte", str(tmp_path / "nope.mp4"), "-w", str(ws), "--json"]
    )
    assert r.exit_code == 1
    payload = json.loads(r.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert payload["error"]["code"] == "SOURCE_NOT_FOUND"
    assert payload["error"]["hint"]

    r2 = runner.invoke(
        app,
        [
            "matte",
            str(tmp_path / "nope.mp4"),
            "-w",
            str(ws),
            "--model",
            "u2net",
            "--json",
        ],
    )
    assert r2.exit_code == 2
    p2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert p2["error"]["code"] == "MODEL_INVALID"

def _first_gray_frame(path: Path, w: int, h: int) -> np.ndarray:
    ffmpeg, _ = require_ffmpeg()
    raw = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(h, w)


def test_matte_spec_extended_validation(tmp_path):
    spec = normalize_matte_spec(
        {
            "targets": ["cat", "dog", "Cat"],
            "exclude": "collar",
            "background": "transparent",
            "feather": 2,
            "outline": {"width": 3, "color": "yellow"},
            "ranges": "0-1, 2-3.5",
            "hide": [[0.5, 0.8]],
        }
    )
    assert spec["target"] is None
    assert spec["targets"] == ["cat", "dog"]
    assert spec["exclude"] == ["collar"]
    assert spec["background"] == "transparent"
    assert spec["feather"] == 2.0
    assert spec["outline"] == {"width": 3.0, "color": "#ffff00"}
    assert spec["ranges"] == [[0.0, 1.0], [2.0, 3.5]]
    assert spec["hide"] == [[0.5, 0.8]]

    single = normalize_matte_spec({"target": "cat"})
    assert single["target"] == "cat" and single["targets"] == ["cat"]
    merged = normalize_matte_spec({"target": "cat", "targets": ["Cat", "dog"]})
    assert merged["targets"] == ["cat", "dog"] and merged["target"] is None
    assert normalize_matte_spec({"targets": "cat"})["targets"] == ["cat"]
    assert normalize_matte_spec({"outline": 2})["outline"] == {
        "width": 2.0,
        "color": "#ffffff",
    }

    for bad in (
        {"ranges": "2-1"},
        {"ranges": [[1, 1]]},
        {"ranges": "bad"},
        {"hide": [[-1, 1]]},
        {"feather": -1},
        {"feather": True},
        {"feather": 101},
        {"outline": 0},
        {"outline": {"width": 2, "color": "nope"}},
        {"outline": {"color": "white"}},
        {"exclude": 5},
        {"targets": [1]},
    ):
        with pytest.raises(ValueError):
            normalize_matte_spec(bad)
    with pytest.raises(ValueError):
        parse_time_ranges("1-2-3")
    assert parse_time_ranges("0-2, 4.5-6") == [[0.0, 2.0], [4.5, 6.0]]
    assert parse_time_ranges("") == []

    assert resolve_background("transparent")["kind"] == "transparent"
    assert resolve_background("透明")["kind"] == "transparent"
    bg_v = tmp_path / "bgv.mp4"
    _make_color_video(bg_v, "blue")
    vb = resolve_background(str(bg_v))
    assert vb["kind"] == "video" and vb["duration"] == 0.4
    bad_v = tmp_path / "bad.mp4"
    bad_v.write_bytes(b"not a video")
    with pytest.raises(MatteError) as ei:
        resolve_background(str(bad_v))
    assert ei.value.code == "BACKGROUND_INVALID"
    bad_img = tmp_path / "bad.png"
    bad_img.write_bytes(b"not an image")
    with pytest.raises(MatteError) as ei2:
        resolve_background(str(bad_img))
    assert ei2.value.code == "BACKGROUND_INVALID"


def test_preview_sheet_caps_at_six_rows():
    samples = []
    for i in range(9):
        rgb = Image.new("RGB", (360, 180), (100, 40 + i, 30))
        alpha = Image.new("L", (360, 180), 255)
        samples.append(
            {"t": float(i), "coverage": 0.5, "rgb": rgb, "alpha_img": alpha}
        )
    sheet = build_preview_sheet(
        samples,
        target="a + b",
        target_mode="specified",
        model="isnet",
        provider="CPU",
        coverage={"mean": 0.5, "min": 0.4, "max": 0.6},
        warnings=[],
    )
    assert sheet.size[0] == 12 * 2 + 3 * 360 + 2 * 8
    assert sheet.size[1] == 62 + 6 * (180 + 26) + 5 * 8 + 12


def test_fake_auto_preview_video_six_frames_and_ledger(tmp_path, red_video, monkeypatch):
    ws = Workspace(tmp_path / "ws_ledger").ensure()

    def fake_ensure(name, *, on_status=None):
        return {"model": tmp_path / f"{name}.onnx"}

    def fake_infer(sess, img):
        w, h = img.size
        a = np.zeros((h, w), dtype=np.float32)
        a[:, : w // 2] = 0.9
        return a

    monkeypatch.setattr(matte_mod, "ensure_model", fake_ensure)
    monkeypatch.setattr(
        matte_mod, "_create_isnet_session", lambda p, device="auto": (None, "FakeProvider", "test")
    )
    monkeypatch.setattr(matte_mod, "_isnet_predict", fake_infer)

    res = generate_matte(ws, ref=str(red_video), preview_video=True)
    assert res["frames"] == 10
    assert len(res["samples"]) == 6
    times = [s["t"] for s in res["samples"]]
    assert times[0] == 0.0 and abs(times[-1] - 0.9) < 0.06
    assert times == sorted(times) and len(set(times)) == 6
    pv = Path(res["preview_video_path"])
    assert pv.is_file() and pv.name == "preview.mp4"
    manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["preview_video_file"] == "preview.mp4"
    info = probe_video(pv)
    assert 0.7 <= info.duration <= 1.2
    frame = _first_rgb_frame(pv, 160, 90)
    left = frame[45, 20].astype(int)
    assert left[0] > 180 and left[1] < 90 and left[2] < 90
    right_vals = []
    for x in range(96, 156, 8):
        px = frame[45, x].astype(int)
        assert abs(px[0] - px[1]) < 40 and abs(px[1] - px[2]) < 40
        assert 35 < px[0] < 200
        right_vals.append(int(px[0]))
    assert max(right_vals) - min(right_vals) > 20  # 棋盘格明暗两色
    preview_img = Image.open(res["preview_path"])
    assert preview_img.size == (1120, 62 + 6 * (90 + 26) + 5 * 8 + 12)

    res2 = generate_matte(ws, ref=str(red_video), preview_video=True)
    assert res2["cached"] is True and res2["elapsed_s"] == 0.0
    assert Path(str(res2["preview_video_path"])).is_file()

    bill = workspace_bill(ws)
    mu = bill["matte"]
    assert mu["matte_runs"] == 1 and mu["matte_frames"] == 10
    assert mu["matte_seconds"] >= 0 and mu["tokens"] == 0
    assert mu["matte_models"] == [matte_mod.MODELS["isnet"].name]
    assert mu["matte_devices"] == ["FakeProvider"]
    assert "本地抠像 1 次" in format_bill(bill)
    assert "0 token" in format_bill(bill)
    card = scorecard(ws)
    assert card["timing"]["matte_runs"] == 1
    assert card["timing"]["matte_frames"] == 10
    assert card["timing"]["matte_models"] == [matte_mod.MODELS["isnet"].name]
    assert card["timing"]["matte_device"] == "FakeProvider"
    assert card["matte"]["matte_seconds"] == mu["matte_seconds"]
    assert "抠像：1 次" in format_scorecard(card)
    assert "本地 0 token" in format_scorecard(card)


def test_fake_multi_target_exclude_and_partial_missing(tmp_path, red_video, monkeypatch):
    ws = Workspace(tmp_path / "ws_multi").ensure()
    monkeypatch.setattr(
        matte_mod,
        "ensure_model",
        lambda name, *, on_status=None: {
            "model": tmp_path / f"{name}.onnx",
            "tokenizer": tmp_path / f"{name}_tokenizer.json",
        },
    )
    monkeypatch.setattr(
        matte_mod, "_create_isnet_session", lambda p, device="auto": (None, "FakeProvider", "test")
    )
    monkeypatch.setattr(
        matte_mod, "_create_clipseg_session", lambda p: (None, "CPUExecutionProvider", "test")
    )
    monkeypatch.setattr(matte_mod, "_make_tokenizer", lambda p: object())
    monkeypatch.setattr(
        matte_mod, "_isnet_predict", lambda sess, img: np.ones((img.size[1], img.size[0]), dtype=np.float32)
    )
    left = np.zeros((352, 352), dtype=np.float32)
    left[:, :176] = 0.9
    right = np.zeros((352, 352), dtype=np.float32)
    right[:, 176:] = 0.9
    low = np.zeros((352, 352), dtype=np.float32)
    tracks = {
        "apple": _tracking_for(left, [0.0, 0.0, 0.5, 1.0], candidates=2),
        "banana": _tracking_for(right, [0.5, 0.0, 1.0, 1.0]),
        "cherry": _tracking_for(low, [0.0, 0.0, 0.5, 0.5]),
    }

    def fake_tracking(source, w, h, fps, *, prompt, tokenizer, clipseg_sess, status, kf_imgs=None):
        return tracks[prompt]

    monkeypatch.setattr(matte_mod, "_target_tracking_plan", fake_tracking)

    res = generate_matte(ws, ref=str(red_video), targets=["苹果", "香蕉"], exclude=["苹果"])
    assert res["target"] is None
    assert res["targets"] == ["苹果", "香蕉"] and res["exclude"] == ["苹果"]
    assert res["match_count"] == 2
    assert res["prompt"] is None and res["prompts"] == ["apple", "banana"]
    codes = {w["code"] for w in res["warnings"]}
    assert "TARGET_AMBIGUOUS" in codes and res["needs_review"] is True
    frame = _first_gray_frame(Path(res["mask_path"]), 160, 90)
    assert frame[45, 20] < 15 and frame[45, 140] > 240  # 苹果半边被排除，只留香蕉

    res_union = generate_matte(ws, ref=str(red_video), targets=["苹果", "香蕉"])
    assert res_union["matte_id"] != res["matte_id"]
    assert res_union["coverage"]["mean"] > 0.9
    assert "HIGH_COVERAGE" in {w["code"] for w in res_union["warnings"]}
    frame_u = _first_gray_frame(Path(res_union["mask_path"]), 160, 90)
    assert frame_u[45, 20] > 240 and frame_u[45, 140] > 240

    res_partial = generate_matte(ws, ref=str(red_video), targets=["苹果", "樱桃"])
    assert res_partial["targets"] == ["苹果", "樱桃"]
    p_codes = {w["code"] for w in res_partial["warnings"]}
    assert "TARGET_PARTIAL_MISSING" in p_codes
    frame_p = _first_gray_frame(Path(res_partial["mask_path"]), 160, 90)
    assert frame_p[45, 20] > 240 and frame_p[45, 140] < 15

    res_ex = generate_matte(ws, ref=str(red_video), targets=["香蕉"], exclude=["樱桃"])
    assert "EXCLUDE_NOT_FOUND" in {w["code"] for w in res_ex["warnings"]}
    frame_e = _first_gray_frame(Path(res_ex["mask_path"]), 160, 90)
    assert frame_e[45, 20] < 15 and frame_e[45, 140] > 240

    res_auto_ex = generate_matte(ws, ref=str(red_video), exclude=["苹果"])
    assert res_auto_ex["target_mode"] == "auto"
    assert res_auto_ex["targets"] == [] and res_auto_ex["exclude"] == ["苹果"]
    frame_ae = _first_gray_frame(Path(res_auto_ex["mask_path"]), 160, 90)
    assert frame_ae[45, 20] < 15 and frame_ae[45, 140] > 240

    ids = {r["matte_id"] for r in (res, res_union, res_partial, res_ex, res_auto_ex)}
    assert len(ids) == 5
    assert len(list_mattes(ws)) == 5


def test_render_matte_ranges_hide_feather_outline_and_video_bg(tmp_path, red_video):
    ws = Workspace(tmp_path / "ws_fx").ensure()
    src = resolve_source(ws, str(red_video))
    _make_cache(ws, src, target="left", w=160, h=90, fps=10.0, frames=10)

    def plan_of(matte: dict, end: float = 1.0) -> dict:
        return {
            "video": src.video_id,
            "fade_out": 0,
            "segments": [
                {"start_t": 0.0, "end_t": end, "reason": "fx", "matte": matte}
            ],
        }

    def red(px: np.ndarray) -> bool:
        p = px.astype(int)
        return bool(p[0] > 170 and p[1] < 100 and p[2] < 100)

    def green(px: np.ndarray) -> bool:
        p = px.astype(int)
        return bool(p[1] > 170 and p[0] < 100 and p[2] < 100)

    # 时间段显隐：仅 0.2-0.55s 抠像；0.3-0.4s 隐藏目标（全显示背景）
    out_gate = tmp_path / "gate.mp4"
    plan_gate = plan_of(
        {
            "target": "left",
            "background": "#00ff00",
            "ranges": "0.2-0.55",
            "hide": [[0.3, 0.4]],
        }
    )
    rep = dry_run_plan(ws, plan_gate, out_gate)
    assert rep["ok"] is True
    assert rep["segments"][0]["matte"]["ranges"] == [[0.2, 0.55]]
    render_plan(ws, plan_gate, out_gate)
    frames = _all_rgb_frames(out_gate, 160, 90)
    assert len(frames) == 10
    assert red(frames[0][45, 20]) and red(frames[0][45, 140])  # 窗外：原片整帧
    assert red(frames[2][45, 20]) and green(frames[2][45, 140])  # 窗内：只留左红
    assert green(frames[3][45, 20]) and green(frames[3][45, 140])  # hide：全是背景
    assert green(frames[4][45, 20]) and green(frames[4][45, 140])
    assert red(frames[5][45, 20]) and green(frames[5][45, 140])
    assert red(frames[6][45, 20]) and red(frames[6][45, 140])
    assert red(frames[9][45, 20]) and red(frames[9][45, 140])

    # 羽化：边界出现红/绿混合过渡
    out_feather = tmp_path / "feather.mp4"
    plan_feather = plan_of(
        {"target": "left", "background": "#00ff00", "feather": 6}
    )
    render_plan(ws, plan_feather, out_feather)
    ff = _first_rgb_frame(out_feather, 160, 90)
    assert red(ff[45, 10]) and green(ff[45, 150])
    assert int(ff[45, 79, 1]) > 15 and int(ff[45, 80, 0]) > 15

    # 描边：左半红主体外沿出现黄色 4px 环，环外是绿色背景
    out_outline = tmp_path / "outline.mp4"
    plan_outline = plan_of(
        {
            "target": "left",
            "background": "#00ff00",
            "outline": {"width": 4, "color": "#ffff00"},
        }
    )
    render_plan(ws, plan_outline, out_outline)
    fo = _first_rgb_frame(out_outline, 160, 90)
    assert red(fo[45, 70])
    ring = fo[45, 82].astype(int)
    assert ring[0] > 170 and ring[1] > 170 and ring[2] < 100
    assert green(fo[45, 90])

    # 视频背景：0.4s 蓝底循环铺满 1.0s 段
    bg_v = tmp_path / "bg_blue.mp4"
    _make_color_video(bg_v, "blue", w=160, h=90, fps=10, dur=0.4)
    out_vbg = tmp_path / "video_bg.mp4"
    plan_vbg = plan_of({"target": "left", "background": str(bg_v)})
    rep_v = dry_run_plan(ws, plan_vbg, out_vbg)
    assert rep_v["ok"] is True
    assert rep_v["segments"][0]["matte"]["background_kind"] == "video"
    render_plan(ws, plan_vbg, out_vbg)
    frames_v = _all_rgb_frames(out_vbg, 160, 90)
    assert len(frames_v) == 10
    for i in (0, 4, 5, 9):
        left_px = frames_v[i][45, 20].astype(int)
        right_px = frames_v[i][45, 140].astype(int)
        assert left_px[0] > 170 and left_px[1] < 100, (i, left_px)
        assert right_px[2] > 170 and right_px[0] < 100 and right_px[1] < 100, (i, right_px)


def test_render_transparent_mov_webm_and_validation(tmp_path, red_video):
    ws = Workspace(tmp_path / "ws_trans").ensure()
    src = resolve_source(ws, str(red_video))
    mid = _make_cache(ws, src, target="left", w=160, h=90, fps=10.0, frames=10)

    def plan_of(matte: dict, **extra: object) -> dict:
        p = {
            "video": src.video_id,
            "fade_out": 0,
            "segments": [
                {"start_t": 0.0, "end_t": 1.0, "reason": "cutout", "matte": matte}
            ],
        }
        p.update(extra)
        return p

    out_mov = tmp_path / "cut.mov"
    plan_mov = plan_of(
        {
            "target": "left",
            "background": "transparent",
            "outline": {"width": 4, "color": "#ffff00"},
        }
    )
    rep = dry_run_plan(ws, plan_mov, out_mov)
    assert rep["ok"] is True
    assert rep["segments"][0]["matte"]["background_kind"] == "transparent"
    assert rep["segments"][0]["matte"]["cached"] is True
    made = render_plan(ws, plan_mov, out_mov)
    assert made.is_file()
    frame = _first_rgba_frame(made, 160, 90)
    left = frame[45, 20].astype(int)
    ring = frame[45, 82].astype(int)
    outside = frame[45, 120].astype(int)
    assert left[0] > 200 and left[1] < 70 and left[3] > 240
    assert ring[0] > 170 and ring[1] > 170 and ring[2] < 100 and ring[3] > 200
    assert outside[3] < 20
    cuts = json.loads(Path(str(out_mov) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["mattes"][0]["matte_id"] == mid
    assert cuts["mattes"][0]["transparent"] is True
    assert 0.7 <= cuts["duration"] <= 1.2

    out_webm = tmp_path / "cut.webm"
    plan_webm = plan_of({"target": "left", "background": "transparent"})
    rep_w = dry_run_plan(ws, plan_webm, out_webm)
    assert rep_w["ok"] is True
    made_w = render_plan(ws, plan_webm, out_webm)
    assert made_w.is_file()
    fw = _first_rgba_frame(made_w, 160, 90, decoder="libvpx-vp9")
    assert fw[45, 20, 3] > 230 and fw[45, 120, 3] < 25
    cuts_w = json.loads(Path(str(out_webm) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts_w["mattes"][0]["transparent"] is True

    # .mp4 不支持透明 / 透明只能单段直出，不允许 fade_out、转场、黑尾、配乐
    out_mp4 = tmp_path / "cut.mp4"
    rep_bad = dry_run_plan(ws, plan_mov, out_mp4)
    assert rep_bad["ok"] is False
    assert any(".mov" in e and "透明" in e for e in rep_bad["errors"])
    with pytest.raises(PlanError, match="透明"):
        render_plan(ws, plan_mov, out_mp4)
    rep_fade = dry_run_plan(ws, plan_of({"target": "left", "background": "transparent"}, fade_out=0.5), out_mov)
    assert rep_fade["ok"] is False and any("fade_out" in e for e in rep_fade["errors"])
    with pytest.raises(PlanError, match="fade_out"):
        render_plan(ws, plan_of({"target": "left", "background": "transparent"}, fade_out=0.5), tmp_path / "x.mov")
    two_seg = {
        "video": src.video_id,
        "fade_out": 0,
        "segments": [
            {"start_t": 0.0, "end_t": 0.5, "reason": "a", "matte": {"target": "left", "background": "transparent"}},
            {"start_t": 0.5, "end_t": 1.0, "reason": "b"},
        ],
    }
    rep_two = dry_run_plan(ws, two_seg, out_mov)
    assert rep_two["ok"] is False and any("单段" in e for e in rep_two["errors"])
    trans_seg = plan_of({"target": "left", "background": "transparent"})
    trans_seg["segments"][0]["transition_after"] = "some_asset"
    rep_tr = dry_run_plan(ws, trans_seg, out_mov)
    assert rep_tr["ok"] is False and any("转场" in e for e in rep_tr["errors"])
    bad_bgv = tmp_path / "bad_bg.mp4"
    bad_bgv.write_bytes(b"broken")
    rep_bg = dry_run_plan(ws, plan_of({"target": "left", "background": str(bad_bgv)}), tmp_path / "y.mp4")
    assert rep_bg["ok"] is False and any("背景无效" in e for e in rep_bg["errors"])


def test_partial_range_cache_render_and_coverage_lookup(tmp_path, red_video, monkeypatch):
    ws = Workspace(tmp_path / "ws_range").ensure()
    calls = {"infer": 0}

    def fake_infer(sess, img):
        w, h = img.size
        a = np.zeros((h, w), dtype=np.float32)
        a[:, : w // 2] = 0.9
        calls["infer"] += 1
        return a

    monkeypatch.setattr(
        matte_mod, "ensure_model", lambda name, *, on_status=None: {"model": tmp_path / f"{name}.onnx"}
    )
    monkeypatch.setattr(
        matte_mod, "_create_isnet_session", lambda p, device="auto": (None, "FakeProvider", "test")
    )
    monkeypatch.setattr(matte_mod, "_isnet_predict", fake_infer)

    partial = generate_matte(ws, ref=str(red_video), start=0.2, end=0.6)
    assert partial["matte_id"]
    assert 3 <= partial["frames"] <= 5
    assert partial["source_range"] == {"start": 0.2, "end": 0.6}
    assert partial["duration"] == 1.0
    manifest = json.loads(Path(partial["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["source_range"] == {"start": 0.2, "end": 0.6}
    assert float(manifest["elapsed_s"]) >= 0
    again = generate_matte(ws, ref=str(red_video), start=0.2, end=0.6)
    assert again["cached"] is True and again["matte_id"] == partial["matte_id"]

    src = resolve_source(ws, str(red_video))
    hit = find_cached_matte(
        ws,
        video_id=src.video_id,
        info=src.info,
        targets=[],
        exclude=[],
        start_t=0.25,
        end_t=0.55,
    )
    assert hit is not None and hit["matte_id"] == partial["matte_id"]
    assert find_cached_matte(
        ws,
        video_id=src.video_id,
        info=src.info,
        targets=[],
        exclude=[],
        start_t=0.0,
        end_t=0.4,
    ) is None
    assert resolve_matte(
        ws,
        video_id=src.video_id,
        source=src.path,
        info=src.info,
        targets=[],
        exclude=[],
        start=0.2,
        end=0.6,
    ) is not None

    plan_inside = {
        "video": src.video_id,
        "fade_out": 0,
        "segments": [
            {
                "start_t": 0.25,
                "end_t": 0.55,
                "reason": "inside partial",
                "matte": {"background": "#00ff00"},
            }
        ],
    }
    out_inside = tmp_path / "inside.mp4"
    rep_in = dry_run_plan(ws, plan_inside, out_inside)
    assert rep_in["ok"] is True
    assert rep_in["segments"][0]["matte"]["matte_id"] == partial["matte_id"]
    assert abs(rep_in["segments"][0]["matte"]["mask_offset"] - 0.05) < 0.011
    render_plan(ws, plan_inside, out_inside)
    fi = _first_rgb_frame(out_inside, 160, 90)
    assert fi[45, 20, 0] > 170 and fi[45, 140, 1] > 170

    plan_miss = {
        "video": src.video_id,
        "fade_out": 0,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 0.4,
                "reason": "outside partial",
                "matte": {"background": "#00ff00"},
            }
        ],
    }
    rep_miss = dry_run_plan(ws, plan_miss, tmp_path / "miss.mp4")
    assert rep_miss["ok"] is False
    assert any("未缓存" in e for e in rep_miss["errors"])

    full = generate_matte(ws, ref=str(red_video))
    assert full["matte_id"] != partial["matte_id"]
    assert full["frames"] == 10 and full["source_range"] == {"start": 0.0, "end": 1.0}
    rep_full = dry_run_plan(ws, plan_miss, tmp_path / "full.mp4")
    assert rep_full["ok"] is True
    assert rep_full["segments"][0]["matte"]["matte_id"] == full["matte_id"]
    assert rep_full["segments"][0]["matte"]["mask_offset"] == 0.0
    out_full = tmp_path / "full.mp4"
    render_plan(ws, plan_miss, out_full)
    ff = _first_rgb_frame(out_full, 160, 90)
    assert ff[45, 20, 0] > 170 and ff[45, 140, 1] > 170


def test_cli_matte_extended_options_and_errors(tmp_path, red_video, monkeypatch):
    ws = Workspace(tmp_path / "ws_cli_ext").ensure()
    captured: dict = {}

    def fake_generate(
        workspace,
        *,
        ref,
        target=None,
        targets=None,
        exclude=None,
        model="auto",
        device="auto",
        force=False,
        status=None,
        start=0.0,
        end=None,
        preview_video=False,
    ):
        captured.update(
            {
                "targets": targets,
                "exclude": exclude,
                "start": start,
                "end": end,
                "preview_video": preview_video,
                "model": model,
                "device": device,
                "force": force,
            }
        )
        return {
            "ok": True,
            "cached": True,
            "matte_id": "mid123",
            "width": 160,
            "height": 90,
            "fps": 10.0,
            "duration": 1.0,
            "frames": 10,
            "mask_path": str(tmp_path / "m.mp4"),
            "preview_path": str(tmp_path / "p.jpg"),
            "preview_video_path": None,
            "warnings": [],
            "needs_review": False,
            "coverage": {"mean": 0.5, "min": 0.4, "max": 0.6},
            "match_count": 0,
            "source_range": {"start": 0.1, "end": 0.9},
            "targets": targets or [],
            "exclude": exclude or [],
            "target": (targets[0] if targets and len(targets) == 1 else None),
        }

    monkeypatch.setattr(matte_mod, "generate_matte", fake_generate)
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "matte", str(red_video), "-w", str(ws.root),
            "-t", "left", "-t", "right", "-x", "stem",
            "--preview-video", "--feather", "3", "--outline", "2",
            "--outline-color", "yellow", "--ranges", "0-0.5,0.7-0.9",
            "--hide", "0.2-0.3", "--start", "0.1", "--end", "0.9",
            "--background", "#00aa55", "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True and payload["matte_id"] == "mid123"
    assert captured["targets"] == ["left", "right"]
    assert captured["exclude"] == ["stem"]
    assert captured["start"] == 0.1 and captured["end"] == 0.9
    assert captured["preview_video"] is True
    assert captured["model"] == "auto" and captured["force"] is False

    r1 = runner.invoke(
        app,
        ["matte", str(tmp_path / "nope.mp4"), "-w", str(ws.root), "--background", "transparent", "--json"],
    )
    assert r1.exit_code == 1
    p1 = json.loads(r1.stdout.strip().splitlines()[-1])
    assert p1["error"]["code"] == "OUTPUT_INVALID" and p1["error"]["hint"]

    r2 = runner.invoke(
        app,
        [
            "matte", str(tmp_path / "nope.mp4"), "-w", str(ws.root),
            "-t", "left", "--transparent", "-o", str(tmp_path / "cut.mp4"), "--json",
        ],
    )
    assert r2.exit_code == 1
    p2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert p2["error"]["code"] == "OUTPUT_INVALID"
    assert ".mov" in p2["error"]["message"] or ".webm" in p2["error"]["message"]

    r3 = runner.invoke(
        app,
        ["matte", str(tmp_path / "nope.mp4"), "-w", str(ws.root), "--ranges", "2-1", "--json"],
    )
    assert r3.exit_code == 1
    p3 = json.loads(r3.stdout.strip().splitlines()[-1])
    assert p3["error"]["code"] == "PARAM_INVALID"

    r4 = runner.invoke(
        app,
        ["matte", str(tmp_path / "nope.mp4"), "-w", str(ws.root), "--feather=-1", "--json"],
    )
    assert r4.exit_code == 1
    p4 = json.loads(r4.stdout.strip().splitlines()[-1])
    assert p4["error"]["code"] == "PARAM_INVALID"
