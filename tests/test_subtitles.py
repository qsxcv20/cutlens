"""字幕功能回归：SRT/内联 cues、样式、排版、普通/透明成片烧录、CLI/lint/dry-run。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from cutlens.cli import app
from cutlens.lint import lint_plan
from cutlens.matte import build_matte_id, resolve_source
from cutlens.recipes import get_recipe
from cutlens.render import PlanError, dry_run_plan, render_plan
from cutlens.subtitles import (
    SubtitleError,
    analyze_subtitles,
    load_subtitle_config,
    normalize_style,
    overlay_filter_step,
    parse_srt,
    render_subtitle_overlays,
)
from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace


def _make_color_video(
    path: Path,
    color: str,
    *,
    w: int = 320,
    h: int = 180,
    fps: int = 10,
    dur: float = 1.0,
    rate: str | None = None,
) -> Path:
    ffmpeg, _ = require_ffmpeg()
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:r={rate or fps}:d={dur:g}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def _all_rgb_frames(path: Path, w: int, h: int) -> np.ndarray:
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(-1, h, w, 3)


def _first_rgba_frame(path: Path, w: int, h: int, decoder: str | None = None) -> np.ndarray:
    ffmpeg, _ = require_ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if decoder:
        cmd += ["-c:v", decoder]
    cmd += [
        "-ss", "0.5", "-i", str(path), "-frames:v", "1",
        "-f", "rawvideo", "-pix_fmt", "rgba", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(h, w, 4)


def _make_grayscale_mask(path: Path, w: int, h: int, fps: float, frames: int) -> None:
    ffmpeg, _ = require_ffmpeg()
    raw_frames = []
    for _ in range(frames):
        arr = np.zeros((h, w), dtype=np.uint8)
        arr[:, : w // 2] = 255
        raw_frames.append(arr.tobytes())
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "gray", str(path),
        ],
        input=b"".join(raw_frames),
        check=True,
        capture_output=True,
    )


def _make_matte_cache(ws: Workspace, src, *, target: str = "left") -> str:
    w, h, fps = 160, 90, 10.0
    mid = build_matte_id(
        video_id=src.video_id, source=src.path, info=src.info, target=target, model="auto"
    )
    mdir = ws.root / "mattes" / mid
    mdir.mkdir(parents=True, exist_ok=True)
    _make_grayscale_mask(mdir / "alpha.mp4", w, h, fps, 10)
    Image.new("RGB", (60, 30), (40, 80, 120)).save(mdir / "preview.jpg", quality=80)
    manifest = {
        "schema_version": 1,
        "cache_version": 1,
        "matte_id": mid,
        "video_id": src.video_id,
        "target": target,
        "target_mode": "specified",
        "alpha_file": "alpha.mp4",
        "preview_file": "preview.jpg",
        "width": w,
        "height": h,
        "fps": fps,
        "frames": 10,
        "duration": 1.0,
    }
    (mdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return mid


def test_srt_parse_encodings_and_style_validation(tmp_path):
    srt = (
        "\ufeff1\r\n"
        "00:00:00,100 --> 00:00:01,500 line:0\r\n"
        "<i>你好，世界</i><br>Second &amp; line\r\n"
        "\r\n"
        "2\r\n"
        "00:00:02.000 --> 00:00:03.250\r\n"
        "{\\an8}Bold-ish text\r\n"
        "\r\n"
        "3\r\n"
        "00:00:04,000 --> 00:00:05,000\r\n"
        "   \r\n"
        "\r\n"
        "4\r\n"
        "00:00:06,000 --> 00:00:07,000\r\n"
        "no blank before next\r\n"
        "5\r\n"
        "00:00:08,000 --> 00:00:09,000\r\n"
        "tail cue"
    )
    cues = parse_srt(srt)
    assert [c["start"] for c in cues] == [0.1, 2.0, 6.0, 8.0]
    assert cues[0]["text"] == "你好，世界\nSecond & line"
    assert cues[1]["text"] == "Bold-ish text"
    assert cues[2]["text"] == "no blank before next"
    assert cues[3]["text"] == "tail cue"

    with pytest.raises(SubtitleError) as ei:
        parse_srt("not a subtitle")
    assert ei.value.code == "SUBTITLE_PARSE_FAILED"
    with pytest.raises(SubtitleError) as ei2:
        parse_srt("1\n00:00:02,000 --> 00:00:01,000\nbad")
    assert ei2.value.code == "SUBTITLE_PARSE_FAILED"
    with pytest.raises(SubtitleError) as ei3:
        parse_srt("1\n00:00:01,000 --> 00:00:02,000\n  \n")
    assert ei3.value.code == "SUBTITLE_EMPTY"

    # 文件读取：GB18030、UTF-16、BOM、相对 plan 路径、CLI 追加、样式补丁
    (tmp_path / "plan").mkdir()
    srt_text = "1\n00:00:00,000 --> 00:00:00,500\n中文字幕测试\n"
    gbk = tmp_path / "plan" / "gbk.srt"
    gbk.write_bytes(srt_text.encode("gb18030"))
    utf16 = tmp_path / "plan" / "u16.srt"
    utf16.write_bytes(b"\xff\xfe" + srt_text.encode("utf-16-le"))
    plan_file = tmp_path / "plan" / "plan.json"
    plan = {
        "video": "x",
        "subtitles": {
            "file": "gbk.srt",
            "cues": [{"start": 0.2, "end": 0.6, "text": "内联"}],
            "style": {"size": 24, "color": "#ffff00", "box": True},
        },
        "segments": [{"start_t": 0, "end_t": 1, "reason": "x"}],
    }
    extra = tmp_path / "extra.srt"
    extra.write_text(srt_text.replace("0,000", "0,700").replace("0,500", "0,900"), encoding="utf-8")
    cfg = load_subtitle_config(
        plan,
        plan_path=plan_file,
        extra_files=[extra],
        style_patch={"size": 30, "position": "top"},
    )
    assert cfg is not None
    assert len(cfg["cues"]) == 3
    assert cfg["style"]["size"] == 30.0
    assert cfg["style"]["color"] == "#ffff00"
    assert cfg["style"]["box"] is True
    assert cfg["style"]["position"] == "top"
    assert cfg["files"] == [str(gbk.resolve()), str(extra.resolve())]
    only_u16 = load_subtitle_config({"subtitles": "u16.srt"}, plan_path=plan_file)
    assert only_u16 is not None and only_u16["cues"][0]["text"] == "中文字幕测试"
    assert load_subtitle_config({"video": "x"}) is None
    with pytest.raises(SubtitleError) as missing:
        load_subtitle_config({"subtitles": "nope.srt"}, plan_path=plan_file)
    assert missing.value.code == "SUBTITLE_NOT_FOUND"
    bad_ext = tmp_path / "plan" / "x.ass"
    bad_ext.write_text("[Script Info]", encoding="utf-8")
    with pytest.raises(SubtitleError) as badf:
        load_subtitle_config({"subtitles": "x.ass"}, plan_path=plan_file)
    assert badf.value.code == "SUBTITLE_FORMAT_UNSUPPORTED"
    # 只查文件结构（lint 无 plan_path 时）
    structural = load_subtitle_config(
        {"subtitles": "whatever.srt"}, check_files=False
    )
    assert structural is not None and structural["cues"] == []

    assert normalize_style(None)["position"] == "bottom"
    assert normalize_style({"position": "顶部", "font": "SimHei"})["position"] == "top"
    for bad in (
        {"unknown": 1},
        {"size": 0},
        {"size": True},
        {"color": "notacolor"},
        {"position": "left"},
        {"outline": -1},
        {"box": "yes"},
        {"line_height": 0.1},
        {"shadow_opacity": 2},
    ):
        with pytest.raises(ValueError):
            normalize_style(bad)
    with pytest.raises(SubtitleError) as bad_cue:
        load_subtitle_config(
            {"subtitles": {"cues": [{"start": 1, "end": 1, "text": "x"}]}},
            check_files=False,
        )
    assert bad_cue.value.code == "SUBTITLE_INVALID"
    with pytest.raises(SubtitleError) as empty:
        load_subtitle_config({"subtitles": {"cues": []}}, check_files=False)
    assert empty.value.code == "SUBTITLE_EMPTY"


def test_subtitle_overlay_layout_wrap_style_and_warnings(tmp_path):
    cfg = load_subtitle_config(
        {
            "subtitles": {
            "cues": [
                {
                    "start": 0.2,
                    "end": 0.9,
                    "text": "这是一条很长很长的中文字幕用来验证自动换行以及描边和阴影效果",
                },
                {"start": 1.0, "end": 1.1, "text": "Top 顶部"},
                {"start": 1.2, "end": 1.3, "text": "C"},
                {"start": 5.0, "end": 6.0, "text": "超出时长"},
                {"start": 1.5, "end": 1.6, "text": "超快语速测试文字内容很多很多很多"},
            ],
            "style": {
                "font": "Microsoft YaHei",
                "size": 22,
                "color": "#ffffff",
                "outline_color": "#000000",
                "outline": 2,
                "shadow": 3,
                "box": True,
                "box_color": "#102030",
                "box_opacity": 0.5,
                "margin_h": 20,
                "margin_v": 12,
            },
            },
        },
        check_files=False,
    )
    assert cfg is not None
    out_dir = tmp_path / "subs"
    prep = render_subtitle_overlays(cfg, canvas=(320, 180), duration=2.0, out_dir=out_dir)
    meta = prep["meta"]
    warnings = {w["code"] for w in meta["warnings"]}
    assert meta["count"] == 5 and meta["rendered"] == 4
    assert "SUBTITLE_OUT_OF_RANGE" in warnings
    assert "SUBTITLE_TOO_FAST" in warnings
    assert meta["cues"][0]["lines"] >= 2  # 长中文自动换行
    assert meta["style"]["font"] == "Microsoft YaHei"
    assert meta["style"]["size"] == 22
    overlay0 = prep["overlays"][0]
    img = Image.open(overlay0["path"])
    assert img.mode == "RGBA"
    arr = np.asarray(img)
    assert arr.shape[2] == 4 and arr[..., 3].max() > 200
    # 背景条：存在半透明（非 0 非 255）的蓝色调像素
    semi = (arr[..., 3] > 80) & (arr[..., 3] < 180)
    assert semi.sum() > 100
    assert overlay0["x"] >= 0 and overlay0["y"] >= 0
    assert overlay0["x"] + img.size[0] <= 320
    assert overlay0["y"] + img.size[1] <= 180

    # 位置：top 比 center/bottom 更靠上；box 增大渲染尺寸
    base_plan = {
        "subtitles": {
            "cues": [{"start": 0.0, "end": 1.0, "text": "位置测试"}],
            "style": {"size": 20, "outline": 1, "shadow": 0},
        }
    }
    ys = {}
    sizes = {}
    for pos in ("top", "center", "bottom"):
        c = load_subtitle_config(
            {"subtitles": {**base_plan["subtitles"], "style": {"size": 20, "outline": 1, "position": pos}}},
            check_files=False,
        )
        assert c is not None
        p = render_subtitle_overlays(c, canvas=(320, 180), duration=1.0, out_dir=tmp_path / f"p_{pos}")
        ov = p["overlays"][0]
        im = Image.open(ov["path"])
        ys[pos] = ov["y"] + im.size[1] / 2
        sizes[pos] = im.size
    assert ys["top"] < ys["center"] < ys["bottom"]
    c_box = load_subtitle_config(
        {"subtitles": {"cues": [{"start": 0.0, "end": 1.0, "text": "位置测试"}], "style": {"size": 20, "outline": 1, "box": True}}},
        check_files=False,
    )
    assert c_box is not None
    p_box = render_subtitle_overlays(c_box, canvas=(320, 180), duration=1.0, out_dir=tmp_path / "box")
    im_box = Image.open(p_box["overlays"][0]["path"])
    assert im_box.size[0] > sizes["bottom"][0] and im_box.size[1] > sizes["bottom"][1]

    # 字体不存在：回退默认字体并告警（不再硬失败）
    c_badfont = load_subtitle_config(
        {"subtitles": {"cues": [{"start": 0, "end": 1, "text": "x"}], "style": {"font": "NoSuchFontXYZ"}}},
        check_files=False,
    )
    assert c_badfont is not None
    a_badfont = analyze_subtitles(c_badfont, canvas=(320, 180), duration=1.0)
    assert "SUBTITLE_FONT_FALLBACK" in {w["code"] for w in a_badfont["warnings"]}
    assert a_badfont["style"]["font"] != "NoSuchFontXYZ"
    # 指定字体缺中文字符：自动回退到覆盖更全的字体并告警（不出方块）
    c_arial_cn = load_subtitle_config(
        {"subtitles": {"cues": [{"start": 0, "end": 1, "text": "你好"}], "style": {"font": "Arial", "size": 20}}},
        check_files=False,
    )
    assert c_arial_cn is not None
    a_ac = analyze_subtitles(c_arial_cn, canvas=(320, 180), duration=1.0)
    assert "SUBTITLE_FONT_FALLBACK" in {w["code"] for w in a_ac["warnings"]}
    assert a_ac["style"]["font"] != "Arial"
    # 所有候选字体都没有的字符（Unicode 私有区）：给出缺字告警
    c_pua = load_subtitle_config(
        {"subtitles": {"cues": [{"start": 0, "end": 1, "text": "私有\ue123"}], "style": {"size": 20}}},
        check_files=False,
    )
    assert c_pua is not None
    a_pua = analyze_subtitles(c_pua, canvas=(320, 180), duration=1.0)
    assert "SUBTITLE_GLYPH_MISSING" in {w["code"] for w in a_pua["warnings"]}
    c_big = load_subtitle_config(
        {"subtitles": {"cues": [{"start": 0, "end": 1, "text": "一行\n两行\n三行\n四行"}], "style": {"size": 80, "outline": 0, "margin_v": 0}}},
        check_files=False,
    )
    assert c_big is not None
    a_big = analyze_subtitles(c_big, canvas=(320, 180), duration=1.0)
    assert "SUBTITLE_OVERFLOW" in {w["code"] for w in a_big["warnings"]}
    assert normalize_style({"stroke": 3})["outline"] == 3.0
    with pytest.raises(ValueError, match="stroke"):
        normalize_style({"stroke": 3, "outline": 2})


def test_subtitle_auto_typography_wrap_reading_speed_overlap_and_range(tmp_path):
    def cfg(text: str, *, start: float = 0.0, end: float = 1.0, style: dict | None = None):
        c = load_subtitle_config(
            {"subtitles": {"cues": [{"start": start, "end": end, "text": text}], **({"style": style} if style else {})}},
            check_files=False,
        )
        assert c is not None
        return c

    # 自动字号/安全边距：横屏 1080p 字号 4.5% 画高、底边距 8%、左右 5%
    land = analyze_subtitles(cfg("短句"), canvas=(1920, 1080), duration=1.0)
    st = land["style"]
    assert st["size"] == round(1080 * 0.045)
    assert st["margin_v"] == round(1080 * 0.08)
    assert st["margin_h"] == round(1920 * 0.05)
    assert st["outline"] == round(st["size"] * 0.06)
    assert land["range"] == {"start": 0.0, "end": 1.0}
    # 竖屏：字号 5% 画高、底边距 15% 画高
    port = analyze_subtitles(cfg("短句"), canvas=(1080, 1920), duration=1.0)
    assert port["style"]["size"] == round(1920 * 0.05)
    assert port["style"]["margin_v"] == round(1920 * 0.15)
    assert port["style"]["margin_h"] == round(1080 * 0.05)
    # 每行字数：横屏 16 个中文字 → 2 行；31 字 → 3 行并告警建议拆条
    p16 = render_subtitle_overlays(
        cfg("一二三四五六七八九十甲乙丙丁戊己"), canvas=(1920, 1080), duration=1.0, out_dir=tmp_path / "w16"
    )
    assert p16["meta"]["cues"][0]["lines"] == 2
    p31 = analyze_subtitles(
        cfg("这是一条很长很长的中文字幕用来验证自动换行以及排版安全边距效果", start=0.0, end=4.0),
        canvas=(1920, 1080),
        duration=4.0,
    )
    assert "SUBTITLE_TOO_MANY_LINES" in {w["code"] for w in p31["warnings"]}
    # 阅读速度：>9 字/秒才告警
    fast = analyze_subtitles(cfg("一二三四五六七八九十", start=0.0, end=1.0), canvas=(1280, 720), duration=1.0)
    assert "SUBTITLE_TOO_FAST" in {w["code"] for w in fast["warnings"]}
    ok = analyze_subtitles(cfg("一二三四五六七八九", start=0.0, end=1.0), canvas=(1280, 720), duration=1.0)
    assert "SUBTITLE_TOO_FAST" not in {w["code"] for w in ok["warnings"]}
    # 重叠 cue 告警
    ov_cfg = load_subtitle_config(
        {
            "subtitles": {
                "cues": [
                    {"start": 0.0, "end": 1.0, "text": "第一句"},
                    {"start": 0.8, "end": 1.8, "text": "第二句"},
                ]
            }
        },
        check_files=False,
    )
    assert ov_cfg is not None
    ov = analyze_subtitles(ov_cfg, canvas=(1280, 720), duration=3.0)
    assert "SUBTITLE_OVERLAP" in {w["code"] for w in ov["warnings"]}
    assert ov["range"] == {"start": 0.0, "end": 1.8}


def test_render_plan_subtitles_normal_style_and_timeline(tmp_path):
    ws = Workspace(tmp_path / "ws_sub").ensure()
    red = _make_color_video(tmp_path / "red.mp4", "red", w=320, h=180, fps=10, dur=1.0)
    blue = _make_color_video(tmp_path / "blue.mp4", "blue", w=320, h=180, fps=10, dur=1.0)
    src_r = resolve_source(ws, str(red))
    src_b = resolve_source(ws, str(blue))
    plan = {
        "intent": "两段字幕测试",
        "fade_out": 0,
        "segments": [
            {"video": src_r.video_id, "start_t": 0.0, "end_t": 0.5, "reason": "红"},
            {"video": src_b.video_id, "start_t": 0.0, "end_t": 0.5, "reason": "蓝"},
        ],
        "subtitles": {
            "cues": [
                {"start": 0.1, "end": 0.45, "text": "第一段字幕"},
                {"start": 0.6, "end": 0.95, "text": "第二段字幕"},
            ],
            "style": {
                "font": "Microsoft YaHei",
                "size": 22,
                "color": "#ffff00",
                "outline_color": "#000000",
                "outline": 2,
                "position": "bottom",
                "box": True,
                "box_color": "#000000",
                "box_opacity": 0.6,
            },
        },
    }
    out = tmp_path / "with_subs.mp4"
    rep = dry_run_plan(ws, plan, out)
    assert rep["ok"] is True
    sub_rep = rep["subtitles"]
    assert sub_rep["count"] == 2 and sub_rep["rendered"] == 2
    assert sub_rep["style"]["color"] == "#ffff00"
    assert sub_rep["style"]["box"] is True
    assert not out.exists()

    made = render_plan(ws, plan, out)
    assert made.is_file()
    frames = _all_rgb_frames(made, 320, 180)
    assert len(frames) >= 9
    # t=0.2 红底上应出现黄色字幕像素（位于下半部）
    f1 = frames[2].astype(int)
    yellow1 = (f1[..., 0] > 170) & (f1[..., 1] > 170) & (f1[..., 2] < 120)
    ys, xs = np.nonzero(yellow1)
    assert len(xs) > 20 and ys.mean() > 90
    # t=0.0（红底无字幕）不应有亮黄色像素簇
    f0 = frames[0].astype(int)
    yellow0 = (f0[..., 0] > 170) & (f0[..., 1] > 170) & (f0[..., 2] < 120)
    assert yellow0.sum() < 10
    # t=0.75 蓝底上应出现黄色字幕（成片时间轴第二段，不是源时间轴）
    f2 = frames[7].astype(int)
    yellow2 = (f2[..., 0] > 170) & (f2[..., 1] > 170) & (f2[..., 2] < 120)
    assert yellow2.sum() > 20
    # 后半段红/蓝场景正确
    assert f2[..., 2].mean() > f2[..., 0].mean()
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["subtitles"]["count"] == 2 and cuts["subtitles"]["rendered"] == 2
    assert cuts["subtitles"]["style"]["font"] == "Microsoft YaHei"
    assert cuts["subtitles"]["cues"][0]["text"] == "第一段字幕"
    assert cuts["subtitles"]["cues"][1]["start"] == 0.6

    # 字幕相对 plan 文件目录解析 + 顶部红字（无描边）风格
    pdir = tmp_path / "plandir"
    pdir.mkdir()
    srt = pdir / "subs.srt"
    srt.write_text("1\n00:00:00,100 --> 00:00:00,900\nTOP TEXT\n", encoding="utf-8")
    plan2 = {
        "video": src_b.video_id,
        "fade_out": 0,
        "segments": [{"start_t": 0.0, "end_t": 0.5, "reason": "蓝"}],
        "subtitles": {
            "file": "subs.srt",
            "style": {"font": "Arial", "size": 20, "color": "#ff0000", "outline": 0, "position": "top", "margin_v": 6},
        },
    }
    plan_file = pdir / "plan.json"
    plan_file.write_text(json.dumps(plan2, ensure_ascii=False), encoding="utf-8")
    out2 = tmp_path / "top_red.mp4"
    rep2 = dry_run_plan(ws, plan2, out2, plan_path=plan_file)
    assert rep2["ok"] is True and rep2["subtitles"]["count"] == 1
    render_plan(ws, plan2, out2, plan_path=plan_file)
    fr = _all_rgb_frames(out2, 320, 180)[2].astype(int)
    red_px = (fr[..., 0] > 160) & (fr[..., 1] < 100) & (fr[..., 2] < 100)
    ys2, _ = np.nonzero(red_px)
    assert len(ys2) > 10 and ys2.mean() < 50


def test_render_plan_subtitles_transparent_mov_and_webm(tmp_path):
    ws = Workspace(tmp_path / "ws_sub_trans").ensure()
    red = _make_color_video(tmp_path / "red160.mp4", "red", w=160, h=90, fps=10, dur=1.0)
    src = resolve_source(ws, str(red))
    _make_matte_cache(ws, src, target="left")
    plan = {
        "video": src.video_id,
        "fade_out": 0,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "透明字幕",
                "matte": {"target": "left", "background": "transparent"},
            }
        ],
        "subtitles": {
            "cues": [{"start": 0.2, "end": 0.8, "text": "透明字幕 Test"}],
            "style": {"font": "Microsoft YaHei", "size": 16, "color": "#ffffff", "outline_color": "#000000", "outline": 1, "position": "bottom", "margin_v": 4},
        },
    }
    out_mov = tmp_path / "sub_trans.mov"
    rep = dry_run_plan(ws, plan, out_mov)
    assert rep["ok"] is True and rep["subtitles"]["rendered"] == 1
    made = render_plan(ws, plan, out_mov)
    assert made.is_file()
    frame = _first_rgba_frame(out_mov, 160, 90)
    # 左半是不透明红场，右半是透明底
    assert frame[45, 20, 3] > 240 and frame[45, 20, 0] > 180
    # 右半（透明区）有字幕文字：不透明且亮色像素；远离文字处仍透明
    right = frame[:, 80:, :]
    bright_opaque = (right[..., 3] > 180) & (right[..., :3].min(axis=2) > 120)
    assert bright_opaque.sum() > 5
    assert frame[5, 150, 3] < 20
    cuts = json.loads(Path(str(out_mov) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["subtitles"]["rendered"] == 1
    assert cuts["mattes"][0]["transparent"] is True

    out_webm = tmp_path / "sub_trans.webm"
    rep_w = dry_run_plan(ws, plan, out_webm)
    assert rep_w["ok"] is True
    made_w = render_plan(ws, plan, out_webm)
    assert made_w.is_file()
    fw = _first_rgba_frame(out_webm, 160, 90, decoder="libvpx-vp9")
    assert fw[5, 150, 3] < 25
    right_w = fw[:, 80:, :]
    bright_w = (right_w[..., 3] > 160) & (right_w[..., :3].min(axis=2) > 100)
    assert bright_w.sum() > 4


def test_cli_render_subtitle_options_and_errors_and_lint(tmp_path):
    ws = Workspace(tmp_path / "ws_cli_sub").ensure()
    blue = _make_color_video(tmp_path / "blue.mp4", "blue", w=320, h=180, fps=10, dur=1.0)
    src = resolve_source(ws, str(blue))
    plan = {
        "video": src.video_id,
        "fade_out": 0,
        "segments": [{"start_t": 0.0, "end_t": 0.5, "reason": "蓝"}],
    }
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    srt = tmp_path / "subs.srt"
    srt.write_text("1\n00:00:00,100 --> 00:00:00,900\nCLI 字幕测试\n", encoding="utf-8")
    runner = CliRunner()
    # dry-run：样式补丁 + 纯开关
    r = runner.invoke(
        app,
        [
            "render", str(plan_file), "-w", str(ws.root),
            "--subtitle", str(srt), "--subtitle-position", "top",
            "--subtitle-color", "#ffff00", "--subtitle-size", "20", "--subtitle-box",
            "--dry-run", "--json",
        ],
    )
    assert r.exit_code == 0, r.output
    rep = json.loads(r.stdout.strip().splitlines()[-1])
    assert rep["ok"] is True
    assert rep["subtitles"]["count"] == 1 and rep["subtitles"]["rendered"] == 1
    assert rep["subtitles"]["style"]["position"] == "top"
    assert rep["subtitles"]["style"]["color"] == "#ffff00"
    assert rep["subtitles"]["style"]["size"] == 20
    assert rep["subtitles"]["style"]["box"] is True
    # 纯开关不接受值
    r_switch = runner.invoke(
        app,
        ["render", str(plan_file), "-w", str(ws.root), "--subtitle-box", "true", "--dry-run"],
    )
    assert r_switch.exit_code == 2, r_switch.output

    # 真渲染 + --json 返回字幕摘要
    out = tmp_path / "cli_sub.mp4"
    r2 = runner.invoke(
        app,
        [
            "render", str(plan_file), "-o", str(out), "-w", str(ws.root),
            "--subtitle", str(srt), "--subtitle-color", "#ffff00",
            "--subtitle-position", "top", "--subtitle-size", "20", "--json",
        ],
    )
    assert r2.exit_code == 0, r2.output
    payload = json.loads(r2.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["subtitles"]["count"] == 1 and payload["subtitles"]["rendered"] == 1
    assert payload["subtitles"]["style"]["position"] == "top"
    assert payload["subtitles"]["style"]["color"] == "#ffff00"
    frames = _all_rgb_frames(out, 320, 180)
    f = frames[2].astype(int)
    yellow = (f[..., 0] > 160) & (f[..., 1] > 160) & (f[..., 2] < 130)
    ys, _ = np.nonzero(yellow)
    assert len(ys) > 15 and ys.mean() < 60

    # CLI 单句内联：--subtitle-text + --subtitle-start/--subtitle-end（不写 SRT 也能加字幕）
    out_inline = tmp_path / "cli_inline.mp4"
    r_in = runner.invoke(
        app,
        [
            "render", str(plan_file), "-o", str(out_inline), "-w", str(ws.root),
            "--subtitle-text", "CLI内联字幕", "--subtitle-start", "0.1", "--subtitle-end", "0.45",
            "--subtitle-color", "#ffff00", "--subtitle-position", "bottom", "--subtitle-size", "20", "--json",
        ],
    )
    assert r_in.exit_code == 0, r_in.output
    p_in = json.loads(r_in.stdout.strip().splitlines()[-1])
    assert p_in["ok"] is True and p_in["subtitles"]["count"] == 1
    assert p_in["subtitles"]["range"] == {"start": 0.1, "end": 0.45}
    cuts_in = json.loads(Path(str(out_inline) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts_in["subtitles"]["cues"][0]["text"] == "CLI内联字幕"
    fr_in = _all_rgb_frames(out_inline, 320, 180)[2].astype(int)
    yel_in = (fr_in[..., 0] > 160) & (fr_in[..., 1] > 160) & (fr_in[..., 2] < 130)
    assert yel_in.sum() > 15
    # 参数个数不匹配：明确报错
    r_mis = runner.invoke(
        app,
        ["render", str(plan_file), "-w", str(ws.root), "--subtitle-text", "A", "--subtitle-start", "0.1", "--dry-run"],
    )
    assert r_mis.exit_code == 1
    assert "个数必须相同" in r_mis.output
    r_mis2 = runner.invoke(
        app,
        ["render", str(plan_file), "-w", str(ws.root), "--subtitle-text", "A", "--dry-run", "--json"],
    )
    assert r_mis2.exit_code == 1
    assert "个数必须相同" in r_mis2.output

    # 缺字幕文件：dry-run 报错、真渲染失败且不写文件
    missing_srt = tmp_path / "nope.srt"
    r3 = runner.invoke(
        app,
        ["render", str(plan_file), "-w", str(ws.root), "--subtitle", str(missing_srt), "--dry-run", "--json"],
    )
    assert r3.exit_code == 1, r3.output
    rep3 = json.loads(r3.stdout.strip().splitlines()[-1])
    assert rep3["ok"] is False
    assert any("字幕配置无效" in e and "不存在" in e for e in rep3["errors"])
    out_bad = tmp_path / "bad.mp4"
    with pytest.raises(PlanError, match="字幕配置无效"):
        render_plan(ws, plan, out_bad, subtitle_files=[missing_srt])
    assert not out_bad.exists()

    # lint R8：内联坏样式/坏 cue 报错；文件缺失在给定 plan_path 时也报错
    bad_plan = {
        "video": "v",
        "segments": [{"start_t": 0, "end_t": 1, "reason": "x"}],
        "subtitles": {"cues": [{"start": 0, "end": 1, "text": "x"}], "style": {"position": "left"}},
    }
    findings = lint_plan(bad_plan, get_recipe("high-energy"))
    r8 = [f for f in findings if f.rule == "R8"]
    assert len(r8) == 1 and r8[0].level == "error"
    ok_plan = {
        "video": "v",
        "segments": [{"start_t": 0, "end_t": 1, "reason": "x"}],
        "subtitles": [{"start": 0, "end": 1, "text": "ok"}],
    }
    assert not [f for f in lint_plan(ok_plan, get_recipe("high-energy")) if f.rule == "R8"]
    missing_plan_file = tmp_path / "lint_missing.json"
    plan_missing = {**plan, "subtitles": "nope.srt"}
    missing_plan_file.write_text(json.dumps(plan_missing, ensure_ascii=False), encoding="utf-8")
    r_lint = runner.invoke(app, ["lint", str(missing_plan_file), "--json"])
    assert r_lint.exit_code == 3, r_lint.output
    lp = json.loads(r_lint.stdout.strip().splitlines()[-1])
    assert lp["ok"] is False and lp["errors"] >= 1
    # lint 对重叠 cue 给 warn（默认不改退出码，--strict 才 3）
    overlap_plan = {
        "video": "v",
        "segments": [{"start_t": 0, "end_t": 1, "reason": "x"}],
        "subtitles": [
            {"start": 0.0, "end": 0.8, "text": "第一句"},
            {"start": 0.6, "end": 1.0, "text": "第二句"},
        ],
    }
    r_ov = [f for f in lint_plan(overlap_plan, get_recipe("high-energy")) if f.rule == "R8"]
    assert len(r_ov) == 1 and r_ov[0].level == "warn" and "重叠" in r_ov[0].message


def test_subtitle_timing_clamp_skip_and_empty_render(tmp_path):
    cfg = load_subtitle_config(
        {
            "subtitles": {
                "cues": [
                    {"start": 0.0, "end": 1.2, "text": "跨尾部"},
                    {"start": 2.0, "end": 3.0, "text": "完全超出"},
                    {"start": 0.5, "end": 0.505, "text": "太短"},
                ]
            }
        },
        check_files=False,
    )
    assert cfg is not None
    out_dir = tmp_path / "timed"
    prep = render_subtitle_overlays(cfg, canvas=(320, 180), duration=1.0, out_dir=out_dir)
    codes = [w["code"] for w in prep["meta"]["warnings"]]
    assert "SUBTITLE_CLAMPED" in codes
    assert "SUBTITLE_OUT_OF_RANGE" in codes
    assert "SUBTITLE_TOO_SHORT" in codes
    assert prep["meta"]["rendered"] == 1
    assert prep["overlays"][0]["end"] == 1.0

    # 全部被跳过时普通成片仍正常输出、不叠加
    ws = Workspace(tmp_path / "ws_skip").ensure()
    red = _make_color_video(tmp_path / "r.mp4", "red", w=160, h=90, fps=10, dur=0.5)
    src = resolve_source(ws, str(red))
    plan = {
        "video": src.video_id,
        "fade_out": 0,
        "segments": [{"start_t": 0.0, "end_t": 0.5, "reason": "x"}],
        "subtitles": [{"start": 1.0, "end": 2.0, "text": "超出成片"}],
    }
    out = tmp_path / "skip.mp4"
    rep = dry_run_plan(ws, plan, out)
    assert rep["ok"] is True and rep["subtitles"]["rendered"] == 0
    assert any("字幕" in w and "超出" in w for w in rep["warnings"])
    render_plan(ws, plan, out)
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["subtitles"]["rendered"] == 0
    assert any(w["code"] == "SUBTITLE_OUT_OF_RANGE" for w in cuts["subtitles"]["warnings"])


def test_render_plan_subtitles_with_bgm_and_cross_cut_cue(tmp_path):
    ws = Workspace(tmp_path / "ws_sub_bgm").ensure()
    red = _make_color_video(tmp_path / "red_b.mp4", "red", w=320, h=180, fps=10, dur=1.0)
    blue = _make_color_video(tmp_path / "blue_b.mp4", "blue", w=320, h=180, fps=10, dur=1.0)
    src_r = resolve_source(ws, str(red))
    src_b = resolve_source(ws, str(blue))
    ffmpeg, ffprobe = require_ffmpeg()
    music = tmp_path / "bgm.wav"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2:sample_rate=44100",
            "-c:a", "pcm_s16le", str(music),
        ],
        check=True,
        capture_output=True,
    )
    # 一条 cue 横跨切段点 0.5s：字幕在最终成片时间轴上叠加，不按段切碎
    plan = {
        "video": src_r.video_id,
        "fade_out": 0,
        "segments": [
            {"video": src_r.video_id, "start_t": 0.0, "end_t": 0.5, "reason": "红"},
            {"video": src_b.video_id, "start_t": 0.0, "end_t": 0.5, "reason": "蓝"},
        ],
        "subtitles": {
            "cues": [{"start": 0.35, "end": 0.65, "text": "跨切点字幕"}],
            "style": {"font": "Microsoft YaHei", "size": 20, "color": "#ffff00", "outline": 2, "position": "bottom"},
        },
    }
    out = tmp_path / "bgm_subs.mp4"
    rep = dry_run_plan(ws, plan, out, music=music)
    assert rep["ok"] is True
    assert rep["subtitles"]["rendered"] == 1
    assert rep["subtitles"]["range"] == {"start": 0.35, "end": 0.65}
    made = render_plan(ws, plan, out, music=music, music_volume=0.3, music_fade_in=0.1, music_fade_out=0.1)
    assert made.is_file()
    # 音频流仍在（BGM 混入后字幕烧录只重编码视频、copy 音频）
    pr = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(made)],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    streams = json.loads(pr.stdout)["streams"]
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    assert audio, "混入 BGM 并烧录字幕后应保留音频流"
    assert 0.5 <= float(audio[0].get("duration", 0)) <= 1.3
    dur_ok = [s for s in streams if s.get("codec_type") == "video"]
    assert dur_ok and 0.7 <= float(dur_ok[0].get("duration", 0)) <= 1.2
    frames = _all_rgb_frames(made, 320, 180).astype(int)
    assert len(frames) >= 9
    yel = (frames[..., 0] > 170) & (frames[..., 1] > 170) & (frames[..., 2] < 120)
    # t=0.5（恰在切段点）字幕应持续显示；t=0.2 与 t=0.8 时不在 cue 时间内
    assert yel[5].sum() > 20
    assert yel[2].sum() < 10 and yel[8].sum() < 10
    cuts = json.loads(Path(str(made) + ".cuts.json").read_text(encoding="utf-8"))
    assert cuts["subtitles"]["rendered"] == 1
    assert cuts["subtitles"]["cues"][0]["start"] == 0.35 and cuts["subtitles"]["cues"][0]["end"] == 0.65


def test_burn_subtitles_does_not_extend_video_duration(tmp_path):
    step = overlay_filter_step(
        1, {"x": 0, "y": 0, "start": 0.2, "end": 1.5}, "0:v"
    )
    assert "eof_action=pass" in step
    assert "enable='gte(t,0.200)*lt(t,1.500)'" in step

    ws = Workspace(tmp_path / "ws_sub_dur").ensure()
    raw = tmp_path / "av4s.mp4"
    ffmpeg, ffprobe = require_ffmpeg()
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=red:s=320x180:r=30:d=4.0",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4.0:sample_rate=44100",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(raw),
        ],
        check=True,
        capture_output=True,
    )
    src = resolve_source(ws, str(raw))
    plan = {
        "video": src.video_id,
        "fade_out": 0,
        "segments": [{"start_t": 0.0, "end_t": 4.0, "reason": "四秒"}],
        "subtitles": {
            "cues": [{"start": 0.2, "end": 1.5, "text": "hello world"}],
            "style": {"font": "Arial", "size": 20, "outline": 1},
        },
    }
    out = tmp_path / "sub4s.mp4"
    made = render_plan(ws, plan, out)
    assert made.is_file()
    pr = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-show_entries", "stream=codec_type,duration,nb_frames",
            "-of", "json", str(made),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(pr.stdout)["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    audio = next(s for s in streams if s["codec_type"] == "audio")
    assert int(video["nb_frames"]) == 120
    assert abs(float(video["duration"]) - 4.0) < 0.05
    assert abs(float(audio["duration"]) - 4.0) < 0.05
    cuts = json.loads(Path(str(made) + ".cuts.json").read_text(encoding="utf-8"))
    assert abs(float(cuts["duration"]) - 4.0) < 0.05
    frames = _all_rgb_frames(made, 320, 180).astype(int)
    assert len(frames) == 120
    # 字幕仅出现在 [0.2, 1.5)：t=1.0 显示浅色字，t=0.1 与 t=1.8 不显示
    def white_px(idx: int) -> int:
        fr = frames[idx]
        return int(((fr[..., 0] > 170) & (fr[..., 1] > 170) & (fr[..., 2] > 170)).sum())

    assert white_px(30) > 30
    assert white_px(3) < 10
    assert white_px(54) < 10
