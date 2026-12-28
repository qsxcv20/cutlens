"""preview 命令：内建/自定义回调执行、默认采样、拼图与 JSON、结构化中文报错、不写视频。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.workspace import Workspace

runner = CliRunner()
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".gif"}


def _ffmpeg_or_skip() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    return ffmpeg


def _encode_frames(
    path: Path, frames: list[np.ndarray], fps: float
) -> Path:
    ffmpeg = _ffmpeg_or_skip()
    h, w = frames[0].shape[:2]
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
            "8",
            str(path),
        ],
        input=raw,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")[:400]
    return path


def _make_clip(
    tmp_path: Path, name: str = "clip.mp4", n: int = 60, fps: float = 30.0
) -> Path:
    """每帧 R 通道 = i*4（i=0..n-1），用于核对解码到的源帧与 ctx 传参。"""
    w, h = 160, 90
    frames = []
    for i in range(n):
        arr = np.empty((h, w, 3), dtype=np.uint8)
        arr[:] = (min(255, i * 4), 60, 120)
        frames.append(arr)
    return _encode_frames(tmp_path / name, frames, fps)


def _make_green_clip(
    tmp_path: Path, name: str = "green.mp4", n: int = 12, fps: float = 10.0
) -> tuple[Path, list[list[tuple[float, float]]]]:
    w, h = 160, 90
    frames: list[np.ndarray] = []
    quads: list[list[tuple[float, float]]] = []
    for i in range(n):
        im = Image.new("RGB", (w, h), (90, 95, 100))
        dr = ImageDraw.Draw(im)
        x0 = 20 + i * 6
        y0 = 15.0
        qw, qh = 50.0, 40.0
        tilt = i * 1.0
        quad = [
            (x0 + tilt * 0.4, y0),
            (x0 + qw + tilt, y0 + tilt),
            (x0 + qw, y0 + qh),
            (x0, y0 + qh),
        ]
        dr.polygon(quad, fill=(0, 200, 0))
        frames.append(np.asarray(im))
        quads.append(quad)
    return _encode_frames(tmp_path / name, frames, fps), quads


def _write_json(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _single_json(res, exit_code: int = 0) -> dict:
    assert res.exit_code == exit_code, res.output
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"应只输出一行 JSON：{res.stdout!r}"
    return json.loads(lines[0])


def _err_from(res) -> dict:
    payload = json.loads([ln for ln in res.stdout.splitlines() if ln.strip()][-1])
    assert payload["schema_version"] == 1
    assert payload["ok"] is False
    err = payload["error"]
    assert CJK_RE.search(err["message"]), err
    return err


def _cell_center(sheet_path: Path, cell_idx: int, n_cells: int, src_size=(160, 90)):
    """按拼图布局算第 cell_idx（0 基）格内源图中心对应的像素坐标。"""
    import math

    img = Image.open(sheet_path).convert("RGB")
    cols = max(1, math.ceil(math.sqrt(float(n_cells))))
    cell_w = 360
    cell_h = max(2, round(cell_w * src_size[1] / src_size[0]))
    label_h, pad = 24, 6
    r, c = divmod(cell_idx, cols)
    x = pad + c * (cell_w + pad)
    y = pad + r * (cell_h + label_h + pad)
    return img, (x, y, cell_w, cell_h)


def _assert_rgb_close(got: tuple[int, int, int], want: tuple[int, int, int], tol: int = 14) -> None:
    for g, w in zip(got, want, strict=True):
        assert abs(int(g) - int(w)) <= tol, (got, want)


# ---------------------------------------------------------------------------
# 帮助
# ---------------------------------------------------------------------------


def test_preview_help_lists_command_and_options():
    res = _invoke(["preview", "--help"])
    assert res.exit_code == 0, res.output
    out = res.output
    for token in ("--segment", "--frames", "--count", "--sheet", "--json", "planar_replace", "不渲染", "拼图"):
        assert token in out, token
    flat = re.sub(r"\s+", "", out)
    assert "TL→TR→BR→BL" in flat
    assert "预扫效果帧范围" in flat
    assert "[x1,y1,x2,y2,x3,y3,x4,y4]" in flat
    assert "min_area_fraction" in flat
    assert "hue_range=45" in flat
    top = _invoke(["--help"])
    assert top.exit_code == 0 and "preview" in top.output


# ---------------------------------------------------------------------------
# 自定义回调 + ctx 对齐 + 源帧解码
# ---------------------------------------------------------------------------

_PLUGIN = '''
import json
from pathlib import Path

def mark(frame, t, u, ctx):
    log = Path(ctx["plan_dir"]) / "calls.jsonl"
    rec = {
        "t": t, "u": u, "params": dict(ctx["params"]), "plan_dir": ctx["plan_dir"],
        "fps": ctx["fps"], "width": ctx["width"], "height": ctx["height"],
        "shape": list(frame.shape),
        "frame_index": ctx["frame_index"], "effect_frame_index": ctx["effect_frame_index"],
        "effect_frame_count": ctx["effect_frame_count"], "effect_index": ctx["effect_index"],
        "effect_type": ctx["effect_type"], "segment_index": ctx["segment_index"],
        "duration": ctx["duration"], "frame_count": ctx["frame_count"],
        "mean_r": float(frame[..., 0].mean()),
    }
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\\n")
    out = frame.copy()
    out[:, :, :] = (7, 200, 33)
    return out
'''


def test_preview_custom_callback_executed_with_render_ctx(tmp_path):
    clip = _make_clip(tmp_path, n=60, fps=30.0)
    (tmp_path / "fx_marker.py").write_text(_PLUGIN, encoding="utf-8")
    plan = {
        "video": str(clip),
        "segments": [
            {
                "start_t": 0.5,
                "end_t": 1.5,
                "reason": "自定义回调",
                "effects": [
                    {
                        "type": "custom",
                        "start_t": 0.0,
                        "end_t": 1.0,
                        "params": {"module": "fx_marker.py", "callable": "mark", "k": 5},
                    }
                ],
            }
        ],
    }
    plan_path = _write_json(tmp_path / "plan.json", plan)
    sheet = tmp_path / "out" / "custom.jpg"
    res = _invoke(
        [
            "preview",
            plan_path,
            "--segment",
            "1",
            "--frames",
            "18,39",
            "--sheet",
            sheet,
            "--json",
        ]
    )
    data = _single_json(res)
    assert set(data) == {
        "schema_version",
        "ok",
        "segment",
        "frames",
        "effects",
        "sheet",
        "elapsed_s",
    }
    assert data["schema_version"] == 1 and data["ok"] is True and data["segment"] == 1
    assert data["frames"] == [
        {"src_frame": 18, "src_t": 0.6, "sheet_cell": 1},
        {"src_frame": 39, "src_t": 1.3, "sheet_cell": 2},
    ]
    assert isinstance(data["elapsed_s"], (int, float)) and data["elapsed_s"] >= 0
    assert data["effects"][0]["index"] == 1
    assert data["effects"][0]["type"] == "custom"
    assert data["effects"][0]["params"]["k"] == 5
    assert data["effects"][0]["start_t"] == 0.0 and data["effects"][0]["end_t"] == 1.0
    assert data["sheet"] == str(sheet.resolve())
    assert sheet.is_file() and sheet.stat().st_size > 0

    # 回调 ctx 与正式渲染一致；解码到的源帧与请求帧号一致（mean_r = i*4）
    calls = [
        json.loads(line)
        for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(calls) == 2
    c0, c1 = calls
    assert c0["t"] == pytest.approx(3.5 / 30)
    assert c0["u"] == pytest.approx(3.5 / 30)
    assert c0["frame_index"] == 3 and c0["effect_frame_index"] == 3
    assert c0["effect_frame_count"] == 30 and c0["duration"] == pytest.approx(1.0)
    assert c0["effect_index"] == 0 and c0["effect_type"] == "custom"
    assert c0["segment_index"] == 1 and c0["frame_count"] == 30
    assert c0["fps"] == pytest.approx(30.0)
    assert (c0["width"], c0["height"]) == (160, 90)
    assert c0["plan_dir"] == str(plan_path.resolve().parent)
    assert c0["params"]["module"] == "fx_marker.py" and c0["params"]["k"] == 5
    assert c0["mean_r"] == pytest.approx(18 * 4, abs=6)
    assert c1["frame_index"] == 24 and c1["effect_frame_index"] == 24
    assert c1["t"] == pytest.approx(24.5 / 30)
    assert c1["mean_r"] == pytest.approx(39 * 4, abs=6)

    # 拼图 2 格一行：两格都是插件填的标记色 (7,200,33)
    img, (x0, y0, cw, ch) = _cell_center(sheet, 0, 2)
    assert img.size == (6 + 2 * (360 + 6), 6 + ch + 24 + 6)
    _assert_rgb_close(img.getpixel((x0 + cw // 2, y0 + ch // 2)), (7, 200, 33))
    img1, (x1, y1, cw, ch) = _cell_center(sheet, 1, 2)
    _assert_rgb_close(img1.getpixel((x1 + cw // 2, y1 + ch // 2)), (7, 200, 33))


# ---------------------------------------------------------------------------
# 内建效果
# ---------------------------------------------------------------------------


def test_preview_builtin_mask_focus(tmp_path):
    clip = _make_clip(tmp_path, n=60, fps=30.0)
    plan = {
        "video": str(clip),
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 2.0,
                "reason": "蒙版聚焦",
                "effects": [
                    {
                        "type": "mask_focus",
                        "start_t": 0.0,
                        "params": {
                            "shape": "rect",
                            "width": 0.5,
                            "height": 0.5,
                            "center": [0.5, 0.5],
                            "outside_opacity": 0.0,
                            "feather": 0.0,
                        },
                    }
                ],
            }
        ],
    }
    plan_path = _write_json(tmp_path / "plan.json", plan)
    sheet = tmp_path / "mf.jpg"
    data = _single_json(
        _invoke(["preview", plan_path, "--segment", "1", "--frames", "0", "--sheet", sheet, "--json"])
    )
    assert data["ok"] is True and data["frames"][0]["src_frame"] == 0
    assert data["effects"][0]["type"] == "mask_focus"
    img, (x0, y0, cw, ch) = _cell_center(sheet, 0, 1)
    # 源帧 0 颜色 (0,60,120)：蒙版内保留，蒙版外压黑
    _assert_rgb_close(img.getpixel((x0 + cw // 2, y0 + ch // 2)), (0, 60, 120))
    corner = img.getpixel((x0 + 4, y0 + 4))
    assert max(corner) <= 18, corner


def test_preview_builtin_planar_replace_track_and_auto(tmp_path):
    clip = _make_clip(tmp_path, n=60, fps=30.0)
    green_clip, green_quads = _make_green_clip(tmp_path, n=12, fps=10.0)
    Image.new("RGB", (48, 48), (230, 20, 20)).save(tmp_path / "poster.png")
    _write_json(
        tmp_path / "track.json",
        {
            "quads": {
                str(i): [[0, 0], [160, 0], [160, 90], [0, 90]] for i in range(60)
            }
        },
    )
    plan = {
        "segments": [
            {
                "video": str(clip),
                "start_t": 0.0,
                "end_t": 2.0,
                "reason": "轨道替换",
                "effects": [
                    {
                        "type": "planar_replace",
                        "start_t": 0.0,
                        "params": {
                            "image": "poster.png",
                            "track": "track.json",
                            "feather": 0,
                            "padding": 0,
                            "fit": "stretch",
                        },
                    }
                ],
            },
            {
                "video": str(green_clip),
                "start_t": 0.0,
                "end_t": 1.2,
                "reason": "自动色键替换",
                "effects": [
                    {
                        "type": "planar_replace",
                        "start_t": 0.0,
                        "params": {"image": "poster.png", "feather": 0, "padding": 0},
                    }
                ],
            },
        ]
    }
    plan_path = _write_json(tmp_path / "plan.json", plan)

    # 轨道 JSON 模式：整帧四边形 → 拼图格中心为海报红
    sheet1 = tmp_path / "p1.jpg"
    data1 = _single_json(
        _invoke(["preview", plan_path, "--segment", "1", "--frames", "10", "--sheet", sheet1, "--json"])
    )
    assert data1["ok"] is True and data1["effects"][0]["type"] == "planar_replace"
    img1, (x0, y0, cw, ch) = _cell_center(sheet1, 0, 1)
    _assert_rgb_close(img1.getpixel((x0 + cw // 2, y0 + ch // 2)), (230, 20, 20))

    # 自动色键模式：当前帧单帧检测绿色板 → 板中心变红，外部保持灰底
    sheet2 = tmp_path / "p2.jpg"
    src_frame = 5
    data2 = _single_json(
        _invoke(
            ["preview", plan_path, "--segment", "2", "--frames", str(src_frame), "--sheet", sheet2, "--json"]
        )
    )
    assert data2["ok"] is True and data2["frames"][0]["src_frame"] == src_frame
    quad = green_quads[src_frame]
    cx = sum(p[0] for p in quad) / 4.0
    cy = sum(p[1] for p in quad) / 4.0
    img2, (x0, y0, cw, ch) = _cell_center(sheet2, 0, 1)
    scale = cw / 160.0
    board_px = img2.getpixel((x0 + round(cx * scale), y0 + round(cy * scale)))
    _assert_rgb_close(board_px, (230, 20, 20), tol=18)
    corner_px = img2.getpixel((x0 + 4, y0 + 4))
    _assert_rgb_close(corner_px, (90, 95, 100), tol=16)


# ---------------------------------------------------------------------------
# 默认采样 / --count / --frames
# ---------------------------------------------------------------------------


def test_preview_default_sampling_and_count(tmp_path):
    clip = _make_clip(tmp_path, n=60, fps=30.0)
    base_effect = {
        "type": "mask_focus",
        "start_t": 0.0,
        "params": {"shape": "circle", "width": 0.4, "outside_opacity": 0.1},
    }
    plan = {
        "video": str(clip),
        "segments": [
            {"start_t": 0.0, "end_t": 2.0, "reason": "长段", "effects": [base_effect]},
            {"start_t": 0.0, "end_t": 0.2, "reason": "短段", "effects": [base_effect]},
        ],
    }
    plan_path = _write_json(tmp_path / "plan.json", plan)
    sheet = tmp_path / "s.jpg"

    data = _single_json(
        _invoke(["preview", plan_path, "--segment", "1", "--count", "4", "--sheet", sheet, "--json"])
    )
    assert [f["src_frame"] for f in data["frames"]] == [0, 20, 39, 59]
    assert [f["sheet_cell"] for f in data["frames"]] == [1, 2, 3, 4]
    assert [f["src_t"] for f in data["frames"]] == [
        0.0,
        round(20 / 30.0, 3),
        round(39 / 30.0, 3),
        round(59 / 30.0, 3),
    ]
    img = Image.open(sheet)
    cell_h = max(2, round(360 * 90 / 160))
    assert img.size == (6 + 2 * (360 + 6), 6 + 2 * (cell_h + 24 + 6))

    one = _single_json(
        _invoke(
            ["preview", plan_path, "--segment", "1", "--count", "1", "--sheet", tmp_path / "one.jpg", "--json"]
        )
    )
    assert [f["src_frame"] for f in one["frames"]] == [0]

    # --count 超过段内帧数：全部帧
    allf = _single_json(
        _invoke(
            ["preview", plan_path, "--segment", "2", "--count", "100", "--sheet", tmp_path / "all.jpg", "--json"]
        )
    )
    assert [f["src_frame"] for f in allf["frames"]] == [0, 1, 2, 3, 4, 5]

    # 给了 --frames 时忽略 --count
    explicit = _single_json(
        _invoke(
            [
                "preview",
                plan_path,
                "--segment",
                "1",
                "--frames",
                "7,9",
                "--count",
                "4",
                "--sheet",
                tmp_path / "exp.jpg",
                "--json",
            ]
        )
    )
    assert [f["src_frame"] for f in explicit["frames"]] == [7, 9]


# ---------------------------------------------------------------------------
# 错误（结构化中文 JSON）
# ---------------------------------------------------------------------------


def test_preview_errors_structured_chinese(tmp_path):
    clip = _make_clip(tmp_path, n=60, fps=30.0)
    plan = {
        "video": str(clip),
        "segments": [
            {"start_t": 0.0, "end_t": 2.0, "reason": "无特效"},
            {
                "start_t": 0.0,
                "end_t": 2.0,
                "reason": "正常蒙版",
                "effects": [
                    {"type": "mask_focus", "start_t": 0.0, "params": {"shape": "circle"}}
                ],
            },
            {
                "start_t": 0.0,
                "end_t": 2.0,
                "reason": "缺图片",
                "effects": [
                    {
                        "type": "planar_replace",
                        "start_t": 0.0,
                        "params": {"image": "missing.png"},
                    }
                ],
            },
            {
                "start_t": 0.0,
                "end_t": 2.0,
                "reason": "超出可渲染范围",
                "effects": [
                    {"type": "mask_focus", "start_t": 3.0, "params": {"shape": "circle"}}
                ],
            },
        ],
    }
    plan_path = _write_json(tmp_path / "plan.json", plan)

    def run_json(*args: object, exit_code: int = 1) -> dict:
        res = _invoke(["preview", plan_path, *args, "--json"])
        assert res.exit_code == exit_code, res.output
        return _err_from(res)

    e = run_json("--segment", "0", exit_code=2)
    assert e["code"] == "PREVIEW_BAD_SEGMENT" and "段号从 1 开始" in e["message"]
    assert "1..4" in e["hint"]
    e = run_json("--segment", "99", exit_code=2)
    assert e["code"] == "PREVIEW_BAD_SEGMENT" and "99" in e["message"]

    e = run_json("--segment", "1")
    assert e["code"] == "PREVIEW_NO_EFFECTS" and "effects" in e["message"]

    e = run_json("--segment", "2", "--frames", "abc", exit_code=2)
    assert e["code"] == "PREVIEW_BAD_FRAMES" and "不是整数" in e["message"]
    e = run_json("--segment", "2", "--frames", "999", exit_code=2)
    assert e["code"] == "PREVIEW_BAD_FRAMES" and "源帧范围" in e["message"]
    assert "0..59" in e["message"]
    e = run_json("--segment", "2", "--frames", "", exit_code=2)
    assert e["code"] == "PREVIEW_BAD_FRAMES"
    e = run_json("--segment", "2", "--count", "0", exit_code=2)
    assert e["code"] == "PREVIEW_BAD_FRAMES" and "--count" in e["message"]

    e = run_json("--segment", "3", "--frames", "0")
    assert e["code"] == "PREVIEW_FX_FAILED"
    assert "planar_replace 图片不存在" in e["message"]

    e = run_json("--segment", "4", "--frames", "0")
    assert e["code"] == "PREVIEW_FX_FAILED" and "超出段可渲染帧范围" in e["message"]

    # 拼图失败：目标是目录 / 不支持的后缀
    e = run_json("--segment", "2", "--frames", "0", "--sheet", str(tmp_path))
    assert e["code"] == "PREVIEW_SHEET_FAILED"
    e = run_json("--segment", "2", "--frames", "0", "--sheet", str(tmp_path / "bad.bmp"))
    assert e["code"] == "PREVIEW_SHEET_FAILED" and "后缀" in e["message"]

    # 计划文件缺失 / 非法 JSON / effects 无效 / 源视频缺失
    res = _invoke(["preview", tmp_path / "no_such.json", "--segment", "1", "--json"])
    assert res.exit_code == 1
    assert _err_from(res)["code"] == "PREVIEW_PLAN_NOT_FOUND"

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{oops", encoding="utf-8")
    res = _invoke(["preview", bad_json, "--segment", "1", "--json"])
    assert res.exit_code == 1
    assert _err_from(res)["code"] == "PREVIEW_PLAN_INVALID"

    bad_effect = _write_json(
        tmp_path / "bad_effect.json",
        {"video": str(clip), "segments": [{"start_t": 0, "end_t": 1, "reason": "x", "effects": [{"type": "planar_replace", "start_t": 0, "params": {}}]}]},
    )
    res = _invoke(["preview", bad_effect, "--segment", "1", "--json"])
    assert res.exit_code == 1
    e = _err_from(res)
    assert e["code"] == "PREVIEW_PLAN_INVALID" and "image" in e["message"]

    no_video = _write_json(
        tmp_path / "no_video.json",
        {
            "video": str(tmp_path / "missing_source.mp4"),
            "segments": [
                {
                    "start_t": 0,
                    "end_t": 1,
                    "reason": "x",
                    "effects": [
                        {"type": "mask_focus", "start_t": 0, "params": {"shape": "circle"}}
                    ],
                }
            ],
        },
    )
    res = _invoke(["preview", no_video, "--segment", "1", "--json"])
    assert res.exit_code == 2
    e = _err_from(res)
    assert e["code"] == "PREVIEW_NO_VIDEO" and "找不到源视频" in e["message"]

    # 非 --json：中文错误写到 stderr/output
    res = _invoke(["preview", tmp_path / "no_such.json", "--segment", "1"])
    assert res.exit_code == 1
    combined = res.output + getattr(res, "stderr", "")
    assert "preview 失败" in combined


# ---------------------------------------------------------------------------
# 不写视频 / --fields / 文本输出 / 默认拼图路径
# ---------------------------------------------------------------------------


def _snapshot_files(root: Path) -> set[Path]:
    return {p for p in root.rglob("*") if p.is_file()}


def test_preview_never_writes_video_fields_text_and_default_sheet(tmp_path):
    clip = _make_clip(tmp_path, n=60, fps=30.0)
    plan = {
        "video": str(clip),
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 2.0,
                "reason": "预览",
                "effects": [
                    {
                        "type": "mask_focus",
                        "start_t": 0.0,
                        "params": {"shape": "circle", "width": 0.5, "outside_opacity": 0.2},
                    }
                ],
            }
        ],
    }
    plan_path = _write_json(tmp_path / "plan_default.json", plan)
    before = _snapshot_files(tmp_path)

    sheet = tmp_path / "sheets" / "out" / "pre.jpg"
    res = _invoke(
        [
            "preview",
            plan_path,
            "--segment",
            "1",
            "--frames",
            "0,30",
            "--sheet",
            sheet,
            "--json",
            "--fields",
            "segment,sheet,frames.src_frame",
        ]
    )
    proj = _single_json(res)
    assert proj == {
        "schema_version": 1,
        "ok": True,
        "segment": 1,
        "sheet": str(sheet.resolve()),
        "frames": [{"src_frame": 0}, {"src_frame": 30}],
    }
    assert sheet.is_file()
    after = _snapshot_files(tmp_path)
    added = after - before
    assert added == {sheet}
    assert not any(p.suffix.lower() in VIDEO_SUFFIXES for p in added)

    # 文本输出（非 --json）
    txt_sheet = tmp_path / "txt.jpg"
    res2 = _invoke(
        ["preview", plan_path, "--segment", "1", "--frames", "0", "--sheet", txt_sheet]
    )
    assert res2.exit_code == 0, res2.output
    assert "预览" in res2.output and "段 1" in res2.output and "拼图" in res2.output
    assert str(txt_sheet.resolve()) in res2.output
    assert "mask_focus" in res2.output

    # 不传 --sheet：默认写在计划目录 <plan>_seg<N>_preview.jpg，并在 JSON 返回
    res3 = _invoke(["preview", plan_path, "--segment", "1", "--frames", "0", "--json"])
    data3 = _single_json(res3)
    default_sheet = (plan_path.resolve().parent / "plan_default_seg1_preview.jpg").resolve()
    assert Path(data3["sheet"]) == default_sheet
    assert default_sheet.is_file()
    extra = _snapshot_files(tmp_path) - after - {txt_sheet}
    assert extra == {default_sheet}
    assert not any(p.suffix.lower() in VIDEO_SUFFIXES for p in extra)


# ---------------------------------------------------------------------------
# -w 工作区视频 id
# ---------------------------------------------------------------------------


def test_preview_workspace_video_id_resolution(tmp_path):
    clip = _make_clip(tmp_path, n=30, fps=10.0)
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, clip, fps=1.0, embedder_name="hash")
    plan = {
        "video": vid,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 2.0,
                "reason": "工作区索引视频",
                "effects": [
                    {
                        "type": "mask_focus",
                        "start_t": 0.0,
                        "params": {"shape": "circle", "width": 0.5, "outside_opacity": 0.1},
                    }
                ],
            }
        ],
    }
    plan_path = _write_json(tmp_path / "plan.json", plan)
    sheet = tmp_path / "ws_preview.jpg"
    res = _invoke(
        [
            "preview",
            plan_path,
            "--segment",
            "1",
            "--frames",
            "0,10",
            "-w",
            ws.root,
            "--sheet",
            sheet,
            "--json",
        ]
    )
    data = _single_json(res)
    assert data["ok"] is True
    assert [f["src_frame"] for f in data["frames"]] == [0, 10]
    assert sheet.is_file()


# ---------------------------------------------------------------------------
# 多源计划：画布/帧率取计划主源（与 render_plan 一致）
# ---------------------------------------------------------------------------


def test_preview_mixed_sources_use_primary_canvas_and_fps(tmp_path):
    _ffmpeg_or_skip()
    primary = _make_clip(tmp_path, name="primary.mp4", n=60, fps=30.0)  # 160x90@30
    w2, h2, n2, fps2 = 90, 160, 48, 24.0
    sec_frames = []
    for i in range(n2):
        arr = np.empty((h2, w2, 3), dtype=np.uint8)
        arr[:] = (min(255, i * 5), 100, 50)
        sec_frames.append(arr)
    secondary = _encode_frames(tmp_path / "portrait.mp4", sec_frames, fps2)
    (tmp_path / "fx_marker.py").write_text(_PLUGIN, encoding="utf-8")
    plan = {
        "video": str(primary),
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 2.0,
                "reason": "主源段（决定全局画布/帧率）",
                "effects": [
                    {"type": "mask_focus", "start_t": 0.0, "params": {"shape": "circle"}}
                ],
            },
            {
                "video": str(secondary),
                "start_t": 0.0,
                "end_t": 2.0,
                "reason": "竖屏源段",
                "effects": [
                    {
                        "type": "custom",
                        "start_t": 0.0,
                        "params": {"module": "fx_marker.py", "callable": "mark", "k": 2},
                    }
                ],
            },
        ],
    }
    plan_path = _write_json(tmp_path / "plan.json", plan)
    sheet = tmp_path / "mixed.jpg"
    data = _single_json(
        _invoke(
            [
                "preview",
                plan_path,
                "--segment",
                "2",
                "--frames",
                "12,30",
                "--sheet",
                sheet,
                "--json",
            ]
        )
    )
    assert data["ok"] is True
    # 源帧号/源时间按所选段（24fps）换算
    assert data["frames"] == [
        {"src_frame": 12, "src_t": 0.5, "sheet_cell": 1},
        {"src_frame": 30, "src_t": 1.25, "sheet_cell": 2},
    ]
    calls = [
        json.loads(line)
        for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(calls) == 2
    # ctx 的画布/fps/frame_count 跟主源（160x90@30fps）走，而不是竖屏段（90x160@24fps）
    for rec, exp_local in ((calls[0], 15), (calls[1], 38)):
        assert rec["fps"] == pytest.approx(30.0)
        assert (rec["width"], rec["height"]) == (160, 90)
        assert rec["shape"] == [90, 160, 3]  # 帧已缩放/补边到主源画布
        assert rec["frame_count"] == 60
        assert rec["duration"] == pytest.approx(2.0)
        assert rec["frame_index"] == exp_local
        assert rec["effect_frame_index"] == exp_local
        assert rec["t"] == pytest.approx((exp_local + 0.5) / 30.0)
        assert rec["u"] == pytest.approx((exp_local + 0.5) / 60.0)
        assert rec["segment_index"] == 2
    # 解到的确实是源帧 12 / 30（R 通道 = i*5，竖屏缩放到 160x90 后仅内容区有值）
    content_frac = (w2 * (90.0 / h2)) / 160.0  # 90x160 缩到 90 高 ≈ 50.6x90，占 160x90 画布的比例
    assert calls[0]["mean_r"] == pytest.approx(60 * content_frac, abs=7)
    assert calls[1]["mean_r"] == pytest.approx(150 * content_frac, abs=8)
    # 拼图布局按主源 160x90 画布（2 格一行）
    img = Image.open(sheet)
    cell_h = max(2, round(360 * 90 / 160))
    assert img.size == (6 + 2 * (360 + 6), 6 + cell_h + 24 + 6)


def test_preview_errors_when_primary_source_missing(tmp_path):
    _ffmpeg_or_skip()
    clip = _make_clip(tmp_path, n=30, fps=10.0)
    # 第一段（主源）指向不存在的文件；所选段本身有效 → 仍应报主源错误
    plan = {
        "segments": [
            {
                "video": str(tmp_path / "missing_primary.mp4"),
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "坏主源",
                "effects": [
                    {"type": "mask_focus", "start_t": 0.0, "params": {"shape": "circle"}}
                ],
            },
            {
                "video": str(clip),
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "好段",
                "effects": [
                    {"type": "mask_focus", "start_t": 0.0, "params": {"shape": "circle"}}
                ],
            },
        ]
    }
    plan_path = _write_json(tmp_path / "plan.json", plan)
    res = _invoke(
        ["preview", plan_path, "--segment", "2", "--frames", "0", "--sheet", tmp_path / "x.jpg", "--json"]
    )
    assert res.exit_code == 2, res.output
    err = _err_from(res)
    assert err["code"] == "PREVIEW_NO_VIDEO" and "主源视频" in err["message"]


# ---------------------------------------------------------------------------
# 自动色键：预览与渲染同源预扫（插值 + 平滑）
# ---------------------------------------------------------------------------


def test_preview_auto_track_uses_render_prescan(tmp_path):
    _ffmpeg_or_skip()
    from cutlens import fxrender, planar
    from cutlens.effects import normalize_effect_spec, resolve_segment_hook

    w, h, fps, n = 160, 90, 10.0, 12
    frames: list[np.ndarray] = []
    quads: list[list[tuple[float, float]]] = []
    for i in range(n):
        im = Image.new("RGB", (w, h), (90, 95, 100))
        dr = ImageDraw.Draw(im)
        x0 = 12 + i * 9
        y0 = 18.0
        qw, qh = 46.0, 38.0
        tilt = i * 0.8
        quad = [
            (x0 + tilt * 0.4, y0),
            (x0 + qw + tilt, y0 + tilt),
            (x0 + qw, y0 + qh),
            (x0, y0 + qh),
        ]
        if i != 5:  # 第 5 帧被遮挡成全灰：单帧检测失败，只有预扫插值才能补出四边形
            dr.polygon(quad, fill=(0, 200, 0))
        frames.append(np.asarray(im))
        quads.append(quad)
    clip = _encode_frames(tmp_path / "occluded.mp4", frames, fps)
    Image.new("RGB", (48, 48), (230, 20, 20)).save(tmp_path / "poster.png")
    params = {
        "image": "poster.png",
        "feather": 0,
        "padding": 0,
        "smooth_window": 3,
    }
    plan = {
        "video": str(clip),
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.2,
                "reason": "自动色键预扫",
                "effects": [
                    {"type": "planar_replace", "start_t": 0.0, "params": params}
                ],
            }
        ],
    }
    plan_path = _write_json(tmp_path / "plan.json", plan)
    sheet = tmp_path / "prescan.png"
    data = _single_json(
        _invoke(
            [
                "preview",
                plan_path,
                "--segment",
                "1",
                "--frames",
                "3,5",
                "--sheet",
                sheet,
                "--json",
            ]
        )
    )
    assert data["ok"] is True
    # 期望四边形来自与渲染同源的 prepare_track_quads（同参数同范围）
    spec = normalize_effect_spec({"type": "planar_replace", "params": params}, kind="segment")
    prepared = planar.prepare_track_quads(
        spec,
        source=clip,
        start_t=0.0,
        count=12,
        li_start=0,
        canvas=(w, h),
        fps=fps,
        what="t",
    )
    assert set(prepared) == set(range(12))
    quad5 = prepared[5]
    assert quad5 is not None  # 第 5 帧缺失检测被邻居插值补上
    cx = sum(p[0] for p in quad5) / 4.0
    cy = sum(p[1] for p in quad5) / 4.0
    img, (x0, y0, cw, ch) = _cell_center(sheet, 1, 2)
    px = img.getpixel((x0 + round(cx * cw / w), y0 + round(cy * ch / h)))
    _assert_rgb_close(px, (230, 20, 20), tol=12)
    # 源帧 5 在该点原本是灰底（若按单帧检测透传则不会是海报红）
    assert frames[5][min(h - 1, round(cy)), min(w - 1, round(cx)), 0] == 90

    # 正式渲染同源：fxrender 输出第 5 帧该点同样为海报红
    eff = {
        "effect": spec,
        "index": 0,
        "start_frame": 0,
        "end_frame": 12,
        "hook": resolve_segment_hook(spec, tmp_path, what="段 1 effects[1]"),
    }
    out_path = tmp_path / "rendered.mp4"
    fxrender.render_fx_segment(
        out_path,
        source=clip,
        src_start=0.0,
        frames=12,
        has_audio=False,
        canvas=(w, h),
        fps=fps,
        effects=[eff],
        plan_dir=tmp_path,
        segment_index=1,
    )
    with fxrender.RawFrameReader(out_path, 0.5, 1, (w, h), fps) as rd:
        rendered5 = rd.read_frame()
    rpx = rendered5[min(h - 1, round(cy)), min(w - 1, round(cx))]
    _assert_rgb_close((int(rpx[0]), int(rpx[1]), int(rpx[2])), (230, 20, 20), tol=18)
    assert abs(int(px[0]) - int(rpx[0])) <= 15


# ---------------------------------------------------------------------------
# 扁平 quad 写法 / 真实绿板默认色键 / 噪点帧插值
# ---------------------------------------------------------------------------


def test_preview_planar_replace_flat_quad_track(tmp_path):
    clip = _make_clip(tmp_path, n=20, fps=10.0)
    Image.new("RGB", (48, 48), (230, 20, 20)).save(tmp_path / "poster.png")
    _write_json(
        tmp_path / "flat_track.json",
        {
            "fps": 10,
            "width": 160,
            "height": 90,
            "note": "flat quad track",
            "quads": {
                str(i): [0, 0, 160, 0, 160, 90, 0, 90] for i in range(20)
            },
        },
    )
    plan = {
        "video": str(clip),
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 2.0,
                "reason": "扁平 quad track",
                "effects": [
                    {
                        "type": "planar_replace",
                        "start_t": 0.0,
                        "params": {
                            "image": "poster.png",
                            "track": "flat_track.json",
                            "feather": 0,
                            "padding": 0,
                            "fit": "stretch",
                        },
                    }
                ],
            }
        ],
    }
    plan_path = _write_json(tmp_path / "plan.json", plan)
    sheet = tmp_path / "flat.jpg"
    data = _single_json(
        _invoke(
            ["preview", plan_path, "--segment", "1", "--frames", "10", "--sheet", sheet, "--json"]
        )
    )
    assert data["ok"] is True and data["effects"][0]["type"] == "planar_replace"
    img, (x0, y0, cw, ch) = _cell_center(sheet, 0, 1)
    _assert_rgb_close(img.getpixel((x0 + cw // 2, y0 + ch // 2)), (230, 20, 20))


def test_preview_auto_track_real_board_green_and_tiny_noise(tmp_path):
    _ffmpeg_or_skip()
    w, h, fps, n = 160, 90, 10.0, 12
    frames: list[np.ndarray] = []
    quads: list[list[tuple[float, float]]] = []
    for i in range(n):
        im = Image.new("RGB", (w, h), (120, 118, 112))
        dr = ImageDraw.Draw(im)
        x0 = 20.0 + i * 4
        quad = [(x0 + 2, 18.0), (x0 + 52, 22.0), (x0 + 48, 68.0), (x0, 62.0)]
        if i != 5:  # 第 5 帧仅 3×3 噪点：默认 min_area_fraction 应视为缺失并插值补齐
            dr.polygon(quad, fill=(107, 129, 85))  # #6b8155 真实绿板色
        else:
            dr.rectangle([10, 10, 12, 12], fill=(107, 129, 85))
        frames.append(np.asarray(im))
        quads.append(quad)
    clip = _encode_frames(tmp_path / "board.mp4", frames, fps)
    Image.new("RGB", (48, 48), (230, 20, 20)).save(tmp_path / "poster.png")
    plan = {
        "video": str(clip),
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.2,
                "reason": "真实绿板默认色键",
                "effects": [
                    {
                        "type": "planar_replace",
                        "start_t": 0.0,
                        "params": {
                            "image": "poster.png",
                            "feather": 0,
                            "padding": 0,
                            "fit": "stretch",
                        },
                    }
                ],
            }
        ],
    }
    plan_path = _write_json(tmp_path / "plan_board.json", plan)
    sheet = tmp_path / "board.jpg"
    data = _single_json(
        _invoke(
            [
                "preview",
                plan_path,
                "--segment",
                "1",
                "--frames",
                "3,5",
                "--sheet",
                sheet,
                "--json",
            ]
        )
    )
    assert data["ok"] is True
    for cell_idx, src_frame in ((0, 3), (1, 5)):
        quad = quads[src_frame]
        cx = sum(p[0] for p in quad) / 4.0
        cy = sum(p[1] for p in quad) / 4.0
        img, (x0, y0, cw, ch) = _cell_center(sheet, cell_idx, 2)
        px = img.getpixel((x0 + round(cx * cw / w), y0 + round(cy * ch / h)))
        _assert_rgb_close(px, (230, 20, 20), tol=18)
    # 噪点本身不会被当作目标：第 5 帧左上噪点位置仍是源帧噪点（不是海报红）
    img5, (x50, y50, cw5, ch5) = _cell_center(sheet, 1, 2)
    noise_px = img5.getpixel((x50 + round(11 * cw5 / w), y50 + round(11 * ch5 / h)))
    assert not (noise_px[0] > 170 and noise_px[1] < 100 and noise_px[2] < 100), noise_px
    # 预扫结果第 5 帧来自邻居插值：整块板尺寸，而不是 3×3 噪点小方块
    from cutlens import planar
    from cutlens.effects import normalize_effect_spec

    spec = normalize_effect_spec(
        {
            "type": "planar_replace",
            "params": {"image": "poster.png", "feather": 0, "padding": 0, "fit": "stretch"},
        },
        kind="segment",
    )
    prepared = planar.prepare_track_quads(
        spec,
        source=clip,
        start_t=0.0,
        count=n,
        li_start=0,
        canvas=(w, h),
        fps=fps,
        what="t",
    )
    assert set(prepared) == set(range(n))
    q5 = prepared[5]
    assert q5 is not None
    q5_arr = np.asarray(q5, dtype=np.float64)
    exp5 = np.asarray(quads[5], dtype=np.float64)
    assert float(np.linalg.norm(q5_arr.mean(axis=0) - exp5.mean(axis=0))) <= 8.0
    assert float(q5_arr[:, 0].max() - q5_arr[:, 0].min()) > 35
    assert float(q5_arr[:, 1].max() - q5_arr[:, 1].min()) > 30
