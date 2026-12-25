"""批次 4：渲染帧间隙修复 + flow-check 配方可读性。"""

from __future__ import annotations

import json
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.flowcheck import flow_check, format_flow_report
from cutlens.render import render_plan
from cutlens.video import probe_video, require_ffmpeg
from cutlens.workspace import Workspace

runner = CliRunner()


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-600:]


def _invoke(args):
    return runner.invoke(app, [str(a) for a in args])


def _make_24fps_source(tmp_path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path / "src24.mp4"
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=teal:s=320x180:d=4.5:r=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4.5:sample_rate=44100",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-shortest",
            str(out),
        ]
    )
    return out


def _video_pts(path: Path) -> list[float]:
    _, ffprobe = require_ffmpeg()
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pts_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    pts: list[float] = []
    for line in proc.stdout.splitlines():
        raw = line.strip().rstrip(",")
        if raw:
            pts.append(float(raw))
    return pts


def test_render_has_no_frame_gap_at_seams(tmp_path):
    src = _make_24fps_source(tmp_path)
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    # 24fps 源：两段接缝在 1.68s（旧实现每刀会因输入 -to/视频流偏短出现 >60ms 帧间隙）
    plan = {
        "video": vid,
        "segments": [
            {"start_t": 0.0, "end_t": 1.68, "reason": "前段"},
            {"start_t": 1.68, "end_t": 4.2, "reason": "后段"},
        ],
    }
    out = tmp_path / "fixed.mp4"
    render_plan(ws, plan, out, out_fps=24.0)

    info = probe_video(out)
    assert abs(info.duration - 4.2) < 0.15, f"成片时长应≈4.2s：{info.duration}"
    pts = _video_pts(out)
    assert len(pts) >= 98, f"24fps×4.2s 应约 101 帧，实际 {len(pts)}"
    assert pts[0] <= 0.06, f"首帧 PTS 应归零：{pts[0]}"
    deltas = [b - a for a, b in pairwise(pts)]
    max_delta = max(deltas)
    gaps = [
        (round(pts[i], 3), round(d, 3))
        for i, d in enumerate(deltas)
        if d > 0.075
    ]
    assert not gaps, f"接缝不应有帧间隙（>75ms）：{gaps}，max={max_delta:.4f}"
    assert max_delta <= 0.075


def test_flow_check_recipe_fields_and_hint(tmp_path):
    rendered = tmp_path / "missing_render.mp4"
    plan = {
        "segments": [
            {"start_t": 0.0, "end_t": 7.0, "reason": "长对白"},
            {"start_t": 7.0, "end_t": 9.0, "reason": "收尾"},
        ]
    }
    report = flow_check(rendered, plan=plan, recipe_name="high-energy")
    assert report["recipe"] == "high-energy"
    assert report["recipe_title"] == "高燃卡点"
    assert any(
        f["rule"] == "A2" and "拖沓" in f["message"] for f in report["findings"]
    )
    assert report["recipe_hint"] and "--recipe warm-story" in report["recipe_hint"]
    text = format_flow_report(report)
    assert "评分配方：高燃卡点（high-energy）" in text
    assert "--recipe warm-story" in text

    warm = flow_check(rendered, plan=plan, recipe_name="warm-story")
    assert warm["recipe"] == "warm-story" and warm["recipe_title"] == "温情叙事"
    assert not any(f["rule"] == "A2" for f in warm["findings"])
    assert warm["recipe_hint"] is None
    assert "评分配方：温情叙事（warm-story）" in format_flow_report(warm)
    assert "--recipe warm-story" not in format_flow_report(warm)


def test_flow_check_cli_json_and_text_hint(tmp_path):
    ws = tmp_path / "ws"
    plan_file = tmp_path / "plan_long.json"
    plan_file.write_text(
        json.dumps(
            {
                "segments": [
                    {"start_t": 0.0, "end_t": 7.0, "reason": "长对白"},
                    {"start_t": 7.0, "end_t": 9.0, "reason": "收尾"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out = tmp_path / "fake.mp4"
    res = _invoke(
        ["flow-check", out, "--plan", plan_file, "-w", ws, "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["recipe"] == "high-energy"
    assert data["recipe_title"] == "高燃卡点"
    assert "--recipe warm-story" in data["recipe_hint"]
    text = _invoke(["flow-check", out, "--plan", plan_file, "-w", ws])
    assert text.exit_code == 0, text.output
    assert "评分配方：高燃卡点（high-energy）" in text.stdout
    assert "--recipe warm-story" in text.stdout
