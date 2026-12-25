"""批次 4 根因回归：抽帧时间码对齐真实像素（fps round=up + 旧库半周期迁移）。"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cutlens.analyze import analyze_video
from cutlens.index import FrameIndex
from cutlens.workspace import Workspace


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-500:]


@pytest.fixture()
def half_second_colors(tmp_path) -> Path:
    """每 0.5s 换色（红/绿/蓝/白循环 4s @24fps）：t=0 红、t=1 蓝、t=2 红、t=3 蓝。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    colors = ["red", "green", "blue", "white"] * 2
    inputs: list[str] = []
    for c in colors:
        inputs += ["-f", "lavfi", "-i", f"color=c={c}:s=320x180:d=0.5:r=24"]
    fc = "".join(f"[{i}:v]" for i in range(len(colors))) + f"concat=n={len(colors)}:v=1:a=0[v]"
    out = tmp_path / "colors_half.mp4"
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            *inputs,
            "-filter_complex",
            fc,
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ]
    )
    return out


def _mean_rgb(path: Path) -> tuple[float, float, float]:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    return (float(arr[..., 0].mean()), float(arr[..., 1].mean()), float(arr[..., 2].mean()))


def test_extract_frames_timestamp_matches_pixel(tmp_path, half_second_colors):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, half_second_colors, fps=1.0, embedder_name="hash")
    frames = FrameIndex(ws).frames(vid)
    assert [f.t for f in frames[:4]] == [0.0, 1.0, 2.0, 3.0]
    r0, g0, b0 = _mean_rgb(frames[0].path)
    assert r0 > g0 + 60 and r0 > b0 + 60, f"t=0 应为红色：{(r0, g0, b0)}"
    r1, g1, b1 = _mean_rgb(frames[1].path)
    assert b1 > r1 + 60 and b1 > g1 + 60, f"t=1 应为蓝色：{(r1, g1, b1)}"
    r2, g2, b2 = _mean_rgb(frames[2].path)
    assert r2 > g2 + 60 and r2 > b2 + 60, f"t=2 应为红色：{(r2, g2, b2)}"


def test_legacy_workspace_gets_half_period_offset_and_new_analyze_resets(
    tmp_path, half_second_colors
):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, half_second_colors, fps=1.0, embedder_name="hash")
    # 新分析在 meta 打标：t=0,1,2,3 原样
    assert FrameIndex(ws).frames(vid)[0].t == 0.0
    conn = ws.connect()
    try:
        conn.execute(
            "DELETE FROM meta WHERE key = ?", (f"frames_time_basis:{vid}",)
        )
        conn.commit()
    finally:
        conn.close()
    legacy = FrameIndex(ws).frames(vid)
    assert legacy[0].t == pytest.approx(0.5)
    assert legacy[1].t == pytest.approx(1.5)
    # 重新 analyze 后恢复准确时间码 + meta 打标
    analyze_video(ws, half_second_colors, fps=1.0, embedder_name="hash")
    fixed = FrameIndex(ws).frames(vid)
    assert fixed[0].t == 0.0 and fixed[1].t == 1.0

def test_legacy_shots_anchor_zero_but_rep_frame_keeps_real_time(tmp_path, half_second_colors):
    from cutlens.shots import build_shot_table

    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, half_second_colors, fps=1.0, embedder_name="hash")
    conn = ws.connect()
    try:
        conn.execute("DELETE FROM meta WHERE key = ?", (f"frames_time_basis:{vid}",))
        conn.commit()
    finally:
        conn.close()
    table = build_shot_table(ws, vid)
    assert table["chapters"][0]["start_t"] == 0.0
    assert table["shots"][0]["start_t"] == 0.0
    assert table["shots"][0]["rep_frame_t"] == pytest.approx(0.5)
