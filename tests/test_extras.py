"""beats / sheet / taste / budget / flow 的回归测试。"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from cutlens.analyze import analyze_video
from cutlens.beats import compute_beats, format_beats_md, snap_time
from cutlens.budget import format_bill, workspace_bill
from cutlens.sheet import make_sheet
from cutlens.taste import (
    list_cases,
    record_verdict,
    save_case,
    score_plan,
    taste_profile,
)
from cutlens.workspace import Workspace


@pytest.fixture()
def talk_video(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path / "tone.mp4"
    # 红 2s + 蓝 2s，配 2Hz 脉冲音（可测节拍）
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=320x240:d=2:r=10",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=2:r=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=2:duration=4",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-shortest",
            str(out),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return out


def test_beats_and_snap(tmp_path, talk_video):
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, talk_video, fps=1.0, embedder_name="hash")
    table = compute_beats(ws, video_id)
    assert table["duration"] > 3.5
    assert "beats_t" in table and "silences" in table
    md = format_beats_md(table)
    assert "节拍点" in md
    assert snap_time(2.0, [1.0, 2.04, 3.0]) == 2.04
    assert snap_time(2.5, [1.0, 3.0]) == 2.5  # 超出 ±0.08 不吸附


def test_sheet_collage(tmp_path, talk_video):
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, talk_video, fps=1.0, embedder_name="hash")
    out = make_sheet(ws, video_id, cells=4)
    assert out.is_file() and out.stat().st_size > 1000


def test_taste_cases_verdicts_score(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    plan = {
        "intent": "x",
        "segments": [
            {"video": "a", "start_t": 0, "end_t": 2, "reason": "钩子"},
            {"video": "a", "start_t": 2, "end_t": 4, "reason": "推进"},
        ],
    }
    cid = save_case(ws, "demo", plan, "为什么：节奏对", recipe="high-energy")
    assert cid.startswith("case-")
    assert len(list_cases(ws)) == 1

    record_verdict(ws, "结尾用什么", "渐隐黑", "情绪落点")
    profile = taste_profile(ws)
    assert "渐隐黑" in profile

    from cutlens.recipes import get_recipe

    s = score_plan(plan, get_recipe("high-energy"))
    assert 0 < s["score"] <= 100


def test_motion_layer(tmp_path, talk_video):
    """动量层：镜头表带动量字段/接缝分；离散字段、界面用「动量」。"""
    import numpy as np

    from cutlens.motion import envelope_from_vectors
    from cutlens.shots import build_shot_table, format_shot_table_md

    v = np.eye(4, 4, dtype=np.float32)
    env = envelope_from_vectors(v)
    assert env.shape == (4,)
    assert env[1] == pytest.approx(1.0, abs=1e-5)  # 正交 → 动量满格

    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, talk_video, fps=1.0, embedder_name="hash")
    table = build_shot_table(ws, video_id)
    s = table["shots"][0]
    assert set(s["motion"]) >= {"rms", "max", "trend", "zeros_t", "peaks_t"}
    assert s["motion"]["trend"] in ("↑", "→", "↓")
    assert "splice" in s
    md = format_shot_table_md(table)
    assert "动量" in md
    assert "函数" not in md and "向量" not in md


def test_budget_and_draft(tmp_path):
    from cutlens.auto import draft_plan_from_table
    from cutlens.budget import dense_baseline_tokens

    ws = Workspace(tmp_path / "ws").ensure()
    bill = workspace_bill(ws)
    assert bill["extracted_frames"] == 0
    assert "ratio_same_footage_est" in bill
    assert bill["ratio_same_footage_est"] is None  # 空工作区：没有分母，不硬凑
    assert "ratio_2h_projection_vs_baseline" in bill
    assert bill["same_footage_baseline_tokens"] == 0
    assert bill["sheets"] == 0
    # 旧 30min 参考线公式仍可复算（=30×60×1fps×800=1,440,000），只作参照、不再当验收分母
    assert dense_baseline_tokens(30.0) == 1_440_000
    assert "账单" in format_bill(bill)

    table = {
        "video_id": "v",
        "shots": [
            {
                "index": 1,
                "start_t": 0,
                "end_t": 9,
                "frames": 10,
                "note": "长镜头",
                "audio": "",
                "rep_frame": "x",
            },
            {
                "index": 2,
                "start_t": 9,
                "end_t": 9.2,
                "frames": 1,
                "note": "碎片",
                "audio": "",
                "rep_frame": "y",
            },
            {
                "index": 3,
                "start_t": 10,
                "end_t": 12,
                "frames": 2,
                "note": "结尾",
                "audio": "",
                "rep_frame": "z",
            },
        ],
        "duplicate_candidates": [],
    }
    plan = draft_plan_from_table(table, "high-energy")
    assert all(s["end_t"] - s["start_t"] >= 0.5 for s in plan["segments"])
    assert (
        plan["segments"][0]["end_t"] <= plan["segments"][0]["start_t"] + 3.5
    )  # 钩子裁短
    assert plan["fade_out"] > 0


def test_bill_counts_sheets(tmp_path, talk_video):
    """拼图折扣必须进账单（产品体验官复审问题 1）。"""
    from cutlens.budget import workspace_bill

    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, talk_video, fps=1.0, embedder_name="hash")
    make_sheet(ws, video_id, cells=4)
    bill = workspace_bill(ws)
    assert bill["sheets"] == 1
    assert bill["vision_tokens_est"] < bill["vision_frames_read"] * 800, (
        "有拼图时读图成本应低于全单帧口径"
    )


def test_auto_end_to_end(tmp_path, talk_video):
    """auto 全链路实跑含 render（产品体验官标注的"未实跑"缺口）。"""
    from cutlens.auto import run_auto

    ws = Workspace(tmp_path / "ws").ensure()
    out = tmp_path / "auto_out.mp4"
    result = run_auto(
        ws, talk_video, fps=1.0, recipe_name="high-energy", render_out=out
    )
    assert out.is_file() and out.stat().st_size > 0
    assert result["plan"]["segments"], "草稿计划应有段落"
    assert "output" in result
    plan_file = ws.root / "plan.json"
    assert result["plan_path"] == str(plan_file)
    assert json.loads(plan_file.read_text(encoding="utf-8")) == result["plan"]


def test_auto_draft_persisted(tmp_path, talk_video):
    """auto 不带 --render：草稿计划落盘 <ws>/plan.json（P0 断链修复）。"""
    from cutlens.auto import run_auto

    ws = Workspace(tmp_path / "ws").ensure()
    result = run_auto(ws, talk_video, fps=1.0, recipe_name="high-energy")
    assert "output" not in result
    plan_file = ws.root / "plan.json"
    assert plan_file.is_file()
    assert json.loads(plan_file.read_text(encoding="utf-8")) == result["plan"]


def test_auto_cli_prints_plan_path(tmp_path, talk_video):
    from typer.testing import CliRunner

    from cutlens.cli import app

    ws_dir = tmp_path / "ws"
    res = CliRunner().invoke(
        app, ["auto", str(talk_video), "-w", str(ws_dir), "--fps", "1"]
    )
    assert res.exit_code == 0, res.output
    assert "草稿计划：" in res.output
    assert (ws_dir / "plan.json").is_file()
    assert "cutlens render" in res.output


def test_render_cli_guidance(tmp_path, talk_video):
    """render 成功后引导 flow-check/bill/view；素材库为空时提示 asset import。"""
    from typer.testing import CliRunner

    from cutlens.cli import app

    ws_dir = tmp_path / "ws"
    ws = Workspace(ws_dir).ensure()
    video_id = analyze_video(ws, talk_video, fps=1.0, embedder_name="hash")
    plan_file = tmp_path / "plan.json"
    plan = {
        "video": video_id,
        "intent": "测试",
        "segments": [{"start_t": 0.0, "end_t": 2.0, "reason": "开场"}],
    }
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "final.mp4"
    res = CliRunner().invoke(
        app, ["render", str(plan_file), "-o", str(out), "-w", str(ws_dir)]
    )
    assert res.exit_code == 0, res.output
    assert out.is_file()
    assert "成片" in res.output
    assert "flow-check" in res.output
    assert "bill" in res.output
    assert "view" in res.output
    assert "素材库为空" in res.output


def test_knife_subframe(tmp_path, talk_video):
    """亚帧刀位：抛物线插值 + 高能窗口真帧加密。"""
    import numpy as np

    from cutlens.motion import _refine_peak, dense_knife

    # 对称峰 → 插值应回到中心
    m = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    t = _refine_peak(m, [0.0, 0.5, 1.0], 1)
    assert abs(t - 0.5) < 1e-6

    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, talk_video, fps=1.0, embedder_name="hash")
    result = dense_knife(ws, video_id, 2.0, window=0.6, fps=15.0)
    assert result["frames"] >= 10, "窗口内应有加密真帧"
    assert "peaks_t" in result and "zeros_t" in result
