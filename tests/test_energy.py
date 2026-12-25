"""能量公式三件套：evaluate / sensitivity / polish。无 ffmpeg 时跳过。"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from cutlens.analyze import analyze_video
from cutlens.energy import evaluate_plan, format_sensitivity_md, sensitivity
from cutlens.polish import polish_plan
from cutlens.recipes import get_recipe
from cutlens.workspace import Workspace


@pytest.fixture()
def ws_with_video(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path / "red_blue.mp4"
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=red:s=320x240:d=3:r=10",
            "-f", "lavfi", "-i", "color=c=blue:s=320x240:d=3:r=10",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, out, fps=1.0, embedder_name="hash")
    return ws, video_id


def _plan(video_id: str) -> dict:
    return {
        "video": video_id,
        "intent": "红蓝各一段",
        "segments": [
            {"start_t": 0.2, "end_t": 1.4, "reason": "红场"},
            {"start_t": 3.6, "end_t": 4.8, "reason": "蓝场"},
        ],
    }


def test_evaluate_terms_and_range(ws_with_video):
    ws, video_id = ws_with_video
    recipe = get_recipe("high-energy")
    result = evaluate_plan(ws, _plan(video_id), recipe)

    assert set(result["terms"]) == {"seam", "beat", "pace", "value"}
    assert 0.0 <= result["E"] <= 4.0
    assert len(result["per_cut"]) == 4  # 2 段 × 入出点
    assert len(result["per_seam"]) == 1  # 2 段 1 缝
    assert len(result["per_seg"]) == 2
    # 价值默认 0.5 → 代价 0.5
    assert result["raw"]["C_value"] == pytest.approx(0.5, abs=1e-6)


def test_sensitivity_shape_and_report_zero_jargon(ws_with_video):
    ws, video_id = ws_with_video
    recipe = get_recipe("high-energy")
    rows = sensitivity(ws, _plan(video_id), recipe, delta=0.1)

    assert len(rows) == 4
    for r in rows:
        assert r["suggest"] in ("keep", "left", "right")
        assert r["E_now"] >= 0
        # 越界分支：内侧移动总有一种是合法的
        assert r["E_left"] is not None or r["E_right"] is not None

    md = format_sensitivity_md(rows)
    assert "剪点体检" in md and "建议" in md
    for word in ("求导", "梯度", "函数", "泛函", "能量", "导数"):
        assert word not in md, f"报告不应出现术语：{word}"


def test_polish_never_worsens(ws_with_video):
    ws, video_id = ws_with_video
    recipe = get_recipe("high-energy")
    plan = _plan(video_id)
    polished, report = polish_plan(ws, plan, recipe, radius=0.2, step=0.04)

    assert report["E_after"] <= report["E_before"] + 1e-9
    assert report["improved"] >= 0.0
    # 结构冻结：段数与理由不动
    assert len(polished["segments"]) == len(plan["segments"])
    for a, b in zip(plan["segments"], polished["segments"], strict=True):
        assert a["reason"] == b["reason"]
    # 落刀都合法
    for s in polished["segments"]:
        assert s["end_t"] - s["start_t"] >= 0.15 - 1e-9


def test_is_movable_constraints():
    from cutlens.energy import is_movable

    plan = {"segments": [{"start_t": 1.0, "end_t": 2.0, "reason": "x"}]}
    # 段长不足 → 不可挪
    assert not is_movable(plan, 1, "end", 1.1, min_dur=0.15, no_cut_ranges=[], duration=10)
    # 禁切区间内 → 不可挪
    assert not is_movable(plan, 1, "end", 1.6, min_dur=0.15, no_cut_ranges=[(1.5, 1.7)], duration=10)
    # 合法挪动
    assert is_movable(plan, 1, "end", 1.8, min_dur=0.15, no_cut_ranges=[(1.5, 1.7)], duration=10)


def test_polish_min_dur_and_no_cut_ranges(ws_with_video):
    ws, video_id = ws_with_video
    recipe = get_recipe("high-energy")
    plan = _plan(video_id)
    polished, _ = polish_plan(
        ws, plan, recipe, radius=0.3, step=0.04, no_cut_ranges=[(1.35, 1.45)]
    )
    for before, after in zip(plan["segments"], polished["segments"], strict=True):
        for key in ("start_t", "end_t"):
            t0, t1 = float(before[key]), float(after[key])
            # 区间外的刀不许挪进禁切区间（区间内的原刀不动它）
            if not (1.35 < t0 < 1.45):
                assert not (1.35 < t1 < 1.45), f"{key} 挪进了禁切区间：{t0} → {t1}"
        assert after["end_t"] > after["start_t"] + 0.15 - 1e-9


def test_plan_roundtrip_json(ws_with_video, tmp_path):
    """抛光后的计划仍能被 render.load_plan 吃（格式兼容）。"""
    from cutlens.render import load_plan

    ws, video_id = ws_with_video
    recipe = get_recipe("high-energy")
    polished, _ = polish_plan(ws, _plan(video_id), recipe)
    p = tmp_path / "polished.json"
    p.write_text(json.dumps(polished, ensure_ascii=False), encoding="utf-8")
    loaded = load_plan(p)
    assert len(loaded["segments"]) == 2
