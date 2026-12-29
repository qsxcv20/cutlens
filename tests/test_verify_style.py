"""render --verify 按 plan style 选 flow 配方、--flow-recipe 覆盖、seam RMS 指标测试。"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.flowcheck import flow_check, format_flow_report
from cutlens.recipes import get_recipe, list_recipes
from cutlens.render import resolve_verify_flow, run_verify
from cutlens.workspace import Workspace

_FFMPEG = shutil.which("ffmpeg")
if not _FFMPEG:
    pytest.skip("本机没有 ffmpeg", allow_module_level=True)
FFMPEG: str = _FFMPEG
SR = 44100
runner = CliRunner()


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-800:]


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _make_step_video(
    path: Path,
    *,
    dur: float = 12.0,
    split: float = 6.0,
    loud: float = 0.4,
    quiet: float = 0.08,
) -> Path:
    """前 split 秒响、之后轻的 440Hz 音轨 + 纯色画面：接缝 RMS 跳变可测。"""
    wav = path.with_suffix(".wav")
    n = round(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    amp = np.where(t < split, loud, quiet)
    x = amp * np.sin(2 * np.pi * 440.0 * t)
    pcm = (x * 32767.0).astype("<i2")
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    _run(
        [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=red:s=160x90:r=10:d={dur}",
            "-i",
            str(wav),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(path),
        ]
    )
    return path


def _make_two_color_video(path: Path, *, per: float = 1.5) -> Path:
    w, h = 160, 90
    _run(
        [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=red:s={w}x{h}:r=10:d={per}",
            "-f",
            "lavfi",
            "-i",
            f"color=c=blue:s={w}x{h}:r=10:d={per}",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
    )
    return path


def _long_plan() -> dict:
    return {
        "segments": [
            {"start_t": 0.0, "end_t": 13.0, "reason": "长镜一"},
            {"start_t": 13.0, "end_t": 26.0, "reason": "长镜二"},
            {"start_t": 26.0, "end_t": 39.0, "reason": "长镜三"},
            {"start_t": 39.0, "end_t": 52.0, "reason": "长镜四"},
        ]
    }


def test_long_take_recipe_registered_and_covers_long_shots():
    names = {r.name for r in list_recipes()}
    assert {"high-energy", "warm-story", "vlog-quick", "long-take"} <= names
    recipe = get_recipe("long-take")
    lo, hi = recipe.shot_sec
    assert lo <= 3.0 and hi >= 20.0
    for dur in (8.0, 15.0):
        assert not (dur > hi * 1.5) and not (dur < lo * 0.5)


def test_resolve_verify_flow_style_mapping():
    assert resolve_verify_flow(None) == ("standard", "high-energy", False)
    assert resolve_verify_flow({}) == ("standard", "high-energy", False)
    assert resolve_verify_flow({"style": "standard"}) == (
        "standard",
        "high-energy",
        False,
    )
    assert resolve_verify_flow({"style": "long_take"}) == (
        "long_take",
        "long-take",
        False,
    )
    assert resolve_verify_flow({"style": "story"}) == (
        "long_take",
        "long-take",
        False,
    )
    assert resolve_verify_flow({"style": "full_clip"}) == (
        "full_clip",
        "high-energy",
        True,
    )
    assert resolve_verify_flow({"style": "full_clip"}, "warm-story") == (
        "full_clip",
        "warm-story",
        False,
    )
    with pytest.raises(ValueError, match="未知配方"):
        resolve_verify_flow({}, "no-such-recipe")


def test_run_verify_maps_plan_style_to_flow_recipe(tmp_path):
    missing = tmp_path / "missing.mp4"
    plan = _long_plan()

    standard = run_verify(missing, plan={**plan, "style": "standard"})
    flow = standard["flow_check"]
    assert flow["recipe"] == "high-energy" and flow["style"] == "standard"
    assert flow["counts"]["by_rule"].get("A2") == 4
    assert flow["score"] == 6 and flow["ok"] is False

    long_take = run_verify(missing, plan={**plan, "style": "long_take"})
    flow = long_take["flow_check"]
    assert flow["recipe"] == "long-take" and flow["style"] == "long_take"
    assert "A2" not in flow["counts"]["by_rule"]
    assert flow["score"] == 10 and flow["ok"] is True

    alias = run_verify(missing, plan={**plan, "style": "story"})
    flow = alias["flow_check"]
    assert flow["recipe"] == "long-take" and flow["style"] == "long_take"
    assert "A2" not in flow["counts"]["by_rule"]

    full = run_verify(missing, plan={**plan, "style": "full_clip", "fade_in": 0.5})
    flow = full["flow_check"]
    assert flow["recipe"] == "high-energy" and flow["style"] == "full_clip"
    assert "A2" not in flow["counts"]["by_rule"]
    assert flow["counts"]["by_rule"].get("A0") == 1
    assert flow["score"] == 10 and flow["ok"] is True

    override = run_verify(
        missing, plan={**plan, "style": "long_take"}, recipe_name="warm-story"
    )
    flow = override["flow_check"]
    assert flow["recipe"] == "warm-story" and flow["style"] == "long_take"
    assert flow["counts"]["by_rule"].get("A2") == 4


def test_render_cli_unknown_flow_recipe_friendly_error(tmp_path):
    plan_file = _write_json(
        tmp_path / "plan.json",
        {"segments": [{"start_t": 0.0, "end_t": 1.0, "reason": "x"}]},
    )
    out = tmp_path / "out.mp4"
    res = _invoke(
        [
            "render",
            plan_file,
            "-o",
            out,
            "-w",
            tmp_path / "ws",
            "--verify",
            "--flow-recipe",
            "bogus",
            "--json",
        ]
    )
    assert res.exit_code == 2, res.output
    data = json.loads(res.stdout)
    err = data["error"]
    assert err["code"] == "FLOW_RECIPE_INVALID"
    assert "bogus" in err["message"] and "long-take" in err["message"]
    assert err["hint"]
    assert not out.exists()

    text = _invoke(
        [
            "render",
            plan_file,
            "-o",
            out,
            "-w",
            tmp_path / "ws",
            "--verify",
            "--flow-recipe",
            "bogus",
        ]
    )
    assert text.exit_code == 2, text.output
    assert "FLOW_RECIPE_INVALID" in text.output
    assert "未知配方" in text.output
    assert not out.exists()


def test_render_cli_verify_flow_recipe_override_and_style_fields(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    clip = _make_two_color_video(tmp_path / "two_color.mp4", per=1.5)
    vid = analyze_video(ws, clip, fps=1.0, embedder_name="hash")
    plan_file = _write_json(
        tmp_path / "plan.json",
        {
            "video": vid,
            "style": "long_take",
            "segments": [
                {"start_t": 0.0, "end_t": 1.5, "reason": "红场"},
                {"start_t": 1.5, "end_t": 3.0, "reason": "蓝场"},
            ],
        },
    )

    out_override = tmp_path / "override.mp4"
    res = _invoke(
        [
            "render",
            plan_file,
            "-o",
            out_override,
            "-w",
            ws.root,
            "--verify",
            "--flow-recipe",
            "warm-story",
            "--json",
            "--quiet",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    flow = data["verify"]["flow_check"]
    assert flow["recipe"] == "warm-story" and flow["style"] == "long_take"
    assert data["verify"]["failed"] is False

    out_mapped = tmp_path / "mapped.mp4"
    mapped = _invoke(
        [
            "render",
            plan_file,
            "-o",
            out_mapped,
            "-w",
            ws.root,
            "--verify",
            "--json",
            "--quiet",
        ]
    )
    assert mapped.exit_code == 0, mapped.output
    mdata = json.loads(mapped.stdout)
    mflow = mdata["verify"]["flow_check"]
    assert mflow["recipe"] == "long-take" and mflow["style"] == "long_take"


def test_flow_check_seam_metrics_and_full_clip_keeps_other_checks(tmp_path):
    clip = _make_step_video(tmp_path / "step.mp4", dur=12.0, split=6.0)
    plan = {
        "segments": [
            {"start_t": 0.0, "end_t": 6.0, "reason": "响段"},
            {"start_t": 6.0, "end_t": 12.0, "reason": "轻段"},
        ]
    }
    report = flow_check(clip, plan=plan, recipe_name="high-energy")
    assert len(report["seams"]) == 1
    seam = report["seams"][0]
    assert set(seam) >= {"t", "left_db", "right_db", "jump_db"}
    assert seam["t"] == pytest.approx(6.0, abs=0.06)
    assert seam["seg"] == 1
    assert seam["left_db"] is not None and seam["right_db"] is not None
    assert seam["left_db"] > seam["right_db"] + 8
    assert seam["jump_db"] == pytest.approx(
        seam["left_db"] - seam["right_db"], abs=0.15
    )
    rules = [f["rule"] for f in report["findings"]]
    assert rules.count("A2") == 2 and "A1" in rules
    assert report["style"] is None

    full = flow_check(
        clip,
        plan=plan,
        recipe_name="high-energy",
        style="full_clip",
        suppress_a2_length=True,
    )
    full_rules = [f["rule"] for f in full["findings"]]
    assert "A2" not in full_rules and "A1" in full_rules
    assert full["style"] == "full_clip"

    long_take = flow_check(clip, plan=plan, recipe_name="long-take", style="long_take")
    lt_rules = [f["rule"] for f in long_take["findings"]]
    assert "A2" not in lt_rules and "A1" in lt_rules

    plan_file = _write_json(tmp_path / "plan.json", plan)
    res = _invoke(
        ["flow-check", clip, "--plan", plan_file, "-w", tmp_path / "ws", "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert len(data["seams"]) == 1
    assert set(data["seams"][0]) >= {"left_db", "right_db", "jump_db"}


def test_recipe_hint_mentions_long_take_and_empty_seams(tmp_path):
    missing = tmp_path / "missing.mp4"
    plan = {
        "segments": [
            {"start_t": 0.0, "end_t": 8.0, "reason": "长镜"},
            {"start_t": 8.0, "end_t": 16.0, "reason": "收尾"},
        ]
    }
    report = flow_check(missing, plan=plan, recipe_name="high-energy")
    assert any(f["rule"] == "A2" and "拖沓" in f["message"] for f in report["findings"])
    hint = report["recipe_hint"]
    assert hint and "--recipe warm-story" in hint and "--recipe long-take" in hint
    assert "--recipe long-take" in format_flow_report(report)

    long_take = flow_check(missing, plan=plan, recipe_name="long-take")
    assert long_take["recipe"] == "long-take"
    assert long_take["recipe_title"] == "长镜叙事"
    assert not any(f["rule"] == "A2" for f in long_take["findings"])
    assert long_take["recipe_hint"] is None

    assert flow_check(missing)["seams"] == []
