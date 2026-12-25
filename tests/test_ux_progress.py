"""批次 1（牌 2）：进度预估 stderr 单行刷新 + dry-run 吸附预演同源回归。"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.progress import (
    Progress,
    estimate_analyze_line,
    estimate_render_line,
    extract_progress_text,
)
from cutlens.render import dry_run_plan, format_dry_run, render_plan
from cutlens.workspace import Workspace

runner = CliRunner()


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-500:]


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


@pytest.fixture()
def tone_video(tmp_path):
    """绿 3s @10fps + 440Hz 正弦音轨。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path / "tone_video.mp4"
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
            "color=c=green:s=320x240:d=3:r=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3:sample_rate=44100",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-shortest",
            str(out),
        ]
    )
    return out


def _make_click_wav(path: Path, length: float = 4.0, beats=(1.0, 2.0, 3.0)) -> Path:
    sr = 44100
    y = np.zeros(int(sr * length), dtype=np.float32)
    for b in beats:
        i = int(b * sr)
        m = int(0.06 * sr)
        tt = np.arange(m, dtype=np.float32) / sr
        y[i : i + m] += 0.8 * np.sin(2 * np.pi * 880 * tt)
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return path


# ── 纯单元：预估文案 / Progress 行为 ──────────────────────────────────


def test_estimate_texts():
    a = estimate_analyze_line(160, 10.0, 16.0)
    assert "将抽 160 帧" in a and "16fps" in a and "预计约" in a and "分钟" in a
    r = estimate_render_line(16, 70.2)
    assert "将渲染 16 段" in r and "70.2s" in r and "预计约" in r and "分钟" in r
    t = extract_progress_text(64, 160, 4.0)
    assert "抽帧 64/160" in t and "(40%)" in t
    assert "已用 0:04" in t and "约 0:06" in t


def test_progress_single_line_stream():
    buf = io.StringIO()
    p = Progress(enabled=True, stream=buf)
    p.notice("预估行")
    p.update("抽帧 1/2", force=True)
    p.finish("完成")
    text = buf.getvalue()
    assert "预估行\n" in text
    assert "\r抽帧 1/2" in text
    assert "\r完成" in text and text.endswith("\n")

    off = io.StringIO()
    q = Progress(enabled=False, stream=off)
    q.notice("x")
    q.update("y", force=True)
    q.finish("z")
    assert off.getvalue() == ""


# ── CLI：stderr 走进度、stdout 的 --json 保持纯 JSON ──────────────────


def test_analyze_json_stdout_clean_and_progress_on_stderr(tmp_path, tone_video):
    ws_dir = tmp_path / "ws1"
    res = _invoke(["analyze", tone_video, "-w", ws_dir, "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["video_id"]
    err = res.stderr
    assert "将抽" in err and "预计约" in err and "分钟" in err

    # 重新分析同一文件再校验 --quiet 静音
    res_q = _invoke(["analyze", tone_video, "-w", tmp_path / "ws2", "--json", "--quiet"])
    assert res_q.exit_code == 0, res_q.output
    json.loads(res_q.stdout)
    assert "将抽" not in res_q.stderr


def test_auto_and_prep_json_stdout_clean_with_progress(tmp_path, tone_video):
    res = _invoke(["auto", tone_video, "-w", tmp_path / "ws_auto", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["video_id"]
    assert "将抽" in res.stderr and "auto 完成" in res.stderr

    res_p = _invoke(["prep", tone_video, "-w", tmp_path / "ws_prep", "--json"])
    assert res_p.exit_code == 0, res_p.output
    pdata = json.loads(res_p.stdout)
    assert pdata["ok"] is True and pdata["videos"]
    assert "将抽" in res_p.stderr and "入库完成" in res_p.stderr


def test_render_progress_on_stderr_and_json_clean(tmp_path, tone_video):
    ws_dir = tmp_path / "ws"
    res = _invoke(["analyze", tone_video, "-w", ws_dir, "--json", "--quiet"])
    vid = json.loads(res.stdout)["video_id"]
    pf = tmp_path / "plan.json"
    pf.write_text(
        json.dumps(
            {
                "video": vid,
                "segments": [
                    {"start_t": 0.0, "end_t": 1.2, "reason": "a"},
                    {"start_t": 1.4, "end_t": 2.4, "reason": "b"},
                ],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out.mp4"
    res_r = _invoke(["render", pf, "-o", out, "-w", ws_dir, "--json"])
    assert res_r.exit_code == 0, res_r.output
    rdata = json.loads(res_r.stdout)
    assert rdata["ok"] is True and Path(rdata["output"]).is_file()
    assert "将渲染 2 段" in res_r.stderr and "渲染完成" in res_r.stderr

    res_q = _invoke(
        ["render", pf, "-o", tmp_path / "quiet.mp4", "-w", ws_dir, "--json", "--quiet"]
    )
    assert res_q.exit_code == 0, res_q.output
    json.loads(res_q.stdout)
    assert "将渲染" not in res_q.stderr and "渲染完成" not in res_q.stderr


# ── dry-run 吸附预演：与真实 render 的 cuts.json 同源 ──────────────────


def test_dry_run_snapping_matches_rendered_cuts(tmp_path, tone_video):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, tone_video, fps=1.0, embedder_name="hash")
    click = _make_click_wav(tmp_path / "click.wav")
    plan = {
        "video": vid,
        "segments": [{"start_t": 0.0, "end_t": 1.03, "reason": "a"}],
    }
    out = tmp_path / "snap_out.mp4"
    report = dry_run_plan(
        ws,
        plan,
        out,
        music=click,
        snap_beats=True,
        music_start=1.0,
    )
    assert report["ok"] is True, report
    snaps = report["snaps"]
    assert snaps and snaps[0]["status"] == "snapped"
    assert snaps[0]["cut"] == "seam_after"
    assert abs(snaps[0]["before"] - 1.03) < 1e-6
    assert abs(snaps[0]["after"] - 1.0) < 1e-6
    assert "未模拟位移" not in " ".join(report["notes"])
    assert report["beats_film"]
    assert not out.exists(), "dry-run 不应写任何文件"

    md = format_dry_run(report)
    assert "吸附预演" in md and "吸附成功" in md
    assert "原剪点" in md and "吸附后" in md and "位移" in md
    assert "未模拟位移" not in md

    # 真实渲染后 cuts.json 与 dry-run 同源
    render_plan(
        ws,
        plan,
        out,
        music=click,
        music_replace=True,
        music_fade_in=0.0,
        music_fade_out=0.0,
        snap_beats=True,
        music_start=1.0,
        out_fps=10.0,
    )
    cuts = json.loads(
        (tmp_path / "snap_out.mp4.cuts.json").read_text(encoding="utf-8")
    )
    assert cuts["schema_version"] == 3
    assert cuts["snaps"] == report["snaps"]
    assert cuts["parts"] == report["parts"]
    assert cuts["seams_out"] == report["seams_out"]
    assert cuts["seams_planned"] == report["seams_planned"]
    assert cuts["cuts"] == report["cuts"]
    assert cuts["cuts_fixed"] == report["cuts_fixed"]
    assert cuts["cut_stats"] == report["cut_stats"]
    assert abs(cuts["music_offset"] - 1.0) < 1e-9
    assert cuts["music"]["replace"] is True
    assert abs(cuts["duration"] - report["expected_duration"]) < 0.15


def test_dry_run_abandoned_snap_reported(tmp_path, tone_video):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, tone_video, fps=1.0, embedder_name="hash")
    click = _make_click_wav(tmp_path / "click.wav")
    # 配乐起点偏移 0.87 → 成片拍点约 0.13/1.13/2.13；段 1 出点 0.20 吸到 0.13 后段长 0.13 < 0.15 → 放弃
    plan = {
        "video": vid,
        "segments": [
            {"start_t": 0.0, "end_t": 0.20, "reason": "短段"},
            {"start_t": 0.25, "end_t": 2.0, "reason": "后续"},
        ],
    }
    report = dry_run_plan(
        ws, plan, tmp_path / "x.mp4", music=click, snap_beats=True, music_start=0.87
    )
    snaps = [s for s in report["snaps"] if s["status"] == "abandoned"]
    assert snaps, report["snaps"]
    s = snaps[0]
    assert s["seg"] == 1 and s["cut"] == "seam_after"
    assert abs(s["candidate"] - 0.13) < 1e-6
    assert abs(s["after"] - 0.20) < 1e-6 and s["shift"] == 0.0
    assert s["reason"]
    assert abs(report["segments"][0]["end_t"] - 0.20) < 1e-6
    md = format_dry_run(report)
    assert "越界放弃" in md
    assert "未模拟位移" not in md
