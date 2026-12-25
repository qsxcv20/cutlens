"""Agent 友好层回归：统一 --json、prep 批处理、dry-run、退出码、读帧闸门、账单 v2。

也覆盖上一批未验证的 UX 修复：--fps auto、配乐节拍吸附、渐隐同步淡出音频。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.beats import beats_payload, compute_beats, format_beats_md
from cutlens.budget import same_footage_baseline_tokens, workspace_bill
from cutlens.cli import app
from cutlens.events import EventStore
from cutlens.notes import import_notes
from cutlens.render import PlanError, render_plan
from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace

runner = CliRunner()


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-500:]


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _json_stdout(res) -> dict:
    assert res.exit_code == 0, res.output
    assert res.stdout.strip(), "stdout 应只输出 JSON"
    return json.loads(res.stdout)


@pytest.fixture()
def two_color_video(tmp_path):
    """红 2s + 蓝 2s + 红 2s（第三段与第一段重复）@10fps。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path / "red_blue_red.mp4"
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
            "color=c=red:s=320x240:d=2:r=10",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=2:r=10",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=320x240:d=2:r=10",
            "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
            "-map",
            "[v]",
            str(out),
        ]
    )
    return out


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


@pytest.fixture()
def fast24_video(tmp_path):
    """24fps 的 1.2s 小视频（验证 --fps auto 不拉成 30）。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path / "fast24.mp4"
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
            "color=c=green:s=320x240:r=24:d=1.2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ]
    )
    return out


def _make_click_wav(path: Path, length: float = 4.0, beats=(1.0, 2.0, 3.0)) -> Path:
    sr = 44100
    n = int(sr * length)
    y = np.zeros(n, dtype=np.float32)
    for b in beats:
        i = int(b * sr)
        m = int(0.06 * sr)
        tt = np.arange(m, dtype=np.float32) / sr
        y[i : i + m] += 0.8 * np.sin(2 * np.pi * 880 * tt)
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def _probe(path: Path) -> dict:
    _, ffprobe = require_ffmpeg()
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout)


def _fps_of(path: Path) -> float:
    data = _probe(path)
    v = next(s for s in data["streams"] if s["codec_type"] == "video")
    num, den = str(v.get("avg_frame_rate") or v["r_frame_rate"]).split("/")
    return float(num) / float(den)


def _duration_of(path: Path) -> float:
    return float(_probe(path)["format"]["duration"])


def _mean_volume(path: Path, ss: float | None = None, t: float | None = None) -> float:
    ffmpeg, _ = require_ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-nostats"]
    if ss is not None:
        cmd += ["-ss", f"{ss:.3f}"]
    if t is not None:
        cmd += ["-t", f"{t:.3f}"]
    cmd += ["-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    m = re.search(r"mean_volume:\s*(-?[\d.]+)\s*dB", proc.stderr)
    assert m, proc.stderr[-300:]
    return float(m.group(1))


# ── 机读面：analyze / status / shots / beats / bill / scorecard ─────────


def test_analyze_status_shots_json_and_paths(tmp_path, two_color_video):
    ws_dir = tmp_path / "ws"
    data = _json_stdout(_invoke(["analyze", two_color_video, "-w", ws_dir, "--json"]))
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["video_id"] and data["frame_count"] >= 5
    vid = data["video_id"]

    st = _json_stdout(_invoke(["status", "-w", ws_dir, "--json"]))
    assert st["schema_version"] == 1 and st["video_count"] == 1
    assert st["videos"][0]["id"] == vid and st["hint"]

    table = _json_stdout(_invoke(["shots", vid, "-w", ws_dir, "--json"]))
    assert table["schema_version"] == 1
    assert Path(table["frames_dir"]).is_dir()
    for s in table["shots"]:
        assert Path(s["rep_frame_path"]).is_file(), "代表帧必须给可直接打开的完整路径"
    assert any(s.get("dup_of_t") is not None for s in table["shots"]), (
        "重复镜头应标出与哪一秒重复·可跳过读图"
    )

    full = _invoke(["shots", vid, "-w", ws_dir])
    assert full.exit_code == 0 and "帧目录" in full.stdout
    summary = _invoke(["shots", vid, "-w", ws_dir, "--summary"])
    assert summary.exit_code == 0
    assert "镜头速览" in summary.stdout
    assert len(summary.stdout) < len(full.stdout)


def test_beats_json_compact_and_full(tmp_path, tone_video):
    ws_dir = tmp_path / "ws"
    vid = _json_stdout(_invoke(["analyze", tone_video, "-w", ws_dir, "--json"]))[
        "video_id"
    ]
    compact = _json_stdout(_invoke(["beats", vid, "-w", ws_dir, "--json"]))
    assert compact["schema_version"] == 1
    assert compact["beat_count"] == len(compact["beats_t"])
    assert "envelope_t" not in compact, "默认 --json 不带包络数组（防打爆上下文）"
    full = _json_stdout(_invoke(["beats", vid, "-w", ws_dir, "--json", "--full"]))
    assert "envelope_t" in full and len(full["envelope_t"]) > 0

    ws = Workspace(ws_dir)
    table = compute_beats(ws, vid)
    md_limited = format_beats_md(table, limit=1)
    assert "仅显示前 1 个" in md_limited
    assert "仅显示前" not in format_beats_md(table, limit=None)
    payload = beats_payload(table)
    assert payload["video_id"] == vid


def test_bill_v2_same_footage_and_cli_json(tmp_path, tone_video):
    ws_dir = tmp_path / "ws"
    wid = _json_stdout(_invoke(["analyze", tone_video, "-w", ws_dir, "--json"]))[
        "video_id"
    ]
    ws = Workspace(ws_dir)
    import_notes(
        ws, wid, [{"shot": 1, "text": "绿色空镜", "audio": "你好，这是开场白。"}]
    )
    bill = workspace_bill(ws)
    assert bill["total_tokens_est"] == (
        bill["vision_tokens_est"] + bill["text_tokens_est"] + bill["asr_tokens_est"]
    )
    assert bill["asr_tokens_est"] == (
        bill["asr_input_tokens_est"] + bill["asr_output_tokens_est"]
    )
    assert bill["asr_input_tokens_est"] > 0 and bill["asr_output_tokens_est"] > 0
    assert bill["measured"] is False and bill["estimate_scope"] == "content_only"

    # 分母 = 同素材基线，不再是固定 30min
    row = ws.connect().execute("SELECT duration FROM videos WHERE id=?", (wid,)).fetchone()
    assert bill["same_footage_baseline_tokens"] == same_footage_baseline_tokens(
        float(row["duration"])
    )
    assert bill["same_footage_baseline_tokens"] < 1_440_000
    assert bill["ratio_same_footage_est"] == round(
        bill["total_tokens_est"] / bill["same_footage_baseline_tokens"], 4
    )
    assert bill["ratio_2h_projection_vs_baseline"] < 1.0

    from cutlens.budget import format_bill

    text = format_bill(bill)
    assert "同素材基线" in text and "ASR" in text and "会话账" in text
    js = _json_stdout(_invoke(["bill", "-w", ws_dir, "--json"]))
    assert js["schema_version"] == 1
    assert js["total_tokens_est"] == bill["total_tokens_est"]
    assert _invoke(["bill", "-w", ws_dir]).exit_code == 0


def test_scorecard_readonly(tmp_path, tone_video):
    ws_dir = tmp_path / "ws"
    wid = _json_stdout(_invoke(["analyze", tone_video, "-w", ws_dir, "--json"]))[
        "video_id"
    ]
    import_notes(Workspace(ws_dir), wid, [{"shot": 1, "text": "绿色空镜"}])
    card = _json_stdout(_invoke(["scorecard", "-w", ws_dir, "--json"]))
    assert card["schema_version"] == 1
    assert card["videos"] == 1 and card["shots"] >= 1
    assert card["tokens"]["R_est"] is not None and card["tokens"]["R_meas"] is None
    assert "未接入" in card["tokens"]["R_meas_status"]
    assert card["timing"]["analyze_runs"] >= 1
    assert card["coverage"]["shots_with_note"] >= 1
    assert any("R_meas" in h for h in card["hints"])
    txt = _invoke(["scorecard", "-w", ws_dir])
    assert txt.exit_code == 0 and "记分卡" in txt.stdout


# ── lint 退出码 / 错误提示 ────────────────────────────────────────────


def test_lint_json_strict_and_exit_codes(tmp_path):
    warn_plan = tmp_path / "warn.json"
    warn_plan.write_text(
        json.dumps(
            {
                "segments": [
                    {"start_t": 0, "end_t": 4, "reason": "长"},
                    {"start_t": 4, "end_t": 8, "reason": "长"},
                ]
            }
        ),
        encoding="utf-8",
    )
    res = _invoke(["lint", warn_plan, "--json", "-w", tmp_path / "ws"])
    assert res.exit_code == 0
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["warnings"] >= 1 and data["errors"] == 0
    assert _invoke(["lint", warn_plan, "--strict", "--json"]).exit_code == 3

    err_plan = tmp_path / "err.json"
    err_plan.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start_t": 0,
                        "end_t": 2,
                        "reason": "x",
                        "transition_after": "fade_black",
                    },
                    {"start_t": 2, "end_t": 4, "reason": "y"},
                ]
            }
        ),
        encoding="utf-8",
    )
    res = _invoke(["lint", err_plan, "--json"])
    assert res.exit_code == 3
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["errors"] >= 1
    assert any(f["rule"] == "R5" for f in data["findings"])


def test_missing_file_errors_are_actionable(tmp_path, tone_video):
    ws_dir = tmp_path / "ws"
    wid = _json_stdout(_invoke(["analyze", tone_video, "-w", ws_dir, "--json"]))[
        "video_id"
    ]
    res = _invoke(["notes", "import", wid, tmp_path / "nope.json", "-w", ws_dir])
    assert res.exit_code == 1 and "场记文件不存在" in res.output
    res = _invoke(["render", tmp_path / "no_plan.json", "-w", ws_dir])
    assert res.exit_code == 1 and "计划文件不存在" in res.output
    assert "auto" in res.output, "缺计划时应告诉 Agent 草稿从哪来"
    res = _invoke(
        ["flow-check", tmp_path / "no_video.mp4", "--plan", tmp_path / "no_plan.json"]
    )
    assert res.exit_code == 1 and "flow-check 失败" in res.output


# ── render：dry-run / --json / --fps auto / 渐隐音频 / 配乐节拍吸附 ─────


def test_render_dry_run_no_side_effects(tmp_path, tone_video):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, tone_video, fps=1.0, embedder_name="hash")
    plan = {
        "video": vid,
        "intent": "dry",
        "segments": [{"start_t": 0.0, "end_t": 2.0, "reason": "测试"}],
    }
    pf = tmp_path / "plan.json"
    pf.write_text(json.dumps(plan), encoding="utf-8")
    out = tmp_path / "dry_out.mp4"
    data = _json_stdout(
        _invoke(["render", pf, "-o", out, "-w", tmp_path / "ws", "--dry-run", "--json"])
    )
    assert data["schema_version"] == 1 and data["ok"] is True and data["dry_run"]
    assert abs(data["expected_duration"] - 2.0) < 0.01
    assert not out.exists() and not (tmp_path / "dry_out_parts").exists()

    res = _invoke(["render", pf, "-o", out, "-w", tmp_path / "ws", "--dry-run"])
    assert res.exit_code == 0 and "render 预检" in res.stdout and not out.exists()

    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "video": "deadbeef0000",
                "segments": [{"start_t": 0.0, "end_t": 1.0, "reason": "x"}],
            }
        ),
        encoding="utf-8",
    )
    res = _invoke(["render", bad, "-o", out, "-w", tmp_path / "ws", "--dry-run", "--json"])
    assert res.exit_code == 1
    bad_data = json.loads(res.stdout)
    assert bad_data["ok"] is False and bad_data["errors"]
    assert not out.exists()


def test_render_json_and_flowcheck_json(tmp_path, tone_video):
    ws_dir = tmp_path / "ws"
    vid = _json_stdout(_invoke(["analyze", tone_video, "-w", ws_dir, "--json"]))[
        "video_id"
    ]
    pf = tmp_path / "plan.json"
    pf.write_text(
        json.dumps(
            {
                "video": vid,
                "segments": [{"start_t": 0.0, "end_t": 2.0, "reason": "开场"}],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "final.mp4"
    data = _json_stdout(_invoke(["render", pf, "-o", out, "-w", ws_dir, "--json"]))
    assert data["schema_version"] == 1 and data["ok"] is True
    assert Path(data["output"]).is_file()
    assert abs(data["duration"] - 2.0) < 0.3

    fc = _json_stdout(
        _invoke(["flow-check", out, "--plan", pf, "-w", ws_dir, "--json"])
    )
    assert fc["schema_version"] == 1
    assert "score" in fc and "verdict" in fc and isinstance(fc["findings"], list)


def test_fps_auto_follows_source_and_explicit(tmp_path, fast24_video):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, fast24_video, fps=1.0, embedder_name="hash")
    plan = {
        "video": vid,
        "segments": [{"start_t": 0.0, "end_t": 1.0, "reason": "x"}],
    }
    auto_out = tmp_path / "auto.mp4"
    render_plan(ws, plan, auto_out)
    assert abs(_fps_of(auto_out) - 24.0) < 0.3, "默认跟主素材 24fps，不该硬拉 30"
    thirty_out = tmp_path / "thirty.mp4"
    render_plan(ws, plan, thirty_out, out_fps=30.0)
    assert abs(_fps_of(thirty_out) - 30.0) < 0.3
    with pytest.raises(PlanError):
        render_plan(ws, plan, tmp_path / "bad.mp4", out_fps=0)


def test_fade_out_also_fades_audio(tmp_path, tone_video):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, tone_video, fps=1.0, embedder_name="hash")
    plan = {
        "video": vid,
        "fade_out": 1.0,
        "black_tail": 0.0,
        "segments": [{"start_t": 0.0, "end_t": 3.0, "reason": "整段渐隐"}],
    }
    out = tmp_path / "fade.mp4"
    render_plan(ws, plan, out)
    head = _mean_volume(out, ss=0.1, t=0.5)
    tail = _mean_volume(out, ss=2.85, t=0.08)
    assert head - tail > 10.0, f"音频应随画面渐隐（头 {head}dB 尾 {tail}dB）"


def test_snap_beats_to_music_with_offset(tmp_path, tone_video):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, tone_video, fps=1.0, embedder_name="hash")
    click = _make_click_wav(tmp_path / "click.wav")
    table = compute_beats(ws, vid)
    assert table["beats_t"] is not None  # 源视频节拍表可算（这里只用配乐节拍）
    from cutlens.beats import compute_beats_from_file

    assert len(compute_beats_from_file(str(click))["beats_t"]) >= 3

    plan = {"video": vid, "segments": [{"start_t": 0.0, "end_t": 2.05, "reason": "x"}]}
    out = tmp_path / "beat0.mp4"
    render_plan(
        ws,
        plan,
        out,
        music=click,
        music_replace=True,
        music_fade_in=0.0,
        music_fade_out=0.0,
        snap_beats=True,
        out_fps=10.0,
    )
    assert abs(_duration_of(out) - 2.0) < 0.12, "剪口应吸到配乐 2.0s 的拍点"
    conn = ws.connect()
    try:
        snaps = [e for e in EventStore(conn).fetch(limit=500) if e.step == "render.snap_beats"]
    finally:
        conn.close()
    assert snaps and snaps[-1].detail is not None
    assert snaps[-1].detail["source"] == "music" and snaps[-1].detail["moved"] == 1
    assert snaps[-1].detail["offset"] == 0.0

    plan2 = {"video": vid, "segments": [{"start_t": 0.0, "end_t": 1.03, "reason": "x"}]}
    out2 = tmp_path / "beat1.mp4"
    render_plan(
        ws,
        plan2,
        out2,
        music=click,
        music_replace=True,
        music_fade_in=0.0,
        music_fade_out=0.0,
        snap_beats=True,
        music_start=1.0,
        out_fps=10.0,
    )
    assert abs(_duration_of(out2) - 1.0) < 0.12, "配乐起点偏移后应吸到成片 1.0s 处"
    conn = ws.connect()
    try:
        snaps = [e for e in EventStore(conn).fetch(limit=500) if e.step == "render.snap_beats"]
    finally:
        conn.close()
    assert snaps[-1].detail is not None
    assert snaps[-1].detail["offset"] == 1.0 and snaps[-1].detail["beats"] == 3


# ── prep 批处理（多源一次入库） ──────────────────────────────────────


def test_prep_multi_video_one_call(tmp_path, tone_video):
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    shutil.copyfile(tone_video, a)
    shutil.copyfile(tone_video, b)
    ws_dir = tmp_path / "ws"
    data = _json_stdout(_invoke(["prep", a, b, "-w", ws_dir, "--json"]))
    assert data["schema_version"] == 1 and data["ok"] is True
    assert len(data["videos"]) == 2
    ids = [v["video_id"] for v in data["videos"]]
    assert len(set(ids)) == 2
    for v in data["videos"]:
        assert v["analyzed"] is True and v["shots"] >= 1 and v["audio_clips"] >= 1
        assert Path(v["frames_dir"]).is_dir()

    again = _json_stdout(_invoke(["prep", a, "-w", ws_dir, "--json"]))
    assert again["videos"][0]["analyzed"] is False, "已入库的视频不应重复分析"

    res = _invoke(["prep", a, tmp_path / "missing.mp4", "-w", ws_dir, "--json"])
    assert res.exit_code == 1
    partial = json.loads(res.stdout)
    assert partial["ok"] is False and len(partial["videos"]) == 1 and partial["errors"]

    txt = _invoke(["prep", a, "-w", ws_dir])
    assert txt.exit_code == 0 and "下一步" in txt.stdout


# ── polish / score / auto 的 --json ──────────────────────────────────


def test_polish_score_auto_json(tmp_path, two_color_video):
    ws_dir = tmp_path / "ws"
    vid = _json_stdout(_invoke(["analyze", two_color_video, "-w", ws_dir, "--json"]))[
        "video_id"
    ]
    plan = {
        "video": vid,
        "segments": [
            {"start_t": 0.0, "end_t": 1.9, "reason": "红"},
            {"start_t": 2.1, "end_t": 3.9, "reason": "蓝"},
        ],
    }
    pf = tmp_path / "plan.json"
    pf.write_text(json.dumps(plan), encoding="utf-8")
    pol = _json_stdout(_invoke(["polish", pf, "-w", ws_dir, "--json"]))
    assert pol["schema_version"] == 1 and pol["rows"]
    assert "suggest" in pol["rows"][0]
    sc = _json_stdout(_invoke(["score", pf, "-w", ws_dir, "--json"]))
    assert sc["schema_version"] == 1 and "score" in sc and "verdict" in sc

    auto = _json_stdout(_invoke(["auto", two_color_video, "-w", ws_dir, "--json"]))
    assert auto["schema_version"] == 1 and auto["plan_path"]
    assert Path(auto["plan_path"]).is_file()
    assert auto["plan"]["segments"]
