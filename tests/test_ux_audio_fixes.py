"""批次 3：默认温和响度均衡 + --no-audio-normalize + BGM 不被压 + 5 个毛刺修复。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.events import EventStore
from cutlens.flowcheck import flow_check
from cutlens.render import _encode_cmd, render_plan
from cutlens.shots import build_shot_table, format_shot_table_md
from cutlens.workspace import Workspace

runner = CliRunner()


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-500:]


def _invoke(args: Sequence[object]):
    return runner.invoke(app, [str(a) for a in args])


def _make_tone_video(path: Path, *, color: str = "green", volume: float = 1.0) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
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
            f"color=c={color}:s=320x240:d=2:r=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2:sample_rate=44100",
            "-af",
            f"volume={volume}",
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
            str(path),
        ]
    )
    return path


def _mean_volume(path: Path) -> float:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-vn",
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    m = re.search(r"mean_volume:\s*(-?[\d.]+)\s*dB", proc.stderr)
    assert m, proc.stderr[-300:]
    return float(m.group(1))


@pytest.fixture()
def quiet_and_loud(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    a = _make_tone_video(tmp_path / "quiet.mp4", color="green", volume=1.0)
    b = _make_tone_video(tmp_path / "loud.mp4", color="blue", volume=4.0)
    va = analyze_video(ws, a, fps=1.0, embedder_name="hash")
    vb = analyze_video(ws, b, fps=1.0, embedder_name="hash")
    plan = {
        "segments": [
            {"video": va, "start_t": 0.0, "end_t": 1.5, "reason": "安静段"},
            {"video": vb, "start_t": 0.0, "end_t": 1.5, "reason": "突然变响段"},
        ]
    }
    return ws, plan


def test_default_audio_normalize_removes_jump(tmp_path, quiet_and_loud):
    ws, plan = quiet_and_loud
    out = tmp_path / "norm_on.mp4"
    render_plan(ws, plan, out, out_fps=10.0)
    cuts = json.loads((tmp_path / "norm_on.mp4.cuts.json").read_text(encoding="utf-8"))
    info = cuts["audio_normalize"]
    assert info["enabled"] is True and info["applied"] is True
    assert info["seam_fade_ms"] == 50
    assert info["seams_adjusted"] == 1

    rep_on = flow_check(out, plan=plan, recipe_name="high-energy", jump_db=3.0)
    a1_on = [f for f in rep_on["findings"] if f["rule"] == "A1"]
    assert len(a1_on) <= 1, f"默认均衡后 >3dB 跳变应 ≤1 处：{a1_on}"
    assert len(a1_on) == 0, a1_on

    off = tmp_path / "norm_off.mp4"
    render_plan(ws, plan, off, out_fps=10.0, audio_normalize=False)
    cuts_off = json.loads(
        (tmp_path / "norm_off.mp4.cuts.json").read_text(encoding="utf-8")
    )
    info_off = cuts_off["audio_normalize"]
    assert info_off["enabled"] is False and info_off["applied"] is False
    assert info_off["seams_adjusted"] == 0
    assert "no-audio-normalize" in str(info_off["skipped_reason"])

    rep_off = flow_check(off, plan=plan, recipe_name="high-energy", jump_db=3.0)
    a1_off = [f for f in rep_off["findings"] if f["rule"] == "A1"]
    assert len(a1_off) == 1, "关闭均衡后应复现响度跳变"
    assert a1_off[0]["t"] == 1.5

    conn = ws.connect()
    try:
        events = [e for e in EventStore(conn).fetch() if e.step == "render.audio_normalize"]
    finally:
        conn.close()
    assert len(events) == 2
    assert events[-2].detail is not None and events[-2].detail["applied"] is True
    assert events[-1].detail is not None and events[-1].detail["enabled"] is False


def test_seam_edge_fades_in_encode_cmd(tmp_path):
    cmd = _encode_cmd(
        Path("src.mp4"),
        0.0,
        2.0,
        tmp_path / "o.mp4",
        src_has_audio=True,
        seam_fade_in=0.05,
        seam_fade_out=0.05,
    )
    af = cmd[cmd.index("-af") + 1]
    assert "afade=t=in:st=0:d=0.050" in af
    assert "afade=t=out:st=1.950:d=0.050" in af
    # 无音轨源不加音频短淡（合成静音，无爆音可淡）
    cmd2 = _encode_cmd(
        Path("src.mp4"),
        0.0,
        2.0,
        tmp_path / "o2.mp4",
        src_has_audio=False,
        seam_fade_in=0.05,
        seam_fade_out=0.05,
    )
    assert "-af" not in cmd2


def test_cli_no_audio_normalize_and_json(tmp_path, quiet_and_loud):
    ws, plan = quiet_and_loud
    pf = tmp_path / "plan.json"
    pf.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "cli_off.mp4"
    res = _invoke(
        ["render", pf, "-o", out, "-w", ws.root, "--no-audio-normalize", "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    cuts = json.loads(
        (tmp_path / "cli_off.mp4.cuts.json").read_text(encoding="utf-8")
    )
    assert cuts["audio_normalize"]["enabled"] is False

    out2 = tmp_path / "cli_on.mp4"
    res2 = _invoke(["render", pf, "-o", out2, "-w", ws.root, "--json"])
    assert res2.exit_code == 0, res2.output
    cuts2 = json.loads(
        (tmp_path / "cli_on.mp4.cuts.json").read_text(encoding="utf-8")
    )
    assert cuts2["audio_normalize"]["enabled"] is True
    assert cuts2["audio_normalize"]["applied"] is True


def test_music_replace_does_not_touch_bgm(tmp_path, quiet_and_loud):
    ws, _plan = quiet_and_loud
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    bgm = tmp_path / "bgm.wav"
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
            "sine=frequency=660:duration=2:sample_rate=44100",
            "-ac",
            "2",
            "-ar",
            "44100",
            str(bgm),
        ]
    )
    vi = _run_analyze(ws, tmp_path)
    plan = {"video": vi, "segments": [{"start_t": 0.0, "end_t": 1.5, "reason": "x"}]}
    out_default = tmp_path / "replace_on.mp4"
    render_plan(
        ws,
        plan,
        out_default,
        music=bgm,
        music_replace=True,
        music_volume=0.8,
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    out_off = tmp_path / "replace_off.mp4"
    render_plan(
        ws,
        plan,
        out_off,
        music=bgm,
        music_replace=True,
        music_volume=0.8,
        music_fade_in=0.0,
        music_fade_out=0.0,
        audio_normalize=False,
    )
    cuts_on = json.loads(
        (tmp_path / "replace_on.mp4.cuts.json").read_text(encoding="utf-8")
    )
    info = cuts_on["audio_normalize"]
    assert info["enabled"] is True
    assert info["applied"] is False, "--music-replace 时原声轨被丢弃，不跑/不压 BGM"
    assert "music-replace" in str(info["skipped_reason"])
    v_on = _mean_volume(out_default)
    v_off = _mean_volume(out_off)
    assert abs(v_on - v_off) < 0.4, f"BGM 不应被均衡改变：{v_on} vs {v_off}"
    assert v_on > -40, "替换后应仍有 BGM 声"


def _run_analyze(ws: Workspace, tmp_path: Path) -> str:
    tone = _make_tone_video(tmp_path / "src_single.mp4", volume=1.0)
    return analyze_video(ws, tone, fps=1.0, embedder_name="hash")


# ── 毛刺 ──────────────────────────────────────────────────────────────


def test_beats_bare_mp3_actionable_error(tmp_path):
    res = _invoke(["beats", tmp_path / "bgm.mp3", "-w", tmp_path / "ws"])
    assert res.exit_code == 1
    out = res.output
    assert "音频未入索引" in out
    assert "asset import" in out and "-k music" in out
    assert "或传已入库视频" in out

    # 普通不存在视频仍走原错误
    res2 = _invoke(["beats", "nosuch_video_xyz", "-w", tmp_path / "ws"])
    assert res2.exit_code == 1
    assert "节拍分析失败" in res2.output


def test_bare_switch_with_value_reports_usage_error(tmp_path):
    for args in (
        ["render", "p.json", "--snap-beats", "true"],
        ["render", "p.json", "--snap-motion", "true"],
        ["render", "p.json", "--music-replace", "1"],
        ["render", "p.json", "--snap-beats=true"],
    ):
        res = _invoke(args)
        assert res.exit_code == 2, (args, res.exit_code, res.output)
        assert "纯开关" in res.output and "不带值" in res.output, res.output
    # 正确的纯开关仍进入正常流程（缺计划 → 退出码 1 的业务错误，不是用法错）
    ok = _invoke(["render", tmp_path / "missing.json", "--snap-beats", "-w", tmp_path / "ws"])
    assert ok.exit_code == 1 and "计划文件不存在" in ok.output


def test_missing_workspace_hint_on_stderr(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = _invoke(["status", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    default_ws = str((tmp_path / "cutlens-ws").resolve())
    assert data["workspace"] == default_ws
    assert "提示：未指定 -w/--workspace" in res.stderr
    assert default_ws in res.stderr

    explicit = _invoke(["status", "--json", "-w", tmp_path / "other"])
    assert explicit.exit_code == 0
    assert "提示：未指定 -w" not in explicit.stderr


def test_shots_rep_frame_shows_seconds(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    video = _make_tone_video(tmp_path / "shot_src.mp4")
    vid = analyze_video(ws, video, fps=1.0, embedder_name="hash")
    table = build_shot_table(ws, vid)
    md = format_shot_table_md(table)
    m = re.search(r"代表帧 (\S+) @ (\d+\.\d)s", md)
    assert m, md[:500]
    assert m.group(1).startswith("frame_")
    shot = table["shots"][0]
    assert shot["rep_frame_t"] == round(float(shot["start_t"]), 3)
    # JSON 同步带秒数
    res = _invoke(["shots", vid, "-w", ws.root, "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert "rep_frame_t" in data["shots"][0]
