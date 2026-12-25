"""镜头表 + 成片渲染端到端。无 ffmpeg 时跳过。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from cutlens.analyze import analyze_video
from cutlens.events import EventStore
from cutlens.render import PlanError, load_plan, render_plan
from cutlens.shots import build_shot_table, format_shot_table_md
from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace


@pytest.fixture()
def fixture_video(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path / "red_blue.mp4"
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
            "color=c=red:s=320x240:d=3:r=10",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=3:r=10",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return out


def test_shot_table(tmp_path, fixture_video):
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, fixture_video, fps=1.0, embedder_name="hash")
    table = build_shot_table(ws, video_id)

    assert table["frame_count"] >= 5
    assert table["shots"], "应聚出至少一个镜头段"
    assert table["scene_boundaries_t"], "红蓝切换应检出镜头切换点"
    md = format_shot_table_md(table)
    assert "镜头段" in md and "可用素材" in md


def test_render_with_transition(tmp_path, fixture_video):

    from cutlens.assets import import_assets

    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, fixture_video, fps=1.0, embedder_name="hash")

    # 造一个转场素材（橙色小视频）
    ffmpeg, _ = require_ffmpeg()
    trans_src = tmp_path / "trans_src"
    trans_src.mkdir()
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=orange:s=320x240:d=1:r=10",
            str(trans_src / "wipe.mp4"),
        ],
        check=True,
        capture_output=True,
    )
    assets = import_assets(ws, trans_src, kind="transition", recursive=True)
    asset_id = assets[0].id

    plan = {
        "video": video_id,
        "intent": "红蓝各留一段，中间加转场",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "红场",
                "transition_after": asset_id,
            },
            {"start_t": 4.0, "end_t": 5.0, "reason": "蓝场"},
        ],
    }
    out = tmp_path / "final.mp4"
    made = render_plan(ws, plan, out, transition_duration=0.5)
    assert made.is_file() and made.stat().st_size > 0

    # 成片时长 ≈ 1.0 + 0.5 + 1.0
    _, ffprobe = require_ffmpeg()
    probe = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dur = float(json.loads(probe.stdout)["format"]["duration"])
    assert 2.0 <= dur <= 3.2, f"成片时长异常：{dur}"

    # 过程事件写入
    conn = ws.connect()
    try:
        steps = [e.step for e in EventStore(conn).fetch()]
    finally:
        conn.close()
    assert "render.start" in steps and "render.done" in steps
    assert "render.transition" in steps


def test_plan_validation(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"segments": []}), encoding="utf-8")
    with pytest.raises(PlanError):
        load_plan(bad)

    bad2 = tmp_path / "bad2.json"
    bad2.write_text(
        json.dumps({"segments": [{"start_t": 5, "end_t": 1}]}), encoding="utf-8"
    )
    with pytest.raises(PlanError):
        load_plan(bad2)


def test_shot_table_needs_analyze(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    with pytest.raises(KeyError):
        build_shot_table(ws, "deadbeef0000")


def test_plan_with_bom_loads(tmp_path):
    """PowerShell 写出的 BOM 头不能崩 lint/render（产品#1）。"""
    p = tmp_path / "bom.json"
    payload = json.dumps(
        {"segments": [{"start_t": 0, "end_t": 1, "reason": "x"}]}
    ).encode("utf-8")
    p.write_bytes(b"\xef\xbb\xbf" + payload)  # UTF-8 BOM
    plan = load_plan(p)
    assert plan["segments"][0]["reason"] == "x"


# ── P2: render --music（BGM 混入） ──────────────────────────────────────


def _make_audio(path: Path, seconds: float = 2.0, freq: float = 440.0) -> Path:
    ffmpeg, _ = require_ffmpeg()
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:duration={seconds}:sample_rate=44100",
            "-ac",
            "2",
            "-ar",
            "44100",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def _make_video_with_audio(tmp_path: Path) -> Path:
    ffmpeg, _ = require_ffmpeg()
    out = tmp_path / "tone_video.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=320x240:d=2:r=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:duration=2:sample_rate=44100",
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
        ],
        check=True,
        capture_output=True,
    )
    return out


def _probe_json(path: Path) -> dict:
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


def _music_plan(video_id: str, end_t: float = 2.0) -> dict:
    return {
        "video": video_id,
        "intent": "bgm 测试",
        "segments": [{"start_t": 0.0, "end_t": end_t, "reason": "测试段"}],
    }


def test_render_music_mix_long_bgm_cut_to_film(tmp_path, fixture_video):
    """BGM 比成片长：按成片时长截断（不拉长成片），叠加模式写 render.music 事件。"""
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, fixture_video, fps=1.0, embedder_name="hash")
    bgm_long = _make_audio(tmp_path / "bgm_long.wav", seconds=8.0)
    out = tmp_path / "final_mixed.mp4"
    render_plan(
        ws,
        _music_plan(video_id),
        out,
        music=bgm_long,
        music_volume=1.0,
        music_fade_in=0.0,
        music_fade_out=0.0,
    )
    dur = float(_probe_json(out)["format"]["duration"])
    assert 1.8 <= dur <= 2.3, f"BGM 更长时成片时长应被画面定在 ~2s，实际 {dur}"
    assert _mean_volume(out) > -45, "混入 BGM 后音频不应是静音"

    conn = ws.connect()
    try:
        events = EventStore(conn).fetch()
    finally:
        conn.close()
    music_events = [e for e in events if e.step == "render.music"]
    assert music_events, "应发 render.music 事件"
    d = music_events[0].detail
    assert d is not None
    assert d["replace"] is False
    assert d["volume"] == 1.0
    assert any(e.step == "render.done" for e in events)


def test_render_music_short_bgm_padded_silence(tmp_path, fixture_video):
    """BGM 比成片短：尾部静音补齐（不循环、不缩短），替换模式音量仍生效。"""
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, fixture_video, fps=1.0, embedder_name="hash")
    bgm_short = _make_audio(tmp_path / "bgm_short.wav", seconds=0.6)
    out = tmp_path / "final_short.mp4"
    render_plan(
        ws,
        _music_plan(video_id),
        out,
        music=bgm_short,
        music_volume=0.8,
        music_fade_in=0.0,
        music_fade_out=0.0,
        music_replace=True,
    )
    info = _probe_json(out)
    dur = float(info["format"]["duration"])
    assert 1.8 <= dur <= 2.3, f"BGM 短于成片时不能把成片缩短，实际 {dur}"
    audio_streams = [s for s in info["streams"] if s.get("codec_type") == "audio"]
    assert audio_streams, "成片应有音频流"
    assert float(audio_streams[0]["duration"]) >= 1.8, "音频应静音补齐到成片结尾"
    assert _mean_volume(out, ss=0.05, t=0.45) > -45, "前 0.6s 应有 BGM 声"
    assert _mean_volume(out, ss=1.0, t=0.8) < -70, "BGM 结束后的尾部应为静音补齐"


def test_render_music_fade_out_anchored_to_film_end(tmp_path, fixture_video):
    """淡出必须锚定成片结尾（不是音乐长度）：长 BGM 下成片末尾应明显衰减。"""
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, fixture_video, fps=1.0, embedder_name="hash")
    bgm_long = _make_audio(tmp_path / "bgm_long.wav", seconds=8.0)
    out = tmp_path / "final_fade.mp4"
    render_plan(
        ws,
        _music_plan(video_id),
        out,
        music=bgm_long,
        music_volume=1.0,
        music_fade_in=0.0,
        music_fade_out=1.0,
        music_replace=True,
    )
    head = _mean_volume(out, ss=0.1, t=0.3)
    tail = _mean_volume(out, ss=1.86, t=0.1)
    assert head > -30, f"成片前段应保持 BGM 电平：{head}"
    assert head - tail > 10, f"淡出应锚定成片结尾使尾段衰减：head {head} tail {tail}"


def test_render_music_volume_only_touches_bgm(tmp_path):
    """叠加模式 --music-volume 只作用 BGM 轨、原声不动；replace 时 volume 仍生效。"""
    ws = Workspace(tmp_path / "ws").ensure()
    tone_video = _make_video_with_audio(tmp_path)
    video_id = analyze_video(ws, tone_video, fps=1.0, embedder_name="hash")
    bgm = _make_audio(tmp_path / "bgm.wav", seconds=3.0, freq=440.0)
    plan = _music_plan(video_id)

    base = tmp_path / "base.mp4"
    render_plan(ws, plan, base)
    v_base = _mean_volume(base)

    muted = tmp_path / "muted_bgm.mp4"
    render_plan(
        ws, plan, muted, music=bgm, music_volume=0.0, music_fade_in=0.0, music_fade_out=0.0
    )
    v_muted = _mean_volume(muted)

    louder = tmp_path / "loud_bgm.mp4"
    render_plan(
        ws, plan, louder, music=bgm, music_volume=1.0, music_fade_in=0.0, music_fade_out=0.0
    )
    v_louder = _mean_volume(louder)

    assert abs(v_muted - v_base) < 2.0, (
        f"BGM 音量 0 时原声应不变：base {v_base} muted {v_muted}"
    )
    assert v_louder > v_muted + 1.5, (
        f"BGM 音量 1.0 应抬总电平：muted {v_muted} louder {v_louder}"
    )


def test_render_music_cli_options_and_event(tmp_path, fixture_video):
    from typer.testing import CliRunner

    from cutlens.cli import app

    ws_dir = tmp_path / "ws"
    ws = Workspace(ws_dir).ensure()
    video_id = analyze_video(ws, fixture_video, fps=1.0, embedder_name="hash")
    bgm = _make_audio(tmp_path / "bgm.wav", seconds=4.0)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(_music_plan(video_id), ensure_ascii=False), encoding="utf-8"
    )
    out = tmp_path / "cli_out.mp4"
    res = CliRunner().invoke(
        app,
        [
            "render",
            str(plan_file),
            "-o",
            str(out),
            "-w",
            str(ws_dir),
            "--music",
            str(bgm),
            "--music-volume",
            "0.25",
            "--music-fade-in",
            "0.2",
            "--music-fade-out",
            "0.4",
            "--music-start",
            "0.5",
            "--music-replace",
        ],
    )
    assert res.exit_code == 0, res.output
    assert out.is_file()
    assert "BGM：" in res.output and "替换原声" in res.output

    conn = ws.connect()
    try:
        events = EventStore(conn).fetch()
    finally:
        conn.close()
    ev = next(e for e in events if e.step == "render.music")
    assert ev.detail is not None
    assert ev.detail["volume"] == 0.25
    assert ev.detail["fade_in"] == 0.2
    assert ev.detail["fade_out"] == 0.4
    assert ev.detail["start"] == 0.5
    assert ev.detail["replace"] is True
    assert ev.detail["music"].endswith("bgm.wav")


def test_render_music_asset_id_and_missing(tmp_path, fixture_video):
    from typer.testing import CliRunner

    from cutlens.assets import import_assets
    from cutlens.cli import app

    ws_dir = tmp_path / "ws"
    ws = Workspace(ws_dir).ensure()
    video_id = analyze_video(ws, fixture_video, fps=1.0, embedder_name="hash")
    music_dir = tmp_path / "music_src"
    music_dir.mkdir()
    _make_audio(music_dir / "bgm.wav", seconds=3.0)
    assets = import_assets(ws, music_dir, kind="music")
    assert assets and assets[0].kind == "music"

    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(_music_plan(video_id), ensure_ascii=False), encoding="utf-8"
    )
    out = tmp_path / "asset_out.mp4"
    res = CliRunner().invoke(
        app,
        [
            "render",
            str(plan_file),
            "-o",
            str(out),
            "-w",
            str(ws_dir),
            "--music",
            assets[0].id,
        ],
    )
    assert res.exit_code == 0, res.output
    assert out.is_file()

    bad = CliRunner().invoke(
        app,
        [
            "render",
            str(plan_file),
            "-o",
            str(out),
            "-w",
            str(ws_dir),
            "--music",
            "no-such-bgm.mp3",
        ],
    )
    assert bad.exit_code != 0
    assert "BGM 找不到" in bad.output
