"""批次 2（牌 1）：成片验收页后端 /api/review + 前端七要素静态回归。"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cutlens.analyze import analyze_video
from cutlens.render import render_plan
from cutlens.review import _build_snaps, build_review
from cutlens.web.server import create_app
from cutlens.workspace import Workspace


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-500:]


def _make_tone_video(path: Path, seconds: float) -> Path:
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
            f"color=c=green:s=320x240:d={seconds}:r=10",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}:sample_rate=44100",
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


def _make_click_wav(path: Path, beats=(1.0, 2.0, 3.0), length: float = 4.0) -> Path:
    sr = 44100
    y = np.zeros(int(sr * length), dtype=np.float32)
    for b in beats:
        i = int(b * sr)
        m = int(0.06 * sr)
        tt = np.arange(m, dtype=np.float32) / sr
        y[i : i + m] += 0.8 * np.sin(2 * np.pi * 880 * tt)
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return path


@pytest.fixture()
def long_tone(tmp_path):
    return _make_tone_video(tmp_path / "tone6.mp4", 6.0)


def test_review_api_seven_elements_and_recipe_switch(tmp_path, long_tone):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, long_tone, fps=1.0, embedder_name="hash")
    plan = {
        "video": vid,
        "intent": "验收页测试",
        "segments": [{"start_t": 0.0, "end_t": 5.5, "reason": "长镜头测试拖沓"}],
    }
    pf = tmp_path / "plan_review.json"
    pf.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "final_review.mp4"
    render_plan(ws, plan, out, out_fps=10.0, plan_path=pf)
    assert (tmp_path / "final_review.mp4.cuts.json").is_file()

    client = TestClient(create_app(ws))
    res = client.get("/api/review", params={"recipe": "high-energy"})
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["schema_version"] == 1 and data["ok"] is True

    # 1) 播放器 + 成片信息
    assert data["out"]["name"] == "final_review.mp4"
    assert data["out"]["duration"] > 5.0
    assert data["out"]["url"].startswith("/api/review/video?out=")
    vid_res = client.get(data["out"]["url"])
    assert vid_res.status_code == 200
    assert vid_res.headers["content-type"].startswith("video/mp4")
    assert len(vid_res.content) > 1000

    # 2) 分段色块时间轴：来源/源区间/出片区间/时长/reason/同源颜色
    segs = [p for p in data["timeline"] if p["type"] == "seg"]
    assert len(segs) == 1
    seg = segs[0]
    assert seg["seg"] == 1 and seg["source_name"] == "tone6.mp4"
    assert seg["src_start_t"] == 0.0 and seg["src_end_t"] == 5.5
    assert seg["out_start"] == 0.0 and abs(seg["out_end"] - 5.5) < 0.01
    assert seg["reason"] == "长镜头测试拖沓"
    assert seg["color"].startswith("#")

    # 4) 高燃配方把 5.5s 长镜头标拖沓；切温情叙事重评只改评分不改片
    high_f = data["flow"]["findings"]
    assert any(f["kind"] == "pace" and f["rule"] == "A2" for f in high_f)
    assert data["flow"]["recipe_name"] == "high-energy"
    assert data["recipe"]["title"] == "高燃卡点"
    assert {r["name"] for r in data["recipes"]} >= {"high-energy", "warm-story"}
    warm_res = client.get("/api/review", params={"recipe": "warm-story"})
    assert warm_res.status_code == 200
    warm = warm_res.json()
    assert warm["out"]["path"] == data["out"]["path"]
    assert warm["flow"]["recipe_name"] == "warm-story"
    assert warm["recipe"]["title"] == "温情叙事"
    assert not any(f["kind"] == "pace" for f in warm["flow"]["findings"])
    assert warm["flow"]["score"] > data["flow"]["score"]
    assert warm["cuts"]["parts"] == data["cuts"]["parts"]

    # 5) 账单一行
    bill = data["bill"]
    assert "读图 " in bill["line"] and "帧" in bill["line"]
    assert "本地计算 0 token" in bill["line"]
    assert "估算省" in bill["line"] and "对比直接喂视频" in bill["line"]
    assert bill["local_tokens"] == 0

    # 6) 挪刀建议卡（v1 只展示，can_apply=False）
    assert data["moves_error"] is None
    assert data["moves"], "应给出每刀建议"
    for m in data["moves"]:
        assert m["can_apply"] is False
        assert ("移" in m["line"]) or ("保持原位" in m["line"])
        assert "不顺分" in m["line"]
        assert isinstance(m["out_t"], (int, float))

    # 7) 下一步
    ids = {n["id"] for n in data["next"]}
    assert ids == {"replan", "recipe", "close"}
    replan = next(n for n in data["next"] if n["id"] == "replan")
    assert Path(replan["plan_path"]) == pf.resolve()
    assert "cutlens render" in replan["hint"]

    # 旧 cuts 兜底字段：beats/snaps 空列表不炸
    assert data["beats_film"] == [] and data["snaps"] == []


def test_review_errors_for_bad_recipe_and_missing_render(tmp_path, long_tone):
    ws = Workspace(tmp_path / "ws").ensure()
    client = TestClient(create_app(ws))
    assert client.get("/api/review", params={"recipe": "no-such"}).status_code == 400
    assert client.get("/api/review").status_code == 404

    vid = analyze_video(ws, long_tone, fps=1.0, embedder_name="hash")
    plan = {
        "video": vid,
        "segments": [{"start_t": 0.0, "end_t": 1.5, "reason": "x"}],
    }
    out = tmp_path / "small.mp4"
    render_plan(ws, plan, out, out_fps=10.0)
    client2 = TestClient(create_app(ws))
    assert client2.get("/api/review", params={"recipe": "no-such"}).status_code == 400
    assert client2.get("/api/review", params={"out": "nope.mp4"}).status_code == 404
    assert client2.get("/api/review/video", params={"out": "nope.mp4"}).status_code == 404


def test_review_cuts_v2_snaps_beats_music(tmp_path):
    tone = _make_tone_video(tmp_path / "tone3.mp4", 3.0)
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, tone, fps=1.0, embedder_name="hash")
    click = _make_click_wav(tmp_path / "click.wav")
    plan = {
        "video": vid,
        "segments": [{"start_t": 0.0, "end_t": 1.03, "reason": "卡点"}],
    }
    out = tmp_path / "snap_review.mp4"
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
    data = build_review(ws)
    assert data["cuts"]["schema_version"] == 3
    assert data["snaps"], "cuts v2 的 snaps 应进入时间轴数据"
    sn = data["snaps"][0]
    assert sn["seg"] == 1 and sn["cut"] == "seam_after"
    assert sn["status"] == "snapped"
    assert abs(sn["before"] - 1.03) < 1e-6 and abs(sn["after"] - 1.0) < 1e-6
    assert sn["label"] == "1.03→1.00"
    assert abs(sn["out_before"] - 1.03) < 1e-6
    assert abs(sn["out_after"] - 1.0) < 1e-6
    assert abs(sn["out_t"] - 1.0) < 1e-6
    assert sn["reason_text"] == "配乐节拍"
    assert data["beats_film"], "配乐要输出 beats_film 刻度"
    assert data["music"] and data["music"]["name"] == "click.wav"
    assert data["music"]["replace"] is True
    assert data["music_offset"] == 1.0


def test_review_abandoned_snap_mapping_unit():
    snaps = _build_snaps(
        [
            {
                "seg": 1,
                "cut": "seam_after",
                "before": 0.2,
                "candidate": 0.13,
                "after": 0.2,
                "shift": 0.0,
                "candidate_shift": -0.07,
                "status": "abandoned",
                "reason": "吸附后越界或段长不足，放弃吸附（保持原剪点）",
            },
            {
                "seg": 2,
                "cut": "start",
                "before": 1.93,
                "candidate": 1.9,
                "after": 1.9,
                "shift": -0.03,
                "candidate_shift": -0.03,
                "status": "snapped",
                "reason": "snap",
            },
        ],
        [(0.0, 0.2), (0.2, 1.5)],
    )
    abandoned = snaps[0]
    assert abandoned["status"] == "abandoned"
    assert abandoned["out_t"] == 0.2 and abandoned["out_before"] == 0.2
    assert abandoned["out_after"] == 0.2
    assert "越界" in abandoned["reason_text"]
    src = snaps[1]
    assert src["status"] == "snapped"
    assert src["label"] == "1.93→1.90"
    assert src["reason_text"] == "源节拍/静止点"
    assert src["out_t"] == 0.2 and src["out_before"] == 0.2  # 源剪口映射到成片段起点

    # 成片里夹着转场：段 2 的真实接缝在 8.5s，而不是只按段时长累计的 7.5s
    rows = _build_snaps(
        [
            {
                "seg": 2,
                "cut": "seam_after",
                "before": 7.53,
                "candidate": 7.5,
                "after": 7.5,
                "shift": -0.03,
                "candidate_shift": -0.03,
                "status": "snapped",
                "reason": "music",
            }
        ],
        [(0.0, 1.53), (2.53, 8.5)],
    )
    assert rows[0]["out_after"] == 8.5 and rows[0]["out_t"] == 8.5
    assert rows[0]["out_before"] == 8.53
    assert rows[0]["label"] == "8.53→8.50"


def test_review_frontend_has_all_seven_elements(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    client = TestClient(create_app(ws))
    html = client.get("/").text
    js = client.get("/static/app.js").text
    css = client.get("/static/style.css").text
    for dom_id in (
        "review-overlay",
        "review-player",
        "review-timeline",
        "review-recipe",
        "review-recipe-badge",
        "review-flow",
        "review-bill",
        "review-moves",
        "review-next",
        "open-review-btn",
        "review-close-btn",
    ):
        assert f'id="{dom_id}"' in html, dom_id
    for label in (
        "成片验收",
        "质检配方",
        "分段时间轴",
        "流畅度质检",
        "挪刀建议",
        "下一步",
    ):
        assert label in html
    for token in (
        "/api/review",
        "render.done",
        "openReview(null)",
        "rv-snap-before",
        "rv-snap-after",
        "rv-snap-abandoned",
        "rv-jump-line",
        "rv-pace",
        "rv-beat",
        "rv-bgm-bar",
        "采纳并重渲",
        "reviewRecipeEl.value",
        "keepVideo: true",
    ):
        assert token in js, token
    for token in (
        ".review-overlay.hidden",
        ".rv-snap-before",
        ".rv-snap-after",
        ".rv-snap-abandoned",
        ".rv-pace",
        ".rv-jump-line",
        ".rv-bgm-bar",
        ".rv-adopt",
    ):
        assert token in css, token


def test_review_plain_plan_without_overlap_keeps_legacy_shape(tmp_path, long_tone):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, long_tone, fps=1.0, embedder_name="hash")
    plan = {
        "video": vid,
        "segments": [
            {"start_t": 0.0, "end_t": 1.0, "reason": "x"},
            {"start_t": 1.0, "end_t": 2.0, "reason": "y"},
        ],
    }
    pf = ws.root / "plan_plain.json"
    pf.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "plain.mp4"
    render_plan(ws, plan, out, out_fps=10.0, plan_path=pf)
    data = build_review(ws)
    assert data["cuts"]["overlaps"] == [] and data["cuts"]["effects"] == []
    assert data["overlaps"] == [] and data["effects"] == []
    assert all(r["type"] == "seg" for r in data["timeline"])
    for row in data["timeline"]:
        assert "effects" not in row
        assert "src_main_start_t" not in row and "src_main_end_t" not in row

    # 没有 cuts.json 时按 plan 推导的 parts 与实渲一致
    cuts_path = Path(str(out) + ".cuts.json")
    backup = cuts_path.read_text(encoding="utf-8")
    cuts_path.unlink()
    try:
        derived = build_review(ws)
    finally:
        cuts_path.write_text(backup, encoding="utf-8")
    assert derived["cuts"]["parts"] == data["cuts"]["parts"]
    assert derived["cuts"]["seams_out"] == data["cuts"]["seams_out"]
