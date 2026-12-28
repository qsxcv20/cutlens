"""第 11 批：review / flow-check / qc 对重叠转场与段内 effects 的感知。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.assets import import_assets
from cutlens.cli import app
from cutlens.flowcheck import flow_check
from cutlens.render import dry_run_plan, render_plan
from cutlens.review import (
    _derive_parts,
    _derive_parts_manual,
    _flow_with_timeline,
    build_review,
)
from cutlens.workspace import Workspace

_FFMPEG = shutil.which("ffmpeg")
if not _FFMPEG:
    pytest.skip("本机没有 ffmpeg", allow_module_level=True)
FFMPEG: str = _FFMPEG
runner = CliRunner()


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-800:]


def _make_color_video(
    path: Path,
    color: str,
    *,
    duration: float = 1.5,
    fps: int = 10,
    size: tuple[int, int] = (160, 90),
    volume: float = 1.0,
) -> Path:
    w, h = size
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
            f"color=c={color}:s={w}x{h}:r={fps}:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={duration}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            f"volume={volume}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-shortest",
            str(path),
        ]
    )
    return path


def test_derive_parts_matches_dry_run_overlap_effects_black_tail(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_color_video(tmp_path / "src.mp4", "red", duration=2.0)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    mask_fx = {
        "type": "mask_focus",
        "start_t": 0.0,
        "end_t": 0.4,
        "params": {"shape": "circle", "width": 0.5, "outside_opacity": 0.2},
    }
    plan = {
        "video": vid,
        "black_tail": 0.4,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "A",
                "transition_after": {"overlap": 0.4, "effect": "dissolve"},
            },
            {"start_t": 0.0, "end_t": 1.0, "reason": "B"},
            {"start_t": 0.0, "end_t": 0.8, "reason": "C", "effects": [mask_fx]},
        ],
    }
    rep = dry_run_plan(ws, plan, tmp_path / "out.mp4")
    assert rep["ok"], rep["errors"]
    assert [p["type"] for p in rep["parts"]] == [
        "seg",
        "overlap",
        "seg",
        "seg",
        "black",
    ]
    expected = [{"type": p["type"], "dur": p["dur"]} for p in rep["parts"]]
    derived = _derive_parts(ws, plan)
    assert derived == expected
    assert [round(p["dur"], 3) for p in derived] == [0.6, 0.4, 0.6, 0.8, 0.4]

    # 段内 effects 只改画面，不改 parts 顺序与时长
    plan_no_fx = {
        **plan,
        "segments": [
            {k: v for k, v in s.items() if k != "effects"} for s in plan["segments"]
        ],
    }
    assert _derive_parts(ws, plan_no_fx) == derived

    # 无索引/无 fps 的手工回退路径仍按同一顺序与净重叠时长推导
    manual = _derive_parts_manual(ws, plan)
    assert [p["type"] for p in manual] == [
        "seg",
        "overlap",
        "seg",
        "seg",
        "black",
    ]
    assert [round(p["dur"], 3) for p in manual] == [0.6, 0.4, 0.6, 0.8, 0.4]


def test_derive_parts_legacy_string_transition_asset(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_color_video(tmp_path / "src.mp4", "red", duration=1.2)
    trans_src = _make_color_video(tmp_path / "fade.mp4", "white", duration=0.4)
    vid = analyze_video(ws, src, fps=1.0, embedder_name="hash")
    asset = import_assets(ws, trans_src, kind="transition")[0]
    plan = {
        "video": vid,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 1.0,
                "reason": "A",
                "transition_after": asset.id,
            },
            {"start_t": 0.0, "end_t": 1.0, "reason": "B"},
        ],
    }
    rep = dry_run_plan(ws, plan, tmp_path / "out.mp4")
    assert rep["ok"], rep["errors"]
    assert [p["type"] for p in rep["parts"]] == ["seg", "transition", "seg"]
    expected = [{"type": p["type"], "dur": p["dur"]} for p in rep["parts"]]
    assert _derive_parts(ws, plan) == expected
    manual = _derive_parts_manual(ws, plan)
    assert [p["type"] for p in manual] == ["seg", "transition", "seg"]
    assert manual[1]["dur"] == pytest.approx(1.0)


def test_flow_with_timeline_maps_overlap_spans_and_cuts():
    plan = {
        "segments": [
            {"start_t": 0.0, "end_t": 1.0},
            {"start_t": 0.0, "end_t": 1.0},
            {"start_t": 0.0, "end_t": 0.8},
        ]
    }
    seg_spans = [(0.0, 0.5), (0.8, 1.3), (1.3, 2.1)]
    cuts = [
        {"index": 1, "after_part": 0, "after_type": "seg", "segment": 1, "actual_t": 0.5},
        {"index": 2, "after_part": 1, "after_type": "overlap", "segment": 1, "actual_t": 0.8},
        {"index": 3, "after_part": 2, "after_type": "seg", "segment": 2, "actual_t": 1.3},
    ]
    report = {
        "findings": [
            {
                "rule": "A1",
                "t": 1.3,
                "out_t": 1.3,
                "message": "剪点 1.30s 处响度跳变 9.0dB（>6dB）",
            },
            {"rule": "S1", "t": 1.0, "message": "接缝 1.00s 顺滑度 0.20"},
            {"rule": "A2", "t": 0.0, "out_t": 0.8, "seg": 2, "message": "段 2 过碎"},
        ]
    }
    jump, splice, pace = _flow_with_timeline(report, plan, seg_spans, cuts)
    assert jump["kind"] == "jump" and jump["seg"] == 2 and jump["db"] == 9.0
    assert splice["kind"] == "splice" and splice["seg"] == 1
    assert splice["out_t"] == 0.5
    assert pace["kind"] == "pace" and pace["seg"] == 2 and pace["out_t"] == 0.8


@pytest.fixture(scope="module")
def overlap_film(tmp_path_factory):
    root = tmp_path_factory.mktemp("overlap_qc_film")
    ws = Workspace(root / "ws").ensure()
    paths = {
        "a": _make_color_video(root / "a_quiet.mp4", "red", volume=1.0),
        "b": _make_color_video(root / "b_loud.mp4", "blue", volume=4.0),
        "c": _make_color_video(root / "c_quiet.mp4", "lime", volume=1.0),
    }
    ids = {
        key: analyze_video(ws, p, fps=1.0, embedder_name="hash")
        for key, p in paths.items()
    }
    plan = {
        "video": ids["a"],
        "intent": "重叠转场 + 段内 effects 的验收/质检",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 0.8,
                "reason": "红场安静",
                "transition_after": {"overlap": 0.3, "effect": "dissolve"},
            },
            {
                "start_t": 0.0,
                "end_t": 0.8,
                "video": ids["b"],
                "reason": "蓝场突然变响",
            },
            {
                "start_t": 0.0,
                "end_t": 0.8,
                "video": ids["c"],
                "reason": "绿场带蒙版聚焦",
                "effects": [
                    {
                        "type": "mask_focus",
                        "start_t": 0.0,
                        "end_t": 0.8,
                        "params": {
                            "shape": "circle",
                            "width": 0.5,
                            "center": [0.5, 0.5],
                            "outside_opacity": 0.3,
                        },
                    }
                ],
            },
        ],
    }
    plan_file = ws.root / "plan_overlap_review.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = root / "overlap_fx.mp4"
    render_plan(
        ws,
        plan,
        out,
        out_fps=10.0,
        audio_normalize=False,
        plan_path=plan_file,
    )
    return SimpleNamespace(ws=ws, out=out, plan=plan, plan_file=plan_file, root=root)


def test_review_and_flowcheck_consume_overlap_and_effects_v3(overlap_film):
    ws = overlap_film.ws
    out = overlap_film.out
    plan = overlap_film.plan
    cuts_path = Path(str(out) + ".cuts.json")
    cuts = json.loads(cuts_path.read_text(encoding="utf-8"))
    assert cuts["schema_version"] == 3
    assert [p["type"] for p in cuts["parts"]] == ["seg", "overlap", "seg", "seg"]
    assert len(cuts["overlaps"]) == 1 and len(cuts["effects"]) == 1

    # flow-check：重叠区交叉淡化不报 A1；非重叠硬切（段2→段3）照常报跳变
    report = flow_check(
        out, plan=plan, recipe_name="high-energy", jump_db=3.0
    )
    a1 = [f for f in report["findings"] if f["rule"] == "A1"]
    assert len(a1) == 1, a1
    assert abs(a1[0]["out_t"] - 1.3) <= 0.05
    assert abs(a1[0]["t"] - 1.3) <= 0.05

    data = build_review(ws, recipe_name="high-energy")
    assert data["ok"] is True
    rows = data["timeline"]
    assert [r["type"] for r in rows] == ["seg", "overlap", "seg", "seg"]
    overlaps = data["cuts"]["overlaps"]
    effects = data["cuts"]["effects"]
    assert overlaps == data["overlaps"]
    assert effects == data["effects"]
    assert len(overlaps) == 1 and overlaps[0]["effect"]["type"] == "dissolve"
    assert overlaps[0]["start_t"] == pytest.approx(0.5, abs=0.002)
    assert overlaps[0]["end_t"] == pytest.approx(0.8, abs=0.002)

    ov = rows[1]
    assert ov["label"] == "重叠转场"
    assert ov["after_seg"] == 1 and ov["before_seg"] == 2
    assert ov["effect_type"] == "dissolve"
    assert ov["out_start"] == pytest.approx(0.5, abs=0.002)
    assert ov["out_end"] == pytest.approx(0.8, abs=0.002)
    assert ov["dur"] == pytest.approx(0.3, abs=0.002)

    segs = [r for r in rows if r["type"] == "seg"]
    assert [round(r["dur"], 2) for r in segs] == [0.5, 0.5, 0.8]
    assert segs[0]["out_start"] == 0.0
    assert segs[0]["out_end"] == pytest.approx(0.5, abs=0.002)
    assert segs[1]["out_start"] == pytest.approx(0.8, abs=0.002)
    assert segs[1]["out_end"] == pytest.approx(1.3, abs=0.002)
    assert segs[2]["out_start"] == pytest.approx(1.3, abs=0.002)
    assert segs[2]["out_end"] == pytest.approx(2.1, abs=0.002)
    # 主段真实源窗口：段1 主区间 0–0.5，段2 主区间 0.3–0.8
    assert segs[0]["src_main_end_t"] == pytest.approx(
        overlaps[0]["a_src_start"], abs=0.002
    )
    assert segs[1]["src_main_start_t"] == pytest.approx(
        overlaps[0]["b_src_start"] + overlaps[0]["duration"], abs=0.01
    )
    assert segs[1]["src_main_end_t"] == pytest.approx(0.8, abs=0.01)

    assert len(effects) == 1 and effects[0]["segment"] == 3
    assert effects[0]["effect"]["type"] == "mask_focus"
    assert "effects" not in segs[0] and "effects" not in segs[1]
    assert segs[2]["effects"][0]["effect"]["type"] == "mask_focus"

    # 时间轴/质检标注：A1 落在非重叠硬切 1.3s，不落在 overlap 边界
    flow_a1 = [
        f
        for f in data["flow"]["findings"]
        if f["kind"] == "jump"
    ]
    assert len(flow_a1) == 1
    assert flow_a1[0]["out_t"] == pytest.approx(1.3, abs=0.05)
    assert flow_a1[0]["seg"] == 2


def test_review_without_cuts_json_derives_overlap_parts_and_effects(overlap_film):
    ws = overlap_film.ws
    out = overlap_film.out
    cuts_path = Path(str(out) + ".cuts.json")
    backup = cuts_path.read_text(encoding="utf-8")
    baseline = build_review(ws, recipe_name="high-energy")
    cuts_path.unlink()
    try:
        derived = build_review(ws, recipe_name="high-energy")
    finally:
        cuts_path.write_text(backup, encoding="utf-8")
    assert derived["ok"] is True
    assert [r["type"] for r in derived["timeline"]] == [
        "seg",
        "overlap",
        "seg",
        "seg",
    ]
    assert derived["cuts"]["parts"] == baseline["cuts"]["parts"]
    assert derived["cuts"]["seams_out"] == baseline["cuts"]["seams_out"]
    assert derived["cuts"]["overlaps"]
    assert derived["cuts"]["overlaps"][0]["effect"]["type"] == "dissolve"
    assert derived["cuts"]["overlaps"][0]["overlap"] == pytest.approx(0.3, abs=0.002)
    assert derived["cuts"]["effects"]
    assert derived["cuts"]["effects"][0]["segment"] == 3
    assert derived["cuts"]["effects"][0]["effect"]["type"] == "mask_focus"
    ov = derived["timeline"][1]
    assert ov["after_seg"] == 1 and ov["before_seg"] == 2
    assert ov["effect_type"] == "dissolve"


def test_qc_expected_edl_render_cuts_json_for_overlap_film(overlap_film):
    out = overlap_film.out
    cuts_path = str(out) + ".cuts.json"
    res = runner.invoke(
        app, ["qc", str(out), "--expected-edl", cuts_path, "--json"]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["schema_version"] == 1 and payload["ok"] is True
    check = payload["cuts"]["check"]
    assert check["expected"] == 1
    assert check["missing"] == []
    assert check["extra"] == []
    assert len(check["matched"]) == 1
    assert abs(check["matched"][0]["expected"] - 1.3) <= 0.05
