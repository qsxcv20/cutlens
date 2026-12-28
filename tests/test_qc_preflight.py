"""M19 qc 预检：qc -w、保留段内部源剪点、dry-run qc_preflight（internal_cuts/soft_seams）、flow-check 静音措辞。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.flowcheck import flow_check, format_flow_report
from cutlens.qc import DEFAULT_CUT_MIN_DIFF, QcError, load_edl
from cutlens.render import dry_run_plan, format_dry_run, render_plan
from cutlens.scenes import get_scene_cuts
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


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _make_color_video(
    path: Path,
    color: str,
    *,
    duration: float = 1.0,
    fps: int = 25,
    size: tuple[int, int] = (160, 90),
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
            "volume=0.6",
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


def _make_multishot_video(
    path: Path,
    shots: list[tuple[str, float]],
    *,
    fps: int = 25,
    size: tuple[int, int] = (160, 90),
) -> Path:
    w, h = size
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y"]
    for color, dur in shots:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={w}x{h}:r={fps}:d={dur}",
        ]
    total = sum(d for _, d in shots)
    cmd += [
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=520:sample_rate=44100:duration={total}",
    ]
    labels = "".join(f"[{i}:v]" for i in range(len(shots)))
    cmd += [
        "-filter_complex",
        f"{labels}concat=n={len(shots)}:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        f"{len(shots)}:a",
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
    _run(cmd)
    return path


def test_qc_accepts_workspace_option(tmp_path):
    clip = _make_color_video(tmp_path / "clip.mp4", "green", duration=1.0)
    ws = tmp_path / "ws"
    res = _invoke(["qc", clip, "-w", ws, "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["verdict"] == "pass", data["issues"]
    assert data["cuts"]["internal_matched"] == 0
    assert data["cuts"]["internal_ignored"] == 0

    res_long = _invoke(["qc", clip, "--workspace", ws, "--json"])
    assert res_long.exit_code == 0, res_long.output
    assert json.loads(res_long.stdout)["ok"] is True

    res_text = _invoke(["qc", clip, "-w", ws])
    assert res_text.exit_code == 0, res_text.output
    assert "QC 通过" in res_text.stdout
    # qc 只读成片本身：-w 被接受但不创建/读写工作区
    assert not ws.exists()


@pytest.fixture(scope="module")
def multishot_film(tmp_path_factory):
    root = tmp_path_factory.mktemp("qc_preflight_film")
    ws = Workspace(root / "ws").ensure()
    white = _make_color_video(root / "white.mp4", "white", duration=1.0)
    multi = _make_multishot_video(
        root / "multi.mp4", [("red", 1.0), ("blue", 1.0), ("green", 1.0)]
    )
    vid_white = analyze_video(ws, white, fps=1.0, embedder_name="hash")
    vid_multi = analyze_video(ws, multi, fps=1.0, embedder_name="hash")
    src_cuts = get_scene_cuts(ws, vid_multi)
    assert len(src_cuts) == 2, src_cuts
    plan = {
        "video": vid_white,
        "segments": [
            {"start_t": 0.0, "end_t": 1.0, "reason": "白场开场"},
            {"start_t": 0.0, "end_t": 3.0, "video": vid_multi, "reason": "多镜源整段保留"},
        ],
    }
    out = root / "film.mp4"
    render_plan(ws, plan, out, out_fps=25.0, audio_normalize=False)
    return SimpleNamespace(
        root=root, ws=ws, plan=plan, out=out, src_cuts=src_cuts
    )


def test_render_cuts_json_internal_cuts_and_dry_run_same_source(multishot_film):
    out = multishot_film.out
    cuts_path = Path(str(out) + ".cuts.json")
    cuts = json.loads(cuts_path.read_text(encoding="utf-8"))
    assert cuts["schema_version"] == 3
    for key in ("parts", "seams_out", "cuts", "duration", "overlaps", "effects", "plan"):
        assert key in cuts
    internal = cuts["internal_cuts"]
    assert [row["segment"] for row in internal] == [2, 2]
    assert [row["source_t"] for row in internal] == pytest.approx(
        multishot_film.src_cuts, abs=0.01
    )
    assert [row["out_t"] for row in internal] == pytest.approx([2.0, 3.0], abs=0.05)
    assert internal == sorted(internal, key=lambda r: r["out_t"])
    assert set(internal[0]) == {"segment", "out_t", "source_t"}

    # dry-run 的 qc_preflight.internal_cuts 与 render 落盘 cuts.json 同源
    rep = dry_run_plan(
        multishot_film.ws,
        multishot_film.plan,
        multishot_film.root / "dry.mp4",
        out_fps=25.0,
    )
    assert rep["ok"] is True, rep["errors"]
    assert rep["dry_run"] is True
    assert rep["qc_preflight"]["internal_cuts"] == internal
    assert rep["expected_duration"] == pytest.approx(cuts["duration"], abs=0.05)
    assert rep["parts"] == cuts["parts"]


def test_qc_expected_edl_internal_cuts_not_unexpected(multishot_film):
    out = multishot_film.out
    cuts_path = Path(str(out) + ".cuts.json")
    res = _invoke(["qc", out, "--expected-edl", cuts_path, "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    cuts = data["cuts"]
    check = cuts["check"]
    assert check["missing"] == [] and check["extra"] == []
    assert len(check["matched"]) == 1  # 段边界 1.0s 的真实硬切
    assert cuts["internal_matched"] == 2
    assert cuts["internal_ignored"] == 0
    assert len(check["internal_matched"]) == 2
    assert check["internal_ignored"] == []
    codes = {i["code"] for i in data["issues"]}
    assert "UNEXPECTED_CUT" not in codes and "EXPECTED_CUT_MISSING" not in codes

    res_only = _invoke(
        ["qc", out, "--expected-edl", cuts_path, "--only-hard-cuts", "--json"]
    )
    assert res_only.exit_code == 0, res_only.output
    d_only = json.loads(res_only.stdout)
    assert d_only["ok"] is True
    assert d_only["cuts"]["internal_matched"] == 2
    assert d_only["cuts"]["internal_ignored"] == 0

    res_txt = _invoke(["qc", out, "--expected-edl", cuts_path])
    assert res_txt.exit_code == 0, res_txt.output
    assert "内部剪点" in res_txt.stdout


def test_qc_missing_internal_spike_is_not_error(multishot_film):
    out = multishot_film.out
    cuts_path = Path(str(out) + ".cuts.json")
    cuts = json.loads(cuts_path.read_text(encoding="utf-8"))
    cuts["internal_cuts"] = sorted(
        [*cuts["internal_cuts"], {"segment": 1, "out_t": 0.5, "source_t": 0.5}],
        key=lambda r: r["out_t"],
    )
    edl = multishot_film.root / "internal_missing.cuts.json"
    edl.write_text(json.dumps(cuts, ensure_ascii=False), encoding="utf-8")
    res = _invoke(["qc", out, "--expected-edl", edl, "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    assert data["cuts"]["internal_matched"] == 2
    assert data["cuts"]["internal_ignored"] == 1
    assert data["cuts"]["check"]["internal_ignored"] == [0.5]
    codes = {i["code"] for i in data["issues"]}
    assert "EXPECTED_CUT_MISSING" not in codes and "UNEXPECTED_CUT" not in codes


def test_load_edl_internal_cuts_parsing_and_validation(tmp_path):
    ok = tmp_path / "ok.cuts.json"
    ok.write_text(
        json.dumps(
            {
                "duration": 2.0,
                "parts": [{"type": "seg", "dur": 2.0}],
                "cuts": [],
                "internal_cuts": [
                    {"segment": 1, "out_t": 1.0, "source_t": 1.0}
                ],
            }
        ),
        encoding="utf-8",
    )
    spec = load_edl(ok)
    assert spec["internal_cuts"] == [
        {"out_t": 1.0, "segment": 1, "source_t": 1.0}
    ]

    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps({"duration": 2.0, "cuts": [1.0]}), encoding="utf-8"
    )
    legacy_spec = load_edl(legacy)
    assert legacy_spec["cuts"] == [1.0] and legacy_spec["internal_cuts"] == []

    bad = tmp_path / "bad_internal.cuts.json"
    bad.write_text(
        json.dumps(
            {
                "duration": 2.0,
                "cuts": [],
                "internal_cuts": [{"segment": 1, "source_t": 1.0}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(QcError) as ei:
        load_edl(bad)
    assert ei.value.code == "QC_EDL_INVALID"

    bad_type = tmp_path / "bad_internal_type.cuts.json"
    bad_type.write_text(
        json.dumps({"duration": 2.0, "cuts": [], "internal_cuts": "nope"}),
        encoding="utf-8",
    )
    with pytest.raises(QcError) as ei2:
        load_edl(bad_type)
    assert ei2.value.code == "QC_EDL_INVALID"


@pytest.fixture(scope="module")
def preflight_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("qc_preflight_dry")
    ws = Workspace(root / "ws").ensure()
    red_a = _make_color_video(root / "red_a.mp4", "red", duration=1.0)
    red_b = _make_color_video(root / "red_b.mp4", "red", duration=1.0)
    blue = _make_color_video(root / "blue.mp4", "blue", duration=1.0)
    multi = _make_multishot_video(
        root / "multi.mp4", [("yellow", 0.5), ("purple", 0.5)]
    )
    ids = {
        "red_a": analyze_video(ws, red_a, fps=1.0, embedder_name="hash"),
        "red_b": analyze_video(ws, red_b, fps=1.0, embedder_name="hash"),
        "blue": analyze_video(ws, blue, fps=1.0, embedder_name="hash"),
        "multi": analyze_video(ws, multi, fps=1.0, embedder_name="hash"),
    }
    multi_cuts = get_scene_cuts(ws, ids["multi"])
    assert len(multi_cuts) == 1, multi_cuts
    plan = {
        "video": ids["red_a"],
        "segments": [
            {"start_t": 0.0, "end_t": 1.0, "reason": "红A"},
            {"start_t": 0.0, "end_t": 1.0, "video": ids["red_b"], "reason": "同色红B"},
            {"start_t": 0.0, "end_t": 1.0, "video": ids["blue"], "reason": "蓝"},
            {"start_t": 0.0, "end_t": 1.0, "video": ids["multi"], "reason": "多镜源"},
        ],
    }
    return SimpleNamespace(root=root, ws=ws, ids=ids, plan=plan)


def test_dry_run_preflight_internal_cuts_and_soft_seams(preflight_env):
    rep = dry_run_plan(
        preflight_env.ws,
        preflight_env.plan,
        preflight_env.root / "dry.mp4",
        out_fps=10.0,
    )
    assert rep["ok"] is True, rep["errors"]
    # 既有字段保持不变
    assert rep["dry_run"] is True
    assert rep["expected_duration"] == pytest.approx(4.0, abs=0.01)
    assert len(rep["parts"]) == 4 and len(rep["cuts"]) == 3

    pre = rep["qc_preflight"]
    assert {"internal_cuts", "soft_seams", "warnings"} <= set(pre)
    assert len(pre["internal_cuts"]) == 1
    ic = pre["internal_cuts"][0]
    assert ic["segment"] == 4
    assert ic["source_t"] == pytest.approx(0.5, abs=0.05)
    assert ic["out_t"] == pytest.approx(3.5, abs=0.05)

    seams = pre["soft_seams"]
    assert len(seams) == 3
    assert [s["out_t"] for s in seams] == pytest.approx([1.0, 2.0, 3.0], abs=0.05)
    assert all(s["threshold"] == DEFAULT_CUT_MIN_DIFF for s in seams)
    # 段1→段2 同色红：软接缝；段2→段3 / 段3→段4 明显硬切
    assert seams[0]["soft"] is True
    assert seams[0]["diff"] < DEFAULT_CUT_MIN_DIFF
    assert seams[0]["hint"] and "qc" in seams[0]["hint"]
    assert seams[1]["soft"] is False and "hint" not in seams[1]
    assert seams[1]["diff"] > DEFAULT_CUT_MIN_DIFF
    assert seams[2]["soft"] is False
    assert any("软接缝" in w for w in pre["warnings"])
    # dry-run 不写文件
    assert not (preflight_env.root / "dry.mp4").exists()
    assert not (preflight_env.root / "dry.mp4.cuts.json").exists()

    text = format_dry_run(rep)
    assert "qc 预检" in text
    assert "疑似软接缝 1 处" in text
    assert "疑似软跳切" in text


def test_dry_run_preflight_skips_overlap_transition_seams(preflight_env):
    plan = {
        "video": preflight_env.ids["red_a"],
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 0.6,
                "reason": "A",
                "transition_after": {"overlap": 0.2, "effect": "dissolve"},
            },
            {
                "start_t": 0.0,
                "end_t": 0.6,
                "video": preflight_env.ids["red_b"],
                "reason": "B",
            },
        ],
    }
    rep = dry_run_plan(
        preflight_env.ws, plan, preflight_env.root / "dry_ov.mp4", out_fps=10.0
    )
    assert rep["ok"] is True, rep["errors"]
    assert rep["qc_preflight"]["soft_seams"] == []
    assert rep["qc_preflight"]["warnings"] == []


def test_dry_run_preflight_probe_failure_skips_soft_seams(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    a = _make_color_video(tmp_path / "a.mp4", "red", duration=0.6)
    b = _make_color_video(tmp_path / "b.mp4", "blue", duration=0.6)
    va = analyze_video(ws, a, fps=1.0, embedder_name="hash")
    vb = analyze_video(ws, b, fps=1.0, embedder_name="hash")
    a.unlink()
    plan = {
        "video": va,
        "segments": [
            {"start_t": 0.0, "end_t": 0.5, "reason": "A"},
            {"start_t": 0.0, "end_t": 0.5, "video": vb, "reason": "B"},
        ],
    }
    rep = dry_run_plan(ws, plan, tmp_path / "dry.mp4")
    assert rep["ok"] is True, rep["errors"]
    pre = rep["qc_preflight"]
    assert pre["soft_seams"] == []
    assert any("跳过软接缝预检" in w for w in pre["warnings"])


def _make_seam_audio_video(path: Path, parts: list[tuple[str, float]]) -> Path:
    total = sum(dur for _, dur in parts)
    cmd = [
        FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s=160x90:r=10:d={total}",
    ]
    for kind, dur in parts:
        src = (
            f"anullsrc=r=44100:cl=mono:d={dur}"
            if kind == "silence"
            else f"sine=frequency=440:sample_rate=44100:duration={dur}"
        )
        cmd += ["-f", "lavfi", "-i", src]
    labels = "".join(f"[{i + 1}:a]" for i in range(len(parts)))
    cmd += [
        "-filter_complex",
        f"{labels}concat=n={len(parts)}:v=0:a=1[aout]",
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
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
    _run(cmd)
    return path


def test_flow_check_silence_transitions_use_human_phrasing(tmp_path):
    plan = {
        "segments": [
            {"start_t": 0.0, "end_t": 1.5},
            {"start_t": 1.5, "end_t": 3.0},
        ]
    }
    up = _make_seam_audio_video(
        tmp_path / "silence_then_tone.mp4", [("silence", 1.5), ("tone", 1.5)]
    )
    rep_up = flow_check(up, plan=plan, recipe_name="high-energy")
    a1_up = [f for f in rep_up["findings"] if f["rule"] == "A1"]
    assert len(a1_up) == 1, rep_up["findings"]
    f = a1_up[0]
    assert f["level"] == "warn" and f["rule"] == "A1"
    assert f["direction"] == "静音→有声" and f["silent_side"] == "left"
    assert "静音→有声" in f["message"]
    assert "dB" not in f["message"] and "166" not in f["message"]
    assert abs(float(f["out_t"]) - 1.5) <= 0.02
    report_txt = format_flow_report(rep_up)
    assert "静音→有声" in report_txt and "166" not in report_txt

    down = _make_seam_audio_video(
        tmp_path / "tone_then_silence.mp4", [("tone", 1.5), ("silence", 1.5)]
    )
    rep_down = flow_check(down, plan=plan, recipe_name="high-energy")
    a1_down = [f for f in rep_down["findings"] if f["rule"] == "A1"]
    assert len(a1_down) == 1, rep_down["findings"]
    f2 = a1_down[0]
    assert f2["rule"] == "A1" and f2["level"] == "warn"
    assert f2["direction"] == "有声→静音" and f2["silent_side"] == "right"
    assert "有声→静音" in f2["message"] and "dB" not in f2["message"]

    # 两侧都静音：不是响度跳变，不报 A1
    silent = _make_seam_audio_video(
        tmp_path / "silent_all.mp4", [("silence", 1.5), ("silence", 1.5)]
    )
    rep_silent = flow_check(silent, plan=plan, recipe_name="high-energy")
    assert not [f for f in rep_silent["findings"] if f["rule"] == "A1"]
