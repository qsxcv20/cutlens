"""qc 成片体检：硬切尖峰/黑场/响度/期望时长剪点、紧凑输出与异常联系表。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from cutlens.cli import app
from cutlens.qc import detect_black_runs, detect_cut_spikes

runner = CliRunner()


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        pytest.skip("本机没有 ffmpeg")
    return exe


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-600:]


def _encode_concat(out: Path, colors: list[tuple[str, float]], audio_sec: float | None) -> Path:
    ffmpeg = _ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    for c, d in colors:
        cmd += ["-f", "lavfi", "-i", f"color=c={c}:s=160x90:r=25:d={d}"]
    if audio_sec is not None:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={audio_sec}",
        ]
    labels = "".join(f"[{i}:v]" for i in range(len(colors)))
    fc = f"{labels}concat=n={len(colors)}:v=1:a=0[v]"
    cmd += ["-filter_complex", fc, "-map", "[v]"]
    if audio_sec is not None:
        cmd += ["-map", f"{len(colors)}:a", "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    if audio_sec is not None:
        cmd += ["-shortest"]
    cmd += [str(out)]
    _run(cmd)
    return out


@pytest.fixture(scope="module")
def qc_media(tmp_path_factory):
    _ffmpeg()
    d = tmp_path_factory.mktemp("qc_media")
    cut = _encode_concat(d / "cut.mp4", [("red", 2.0), ("blue", 1.0)], 3.0)
    black = _encode_concat(
        d / "black.mp4", [("red", 0.5), ("black", 0.6), ("blue", 0.5)], 1.6
    )
    noaudio = _encode_concat(d / "noaudio.mp4", [("green", 0.5)], None)
    return {"cut": cut, "black": black, "noaudio": noaudio}


def _invoke(args: list[str]):
    return runner.invoke(app, args)


def test_detect_cut_spikes_and_black_runs_unit():
    gray = np.zeros((10, 36, 64), dtype=np.uint8)
    gray[:4] = 10
    gray[4:] = 200
    spikes = detect_cut_spikes(gray, 10.0)
    assert len(spikes) == 1
    assert spikes[0]["t"] == 0.4 and spikes[0]["diff"] > 0.5

    lum = np.zeros((6, 36, 64), dtype=np.uint8)
    lum[[0, 1]] = 20
    lum[[2, 3, 4]] = 0
    lum[5] = 200
    runs = detect_black_runs(lum, 10.0, luma=12.0, min_sec=0.2)
    assert runs == [
        {
            "start": 0.2,
            "end": 0.5,
            "duration": 0.3,
            "at_head": False,
            "at_tail": False,
        }
    ]


def test_qc_clean_json_text_and_expected_edl(qc_media, tmp_path):
    cut = qc_media["cut"]
    res = _invoke(["qc", str(cut), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["verdict"] == "pass", data["issues"]
    assert data["video"]["frames_scanned"] == 75
    assert data["cuts"]["detected"] == 1
    assert abs(data["cuts"]["spikes"][0]["t"] - 2.0) <= 0.04
    assert data["black_runs"] == []
    assert data["audio"]["available"] is True
    assert data["audio"]["rms_dbfs"] < 0 and data["audio"]["clipped_pct"] == 0
    assert data["sheet"] is None
    assert len(res.stdout) < 1400

    res_txt = _invoke(["qc", str(cut)])
    assert res_txt.exit_code == 0, res_txt.output
    assert "QC 通过" in res_txt.stdout and "硬切 1" in res_txt.stdout
    assert "音频" in res_txt.stdout

    edl = tmp_path / "edl.json"
    edl.write_text(
        json.dumps({"duration": 3.0, "cuts": [2.0]}), encoding="utf-8"
    )
    res_edl = _invoke(
        ["qc", str(cut), "--expected-edl", str(edl), "--json"]
    )
    assert res_edl.exit_code == 0, res_edl.output
    d2 = json.loads(res_edl.stdout)
    assert d2["ok"] is True and d2["verdict"] == "pass", d2["issues"]
    check = d2["cuts"]["check"]
    assert check["missing"] == [] and check["extra"] == []
    assert check["source_internal"] == []
    assert len(check["matched"]) == 1
    assert abs(check["matched"][0]["delta_ms"]) <= 5.0

    res_override = _invoke(
        [
            "qc",
            str(cut),
            "--expected-edl",
            str(edl),
            "--expect-cuts",
            "2.0",
            "--expect-duration",
            "3.0",
            "--json",
        ]
    )
    assert res_override.exit_code == 0, res_override.output


def test_qc_mismatch_fail_exit3(qc_media, tmp_path):
    cut = qc_media["cut"]
    edl = tmp_path / "bad_edl.json"
    edl.write_text(
        json.dumps({"duration": 3.6, "cuts": [1.0, 2.5]}), encoding="utf-8"
    )
    res = _invoke(["qc", str(cut), "--expected-edl", str(edl), "--json"])
    assert res.exit_code == 3, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["verdict"] == "fail"
    codes = {i["code"] for i in data["issues"]}
    assert {"DURATION_MISMATCH", "EXPECTED_CUT_MISSING", "UNEXPECTED_CUT"} <= codes
    assert data["cuts"]["check"]["missing"] == [1.0, 2.5]
    assert abs(data["cuts"]["check"]["extra"][0] - 2.0) <= 0.04

    res_txt = _invoke(["qc", str(cut), "--expected-edl", str(edl)])
    assert res_txt.exit_code == 3
    assert "QC 未通过" in res_txt.stdout and "DURATION_MISMATCH" in res_txt.stdout


def test_qc_range_scopes_visual_checks(qc_media):
    black = qc_media["black"]
    # 0–0.45s：黑场从 0.5s 才开始，不应报中段黑场
    res_before = _invoke(["qc", str(black), "--range", "0-0.45", "--json"])
    assert res_before.exit_code == 0, res_before.output
    d0 = json.loads(res_before.stdout)
    assert d0["range"] == [0.0, 0.45]
    assert d0["black_runs"] == []
    assert d0["verdict"] == "pass", d0["issues"]

    # 0.4–1.2s：覆盖中段黑场 → 只见这一处告警
    res_hit = _invoke(
        ["qc", str(black), "--range", "0.4-1.2", "--json"]
    )
    assert res_hit.exit_code == 0, res_hit.output
    d1 = json.loads(res_hit.stdout)
    assert d1["range"] == [0.4, 1.2]
    assert len(d1["black_runs"]) == 1 and d1["verdict"] == "warn"
    assert any(i["code"] == "BLACK_SEGMENT" for i in d1["issues"])

    # 1.3–1.5s：末尾正常画面，无黑场无尖峰 → pass
    res_after = _invoke(["qc", str(black), "--range", "1.3-1.5", "--json"])
    assert res_after.exit_code == 0
    d2 = json.loads(res_after.stdout)
    assert d2["black_runs"] == [] and d2["cuts"]["detected"] == 0
    assert d2["verdict"] == "pass"

    # 区间内期望剪点匹配；区间外的期望剪点忽略
    res_exp = _invoke(
        [
            "qc",
            str(black),
            "--range",
            "0.4-1.2",
            "--expect-cuts",
            "0.5,1.1",
            "--json",
        ]
    )
    assert res_exp.exit_code == 0, res_exp.output
    d3 = json.loads(res_exp.stdout)
    assert d3["cuts"]["check"]["expected"] == 2
    assert d3["cuts"]["check"]["missing"] == []
    assert d3["cuts"]["check"]["extra"] == []

    res_out = _invoke(
        ["qc", str(black), "--range", "0-0.45", "--expect-cuts", "1.1", "--json"]
    )
    assert res_out.exit_code == 0, res_out.output
    d4 = json.loads(res_out.stdout)
    assert d4["cuts"]["check"]["expected"] == 0

    res_bad = _invoke(["qc", str(black), "--range", "1.5-0.2", "--json"])
    assert res_bad.exit_code == 1
    assert json.loads(res_bad.stdout)["error"]["code"] == "QC_ARGS"


def test_qc_black_warn_and_anomaly_sheet_only_when_anomaly(qc_media, tmp_path):
    black = qc_media["black"]
    res = _invoke(["qc", str(black), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "warn"
    assert len(data["black_runs"]) == 1
    run = data["black_runs"][0]
    assert abs(run["start"] - 0.5) <= 0.05
    assert abs(run["duration"] - 0.6) <= 0.08
    assert run["at_head"] is False and run["at_tail"] is False
    assert any(i["code"] == "BLACK_SEGMENT" and i["severity"] == "warn" for i in data["issues"])

    out = tmp_path / "anomaly.jpg"
    res_sheet = _invoke(
        ["qc", str(black), "--sheet-out", str(out), "--json"]
    )
    assert res_sheet.exit_code == 0, res_sheet.output
    d_sheet = json.loads(res_sheet.stdout)
    assert d_sheet["sheet"] is not None
    assert d_sheet["sheet"]["cells"] >= 1
    assert Path(d_sheet["sheet"]["path"]) == out.resolve()
    assert out.is_file()
    with Image.open(out) as im:
        assert im.width > 100 and im.height > 50

    # 无异常时即使给了 --sheet-out 也不生成图片
    clean_out = tmp_path / "no_need.jpg"
    res_clean = _invoke(
        ["qc", str(qc_media["cut"]), "--sheet-out", str(clean_out), "--json"]
    )
    assert res_clean.exit_code == 0
    assert json.loads(res_clean.stdout)["sheet"] is None
    assert not clean_out.exists()


def test_qc_no_audio_and_errors(qc_media, tmp_path):
    noaudio = qc_media["noaudio"]
    res = _invoke(["qc", str(noaudio), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["audio"] == {"available": False}
    assert data["ok"] is True
    res_txt = _invoke(["qc", str(noaudio)])
    assert "无音轨" in res_txt.stdout

    res_missing = _invoke(["qc", str(tmp_path / "nope.mp4"), "--json"])
    assert res_missing.exit_code == 1
    assert json.loads(res_missing.stdout)["error"]["code"] == "QC_INPUT_NOT_FOUND"

    bad_edl = tmp_path / "bad.json"
    bad_edl.write_text("{not json", encoding="utf-8")
    res_bad = _invoke(
        ["qc", str(qc_media["cut"]), "--expected-edl", str(bad_edl), "--json"]
    )
    assert res_bad.exit_code == 1
    assert json.loads(res_bad.stdout)["error"]["code"] == "QC_EDL_INVALID"

    res_args = _invoke(
        ["qc", str(qc_media["cut"]), "--expect-cuts", "abc", "--json"]
    )
    assert res_args.exit_code == 1
    assert json.loads(res_args.stdout)["error"]["code"] == "QC_ARGS"

    res_neg = _invoke(
        ["qc", str(qc_media["cut"]), "--expect-duration", "-1", "--json"]
    )
    assert res_neg.exit_code == 1
    assert json.loads(res_neg.stdout)["error"]["code"] == "QC_ARGS"


def test_qc_expected_edl_render_cuts_json_objects(qc_media, tmp_path):
    from cutlens.qc import load_edl_expectations

    cut = qc_media["cut"]
    full = {
        "schema_version": 3,
        "duration": 3.0,
        "parts": [
            {"type": "seg", "dur": 2.0},
            {"type": "seg", "dur": 1.0},
        ],
        "cuts": [
            {
                "index": 1,
                "after_part": 0,
                "after_type": "seg",
                "segment": 1,
                "requested_t": 2.0,
                "actual_t": 2.0,
                "delta_ms": 0.0,
            }
        ],
    }
    edl = tmp_path / "render.cuts.json"
    edl.write_text(json.dumps(full), encoding="utf-8")
    dur, cuts = load_edl_expectations(edl)
    assert dur == 3.0 and cuts == [2.0]
    res = _invoke(["qc", str(cut), "--expected-edl", str(edl), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["cuts"]["check"]["expected"] == 1
    assert data["cuts"]["check"]["missing"] == []
    assert len(data["cuts"]["check"]["matched"]) == 1

    # 重叠转场邻接的 cuts[] 条目不是硬切，按 parts 过滤，不误报缺失
    ov = {
        "schema_version": 3,
        "duration": 3.0,
        "parts": [
            {"type": "seg", "dur": 1.0},
            {"type": "overlap", "dur": 0.4},
            {"type": "seg", "dur": 0.6},
            {"type": "seg", "dur": 1.0},
        ],
        "cuts": [
            {"index": 1, "after_part": 0, "after_type": "seg", "segment": 1, "actual_t": 1.0},
            {"index": 2, "after_part": 1, "after_type": "overlap", "segment": 1, "actual_t": 1.4},
            {"index": 3, "after_part": 2, "after_type": "seg", "segment": 2, "actual_t": 2.0},
        ],
    }
    edl_ov = tmp_path / "overlap.cuts.json"
    edl_ov.write_text(json.dumps(ov), encoding="utf-8")
    assert load_edl_expectations(edl_ov) == (3.0, [2.0])

    # 对象数组（无 parts）按 actual_t 读取；旧数字数组仍可用
    edl_obj = tmp_path / "obj_cuts.json"
    edl_obj.write_text(
        json.dumps({"duration": 3.0, "cuts": [{"actual_t": 2.0}]}),
        encoding="utf-8",
    )
    assert load_edl_expectations(edl_obj) == (3.0, [2.0])
    res_obj = _invoke(["qc", str(cut), "--expected-edl", str(edl_obj), "--json"])
    assert res_obj.exit_code == 0, res_obj.output
    assert json.loads(res_obj.stdout)["cuts"]["check"]["matched"][0]["expected"] == 2.0

    bad = tmp_path / "bad_obj.json"
    bad.write_text(json.dumps({"cuts": [{"requested_t": 2.0}]}), encoding="utf-8")
    res_bad = _invoke(["qc", str(cut), "--expected-edl", str(bad), "--json"])
    assert res_bad.exit_code == 1
    assert json.loads(res_bad.stdout)["error"]["code"] == "QC_EDL_INVALID"


def test_load_edl_skips_all_non_hard_boundaries_and_extracts_windows(tmp_path):
    from cutlens.qc import load_edl, load_edl_expectations

    full = {
        "duration": 4.6,
        "fps": 25,
        "plan": {"fade_out": 0.5},
        "parts": [
            {"type": "seg", "dur": 1.0},
            {"type": "overlap", "dur": 0.4},
            {"type": "seg", "dur": 0.6},
            {"type": "transition", "dur": 0.3},
            {"type": "seg", "dur": 0.8},
            {"type": "seg", "dur": 1.0},
            {"type": "black", "dur": 0.5},
        ],
        "cuts": [
            {"after_part": 0, "after_type": "seg", "actual_t": 1.0},
            {"after_part": 1, "after_type": "overlap", "actual_t": 1.4},
            {"after_part": 2, "after_type": "seg", "actual_t": 2.0},
            {"after_part": 3, "after_type": "transition", "actual_t": 2.3},
            {"after_part": 4, "after_type": "seg", "actual_t": 3.1},
            {"after_part": 5, "after_type": "seg", "actual_t": 4.1},
        ],
    }
    edl = tmp_path / "all_types.cuts.json"
    edl.write_text(json.dumps(full), encoding="utf-8")
    spec = load_edl(edl)
    assert load_edl_expectations(edl) == (4.6, [3.1])
    assert spec["cuts"] == [3.1]
    windows = spec["non_cut_windows"]
    assert [(w["type"], w["start"], w["end"]) for w in windows] == [
        ("overlap", 1.0, 1.4),
        ("transition", 2.0, 2.3),
        ("fade_out", 3.6, 4.1),
        ("black", 4.1, 4.6),
    ]

    # 无 parts 时也按 after_type 跳过非硬切边界
    no_parts = {
        "duration": 4.0,
        "cuts": [
            {"after_type": "black", "actual_t": 1.0},
            {"after_type": "transition", "actual_t": 2.0},
            {"after_type": "overlap", "actual_t": 3.0},
            {"after_type": "seg", "actual_t": 3.5},
            {"actual_t": 3.8},
        ],
    }
    edl2 = tmp_path / "after_type_only.json"
    edl2.write_text(json.dumps(no_parts), encoding="utf-8")
    assert load_edl_expectations(edl2) == (4.0, [3.5, 3.8])
    assert load_edl(edl2)["non_cut_windows"] == []

    # 旧格式不回归：数字数组 / {duration,cuts}
    arr = tmp_path / "arr.json"
    arr.write_text(json.dumps([1.0, 2.0]), encoding="utf-8")
    assert load_edl_expectations(arr) == (None, [1.0, 2.0])
    assert load_edl(arr)["non_cut_windows"] == []


def test_analyze_qc_excludes_non_hard_windows_and_only_hard_cuts(qc_media):
    from cutlens.qc import analyze_qc

    cut = qc_media["cut"]
    windows = [{"type": "overlap", "start": 1.9, "end": 2.1}]
    default = analyze_qc(cut, expected_cuts=[], non_cut_windows=windows)
    assert default["cuts"]["detected"] == 1
    assert default["cuts"]["ignored"] == 1
    assert default["cuts"]["skipped"] == 0
    assert default["cuts"]["ignored_spikes"][0]["reason"] == "overlap"
    assert default["cuts"]["check"]["extra"] == []
    assert default["cuts"]["check"]["detected"] == 0
    assert default["ok"] is True

    only = analyze_qc(
        cut, expected_cuts=[], non_cut_windows=windows, only_hard_cuts=True
    )
    assert only["cuts"]["detected"] == 0 and only["cuts"]["spikes"] == []
    assert only["cuts"]["ignored"] == 1 and only["cuts"]["skipped"] == 1
    assert only["ok"] is True

    black = analyze_qc(qc_media["black"], only_hard_cuts=True)
    assert black["cuts"]["detected"] == 0
    assert black["cuts"]["ignored"] >= 2
    assert all(
        s["reason"] == "black_boundary"
        for s in black["cuts"]["ignored_spikes"]
    )

    # fade_out 窗口左边界重合真实剪点时不吞掉该剪点；窗口内尾部尖峰仍被过滤
    fade_windows = [{"type": "fade_out", "start": 2.0, "end": 2.4}]
    at_entry = analyze_qc(cut, expected_cuts=[2.0], non_cut_windows=fade_windows)
    assert at_entry["cuts"]["ignored"] == 0
    assert at_entry["cuts"]["check"]["missing"] == []
    assert at_entry["cuts"]["check"]["extra"] == []
    assert len(at_entry["cuts"]["check"]["matched"]) == 1
    tail = analyze_qc(
        cut,
        expected_cuts=[],
        non_cut_windows=[{"type": "fade_out", "start": 1.9, "end": 2.4}],
    )
    assert tail["cuts"]["ignored"] == 1
    assert tail["cuts"]["ignored_spikes"][0]["reason"] == "fade_out"
    assert tail["cuts"]["check"]["extra"] == []


def test_load_edl_fade_in_window_anchors_after_black_head(tmp_path):
    from cutlens.qc import load_edl

    # 片头黑 part + plan.black_head：fade_in 窗在黑场之后，不与 [0,..] 重叠
    data = {
        "duration": 2.0,
        "fps": 25.0,
        "parts": [
            {"type": "black", "dur": 0.5, "pos": "head"},
            {"type": "seg", "dur": 1.0},
            {"type": "seg", "dur": 0.5},
        ],
        "plan": {"black_head": 0.5, "fade_in": 0.25, "fade_out": 0.2},
        "music": {"path": "bgm.wav", "replace": False, "start": 3.5},
    }
    edl = tmp_path / "fade_head.cuts.json"
    edl.write_text(json.dumps(data), encoding="utf-8")
    spec = load_edl(edl)
    windows = [w for w in spec["non_cut_windows"] if w["type"] == "fade_in"]
    assert len(windows) == 1
    assert round(windows[0]["start"], 3) == 0.5
    assert round(windows[0]["end"], 3) == 0.75
    assert windows[0]["ramp_end"] > windows[0]["end"]
    assert windows[0]["ramp_end"] <= 1.5
    assert spec["music"]["start"] == 3.5
    assert spec["music"]["replace"] is False

    # 首段时长不足以容纳 fade_in：窗口止于首段终点且不留 ramp_end（保护终点处真实硬切）
    data_short = {
        "duration": 1.5,
        "fps": 25.0,
        "parts": [
            {"type": "black", "dur": 0.5, "pos": "head"},
            {"type": "seg", "dur": 0.2},
            {"type": "seg", "dur": 0.8},
        ],
        "plan": {"black_head": 0.5, "fade_in": 0.5},
    }
    edl_short = tmp_path / "fade_short.cuts.json"
    edl_short.write_text(json.dumps(data_short), encoding="utf-8")
    short_windows = [
        w for w in load_edl(edl_short)["non_cut_windows"] if w["type"] == "fade_in"
    ]
    assert len(short_windows) == 1
    assert round(short_windows[0]["start"], 3) == 0.5
    assert round(short_windows[0]["end"], 3) == 0.7
    assert "ramp_end" not in short_windows[0]
