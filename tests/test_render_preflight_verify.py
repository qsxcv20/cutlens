"""render --preflight / --verify：预检阻断、自动验收、失败语义与 brief/json/fields 兼容。"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.render import build_verify_payload, render_plan, run_verify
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


def _make_source_audio(path: Path, dur: float = 2.0, seed: int = 20261228) -> Path:
    """非周期扫频+短音+噪声：互相关峰尖锐，避免纯正弦的周期歧义。"""
    rng = np.random.default_rng(seed)
    n = round(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    phase = 2 * np.pi * (180.0 * t + 0.5 * (1800.0 / dur) * t * t)
    x = 0.12 * np.sin(phase)
    freqs = [880.0, 1320.0, 660.0, 1760.0, 990.0, 1485.0, 1175.0]
    for idx, at in enumerate(np.arange(0.08, dur - 0.06, 0.24)):
        i0 = round(at * SR)
        m = int(0.06 * SR)
        tt = np.arange(m) / SR
        env = np.sin(np.pi * np.arange(m) / (m - 1)) ** 2
        x[i0 : i0 + m] += (
            0.55 * env * np.sin(2 * np.pi * freqs[idx % len(freqs)] * tt)
        )
    x += 0.02 * rng.normal(0.0, 1.0, n)
    x = np.clip(x * 0.7, -1.0, 1.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        pcm = (x * 32767.0).astype("<i2")
        w.writeframes(np.repeat(pcm, 2).astype("<i2").tobytes())
    return path


def _make_clip(path: Path, *, colors: list[str], seconds: float = 2.0) -> Path:
    wav = _make_source_audio(path.with_suffix(".wav"), dur=seconds)
    w, h = 160, 90
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y"]
    per = seconds / len(colors)
    for color in colors:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={w}x{h}:r=10:d={per}",
        ]
    if len(colors) > 1:
        labels = "".join(f"[{i}:v]" for i in range(len(colors)))
        cmd += [
            "-filter_complex",
            f"{labels}concat=n={len(colors)}:v=1:a=0[v]",
            "-i",
            str(wav),
            "-map",
            "[v]",
            "-map",
            f"{len(colors)}:a",
        ]
    else:
        cmd += ["-i", str(wav), "-map", "0:v", "-map", "1:a"]
    cmd += [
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
        "-ar",
        str(SR),
        "-ac",
        "2",
        "-shortest",
        str(path),
    ]
    _run(cmd)
    return path


def _write_plan(path: Path, video_id: str, segments: list[dict]) -> Path:
    path.write_text(
        json.dumps({"video": video_id, "segments": segments}, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("render_pf_verify")
    ws = Workspace(root / "ws").ensure()
    color_clip = _make_clip(root / "red_blue.mp4", colors=["red", "blue"])
    green_clip = _make_clip(root / "green.mp4", colors=["green"])
    vid_color = analyze_video(ws, color_clip, fps=1.0, embedder_name="hash")
    vid_green = analyze_video(ws, green_clip, fps=1.0, embedder_name="hash")
    valid_plan = _write_plan(
        root / "valid_plan.json",
        vid_color,
        [
            {"start_t": 0.0, "end_t": 1.0, "reason": "红场"},
            {"start_t": 1.0, "end_t": 2.0, "reason": "蓝场"},
        ],
    )
    # 同色连续源：1.0s 边界无视觉硬切，verify 的 qc 会报 EXPECTED_CUT_MISSING
    soft_plan = _write_plan(
        root / "soft_plan.json",
        vid_green,
        [
            {"start_t": 0.0, "end_t": 1.0, "reason": "绿1"},
            {"start_t": 1.0, "end_t": 2.0, "reason": "绿2"},
        ],
    )
    lint_bad_plan = _write_plan(
        root / "lint_bad_plan.json",
        vid_color,
        [
            {"start_t": 0.0, "end_t": 1.0},
            {"start_t": 1.0, "end_t": 2.0, "reason": "蓝场"},
        ],
    )
    out_of_range_plan = _write_plan(
        root / "out_of_range_plan.json",
        vid_color,
        [
            {"start_t": 0.0, "end_t": 1.0, "reason": "红场"},
            {"start_t": 50.0, "end_t": 51.0, "reason": "越界"},
        ],
    )
    bad_field_plan = root / "bad_field_plan.json"
    bad_field_plan.write_text(
        json.dumps(
            {
                "video": vid_color,
                "segments": [{"start_t": "x", "end_t": 1.0, "reason": "坏字段"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    overlap_plan = _write_plan(
        root / "overlap_plan.json",
        vid_color,
        [
            {"start_t": 0.0, "end_t": 0.8, "reason": "被复用"},
            {"start_t": 0.4, "end_t": 1.2, "reason": "复用"},
        ],
    )
    bgm = _make_source_audio(root / "bgm.wav", dur=2.0, seed=777)
    return SimpleNamespace(
        root=root,
        ws=ws,
        valid_plan=valid_plan,
        soft_plan=soft_plan,
        lint_bad_plan=lint_bad_plan,
        out_of_range_plan=out_of_range_plan,
        bad_field_plan=bad_field_plan,
        overlap_plan=overlap_plan,
        bgm=bgm,
    )


def test_render_preflight_verify_pass_brief_json(env):
    out = env.root / "pass_out.mp4"
    res = _invoke(
        [
            "render",
            env.valid_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--preflight",
            "--verify",
            "--json",
            "--brief",
            "--quiet",
        ]
    )
    assert res.exit_code == 0, res.output
    assert len(res.stdout.splitlines()) == 1
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["output"] == str(out.resolve())
    assert out.is_file() and Path(str(out) + ".cuts.json").is_file()
    # preflight 块：lint/repeats/qc_preflight 计数齐全且通过
    pf = data["preflight"]
    assert pf["ok"] is True
    assert pf["lint"]["ok"] is True and pf["lint"]["error_count"] == 0
    assert set(pf["repeats"]) >= {
        "candidates",
        "cross_segment",
        "source_overlaps",
        "skipped",
    }
    assert pf["qc_preflight"]["internal_cuts"] == 0
    assert pf["qc_preflight"]["soft_seams"] == 0
    assert isinstance(pf["warning_counts"]["total"], int)
    # verify 块：qc + audio_check + cuts 计数 + flow_check + failed
    verify = data["verify"]
    assert verify["failed"] is False
    qc = verify["qc"]
    assert qc["ok"] is True and qc["verdict"] == "pass"
    assert qc["issues"] == []
    assert set(qc["audio_check"]) == {
        "status",
        "max_lag_ms",
        "mismatches",
        "skipped",
    }
    assert qc["audio_check"]["status"] == "pass"
    assert qc["audio_check"]["mismatches"] == 0
    assert isinstance(qc["audio_check"]["max_lag_ms"], (int, float))
    assert qc["cuts"]["expected"] == 1 and qc["cuts"]["detected"] == 1
    assert qc["cuts"]["missing"] == 0 and qc["cuts"]["extra"] == 0
    flow = verify["flow_check"]
    assert flow["ok"] is True and flow["score"] >= 7
    assert set(flow["counts"]) >= {"findings", "warn", "error", "by_rule"}
    assert flow["issues"] == []

    projected = _invoke(
        [
            "render",
            env.valid_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--preflight",
            "--verify",
            "--json",
            "--brief",
            "--fields",
            "verify.qc.ok,verify.qc.audio_check.status,verify.failed,preflight.ok",
            "--quiet",
        ]
    )
    assert projected.exit_code == 0, projected.output
    pdata = json.loads(projected.stdout)
    assert pdata == {
        "ok": True,
        "preflight": {"ok": True},
        "verify": {
            "qc": {"ok": True, "audio_check": {"status": "pass"}},
            "failed": False,
        },
    }


def test_render_verify_text_summary_line(env, tmp_path):
    out = tmp_path / "text_out.mp4"
    res = _invoke(
        [
            "render",
            env.valid_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--verify",
            "--brief",
            "--quiet",
        ]
    )
    assert res.exit_code == 0, res.output
    lines = res.stdout.strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("render ok=true")
    assert lines[1].startswith("verify ok=true")
    assert "audio_check=pass" in lines[1]
    assert "flow_check ok=true" in lines[1]


def test_render_preflight_dry_run_and_fields(env, tmp_path):
    out = tmp_path / "never.mp4"
    res = _invoke(
        [
            "render",
            env.valid_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--dry-run",
            "--preflight",
            "--json",
            "--brief",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["expected_duration"] > 1.0
    assert data["preflight"]["ok"] is True
    assert data["preflight"]["lint"]["error_count"] == 0
    assert "qc_preflight" in data and "internal_cuts" in data["qc_preflight"]
    assert not out.exists() and not Path(str(out) + ".cuts.json").exists()
    assert not (out.parent / (out.stem + "_parts")).exists()

    projected = _invoke(
        [
            "render",
            env.valid_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--dry-run",
            "--preflight",
            "--json",
            "--brief",
            "--fields",
            "ok,preflight.ok,preflight.qc_preflight.soft_seams",
        ]
    )
    assert projected.exit_code == 0, projected.output
    pdata = json.loads(projected.stdout)
    assert set(pdata) == {"ok", "preflight"}
    assert pdata["preflight"]["ok"] is True
    assert "soft_seams" in pdata["preflight"]["qc_preflight"]

    text = _invoke(
        [
            "render",
            env.valid_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--dry-run",
            "--preflight",
            "--brief",
        ]
    )
    assert text.exit_code == 0, text.output
    lines = text.stdout.strip().splitlines()
    assert 2 <= len(lines) <= 3
    assert lines[-1].startswith("preflight ok=true")


def test_preflight_repeats_overlap_only_warns(env, tmp_path):
    out = tmp_path / "overlap.mp4"
    res = _invoke(
        [
            "render",
            env.overlap_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--dry-run",
            "--preflight",
            "--json",
            "--brief",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    pf = data["preflight"]
    assert pf["ok"] is True
    assert pf["repeats"]["source_overlaps"] == 1
    assert pf["warning_counts"]["repeats"] >= 1
    assert any("同源区间重用" in w for w in pf["warnings"])
    assert not out.exists()


def test_render_preflight_lint_error_blocks_without_output(env, tmp_path):
    out = tmp_path / "should_not_exist.mp4"
    res = _invoke(
        [
            "render",
            env.lint_bad_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--preflight",
            "--json",
            "--brief",
            "--quiet",
        ]
    )
    assert res.exit_code == 3, res.output
    assert not out.exists() and not Path(str(out) + ".cuts.json").exists()
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["stage"] == "preflight"
    assert data["errors"] and all(len(e) <= 160 for e in data["errors"])
    assert data["errors"][0].startswith("lint R6")
    pf = data["preflight"]
    assert pf["ok"] is False
    assert pf["lint"]["ok"] is False and pf["lint"]["error_count"] == 1
    assert pf["lint"]["errors"][0]["code"] == "R6"
    assert len(pf["lint"]["errors"][0]["message"]) <= 80
    assert "verify" not in data

    projected = _invoke(
        [
            "render",
            env.lint_bad_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--preflight",
            "--json",
            "--brief",
            "--fields",
            "ok,errors,preflight.lint.error_count",
            "--quiet",
        ]
    )
    assert projected.exit_code == 3, projected.output
    pdata = json.loads(projected.stdout)
    assert set(pdata) == {"ok", "errors", "preflight"}
    assert pdata["preflight"]["lint"]["error_count"] == 1
    assert all(len(e) <= 160 for e in pdata["errors"])

    text = _invoke(
        [
            "render",
            env.lint_bad_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--preflight",
            "--quiet",
        ]
    )
    assert text.exit_code == 3, text.output
    assert "preflight ok=false" in text.stdout
    assert "错误:" in text.stdout and "lint R6" in text.stdout
    assert not out.exists()

    dry = _invoke(
        [
            "render",
            env.lint_bad_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--dry-run",
            "--preflight",
            "--json",
            "--brief",
        ]
    )
    assert dry.exit_code == 3, dry.output
    ddata = json.loads(dry.stdout)
    assert ddata["ok"] is False and ddata["preflight"]["ok"] is False
    assert any("lint R6" in e for e in ddata["errors"])
    assert not out.exists()


def test_render_preflight_render_validation_and_bad_field(env, tmp_path):
    out = tmp_path / "invalid.mp4"
    res = _invoke(
        [
            "render",
            env.out_of_range_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--preflight",
            "--json",
            "--brief",
            "--quiet",
        ]
    )
    assert res.exit_code == 3, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["stage"] == "preflight"
    assert data["preflight"]["ok"] is False
    assert any("超出片长" in e for e in data["errors"])
    assert all(len(e) <= 160 for e in data["errors"])
    assert not out.exists()

    bad = _invoke(
        [
            "render",
            env.bad_field_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--preflight",
            "--json",
            "--brief",
            "--quiet",
        ]
    )
    assert bad.exit_code == 3, bad.output
    bdata = json.loads(bad.stdout)
    assert bdata["ok"] is False and bdata["preflight"]["ok"] is False
    assert bdata["errors"] and "start_t/end_t" in bdata["errors"][0]
    assert not out.exists()


def test_render_verify_failure_keeps_output_exit_3(env, tmp_path):
    out = tmp_path / "soft_out.mp4"
    res = _invoke(
        [
            "render",
            env.soft_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--verify",
            "--json",
            "--brief",
            "--quiet",
        ]
    )
    assert res.exit_code == 3, res.output
    assert out.is_file() and Path(str(out) + ".cuts.json").is_file()
    data = json.loads(res.stdout)
    assert data["ok"] is False
    assert data["output"] == str(out.resolve())
    verify = data["verify"]
    assert verify["failed"] is True
    assert verify["qc"]["ok"] is False and verify["qc"]["verdict"] == "fail"
    codes = [i["code"] for i in verify["qc"]["issues"]]
    assert "EXPECTED_CUT_MISSING" in codes
    assert verify["qc"]["cuts"]["missing"] == 1
    assert set(verify["qc"]["audio_check"]) == {
        "status",
        "max_lag_ms",
        "mismatches",
        "skipped",
    }
    assert verify["flow_check"]["ok"] is True
    assert "preflight" not in data

    text_out = tmp_path / "soft_text.mp4"
    text = _invoke(
        [
            "render",
            env.soft_plan,
            "-o",
            text_out,
            "-w",
            env.ws.root,
            "--verify",
            "--quiet",
        ]
    )
    assert text.exit_code == 3, text.output
    assert text_out.is_file()
    assert "verify ok=false" in text.stdout
    assert "EXPECTED_CUT_MISSING" in text.stdout
    assert "成片：" in text.stdout


def test_verify_failed_path_unit_and_tampered_edl(env, tmp_path):
    qc_ok = {
        "ok": True,
        "verdict": "pass",
        "issues": [],
        "audio_check": {
            "status": "pass",
            "max_lag_ms": 12.3,
            "mismatches": [],
            "skipped": 0,
        },
        "cuts": {
            "detected": 1,
            "check": {"expected": 1, "missing": [], "extra": []},
        },
        "duration": {"expected": 2.0},
    }
    flow_ok = {"score": 10, "verdict": "流畅度 10/10", "findings": []}
    ok = build_verify_payload(qc_ok, flow_ok)
    assert ok["failed"] is False
    assert ok["qc"]["audio_check"] == {
        "status": "pass",
        "max_lag_ms": 12.3,
        "mismatches": 0,
        "skipped": 0,
    }
    assert ok["qc"]["cuts"] == {
        "expected": 1,
        "detected": 1,
        "missing": 0,
        "extra": 0,
    }

    qc_fail = {
        **qc_ok,
        "ok": False,
        "verdict": "fail",
        "issues": [
            {
                "severity": "error",
                "code": "DURATION_MISMATCH",
                "message": "错" * 200,
            }
        ],
    }
    failed = build_verify_payload(qc_fail, flow_ok)
    assert failed["failed"] is True
    assert failed["qc"]["ok"] is False
    assert failed["qc"]["duration_ok"] is False
    assert len(failed["qc"]["issues"][0]["message"]) <= 80

    flow_bad = {
        "score": 5,
        "verdict": "流畅度 5/10：1 项待修",
        "findings": [
            {"level": "warn", "rule": "A1", "message": "剪点响度跳变"}
        ],
    }
    flow_failed = build_verify_payload(qc_ok, flow_bad)
    assert flow_failed["qc"]["ok"] is True
    assert flow_failed["flow_check"]["ok"] is False
    assert flow_failed["flow_check"]["counts"]["findings"] == 1
    assert flow_failed["flow_check"]["issues"][0]["rule"] == "A1"
    assert flow_failed["failed"] is True

    err = build_verify_payload(None, None, qc_error="boom", flow_error="bang")
    assert err["failed"] is True
    assert err["qc"]["issues"][0]["code"] == "VERIFY_QC_FAILED"
    assert err["flow_check"]["issues"][0]["rule"] == "FLOW_ERROR"

    plan = json.loads(env.valid_plan.read_text(encoding="utf-8"))
    out = tmp_path / "tampered.mp4"
    render_plan(env.ws, plan, out)
    cuts_path = Path(str(out) + ".cuts.json")
    cuts = json.loads(cuts_path.read_text(encoding="utf-8"))
    cuts["duration"] = 9.9
    cuts_path.write_text(json.dumps(cuts, ensure_ascii=False), encoding="utf-8")
    result = run_verify(out, ws=env.ws, plan=plan)
    assert result["failed"] is True
    assert result["qc"]["ok"] is False
    assert result["qc"]["duration_ok"] is False
    assert any(i["code"] == "DURATION_MISMATCH" for i in result["qc"]["issues"])
    assert set(result["qc"]["audio_check"]) == {
        "status",
        "max_lag_ms",
        "mismatches",
        "skipped",
    }


def test_verify_with_music_and_target_lufs(env, tmp_path):
    out = tmp_path / "music_out.mp4"
    res = _invoke(
        [
            "render",
            env.valid_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--preflight",
            "--verify",
            "--music",
            env.bgm,
            "--music-volume",
            "0.3",
            "--target-lufs",
            "-18",
            "--json",
            "--quiet",
        ]
    )
    assert res.exit_code == 0, res.output
    assert out.is_file()
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["target_lufs"] == -18.0
    assert data["preflight"]["ok"] is True
    assert data["verify"]["failed"] is False
    assert data["verify"]["qc"]["ok"] is True
    assert data["verify"]["flow_check"]["ok"] is True


def test_black_head_cuts_no_segment0_or_black_hard_cut_and_verify_passes(env, tmp_path):
    plan = json.loads(env.valid_plan.read_text(encoding="utf-8"))
    plan["black_head"] = 0.5
    plan["black_tail"] = 0.5
    plan_file = tmp_path / "black_head_plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "black_head_out.mp4"
    res = _invoke(
        [
            "render",
            plan_file,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--verify",
            "--json",
            "--quiet",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["verify"]["failed"] is False
    assert data["verify"]["qc"]["ok"] is True
    assert data["verify"]["qc"]["cuts"]["expected"] == 1
    assert data["verify"]["qc"]["cuts"]["missing"] == 0
    assert data["verify"]["qc"]["cuts"]["extra"] == 0
    cuts = json.loads(Path(str(out) + ".cuts.json").read_text(encoding="utf-8"))
    assert [p["type"] for p in cuts["parts"]] == ["black", "seg", "seg", "black"]
    fps = float(cuts["fps"])
    assert cuts["parts"][0]["frames"] == round(0.5 * fps)
    assert cuts["seams_out"] == [
        pytest.approx(0.5, abs=1e-3),
        pytest.approx(1.5, abs=1e-3),
        pytest.approx(2.5, abs=1e-3),
    ]
    assert all(
        c["after_type"] != "black" and c["segment"] >= 1 for c in cuts["cuts"]
    )
    assert [c["actual_t"] for c in cuts["cuts"]] == [
        pytest.approx(1.5, abs=1e-3),
        pytest.approx(2.5, abs=1e-3),
    ]
    assert not (tmp_path / "black_head_out_parts").exists()


def test_render_without_new_flags_unchanged(env, tmp_path):
    out = tmp_path / "plain.mp4"
    res = _invoke(
        [
            "render",
            env.valid_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--json",
            "--brief",
            "--quiet",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert "verify" not in data and "preflight" not in data

    dry = _invoke(
        [
            "render",
            env.valid_plan,
            "-o",
            out,
            "-w",
            env.ws.root,
            "--dry-run",
            "--json",
            "--brief",
        ]
    )
    assert dry.exit_code == 0, dry.output
    ddata = json.loads(dry.stdout)
    assert ddata["ok"] is True
    assert "preflight" not in ddata
    assert set(ddata["qc_preflight"]) == {
        "internal_cuts",
        "soft_seams",
        "warnings",
    }
