"""--brief 紧凑输出：render/qc/lint 的 text、--json、--json --brief 与默认不变、体积对比。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from cutlens import agentout
from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.workspace import Workspace

runner = CliRunner()

FFMPEG = shutil.which("ffmpeg")


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-800:]


def _make_clip(
    path: Path,
    *,
    duration: float = 2.0,
    fps: int = 10,
    size: tuple[int, int] = (160, 90),
    color: str = "green",
) -> Path:
    if not FFMPEG:
        pytest.skip("本机没有 ffmpeg")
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


def _long_plan(path: Path, count: int = 30) -> Path:
    path.write_text(
        json.dumps(
            {
                "segments": [
                    {"start_t": i * 4.0, "end_t": (i + 1) * 4.0, "reason": f"段{i}"}
                    for i in range(count)
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


# ── lint ──────────────────────────────────────────────────────────────


def test_lint_brief_text_json_default_and_size(tmp_path):
    plan = _long_plan(tmp_path / "plan.json", count=30)

    full_text = _invoke(["lint", plan])
    assert full_text.exit_code == 0, full_text.output
    assert "lint 发现" in full_text.stdout and "段 1" in full_text.stdout
    brief_text = _invoke(["lint", plan, "--brief"])
    assert brief_text.exit_code == 0, brief_text.output
    assert len(brief_text.stdout.strip().splitlines()) == 1
    line = brief_text.stdout.strip()
    assert line.startswith("lint ok=true")
    assert "errors=0" in line and "warnings=" in line and "suppressed=0" in line
    assert len(brief_text.stdout) <= len(full_text.stdout) / 3

    full_json = _invoke(["lint", plan, "--json"])
    assert full_json.exit_code == 0, full_json.output
    full_data = json.loads(full_json.stdout)
    assert full_data["schema_version"] == 1
    assert full_data["findings"] and "rule" in full_data["findings"][0]
    assert list(full_data)[:2] == ["schema_version", "ok"]

    brief_json = _invoke(["lint", plan, "--json", "--brief"])
    assert brief_json.exit_code == 0, brief_json.output
    assert len(brief_json.stdout.splitlines()) == 1
    assert brief_json.stderr == ""
    data = json.loads(brief_json.stdout)
    assert set(data) == {"ok", "errors", "warnings", "suppressed"}
    assert data["ok"] is True and data["suppressed"] == 0
    assert len(data["errors"]) == 0
    assert len(data["warnings"]) == agentout.BRIEF_ITEM_LIMIT
    for item in data["warnings"]:
        assert set(item) == {"code", "message"}
        assert len(item["message"]) <= agentout.BRIEF_LINT_MESSAGE_MAX
    assert len(brief_json.stdout) <= len(full_json.stdout) / 3

    # 抑制计数（long_take 抑制节奏建议）
    suppressed = _invoke(["lint", plan, "--style", "long_take", "--brief"])
    assert suppressed.exit_code == 0
    assert "suppressed=" in suppressed.stdout
    assert "suppressed=0" not in suppressed.stdout
    suppressed_json = json.loads(
        _invoke(["lint", plan, "--style", "long_take", "--json", "--brief"]).stdout
    )
    assert suppressed_json["warnings"] == []
    assert suppressed_json["suppressed"] == 31

    # --json --brief --fields：先 brief 再投影
    projected = _invoke(
        ["lint", plan, "--json", "--brief", "--fields", "ok,suppressed"]
    )
    assert projected.exit_code == 0
    pdata = json.loads(projected.stdout)
    assert set(pdata) == {"ok", "suppressed"}


def test_lint_brief_keeps_error_exit_code_and_codes(tmp_path):
    plan = tmp_path / "bad.json"
    plan.write_text(
        json.dumps(
            {
                "fade_in": -1,
                "segments": [{"start_t": 0.0, "end_t": 2.0, "reason": "x"}],
            }
        ),
        encoding="utf-8",
    )
    brief_text = _invoke(["lint", plan, "--brief"])
    assert brief_text.exit_code == 3
    assert "lint ok=false" in brief_text.stdout
    assert "errors=1" in brief_text.stdout

    brief_json = _invoke(["lint", plan, "--json", "--brief"])
    assert brief_json.exit_code == 3
    data = json.loads(brief_json.stdout)
    assert data["ok"] is False
    assert data["errors"] and data["errors"][0]["code"] == "R10"
    assert len(data["errors"][0]["message"]) <= agentout.BRIEF_LINT_MESSAGE_MAX

    # 默认输出仍保留旧字段
    full_json = _invoke(["lint", plan, "--json"])
    assert full_json.exit_code == 3
    full_data = json.loads(full_json.stdout)
    assert full_data["schema_version"] == 1
    assert full_data["errors"] == 1
    assert full_data["findings"][0]["level"] == "error"


# ── render ────────────────────────────────────────────────────────────


@pytest.fixture()
def render_env(tmp_path):
    clip = _make_clip(tmp_path / "clip.mp4", duration=2.0, fps=10)
    ws = Workspace(tmp_path / "ws").ensure()
    video_id = analyze_video(ws, clip, fps=1.0, embedder_name="hash")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "video": video_id,
                "segments": [
                    {"start_t": 0.0, "end_t": 1.0, "reason": "开场"},
                    {"start_t": 1.0, "end_t": 2.0, "reason": "收尾"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return SimpleNamespace(ws=ws, clip=clip, plan=plan_path, video_id=video_id)


def test_render_dry_run_brief_text_json_default_and_size(render_env):
    ws, plan = render_env.ws, render_env.plan

    full_text = _invoke(["render", plan, "--dry-run", "-w", ws.root])
    assert full_text.exit_code == 0, full_text.output
    assert "# render 预检" in full_text.stdout and "分段：" in full_text.stdout
    brief_text = _invoke(["render", plan, "--dry-run", "-w", ws.root, "--brief"])
    assert brief_text.exit_code == 0, brief_text.output
    lines = brief_text.stdout.strip().splitlines()
    assert 1 <= len(lines) <= 2
    assert lines[0].startswith("render dry-run ok=true")
    for fragment in ("输出=", "期望=", "段=2", "警告="):
        assert fragment in lines[0]
    assert len(brief_text.stdout) <= len(full_text.stdout) / 3

    full_json = _invoke(["render", plan, "--dry-run", "-w", ws.root, "--json"])
    assert full_json.exit_code == 0, full_json.output
    full_data = json.loads(full_json.stdout)
    assert full_data["schema_version"] == 1
    assert full_data["dry_run"] is True
    assert "parts" in full_data and "segments" in full_data

    brief_json = _invoke(
        ["render", plan, "--dry-run", "-w", ws.root, "--json", "--brief"]
    )
    assert brief_json.exit_code == 0, brief_json.output
    assert len(brief_json.stdout.splitlines()) == 1
    assert brief_json.stderr == ""
    data = json.loads(brief_json.stdout)
    required = {
        "ok",
        "errors",
        "warnings",
        "expected_duration",
        "fps",
        "cuts_fixed",
        "frame_mismatches",
        "qc_preflight",
    }
    assert required <= set(data)
    assert data["ok"] is True
    assert data["errors"] == [] and isinstance(data["warnings"], list)
    assert data["expected_duration"] > 1.0
    assert set(data["qc_preflight"]) == {
        "internal_cuts",
        "soft_seams",
        "warnings",
    }
    assert all(isinstance(v, int) for v in data["qc_preflight"].values())
    if "plan_snapshot" in data:
        assert set(data["plan_snapshot"]) == {"rev", "segment_count"}
    assert len(brief_json.stdout) <= len(full_json.stdout) / 3

    projected = _invoke(
        [
            "render",
            plan,
            "--dry-run",
            "-w",
            ws.root,
            "--json",
            "--brief",
            "--fields",
            "ok,expected_duration",
        ]
    )
    assert projected.exit_code == 0, projected.output
    assert set(json.loads(projected.stdout)) == {"ok", "expected_duration"}


def test_render_dry_brief_soft_seams_counts_only_soft_and_matches_preflight(
    tmp_path,
):
    if not FFMPEG:
        pytest.skip("本机没有 ffmpeg")
    ws = Workspace(tmp_path / "ws").ensure()
    red = _make_clip(tmp_path / "red.mp4", duration=2.0, fps=10, color="red")
    blue = _make_clip(tmp_path / "blue.mp4", duration=2.0, fps=10, color="blue")
    red_id = analyze_video(ws, red, fps=1.0, embedder_name="hash")
    blue_id = analyze_video(ws, blue, fps=1.0, embedder_name="hash")
    plan = tmp_path / "hard_plan.json"
    plan.write_text(
        json.dumps(
            {
                "segments": [
                    {"video": red_id, "start_t": 0.0, "end_t": 1.0, "reason": "红"},
                    {"video": blue_id, "start_t": 0.0, "end_t": 1.0, "reason": "蓝"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    full = _invoke(["render", plan, "--dry-run", "-w", ws.root, "--json"])
    assert full.exit_code == 0, full.output
    seams = json.loads(full.stdout)["qc_preflight"]["soft_seams"]
    assert len(seams) == 1 and seams[0]["soft"] is False

    brief = _invoke(
        ["render", plan, "--dry-run", "-w", ws.root, "--json", "--brief"]
    )
    assert brief.exit_code == 0, brief.output
    brief_data = json.loads(brief.stdout)
    assert brief_data["qc_preflight"]["soft_seams"] == 0
    assert brief_data["qc_preflight"]["soft_seams"] == sum(
        1 for seam in seams if seam.get("soft")
    )

    pre = _invoke(
        [
            "render",
            plan,
            "--dry-run",
            "-w",
            ws.root,
            "--json",
            "--brief",
            "--preflight",
        ]
    )
    assert pre.exit_code == 0, pre.output
    pre_data = json.loads(pre.stdout)
    assert pre_data["qc_preflight"]["soft_seams"] == 0
    assert (
        pre_data["qc_preflight"]["soft_seams"]
        == pre_data["preflight"]["qc_preflight"]["soft_seams"]
    )


def test_render_real_brief_text_json_and_size(render_env, tmp_path):
    ws, plan = render_env.ws, render_env.plan
    out = tmp_path / "out.mp4"

    full_json = _invoke(
        ["render", plan, "-o", out, "-w", ws.root, "--json", "--quiet"]
    )
    assert full_json.exit_code == 0, full_json.output
    full_data = json.loads(full_json.stdout)
    assert full_data["schema_version"] == 1 and full_data["ok"] is True
    assert Path(full_data["output"]) == out.resolve()
    assert "cuts_file" in full_data and Path(full_data["cuts_file"]).is_file()
    assert "plan_snapshot" in full_data

    brief_json = _invoke(
        [
            "render",
            plan,
            "-o",
            out,
            "-w",
            ws.root,
            "--json",
            "--brief",
            "--quiet",
        ]
    )
    assert brief_json.exit_code == 0, brief_json.output
    assert len(brief_json.stdout.splitlines()) == 1
    data = json.loads(brief_json.stdout)
    for key in (
        "ok",
        "errors",
        "warnings",
        "duration",
        "fps",
        "cuts_fixed",
        "frame_mismatches",
    ):
        assert key in data
    assert data["ok"] is True and data["errors"] == []
    assert data["duration"] > 1.0
    assert data["output"] == full_data["output"]
    assert data["cuts_file"] == full_data["cuts_file"]
    if "plan_snapshot" in data:
        assert set(data["plan_snapshot"]) == {"rev", "segment_count"}
    # 实渲 JSON 含成片/cuts_file 两条长路径，仍应明显小于完整输出
    assert len(brief_json.stdout) < len(full_json.stdout) * 0.8

    brief_text = _invoke(
        ["render", plan, "-o", out, "-w", ws.root, "--brief", "--quiet"]
    )
    assert brief_text.exit_code == 0, brief_text.output
    assert len(brief_text.stdout.strip().splitlines()) == 1
    line = brief_text.stdout.strip()
    assert line.startswith("render ok=true")
    for fragment in ("输出=", "时长=", "段=2", "警告="):
        assert fragment in line

    full_text = _invoke(["render", plan, "-o", out, "-w", ws.root, "--quiet"])
    assert full_text.exit_code == 0, full_text.output
    assert "成片：" in full_text.stdout and "下一步：" in full_text.stdout
    assert len(brief_text.stdout) <= len(full_text.stdout) / 3

    projected = _invoke(
        [
            "render",
            plan,
            "-o",
            out,
            "-w",
            ws.root,
            "--json",
            "--brief",
            "--quiet",
            "--fields",
            "ok,duration",
        ]
    )
    assert projected.exit_code == 0, projected.output
    pdata = json.loads(projected.stdout)
    assert set(pdata) == {"ok", "duration"}

    default_fields = _invoke(
        [
            "render",
            plan,
            "-o",
            out,
            "-w",
            ws.root,
            "--json",
            "--quiet",
            "--fields",
            "output,duration",
        ]
    )
    assert default_fields.exit_code == 0, default_fields.output
    fdata = json.loads(default_fields.stdout)
    assert set(fdata) == {"schema_version", "ok", "output", "duration"}


# ── qc ────────────────────────────────────────────────────────────────


def test_qc_brief_text_json_default_and_size(tmp_path):
    clip = _make_clip(tmp_path / "clip.mp4", duration=1.0, fps=10)
    ws = tmp_path / "ws"

    full_text = _invoke(["qc", clip, "-w", ws])
    assert full_text.exit_code == 0, full_text.output
    assert "QC 通过" in full_text.stdout
    brief_text = _invoke(["qc", clip, "-w", ws, "--brief"])
    assert brief_text.exit_code == 0, brief_text.output
    assert len(brief_text.stdout.strip().splitlines()) == 1
    line = brief_text.stdout.strip()
    assert line.startswith("qc verdict=pass")
    assert "issues=0" in line and "audio_check=" in line

    full_json = _invoke(["qc", clip, "-w", ws, "--json"])
    assert full_json.exit_code == 0, full_json.output
    full_data = json.loads(full_json.stdout)
    assert full_data["schema_version"] == 1 and full_data["verdict"] == "pass"
    assert "video" in full_data and "cuts" in full_data and "issues" in full_data

    brief_json = _invoke(["qc", clip, "-w", ws, "--json", "--brief"])
    assert brief_json.exit_code == 0, brief_json.output
    assert len(brief_json.stdout.splitlines()) == 1
    data = json.loads(brief_json.stdout)
    assert set(data) >= {"ok", "verdict", "issues", "audio_check", "cuts"}
    assert data["ok"] is True and data["verdict"] == "pass"
    assert data["issues"] == []
    assert set(data["audio_check"]) == {
        "status",
        "max_lag_ms",
        "mismatches",
        "skipped",
    }
    assert data["audio_check"]["status"] == "skipped"
    assert isinstance(data["audio_check"]["mismatches"], int)
    assert set(data["cuts"]) == {"expected", "detected", "missing", "extra"}
    assert "duration_ok" in data and data["duration_ok"] is None
    assert len(brief_json.stdout) <= len(full_json.stdout) / 3

    projected = _invoke(
        [
            "qc",
            clip,
            "-w",
            ws,
            "--json",
            "--brief",
            "--fields",
            "ok,verdict,issues",
        ]
    )
    assert projected.exit_code == 0, projected.output
    assert set(json.loads(projected.stdout)) == {"ok", "verdict", "issues"}

    default_fields = _invoke(
        ["qc", clip, "-w", ws, "--json", "--fields", "verdict,cuts.detected"]
    )
    assert default_fields.exit_code == 0, default_fields.output
    fdata = json.loads(default_fields.stdout)
    assert fdata == {
        "schema_version": 1,
        "ok": True,
        "verdict": "pass",
        "cuts": {"detected": full_data["cuts"]["detected"]},
    }


def test_qc_brief_issues_duration_and_exit_code(tmp_path):
    clip = _make_clip(tmp_path / "clip.mp4", duration=1.0, fps=10)
    ws = tmp_path / "ws"

    brief_json = _invoke(
        [
            "qc",
            clip,
            "-w",
            ws,
            "--expect-duration",
            "9.0",
            "--json",
            "--brief",
        ]
    )
    assert brief_json.exit_code == 3, brief_json.output
    data = json.loads(brief_json.stdout)
    assert data["ok"] is False and data["verdict"] == "fail"
    assert data["duration_ok"] is False
    assert data["issues"]
    assert data["issues"][0]["code"] == "DURATION_MISMATCH"
    assert len(data["issues"][0]["message"]) <= 80
    assert "data" not in data["issues"][0]

    brief_text = _invoke(
        ["qc", clip, "-w", ws, "--expect-duration", "9.0", "--brief"]
    )
    assert brief_text.exit_code == 3
    assert len(brief_text.stdout.strip().splitlines()) == 1
    line = brief_text.stdout.strip()
    assert "verdict=fail" in line and "DURATION_MISMATCH" in line


def test_brief_unit_builders_truncate_and_shape():
    assert len(agentout.clip_text("字" * 200)) == 80
    assert agentout.clip_text("字" * 200).endswith("…")
    assert agentout.clip_text("短") == "短"
    assert agentout.BRIEF_LINT_MESSAGE_MAX == 200

    preset_msg = "段 1 effects[1]：" + "预设 " + "字" * 140
    assert len(preset_msg) > 80 and len(preset_msg) <= 200
    long_msg = "错" * 300
    report = SimpleNamespace(
        errors=[
            SimpleNamespace(rule=f"E{i}", message=long_msg) for i in range(12)
        ],
        warnings=[
            SimpleNamespace(rule=f"W{i}", message=preset_msg) for i in range(12)
        ],
        suppressed=[SimpleNamespace(rule="R1", message="x")] * 3,
    )
    lint = agentout.build_lint_brief(report)
    assert lint["ok"] is False
    assert len(lint["errors"]) == 8 and len(lint["warnings"]) == 8
    assert all(
        len(i["message"]) <= agentout.BRIEF_LINT_MESSAGE_MAX for i in lint["errors"]
    )
    assert all(i["message"].endswith("…") for i in lint["errors"])
    assert all(i["message"] == preset_msg for i in lint["warnings"])
    assert all(set(i) == {"code", "message"} for i in lint["errors"])
    assert lint["suppressed"] == 3

    qc_payload = {
        "ok": False,
        "verdict": "fail",
        "issues": [
            {"severity": "error", "code": f"C{i}", "message": long_msg}
            for i in range(12)
        ],
        "audio_check": {
            "status": "fail",
            "max_lag_ms": 123.4,
            "mismatches": [{"part": 0}, {"part": 1}],
            "skipped": 2,
        },
        "cuts": {
            "detected": 4,
            "check": {"expected": 5, "missing": [1.0, 2.0], "extra": [3.0]},
        },
        "duration": {"expected": 2.0},
    }
    qc = agentout.build_qc_brief(qc_payload)
    assert len(qc["issues"]) == 8
    assert all(len(i["message"]) == 80 and i["message"].endswith("…") for i in qc["issues"])
    assert all(len(i["message"]) <= agentout.BRIEF_MESSAGE_MAX for i in qc["issues"])
    assert all(set(i) == {"code", "message"} for i in qc["issues"])
    assert qc["audio_check"] == {
        "status": "fail",
        "max_lag_ms": 123.4,
        "mismatches": 2,
        "skipped": 2,
    }
    assert qc["cuts"] == {
        "expected": 5,
        "detected": 4,
        "missing": 2,
        "extra": 1,
    }
    assert qc["duration_ok"] is True

    qc_payload["issues"].append(
        {"severity": "error", "code": "DURATION_MISMATCH", "message": "时长偏差"}
    )
    assert agentout.build_qc_brief(qc_payload)["duration_ok"] is False

    no_expect = dict(qc_payload, duration={"actual": 1.0, "expected": None})
    assert agentout.build_qc_brief(no_expect)["duration_ok"] is None

    dry_report = {
        "ok": False,
        "errors": [long_msg] * 12,
        "warnings": [long_msg] * 12,
        "expected_duration": 2.5,
        "fps": 25.0,
        "cuts_fixed": 1,
        "qc_preflight": {
            "internal_cuts": [1, 2, 3],
            "soft_seams": [
                {"out_t": 1.0, "diff": 0.01, "soft": True},
                {"out_t": 2.0, "diff": 0.34, "soft": False},
                {"out_t": 3.0, "diff": 0.5, "soft": False},
            ],
            "warnings": [],
        },
        "plan_snapshot": {
            "snapshot": "a" * 64,
            "rev": "aaaaaaaaaaaa",
            "created": True,
            "segment_count": 2,
        },
    }
    dry = agentout.build_render_dry_brief(dry_report)
    assert len(dry["errors"]) == 8 and len(dry["warnings"]) == 8
    assert all(len(m) <= 80 for m in dry["errors"])
    assert dry["frame_mismatches"] == 0
    assert dry["qc_preflight"] == {
        "internal_cuts": 3,
        "soft_seams": 1,
        "warnings": 0,
    }
    assert dry["plan_snapshot"] == {"rev": "aaaaaaaaaaaa", "segment_count": 2}


def test_explain_fields_templates_project_on_real_payloads(render_env, tmp_path):
    from cutlens import explain
    from cutlens.agentout import project_payload

    fields_text = explain.TOPICS["fields"]["text"]
    templates = {
        "render 预检": "ok,expected_duration,fps,cuts_fixed,errors,warnings",
        "render 实渲": (
            "ok,output,duration,fps,cuts_fixed,frame_mismatches,cuts_file"
        ),
        "qc": "ok,verdict,issues,cuts.detected,audio_check.status",
        "lint": "ok,errors,warnings,suppressed",
        "plan diff": "summary,changed,counts,modified",
        "repeats": (
            "stats.cross_segment_candidates,candidates.index,"
            "candidates.cross_segment"
        ),
    }
    for fields in templates.values():
        assert fields in fields_text, f"explain fields 模板缺失：{fields}"

    def _json(args: list[object]) -> dict:
        res = _invoke(args)
        assert res.exit_code == 0, (args, res.output)
        assert len(res.stdout.splitlines()) == 1, (args, res.stdout)
        return json.loads(res.stdout)

    ws, plan = render_env.ws, render_env.plan
    payloads: dict[str, dict] = {}
    payloads["render 预检"] = _json(
        ["render", plan, "--dry-run", "-w", ws.root, "--json", "--brief"]
    )
    payloads["render 实渲"] = _json(
        [
            "render",
            plan,
            "-o",
            tmp_path / "out.mp4",
            "-w",
            ws.root,
            "--json",
            "--brief",
            "--quiet",
        ]
    )
    assert payloads["render 实渲"]["output"] == str(
        (tmp_path / "out.mp4").resolve()
    )

    qc_clip = _make_clip(tmp_path / "qc.mp4", duration=1.0, fps=10)
    payloads["qc"] = _json(
        ["qc", qc_clip, "-w", tmp_path / "qc_ws", "--json", "--brief"]
    )
    lint_plan = _long_plan(tmp_path / "lint_plan.json", count=4)
    payloads["lint"] = _json(["lint", lint_plan, "--json", "--brief"])

    diff_ws = tmp_path / "diff_ws"
    _json(["plan", "snapshot", plan, "-w", diff_ws, "--json"])
    payloads["plan diff"] = _json(["plan", "diff", plan, "-w", diff_ws, "--json"])

    payloads["repeats"] = _json(
        [
            "repeats",
            "--plan",
            plan,
            "-w",
            ws.root,
            "--min-frames",
            "1",
            "--json",
        ]
    )

    for name, fields in templates.items():
        payload = payloads[name]
        if name != "plan diff" and name != "repeats":
            assert "schema_version" not in payload, name
        projected = project_payload(payload, fields)
        assert "ok" in projected, name
        for raw in fields.split(","):
            root = raw.split(".", 1)[0]
            assert root in projected, (name, raw)
    # 显式验证嵌套路径投影后的结构
    assert "status" in project_payload(
        payloads["qc"], templates["qc"]
    )["audio_check"]
    assert "detected" in project_payload(payloads["qc"], templates["qc"])["cuts"]
    assert "output" in project_payload(payloads["render 实渲"], templates["render 实渲"])
    assert "index" in project_payload(payloads["repeats"], templates["repeats"])[
        "candidates"
    ][0]
    assert "cross_segment" in project_payload(
        payloads["repeats"], templates["repeats"]
    )["candidates"][0]


def test_brief_is_pure_switch(tmp_path):
    plan = _long_plan(tmp_path / "plan.json", count=2)
    res = _invoke(["lint", plan, "--brief", "true"])
    assert res.exit_code == 2
    assert "纯开关" in res.output
