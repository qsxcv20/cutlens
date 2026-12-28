"""读图计量未记录提示：scorecard/bill JSON+文本明确未记录并给出 read-log 命令示例。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.workspace import Workspace

runner = CliRunner()

UNRECORDED_BILL_LINE = (
    "读图：未记录（read-log 未记账，0 不代表真没读图；用 cutlens read-log 记账）"
)


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _json_out(res) -> dict:
    assert res.exit_code == 0, res.output
    return json.loads(res.stdout)


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-600:]


@pytest.fixture(scope="module")
def color_video(tmp_path_factory) -> Path:
    """绿 2s @10fps + 440Hz 正弦音轨。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path_factory.mktemp("media") / "clip.mp4"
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
            "color=c=green:s=160x120:d=2:r=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2:sample_rate=44100",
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


def test_empty_workspace_unrecorded_hints(tmp_path):
    ws_dir = tmp_path / "empty_ws"

    card = _json_out(_invoke(["scorecard", "-w", ws_dir, "--json"]))
    reads = card["reads"]
    assert reads["measured"] is False
    assert reads["recorded"] == 0 and reads["images_read"] == 0
    assert "未记录 read.image" in reads["note"]
    assert "未记录 read.image" in reads["status"]
    assert "cutlens read-log" in reads["note"] and "-w" in reads["note"]
    assert "0 不代表真没读图" in reads["note"]
    assert "cutlens read-log" in reads["read_log_command"]
    assert "-w" in reads["read_log_command"]
    assert any(
        "cutlens read-log" in h and "-w" in h for h in card["hints"]
    ), "scorecard 提示应直接给出 read-log 命令示例"

    stext = _invoke(["scorecard", "-w", ws_dir])
    assert stext.exit_code == 0
    assert "读图计量：未记录 read.image" in stext.stdout
    assert "cutlens read-log" in stext.stdout
    assert "-w" in stext.stdout
    assert "0 不代表真没读图" in stext.stdout

    bill = _json_out(_invoke(["bill", "-w", ws_dir, "--json"]))
    br = bill["reads"]
    assert {"measured", "recorded", "images_read", "note"} <= set(br)
    assert br["measured"] is False and br["recorded"] == 0 and br["images_read"] == 0
    assert "未记录 read.image" in br["note"]
    assert "cutlens read-log" in br["note"]
    assert any(
        "cutlens read-log" in h and "-w" in h for h in bill["hints"]
    ), "bill 提示应直接给出 read-log 命令示例"

    btext = _invoke(["bill", "-w", ws_dir])
    assert btext.exit_code == 0
    assert UNRECORDED_BILL_LINE in btext.stdout
    assert "cutlens read-log" in btext.stdout
    assert "-w" in btext.stdout


def test_video_workspace_unrecorded_then_readlog_measured(tmp_path, color_video):
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, color_video, fps=1.0, embedder_name="hash")

    card = _json_out(_invoke(["scorecard", "-w", ws.root, "--json"]))
    assert card["reads"]["measured"] is False
    assert card["reads"]["images_read"] == 0
    bill = _json_out(_invoke(["bill", "-w", ws.root, "--json"]))
    assert bill["reads"]["measured"] is False
    assert bill["reads"]["recorded"] == 0
    assert bill["reads"]["available_sheets"] == bill["sheets"]
    assert (
        bill["reads"]["available_single_frames"] == bill["vision_frames_read"]
    )
    assert UNRECORDED_BILL_LINE in _invoke(["bill", "-w", ws.root]).stdout

    sheet = ws.root / "sheets" / f"{vid}_ch1_2.jpg"
    frame = ws.root / "frames" / vid / "frame_000001.jpg"
    sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.write_bytes(b"sheet")
    frame.parent.mkdir(parents=True, exist_ok=True)
    frame.write_bytes(b"frame")
    rl = _json_out(
        _invoke(["read-log", sheet, frame, "-w", ws.root, "--json"])
    )
    assert rl["recorded"] == 2 and rl["sheets"] == 1 and rl["frames"] == 1

    card2 = _json_out(_invoke(["scorecard", "-w", ws.root, "--json"]))
    r = card2["reads"]
    assert r["measured"] is True
    assert r["recorded"] == 2 and r["images_read"] == 2
    assert r["sheet_reads"] == 1 and r["frame_reads"] == 1
    assert r["distinct_images"] == 2
    assert "已记录 read.image" in r["status"]
    assert "未记录" not in r["note"]
    assert not any("未记录 read.image" in h for h in card2["hints"])
    stext = _invoke(["scorecard", "-w", ws.root])
    assert stext.exit_code == 0
    assert "读图计量：已读 2 张" in stext.stdout
    assert "自报账·非实测" in stext.stdout
    assert "未记录 read.image" not in stext.stdout

    bill2 = _json_out(_invoke(["bill", "-w", ws.root, "--json"]))
    br = bill2["reads"]
    assert br["measured"] is True
    assert br["recorded"] == 2 and br["images_read"] == 2
    assert br["sheet_reads"] == 1 and br["frame_reads"] == 1
    assert br["distinct_images"] == 2
    assert "未记录" not in br["note"]
    assert not any("未记录 read.image" in h for h in bill2["hints"])
    btext2 = _invoke(["bill", "-w", ws.root])
    assert btext2.exit_code == 0
    assert "读图：已记账 2 张" in btext2.stdout
    assert UNRECORDED_BILL_LINE not in btext2.stdout


def test_malformed_read_events_do_not_crash(tmp_path):
    ws = Workspace(tmp_path / "broken").ensure()
    conn = ws.connect()
    try:
        rows = [
            ("not-a-timestamp", "read.image", "{not json"),
            ("2026-01-01T00:00:00", "read.image", '"just-a-string"'),
            (
                "2026-01-01T00:00:01",
                "read.image",
                json.dumps({"kind": 123, "path": ""}),
            ),
        ]
        for ts, step, detail in rows:
            conn.execute(
                "INSERT INTO events (ts, step, level, message, detail) VALUES (?, ?, ?, ?, ?)",
                (ts, step, "info", "读图", detail),
            )
        conn.commit()
    finally:
        conn.close()

    card = _json_out(_invoke(["scorecard", "-w", ws.root, "--json"]))
    assert card["reads"]["measured"] is True
    assert card["reads"]["images_read"] == 3
    assert card["reads"]["other_reads"] == 3
    assert _invoke(["scorecard", "-w", ws.root]).exit_code == 0

    bill = _json_out(_invoke(["bill", "-w", ws.root, "--json"]))
    assert bill["reads"]["measured"] is True
    assert bill["reads"]["recorded"] == 3
    assert _invoke(["bill", "-w", ws.root]).exit_code == 0


def test_missing_workspace_and_bad_numeric_fields_do_not_crash(tmp_path):
    missing = tmp_path / "never-created" / "ws"
    card = _json_out(_invoke(["scorecard", "-w", missing, "--json"]))
    assert card["videos"] == 0 and card["reads"]["measured"] is False

    # 损坏的 videos 行（无帧/无文件）不应让 bill/scorecard 崩
    ws = Workspace(tmp_path / "bad_video").ensure()
    conn = ws.connect()
    try:
        conn.execute(
            "INSERT INTO videos (id, path, name, duration, width, height, fps, embedder, dim, frame_count, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "vid000000001",
                str(tmp_path / "missing.mp4"),
                "missing.mp4",
                2.0,
                160,
                120,
                10.0,
                "hash",
                8,
                2,
                "2026-01-01T00:00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    bill = _invoke(["bill", "-w", ws.root, "--json"])
    assert bill.exit_code == 0, bill.output
    data = json.loads(bill.stdout)
    assert data["reads"]["measured"] is False
    assert "cutlens read-log" in data["reads"]["note"]
    assert _invoke(["bill", "-w", ws.root]).exit_code == 0
    assert _invoke(["scorecard", "-w", ws.root]).exit_code == 0
