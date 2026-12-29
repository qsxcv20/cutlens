"""cutlens explain：主题完整性、长度上限、JSON 结构、未知主题与文档漂移校验。"""

from __future__ import annotations

import json
import re
from pathlib import Path

from typer.testing import CliRunner

from cutlens import explain
from cutlens.cli import app

runner = CliRunner()

REQUIRED_TOPICS = (
    "plan",
    "fade",
    "transitions",
    "mask_focus",
    "planar_replace",
    "custom",
    "fxkit",
    "music",
    "qc",
    "subtitles",
    "matte",
    "repeats",
    "plan_diff",
    "fields",
)


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def test_all_topics_exist_nonempty_and_within_char_limits():
    assert set(REQUIRED_TOPICS) <= set(explain.TOPICS)
    assert explain.MAX_TOPIC_CHARS == 1200
    assert explain.MAX_LIST_CHARS == 800
    for name in REQUIRED_TOPICS:
        item = explain.TOPICS[name]
        assert item["text"].strip(), name
        assert len(item["text"]) <= 1200, (name, len(item["text"]))
        assert item["summary"].strip(), name
        assert len(item["summary"]) <= 40, (name, len(item["summary"]))
    listing = explain.format_topic_list()
    assert len(listing) <= 800, len(listing)
    for name in REQUIRED_TOPICS:
        assert name in listing
        assert explain.TOPICS[name]["summary"] in listing


def test_explain_list_text_and_json_complete():
    for args in (["explain"], ["explain", "--list"]):
        res = _invoke(args)
        assert res.exit_code == 0, res.output
        out = res.stdout
        assert len(out) <= 800
        for name in REQUIRED_TOPICS:
            assert name in out
            assert explain.TOPICS[name]["summary"] in out

    listed = _invoke(["explain", "--list", "--json"])
    assert listed.exit_code == 0, listed.output
    assert len(listed.stdout.splitlines()) == 1
    data = json.loads(listed.stdout)
    assert set(data) == {"ok", "topics"}
    assert data["ok"] is True
    names = [item["name"] for item in data["topics"]]
    assert names == list(explain.TOPICS)
    assert set(REQUIRED_TOPICS) <= set(names)
    for item in data["topics"]:
        assert set(item) == {"name", "summary"}
        assert 0 < len(item["summary"]) <= 40


def test_explain_topic_text_and_json():
    for name in REQUIRED_TOPICS:
        res = _invoke(["explain", name])
        assert res.exit_code == 0, (name, res.output)
        assert res.stdout.strip() == explain.TOPICS[name]["text"]
        assert len(res.stdout.strip()) <= 1200

        as_json = _invoke(["explain", name, "--json"])
        assert as_json.exit_code == 0, (name, as_json.output)
        assert len(as_json.stdout.splitlines()) == 1
        data = json.loads(as_json.stdout)
        assert set(data) == {"ok", "topic", "text"}
        assert data["ok"] is True
        assert data["topic"] == name
        assert data["text"] == explain.TOPICS[name]["text"]
        assert 0 < len(data["text"]) <= 1200


def test_explain_key_topics_cover_real_parameters():
    plan_text = explain.TOPICS["plan"]["text"]
    for key in ("fade_in", "black_head", "fade_out", "black_tail", "style", "intent", "subtitles"):
        assert key in plan_text
    assert '"segments"' in plan_text

    fade_text = explain.TOPICS["fade"]["text"]
    for key in ("fade_in", "black_head", "fade_out", "black_tail", "transparent", "30", "60"):
        assert key in fade_text
    assert "dry-run/渲染报错" in fade_text and "lint 不查" in fade_text

    mask_text = explain.TOPICS["mask_focus"]["text"]
    for key in (
        "shape",
        "width",
        "height",
        "center",
        "keyframes",
        "keyframe_mode",
        "outside_opacity",
        "outside_color",
        "halo_color",
        "rim_color",
        "feather",
        "fade_in",
        "fade_out",
        "pulse",
        "invert",
        "strength",
        "text",
        "font",
        "font_size",
        "image",
    ):
        assert key in mask_text

    planar_text = explain.TOPICS["planar_replace"]["text"]
    for key in (
        "image",
        "track",
        "expand",
        "feather",
        "background",
        "fit",
        "padding",
        "image_offset",
        "key_color",
        "quads",
    ):
        assert key in planar_text

    custom_text = explain.TOPICS["custom"]["text"]
    for key in (
        '"type":"custom"',
        "module",
        "callable",
        "apply",
        "start_t",
        "end_t",
        "params",
        "plan_dir",
        "mtime",
        "fn(frame, t, u, ctx)",
        "fn(out_frame, in_frame, u, ctx)",
        "uint8",
        "(H,W,3)",
        "width",
        "height",
        "fps",
        "frame_count",
        "duration",
        "frame_index",
        "effect_frame_index",
        "effect_frame_count",
        "effect_index",
        "effect_type",
        "segment_index",
        "after_segment",
        "before_segment",
        "EffectError",
        "matte",
        "--segment",
        "--frames",
        "--sheet",
        "preview",
    ):
        assert key in custom_text, key

    fxkit_text = explain.TOPICS["fxkit"]["text"]
    for key in (
        '"type":"custom"',
        '"preset":"ripple"',
        "cutlens.fxpresets",
        '"params"',
        "ctx[\"params\"]",
        "ripple",
        "shake",
        "zoom_pulse",
        "flash",
        "vignette",
        "grain",
        "rgb_split",
        "glitch",
        "soft_glow",
        "chain",
        "steps",
        "禁嵌套",
        "chain 示例",
        "amplitude_px",
        "strength",
        "envelope",
        "vignette_mask",
        "blend_screen",
        "to_uint8",
        "fx list",
        "fx new",
        "preview",
        "--preset",
        "--json",
        "--segment",
        "--frames",
    ):
        assert key in fxkit_text, key
    assert "未知预设" in fxkit_text and "可选名" in fxkit_text
    assert "校验" in fxkit_text and "可用参数" in fxkit_text
    assert explain.TOPICS["fxkit"]["summary"] == "自定义特效预设简写与 fxkit 起步"

    music_text = explain.TOPICS["music"]["text"]
    for opt in (
        "--music",
        "--music-volume",
        "--music-duck",
        "--no-music-duck",
        "--music-duck-db",
        "--target-lufs",
        "--music-start",
        "--music-replace",
        "--snap-beats",
        "--music-fade-in",
        "--music-fade-out",
    ):
        assert opt in music_text
    assert "RMS" in music_text and "sidechain" not in music_text
    assert "-60..0" in music_text and "真峰值" in music_text
    assert "±1 LU" in music_text

    qc_text = explain.TOPICS["qc"]["text"]
    for opt in (
        "--expected-edl",
        "--only-hard-cuts",
        "--audio-lag-ms",
        "--no-audio-check",
        "--brief",
    ):
        assert opt in qc_text
    assert "audio_check" in qc_text and "max_lag_ms" in qc_text
    assert "duration_ok" in qc_text and "null" in qc_text
    for state in ("disabled", "no_parts", "music_replace"):
        assert state in qc_text, state
    assert "enabled" in qc_text and "status" in qc_text and "reason" in qc_text

    fields_text = explain.TOPICS["fields"]["text"]
    assert fields_text.count("--fields") >= 5


def test_explain_unknown_topic_friendly_error_with_available_list():
    text_res = _invoke(["explain", "nope"])
    assert text_res.exit_code == 2
    assert text_res.stdout == ""
    assert "未知主题" in text_res.stderr and "nope" in text_res.stderr
    for name in REQUIRED_TOPICS:
        assert name in text_res.stderr

    json_res = _invoke(["explain", "nope", "--json"])
    assert json_res.exit_code == 2
    assert len(json_res.stdout.splitlines()) == 1
    data = json.loads(json_res.stdout)
    assert data["ok"] is False
    error = data["error"]
    assert error["code"] == "EXPLAIN_UNKNOWN_TOPIC"
    assert "nope" in error["message"]
    for name in REQUIRED_TOPICS:
        assert name in error["hint"]


def test_explain_options_exist_in_cli_source():
    cli_path = Path(__file__).resolve().parents[1] / "src" / "cutlens" / "cli.py"
    cli_source = cli_path.read_text(encoding="utf-8")
    options: set[str] = set()
    for item in explain.TOPICS.values():
        options.update(re.findall(r"--[a-z][a-z0-9-]*", item["text"]))
    assert options, "主题文本里应包含真实 --option 供漂移校验"
    missing = sorted(opt for opt in options if opt not in cli_source)
    assert not missing, f"explain 文档提到但 cli.py 不存在的选项：{missing}"


def test_music_duck_help_describes_rms_envelope_not_sidechain():
    cli_path = Path(__file__).resolve().parents[1] / "src" / "cutlens" / "cli.py"
    cli_source = cli_path.read_text(encoding="utf-8")
    assert "sidechaincompress" not in cli_source
    assert "RMS" in cli_source and "增益自动化" in cli_source
