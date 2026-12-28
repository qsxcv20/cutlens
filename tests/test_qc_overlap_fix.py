"""qc --expected-edl：重叠转场/黑场窗口不误报，真实硬切仍核对；--only-hard-cuts 过滤。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.cli import app
from cutlens.qc import load_edl, load_edl_expectations
from cutlens.render import render_plan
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


def _make_block_pattern_png(path: Path, blocks: np.ndarray) -> Path:
    img = np.kron(blocks.astype(np.uint8), np.ones((18, 20), dtype=np.uint8)) * 255
    rgb = np.repeat(img[:, :, None], 3, axis=2)
    Image.fromarray(rgb, mode="RGB").save(path)
    return path


def _make_pattern_video(
    path: Path,
    png: Path,
    *,
    duration: float = 2.0,
    fps: int = 25,
    freq: int = 440,
) -> Path:
    _run(
        [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-i",
            str(png),
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:sample_rate=44100:duration={duration}",
            "-t",
            f"{duration}",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "16",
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


def _encode_concat(
    out: Path, colors: list[tuple[str, float]], *, fps: int = 25
) -> Path:
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y"]
    for color, dur in colors:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=160x90:r={fps}:d={dur}",
        ]
    total = sum(d for _, d in colors)
    cmd += [
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=44100:duration={total}",
    ]
    labels = "".join(f"[{i}:v]" for i in range(len(colors)))
    fc = f"{labels}concat=n={len(colors)}:v=1:a=0[v]"
    cmd += ["-filter_complex", fc, "-map", "[v]", "-map", f"{len(colors)}:a"]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out),
    ]
    _run(cmd)
    return out


def _patterns() -> list[np.ndarray]:
    rows, cols = 5, 8
    ii, jj = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    out = [
        (ii + jj) % 2,
        1 - ((ii + jj) % 2),
        jj % 2,
        ii % 2,
        (np.random.default_rng(42).random((rows, cols)) > 0.5).astype(int),
    ]
    return [p.astype(int) for p in out]


@pytest.fixture(scope="module")
def overlap_film(tmp_path_factory):
    root = tmp_path_factory.mktemp("qc_overlap_fix")
    ws = Workspace(root / "ws").ensure()
    patterns = _patterns()
    sources: list[Path] = []
    for i, blocks in enumerate(patterns):
        png = _make_block_pattern_png(root / f"src{i}.png", blocks)
        src = _make_pattern_video(
            root / f"src{i}.mp4", png, duration=2.0, freq=440 + i * 55
        )
        sources.append(src)
    ids = [
        analyze_video(ws, src, fps=1.0, embedder_name="hash") for src in sources
    ]
    plan = {
        "video": ids[0],
        "intent": "多段重叠转场 + 片尾淡出黑场 + 一处真实硬切",
        "fade_out": 0.24,
        "black_tail": 0.5,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 0.8,
                "reason": "段1",
                "transition_after": {
                    "overlap": 0.2,
                    "effect": {"type": "slide", "direction": "left"},
                },
            },
            {
                "start_t": 0.0,
                "end_t": 0.8,
                "video": ids[1],
                "reason": "段2",
                "transition_after": {
                    "overlap": 0.2,
                    "effect": {
                        "type": "shrink_swap",
                        "shadow_strength": 0.0,
                        "rim_strength": 0.0,
                    },
                },
            },
            {
                "start_t": 0.0,
                "end_t": 0.8,
                "video": ids[2],
                "reason": "段3",
                "transition_after": {
                    "overlap": 0.2,
                    "effect": {"type": "slide", "direction": "up"},
                },
            },
            {
                "start_t": 0.0,
                "end_t": 0.8,
                "video": ids[3],
                "reason": "段4",
            },
            {
                "start_t": 0.0,
                "end_t": 0.8,
                "video": ids[4],
                "reason": "段5",
            },
        ],
    }
    plan_file = root / "plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = root / "overlap_hardcut.mp4"
    render_plan(
        ws,
        plan,
        out,
        out_fps=25.0,
        audio_normalize=False,
        plan_path=plan_file,
    )
    cuts_path = Path(str(out) + ".cuts.json")
    return SimpleNamespace(
        root=root, out=out, cuts_path=cuts_path, plan=plan, sources=sources
    )


@pytest.fixture(scope="module")
def hardcuts_film(tmp_path_factory):
    root = tmp_path_factory.mktemp("qc_hardcuts")
    out = _encode_concat(
        root / "hardcuts.mp4",
        [("red", 0.8), ("blue", 0.8), ("lime", 0.8)],
    )
    return out


def test_edl_skips_non_hard_boundaries_and_windows(overlap_film):
    cuts = json.loads(overlap_film.cuts_path.read_text(encoding="utf-8"))
    assert [p["type"] for p in cuts["parts"]] == [
        "seg",
        "overlap",
        "seg",
        "overlap",
        "seg",
        "overlap",
        "seg",
        "seg",
        "black",
    ]
    spec = load_edl(overlap_film.cuts_path)
    duration, expected = load_edl_expectations(overlap_film.cuts_path)
    assert duration == cuts["duration"]
    # 仅段4→段5 是真实硬切；overlap 邻接与片尾 seg→black 边界都不要求硬切
    assert expected is not None and len(expected) == 1
    assert abs(expected[0] - 2.6) <= 0.01
    assert spec["cuts"] == expected
    windows = spec["non_cut_windows"]
    types = [w["type"] for w in windows]
    assert types.count("overlap") == 3
    assert "black" in types and "fade_out" in types
    overlap_windows = [w for w in windows if w["type"] == "overlap"]
    assert [round(w["start"], 2) for w in overlap_windows] == [0.6, 1.2, 1.8]
    black = next(w for w in windows if w["type"] == "black")
    assert abs(black["start"] - 3.4) <= 0.02


def test_qc_expected_edl_passes_on_overlap_film(overlap_film):
    res = _invoke(
        [
            "qc",
            str(overlap_film.out),
            "--expected-edl",
            str(overlap_film.cuts_path),
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["ok"] is True and payload["verdict"] == "pass", payload["issues"]
    codes = {i["code"] for i in payload["issues"]}
    assert "UNEXPECTED_CUT" not in codes and "EXPECTED_CUT_MISSING" not in codes
    check = payload["cuts"]["check"]
    assert check["expected"] == 1
    assert check["missing"] == [] and check["extra"] == []
    assert len(check["matched"]) == 1
    assert abs(check["matched"][0]["actual"] - 2.6) <= 0.06
    # 转场/淡出窗口内的尖峰被识别并排除出「额外硬切」，便于诊断
    assert payload["cuts"]["ignored"] > 0
    assert payload["cuts"]["detected"] == 1 + payload["cuts"]["ignored"]
    reasons = {s["reason"] for s in payload["cuts"]["ignored_spikes"]}
    assert "overlap" in reasons and "fade_out" in reasons


def test_qc_range_uses_effective_spikes(overlap_film):
    res = _invoke(
        [
            "qc",
            str(overlap_film.out),
            "--expected-edl",
            str(overlap_film.cuts_path),
            "--range",
            "1.0-3.0",
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["ok"] is True, payload["issues"]
    check = payload["cuts"]["check"]
    # 范围内含第三个重叠转场与 2.6s 真实硬切；转场尖峰被忽略，硬切匹配
    assert check["expected"] == 1
    assert check["missing"] == [] and check["extra"] == []
    assert abs(check["matched"][0]["actual"] - 2.6) <= 0.06
    assert check["ignored"] > 0
    assert payload["cuts"]["ignored"] >= check["ignored"]
    assert payload["cuts"]["skipped"] > 0


def test_only_hard_cuts_keeps_only_real_hard_cut(overlap_film):
    res = _invoke(
        [
            "qc",
            str(overlap_film.out),
            "--expected-edl",
            str(overlap_film.cuts_path),
            "--only-hard-cuts",
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["ok"] is True, payload["issues"]
    cuts = payload["cuts"]
    assert cuts["detected"] == 1
    assert len(cuts["spikes"]) == 1
    assert abs(cuts["spikes"][0]["t"] - 2.6) <= 0.06
    assert cuts["ignored"] > 0
    assert cuts["skipped"] == cuts["ignored"]
    check = cuts["check"]
    assert check["missing"] == [] and check["extra"] == []
    assert len(check["matched"]) == 1


def test_only_hard_cuts_filters_black_boundaries(tmp_path):
    out = _encode_concat(
        tmp_path / "with_black.mp4",
        [("red", 0.9), ("black", 0.6), ("blue", 0.9)],
    )
    plain = _invoke(["qc", str(out), "--json"])
    assert plain.exit_code == 0, plain.output
    plain_payload = json.loads(plain.stdout)
    assert plain_payload["cuts"]["detected"] >= 2

    hard = _invoke(["qc", str(out), "--only-hard-cuts", "--json"])
    assert hard.exit_code == 0, hard.output
    payload = json.loads(hard.stdout)
    assert payload["cuts"]["detected"] == 0
    assert payload["cuts"]["spikes"] == []
    assert payload["cuts"]["ignored"] >= 2
    assert all(
        s["reason"] in ("black_boundary", "black")
        for s in payload["cuts"]["ignored_spikes"]
    )


def test_real_extra_hard_cut_still_fails(hardcuts_film, tmp_path):
    edl = tmp_path / "extra.cuts.json"
    edl.write_text(
        json.dumps(
            {
                "duration": 2.4,
                "parts": [{"type": "seg", "dur": 0.8}, {"type": "seg", "dur": 1.6}],
                "cuts": [
                    {
                        "after_part": 0,
                        "after_type": "seg",
                        "actual_t": 0.8,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    res = _invoke(
        ["qc", str(hardcuts_film), "--expected-edl", str(edl), "--json"]
    )
    assert res.exit_code == 3, res.output
    payload = json.loads(res.stdout)
    assert payload["ok"] is False and payload["verdict"] == "fail"
    codes = {i["code"] for i in payload["issues"]}
    assert "UNEXPECTED_CUT" in codes and "EXPECTED_CUT_MISSING" not in codes
    check = payload["cuts"]["check"]
    assert check["missing"] == []
    assert len(check["extra"]) == 1
    assert abs(check["extra"][0] - 1.6) <= 0.06


def test_real_missing_hard_cut_still_fails(hardcuts_film, tmp_path):
    edl = tmp_path / "missing.cuts.json"
    edl.write_text(
        json.dumps(
            {
                "duration": 2.4,
                "parts": [
                    {"type": "seg", "dur": 0.8},
                    {"type": "seg", "dur": 0.4},
                    {"type": "seg", "dur": 0.4},
                    {"type": "seg", "dur": 0.8},
                ],
                "cuts": [
                    {"after_part": 0, "after_type": "seg", "actual_t": 0.8},
                    {"after_part": 1, "after_type": "seg", "actual_t": 1.2},
                    {"after_part": 2, "after_type": "seg", "actual_t": 1.6},
                ],
            }
        ),
        encoding="utf-8",
    )
    res = _invoke(
        ["qc", str(hardcuts_film), "--expected-edl", str(edl), "--json"]
    )
    assert res.exit_code == 3, res.output
    payload = json.loads(res.stdout)
    assert payload["ok"] is False and payload["verdict"] == "fail"
    codes = {i["code"] for i in payload["issues"]}
    assert "EXPECTED_CUT_MISSING" in codes and "UNEXPECTED_CUT" not in codes
    check = payload["cuts"]["check"]
    assert check["extra"] == []
    assert len(check["missing"]) == 1
    assert abs(check["missing"][0] - 1.2) <= 0.01


def test_only_hard_cuts_is_pure_switch(overlap_film):
    res = _invoke(
        ["qc", str(overlap_film.out), "--only-hard-cuts", "false", "--json"]
    )
    assert res.exit_code == 2, res.output
    assert "纯开关" in res.output and "不带值" in res.output

    res_eq = _invoke(
        ["qc", str(overlap_film.out), "--only-hard-cuts=true", "--json"]
    )
    assert res_eq.exit_code == 2, res_eq.output
    assert "纯开关" in res_eq.output


def test_short_last_segment_with_long_fade_out_keeps_entry_cut(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    patterns = _patterns()
    vids: list[str] = []
    for i in range(2):
        png = _make_block_pattern_png(tmp_path / f"s{i}.png", patterns[i])
        src = _make_pattern_video(
            tmp_path / f"s{i}.mp4", png, duration=1.0, freq=440 + i * 110
        )
        vids.append(analyze_video(ws, src, fps=1.0, embedder_name="hash"))
    plan = {
        "video": vids[0],
        "intent": "末段短于 fade_out 时仍保留进入末段的硬切",
        "fade_out": 0.5,
        "black_tail": 0.5,
        "segments": [
            {"start_t": 0.0, "end_t": 0.8, "reason": "段1"},
            {"start_t": 0.0, "end_t": 0.3, "video": vids[1], "reason": "短末段"},
        ],
    }
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "short_tail.mp4"
    render_plan(
        ws,
        plan,
        out,
        out_fps=25.0,
        audio_normalize=False,
        plan_path=plan_file,
    )
    cuts_path = Path(str(out) + ".cuts.json")
    cuts = json.loads(cuts_path.read_text(encoding="utf-8"))
    assert [p["type"] for p in cuts["parts"]] == ["seg", "seg", "black"]
    spec = load_edl(cuts_path)
    assert spec["cuts"] is not None and len(spec["cuts"]) == 1
    cut_t = spec["cuts"][0]
    assert abs(cut_t - 0.8) <= 0.01
    fade_windows = [w for w in spec["non_cut_windows"] if w["type"] == "fade_out"]
    assert len(fade_windows) == 1
    # 末段整段都在 fade_out 范围内：窗口左边界与真实硬切重合
    assert abs(fade_windows[0]["start"] - cut_t) <= 0.02

    res = _invoke(
        ["qc", str(out), "--expected-edl", str(cuts_path), "--json"]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["ok"] is True and payload["verdict"] == "pass", payload["issues"]
    check = payload["cuts"]["check"]
    assert check["expected"] == 1
    assert check["missing"] == [] and check["extra"] == []
    assert len(check["matched"]) == 1
    assert abs(check["matched"][0]["actual"] - cut_t) <= 0.06
    ignored = payload["cuts"]["ignored_spikes"]
    assert not any(abs(float(s["t"]) - cut_t) <= 0.01 for s in ignored)

    res_only = _invoke(
        [
            "qc",
            str(out),
            "--expected-edl",
            str(cuts_path),
            "--only-hard-cuts",
            "--json",
        ]
    )
    assert res_only.exit_code == 0, res_only.output
    only_payload = json.loads(res_only.stdout)
    assert only_payload["cuts"]["detected"] == 1
    assert abs(only_payload["cuts"]["spikes"][0]["t"] - cut_t) <= 0.06
