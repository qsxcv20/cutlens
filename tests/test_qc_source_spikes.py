"""qc --expected-edl 未匹配尖峰源片内部判定：源确有可比帧跳变→source_internal（不算错）。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cutlens.cli import app
from cutlens.qc import analyze_qc

_FFMPEG = shutil.which("ffmpeg")
if not _FFMPEG:
    pytest.skip("本机没有 ffmpeg", allow_module_level=True)
FFMPEG: str = _FFMPEG
FPS = 25
runner = CliRunner()


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    assert proc.returncode == 0, proc.stderr[-800:]


def _encode_colors(out: Path, clips: list[tuple[str, float]]) -> Path:
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y"]
    for color, dur in clips:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=160x90:r={FPS}:d={dur}",
        ]
    labels = "".join(f"[{i}:v]" for i in range(len(clips)))
    cmd += [
        "-filter_complex",
        f"{labels}concat=n={len(clips)}:v=1:a=0[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(out),
    ]
    _run(cmd)
    return out


def _seg_part(dur: float, video_id: str, src_in: float, src_out: float) -> dict:
    return {
        "type": "seg",
        "dur": dur,
        "requested_dur": dur,
        "actual_dur": dur,
        "frames": round(dur * FPS),
        "video_id": video_id,
        "src_in": src_in,
        "src_out": src_out,
    }


def _write_edl(
    path: Path,
    parts: list[dict],
    *,
    cuts: list[dict] | None = None,
    duration: float | None = None,
) -> Path:
    if duration is None:
        duration = sum(float(p.get("dur", 0.0)) for p in parts)
    data = {
        "schema_version": 3,
        "duration": duration,
        "fps": float(FPS),
        "parts": parts,
        "cuts": cuts or [],
        "plan": {"segments": []},
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


@pytest.fixture(scope="module")
def spike_media(tmp_path_factory):
    root = tmp_path_factory.mktemp("qc_source_spikes")
    ws = root / "ws"
    assets = ws / "assets"
    assets.mkdir(parents=True)

    # 源片自带内部跳变（1.0s：red→blue）
    src_jump = _encode_colors(root / "src_jump.mp4", [("red", 1.0), ("blue", 1.0)])
    shutil.copy2(src_jump, assets / "jump.mp4")
    # 连续无跳变源（整段 lime）
    src_cont = _encode_colors(root / "src_cont.mp4", [("lime", 2.0)])
    shutil.copy2(src_cont, assets / "cont.mp4")
    # 源片 1.0s/2.0s 各有一跳（lime→red→blue），用于验证 src_in 偏移映射
    src_abc = _encode_colors(
        root / "src_abc.mp4", [("lime", 1.0), ("red", 1.0), ("blue", 1.0)]
    )
    shutil.copy2(src_abc, assets / "abc.mp4")
    # 混合段：源 A 内部 0.8s 跳变，B 为纯色段，用于 expected 命中 + 内部尖峰共存
    src_mix = _encode_colors(root / "src_mix.mp4", [("red", 0.8), ("blue", 0.8)])
    shutil.copy2(src_mix, assets / "mix.mp4")
    src_b = _encode_colors(root / "src_b.mp4", [("lime", 0.8)])
    shutil.copy2(src_b, assets / "seg_b.mp4")

    film_jump = _encode_colors(root / "film_jump.mp4", [("red", 1.0), ("blue", 1.0)])
    film_mixed = _encode_colors(
        root / "film_mixed.mp4", [("red", 0.8), ("blue", 0.8), ("lime", 0.8)]
    )
    return {
        "root": root,
        "ws": ws,
        "src_cont": src_cont,
        "src_jump": src_jump,
        "film_jump": film_jump,
        "film_mixed": film_mixed,
    }


def test_source_internal_spike_moves_to_source_internal_not_error(spike_media, tmp_path):
    parts = [_seg_part(2.0, "jump", 0.0, 2.0)]
    edl = _write_edl(tmp_path / "internal.cuts.json", parts, cuts=[])
    res = _invoke(
        [
            "qc",
            spike_media["film_jump"],
            "--expected-edl",
            edl,
            "-w",
            spike_media["ws"],
            "--no-audio-check",
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    check = data["cuts"]["check"]
    assert check["extra"] == []
    assert check["missing"] == [] and check["matched"] == []
    assert check["internal_matched"] == [] and check["internal_ignored"] == []
    assert len(check["source_internal"]) == 1
    item = check["source_internal"][0]
    assert abs(item["t"] - 1.0) <= 0.05
    assert abs(item["source_t"] - 1.0) <= 0.05
    assert item["part"] == 0 and item["video_id"] == "jump"
    assert item["source_diff"] >= 0.5 * item["diff"]
    assert item["source_diff"] >= 0.04
    codes = {i["code"] for i in data["issues"]}
    assert "UNEXPECTED_CUT" not in codes
    assert data["cuts"]["detected"] == 1

    # 默认（开音频核对）在无音轨源下同样归类为 source_internal
    res_audio = _invoke(
        [
            "qc",
            spike_media["film_jump"],
            "--expected-edl",
            edl,
            "-w",
            spike_media["ws"],
            "--json",
        ]
    )
    assert res_audio.exit_code == 0, res_audio.output
    d_audio = json.loads(res_audio.stdout)
    assert d_audio["ok"] is True
    assert len(d_audio["cuts"]["check"]["source_internal"]) == 1

    res_txt = _invoke(
        [
            "qc",
            spike_media["film_jump"],
            "--expected-edl",
            edl,
            "-w",
            spike_media["ws"],
            "--no-audio-check",
        ]
    )
    assert res_txt.exit_code == 0, res_txt.output
    assert "QC 通过" in res_txt.stdout
    assert "源片内部尖峰 1" in res_txt.stdout


def test_source_internal_mapping_uses_src_in_offset(spike_media):
    parts = [_seg_part(2.0, "abc", 1.0, 3.0)]
    payload = analyze_qc(
        spike_media["film_jump"],
        expected_cuts=[],
        internal_cuts=[],
        audio_parts=parts,
        workspace=spike_media["ws"],
        audio_check=False,
    )
    check = payload["cuts"]["check"]
    assert check["extra"] == []
    assert len(check["source_internal"]) == 1
    item = check["source_internal"][0]
    assert abs(item["t"] - 1.0) <= 0.05
    assert abs(item["source_t"] - 2.0) <= 0.05
    assert payload["ok"] is True and payload["verdict"] == "pass"


def test_source_internal_coexists_with_matched_expected_cut(spike_media, tmp_path):
    parts = [
        _seg_part(1.6, "mix", 0.0, 1.6),
        _seg_part(0.8, "seg_b", 0.0, 0.8),
    ]
    cuts = [{"index": 1, "after_part": 0, "after_type": "seg", "segment": 1, "actual_t": 1.6}]
    edl = _write_edl(tmp_path / "mixed.cuts.json", parts, cuts=cuts, duration=2.4)
    res = _invoke(
        [
            "qc",
            spike_media["film_mixed"],
            "--expected-edl",
            edl,
            "-w",
            spike_media["ws"],
            "--no-audio-check",
            "--json",
        ]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["verdict"] == "pass", data["issues"]
    check = data["cuts"]["check"]
    assert check["missing"] == [] and check["extra"] == []
    assert len(check["matched"]) == 1
    assert abs(check["matched"][0]["expected"] - 1.6) <= 0.01
    assert len(check["source_internal"]) == 1
    item = check["source_internal"][0]
    assert abs(item["t"] - 0.8) <= 0.05
    assert abs(item["source_t"] - 0.8) <= 0.05
    assert item["part"] == 0 and item["video_id"] == "mix"


def test_genuine_render_extra_cut_still_fails_with_hint(spike_media, tmp_path):
    parts = [_seg_part(2.0, "cont", 0.0, 2.0)]
    edl = _write_edl(tmp_path / "extra.cuts.json", parts, cuts=[])
    res = _invoke(
        [
            "qc",
            spike_media["film_jump"],
            "--expected-edl",
            edl,
            "-w",
            spike_media["ws"],
            "--no-audio-check",
            "--json",
        ]
    )
    assert res.exit_code == 3, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is False and data["verdict"] == "fail"
    check = data["cuts"]["check"]
    assert len(check["extra"]) == 1 and abs(check["extra"][0] - 1.0) <= 0.05
    assert check["source_internal"] == []
    assert check["internal_matched"] == [] and check["internal_ignored"] == []
    issues = [i for i in data["issues"] if i["code"] == "UNEXPECTED_CUT"]
    assert len(issues) == 1
    hint = issues[0].get("hint") or ""
    assert "source_internal" in hint and "误切" in hint

    res_txt = _invoke(
        [
            "qc",
            spike_media["film_jump"],
            "--expected-edl",
            edl,
            "-w",
            spike_media["ws"],
            "--no-audio-check",
        ]
    )
    assert res_txt.exit_code == 3
    assert "UNEXPECTED_CUT" in res_txt.stdout
    assert "hint:" in res_txt.stdout and "source_internal" in res_txt.stdout


def test_source_internal_fallback_without_parts_workspace_or_source(spike_media, tmp_path):
    film = spike_media["film_jump"]
    parts = [_seg_part(2.0, "jump", 0.0, 2.0)]

    # 无 parts：旧行为
    no_parts = analyze_qc(
        film,
        expected_cuts=[],
        internal_cuts=[],
        audio_parts=None,
        workspace=spike_media["ws"],
        audio_check=False,
    )
    assert no_parts["cuts"]["check"]["extra"] == [1.0]
    assert no_parts["cuts"]["check"]["source_internal"] == []
    assert no_parts["ok"] is False

    # 有 parts 无工作区：video_id 非直接文件路径 → 旧行为
    no_ws = analyze_qc(
        film,
        expected_cuts=[],
        internal_cuts=[],
        audio_parts=parts,
        workspace=None,
        audio_check=False,
    )
    assert no_ws["cuts"]["check"]["extra"] == [1.0]
    assert no_ws["cuts"]["check"]["source_internal"] == []
    assert no_ws["ok"] is False

    # 工作区里没有该源视频 → 旧行为
    empty_ws = tmp_path / "empty_ws"
    (empty_ws / "assets").mkdir(parents=True)
    missing_src = analyze_qc(
        film,
        expected_cuts=[],
        internal_cuts=[],
        audio_parts=parts,
        workspace=empty_ws,
        audio_check=False,
    )
    assert missing_src["cuts"]["check"]["extra"] == [1.0]
    assert missing_src["cuts"]["check"]["source_internal"] == []
    assert missing_src["ok"] is False

    # EDL parts 缺源映射（video_id/src_in/src_out）→ 旧行为
    edl = _write_edl(
        tmp_path / "no_source_fields.cuts.json",
        [{"type": "seg", "dur": 2.0}],
        cuts=[],
    )
    res = _invoke(
        [
            "qc",
            film,
            "--expected-edl",
            edl,
            "-w",
            spike_media["ws"],
            "--no-audio-check",
            "--json",
        ]
    )
    assert res.exit_code == 3, res.output
    data = json.loads(res.stdout)
    assert data["cuts"]["check"]["extra"] == [1.0]
    assert data["cuts"]["check"]["source_internal"] == []
    assert data["ok"] is False
