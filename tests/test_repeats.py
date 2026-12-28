"""repeats 本地重复扫描：全量逐帧比对、任意长度连续命中段、计算评分、CLI/联系表/性能。"""

from __future__ import annotations

import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from cutlens.cli import app
from cutlens.index import FrameIndex
from cutlens.repeats import (
    EVIDENCE_FORMULA,
    SHEET_CELL_H,
    SHEET_CELL_W,
    SHEET_GAP,
    SHEET_HEADER_H,
    SHEET_LABEL_H,
    SHEET_MAX_CANDIDATES,
    SHEET_SAMPLES_PER_CANDIDATE,
    RepeatArgsError,
    RepeatParams,
    detect_repeat_windows,
)
from cutlens.video import Frame, VideoInfo
from cutlens.workspace import Workspace

runner = CliRunner()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _rand_unit(n: int, dim: int = 64, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, dim)).astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a


def _mix(base: np.ndarray, cos: float, rng: np.random.Generator) -> np.ndarray:
    """返回与 base 夹角余弦恰为 cos 的单位向量（垂直分量随机）。"""
    u = rng.standard_normal(base.shape[0]).astype(np.float64)
    u -= u.dot(base.astype(np.float64)) * base.astype(np.float64)
    u /= np.linalg.norm(u)
    v = cos * base.astype(np.float64) + math.sqrt(max(0.0, 1.0 - cos * cos)) * u
    return (v / np.linalg.norm(v)).astype(np.float32)


def _jpeg(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (96, 54), color).save(path, "JPEG")
    return path


def _add_video(
    ws: Workspace,
    base: Path,
    name: str,
    vectors: np.ndarray,
    *,
    image_path: Path,
    times: list[float] | None = None,
    fps: float = 1.0,
) -> tuple[str, Path]:
    n = len(vectors)
    video_path = base / name
    video_path.write_bytes(b"fake-mp4")
    frames = [
        Frame(
            idx=i,
            t=float(times[i]) if times is not None else float(i),
            path=image_path,
        )
        for i in range(n)
    ]
    info = VideoInfo(
        path=video_path, duration=float(n) / fps, width=96, height=54, fps=fps
    )
    vid = FrameIndex(ws).save_video(
        info, frames, np.asarray(vectors, dtype=np.float32), embedder="hash"
    )
    return vid, video_path


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _json_out(res) -> dict:
    assert res.exit_code == 0, res.output
    return json.loads(res.stdout)


def _error_json(res, exit_code: int) -> dict:
    assert res.exit_code == exit_code, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is False
    return data["error"]


# ---------------------------------------------------------------------------
# pure detection
# ---------------------------------------------------------------------------


def test_three_and_two_frame_exact_repeats_detected_by_default():
    """无 10 帧门槛：2~3 帧连续精确重复默认（min_frames=2）即被检出。"""
    V = _rand_unit(30, 64, seed=3)
    V[20:23] = V[5:8]
    res = detect_repeat_windows(V, np.arange(30, dtype=float))
    st = res["stats"]
    assert len(res["candidates"]) == 1
    c = res["candidates"][0]
    assert (c["left_idx"], c["right_idx"]) == (5, 20)
    assert (c["frames"], c["lag_frames"], c["lag_s"]) == (3, 15, 15.0)
    assert (c["left_start_t"], c["left_end_t"]) == (5.0, 7.0)
    assert (c["right_start_t"], c["right_end_t"]) == (20.0, 22.0)
    assert c["confidence"] == pytest.approx(1.0, abs=1e-5)
    assert c["mean_similarity"] == pytest.approx(1.0, abs=1e-5)
    assert c["min_similarity"] >= 0.999
    assert c["coverage"] == 1.0
    assert c["hit_frames"] == 3 and c["hit_ratio"] == 1.0
    assert c["all_hit"] is True
    assert c["exact"] is True and c["kind"] == "exact"
    assert c["evidence_score"] == pytest.approx(3.0, abs=1e-3)
    assert c["static"] is False
    assert c["needs_llm_review"] is True
    assert "left_block" not in c and "right_block" not in c
    assert st == {
        "frames": 30,
        "lags": 29,
        "comparisons": 435,
        "runs_total": 1,
        "runs_considered": 1,
        "candidates": 1,
        "clusters_merged": 0,
        "truncated": False,
        "min_frames": 2,
        "elapsed_s": st["elapsed_s"],
    }
    assert st["elapsed_s"] >= 0.0

    # 2 帧连续重复也默认检出
    V2 = _rand_unit(30, 64, seed=4)
    V2[25:27] = V2[5:7]
    res2 = detect_repeat_windows(V2, np.arange(30, dtype=float))
    assert len(res2["candidates"]) == 1
    c2 = res2["candidates"][0]
    assert (c2["left_idx"], c2["right_idx"], c2["frames"]) == (5, 25, 2)
    assert c2["exact"] is True
    assert c2["evidence_score"] == pytest.approx(2.0, abs=1e-3)
    assert res2["stats"]["min_frames"] == 2


def test_single_frame_match_excluded_by_default_but_min_frames_one():
    V = _rand_unit(30, 64, seed=9)
    V[20] = V[5]
    res = detect_repeat_windows(V, np.arange(30, dtype=float))
    assert res["candidates"] == []
    assert res["stats"]["runs_total"] == 1
    assert res["stats"]["runs_considered"] == 0
    assert res["stats"]["candidates"] == 0

    res1 = detect_repeat_windows(
        V, np.arange(30, dtype=float), min_frames=1
    )
    assert len(res1["candidates"]) == 1
    c = res1["candidates"][0]
    assert (c["left_idx"], c["right_idx"], c["frames"]) == (5, 20, 1)
    assert c["exact"] is True and c["kind"] == "exact"
    assert c["mean_similarity"] == pytest.approx(1.0, abs=1e-5)
    assert c["min_similarity"] >= 0.999
    assert c["coverage"] == 1.0
    assert c["all_hit"] is True and c["hit_frames"] == 1
    assert c["hit_ratio"] == 1.0
    assert c["evidence_score"] == pytest.approx(1.0, abs=1e-4)
    assert c["static"] is True
    assert c["needs_llm_review"] is True
    assert res1["stats"]["runs_total"] == 1
    assert res1["stats"]["runs_considered"] == 1
    assert res1["stats"]["candidates"] == 1
    assert res1["stats"]["min_frames"] == 1

    # window 是 min_frames 的兼容别名（不再默认/强制 10）
    via_window = detect_repeat_windows(
        V, np.arange(30, dtype=float), window=1
    )
    assert via_window["candidates"] == res1["candidates"]
    assert via_window["stats"]["min_frames"] == 1
    via_window4 = detect_repeat_windows(
        V, np.arange(30, dtype=float), window=4
    )
    assert via_window4["candidates"] == []


def test_offset_repeat_not_tied_to_window_boundary():
    V = _rand_unit(40, 64, seed=5)
    V[23:33] = V[3:13]
    res = detect_repeat_windows(V, np.arange(40, dtype=float))
    assert len(res["candidates"]) == 1
    c = res["candidates"][0]
    assert (c["left_idx"], c["right_idx"], c["frames"]) == (3, 23, 10)
    assert c["lag_s"] == 20.0
    assert c["exact"] is True
    assert c["evidence_score"] == pytest.approx(10.0, abs=1e-3)
    st = res["stats"]
    assert st["lags"] == 39
    assert st["comparisons"] == 780
    assert st["runs_total"] == 1 and st["runs_considered"] == 1


def test_near_short_run_passes_but_below_mean_threshold_not_reported():
    rng = np.random.default_rng(7)
    V = _rand_unit(40, 64, seed=8)
    for r in range(3):
        V[25 + r] = _mix(V[5 + r], 0.99, rng)
    raw = [float(V[5 + r] @ V[25 + r]) for r in range(3)]
    assert all(v == pytest.approx(0.99, abs=3e-3) for v in raw)

    res = detect_repeat_windows(V, np.arange(40, dtype=float))
    assert len(res["candidates"]) == 1
    c = res["candidates"][0]
    assert (c["left_idx"], c["right_idx"], c["frames"]) == (5, 25, 3)
    assert c["exact"] is False and c["kind"] == "near"
    assert c["mean_similarity"] == pytest.approx(0.99, abs=3e-3)
    assert c["min_similarity"] == pytest.approx(0.99, abs=3e-3)
    assert c["confidence"] == pytest.approx(0.99, abs=3e-3)
    assert c["confidence"] >= 0.985
    assert c["coverage"] == 1.0
    assert c["all_hit"] is True and c["hit_frames"] == 3
    assert c["hit_ratio"] == 1.0
    # evidence = 3 * (0.99 - 0.95) / (1 - 0.95) = 2.4
    assert c["evidence_score"] == pytest.approx(2.4, abs=1e-2)
    assert res["stats"]["runs_total"] == 1
    assert res["stats"]["runs_considered"] == 1

    # 均值阈值收紧 → 0 候选
    r_hi = detect_repeat_windows(V, np.arange(40, dtype=float), threshold=0.995)
    assert r_hi["candidates"] == []
    assert r_hi["stats"]["runs_total"] == 1
    assert r_hi["stats"]["runs_considered"] == 1

    # 逐帧阈值收紧到 0.999 → 无命中（0 run）
    r_fr = detect_repeat_windows(
        V, np.arange(40, dtype=float), frame_threshold=0.999, threshold=0.9
    )
    assert r_fr["candidates"] == []
    assert r_fr["stats"]["runs_total"] == 0

    # 逐帧命中但均值 < threshold（0.98 < 0.985）→ 不报
    rng2 = np.random.default_rng(10)
    V2 = _rand_unit(40, 64, seed=11)
    for r in range(3):
        V2[25 + r] = _mix(V2[5 + r], 0.98, rng2)
    r_low = detect_repeat_windows(V2, np.arange(40, dtype=float))
    assert r_low["candidates"] == []
    assert r_low["stats"]["runs_total"] == 1
    assert r_low["stats"]["runs_considered"] == 1
    assert r_low["stats"]["candidates"] == 0


def test_long_thirty_frame_run_detected():
    V = _rand_unit(75, 64, seed=31)
    V[45:75] = V[5:35]  # 30 帧完整复制，lag=40
    res = detect_repeat_windows(V, np.arange(75, dtype=float))
    assert len(res["candidates"]) == 1
    c = res["candidates"][0]
    assert (c["left_idx"], c["right_idx"], c["frames"]) == (5, 45, 30)
    assert c["lag_frames"] == 40 and c["lag_s"] == 40.0
    assert c["coverage"] == 1.0
    assert c["all_hit"] is True and c["hit_frames"] == 30
    assert c["hit_ratio"] == 1.0
    assert c["exact"] is True
    assert c["evidence_score"] == pytest.approx(30.0, abs=1e-2)
    st = res["stats"]
    assert st["runs_total"] == 1
    assert st["runs_considered"] == 1
    assert st["candidates"] == 1
    assert st["clusters_merged"] == 0


def test_twelve_break_twelve_split_not_merged_into_twentyfive():
    rng = np.random.default_rng(81)
    V = _rand_unit(80, 64, seed=82)
    clip = V[5:30].copy()  # 25 帧
    V[45:70] = clip
    V[45 + 12] = _mix(V[45 + 12].copy(), 0.90, rng)  # 第 13 帧断裂
    res = detect_repeat_windows(V, np.arange(80, dtype=float))
    cands = res["candidates"]
    pairs = {(c["left_idx"], c["right_idx"], c["frames"]) for c in cands}
    assert pairs == {(5, 45, 12), (18, 58, 12)}
    assert all(c["frames"] != 25 for c in cands)
    for c in cands:
        assert c["lag_s"] == 40.0
        assert c["all_hit"] is True
        assert c["hit_frames"] == 12
        assert c["hit_ratio"] == 1.0
        assert c["min_similarity"] >= 0.95
        assert c["coverage"] == 1.0
        assert c["exact"] is True and c["kind"] == "exact"
        assert c["evidence_score"] == pytest.approx(12.0, abs=1e-2)
    assert res["stats"]["runs_total"] == 2
    assert res["stats"]["runs_considered"] == 2
    assert res["stats"]["candidates"] == 2


def test_nine_break_nine_reports_two_nine_frame_runs():
    """任意长度：9+断裂+9 各自成 9 帧候选（不再要求满 10 帧）。"""
    rng = np.random.default_rng(83)
    V = _rand_unit(70, 64, seed=84)
    clip = V[5:24].copy()  # 19 帧 = 9 + 断裂 + 9
    V[45:64] = clip
    V[45 + 9] = _mix(V[45 + 9].copy(), 0.90, rng)
    res = detect_repeat_windows(V, np.arange(70, dtype=float))
    cands = res["candidates"]
    pairs = {(c["left_idx"], c["right_idx"], c["frames"]) for c in cands}
    assert pairs == {(5, 45, 9), (15, 55, 9)}
    assert all(c["frames"] != 19 for c in cands)
    for c in cands:
        assert c["exact"] is True
        assert c["coverage"] == 1.0
        assert c["evidence_score"] == pytest.approx(9.0, abs=1e-2)
    assert res["stats"]["runs_total"] == 2
    assert res["stats"]["runs_considered"] == 2
    assert res["stats"]["candidates"] == 2


def test_nine_high_one_low_breaks_at_low_frame():
    """9 高 + 1 低：10 帧均值达标但低帧断裂，默认只报 9 帧；放宽逐帧阈值才成 10 帧。"""
    rng = np.random.default_rng(72)
    V = _rand_unit(60, 64, seed=73)
    for r in range(10):
        base = V[10 + r]
        V[30 + r] = _mix(base, 0.93, rng) if r == 9 else base.copy()
    raw = [float(V[10 + r] @ V[30 + r]) for r in range(10)]
    assert 0.93 - 3e-3 <= raw[9] < 0.95
    assert sum(raw) / 10.0 >= 0.985, "10 帧均值达标，但含 1 帧断裂"

    res = detect_repeat_windows(V, np.arange(60, dtype=float))
    cands = res["candidates"]
    assert len(cands) == 1
    c = cands[0]
    assert (c["left_idx"], c["right_idx"], c["frames"]) == (10, 30, 9)
    assert c["exact"] is True
    assert c["coverage"] == 1.0
    assert c["evidence_score"] == pytest.approx(9.0, abs=1e-2)
    assert res["stats"]["runs_total"] == 1
    assert res["stats"]["runs_considered"] == 1

    # 放宽 frame_threshold 到 0.90 后 10 帧连续全命中，coverage=0.9（低帧 < 0.985）
    res_relaxed = detect_repeat_windows(
        V, np.arange(60, dtype=float), frame_threshold=0.90
    )
    assert len(res_relaxed["candidates"]) == 1
    c2 = res_relaxed["candidates"][0]
    assert (c2["left_idx"], c2["right_idx"], c2["frames"]) == (10, 30, 10)
    assert c2["all_hit"] is True and c2["hit_frames"] == 10
    assert c2["hit_ratio"] == 1.0
    assert c2["min_similarity"] == pytest.approx(raw[9], abs=1e-4)
    assert c2["coverage"] == pytest.approx(0.9, abs=1e-9)
    assert c2["exact"] is False and c2["kind"] == "near"
    # evidence = 9*1 + (0.93-0.90)/0.10 = 9.3
    assert c2["evidence_score"] == pytest.approx(9.3, abs=1e-2)
    assert res_relaxed["stats"]["runs_total"] == 1
    assert res_relaxed["stats"]["runs_considered"] == 1


def test_full_hit_with_sub_confidence_frames_requires_mean_threshold():
    """全命中但部分帧仅 0.96：all_hit=true、coverage<1、均值达标才通过。"""
    rng = np.random.default_rng(75)
    V = _rand_unit(50, 64, seed=76)
    for r in range(10):
        base = V[10 + r]
        V[30 + r] = _mix(base, 0.96, rng) if r in (3, 7) else base.copy()
    res = detect_repeat_windows(V, np.arange(50, dtype=float))
    assert len(res["candidates"]) == 1
    c = res["candidates"][0]
    assert (c["left_idx"], c["right_idx"], c["frames"]) == (10, 30, 10)
    assert c["all_hit"] is True
    assert c["hit_frames"] == 10 and c["hit_ratio"] == 1.0
    assert c["min_similarity"] == pytest.approx(0.96, abs=3e-3)
    assert c["min_similarity"] >= 0.95
    assert c["coverage"] == pytest.approx(0.8, abs=1e-9)
    assert c["mean_similarity"] == pytest.approx(0.992, abs=3e-3)
    assert c["confidence"] == c["mean_similarity"]
    assert c["confidence"] >= 0.985
    # evidence = 8*1 + 2*(0.96-0.95)/0.05 = 8.4
    assert c["evidence_score"] == pytest.approx(8.4, abs=2e-2)

    # 10 帧中 4 帧仅 0.96：逐帧全命中，但均值 (6+4*0.96)/10=0.984 < 0.985 → 不报
    rng2 = np.random.default_rng(77)
    V2 = _rand_unit(50, 64, seed=78)
    for r in range(10):
        base = V2[10 + r]
        V2[30 + r] = _mix(base, 0.96, rng2) if r in (1, 4, 6, 8) else base.copy()
    res2 = detect_repeat_windows(V2, np.arange(50, dtype=float))
    assert res2["candidates"] == []
    assert res2["stats"]["runs_total"] == 1
    assert res2["stats"]["runs_considered"] == 1
    assert res2["stats"]["candidates"] == 0


def test_shuffled_or_reversed_not_reported_as_duplicate():
    """防退化：帧均值相同（打乱/倒序）但逐帧错位，不得报候选。"""
    rev = _rand_unit(70, 64, seed=51)
    clip = rev[5:15].copy()
    rev[35:45] = clip[::-1]
    left_mean = rev[5:15].mean(axis=0)
    right_mean = rev[35:45].mean(axis=0)
    assert np.allclose(left_mean, right_mean, atol=1e-6)
    block_cos = float(
        left_mean
        @ right_mean
        / (np.linalg.norm(left_mean) * np.linalg.norm(right_mean))
    )
    assert block_cos == pytest.approx(1.0, abs=1e-5)
    res = detect_repeat_windows(rev, np.arange(70, dtype=float))
    assert res["candidates"] == []
    # 每个错位帧各自成孤立单帧命中段（10 个 lag 各 1 帧）→ 计入 runs_total，
    # 但默认 min_frames=2 使 runs_considered=0、不报候选
    assert res["stats"]["runs_total"] == 10
    assert res["stats"]["runs_considered"] == 0

    shuf = _rand_unit(70, 64, seed=52)
    clip2 = shuf[5:15].copy()
    perm = [3, 7, 1, 9, 0, 5, 8, 2, 6, 4]
    shuf[40:50] = clip2[perm]
    lm2 = shuf[5:15].mean(axis=0)
    rm2 = shuf[40:50].mean(axis=0)
    assert np.allclose(lm2, rm2, atol=1e-6)
    res2 = detect_repeat_windows(shuf, np.arange(70, dtype=float))
    assert res2["candidates"] == []
    assert res2["stats"]["runs_total"] == 10
    assert res2["stats"]["runs_considered"] == 0


def test_per_frame_point99_noise_reports_mean_not_block_mean():
    """逐帧 0.99 独立噪声副本应报 near 且 mean_similarity≈0.99（非块均值）。"""
    rng = np.random.default_rng(55)
    V = _rand_unit(60, 64, seed=56)
    for r in range(10):
        V[35 + r] = _mix(V[5 + r], 0.99, rng)
    raw_cos = [float(V[5 + r] @ V[35 + r]) for r in range(10)]
    assert min(raw_cos) == pytest.approx(0.99, abs=3e-3)
    assert max(raw_cos) == pytest.approx(0.99, abs=3e-3)

    res = detect_repeat_windows(V, np.arange(60, dtype=float))
    assert len(res["candidates"]) == 1
    c = res["candidates"][0]
    assert (c["left_idx"], c["right_idx"], c["frames"]) == (5, 35, 10)
    assert c["exact"] is False and c["kind"] == "near"
    assert c["mean_similarity"] == pytest.approx(0.99, abs=3e-3)
    assert c["mean_similarity"] == pytest.approx(float(np.mean(raw_cos)), abs=1e-4)
    assert c["min_similarity"] == pytest.approx(
        float(np.min(raw_cos)), abs=1e-4
    )
    assert c["confidence"] == pytest.approx(0.99, abs=3e-3)
    assert c["coverage"] == 1.0
    assert c["all_hit"] is True and c["hit_frames"] == 10
    assert c["hit_ratio"] == 1.0
    assert c["min_similarity"] >= 0.95
    # evidence = 10 * (0.99 - 0.95) / 0.05 = 8.0
    assert c["evidence_score"] == pytest.approx(8.0, abs=5e-2)
    assert res["stats"]["runs_total"] == 1
    assert res["stats"]["runs_considered"] == 1

    # 若退化成块均值向量对比，余弦会明显偏离逐帧 0.99
    lm = V[5:15].mean(axis=0)
    rm = V[35:45].mean(axis=0)
    block_cos = float(lm @ rm / (np.linalg.norm(lm) * np.linalg.norm(rm)))
    assert abs(block_cos - c["mean_similarity"]) > 1e-3


def test_evidence_score_ordering_truncation_and_dedup():
    rng = np.random.default_rng(91)
    V = _rand_unit(120, 64, seed=92)
    # A：3 帧精确重复（evidence≈3.0）
    V[40:43] = V[0:3]
    # B：5 帧 0.99 near（evidence≈5*0.8=4.0，置信度低于 A 但证据分更高）
    for r in range(5):
        V[70 + r] = _mix(V[10 + r], 0.99, rng)
    res = detect_repeat_windows(V, np.arange(120, dtype=float))
    cands = res["candidates"]
    assert len(cands) == 2
    near_c, exact_c = cands
    assert (near_c["left_idx"], near_c["right_idx"], near_c["frames"]) == (
        10,
        70,
        5,
    )
    assert near_c["kind"] == "near"
    assert near_c["evidence_score"] == pytest.approx(4.0, abs=5e-2)
    assert (exact_c["left_idx"], exact_c["right_idx"], exact_c["frames"]) == (
        0,
        40,
        3,
    )
    assert exact_c["kind"] == "exact"
    assert exact_c["evidence_score"] == pytest.approx(3.0, abs=1e-3)
    # 证据分排序：near 5 帧 > exact 3 帧（即使 confidence 更低）
    assert near_c["evidence_score"] > exact_c["evidence_score"]
    assert near_c["confidence"] < exact_c["confidence"]
    keys = [
        (
            c["evidence_score"],
            c["frames"],
            c["confidence"],
            -c["lag_frames"],
            -c["left_idx"],
        )
        for c in cands
    ]
    assert keys == sorted(keys, reverse=True)
    assert res["stats"]["runs_total"] == 2
    assert res["stats"]["runs_considered"] == 2
    assert res["stats"]["clusters_merged"] == 0

    # max_candidates 截断按证据分保留最高者
    res1 = detect_repeat_windows(
        V, np.arange(120, dtype=float), max_candidates=1
    )
    assert len(res1["candidates"]) == 1
    assert res1["candidates"][0]["kind"] == "near"
    assert res1["stats"]["candidates"] == 1
    assert res1["stats"]["truncated"] is True
    assert res1["stats"]["runs_total"] == 2
    assert res1["stats"]["runs_considered"] == 2

    # 上限正好等于候选数时不标 truncated
    res2 = detect_repeat_windows(
        V, np.arange(120, dtype=float), max_candidates=2
    )
    assert len(res2["candidates"]) == 2
    assert res2["stats"]["truncated"] is False


def test_static_repeat_marked_static_and_cluster_dedup():
    still = _rand_unit(1, 32, seed=14)[0]
    V = _rand_unit(60, 32, seed=13)
    V[0:8] = still
    V[20:28] = still
    res = detect_repeat_windows(V, np.arange(60, dtype=float))
    cands = res["candidates"]
    assert cands, "静景重复应被检出（但标 static 交人判断）"
    assert cands[0]["left_idx"] == 0 and cands[0]["right_idx"] == 20
    assert cands[0]["frames"] == 8
    assert cands[0]["exact"] is True
    assert cands[0]["evidence_score"] == pytest.approx(8.0, abs=1e-2)
    assert all(c["static"] for c in cands)
    assert all(c["exact"] for c in cands)
    assert all(c["needs_llm_review"] for c in cands)
    assert res["stats"]["clusters_merged"] >= 1
    assert len(cands) <= 4


def test_extreme_static_bounded():
    # 极端全静景：大量原始命中段聚类收敛为极少量候选，不超时
    V_all = np.ones((800, 64), dtype=np.float32)
    t0 = time.perf_counter()
    r_all = detect_repeat_windows(V_all, np.arange(800, dtype=float))
    wall = time.perf_counter() - t0
    st = r_all["stats"]
    assert len(r_all["candidates"]) == 1
    assert st["frames"] == 800
    assert st["lags"] == 799
    assert st["comparisons"] == 800 * 799 // 2
    assert st["runs_total"] == 799
    assert st["runs_considered"] == 798
    assert st["candidates"] == 1
    assert st["clusters_merged"] == 797
    assert st["min_frames"] == 2
    assert st["elapsed_s"] < 5.0
    assert wall < 10.0
    c = r_all["candidates"][0]
    assert c["left_idx"] == 0 and c["right_idx"] == 1
    assert c["frames"] == 799
    assert c["static"] is True and c["exact"] is True
    assert c["needs_llm_review"] is True
    assert c["evidence_score"] == pytest.approx(799.0, abs=1e-2)


def test_nonuniform_min_gap_filters_per_frame_pair():
    """非均匀时间轴：逐帧对按 lag_s >= min_gap 过滤，不合法帧断开 run。"""
    V = _rand_unit(24, 64, seed=61)
    V[12:24] = V[0:12]  # 12 帧副本，lag=12
    # t[0..13]=0.2*i（密集），t[14..23]=5.0+(i-14)（跳变后稀疏）
    t = [0.2 * i for i in range(14)] + [5.0 + (i - 14) for i in range(14, 24)]

    res = detect_repeat_windows(V, t, min_gap=3.0)
    cands = res["candidates"]
    assert len(cands) == 1, "合法帧对 s>=2 不应被 s=0/1 的非法 lag_s 否决"
    c = cands[0]
    assert (c["left_idx"], c["right_idx"], c["frames"], c["lag_frames"]) == (
        2,
        14,
        10,
        12,
    )
    assert c["lag_s"] == 4.6
    assert (c["left_start_t"], c["left_end_t"]) == (0.4, 2.2)
    assert (c["right_start_t"], c["right_end_t"]) == (5.0, 14.0)
    assert c["exact"] is True
    assert c["confidence"] == pytest.approx(1.0, abs=1e-5)
    assert res["stats"]["runs_total"] == 1
    assert res["stats"]["runs_considered"] == 1
    assert res["stats"]["candidates"] == 1

    # min_gap=2.0：s=0..11 全合法 → 12 帧连续 run
    r20 = detect_repeat_windows(V, t, min_gap=2.0)
    assert len(r20["candidates"]) == 1
    c20 = r20["candidates"][0]
    assert (c20["left_idx"], c20["right_idx"], c20["frames"]) == (0, 12, 12)
    assert c20["lag_s"] == 2.4

    # min_gap=4.0：仍只有 s>=2 合法 → 10 帧
    r40 = detect_repeat_windows(V, t, min_gap=4.0)
    assert len(r40["candidates"]) == 1
    c40 = r40["candidates"][0]
    assert (c40["left_idx"], c40["right_idx"], c40["frames"]) == (2, 14, 10)
    assert c40["lag_s"] == 4.6

    # min_gap=4.7：s=2（4.6）也不合法 → s=3..11 共 9 帧
    r47 = detect_repeat_windows(V, t, min_gap=4.7)
    assert len(r47["candidates"]) == 1
    c47 = r47["candidates"][0]
    assert (c47["left_idx"], c47["right_idx"], c47["frames"]) == (3, 15, 9)
    assert c47["lag_s"] == 5.4

    # min_gap 超过最大帧对间隔：无合法帧对
    r_far = detect_repeat_windows(V, t, min_gap=11.9)
    assert r_far["candidates"] == []
    assert r_far["stats"]["runs_total"] == 0


def test_uniform_min_gap_prunes_lag_and_out_of_range():
    V = _rand_unit(40, 64, seed=10)
    V[13:23] = V[2:12]  # 10 帧副本，lag=11
    times = np.arange(40, dtype=float) * 0.5  # 0.5s/帧，lag_s=5.5s
    r_too_close = detect_repeat_windows(V, times, min_gap=6.0)
    assert r_too_close["candidates"] == []
    st = r_too_close["stats"]
    assert st["lags"] == 28  # lag 12..39
    assert st["comparisons"] == (40 - 12) * (40 - 12 + 1) // 2
    assert st["runs_total"] == 0
    assert st["candidates"] == 0

    r_ok = detect_repeat_windows(V, times, min_gap=5.0)
    assert len(r_ok["candidates"]) == 1
    c = r_ok["candidates"][0]
    assert (c["left_idx"], c["right_idx"], c["frames"]) == (2, 13, 10)
    assert c["lag_s"] == 5.5
    assert r_ok["stats"]["lags"] == 30
    assert r_ok["stats"]["comparisons"] == (40 - 10) * (40 - 10 + 1) // 2

    r_far = detect_repeat_windows(V, times, min_gap=100.0)
    assert r_far["candidates"] == []
    assert r_far["stats"]["lags"] == 0
    assert r_far["stats"]["comparisons"] == 0


def test_multiple_occurrences_and_max_candidates_truncation():
    V = _rand_unit(70, 64, seed=11)
    clip = V[0:10].copy()
    for start in (15, 30, 45):
        V[start : start + 10] = clip
    res = detect_repeat_windows(V, np.arange(70, dtype=float))
    cands = res["candidates"]
    pairs = {(c["left_idx"], c["right_idx"]) for c in cands}
    expected = {(0, 15), (0, 30), (0, 45), (15, 30), (15, 45), (30, 45)}
    assert pairs == expected
    st = res["stats"]
    assert st["runs_total"] == 6
    assert st["runs_considered"] == 6
    assert st["candidates"] == 6
    assert st["truncated"] is False
    assert all(c["frames"] == 10 and c["exact"] for c in cands)
    ev = [c["evidence_score"] for c in cands]
    assert ev == sorted(ev, reverse=True)

    res2 = detect_repeat_windows(
        V, np.arange(70, dtype=float), max_candidates=2
    )
    assert len(res2["candidates"]) == 2
    st2 = res2["stats"]
    assert st2["runs_total"] == 6
    assert st2["runs_considered"] == 6
    assert st2["candidates"] == 2
    assert st2["truncated"] is True
    returned = {(c["left_idx"], c["right_idx"]) for c in res2["candidates"]}
    assert returned <= expected

    # 截断上限正好等于候选数时不标 truncated
    res3 = detect_repeat_windows(
        V, np.arange(70, dtype=float), max_candidates=6
    )
    assert len(res3["candidates"]) == 6
    assert res3["stats"]["truncated"] is False


def test_repeat_params_validation_and_to_dict():
    p = RepeatParams()
    assert p.min_frames == 2
    d = p.to_dict()
    assert d["min_frames"] == 2
    assert "window" not in d
    assert d["evidence_formula"] == EVIDENCE_FORMULA
    assert "evidence_score" in d["evidence_formula"]
    assert d["alignment"] == "any-frame-offset"
    assert RepeatParams(min_frames=1).to_dict()["min_frames"] == 1

    for bad in (0, -1, True, 2.5):
        val: Any = bad
        with pytest.raises(RepeatArgsError) as ei:
            RepeatParams(min_frames=val)
        assert "--min-frames" in ei.value.message
    with pytest.raises(RepeatArgsError):
        RepeatParams(frame_threshold=0.0)
    with pytest.raises(RepeatArgsError):
        RepeatParams(frame_threshold=1.5)
    with pytest.raises(RepeatArgsError):
        RepeatParams(threshold=0.0)
    with pytest.raises(RepeatArgsError):
        RepeatParams(min_gap=-1.0)
    with pytest.raises(RepeatArgsError):
        RepeatParams(max_candidates=0)


def test_plan_segment_labels_classify_filter_and_cap_semantics():
    """plan 段标签：同段/跨段标记、--only-cross-segment 过滤、统计与截断语义。"""
    V = _rand_unit(40, 64, seed=601)
    clip = V[2:5].copy()
    V[8:11] = clip
    V[22:25] = clip
    labels = [1] * 20 + [2] * 20
    times = np.arange(40, dtype=float)

    res = detect_repeat_windows(V, times, segment_labels=labels)
    by_pair = {(c["left_idx"], c["right_idx"]): c for c in res["candidates"]}
    assert set(by_pair) == {(2, 8), (8, 22), (2, 22)}
    same = by_pair[(2, 8)]
    assert (same["left_segment"], same["right_segment"]) == (1, 1)
    assert same["within_segment"] is True and same["cross_segment"] is False
    for pair in ((8, 22), (2, 22)):
        c = by_pair[pair]
        assert (c["left_segment"], c["right_segment"]) == (1, 2)
        assert c["cross_segment"] is True and c["within_segment"] is False
    st = res["stats"]
    assert st["candidates"] == 3 and st["total_candidates"] == 3
    assert st["cross_segment_candidates"] == 2
    assert st["same_segment_candidates"] == 1
    assert st["truncated"] is False

    # 过滤：只留跨段候选；同段候选计入统计
    filtered = detect_repeat_windows(
        V, times, segment_labels=labels, only_cross_segment=True
    )
    assert [
        (c["left_idx"], c["right_idx"]) for c in filtered["candidates"]
    ] == [(8, 22), (2, 22)]
    assert all(
        c["cross_segment"] and not c["within_segment"]
        for c in filtered["candidates"]
    )
    fst = filtered["stats"]
    assert fst["candidates"] == 2
    assert fst["total_candidates"] == 3
    assert fst["cross_segment_candidates"] == 2
    assert fst["same_segment_candidates"] == 1
    assert fst["truncated"] is False

    # max_candidates=2：同段候选排第一也不占跨段名额；无过滤时才截断
    filtered_cap = detect_repeat_windows(
        V,
        times,
        segment_labels=labels,
        only_cross_segment=True,
        max_candidates=2,
    )
    assert len(filtered_cap["candidates"]) == 2
    assert filtered_cap["stats"]["truncated"] is False
    assert filtered_cap["stats"]["same_segment_candidates"] == 1
    no_filter_cap = detect_repeat_windows(
        V, times, segment_labels=labels, max_candidates=2
    )
    assert len(no_filter_cap["candidates"]) == 2
    assert no_filter_cap["candidates"][0]["within_segment"] is True
    assert no_filter_cap["stats"]["truncated"] is True

    filtered_cap1 = detect_repeat_windows(
        V,
        times,
        segment_labels=labels,
        only_cross_segment=True,
        max_candidates=1,
    )
    assert len(filtered_cap1["candidates"]) == 1
    assert filtered_cap1["candidates"][0]["cross_segment"] is True
    assert filtered_cap1["stats"]["truncated"] is True
    assert filtered_cap1["stats"]["candidates"] == 1

    # 默认（无 segment_labels）不带 plan 字段/统计，行为保持原样
    plain = detect_repeat_windows(V, times)
    assert all(
        "cross_segment" not in c and "within_segment" not in c
        for c in plain["candidates"]
    )
    assert "total_candidates" not in plain["stats"]

    with pytest.raises(RepeatArgsError):
        detect_repeat_windows(V, times, only_cross_segment=True)
    with pytest.raises(RepeatArgsError):
        detect_repeat_windows(V, times, segment_labels=[1] * 39)


def test_large_vector_scan_performance_and_low_memory():
    # 1500 帧 × 768 维：数秒内完成
    V = _rand_unit(1500, 768, seed=21)
    t0 = time.perf_counter()
    res = detect_repeat_windows(V, np.arange(1500, dtype=float))
    wall = time.perf_counter() - t0
    st = res["stats"]
    assert res["candidates"] == []
    assert st["frames"] == 1500
    assert st["lags"] == 1499
    assert st["comparisons"] == 1500 * 1499 // 2
    assert st["runs_total"] == 0
    assert st["elapsed_s"] < 5.0
    assert wall < 10.0

    # 7200 帧（2h@1fps）：不构造 N×N 全矩阵，峰值内存远低于 N² float32(≈207MB)
    V_long = _rand_unit(7200, 64, seed=22)
    tracemalloc.start()
    try:
        t1 = time.perf_counter()
        r_long = detect_repeat_windows(V_long, np.arange(7200, dtype=float))
        wall_long = time.perf_counter() - t1
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    st_long = r_long["stats"]
    assert r_long["candidates"] == []
    assert st_long["frames"] == 7200
    assert st_long["lags"] == 7199
    assert st_long["comparisons"] == 7200 * 7199 // 2
    assert wall_long < 30.0
    assert peak < 150 * 1024 * 1024


# ---------------------------------------------------------------------------
# fixtures for CLI / plan
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def video_ws(tmp_path_factory):
    root = tmp_path_factory.mktemp("ws_video")
    ws = Workspace(root).ensure()
    img_a = _jpeg(root / "imgs" / "a.jpg", (30, 90, 180))
    img_b = _jpeg(root / "imgs" / "b.jpg", (180, 80, 40))
    V = _rand_unit(40, 64, seed=101)
    V[25:35] = V[5:15]
    vid_r, path_r = _add_video(ws, root, "repeat.mp4", V, image_path=img_a)
    Vn = _rand_unit(30, 64, seed=102)
    vid_n, path_n = _add_video(ws, root, "norepeat.mp4", Vn, image_path=img_b)
    Vs = _rand_unit(30, 64, seed=103)
    Vs[20] = Vs[5]
    vid_s, path_s = _add_video(ws, root, "single.mp4", Vs, image_path=img_b)
    return {
        "ws": ws,
        "root": root,
        "repeat_vid": vid_r,
        "repeat_path": path_r,
        "norepeat_vid": vid_n,
        "norepeat_path": path_n,
        "single_vid": vid_s,
        "single_path": path_s,
    }


@pytest.fixture(scope="module")
def plan_ws(tmp_path_factory):
    root = tmp_path_factory.mktemp("ws_plan")
    ws = Workspace(root).ensure()
    img_a = _jpeg(root / "imgs" / "a.jpg", (20, 160, 90))
    img_b = _jpeg(root / "imgs" / "b.jpg", (160, 40, 160))
    Va = _rand_unit(30, 64, seed=201)
    Va[10:20] = Va[0:10]
    Vb = _rand_unit(10, 64, seed=202)
    vid_a, _ = _add_video(ws, root, "a.mp4", Va, image_path=img_a)
    vid_b, _ = _add_video(ws, root, "b.mp4", Vb, image_path=img_b)
    plan = {
        "video": vid_a,
        "segments": [
            {"start_t": 0.0, "end_t": 10.0},
            {"start_t": 10.0, "end_t": 20.0},
            {"video": vid_b, "start_t": 0.0, "end_t": 10.0},
            {"start_t": 0.0, "end_t": 10.0},
            {"start_t": 2.0, "end_t": 4.0},
        ],
    }
    plan_path = root / "cutplan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    return {
        "ws": ws,
        "root": root,
        "vid_a": vid_a,
        "vid_b": vid_b,
        "plan_path": plan_path,
    }


@pytest.fixture(scope="module")
def mixed_plan_ws(tmp_path_factory):
    """同段静态重复（3 个候选）+ 跨段重复（1 个候选）的混合计划。"""
    root = tmp_path_factory.mktemp("ws_mixed_plan")
    ws = Workspace(root).ensure()
    img = _jpeg(root / "imgs" / "m.jpg", (30, 120, 200))
    V = _rand_unit(30, 64, seed=501)
    still = _rand_unit(1, 64, seed=502)[0]
    pair = _rand_unit(2, 64, seed=503)
    for t in (0, 1, 6, 7, 12, 13):
        V[t] = still
    for off in (0, 1):
        V[20 + off] = pair[off]
        V[26 + off] = pair[off]
    vid, _ = _add_video(ws, root, "mixed.mp4", V, image_path=img)
    plan = {
        "video": vid,
        "segments": [
            {"start_t": 0.0, "end_t": 16.0},
            {"start_t": 20.0, "end_t": 24.0},
            {"start_t": 26.0, "end_t": 30.0},
        ],
    }
    plan_path = root / "mixed_plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    return {
        "ws": ws,
        "root": root,
        "vid": vid,
        "plan_path": plan_path,
    }


# ---------------------------------------------------------------------------
# CLI video mode
# ---------------------------------------------------------------------------


def test_cli_video_json_shape_and_path_resolution(video_ws):
    ws = video_ws["ws"]
    vid = video_ws["repeat_vid"]
    res = _invoke(["repeats", vid, "--json", "-w", ws.root])
    assert res.exit_code == 0, res.output
    lines = res.stdout.strip().splitlines()
    assert len(lines) == 1, "JSON 应为单行"
    data = json.loads(lines[0])
    assert {
        "schema_version",
        "ok",
        "mode",
        "params",
        "candidates",
        "source_overlaps",
        "stats",
        "sheet_path",
        "hint",
    } <= set(data)
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["mode"] == "video"
    assert data["video_id"] == vid
    assert data["source_overlaps"] == []
    assert data["sheet_path"] is None
    params = data["params"]
    assert params["min_frames"] == 2
    assert "window" not in params
    assert params["frame_threshold"] == 0.95
    assert params["threshold"] == 0.985
    assert params["min_gap"] == 1.0
    assert params["evidence_formula"] == EVIDENCE_FORMULA
    assert params["alignment"] == "any-frame-offset"
    assert len(data["candidates"]) == 1
    c = data["candidates"][0]
    assert c["index"] == 1
    assert (c["left_start_t"], c["left_end_t"]) == (5.0, 14.0)
    assert (c["right_start_t"], c["right_end_t"]) == (25.0, 34.0)
    assert c["lag_s"] == 20.0 and c["frames"] == 10
    assert c["confidence"] == pytest.approx(1.0, abs=1e-5)
    assert c["min_similarity"] >= 0.999
    assert c["mean_similarity"] == pytest.approx(1.0, abs=1e-5)
    assert c["hit_frames"] == 10 and c["hit_ratio"] == 1.0
    assert c["all_hit"] is True
    assert c["coverage"] == 1.0
    assert c["evidence_score"] == pytest.approx(10.0, abs=1e-3)
    assert c["exact"] is True and c["kind"] == "exact"
    assert c["static"] is False
    assert c["needs_llm_review"] is True
    # 单视频没有计划段：段相关字段恒定 false/null
    assert c["within_segment"] is False
    assert c["cross_segment"] is False
    assert c["left_segment"] is None and c["right_segment"] is None
    assert "left_block" not in c and "right_block" not in c
    st = data["stats"]
    assert st["frames"] == 40
    assert st["lags"] == 39
    assert st["comparisons"] == 780
    assert st["runs_total"] == 1
    assert st["runs_considered"] == 1
    assert st["candidates"] == 1
    assert st["clusters_merged"] == 0
    assert st["truncated"] is False
    assert st["min_frames"] == 2
    assert st["elapsed_s"] >= 0.0
    assert st["total_candidates"] == 1
    assert st["cross_segment_candidates"] == 0
    assert st["same_segment_candidates"] == 0
    for old_key in (
        "blocks_scanned",
        "blocks_flagged",
        "window_pairs",
        "windows",
        "runs_raw",
    ):
        assert old_key not in st
    assert "非语义" in data["hint"] and "大模型" in data["hint"]
    assert "不自动删" in data["hint"]

    # 传视频路径也能解析到同一 video_id
    res_path = _invoke(
        ["repeats", video_ws["repeat_path"], "--json", "-w", ws.root]
    )
    data_path = _json_out(res_path)
    assert data_path["video_id"] == vid
    assert data_path["candidates"][0]["right_start_t"] == 25.0


def test_cli_min_frames_and_window_alias(video_ws):
    ws = video_ws["ws"]
    # 单帧精确匹配：默认 min_frames=2 不报；--min-frames 1 才报
    res_default = _json_out(
        _invoke(["repeats", video_ws["single_vid"], "--json", "-w", ws.root])
    )
    assert res_default["candidates"] == []
    assert res_default["stats"]["runs_total"] == 1
    assert res_default["stats"]["runs_considered"] == 0

    res_one = _json_out(
        _invoke(
            [
                "repeats",
                video_ws["single_vid"],
                "--min-frames",
                "1",
                "--json",
                "-w",
                ws.root,
            ]
        )
    )
    assert res_one["params"]["min_frames"] == 1
    assert len(res_one["candidates"]) == 1
    c = res_one["candidates"][0]
    assert (c["left_idx"], c["right_idx"], c["frames"]) == (5, 20, 1)
    assert c["exact"] is True
    assert c["evidence_score"] == pytest.approx(1.0, abs=1e-4)
    assert res_one["stats"]["min_frames"] == 1

    # --window 是别名：--window 1 等价 --min-frames 1
    res_win1 = _json_out(
        _invoke(
            [
                "repeats",
                video_ws["single_vid"],
                "--window",
                "1",
                "--json",
                "-w",
                ws.root,
            ]
        )
    )
    assert res_win1["params"]["min_frames"] == 1
    assert res_win1["candidates"] == res_one["candidates"]

    # 两者同时给 → REPEATS_ARGS
    err_both = _error_json(
        _invoke(
            [
                "repeats",
                video_ws["repeat_vid"],
                "--min-frames",
                "2",
                "--window",
                "3",
                "--json",
                "-w",
                ws.root,
            ]
        ),
        2,
    )
    assert err_both["code"] == "REPEATS_ARGS"
    assert "--min-frames" in err_both["message"]
    assert "--window" in err_both["message"]


def test_cli_video_text_summary(video_ws):
    ws = video_ws["ws"]
    vid = video_ws["repeat_vid"]
    res = _invoke(["repeats", vid, "-w", ws.root])
    assert res.exit_code == 0, res.output
    out = res.stdout
    assert "#1" in out
    assert "conf=1.000000" in out
    assert "evidence=" in out
    assert "kind=exact" in out
    assert "static=否" in out
    assert "frames=10" in out and "lag=20.00s" in out
    assert "5.00–14.00s" in out and "25.00–34.00s" in out
    assert "帧 40" in out and "帧对对比 780" in out
    assert "命中段 1" in out and "min_frames=2" in out
    for old_text in ("起点桶", "高置信窗口", "原始游程", "窗口对"):
        assert old_text not in out
    assert "提示：" in out and "大模型" in out
    assert len(out) < 2000

    empty = _invoke(["repeats", video_ws["norepeat_vid"], "-w", ws.root])
    assert empty.exit_code == 0, empty.output
    assert "未发现满足条件的重复候选" in empty.stdout
    assert "提示：" in empty.stdout


def test_cli_help_and_hint_use_full_frame_semantics(video_ws):
    ws = video_ws["ws"]
    data = _json_out(
        _invoke(
            ["repeats", video_ws["repeat_vid"], "--json", "-w", ws.root]
        )
    )
    hint = data["hint"]
    assert "逐帧" in hint and "帧对帧" in hint
    assert "逐块" not in hint and "每块" not in hint
    assert "不设固定" in hint
    assert "--min-frames" in hint
    assert "证据" in hint or "evidence_score" in hint
    assert "默认 10" not in hint and "window=10" not in hint

    help_res = _invoke(["repeats", "--help"])
    assert help_res.exit_code == 0
    help_out = help_res.stdout
    assert "--min-frames" in help_out
    assert "--window" in help_out and "别名" in help_out
    assert "逐帧" in help_out and "帧对帧" in help_out
    assert "逐块" not in help_out and "每块" not in help_out
    assert "默认 10 帧" not in help_out and "window=10" not in help_out
    assert "窗口长度" not in help_out
    assert "任意长度" in help_out
    assert "evidence_score" in help_out


def test_cli_errors_not_indexed_and_args(tmp_path, video_ws):
    ws = video_ws["ws"]
    unindexed = tmp_path / "unindexed.mp4"
    unindexed.write_bytes(b"not-indexed")
    err = _error_json(
        _invoke(["repeats", unindexed, "--json", "-w", ws.root]), 1
    )
    assert err["code"] == "REPEATS_NOT_INDEXED"
    assert "analyze" in err["hint"] and "prep" in err["hint"]

    err2 = _error_json(
        _invoke(["repeats", "nosuchvideo", "--json", "-w", ws.root]), 1
    )
    assert err2["code"] == "REPEATS_NOT_INDEXED"
    assert "analyze" in err2["hint"] and "prep" in err2["hint"]

    text_err = _invoke(["repeats", "nosuchvideo", "-w", ws.root])
    assert text_err.exit_code == 1
    assert "失败" in text_err.output or "未入索引" in text_err.output

    # VIDEO 与 --plan 二选一
    err_both = _error_json(
        _invoke(
            [
                "repeats",
                video_ws["repeat_vid"],
                "--plan",
                tmp_path / "plan.json",
                "--json",
                "-w",
                ws.root,
            ]
        ),
        2,
    )
    assert err_both["code"] == "REPEATS_ARGS"
    assert "--plan" in err_both["message"]

    err_none = _error_json(
        _invoke(["repeats", "--json", "-w", ws.root]), 2
    )
    assert err_none["code"] == "REPEATS_ARGS"
    assert "VIDEO" in err_none["message"] or "--plan" in err_none["message"]

    # 参数校验：每个错误信息点名对应 flag
    bad_cases = [
        (["--min-frames", "0"], "--min-frames"),
        (["--min-frames", "-1"], "--min-frames"),
        (["--window", "0"], "--window"),
        (["--frame-threshold", "0"], "--frame-threshold"),
        (["--frame-threshold", "1.5"], "--frame-threshold"),
        (["--threshold", "-0.1"], "--threshold"),
        (["--threshold", "nan"], "--threshold"),
        (["--min-gap", "-1"], "--min-gap"),
        (["--max-candidates", "0"], "--max-candidates"),
    ]
    for extra, flag in bad_cases:
        e = _error_json(
            _invoke(
                ["repeats", video_ws["repeat_vid"], *extra, "--json", "-w", ws.root]
            ),
            2,
        )
        assert e["code"] == "REPEATS_ARGS"
        assert flag in e["message"], (extra, e)

    # 文本模式参数错误也清晰
    text_bad = _invoke(
        ["repeats", video_ws["repeat_vid"], "--min-frames", "0", "-w", ws.root]
    )
    assert text_bad.exit_code == 2
    assert "--min-frames" in text_bad.output


def test_cli_sheet_generation_and_no_candidates_no_file(tmp_path, video_ws):
    ws = video_ws["ws"]
    res = _invoke(
        ["repeats", video_ws["repeat_vid"], "--sheet", "--json", "-w", ws.root]
    )
    data = _json_out(res)
    assert data["candidates"], "应有候选"
    sheet_path = Path(data["sheet_path"])
    assert sheet_path.is_file()
    assert sheet_path.parent == ws.root / "sheets"
    assert sheet_path.name.startswith("repeats_")
    assert sheet_path.suffix == ".jpg"
    with Image.open(sheet_path) as im:
        assert im.width == 2 * SHEET_CELL_W + 3 * SHEET_GAP
        per_candidate = SHEET_HEADER_H + SHEET_SAMPLES_PER_CANDIDATE * (
            SHEET_CELL_H + SHEET_LABEL_H
        ) + SHEET_GAP
        assert im.height <= SHEET_GAP + SHEET_MAX_CANDIDATES * per_candidate

    # 无候选不写图（sheet_path=null，目录里不新增 repeats_*.jpg）
    before = set((ws.root / "sheets").glob("repeats_*.jpg"))
    res_none = _invoke(
        [
            "repeats",
            video_ws["norepeat_vid"],
            "--sheet",
            "--json",
            "-w",
            ws.root,
        ]
    )
    data_none = _json_out(res_none)
    assert data_none["candidates"] == []
    assert data_none["sheet_path"] is None
    after = set((ws.root / "sheets").glob("repeats_*.jpg"))
    assert after == before

    # 候选很多时联系表最多画 5 个（防大图）
    ws2 = Workspace(tmp_path / "ws_many").ensure()
    img = _jpeg(tmp_path / "many.jpg", (90, 90, 90))
    V = _rand_unit(72, 64, seed=303)
    clip = V[0:10].copy()
    for start in (12, 24, 36, 48, 60):
        V[start : start + 10] = clip
    vid_many, _ = _add_video(ws2, tmp_path, "many.mp4", V, image_path=img)
    res_many = _invoke(
        [
            "repeats",
            vid_many,
            "--sheet",
            "--json",
            "--max-candidates",
            "20",
            "--max-output",
            "0",
            "-w",
            ws2.root,
        ]
    )
    data_many = _json_out(res_many)
    assert len(data_many["candidates"]) >= 10
    many_sheet = Path(data_many["sheet_path"])
    assert many_sheet.is_file()
    per_candidate = SHEET_HEADER_H + SHEET_SAMPLES_PER_CANDIDATE * (
        SHEET_CELL_H + SHEET_LABEL_H
    ) + SHEET_GAP
    max_height = SHEET_GAP + SHEET_MAX_CANDIDATES * per_candidate
    with Image.open(many_sheet) as im_many:
        assert im_many.width == 2 * SHEET_CELL_W + 3 * SHEET_GAP
        assert im_many.height <= max_height
    uncapped_height = SHEET_GAP + len(data_many["candidates"]) * per_candidate
    assert uncapped_height > max_height, "测试素材应能区分是否按 5 候选截断"


def test_cli_fields_projection_and_invalid(video_ws):
    ws = video_ws["ws"]
    vid = video_ws["repeat_vid"]
    fields_spec = (
        "candidates.confidence,candidates.exact,"
        "candidates.evidence_score,stats.frames,stats.min_frames"
    )
    res = _json_out(
        _invoke(
            [
                "repeats",
                vid,
                "--json",
                "--fields",
                fields_spec,
                "-w",
                ws.root,
            ]
        )
    )
    assert set(res) == {"schema_version", "ok", "candidates", "stats"}
    assert res["schema_version"] == 1 and res["ok"] is True
    assert res["candidates"] == [
        {
            "confidence": pytest.approx(1.0, abs=1e-5),
            "exact": True,
            "evidence_score": pytest.approx(10.0, abs=1e-3),
        }
    ]
    assert res["stats"] == {"frames": 40, "min_frames": 2}

    bad = _error_json(
        _invoke(
            [
                "repeats",
                vid,
                "--json",
                "--fields",
                "no_such_field",
                "-w",
                ws.root,
            ]
        ),
        2,
    )
    assert bad["code"] == "FIELDS_INVALID"


# ---------------------------------------------------------------------------
# CLI plan mode & source_overlaps
# ---------------------------------------------------------------------------


def test_plan_mode_cross_segment_runs_and_source_overlaps(plan_ws):
    ws = plan_ws["ws"]
    plan_path = plan_ws["plan_path"]
    data = _json_out(
        _invoke(
            [
                "repeats",
                "--plan",
                plan_path,
                "--json",
                "--no-output-budget",
                "-w",
                ws.root,
            ]
        )
    )
    assert data["schema_version"] == 1 and data["ok"] is True
    assert data["mode"] == "plan"
    assert data["segment_count"] == 5
    assert data["plan"] == str(plan_path.resolve())
    assert data["sheet_path"] is None
    st = data["stats"]
    assert st["frames"] == 42  # 10+10+10+10+2
    assert st["lags"] == 41
    assert st["comparisons"] == 42 * 41 // 2
    assert st["runs_total"] == 6
    assert st["runs_considered"] == 6
    assert st["candidates"] == 6
    assert st["clusters_merged"] == 0
    assert st["truncated"] is False
    assert st["min_frames"] == 2
    assert st["total_candidates"] == 6
    assert st["cross_segment_candidates"] == 6
    assert st["same_segment_candidates"] == 0

    cands = data["candidates"]
    by_pair = {
        (c["left"]["out_start_t"], c["right"]["out_start_t"]): c for c in cands
    }
    # 三个 10 帧整段重复 + seg5 短段（2 帧）与 seg1/seg2/seg4 的 2 帧命中（无 10 帧门槛）
    assert set(by_pair) == {
        (0.0, 10.0),
        (10.0, 30.0),
        (0.0, 30.0),
        (32.0, 40.0),
        (12.0, 40.0),
        (2.0, 40.0),
    }
    for c in cands:
        assert c["frames"] in (2, 10)
        assert c["confidence"] == pytest.approx(1.0, abs=1e-5)
        assert c["evidence_score"] == pytest.approx(c["frames"], abs=1e-2)
        assert c["exact"] is True and c["kind"] == "exact"
        assert c["static"] is False
        assert c["all_hit"] is True
        assert c["hit_frames"] == c["frames"] and c["hit_ratio"] == 1.0
        assert c["coverage"] == 1.0
        assert c["needs_llm_review"] is True
        assert c["cross_segment"] is True
        assert c["within_segment"] is False
        assert c["left_segment"] == c["left"]["segment"]
        assert c["right_segment"] == c["right"]["segment"]
        assert c["left_segment"] != c["right_segment"]
        assert "left_block" not in c and "right_block" not in c
        for side in ("left", "right"):
            for key in (
                "out_start_t",
                "out_end_t",
                "segment",
                "video_id",
                "src_start_t",
                "src_end_t",
            ):
                assert key in c[side]

    c1 = by_pair[(0.0, 30.0)]
    assert c1["frames"] == 10 and c1["lag_s"] == 30.0
    assert c1["out_start_t"] == 0.0 and c1["out_end_t"] == 9.0
    assert c1["segment"] == 1 and c1["video_id"] == plan_ws["vid_a"]
    assert c1["src_start_t"] == 0.0 and c1["src_end_t"] == 9.0
    assert c1["left"]["segment"] == 1
    assert c1["right"] == {
        "out_start_t": 30.0,
        "out_end_t": 39.0,
        "segment": 4,
        "video_id": plan_ws["vid_a"],
        "src_start_t": 0.0,
        "src_end_t": 9.0,
        "crosses_segments": False,
    }
    assert c1["left"]["crosses_segments"] is False

    c2 = by_pair[(32.0, 40.0)]
    assert c2["frames"] == 2 and c2["lag_s"] == 8.0
    assert c2["segment"] == 4 and c2["video_id"] == plan_ws["vid_a"]
    assert c2["src_start_t"] == 2.0 and c2["src_end_t"] == 3.0
    assert c2["left"]["out_start_t"] == 32.0
    assert c2["left"]["out_end_t"] == 33.0
    assert c2["right"] == {
        "out_start_t": 40.0,
        "out_end_t": 41.0,
        "segment": 5,
        "video_id": plan_ws["vid_a"],
        "src_start_t": 2.0,
        "src_end_t": 3.0,
        "crosses_segments": False,
    }

    c3 = by_pair[(2.0, 40.0)]
    assert c3["frames"] == 2 and c3["lag_s"] == 38.0
    assert c3["segment"] == 1 and c3["right"]["segment"] == 5
    assert c3["src_start_t"] == 2.0 and c3["right"]["src_start_t"] == 2.0
    assert c3["out_start_t"] == 2.0 and c3["out_end_t"] == 3.0
    assert c3["right"]["out_start_t"] == 40.0
    assert c3["right"]["out_end_t"] == 41.0

    c4 = by_pair[(0.0, 10.0)]
    assert c4["frames"] == 10 and c4["lag_s"] == 10.0
    assert c4["segment"] == 1 and c4["src_start_t"] == 0.0
    assert c4["src_end_t"] == 9.0
    assert c4["right"]["segment"] == 2
    assert c4["right"]["out_start_t"] == 10.0
    assert c4["right"]["src_start_t"] == 10.0
    assert c4["right"]["src_end_t"] == 19.0

    c5 = by_pair[(10.0, 30.0)]
    assert c5["frames"] == 10 and c5["lag_s"] == 20.0
    assert c5["segment"] == 2 and c5["src_start_t"] == 10.0
    assert c5["src_end_t"] == 19.0
    assert c5["right"]["segment"] == 4
    assert c5["right"]["src_start_t"] == 0.0
    assert c5["right"]["src_end_t"] == 9.0

    c6 = by_pair[(12.0, 40.0)]
    assert c6["frames"] == 2 and c6["lag_s"] == 28.0
    assert c6["segment"] == 2 and c6["src_start_t"] == 12.0
    assert c6["src_end_t"] == 13.0
    assert c6["right"]["segment"] == 5
    assert c6["right"]["src_start_t"] == 2.0
    assert c6["right"]["src_end_t"] == 3.0

    # 证据分降序：三个 10 帧在前，三个 2 帧在后
    ev = [c["evidence_score"] for c in cands]
    assert ev == sorted(ev, reverse=True)
    assert [c["frames"] for c in cands[:3]] == [10, 10, 10]
    assert [c["frames"] for c in cands[3:]] == [2, 2, 2]
    assert {c["lag_s"] for c in cands[3:]} == {8.0, 28.0, 38.0}

    # 同源区间重用：短段（seg5 仅 2s）与同区间 seg1/seg4 都要发现
    overlaps = data["source_overlaps"]
    pairs = {(o["segment_a"], o["segment_b"]) for o in overlaps}
    assert pairs == {(1, 4), (1, 5), (4, 5)}
    first = overlaps[0]
    assert (first["segment_a"], first["segment_b"]) == (1, 4)
    assert first["video_id"] == plan_ws["vid_a"]
    assert first["overlap_s"] == 10.0
    assert first["ratio"] == 1.0
    assert first["identical"] is True and first["kind"] == "identical"
    short = [o for o in overlaps if 5 in (o["segment_a"], o["segment_b"])]
    assert len(short) == 2
    for o in short:
        assert o["overlap_s"] == 2.0
        assert o["ratio"] == 1.0
        assert o["identical"] is False and o["kind"] == "overlap"
        assert o["overlap_start_t"] == 2.0 and o["overlap_end_t"] == 4.0
    assert "source_overlaps" in data["hint"]


def test_plan_mode_text_and_sheet(plan_ws):
    ws = plan_ws["ws"]
    plan_path = plan_ws["plan_path"]
    data = _json_out(
        _invoke(
            [
                "repeats",
                "--plan",
                plan_path,
                "--json",
                "--sheet",
                "--no-output-budget",
                "-w",
                ws.root,
            ]
        )
    )
    sheet_path = Path(data["sheet_path"])
    assert sheet_path.is_file()
    assert sheet_path.parent == ws.root / "sheets"
    assert sheet_path.name.startswith("repeats_plan_")
    assert sheet_path.suffix == ".jpg"
    with Image.open(sheet_path) as im:
        assert im.width == 2 * SHEET_CELL_W + 3 * SHEET_GAP
        assert im.height > 0

    res_text = _invoke(["repeats", "--plan", plan_path, "-w", ws.root])
    assert res_text.exit_code == 0, res_text.output
    out = res_text.stdout
    assert "段1" in out and "源" in out and "成片" in out
    assert "帧对对比 861" in out and "命中段 6" in out
    assert "min_frames=2" in out and "evidence=" in out
    assert "高置信窗口" not in out and "原始游程" not in out
    assert "同源区间重用 3 处" in out
    assert "（同区间）" in out
    assert "提示：" in out
    assert "跨段 6 · 同段 0" in out
    assert "cross_segment=是（跨段）" in out
    assert "--only-cross-segment" not in out


def test_plan_mode_errors(tmp_path, plan_ws):
    ws = plan_ws["ws"]
    missing = tmp_path / "missing_plan.json"
    err = _error_json(
        _invoke(["repeats", "--plan", missing, "--json", "-w", ws.root]), 1
    )
    assert err["code"] == "REPEATS_PLAN"
    assert "计划文件不存在" in err["message"]

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    err_bad = _error_json(
        _invoke(["repeats", "--plan", bad_json, "--json", "-w", ws.root]), 1
    )
    assert err_bad["code"] == "REPEATS_PLAN"

    no_video = tmp_path / "no_video.json"
    no_video.write_text(
        json.dumps({"segments": [{"start_t": 0, "end_t": 2}]}), encoding="utf-8"
    )
    err_nov = _error_json(
        _invoke(["repeats", "--plan", no_video, "--json", "-w", ws.root]), 1
    )
    assert err_nov["code"] == "REPEATS_PLAN"
    assert "video" in err_nov["message"]

    missing_video = tmp_path / "missing_video.json"
    missing_video.write_text(
        json.dumps(
            {
                "segments": [
                    {"video": str(tmp_path / "nope.mp4"), "start_t": 0, "end_t": 2}
                ]
            }
        ),
        encoding="utf-8",
    )
    err_mv = _error_json(
        _invoke(["repeats", "--plan", missing_video, "--json", "-w", ws.root]),
        1,
    )
    assert err_mv["code"] == "REPEATS_NOT_INDEXED"
    assert "analyze" in err_mv["hint"] and "prep" in err_mv["hint"]


def test_plan_nonuniform_mixed_fps_min_gap_not_missed(tmp_path):
    """P2-1 回归：混合 fps plan 不能按全片中位帧间隔把合法短 lag 剪掉。"""
    ws = Workspace(tmp_path / "ws_mixed").ensure()
    img_a = _jpeg(tmp_path / "imgs" / "a.jpg", (20, 30, 40))
    img_b = _jpeg(tmp_path / "imgs" / "b.jpg", (200, 100, 50))
    rng = np.random.default_rng(401)
    Va = rng.standard_normal((100, 64)).astype(np.float32)
    Va /= np.linalg.norm(Va, axis=1, keepdims=True)
    Vb = np.tile(_rand_unit(1, 64, seed=402), (13, 1))
    times_a = [i / 5.0 for i in range(100)]  # A 5fps 100 帧（0.2s 间隔）
    vid_a, _ = _add_video(
        ws,
        tmp_path,
        "a5fps.mp4",
        Va,
        image_path=img_a,
        times=times_a,
        fps=5.0,
    )
    vid_b, _ = _add_video(
        ws,
        tmp_path,
        "b1fps.mp4",
        Vb,
        image_path=img_b,
        times=[float(i) for i in range(13)],
        fps=1.0,
    )
    plan = {
        "segments": [
            {"video": vid_a, "start_t": 0.0, "end_t": 20.0},
            {"video": vid_b, "start_t": 0.0, "end_t": 13.0},
        ]
    }
    plan_path = tmp_path / "mixed_plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    data = _json_out(
        _invoke(["repeats", "--plan", plan_path, "--json", "-w", ws.root])
    )
    st = data["stats"]
    assert st["frames"] == 113
    # 非均匀时间轴：min_lag=1（lags=1..112），而非 median dt=0.2 剪成 min_lag=5
    assert st["lags"] == 112
    assert st["comparisons"] == 113 * 112 // 2
    cands = data["candidates"]
    assert cands, "B 段内 1fps、13 帧全同向量，lag 1..3 不应被 median dt 剪枝漏检"
    assert all(c["lag_s"] >= 1.0 - 1e-9 for c in cands)
    assert len(cands) == 1
    c = cands[0]
    assert c["segment"] == 2 and c["video_id"] == vid_b
    assert c["left"]["segment"] == 2 and c["right"]["segment"] == 2
    assert c["out_start_t"] == 20.0 and c["right"]["out_start_t"] == 21.0
    assert c["lag_s"] == 1.0
    assert c["frames"] == 12
    assert c["exact"] is True and c["static"] is True
    assert c["evidence_score"] == pytest.approx(12.0, abs=1e-2)
    assert c["within_segment"] is True and c["cross_segment"] is False
    assert (c["left_segment"], c["right_segment"]) == (2, 2)
    assert st["runs_total"] == 12
    assert st["runs_considered"] == 11
    assert st["clusters_merged"] == 10
    assert st["total_candidates"] == 1
    assert st["cross_segment_candidates"] == 0
    assert st["same_segment_candidates"] == 1

    # 非均匀时间轴下 lag_s<min_gap 逐帧对过滤：只留 lag_s>=2.5s 的段
    data_gap = _json_out(
        _invoke(
            [
                "repeats",
                "--plan",
                plan_path,
                "--min-gap",
                "2.5",
                "--json",
                "-w",
                ws.root,
            ]
        )
    )
    cands_gap = data_gap["candidates"]
    assert len(cands_gap) == 1
    assert cands_gap[0]["lag_s"] == 3.0
    assert cands_gap[0]["frames"] == 10
    assert all(c["lag_s"] >= 2.5 - 1e-9 for c in cands_gap)
    assert cands_gap[0]["out_start_t"] == 20.0
    assert cands_gap[0]["right"]["out_start_t"] == 23.0
    st_gap = data_gap["stats"]
    assert st_gap["runs_total"] == 10
    assert st_gap["runs_considered"] == 9
    assert st_gap["clusters_merged"] == 8
    assert cands_gap[0]["within_segment"] is True
    assert cands_gap[0]["cross_segment"] is False
    assert (cands_gap[0]["left_segment"], cands_gap[0]["right_segment"]) == (2, 2)
    assert st_gap["total_candidates"] == 1
    assert st_gap["cross_segment_candidates"] == 0
    assert st_gap["same_segment_candidates"] == 1


def test_plan_nonuniform_gap_timeline_not_missed(tmp_path):
    """P2-1 回归：段内/段间时间缺口导致非均匀时间轴时，稀疏区短 lag 也要检出。"""
    ws = Workspace(tmp_path / "ws_gap").ensure()
    img = _jpeg(tmp_path / "imgs" / "g.jpg", (10, 120, 220))
    dense = _rand_unit(40, 64, seed=411)
    sparse_vec = _rand_unit(1, 64, seed=412)[0]
    sparse = np.tile(sparse_vec, (13, 1))
    V = np.vstack([dense, sparse])
    # 39×0.2s + 1×4.2s 缺口 + 12×1.0s：median dt=0.2，旧逻辑会令 min_lag=5
    times = [i * 0.2 for i in range(40)] + [12.0 + i * 1.0 for i in range(13)]
    vid, _ = _add_video(
        ws, tmp_path, "gap.mp4", V, image_path=img, times=times, fps=1.0
    )
    plan = {"video": vid, "segments": [{"start_t": 0.0, "end_t": 25.0}]}
    plan_path = tmp_path / "gap_plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    data = _json_out(
        _invoke(["repeats", "--plan", plan_path, "--json", "-w", ws.root])
    )
    st = data["stats"]
    assert st["frames"] == 53
    assert st["lags"] == 52  # 非均匀：min_lag=1 → 1..52
    assert st["comparisons"] == 53 * 52 // 2
    cands = data["candidates"]
    assert cands, "缺口后 1fps 稀疏区同向量重复应检出"
    assert all(c["lag_s"] >= 1.0 - 1e-9 for c in cands)
    assert len(cands) == 1
    c = cands[0]
    assert c["segment"] == 1 and c["video_id"] == vid
    assert c["out_start_t"] == 12.0 and c["right"]["out_start_t"] == 13.0
    assert c["lag_s"] == 1.0
    assert c["frames"] == 12
    assert c["exact"] is True and c["static"] is True
    assert c["within_segment"] is True and c["cross_segment"] is False
    assert (c["left_segment"], c["right_segment"]) == (1, 1)
    assert st["runs_total"] == 12
    assert st["runs_considered"] == 11
    assert st["clusters_merged"] == 10
    assert st["total_candidates"] == 1
    assert st["cross_segment_candidates"] == 0
    assert st["same_segment_candidates"] == 1


def test_plan_only_cross_segment_keeps_source_overlaps(plan_ws):
    """--only-cross-segment 只影响 candidates；source_overlaps 仍单独完整报告。"""
    ws = plan_ws["ws"]
    plan_path = plan_ws["plan_path"]
    data = _json_out(
        _invoke(
            [
                "repeats",
                "--plan",
                plan_path,
                "--only-cross-segment",
                "--json",
                "--no-output-budget",
                "-w",
                ws.root,
            ]
        )
    )
    cands = data["candidates"]
    assert len(cands) == 6
    assert [c["index"] for c in cands] == [1, 2, 3, 4, 5, 6]
    assert all(c["cross_segment"] and not c["within_segment"] for c in cands)
    overlaps = data["source_overlaps"]
    assert len(overlaps) == 3
    assert {(o["segment_a"], o["segment_b"]) for o in overlaps} == {
        (1, 4),
        (1, 5),
        (4, 5),
    }
    st = data["stats"]
    assert st["candidates"] == 6 and st["total_candidates"] == 6
    assert st["cross_segment_candidates"] == 6
    assert st["same_segment_candidates"] == 0
    assert st["truncated"] is False and st["clusters_merged"] == 0
    assert "source_overlaps" in data["hint"]
    assert "--only-cross-segment" in data["hint"]


def test_plan_mixed_within_cross_filter_stats_and_hint(tmp_path, mixed_plan_ws):
    """混合计划：跨段候选保留；同段 static 候选标 within_segment 并被过滤；统计+提示。"""
    ws = mixed_plan_ws["ws"]
    plan_path = mixed_plan_ws["plan_path"]
    data = _json_out(
        _invoke(
            [
                "repeats",
                "--plan",
                plan_path,
                "--json",
                "--no-output-budget",
                "-w",
                ws.root,
            ]
        )
    )
    cands = data["candidates"]
    assert len(cands) == 4
    assert all(
        "within_segment" in c and "cross_segment" in c
        and "left_segment" in c and "right_segment" in c
        for c in cands
    )
    assert all(c["cross_segment"] != c["within_segment"] for c in cands)
    cross = [c for c in cands if c["cross_segment"]]
    same = [c for c in cands if c["within_segment"]]
    assert len(cross) == 1 and len(same) == 3
    cc = cross[0]
    assert (cc["left_segment"], cc["right_segment"]) == (2, 3)
    assert cc["left"]["segment"] == 2 and cc["right"]["segment"] == 3
    assert cc["static"] is False and cc["exact"] is True
    for c in same:
        assert c["left_segment"] == c["right_segment"] == 1
        assert c["left"]["segment"] == 1 and c["right"]["segment"] == 1
        assert c["static"] is True and c["exact"] is True
        assert c["frames"] == 2
    for key in (
        "index",
        "out_start_t",
        "out_end_t",
        "segment",
        "video_id",
        "src_start_t",
        "src_end_t",
        "left",
        "right",
        "lag_frames",
        "lag_s",
        "frames",
        "hit_frames",
        "hit_ratio",
        "all_hit",
        "min_similarity",
        "mean_similarity",
        "coverage",
        "confidence",
        "evidence_score",
        "exact",
        "kind",
        "static",
        "needs_llm_review",
    ):
        assert key in cc
    st = data["stats"]
    assert st["candidates"] == 4 and st["total_candidates"] == 4
    assert st["cross_segment_candidates"] == 1
    assert st["same_segment_candidates"] == 3
    assert st["truncated"] is False and st["clusters_merged"] == 0
    assert "--only-cross-segment" in data["hint"]

    # 文本输出：计数、同段/跨段标记、建议过滤提示
    text_res = _invoke(["repeats", "--plan", plan_path, "-w", ws.root])
    assert text_res.exit_code == 0, text_res.output
    out = text_res.stdout
    assert "跨段 1 · 同段 3" in out
    assert "cross_segment=是（跨段）" in out
    assert "within_segment=是（同段）" in out
    assert "--only-cross-segment" in out
    assert "提示：" in out

    # 过滤：同段 static 候选全部被过滤，只留跨段候选；统计仍报告被过滤计数
    filt = _json_out(
        _invoke(
            [
                "repeats",
                "--plan",
                plan_path,
                "--only-cross-segment",
                "--json",
                "--no-output-budget",
                "-w",
                ws.root,
            ]
        )
    )
    fc = filt["candidates"]
    assert len(fc) == 1
    assert fc[0]["cross_segment"] is True and fc[0]["within_segment"] is False
    assert (fc[0]["left_segment"], fc[0]["right_segment"]) == (2, 3)
    assert fc[0]["index"] == 1
    fst = filt["stats"]
    assert fst["candidates"] == 1 and fst["total_candidates"] == 4
    assert fst["cross_segment_candidates"] == 1
    assert fst["same_segment_candidates"] == 3
    assert fst["truncated"] is False
    assert "已按 --only-cross-segment" in filt["hint"]
    assert filt["source_overlaps"] == []

    # 过滤 + 联系表：只为保留下来的跨段候选出图
    sheet_data = _json_out(
        _invoke(
            [
                "repeats",
                "--plan",
                plan_path,
                "--only-cross-segment",
                "--sheet",
                "--json",
                "--no-output-budget",
                "-w",
                ws.root,
            ]
        )
    )
    assert len(sheet_data["candidates"]) == 1
    assert Path(sheet_data["sheet_path"]).is_file()

    # 只有同段候选的计划：过滤后 candidates=[]，但计数/提示仍在
    same_only = tmp_path / "same_only.json"
    same_only.write_text(
        json.dumps(
            {
                "video": mixed_plan_ws["vid"],
                "segments": [{"start_t": 0.0, "end_t": 16.0}],
            }
        ),
        encoding="utf-8",
    )
    empty_filt = _json_out(
        _invoke(
            [
                "repeats",
                "--plan",
                same_only,
                "--only-cross-segment",
                "--json",
                "--no-output-budget",
                "-w",
                ws.root,
            ]
        )
    )
    assert empty_filt["candidates"] == []
    assert empty_filt["source_overlaps"] == []
    est = empty_filt["stats"]
    assert est["candidates"] == 0 and est["total_candidates"] == 3
    assert est["cross_segment_candidates"] == 0
    assert est["same_segment_candidates"] == 3
    assert est["truncated"] is False
    ehint = empty_filt["hint"]
    assert "--only-cross-segment" in ehint
    assert "没有符合条件的跨段候选" in ehint
    assert "同段候选 3 个已过滤" in ehint
    assert "未发现满足条件的重复候选" not in ehint
    assert "可放宽 --threshold" not in ehint
    assert "--min-frames 1" not in ehint

    # 全过滤的文本输出不能再说“未发现满足条件的重复候选/可放宽阈值”
    empty_text = _invoke(
        ["repeats", "--plan", same_only, "--only-cross-segment", "-w", ws.root]
    )
    assert empty_text.exit_code == 0, empty_text.output
    eout = empty_text.stdout
    assert "候选 0（总 3 · 跨段 0 · 同段 3）" in eout
    assert "没有符合过滤条件的候选" in eout
    assert "同段候选 3 个已过滤" in eout
    assert "未发现满足条件的重复候选" not in eout
    assert "可放宽 --threshold" not in eout
    assert "可设 --min-frames 1" not in eout

    # --fields 可投影新候选字段与统计
    proj = _json_out(
        _invoke(
            [
                "repeats",
                "--plan",
                plan_path,
                "--only-cross-segment",
                "--json",
                "--fields",
                (
                    "candidates.index,candidates.cross_segment,"
                    "candidates.within_segment,candidates.left_segment,"
                    "candidates.right_segment,stats.total_candidates,"
                    "stats.cross_segment_candidates,stats.same_segment_candidates"
                ),
                "-w",
                ws.root,
            ]
        )
    )
    assert proj["candidates"] == [
        {
            "index": 1,
            "cross_segment": True,
            "within_segment": False,
            "left_segment": 2,
            "right_segment": 3,
        }
    ]
    assert proj["stats"] == {
        "total_candidates": 4,
        "cross_segment_candidates": 1,
        "same_segment_candidates": 3,
    }


def test_cli_only_cross_segment_requires_plan_and_rejects_value(
    video_ws, plan_ws
):
    ws = video_ws["ws"]
    err = _error_json(
        _invoke(
            [
                "repeats",
                video_ws["repeat_vid"],
                "--only-cross-segment",
                "--json",
                "-w",
                ws.root,
            ]
        ),
        2,
    )
    assert err["code"] == "REPEATS_ARGS"
    assert "--only-cross-segment" in err["message"]
    assert "--plan" in err["message"]

    text_bad = _invoke(
        ["repeats", video_ws["repeat_vid"], "--only-cross-segment", "-w", ws.root]
    )
    assert text_bad.exit_code == 2
    assert "--only-cross-segment" in text_bad.output

    err_none = _error_json(
        _invoke(["repeats", "--only-cross-segment", "--json", "-w", ws.root]), 2
    )
    assert err_none["code"] == "REPEATS_ARGS"
    assert "--only-cross-segment" in err_none["message"]
    assert "--plan" in err_none["message"]

    # 纯开关不接受值（true/false/1/=...）
    for extra in (
        ["--only-cross-segment", "true"],
        ["--only-cross-segment=false"],
        ["--only-cross-segment", "1"],
    ):
        res = _invoke(
            [
                "repeats",
                "--plan",
                plan_ws["plan_path"],
                *extra,
                "--json",
                "-w",
                plan_ws["ws"].root,
            ]
        )
        assert res.exit_code == 2, res.output
        assert "纯开关" in res.output and "不带值" in res.output


def test_find_source_overlaps_detects_short_and_identical_only_same_source():
    from cutlens.repeats import find_source_overlaps

    segs = [
        {"segment": 1, "video_id": "A", "start_t": 0.0, "end_t": 10.0},
        {"segment": 2, "video_id": "B", "start_t": 0.0, "end_t": 10.0},
        {"segment": 3, "video_id": "A", "start_t": 2.0, "end_t": 4.0},
        {"segment": 4, "video_id": "A", "start_t": 10.0, "end_t": 15.0},
        {"segment": 5, "video_id": "A", "start_t": 0.0, "end_t": 10.0},
    ]
    overlaps = find_source_overlaps(segs)
    pairs = {(o["segment_a"], o["segment_b"]) for o in overlaps}
    # 1-3 重叠 2s（短段），1-5 同区间 10s，3-5 重叠 2s；1-4 仅边界相接不算
    assert pairs == {(1, 3), (1, 5), (3, 5)}
    ident = [o for o in overlaps if o["identical"]]
    assert len(ident) == 1
    assert (ident[0]["segment_a"], ident[0]["segment_b"]) == (1, 5)
    assert ident[0]["ratio"] == 1.0 and ident[0]["overlap_s"] == 10.0
    seg13 = next(
        o for o in overlaps if (o["segment_a"], o["segment_b"]) == (1, 3)
    )
    assert seg13["overlap_s"] == 2.0
    assert seg13["ratio"] == 1.0  # 2s / min(10,2)


def test_sheet_helper_empty_entries_returns_none(tmp_path):
    from cutlens.repeats import make_repeats_sheet

    assert make_repeats_sheet(tmp_path / "none.jpg", []) is None
    assert not (tmp_path / "none.jpg").exists()
    assert make_repeats_sheet(tmp_path / "none2.jpg", [{"samples": []}]) is None
