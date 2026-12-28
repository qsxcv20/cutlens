"""本地重复扫描：全量逐帧帧对帧余弦对比全片（0 token），任意长度连续命中段 + 计算评分。

需求落地（不调用大模型、不自动删片段）：
- 全量逐帧对比：第 1 帧对全片每个合法后续帧、第 2 帧对全片每个合法后续帧……直到
  最后一帧（向量已 L2 归一化，点积=余弦）；不抽样、不设固定滑窗/窗口长度门槛、不把
  若干帧聚合成块向量或先算块均值。按 lag×位置分块矩阵乘只为向量化/省内存（不构造
  N×N 全矩阵；内存 O(N·D)+小块），对齐允许任意帧偏移；每个 lag 的全部合法帧对都
  参与比较（均匀时间轴可按 median 间隔对 min_gap 做 lag 下垫剪枝；非均匀时间轴
  逐帧对按 lag_s = t[s+lag]-t[s] ≥ min_gap 精确过滤）。
- 任意长度连续命中段：逐帧相似度 ≥ frame_threshold 记为命中，连续命中帧汇总成
  run；低于 frame_threshold 的帧即断裂，断裂不合并、不桥接。min_frames（默认 2，
  可设 1）只定义「连拍成段至少几帧」：默认排除单帧巧合（单帧/转场黑屏不单独报），
  min_frames=1 可查看全部含单帧的命中段。
- 计算评分与候选准入：对每个 frames ≥ min_frames 的 run 汇总 frames、hit_frames、
  hit_ratio、all_hit、mean_similarity、min_similarity、coverage（逐帧相似度 ≥
  threshold 高置信线的比例）、static（段内低动量）、起止时间/帧、lag_s，并计算
  累计匹配证据分 evidence_score = Σ(max(0, (sim - frame_threshold) /
  (1 - frame_threshold)))（对该 run 每一帧累加；见 EVIDENCE_FORMULA）。候选准入 =
  frames ≥ min_frames 且 mean_similarity ≥ threshold（保持高均值门槛）；按
  evidence_score / frames / confidence 降序排序、跨段重叠聚类去重（左右区间均
  重叠 ≥50% 视为同一处重复），max_candidates 截断并记录 truncated。
- 只把高置信候选交给大模型/人判断：候选带 exact（min ≥ 0.999）/near、static、
  needs_llm_review=true，绝不自动删。stats 报告 frames、lags（参与对比的 lag 数）、
  comparisons（帧对对比数）、runs_total（连续命中段总数，含短于 min_frames 的）、
  runs_considered（frames ≥ min_frames、进入均值/评分判定的段数）、candidates、
  clusters_merged、truncated、min_frames、elapsed_s。
- --plan 模式：按计划段顺序把各段 [start_t, end_t) 的索引帧拼成成片帧流（成片时间 =
  段前累计时长 + (源时间 - 段起点)），在成片帧流上跑同一检测；另做「同源区间重用」
  检查 source_overlaps（同一 video 的段间源区间重叠/相同，短于 min_frames 也能发现）。
  每个 plan 候选带 left_segment/right_segment（左右起始帧所在计划段号）、
  within_segment（左右都在同一计划段）与 cross_segment（至少跨一个计划段，
  与 within_segment 互斥且互补）；stats 另给 total_candidates、
  cross_segment_candidates、same_segment_candidates（已接纳的唯一候选计数；
  truncated=true 时不含被 max_candidates 截断的后续候选），
  --only-cross-segment 只输出 cross_segment=true 的候选且不占用同段候选的名额
  （source_overlaps 仍单独报告，truncated 只表示跨段候选是否超过 max_candidates）。
  单视频模式没有计划段：候选 within_segment=false、cross_segment=false、
  left_segment=null、right_segment=null；stats 的 total_candidates=候选数、
  cross_segment_candidates=0、same_segment_candidates=0。

声明：候选仅表示「画面向量相似」，不是语义判定，不代表是故意重复或该删；请把候选
（时间点或 --sheet 拼图）交大模型/人判断。
"""

from __future__ import annotations

import heapq
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cutlens.index import FrameIndex
from cutlens.workspace import Workspace

SCHEMA_VERSION = 1

DEFAULT_MIN_FRAMES = 2
DEFAULT_FRAME_THRESHOLD = 0.95
DEFAULT_THRESHOLD = 0.985
DEFAULT_MIN_GAP = 1.0
DEFAULT_MAX_CANDIDATES = 10
DEFAULT_STATIC_MOTION = 0.015
EXACT_MIN_SIMILARITY = 0.999
# plan 模式提示 --only-cross-segment 的同段候选数下限（≥2 视为「很多」）
SAME_SEGMENT_HINT_MIN = 2

EVIDENCE_FORMULA = (
    "evidence_score = sum(max(0, (frame_similarity - frame_threshold) / "
    "(1 - frame_threshold))) over the contiguous hit run frames"
)

# lag / 位置分块：控制内存（不构造 N×N）并让 BLAS 吃到大矩阵
LAG_BLOCK = 128
POS_BLOCK = 128
# 原始候选排序保留上限（防极端素材拖垮内存）；正常素材远小于它
RAW_KEEP_CAP = 20000

# --sheet 联系表：≤5 候选防大图；每个候选最多抽 3 帧左右成对并排
SHEET_MAX_CANDIDATES = 5
SHEET_SAMPLES_PER_CANDIDATE = 3
SHEET_CELL_W = 240
SHEET_CELL_H = 135
SHEET_LABEL_H = 18
SHEET_HEADER_H = 28
SHEET_GAP = 8
SHEET_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


class RepeatError(Exception):
    """repeats 通用失败（带结构化 code/message/hint）。"""

    code = "REPEATS_FAILED"

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class RepeatArgsError(RepeatError, ValueError):
    """参数/用法错误（CLI 转 REPEATS_ARGS，退出码 2）。"""

    code = "REPEATS_ARGS"


class RepeatNotIndexedError(RepeatError):
    """视频尚未 analyze/prep 入库（REPEATS_NOT_INDEXED）。"""

    code = "REPEATS_NOT_INDEXED"


class RepeatPlanError(RepeatError):
    """--plan 读取/解析/时间轴构建失败（REPEATS_PLAN）。"""

    code = "REPEATS_PLAN"


@dataclass(frozen=True)
class RepeatParams:
    min_frames: int = DEFAULT_MIN_FRAMES
    frame_threshold: float = DEFAULT_FRAME_THRESHOLD
    threshold: float = DEFAULT_THRESHOLD
    min_gap: float = DEFAULT_MIN_GAP
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    static_motion: float = DEFAULT_STATIC_MOTION

    def __post_init__(self) -> None:
        if isinstance(self.min_frames, bool) or not isinstance(
            self.min_frames, int
        ):
            raise RepeatArgsError(
                f"--min-frames/--window 需为 ≥1 的整数（收到 {self.min_frames!r}）",
                f"默认 {DEFAULT_MIN_FRAMES}：连续命中至少 {DEFAULT_MIN_FRAMES} 帧才成段"
                "（排除单帧巧合）；设 1 可查看含单帧的全部命中段",
            )
        if self.min_frames < 1:
            raise RepeatArgsError(
                f"--min-frames/--window 需为 ≥1 的整数（收到 {self.min_frames}）",
                f"默认 {DEFAULT_MIN_FRAMES}：连续命中至少 {DEFAULT_MIN_FRAMES} 帧才成段"
                "（排除单帧巧合）；设 1 可查看含单帧的全部命中段",
            )
        for name, val, binding in (
            (
                "--frame-threshold",
                self.frame_threshold,
                "逐帧命中线（连续帧段内每一帧余弦 ≥ 它才算命中）",
            ),
            (
                "--threshold",
                self.threshold,
                "命中段均值置信阈值（run 平均余弦 ≥ 它才列为候选）",
            ),
        ):
            try:
                fval = float(val)
            except (TypeError, ValueError):
                raise RepeatArgsError(
                    f"{name} 需为 (0,1] 之间的小数（收到 {val!r}）", binding
                ) from None
            if not math.isfinite(fval) or not 0.0 < fval <= 1.0:
                raise RepeatArgsError(
                    f"{name} 需在 (0, 1] 之间（收到 {val!r}）", binding
                )
        try:
            gap = float(self.min_gap)
        except (TypeError, ValueError):
            gap = math.nan
        if not math.isfinite(gap) or gap < 0.0:
            raise RepeatArgsError(
                f"--min-gap 需为 ≥0 的秒数（收到 {self.min_gap!r}）",
                "两重复帧对起始时间的间隔下限；默认 1.0 秒",
            )
        if isinstance(self.max_candidates, bool) or not isinstance(
            self.max_candidates, int
        ):
            raise RepeatArgsError(
                f"--max-candidates 需为 ≥1 的整数（收到 {self.max_candidates!r}）",
                f"默认 {DEFAULT_MAX_CANDIDATES}；--sheet 最多画 {SHEET_MAX_CANDIDATES} 个",
            )
        if self.max_candidates < 1:
            raise RepeatArgsError(
                f"--max-candidates 需为 ≥1 的整数（收到 {self.max_candidates}）",
                f"默认 {DEFAULT_MAX_CANDIDATES}；--sheet 最多画 {SHEET_MAX_CANDIDATES} 个",
            )
        try:
            motion = float(self.static_motion)
        except (TypeError, ValueError):
            motion = math.nan
        if not math.isfinite(motion) or motion < 0.0:
            raise RepeatArgsError(
                f"static_motion 需为 ≥0 的数值（收到 {self.static_motion!r}）",
                "段内平均动量 ≤ 它标 static（默认 0.015）",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_frames": int(self.min_frames),
            "frame_threshold": float(self.frame_threshold),
            "threshold": float(self.threshold),
            "min_gap": float(self.min_gap),
            "max_candidates": int(self.max_candidates),
            "static_motion_threshold": float(self.static_motion),
            "evidence_formula": EVIDENCE_FORMULA,
            "alignment": "any-frame-offset",
        }


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise RepeatError("帧向量需为二维矩阵 (帧数, 维度)")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def _true_run_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    """布尔数组里的连续 True 段（半开区间）。"""
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _overlap_ratio(a0: int, a1: int, b0: int, b1: int) -> float:
    inter = min(a1, b1) - max(a0, b0)
    if inter <= 0:
        return 0.0
    denom = min(a1 - a0, b1 - b0)
    return inter / denom if denom > 0 else 0.0


def _same_repeat(candidate: dict[str, Any], other: dict[str, Any]) -> bool:
    """两个候选是否指向同一处重复：左右两侧区间都大幅重叠（≥50%）。"""
    cl, cr = candidate["left_idx"], candidate["right_idx"]
    cf = candidate["frames"]
    ol, orr = other["left_idx"], other["right_idx"]
    of = other["frames"]
    return (
        _overlap_ratio(cl, cl + cf, ol, ol + of) >= 0.5
        and _overlap_ratio(cr, cr + cf, orr, orr + of) >= 0.5
    )


def _plan_candidate_segments(
    labels: np.ndarray, left_idx: int, right_idx: int, frames: int
) -> tuple[int, int, bool]:
    """返回 (left_segment, right_segment, cross_segment)：按左右起始帧段号与
    各自帧区间是否跨段判断；跨段 = 左右任一区间触及多个计划段或左右起始段不同。"""
    left_labels = labels[left_idx : left_idx + frames]
    right_labels = labels[right_idx : right_idx + frames]
    left_seg = int(left_labels[0])
    right_seg = int(right_labels[0])
    cross = bool(
        left_seg != right_seg
        or bool(np.any(left_labels != left_seg))
        or bool(np.any(right_labels != right_seg))
    )
    return left_seg, right_seg, cross


def _score_lag_block(
    V: np.ndarray, k0: int, kc: int
) -> np.ndarray:
    """算出 lag k0..k0+kc-1 的逐帧帧对帧余弦，返回 (kc, n) 矩阵。

    每帧独立与全片对比（非块均值）：S[t, i] = cos(V[i], V[i + k0 + t])，无效位置
    为 -2；按 lag×位置分块做 BLAS matmul 并只取对角带，仅为向量化/省内存
    O(POS_BLOCK·(POS_BLOCK+LAG_BLOCK) + kc·n)，不构造 N×N 全矩阵。
    """
    n = int(V.shape[0])
    out = np.full((kc, n), -2.0, dtype=np.float32)
    m = n - k0
    t_idx = np.arange(kc, dtype=np.int64)[None, :]
    for i0 in range(0, m, POS_BLOCK):
        i1 = min(m, i0 + POS_BLOCK)
        bi = i1 - i0
        y_start = i0 + k0
        y_end = min(n, i1 + k0 + kc - 1)
        if y_end <= y_start:
            continue
        G = V[i0:i1] @ V[y_start:y_end].T
        w = int(G.shape[1])
        r = np.arange(bi, dtype=np.int64)[:, None]
        idx = r + t_idx
        valid = idx < w
        safe = np.minimum(idx, w - 1)
        vals = np.where(valid, G[r, safe], np.float32(-2.0))
        out[:, i0:i1] = vals.T
    return out


def _sample_offsets(frames: int, limit: int) -> list[int]:
    if frames <= limit:
        return list(range(max(0, frames)))
    return [round(i * (frames - 1) / (limit - 1)) for i in range(limit)]


def detect_repeat_windows(
    vectors: np.ndarray,
    times: np.ndarray | list[float],
    *,
    params: RepeatParams | None = None,
    min_frames: int = DEFAULT_MIN_FRAMES,
    window: int | None = None,
    frame_threshold: float = DEFAULT_FRAME_THRESHOLD,
    threshold: float = DEFAULT_THRESHOLD,
    min_gap: float = DEFAULT_MIN_GAP,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    static_motion: float = DEFAULT_STATIC_MOTION,
    segment_labels: np.ndarray | list[int] | None = None,
    only_cross_segment: bool = False,
) -> dict[str, Any]:
    """在有序帧流上全量逐帧帧对帧对比全片，汇总任意长度连续命中段并按计算评分筛候选。

    每一帧与全片每个合法帧对逐帧独立算余弦（按 lag×位置分块只是向量化/省内存，
    不抽样、不设固定 window、不聚合成块向量）；逐帧余弦 ≥ frame_threshold 记为命中，
    连续命中帧汇总为任意长度 run，低于 frame_threshold 的帧即断裂、不合并；非均匀
    时间轴逐帧对按 t[s+lag]-t[s] ≥ min_gap 过滤（不合法帧同样断开 run）。
    min_frames（默认 2）只定义成段至少几帧：短于 min_frames 的 run 计入 runs_total
    但不列为候选（默认排除单帧巧合）；min_frames=1 可看全部含单帧命中段。window 是
    min_frames 的已弃用兼容别名。

    计算评分与准入：对每个 frames ≥ min_frames 的 run 汇总 frames/hit_frames/
    hit_ratio/all_hit/mean_similarity/min_similarity/coverage/static/起止/lag_s，
    并计算
      evidence_score = sum(max(0, (sim - frame_threshold) / (1 - frame_threshold)))
    对该 run 每一帧累加（frame_threshold==1 时退化为计数 sim≥1 的帧）；仅当
    mean_similarity ≥ threshold 才列为候选。候选按 evidence_score、frames、
    mean_similarity（confidence）、更小 lag/起点排序，跨段重叠聚类去重
    （左右区间均重叠 ≥50% 视为同一处重复），max_candidates 截断。返回
    {"candidates": [...], "stats": {...}}。传 params 时忽略单独参数。

    plan 模式可选传 segment_labels（逐帧计划段号，与帧向量等长）：候选附
    left_segment/right_segment/within_segment/cross_segment，stats 附
    total_candidates/cross_segment_candidates/same_segment_candidates；
    only_cross_segment=True 时只接纳 cross_segment 候选（同段候选只计数不占
    max_candidates 名额，truncated 只反映跨段候选是否被截断）。默认不传标签时
    行为与字段保持原样。
    """
    if only_cross_segment and segment_labels is None:
        raise RepeatArgsError(
            "--only-cross-segment 仅用于 --plan 模式：单视频没有计划段可判断跨段/同段",
            "按计划扫描：cutlens repeats --plan plan.json --only-cross-segment -w <ws>",
        )
    if params is None:
        if window is not None:
            min_frames = window
        p = RepeatParams(
            min_frames=min_frames,
            frame_threshold=frame_threshold,
            threshold=threshold,
            min_gap=min_gap,
            max_candidates=max_candidates,
            static_motion=static_motion,
        )
    else:
        p = params
    t_start = time.perf_counter()
    V = _normalize_rows(vectors)
    t_arr = np.asarray(times, dtype=np.float64).reshape(-1)
    n = int(V.shape[0])
    if t_arr.shape[0] != n:
        raise RepeatArgsError(
            f"帧时间数（{t_arr.shape[0]}）与向量帧数（{n}）不一致",
            "确保每个索引帧对应一行向量与一个时间戳",
        )
    seg_arr: np.ndarray | None = None
    if segment_labels is not None:
        seg_arr = np.asarray(segment_labels).reshape(-1)
        if seg_arr.shape[0] != n:
            raise RepeatArgsError(
                f"计划段标签数（{seg_arr.shape[0]}）与向量帧数（{n}）不一致",
                "计划段标签需与成片帧流逐帧对应（由 build_plan_stream 生成）",
            )
    base_stats: dict[str, Any] = {
        "frames": n,
        "lags": 0,
        "comparisons": 0,
        "runs_total": 0,
        "runs_considered": 0,
        "candidates": 0,
        "clusters_merged": 0,
        "truncated": False,
        "min_frames": int(p.min_frames),
        "elapsed_s": 0.0,
    }
    if seg_arr is not None:
        base_stats.update(
            {
                "total_candidates": 0,
                "cross_segment_candidates": 0,
                "same_segment_candidates": 0,
            }
        )
    if n < 2:
        base_stats["elapsed_s"] = round(time.perf_counter() - t_start, 4)
        return {"candidates": [], "stats": base_stats}

    diffs = np.diff(t_arr)
    pos = diffs[diffs > 1e-9]
    dt = float(np.median(pos)) if pos.size else 1.0
    # 仅时间轴均匀（所有帧间隔在容差内相同）时可用 median→帧 lag 对 min_gap 下垫剪枝；
    # 非均匀（--plan 混合不同 fps 入库段 / 时间缺口 / 重复时间戳）时令 min_lag=1，
    # 由逐帧对 lag_s >= min_gap 精确过滤，避免按中位间隔误丢合法短 lag。
    uniform_times = bool(
        diffs.size > 0
        and bool(np.all(diffs > 0))
        and bool(np.allclose(diffs, dt, rtol=1e-6, atol=1e-9))
    )
    if p.min_gap > 0 and uniform_times:
        min_lag = max(1, math.ceil(p.min_gap / dt - 1e-6))
    else:
        min_lag = 1
    max_lag = n - 1
    if p.min_gap > 0 and float(t_arr[-1] - t_arr[0]) + 1e-6 < p.min_gap:
        base_stats["elapsed_s"] = round(time.perf_counter() - t_start, 4)
        return {"candidates": [], "stats": base_stats}
    if min_lag > max_lag:
        base_stats["elapsed_s"] = round(time.perf_counter() - t_start, 4)
        return {"candidates": [], "stats": base_stats}

    # 相邻帧余弦（段内动量 → static 判定）
    adj = np.einsum("ij,ij->i", V[:-1], V[1:]).astype(np.float32)
    adj = np.clip(adj, -1.0, 1.0)

    heap: list[
        tuple[tuple[float, int, float, int, int], int, dict[str, Any]]
    ] = []
    serial = 0
    runs_total = 0
    runs_considered = 0
    ev_denom = 1.0 - p.frame_threshold
    use_gap_mask = p.min_gap > 0 and not uniform_times

    def _push_candidate(
        row: np.ndarray,
        lag: int,
        a: int,
        e: int,
    ) -> None:
        nonlocal serial, runs_considered
        frames = e - a
        if frames < p.min_frames:
            return
        runs_considered += 1
        sl = row[a:e]
        mean = float(sl.mean())
        if mean + 1e-12 < p.threshold:
            return
        lag_s = float(t_arr[a + lag] - t_arr[a])
        if lag_s + 1e-6 < p.min_gap:
            return
        min_s = float(sl.min())
        left_adj = adj[a : e - 1]
        right_adj = adj[a + lag : e + lag - 1]
        motion_l = float((1.0 - left_adj).mean()) if left_adj.size else 0.0
        motion_r = float((1.0 - right_adj).mean()) if right_adj.size else 0.0
        motion = max(0.0, motion_l, motion_r)
        exact = min_s >= EXACT_MIN_SIMILARITY
        coverage = float((sl >= p.threshold).mean())
        if ev_denom > 1e-12:
            terms = np.maximum(
                0.0, (sl.astype(np.float64) - p.frame_threshold) / ev_denom
            )
            evidence = float(terms.sum())
        else:
            evidence = float(np.count_nonzero(sl >= 1.0 - 1e-12))
        evidence_r = round(evidence, 6)
        cand = {
            "left_idx": int(a),
            "right_idx": int(a + lag),
            "lag_frames": int(lag),
            "left_start_t": round(float(t_arr[a]), 3),
            "left_end_t": round(float(t_arr[e - 1]), 3),
            "right_start_t": round(float(t_arr[a + lag]), 3),
            "right_end_t": round(float(t_arr[e - 1 + lag]), 3),
            "lag_s": round(lag_s, 3),
            "frames": int(frames),
            "hit_frames": int(frames),
            "hit_ratio": 1.0,
            "all_hit": True,
            "min_similarity": round(min_s, 6),
            "mean_similarity": round(mean, 6),
            "coverage": round(coverage, 4),
            "confidence": round(mean, 6),
            "evidence_score": evidence_r,
            "exact": bool(exact),
            "kind": "exact" if exact else "near",
            "static": bool(motion <= p.static_motion),
            "needs_llm_review": True,
        }
        if seg_arr is not None:
            left_seg, right_seg, cross = _plan_candidate_segments(
                seg_arr, a, a + lag, frames
            )
            cand["left_segment"] = left_seg
            cand["right_segment"] = right_seg
            cand["within_segment"] = not cross
            cand["cross_segment"] = cross
        rank = (evidence, int(frames), mean, -int(lag), -int(a))
        item = (rank, serial, cand)
        serial += 1
        if len(heap) < RAW_KEEP_CAP:
            heapq.heappush(heap, item)
        elif rank > heap[0][0]:
            heapq.heapreplace(heap, item)

    lag_blocks = range(min_lag, max_lag + 1, LAG_BLOCK)
    for k0 in lag_blocks:
        kc = min(LAG_BLOCK, max_lag - k0 + 1)
        S = _score_lag_block(V, k0, kc)
        for rel in range(kc):
            lag = k0 + rel
            n_valid = n - lag
            if n_valid <= 0:
                continue
            row = np.clip(S[rel, :n_valid], -1.0, 1.0)
            hit = row >= p.frame_threshold
            if use_gap_mask:
                # 非均匀时间轴逐帧对做秒级 min_gap 资格过滤；不合法帧断开 run
                lag_s_arr = t_arr[lag : lag + n_valid] - t_arr[:n_valid]
                hit &= lag_s_arr + 1e-6 >= p.min_gap
            if not bool(hit.any()):
                continue
            for a, e in _true_run_spans(hit):
                runs_total += 1
                _push_candidate(row, lag, a, e)

    raw_sorted = sorted(heap, key=lambda it: (it[0], it[1]), reverse=True)
    accepted: list[dict[str, Any]] = []
    reps: list[dict[str, Any]] = []
    clusters_merged = 0
    truncated = False
    total_candidates = 0
    cross_candidates = 0
    same_candidates = 0
    filter_cross = bool(only_cross_segment and seg_arr is not None)
    for _, _, cand in raw_sorted:
        cross = bool(cand.get("cross_segment", False))
        if filter_cross and not cross:
            # 同段候选只计入统计与聚类去重，不占 max_candidates 名额
            if any(_same_repeat(cand, kept) for kept in reps):
                clusters_merged += 1
                continue
            reps.append(cand)
            total_candidates += 1
            same_candidates += 1
            continue
        if len(accepted) >= p.max_candidates:
            truncated = True
            break
        if any(_same_repeat(cand, kept) for kept in reps):
            clusters_merged += 1
            continue
        reps.append(cand)
        accepted.append(cand)
        if seg_arr is not None:
            total_candidates += 1
            if cross:
                cross_candidates += 1
            else:
                same_candidates += 1

    lag_count = max_lag - min_lag + 1
    comparisons = lag_count * (2 * n - min_lag - max_lag) // 2
    stats: dict[str, Any] = {
        "frames": n,
        "lags": lag_count,
        "comparisons": int(comparisons),
        "runs_total": int(runs_total),
        "runs_considered": int(runs_considered),
        "candidates": len(accepted),
        "clusters_merged": int(clusters_merged),
        "truncated": bool(truncated),
        "min_frames": int(p.min_frames),
        "elapsed_s": round(time.perf_counter() - t_start, 4),
    }
    if seg_arr is not None:
        stats.update(
            {
                "total_candidates": int(total_candidates),
                "cross_segment_candidates": int(cross_candidates),
                "same_segment_candidates": int(same_candidates),
            }
        )
    return {"candidates": accepted, "stats": stats}


# ---------------------------------------------------------------------------
# 数据源与成片时间轴
# ---------------------------------------------------------------------------


def _not_indexed_error(ws: Workspace, spec: str, context: str = "") -> RepeatNotIndexedError:
    ws_hint = ws.root
    prefix = f"{context}" if context else ""
    hint = (
        f'先运行 cutlens analyze "{spec}" -w "{ws_hint}"（或 cutlens prep "<视频>" '
        f'-w "{ws_hint}"）把视频入库后再扫重复画面'
    )
    return RepeatNotIndexedError(
        f"{prefix}视频未入索引：{spec}（需已 analyze/prep）", hint
    )


def load_indexed_video(
    ws: Workspace, index: FrameIndex, spec: str
) -> tuple[str, list[Any], np.ndarray]:
    """按路径或 video_id 取已索引视频的帧与向量；未入库给 REPEATS_NOT_INDEXED。"""
    try:
        video_id = index.resolve_video(spec)
    except KeyError:
        raise _not_indexed_error(ws, spec) from None
    row = index.get_video(video_id)
    if row is None:
        raise _not_indexed_error(ws, spec)
    frames = index.frames(video_id)
    if not frames:
        raise _not_indexed_error(ws, spec)
    try:
        vectors = index.load_vectors(video_id)
    except FileNotFoundError:
        raise _not_indexed_error(ws, spec) from None
    if vectors.ndim != 2 or len(vectors) != len(frames):
        raise RepeatError(
            f"索引数据不一致：帧数 {len(frames)} 与向量数 "
            f"{len(vectors) if vectors.ndim == 2 else 0} 不符；请重新 cutlens analyze"
        )
    return video_id, frames, vectors


def find_source_overlaps(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同源段间源区间重用：同一 video 的段间区间重叠/相同，短于 min_frames 也能发现。"""
    overlaps: list[dict[str, Any]] = []
    for i in range(len(segments)):
        a = segments[i]
        for j in range(i + 1, len(segments)):
            b = segments[j]
            if a["video_id"] != b["video_id"]:
                continue
            a0, a1 = float(a["start_t"]), float(a["end_t"])
            b0, b1 = float(b["start_t"]), float(b["end_t"])
            ov0, ov1 = max(a0, b0), min(a1, b1)
            overlap_s = ov1 - ov0
            if overlap_s <= 1e-6:
                continue
            dur_a, dur_b = max(0.0, a1 - a0), max(0.0, b1 - b0)
            denom = min(dur_a, dur_b)
            ratio = overlap_s / denom if denom > 0 else 0.0
            identical = abs(a0 - b0) <= 1e-6 and abs(a1 - b1) <= 1e-6
            overlaps.append(
                {
                    "segment_a": int(a["segment"]),
                    "segment_b": int(b["segment"]),
                    "video_id": str(a["video_id"]),
                    "a_start_t": round(a0, 3),
                    "a_end_t": round(a1, 3),
                    "b_start_t": round(b0, 3),
                    "b_end_t": round(b1, 3),
                    "overlap_start_t": round(ov0, 3),
                    "overlap_end_t": round(ov1, 3),
                    "overlap_s": round(overlap_s, 3),
                    "ratio": round(min(1.0, max(0.0, ratio)), 4),
                    "identical": bool(identical),
                    "kind": "identical" if identical else "overlap",
                }
            )
    overlaps.sort(
        key=lambda o: (-o["overlap_s"], o["segment_a"], o["segment_b"])
    )
    return overlaps


def _load_plan_file(plan_path: Path) -> dict[str, Any]:
    from cutlens.render import PlanError, load_plan

    if not plan_path.is_file():
        raise RepeatPlanError(
            f"计划文件不存在：{plan_path}",
            "检查 --plan 路径；计划 JSON 需含 video（可省略，若每段都写）与 segments",
        )
    try:
        return load_plan(plan_path)
    except (PlanError, ValueError, OSError) as e:
        raise RepeatPlanError(
            f"计划无效：{e}",
            '计划 JSON 需含 {"segments":[{"start_t":0,"end_t":3,"video":"可选"}]}，'
            "end_t 必须大于 start_t",
        ) from e


def build_plan_stream(
    ws: Workspace, index: FrameIndex, plan: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """按 plan 段顺序拼成片帧流；返回 (vectors, film_times, meta, segments_info)。"""
    segs = plan.get("segments")
    if not isinstance(segs, list) or not segs:
        raise RepeatPlanError("计划缺少 segments（至少一条）")
    default_video = plan.get("video")
    cache: dict[str, tuple[str, list[Any], np.ndarray]] = {}
    film_vecs: list[np.ndarray] = []
    film_times: list[float] = []
    meta: list[dict[str, Any]] = []
    seg_info: list[dict[str, Any]] = []
    cursor = 0.0

    for seg_no, seg in enumerate(segs, start=1):
        raw_video = seg.get("video") if isinstance(seg, dict) else None
        spec = raw_video or default_video
        if not spec:
            raise RepeatPlanError(
                f"段 {seg_no} 缺少 video 且计划未给默认 video",
                "在计划顶层写 video，或在每段写 video（路径或 video_id）",
            )
        key = str(spec)
        if key not in cache:
            cache[key] = load_indexed_video(ws, index, key)
        video_id, frames, vectors = cache[key]
        start_t = float(seg["start_t"])
        end_t = float(seg["end_t"])
        seg_info.append(
            {
                "segment": seg_no,
                "video_id": video_id,
                "start_t": start_t,
                "end_t": end_t,
                "out_start_t": round(cursor, 3),
                "out_end_t": round(cursor + max(0.0, end_t - start_t), 3),
            }
        )
        eps = 1e-6
        for j, frame in enumerate(frames):
            if frame.t < start_t - eps or frame.t >= end_t - eps:
                continue
            out_t = cursor + (float(frame.t) - start_t)
            film_vecs.append(vectors[j])
            film_times.append(out_t)
            meta.append(
                {
                    "segment": seg_no,
                    "video_id": video_id,
                    "src_idx": int(frame.idx),
                    "src_t": float(frame.t),
                    "out_t": float(out_t),
                    "path": frame.path,
                }
            )
        cursor += end_t - start_t

    if not film_vecs:
        raise RepeatPlanError(
            "计划时间轴内没有任何已索引帧",
            "检查各段 [start_t,end_t) 是否覆盖已 analyze 的视频时间",
        )
    V = np.vstack(film_vecs).astype(np.float32, copy=False)
    return V, np.asarray(film_times, dtype=np.float64), meta, seg_info


# ---------------------------------------------------------------------------
# 格式化与联系表
# ---------------------------------------------------------------------------


def _format_single_candidate(index: int, c: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": int(index),
        "left_idx": c["left_idx"],
        "right_idx": c["right_idx"],
        "left_start_t": c["left_start_t"],
        "left_end_t": c["left_end_t"],
        "right_start_t": c["right_start_t"],
        "right_end_t": c["right_end_t"],
        "frames": c["frames"],
        "hit_frames": c["hit_frames"],
        "hit_ratio": c["hit_ratio"],
        "all_hit": c["all_hit"],
        "lag_frames": c["lag_frames"],
        "lag_s": c["lag_s"],
        "min_similarity": c["min_similarity"],
        "mean_similarity": c["mean_similarity"],
        "coverage": c["coverage"],
        "confidence": c["confidence"],
        "evidence_score": c["evidence_score"],
        "exact": c["exact"],
        "kind": c["kind"],
        "static": c["static"],
        "within_segment": False,
        "cross_segment": False,
        "left_segment": None,
        "right_segment": None,
        "needs_llm_review": True,
    }


def _plan_side(
    meta: list[dict[str, Any]], start_idx: int, frames: int
) -> dict[str, Any]:
    first = meta[start_idx]
    last = meta[start_idx + frames - 1]
    crosses = any(
        meta[k]["segment"] != first["segment"]
        or meta[k]["video_id"] != first["video_id"]
        for k in range(start_idx + 1, start_idx + frames)
    )
    return {
        "out_start_t": round(float(first["out_t"]), 3),
        "out_end_t": round(float(last["out_t"]), 3),
        "segment": int(first["segment"]),
        "video_id": str(first["video_id"]),
        "src_start_t": round(float(first["src_t"]), 3),
        "src_end_t": round(float(last["src_t"]), 3),
        "crosses_segments": bool(crosses),
    }


def _format_plan_candidate(
    index: int, c: dict[str, Any], meta: list[dict[str, Any]]
) -> dict[str, Any]:
    left = _plan_side(meta, c["left_idx"], c["frames"])
    right = _plan_side(meta, c["right_idx"], c["frames"])
    left_segment = int(c.get("left_segment", left["segment"]))
    right_segment = int(c.get("right_segment", right["segment"]))
    cross_segment = bool(
        c.get(
            "cross_segment",
            left["crosses_segments"]
            or right["crosses_segments"]
            or left_segment != right_segment,
        )
    )
    return {
        "index": int(index),
        "out_start_t": left["out_start_t"],
        "out_end_t": left["out_end_t"],
        "segment": left["segment"],
        "left_segment": left_segment,
        "right_segment": right_segment,
        "within_segment": not cross_segment,
        "cross_segment": cross_segment,
        "video_id": left["video_id"],
        "src_start_t": left["src_start_t"],
        "src_end_t": left["src_end_t"],
        "left": left,
        "right": right,
        "frames": c["frames"],
        "hit_frames": c["hit_frames"],
        "hit_ratio": c["hit_ratio"],
        "all_hit": c["all_hit"],
        "lag_frames": c["lag_frames"],
        "lag_s": c["lag_s"],
        "min_similarity": c["min_similarity"],
        "mean_similarity": c["mean_similarity"],
        "coverage": c["coverage"],
        "confidence": c["confidence"],
        "evidence_score": c["evidence_score"],
        "exact": c["exact"],
        "kind": c["kind"],
        "static": c["static"],
        "needs_llm_review": True,
    }


def _repeat_hint(
    mode: str,
    candidates: list[dict[str, Any]],
    overlaps: list[dict[str, Any]],
    *,
    sheet_made: bool,
    stats: dict[str, Any] | None = None,
    only_cross_segment: bool = False,
) -> str:
    base = (
        "本地全量逐帧帧对帧向量扫描（0 token：每一帧与全片每个合法帧对独立算余弦，"
        "按 lag×位置分块仅向量化省内存，不抽样、不设固定 window 门槛）；逐帧 ≥ "
        "--frame-threshold 视为命中，任意长度连续命中帧段各自成 run，断裂不合并；"
        "默认 --min-frames 2 排除单帧巧合（单帧/转场黑屏不单独报），段帧数 ≥ "
        "--min-frames 且均值 ≥ --threshold 才列为候选，按 evidence_score"
        "（Σ(max(0,(sim-frame-threshold)/(1-frame-threshold)))）、帧数、均值排序并"
        "聚类去重；候选仅代表画面向量相似，非语义判定，最终由大模型或人判断是否"
        "故意重复，本命令不自动删任何片段。"
    )
    st = stats or {}
    same_n = int(st.get("same_segment_candidates", 0))
    cross_n = int(st.get("cross_segment_candidates", 0))
    total_n = int(st.get("total_candidates", same_n + cross_n or len(candidates)))
    filtered_empty = bool(
        mode == "plan"
        and not candidates
        and ((only_cross_segment and same_n > 0) or total_n > len(candidates))
    )
    if candidates:
        if sheet_made:
            extra = "候选拼图已生成（≤5 候选），先读图再决定是否重剪。"
        else:
            extra = "下一步可加 --sheet 生成紧凑候选拼图（≤5 候选）再读图判断。"
    elif filtered_empty:
        if only_cross_segment:
            extra = (
                f"没有符合条件的跨段候选；同段候选 {same_n} 个已过滤"
                f"（total={total_n}，去掉 --only-cross-segment 可查看）；"
                "source_overlaps 仍单独列出。"
            )
        else:
            extra = (
                f"没有符合过滤条件的候选（已过滤 {total_n - len(candidates)} 个）。"
            )
    else:
        extra = (
            "未发现满足条件的重复候选；可放宽 --threshold/--frame-threshold "
            "或设 --min-frames 1 查看含单帧的更短命中段。"
        )
    if mode == "plan":
        if only_cross_segment and not filtered_empty:
            extra += (
                f" 已按 --only-cross-segment 仅保留跨段候选 {cross_n} 个"
                f"（total={total_n}，过滤同段候选 {same_n} 个）；"
                "source_overlaps 仍单独列出。"
            )
        elif not filtered_empty and same_n >= SAME_SEGMENT_HINT_MIN:
            extra += (
                f" 共 {total_n} 个候选中 {same_n} 个为同段重复"
                "（within_segment=true，左右落在同一计划段）；"
                "如只关心跨段重用可加 --only-cross-segment 过滤"
                "（source_overlaps 仍单独列出）。"
            )
        if overlaps:
            extra += f" 另发现 {len(overlaps)} 处同源区间重用（source_overlaps）。"
    return base + extra


def _make_single_sheet_entries(
    candidates: list[dict[str, Any]], frames: list[Any]
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for pos, c in enumerate(candidates, start=1):
        samples = []
        for r in _sample_offsets(c["frames"], SHEET_SAMPLES_PER_CANDIDATE):
            li = c["left_idx"] + r
            ri = c["right_idx"] + r
            samples.append(
                {
                    "left_path": frames[li].path,
                    "right_path": frames[ri].path,
                    "left_label": f"t={frames[li].t:.2f}s",
                    "right_label": f"t={frames[ri].t:.2f}s",
                }
            )
        entries.append(
            {
                "index": int(c.get("index", pos)),
                "confidence": c["confidence"],
                "kind": c["kind"],
                "static": c["static"],
                "frames": c["frames"],
                "lag_s": c["lag_s"],
                "note": "",
                "samples": samples,
            }
        )
    return entries


def _make_plan_sheet_entries(
    candidates: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    formatted: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for pos, (c, fmt) in enumerate(
        zip(candidates, formatted, strict=True), start=1
    ):
        samples = []
        for r in _sample_offsets(c["frames"], SHEET_SAMPLES_PER_CANDIDATE):
            lm = meta[c["left_idx"] + r]
            rm = meta[c["right_idx"] + r]
            samples.append(
                {
                    "left_path": lm["path"],
                    "right_path": rm["path"],
                    "left_label": f"out={lm['out_t']:.2f}s seg{lm['segment']}",
                    "right_label": f"out={rm['out_t']:.2f}s seg{rm['segment']}",
                }
            )
        entries.append(
            {
                "index": pos,
                "confidence": c["confidence"],
                "kind": c["kind"],
                "static": c["static"],
                "frames": c["frames"],
                "lag_s": c["lag_s"],
                "note": f"seg{fmt['segment']}->seg{fmt['right']['segment']}",
                "samples": samples,
            }
        )
    return entries


def _load_sheet_font(size: int) -> Any:
    for cand in SHEET_FONT_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                continue
    return ImageFont.load_default()


def make_repeats_sheet(
    out_path: Path, entries: list[dict[str, Any]]
) -> Path | None:
    """合成紧凑候选联系表：每候选最多 SHEET_SAMPLES_PER_CANDIDATE 对帧并排。

    entries 为空或全无样本时不写图返回 None；最多画 SHEET_MAX_CANDIDATES 个候选。
    """
    usable = [e for e in entries if e.get("samples")][:SHEET_MAX_CANDIDATES]
    if not usable:
        return None
    font = _load_sheet_font(13)
    header_font = _load_sheet_font(15)
    cell_w, cell_h, label_h = SHEET_CELL_W, SHEET_CELL_H, SHEET_LABEL_H
    gap, header_h = SHEET_GAP, SHEET_HEADER_H
    width = 2 * cell_w + 3 * gap
    total_h = gap
    for e in usable:
        rows = min(len(e["samples"]), SHEET_SAMPLES_PER_CANDIDATE)
        total_h += header_h + rows * (cell_h + label_h) + gap
    canvas = Image.new("RGB", (width, total_h), (12, 13, 17))
    draw = ImageDraw.Draw(canvas)
    y = gap
    for e in usable:
        static_txt = "yes" if e.get("static") else "no"
        note = f" {e['note']}" if e.get("note") else ""
        header = (
            f"#{e['index']} conf={e['confidence']:.6f} kind={e['kind']} "
            f"frames={e['frames']} lag={e['lag_s']:.2f}s static={static_txt}{note}"
        )
        draw.text((gap, y + 5), header, fill=(255, 220, 120), font=header_font)
        y += header_h
        for sample in e["samples"][:SHEET_SAMPLES_PER_CANDIDATE]:
            for side, x in (("left", gap), ("right", cell_w + 2 * gap)):
                raw_path = sample[f"{side}_path"]
                label = str(sample.get(f"{side}_label", ""))
                draw.rectangle(
                    [x, y, x + cell_w - 1, y + cell_h - 1], fill=(22, 24, 30)
                )
                try:
                    with Image.open(Path(raw_path)) as im:
                        im = im.convert("RGB")
                        scale = min(cell_w / im.width, cell_h / im.height)
                        nw = max(1, int(im.width * scale))
                        nh = max(1, int(im.height * scale))
                        thumb = im.resize((nw, nh), Image.Resampling.BILINEAR)
                        canvas.paste(
                            thumb,
                            (x + (cell_w - nw) // 2, y + (cell_h - nh) // 2),
                        )
                except Exception:  # noqa: BLE001 - 缺图/坏图用占位格继续拼表
                    draw.text(
                        (x + 8, y + cell_h // 2 - 8),
                        "frame missing",
                        fill=(220, 100, 100),
                        font=font,
                    )
                draw.text(
                    (x + 4, y + cell_h + 1),
                    label[:36],
                    fill=(235, 235, 235),
                    font=font,
                )
            y += cell_h + label_h
        y += gap
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=85)
    return out_path


def _sheet_tag(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return cleaned[:40] or "plan"


def scan_single(
    ws: Workspace,
    video_spec: str,
    params: RepeatParams,
    *,
    sheet: bool = False,
) -> dict[str, Any]:
    """单视频模式：在已索引帧流上全量逐帧扫重复候选，返回 CLI JSON payload。"""
    index = FrameIndex(ws)
    video_id, frames, vectors = load_indexed_video(ws, index, video_spec)
    row = index.get_video(video_id) or {}
    times = np.asarray([float(f.t) for f in frames], dtype=np.float64)
    res = detect_repeat_windows(vectors, times, params=params)
    candidates = [
        _format_single_candidate(i + 1, c)
        for i, c in enumerate(res["candidates"])
    ]
    sheet_path: Path | None = None
    if sheet and res["candidates"]:
        entries = _make_single_sheet_entries(res["candidates"], frames)
        sheet_path = make_repeats_sheet(
            ws.root / "sheets" / f"repeats_{_sheet_tag(video_id)}.jpg", entries
        )
    stats = dict(res["stats"])
    # 单视频没有计划段：候选 within_segment/cross_segment 恒 false、段号 null，
    # 计数保持一致（total=候选数，跨段/同段均为 0）。
    stats.update(
        {
            "total_candidates": len(candidates),
            "cross_segment_candidates": 0,
            "same_segment_candidates": 0,
        }
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "ok": True,
        "mode": "video",
        "video_id": video_id,
        "name": str(row.get("name") or ""),
        "duration": round(float(row.get("duration") or 0.0), 3),
        "params": params.to_dict(),
        "candidates": candidates,
        "source_overlaps": [],
        "stats": stats,
        "sheet_path": str(sheet_path.resolve()) if sheet_path else None,
        "hint": _repeat_hint(
            "video", candidates, [], sheet_made=sheet_path is not None, stats=stats
        ),
    }
    return payload


def scan_plan(
    ws: Workspace,
    plan_path: Path,
    params: RepeatParams,
    *,
    sheet: bool = False,
    only_cross_segment: bool = False,
) -> dict[str, Any]:
    """--plan 模式：成片帧流重复画面 + 同源区间重用。

    only_cross_segment=True 时只报告跨段候选（cross_segment=true），同段候选只计入
    stats 的 total_candidates/same_segment_candidates 而不占 max_candidates 名额；
    source_overlaps 仍单独报告。
    """
    plan = _load_plan_file(plan_path)
    index = FrameIndex(ws)
    vectors, film_times, meta, seg_info = build_plan_stream(ws, index, plan)
    segment_labels = np.asarray(
        [int(m["segment"]) for m in meta], dtype=np.int32
    )
    res = detect_repeat_windows(
        vectors,
        film_times,
        params=params,
        segment_labels=segment_labels,
        only_cross_segment=only_cross_segment,
    )
    internal = res["candidates"]
    candidates = [
        _format_plan_candidate(i + 1, c, meta)
        for i, c in enumerate(internal)
    ]
    overlaps = find_source_overlaps(seg_info)
    sheet_path: Path | None = None
    if sheet and internal:
        entries = _make_plan_sheet_entries(internal, meta, candidates)
        sheet_path = make_repeats_sheet(
            ws.root
            / "sheets"
            / f"repeats_plan_{_sheet_tag(plan_path.stem)}.jpg",
            entries,
        )
    stats = res["stats"]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "ok": True,
        "mode": "plan",
        "plan": str(plan_path.resolve()),
        "segment_count": len(seg_info),
        "params": params.to_dict(),
        "candidates": candidates,
        "source_overlaps": overlaps,
        "stats": stats,
        "sheet_path": str(sheet_path.resolve()) if sheet_path else None,
        "hint": _repeat_hint(
            "plan",
            candidates,
            overlaps,
            sheet_made=sheet_path is not None,
            stats=stats,
            only_cross_segment=only_cross_segment,
        ),
    }
    return payload


def format_repeats_text(payload: dict[str, Any]) -> str:
    """CLI 文本输出：紧凑摘要 + 候选时间/评分/是否 exact/static + 提示。"""
    stats = payload["stats"]
    candidates = payload.get("candidates") or []
    mode = payload.get("mode", "video")
    def _stats_summary() -> str:
        return (
            f"帧 {stats['frames']} · 帧对对比 {stats['comparisons']}"
            f"（lags {stats['lags']}）· 命中段 {stats['runs_total']} · "
            f"参与判定 {stats['runs_considered']}（min_frames={stats['min_frames']}）"
        ) + (
            f" · 聚类合并 {stats['clusters_merged']}"
            f"{' · 已截断' if stats['truncated'] else ''}"
        )

    count_note = ""
    if "total_candidates" in stats:
        count_note = (
            f"（总 {stats['total_candidates']} · 跨段 "
            f"{stats.get('cross_segment_candidates', 0)} · 同段 "
            f"{stats.get('same_segment_candidates', 0)}）"
        )
    if mode == "plan":
        head = (
            f"重复扫描（计划 {payload.get('plan', '')} · "
            f"{payload.get('segment_count', 0)} 段）：{_stats_summary()} · "
            f"候选 {len(candidates)}{count_note} · 用时 {stats['elapsed_s']}s"
        )
    else:
        head = (
            f"重复扫描（视频 {payload.get('video_id', '')}）：{_stats_summary()} · "
            f"候选 {len(candidates)} · 用时 {stats['elapsed_s']}s"
        )
    lines = [head]
    if not candidates:
        if mode == "plan" and int(stats.get("total_candidates", 0)) > 0:
            same_n = int(stats.get("same_segment_candidates", 0))
            lines.append(
                f"没有符合过滤条件的候选（同段候选 {same_n} 个已过滤；"
                "去掉 --only-cross-segment 可查看）。"
            )
        else:
            lines.append(
                "未发现满足条件的重复候选（本地逐帧预筛；相似度非语义判定）。"
            )
    for c in candidates:
        flags = (
            f"kind={c['kind']} all_hit={'是' if c.get('all_hit') else '否'} "
            f"coverage={c['coverage']:.2f} static={'是' if c['static'] else '否'}"
            f"{'（静景，需人/大模型确认）' if c['static'] else ''}"
        )
        if mode == "plan":
            left, right = c["left"], c["right"]
            seg_txt = (
                "cross_segment=是（跨段）"
                if c.get("cross_segment")
                else "within_segment=是（同段）"
            )
            lines.append(
                f"  #{c['index']}  conf={c['confidence']:.6f}  "
                f"evidence={c['evidence_score']:.4f}  {flags}  "
                f"frames={c['frames']}  lag={c['lag_s']:.2f}s  {seg_txt}  "
                f"成片 {left['out_start_t']:.2f}–{left['out_end_t']:.2f}s ↔ "
                f"{right['out_start_t']:.2f}–{right['out_end_t']:.2f}s"
            )
            lines.append(
                f"      左：段{left['segment']} {left['video_id']} 源 "
                f"{left['src_start_t']:.2f}–{left['src_end_t']:.2f}s；"
                f"右：段{right['segment']} {right['video_id']} 源 "
                f"{right['src_start_t']:.2f}–{right['src_end_t']:.2f}s"
            )
        else:
            lines.append(
                f"  #{c['index']}  conf={c['confidence']:.6f}  "
                f"evidence={c['evidence_score']:.4f}  {flags}  "
                f"frames={c['frames']}  lag={c['lag_s']:.2f}s  "
                f"[{c['left_start_t']:.2f}–{c['left_end_t']:.2f}s ↔ "
                f"{c['right_start_t']:.2f}–{c['right_end_t']:.2f}s]"
            )
    if mode == "plan":
        overlaps = payload.get("source_overlaps") or []
        if overlaps:
            lines.append(f"同源区间重用 {len(overlaps)} 处：")
            for o in overlaps:
                tag = "（同区间）" if o.get("identical") else ""
                lines.append(
                    f"  - 段{o['segment_a']} 与 段{o['segment_b']}（{o['video_id']}）"
                    f"重叠 {o['overlap_s']:.2f}s ratio={o['ratio']:.2f}{tag}"
                )
        else:
            lines.append("未发现同源区间重用（source_overlaps 空）。")
    if payload.get("sheet_path"):
        lines.append(f"候选拼图：{payload['sheet_path']}")
    lines.append(f"提示：{payload['hint']}")
    return "\n".join(lines)
