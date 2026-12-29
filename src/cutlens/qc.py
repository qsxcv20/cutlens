"""成片本地体检（QC）：低 token 紧凑 pass/fail，默认不生成图片。

检查项：
- 硬切尖峰（低分辨率灰度帧差，局部鲁棒阈值）
- 黑场/淡入淡出黑段（平均亮度阈值，区分头尾与中段）
- 响度摘要（RMS/峰值/crest/削波/静音占比；无音轨则 available=false）
- 期望时长与期望硬切时间（可来自 JSON EDL：数字数组 / {duration?,cuts?} / render cuts.json；
  cuts 对象数组取 actual_t，跳过 overlap/transition/black 等非硬切边界；
  EDL 含 parts 时自动识别非硬切 part 时间窗，窗口内/边界的尖峰不参与期望剪点核对，
  --only-hard-cuts 时 cuts.spikes/detected 也只保留真实硬切并排除黑场边界；
  render cuts.json 的 internal_cuts（保留段内的源片快切点）按内部剪点核对：
  命中计入 cuts.internal_matched 且绝不算 UNEXPECTED_CUT，未命中计入 cuts.internal_ignored 且不算错；
  EDL parts 含源映射且可解析源视频时，未匹配尖峰若按 parts 映射到源时间后源视频在该处
  确有可比帧跳变，则记为 cuts.check.source_internal（从 extra 移除、不判错）；缺 parts/
  工作区/源视频时保持旧行为，剩余 UNEXPECTED_CUT 附排查 hint）
- 新窗口兼容：plan.fade_in 片头淡入窗锚定在 black_head/片头黑 part 之后
  （窗内尖峰不报硬切）；plan.black_head / 片头 black part 内只按片头黑场处理，不报中段黑场
- 音频核对（--expected-edl 为含 parts 的 render cuts.json 时默认启用；--no-audio-check 关闭，
  --audio-lag-ms 默认 40ms）：逐段在可用区间切多个互不重叠稳定窗（尽量 ≥2 窗），成片音频
  vs 源音频（parts 源字段优先，旧 cuts 用 plan.segments/parts 帧时长反推）±0.35s 归一化
  互相关；源窗 RMS < -42 dBFS 记 source_silent 跳过、成片窗 RMS < -50 dBFS 记 render_silent；
  逐段取各窗 corr 中位数判定，< 0.45 报 mismatch（低相关窗若有非 replace BGM 再与 BGM 对应
  片段相关，BGM 相关高则记 bgm_dominant 跳过）；lag 取合格窗中位数，|lag| 超容差报滞后；
  黑场窗内缩后测 RMS，无音乐时明显有声报原声尾音（有 BGM 或 music.replace 时记录 RMS 并标
  skipped，不误报）；结果在 audio_check 块
- 可选异常帧联系表：只有显式 --sheet-out 且确有可定位异常时才生成
"""

from __future__ import annotations

import json
import math
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from cutlens.video import (
    FFmpegNotFoundError,
    VideoProbeError,
    probe_video,
    require_ffmpeg,
)

SCAN_W = 64
SCAN_H = 36
DEFAULT_CUT_MIN_DIFF = 0.08
DEFAULT_CUT_TOL = 0.10
DEFAULT_DURATION_TOL = 0.15
DEFAULT_BLACK_LUMA = 12.0
DEFAULT_BLACK_MIN_SEC = 0.20
DEFAULT_SILENCE_DBFS = -50.0
MAX_SHEET_CELLS = 16

DEFAULT_AUDIO_LAG_MS = 40.0
AUDIO_CHECK_SR = 16000
AUDIO_MAX_LAG_SEC = 0.35
AUDIO_STABLE_WINDOW_SEC = 0.4
AUDIO_WINDOW_MARGIN_SEC = 0.15
AUDIO_MIN_WINDOW_SEC = 0.12
AUDIO_MIN_PART_SEC = 0.12
AUDIO_MISMATCH_CORR = 0.45
AUDIO_BGM_DOMINANT_CORR = 0.5
AUDIO_BGM_MAX_LAG_SEC = 0.1
AUDIO_RENDER_SILENCE_DBFS = DEFAULT_SILENCE_DBFS
AUDIO_SOURCE_SILENCE_DBFS = -42.0
DEFAULT_BLACK_AUDIO_DBFS = -50.0
AUDIO_BLACK_MIN_AUDIBLE_FRACTION = 0.75
AUDIO_BLACK_FRAME_SEC = 0.05
BLACK_AUDIO_SHRINK_SEC = 0.08
SOURCE_JUMP_MIN_DIFF = 0.04
SOURCE_JUMP_MIN_RATIO = 0.5
SOURCE_JUMP_MIN_SEARCH_SEC = 0.10
SOURCE_JUMP_FILM_FRAMES = 2.0
SOURCE_JUMP_SOURCE_FRAMES = 1.0
_AUDIO_FORBIDDEN_WINDOW_TYPES = {
    "fade_in",
    "fade_out",
    "overlap",
    "transition",
    "black",
}


class QcError(RuntimeError):
    def __init__(self, code: str, message: str, hint: str = ""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict[str, str]:
        d = {"code": self.code, "message": self.message}
        if self.hint:
            d["hint"] = self.hint
        return d


def probe_gray_frame(video: Path, t: float) -> np.ndarray | None:
    """抽取 t 秒处单帧 → SCAN_W×SCAN_H 灰度（与全片 QC 同尺度）；探测失败返回 None。"""
    try:
        ffmpeg, _ = require_ffmpeg()
    except FFmpegNotFoundError:
        return None
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, t):.3f}",
            "-i",
            str(video),
            "-an",
            "-frames:v",
            "1",
            "-vf",
            f"scale={SCAN_W}:{SCAN_H}:flags=area,format=gray",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    frame_bytes = SCAN_W * SCAN_H
    if proc.returncode != 0 or len(proc.stdout) < frame_bytes:
        return None
    raw = np.frombuffer(proc.stdout[:frame_bytes], dtype=np.uint8)
    return raw.reshape(SCAN_H, SCAN_W)


def gray_frame_diff(a: np.ndarray, b: np.ndarray) -> float:
    """两帧低分辨率灰度的平均绝对差 / 255（与 detect_cut_spikes 的 diff 同一度量）。"""
    fa = a.astype(np.int16)
    fb = b.astype(np.int16)
    return float(np.abs(fa - fb).mean() / 255.0)


def _decode_gray_frames(video: Path) -> np.ndarray:
    ffmpeg, _ = require_ffmpeg()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-an",
        "-vf",
        f"scale={SCAN_W}:{SCAN_H}:flags=area,format=gray",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise QcError(
            "QC_DECODE_FAILED",
            f"ffmpeg 解码失败：{proc.stderr.decode('utf-8', 'ignore').strip()[:300]}",
            "确认文件是可用视频并已安装 ffmpeg",
        )
    frame_bytes = SCAN_W * SCAN_H
    n = len(proc.stdout) // frame_bytes
    if n <= 0:
        raise QcError("QC_DECODE_FAILED", "没有解码出任何视频帧", "确认视频流可播放")
    raw = np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8)
    return raw.reshape(n, SCAN_H, SCAN_W)


def _audio_stats(video: Path) -> dict[str, Any]:
    try:
        from cutlens.beats import SR, _load_pcm

        pcm = _load_pcm(str(video))
    except Exception:  # noqa: BLE001 - 无音轨/解码失败按无音频处理，不算 QC 失败
        return {"available": False}
    if pcm.size == 0:
        return {"available": False}
    x = pcm.astype(np.float64)
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    peak_db = 20.0 * math.log10(max(peak, 1e-12))
    clip_pct = float(np.mean(np.abs(x) >= 0.999) * 100.0)
    win = max(1, int(0.05 * SR))
    nwin = len(x) // win
    silence_pct = 0.0
    if nwin > 0:
        chunks = x[: nwin * win].reshape(nwin, win)
        win_rms = np.sqrt(np.mean(chunks * chunks, axis=1))
        win_db = 20.0 * np.log10(np.maximum(win_rms, 1e-12))
        silence_pct = float(np.mean(win_db < DEFAULT_SILENCE_DBFS) * 100.0)
    return {
        "available": True,
        "rms_dbfs": round(rms_db, 2),
        "peak_dbfs": round(peak_db, 2),
        "crest_db": round(peak_db - rms_db, 2),
        "clipped_pct": round(clip_pct, 3),
        "silence_pct": round(silence_pct, 1),
    }


def detect_cut_spikes(
    gray: np.ndarray,
    fps: float,
    *,
    min_diff: float = DEFAULT_CUT_MIN_DIFF,
) -> list[dict[str, float]]:
    """低分辨率灰度帧序列上的硬切尖峰（局部中位数基线 + 局部极大值）。"""
    if len(gray) < 2:
        return []
    f = gray.astype(np.int16)
    diff = np.abs(f[1:] - f[:-1]).mean(axis=(1, 2)) / 255.0
    k = 12
    padded = np.pad(diff, (k, k), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * k + 1)
    baseline = np.median(windows, axis=1)
    threshold = np.maximum(min_diff, 2.5 * baseline + 0.02)
    spikes: list[dict[str, float]] = []
    idxs = np.where(diff > threshold)[0]
    for i in idxs:
        left = float(diff[i - 1]) if i > 0 else -1.0
        right = float(diff[i + 1]) if i + 1 < len(diff) else -1.0
        if float(diff[i]) >= left and float(diff[i]) > right:
            spikes.append(
                {
                    "t": round((int(i) + 1) / fps, 3),
                    "diff": round(float(diff[i]), 3),
                }
            )
    return spikes


def detect_black_runs(
    gray: np.ndarray,
    fps: float,
    *,
    luma: float = DEFAULT_BLACK_LUMA,
    min_sec: float = DEFAULT_BLACK_MIN_SEC,
) -> list[dict[str, Any]]:
    n = len(gray)
    if n == 0:
        return []
    means = gray.reshape(n, -1).mean(axis=1)
    mask = means < luma
    runs: list[dict[str, Any]] = []
    i = 0
    while i < n:
        if not bool(mask[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and bool(mask[j + 1]):
            j += 1
        dur = (j - i + 1) / fps
        if dur + 1e-9 >= min_sec:
            runs.append(
                {
                    "start": round(i / fps, 3),
                    "end": round((j + 1) / fps, 3),
                    "duration": round(dur, 3),
                    "at_head": i == 0,
                    "at_tail": j == n - 1,
                }
            )
        i = j + 1
    return runs


def _check_expected_cuts(
    expected: list[float],
    spikes: list[dict[str, float]],
    tol: float,
    internal: list[float] | None = None,
) -> dict[str, Any]:
    exp = sorted(float(x) for x in expected)
    spike_times = [float(s["t"]) for s in spikes]
    used: set[int] = set()
    matched: list[dict[str, float]] = []
    missing: list[float] = []
    for et in exp:
        best_j: int | None = None
        best_d = tol + 1e-9
        for j, st in enumerate(spike_times):
            if j in used:
                continue
            d = abs(st - et)
            if d <= best_d:
                best_j, best_d = j, d
        if best_j is None:
            missing.append(round(et, 3))
        else:
            used.add(best_j)
            matched.append(
                {"expected": round(et, 3), "actual": spike_times[best_j], "delta_ms": round((spike_times[best_j] - et) * 1000, 1)}
            )
    internal_matched: list[dict[str, float]] = []
    internal_ignored: list[float] = []
    for it in sorted(float(x) for x in (internal or [])):
        best_j = None
        best_d = tol + 1e-9
        for j, st in enumerate(spike_times):
            if j in used:
                continue
            d = abs(st - it)
            if d <= best_d:
                best_j, best_d = j, d
        if best_j is None:
            internal_ignored.append(round(it, 3))
        else:
            used.add(best_j)
            internal_matched.append(
                {
                    "expected": round(it, 3),
                    "actual": spike_times[best_j],
                    "delta_ms": round((spike_times[best_j] - it) * 1000, 1),
                }
            )
    extra = [round(st, 3) for j, st in enumerate(spike_times) if j not in used]
    return {
        "matched": matched,
        "missing": missing,
        "extra": extra,
        "internal_matched": internal_matched,
        "internal_ignored": internal_ignored,
    }


def _internal_cut_times(values: list[Any] | None) -> list[float]:
    out: list[float] = []
    for item in values or []:
        raw = item.get("out_t") if isinstance(item, dict) else item
        if isinstance(raw, bool):
            continue
        try:
            t = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(t) and t >= 0:
            out.append(t)
    return sorted(out)


def _non_hard_spike_reason(
    t: float,
    windows: list[dict[str, Any]],
    black_runs: list[dict[str, Any]] | None,
    pad: float,
) -> str | None:
    """尖峰落在非硬切窗口（或黑场边界）内时返回原因，否则 None。"""
    for window in windows:
        start_raw = window.get("start", window.get("start_t"))
        end_raw = window.get("end", window.get("end_t"))
        try:
            start = float(start_raw)
            end = float(end_raw)
        except (TypeError, ValueError):
            continue
        wtype = str(window.get("type") or "non_hard_cut")
        if wtype == "fade_out":
            # fade_out 只在末段尾部生效：左边界严格开区间且不向左扩 pad，
            # 避免末段时长 <= fade_out 时把进入末段的真实硬切当作淡出尖峰过滤。
            if start + 1e-9 < t <= end + pad:
                return wtype
            continue
        if wtype == "fade_in":
            # fade_in 与 fade_out 对称（片头淡入）：左边界扩 pad；右边界严格开区间，
            # 避免首段极短时把淡入结束处的真实硬切当作淡入尖峰过滤。
            # ramp_end 为淡入末帧跃迁预留 ≤1 帧（已夹在首段终点内，不越过真实剪点）。
            upper = end
            ramp_raw = window.get("ramp_end")
            if ramp_raw is not None:
                try:
                    ramp_val = float(ramp_raw)
                except (TypeError, ValueError):
                    ramp_val = end
                if math.isfinite(ramp_val):
                    upper = max(end, ramp_val)
            if start - pad <= t < upper - 1e-9:
                return wtype
            continue
        if start - pad <= t <= end + pad:
            return wtype
    if black_runs:
        for run in black_runs:
            try:
                rs = float(run["start"])
                re_ = float(run["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if abs(t - rs) <= pad or abs(t - re_) <= pad:
                return "black_boundary"
    return None


def _audio_check_disabled(reason: str) -> dict[str, Any]:
    return {"enabled": False, "status": "skipped", "reason": reason}


def _workspace_video_path(
    workspace: Path | None, video_id: str | None
) -> Path | None:
    """只读解析源视频：路径直用 / -w 工作区 sqlite videos+assets / assets 桶文件。"""
    if not video_id:
        return None
    direct = Path(str(video_id))
    if direct.is_file():
        return direct
    if workspace is None:
        return None
    ws = Path(workspace)
    db = ws / "cutlens.sqlite"
    if db.is_file():
        try:
            uri = db.resolve().as_uri() + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
        except sqlite3.Error:
            conn = None
        if conn is not None:
            try:
                row = conn.execute(
                    "SELECT path FROM videos WHERE id = ?", (str(video_id),)
                ).fetchone()
                if row and row[0]:
                    cand = Path(str(row[0]))
                    if not cand.is_absolute():
                        cand = ws / cand
                    if cand.is_file():
                        return cand
                try:
                    arow = conn.execute(
                        "SELECT path, source FROM assets WHERE id = ?",
                        (str(video_id),),
                    ).fetchone()
                except sqlite3.Error:
                    arow = None
                if arow:
                    for raw in arow:
                        if not raw:
                            continue
                        cand = Path(str(raw))
                        if not cand.is_absolute():
                            cand = ws / cand
                        if cand.is_file():
                            return cand
            except sqlite3.Error:
                pass
            finally:
                conn.close()
    assets = ws / "assets"
    if assets.is_dir():
        direct = assets / str(video_id)
        if direct.is_file():
            return direct
        for ext in (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"):
            cand = assets / f"{video_id}{ext}"
            if cand.is_file():
                return cand
        try:
            matches = sorted(assets.glob(f"{video_id}.*"))
        except OSError:
            matches = []
        for cand in matches:
            if cand.is_file():
                return cand
    return None


def _source_probe_meta(
    workspace: Path | None, video_id: str
) -> tuple[Path, float] | None:
    """只读解析源视频路径与帧率；不可用返回 None（调用方回退旧行为）。"""
    path = _workspace_video_path(workspace, video_id)
    if path is None:
        return None
    fps = 25.0
    try:
        info = probe_video(path)
        if info.fps and info.fps > 0:
            fps = float(info.fps)
    except (FFmpegNotFoundError, VideoProbeError, OSError):
        pass
    return path, fps


def _decode_gray_window(
    video: Path, start: float, duration: float
) -> np.ndarray | None:
    """抽取 [start, start+duration) 的低分辨率灰度帧序列（与全片 QC 同尺度）。"""
    try:
        ffmpeg, _ = require_ffmpeg()
    except FFmpegNotFoundError:
        return None
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, start):.3f}",
            "-i",
            str(video),
            "-t",
            f"{max(0.02, duration):.3f}",
            "-an",
            "-vf",
            f"scale={SCAN_W}:{SCAN_H}:flags=area,format=gray",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    frame_bytes = SCAN_W * SCAN_H
    if proc.returncode != 0 or len(proc.stdout) < 2 * frame_bytes:
        return None
    n = len(proc.stdout) // frame_bytes
    raw = np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8)
    return raw.reshape(n, SCAN_H, SCAN_W)


def _source_jump_near(
    source: Path,
    source_t: float,
    *,
    source_fps: float,
    search_radius: float,
) -> float | None:
    """源视频在 source_t 附近的最大相邻帧差（±search_radius 内）；探测失败返回 None。"""
    if source_fps <= 0:
        source_fps = 25.0
    slack = 2.0 / source_fps
    start = max(0.0, source_t - search_radius - slack)
    end = source_t + search_radius + slack
    frames = _decode_gray_window(source, start, end - start)
    if frames is None or len(frames) < 2:
        return None
    first_idx = math.ceil(start * source_fps - 1e-6) if start > 0 else 0
    f = frames.astype(np.int16)
    diffs = np.abs(f[1:] - f[:-1]).mean(axis=(1, 2)) / 255.0
    best: float | None = None
    for k, d in enumerate(diffs):
        jump_t = (first_idx + k + 1) / source_fps
        if abs(jump_t - source_t) > search_radius + 1.0 / source_fps:
            continue
        if best is None or float(d) > best:
            best = float(d)
    return best


def _map_output_times_to_source(
    t: float, parts: list[Any], fps: float
) -> list[dict[str, Any]]:
    """按 EDL parts 把成片时间 t 映射到候选源时间（仅 part 内部，不含 part 边界）。"""
    out: list[dict[str, Any]] = []
    cursor = 0.0
    for idx, part in enumerate(parts):
        if not isinstance(part, dict):
            continue
        start = _finite_float(part.get("start"))
        end = _finite_float(part.get("end"))
        if start is None or end is None or end <= start:
            start = cursor
            end = cursor + _part_duration(part, fps)
        cursor = max(cursor, end)
        if end <= start:
            continue
        if not (start + 1e-3 <= t <= end - 1e-3):
            continue
        offset = t - start
        ptype = _part_type(part)
        if ptype in ("seg", "segment"):
            prefixes: tuple[str, ...] = ("",)
        elif ptype in ("overlap", "transition"):
            prefixes = ("a_", "b_")
        else:
            continue
        part_index = part.get("index")
        if part_index is None:
            part_index = idx
        for prefix in prefixes:
            fields = _part_source_fields(part, prefix)
            if fields is None:
                continue
            src_in = float(fields["src_in"])
            src_out = float(fields["src_out"])
            src_t = src_in + offset
            if src_t < src_in - 0.05 or src_t > src_out + 0.05:
                continue
            out.append(
                {
                    "part": part_index,
                    "video_id": str(fields["video_id"]),
                    "source_t": src_t,
                }
            )
    return out


def _classify_source_internal_spikes(
    extra_times: list[float],
    spikes: list[dict[str, float]],
    parts: list[Any] | None,
    workspace: Path | None,
    film_fps: float,
) -> tuple[list[float], list[dict[str, Any]]]:
    """把能在源视频对应时间找到可比帧跳变的未匹配尖峰归为 source_internal。

    返回 (剩余 extra 时间, source_internal 明细)。缺 parts/源映射/源视频/探测失败时
    原样保留在 extra（回退旧行为）。
    """
    if not extra_times or not parts:
        return list(extra_times), []
    if film_fps <= 0:
        film_fps = 25.0
    diffs_by_t: dict[float, float] = {}
    for spike in spikes:
        t_val = _finite_float(spike.get("t"))
        d_val = _finite_float(spike.get("diff"))
        if t_val is not None and d_val is not None:
            diffs_by_t[round(t_val, 3)] = d_val
    source_meta: dict[str, tuple[Path, float] | None] = {}
    remaining: list[float] = []
    internal: list[dict[str, Any]] = []
    for raw_t in extra_times:
        t = round(float(raw_t), 3)
        film_diff = diffs_by_t.get(t)
        entry: dict[str, Any] | None = None
        if film_diff is not None:
            for mapping in _map_output_times_to_source(t, parts, film_fps):
                video_id = mapping["video_id"]
                if video_id not in source_meta:
                    source_meta[video_id] = _source_probe_meta(workspace, video_id)
                meta = source_meta[video_id]
                if meta is None:
                    continue
                source_path, source_fps = meta
                source_t = float(mapping["source_t"])
                radius = max(
                    SOURCE_JUMP_MIN_SEARCH_SEC,
                    SOURCE_JUMP_FILM_FRAMES / film_fps
                    + SOURCE_JUMP_SOURCE_FRAMES / source_fps,
                )
                jump = _source_jump_near(
                    source_path,
                    source_t,
                    source_fps=source_fps,
                    search_radius=radius,
                )
                if jump is None:
                    continue
                if jump + 1e-9 < SOURCE_JUMP_MIN_DIFF:
                    continue
                if jump + 1e-9 < SOURCE_JUMP_MIN_RATIO * film_diff:
                    continue
                entry = {
                    "t": t,
                    "diff": round(film_diff, 3),
                    "part": mapping["part"],
                    "video_id": video_id,
                    "source_t": round(source_t, 3),
                    "source_diff": round(jump, 3),
                }
                break
        if entry is None:
            remaining.append(raw_t)
        else:
            internal.append(entry)
    internal.sort(key=lambda item: item["t"])
    return remaining, internal


def _load_audio_mono(path: Path, sr: int = AUDIO_CHECK_SR) -> np.ndarray | None:
    """ffmpeg 解码为单声道 16k 浮点 PCM（-1..1）；无音轨/失败返回 None。"""
    try:
        ffmpeg, _ = require_ffmpeg()
    except FFmpegNotFoundError:
        return None
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    n = len(proc.stdout) // 4
    if n <= 0:
        return None
    return np.frombuffer(proc.stdout[: n * 4], dtype=np.float32).astype(np.float64)


def _dbfs_rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -180.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    return 20.0 * math.log10(max(rms, 1e-9))


def _audible_fraction(
    samples: np.ndarray,
    sr: int,
    threshold_db: float,
    frame_sec: float = AUDIO_BLACK_FRAME_SEC,
) -> float:
    """内缩窗内 50ms 子帧 RMS 超过阈值的占比（持续有声，排除短促边沿渗入）。"""
    if samples.size == 0:
        return 0.0
    n = round(frame_sec * sr)
    if n <= 0 or samples.size < n:
        return 1.0 if _dbfs_rms(samples) > threshold_db else 0.0
    count = samples.size // n
    frames = samples[: count * n].reshape(count, n)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-9))
    return float(np.mean(db > threshold_db))


def _ncc_peak(
    rendered: np.ndarray,
    source: np.ndarray,
    *,
    expected_src_t: float,
    sr: int = AUDIO_CHECK_SR,
    max_lag_sec: float = AUDIO_MAX_LAG_SEC,
) -> tuple[float, float] | None:
    """归一化互相关：返回 (lag_ms, peak_corr)。

    lag_ms > 0 表示成片音频相对源音频滞后（成片 t 处内容来自源 t-lag）。
    """
    length = len(rendered)
    if length < 16 or source.size == 0:
        return None
    src_start = max(0.0, expected_src_t - max_lag_sec)
    i0 = round(src_start * sr)
    i1 = round((expected_src_t + length / sr + max_lag_sec) * sr)
    i1 = min(i1, len(source))
    if i1 - i0 < length + 2:
        return None
    s = source[i0:i1].copy()
    r = rendered - float(np.mean(rendered))
    rn = float(np.linalg.norm(r))
    if rn <= 1e-12:
        return None
    s -= float(np.mean(s))
    nfft = 1 << math.ceil(math.log2(len(s) + length - 1))
    conv = np.fft.irfft(
        np.fft.rfft(s, nfft) * np.fft.rfft(r[::-1], nfft), nfft
    )
    corr = conv[length - 1 : length - 1 + (len(s) - length + 1)]
    energy_cum = np.concatenate(([0.0], np.cumsum(s * s)))
    energy = np.sqrt(np.maximum(energy_cum[length:] - energy_cum[:-length], 1e-12))
    ncc = corr / (energy * rn + 1e-12)
    k_center = round((expected_src_t - src_start) * sr)
    max_shift = round(max_lag_sec * sr)
    lo = max(0, k_center - max_shift)
    hi = min(len(ncc) - 1, k_center + max_shift)
    if hi < lo:
        return None
    seg = ncc[lo : hi + 1]
    best_idx = np.argmax(seg)
    k = lo + best_idx
    lag_ms = (k_center - k) / float(sr) * 1000.0
    return lag_ms, float(ncc[k])


def _subtract_intervals(
    start: float, end: float, forbidden: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    chunks: list[tuple[float, float]] = [(start, end)]
    for fs, fe in forbidden:
        if fe <= fs:
            continue
        next_chunks: list[tuple[float, float]] = []
        for a, b in chunks:
            if fe <= a + 1e-9 or fs >= b - 1e-9:
                next_chunks.append((a, b))
                continue
            if fs > a + 1e-9:
                next_chunks.append((a, min(fs, b)))
            if fe < b - 1e-9:
                next_chunks.append((max(fe, a), b))
        chunks = next_chunks
    return [(a, b) for a, b in chunks if b - a > 1e-6]


def _audio_candidate_windows(
    start: float,
    end: float,
    forbidden: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """可用区间内切互不重叠的稳定窗（长度允许时尽量切出 ≥2 窗，便于逐段聚合判定）。"""
    out: list[tuple[float, float]] = []
    for a, b in _subtract_intervals(start, end, forbidden):
        length = b - a
        if length < AUDIO_MIN_PART_SEC:
            continue
        margin = min(AUDIO_WINDOW_MARGIN_SEC, max(0.0, length * 0.25))
        usable = length - 2.0 * margin
        if usable < AUDIO_MIN_WINDOW_SEC:
            margin = max(0.0, (length - AUDIO_MIN_WINDOW_SEC) / 2.0)
            usable = length - 2.0 * margin
        if usable < AUDIO_MIN_WINDOW_SEC - 1e-9:
            continue
        win = min(AUDIO_STABLE_WINDOW_SEC, usable)
        if win * 2.0 > usable + 1e-9 and usable / 2.0 >= AUDIO_MIN_WINDOW_SEC:
            win = usable / 2.0
        count = max(1, math.floor(usable / win + 1e-9))
        if count == 1:
            out.append((a + margin + (usable - win) / 2.0, win))
            continue
        step = (usable - win) / (count - 1)
        for k in range(count):
            out.append((a + margin + step * k, win))
    return out


def _check_black_audio(
    film_pcm: np.ndarray | None,
    *,
    sr: int,
    windows: list[dict[str, Any]],
    music_present: bool,
    music_replace: bool,
    range_start: float | None,
    range_end: float | None,
    audio_ok: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    threshold = DEFAULT_BLACK_AUDIO_DBFS
    issues: list[dict[str, Any]] = []
    if not windows:
        return (
            {
                "status": "skipped",
                "reason": "no_black_parts",
                "threshold_dbfs": threshold,
                "windows": [],
            },
            issues,
        )
    if not audio_ok or film_pcm is None:
        return (
            {
                "status": "skipped",
                "reason": "no_audio_track",
                "threshold_dbfs": threshold,
                "windows": [],
            },
            issues,
        )
    policy = (
        "music_replace"
        if music_replace
        else ("music_mixed" if music_present else "no_music")
    )
    entries: list[dict[str, Any]] = []
    pos_label = {"head": "片头黑场", "tail": "片尾黑场", "mid": "中段黑场"}
    for win in windows:
        start = float(win["start"])
        end = float(win["end"])
        pos = str(win.get("pos") or "mid")
        entry: dict[str, Any] = {
            "pos": pos,
            "start": round(start, 3),
            "end": round(end, 3),
        }
        if win.get("part") is not None:
            entry["part"] = win.get("part")
        if range_start is not None and range_end is not None and (
            end <= range_start or start >= range_end
        ):
            entry.update({"status": "skipped", "reason": "range"})
            entries.append(entry)
            continue
        a = start + BLACK_AUDIO_SHRINK_SEC
        b = end - BLACK_AUDIO_SHRINK_SEC
        if range_start is not None and range_end is not None:
            a = max(a, range_start)
            b = min(b, range_end)
        entry["inner"] = [round(a, 3), round(b, 3)]
        if b - a < 0.05:
            entry.update({"status": "skipped", "reason": "black_too_short"})
            entries.append(entry)
            continue
        i0 = max(0, round(a * sr))
        i1 = min(len(film_pcm), round(b * sr))
        seg = film_pcm[i0:i1]
        if seg.size == 0:
            entry.update({"status": "skipped", "reason": "black_too_short"})
            entries.append(entry)
            continue
        rms_db = _dbfs_rms(seg)
        audible = _audible_fraction(seg, sr, threshold)
        entry["rms_dbfs"] = round(rms_db, 1)
        entry["audible_pct"] = round(audible * 100.0, 1)
        if music_present:
            entry.update(
                {
                    "status": "skipped",
                    "reason": "music_replace" if music_replace else "music_mixed",
                }
            )
            entries.append(entry)
            continue
        if (
            rms_db > threshold
            and audible >= AUDIO_BLACK_MIN_AUDIBLE_FRACTION - 1e-9
        ):
            entry["status"] = "warn"
            label = pos_label.get(pos, "黑场")
            msg = (
                f"黑场区间仍有原声尾音：{label} {a:.2f}–{b:.2f}s "
                f"RMS {rms_db:.1f} dBFS（阈值 {threshold:g} dBFS）"
            )
            issues.append(
                {
                    "severity": "warn",
                    "code": "BLACK_AUDIO_TAIL",
                    "message": msg,
                    "data": {
                        "pos": pos,
                        "start": round(a, 3),
                        "end": round(b, 3),
                        "rms_dbfs": round(rms_db, 1),
                        "audible_pct": round(audible * 100.0, 1),
                        "threshold_dbfs": threshold,
                    },
                }
            )
        else:
            entry["status"] = "ok"
        entries.append(entry)
    if any(e.get("status") == "warn" for e in entries):
        status = "warn"
        reason = None
    elif any(e.get("status") == "ok" for e in entries):
        status = "pass"
        reason = None
    else:
        status = "skipped"
        reasons = sorted({str(e.get("reason")) for e in entries if e.get("reason")})
        reason = reasons[0] if len(reasons) == 1 else ("all_skipped" if reasons else "no_black_parts")
    block: dict[str, Any] = {
        "status": status,
        "threshold_dbfs": threshold,
        "audible_fraction_threshold": AUDIO_BLACK_MIN_AUDIBLE_FRACTION,
        "music_policy": policy,
        "windows": entries,
    }
    if reason is not None:
        block["reason"] = reason
    return block, issues


def _run_audio_check(
    video: Path,
    *,
    audio_available: bool,
    parts: list[dict[str, Any]],
    music: dict[str, Any] | None,
    workspace: Path | None,
    tolerance_ms: float,
    non_cut_windows: list[dict[str, Any]],
    range_start: float | None,
    range_end: float | None,
    black_windows: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    music_present = music is not None
    music_replace = bool(music and music.get("replace"))
    issues: list[dict[str, Any]] = []
    black_wins = black_windows
    if black_wins is None:
        black_wins = [
            {
                "part": p.get("index"),
                "pos": p.get("pos") or "mid",
                "start": float(p["start"]),
                "end": float(p["end"]),
            }
            for p in parts
            if p.get("type") == "black" and float(p["end"]) > float(p["start"])
        ]
    film_pcm: np.ndarray | None = None
    film_error = False
    if audio_available:
        film_pcm = _load_audio_mono(video)
        film_error = film_pcm is None
    if film_pcm is None:
        black_block, black_issues = _check_black_audio(
            None,
            sr=AUDIO_CHECK_SR,
            windows=black_wins,
            music_present=music_present,
            music_replace=music_replace,
            range_start=range_start,
            range_end=range_end,
            audio_ok=False,
        )
        issues.extend(black_issues)
        return (
            {
                "enabled": True,
                "status": "skipped",
                "reason": "audio_decode_failed" if film_error else "no_audio_track",
                "tolerance_ms": round(float(tolerance_ms), 1),
                "max_lag_ms": None,
                "mismatch_corr_threshold": AUDIO_MISMATCH_CORR,
                "silence_dbfs": AUDIO_RENDER_SILENCE_DBFS,
                "segments": [],
                "mismatches": [],
                "skipped": 0,
                "skipped_reasons": {},
                "black": black_block,
            },
            issues,
        )
    forbidden: list[tuple[float, float]] = []
    for win in non_cut_windows:
        if not isinstance(win, dict):
            continue
        wtype = str(win.get("type") or "").strip().lower()
        if wtype not in _AUDIO_FORBIDDEN_WINDOW_TYPES:
            continue
        ws_ = _finite_float(win.get("start", win.get("start_t")))
        we_ = _finite_float(win.get("end", win.get("end_t")))
        if ws_ is None or we_ is None or we_ <= ws_:
            continue
        forbidden.append((ws_, we_))
    video_parts = [
        p
        for p in parts
        if p.get("type") in ("seg", "segment", "overlap", "transition")
    ]
    segments: list[dict[str, Any]] = []
    skipped_reasons: dict[str, int] = {}
    source_cache: dict[str, np.ndarray | None] = {}
    bgm_cache: dict[str, Any] = {"loaded": False, "pcm": None, "start": 0.0}

    def bgm_corr_for(
        rendered: np.ndarray, t0: float
    ) -> float | None:
        """成片窗 vs 非 replace BGM 对应片段（music.start + 成片 t0）的相关峰值。"""
        if not music_present or music_replace or not isinstance(music, dict):
            return None
        if not bgm_cache["loaded"]:
            bgm_cache["loaded"] = True
            start_raw = _finite_float(music.get("start"))
            bgm_cache["start"] = max(0.0, start_raw) if start_raw is not None else 0.0
            raw_path = music.get("path")
            if raw_path:
                cand = Path(str(raw_path))
                if cand.is_file():
                    bgm_cache["pcm"] = _load_audio_mono(cand)
        bgm_pcm = bgm_cache["pcm"]
        if bgm_pcm is None or bgm_pcm.size == 0:
            return None
        peak = _ncc_peak(
            rendered,
            bgm_pcm,
            expected_src_t=float(bgm_cache["start"]) + t0,
            max_lag_sec=AUDIO_BGM_MAX_LAG_SEC,
        )
        if peak is None:
            return None
        return float(peak[1])

    def add_skipped(
        part: dict[str, Any],
        reason: str,
        **extra: Any,
    ) -> None:
        entry: dict[str, Any] = {
            "part": part.get("index"),
            "type": "seg" if part.get("type") == "segment" else part.get("type"),
            "start": round(float(part.get("start", 0.0)), 3),
            "end": round(float(part.get("end", 0.0)), 3),
            "status": "skipped",
            "reason": reason,
        }
        entry.update(extra)
        segments.append(entry)
        skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1

    for part in video_parts:
        ptype = "seg" if part.get("type") == "segment" else str(part.get("type"))
        part_start = float(part.get("start", 0.0))
        part_end = float(part.get("end", 0.0))
        if ptype in ("overlap", "transition"):
            add_skipped(part, f"{ptype}_crossfade")
            continue
        if music_replace:
            add_skipped(part, "music_replace")
            continue
        if part_end <= part_start:
            add_skipped(part, "part_too_short")
            continue
        if range_start is not None and range_end is not None and (
            part_end <= range_start or part_start >= range_end
        ):
            add_skipped(part, "range")
            continue
        video_id = part.get("video_id")
        src_in = _finite_float(part.get("src_in"))
        src_out = _finite_float(part.get("src_out"))
        if not video_id or src_in is None or src_out is None or src_out <= src_in:
            add_skipped(part, "no_source_mapping")
            continue
        src_path = _workspace_video_path(workspace, str(video_id))
        if src_path is None:
            add_skipped(part, "source_missing", video_id=str(video_id))
            continue
        cache_key = str(src_path)
        if cache_key not in source_cache:
            source_cache[cache_key] = _load_audio_mono(src_path)
        src_pcm = source_cache[cache_key]
        if src_pcm is None or src_pcm.size == 0:
            add_skipped(part, "source_unavailable", video_id=str(video_id))
            continue
        eff_start = part_start
        eff_end = part_end
        if range_start is not None and range_end is not None:
            eff_start = max(eff_start, range_start)
            eff_end = min(eff_end, range_end)
        if eff_end <= eff_start + 1e-6:
            add_skipped(part, "range")
            continue
        windows = _audio_candidate_windows(eff_start, eff_end, forbidden)
        if not windows:
            overlaps_forbidden = any(
                fs < eff_end - 1e-9 and fe > eff_start + 1e-9 for fs, fe in forbidden
            )
            add_skipped(
                part,
                "forbidden_window" if overlaps_forbidden else "part_too_short",
            )
            continue
        src_dur = len(src_pcm) / float(AUDIO_CHECK_SR)
        film_dur = len(film_pcm) / float(AUDIO_CHECK_SR)
        candidates: list[dict[str, Any]] = []
        loudest_silent: dict[str, Any] | None = None
        source_silent_seen = False
        bgm_dominant_seen = False
        bounds_seen = False
        for t0, win_sec in windows:
            length = round(win_sec * AUDIO_CHECK_SR)
            i0 = round(t0 * AUDIO_CHECK_SR)
            i1 = i0 + length
            if i0 < 0 or i1 > len(film_pcm) or i1 > int(film_dur * AUDIO_CHECK_SR) + 1:
                bounds_seen = True
                continue
            rendered = film_pcm[i0:i1]
            if rendered.size < 16:
                bounds_seen = True
                continue
            render_db = _dbfs_rms(rendered)
            expected_src_t = src_in + (t0 - part_start)
            if expected_src_t < -1e-6 or expected_src_t + win_sec > src_dur + 0.02:
                bounds_seen = True
                continue
            si0 = max(0, round(expected_src_t * AUDIO_CHECK_SR))
            si1 = min(len(src_pcm), si0 + length)
            src_win = src_pcm[si0:si1]
            if src_win.size < max(16, length // 2):
                bounds_seen = True
                continue
            source_db = _dbfs_rms(src_win)
            if source_db < AUDIO_SOURCE_SILENCE_DBFS:
                source_silent_seen = True
                continue
            if render_db < AUDIO_RENDER_SILENCE_DBFS:
                if loudest_silent is None or render_db > loudest_silent["render_rms_dbfs"]:
                    loudest_silent = {
                        "window": [round(t0, 3), round(t0 + win_sec, 3)],
                        "src_window": [
                            round(expected_src_t, 3),
                            round(expected_src_t + win_sec, 3),
                        ],
                        "render_rms_dbfs": round(render_db, 1),
                    }
                continue
            peak = _ncc_peak(
                rendered,
                src_pcm,
                expected_src_t=expected_src_t,
            )
            if peak is None:
                bounds_seen = True
                continue
            lag_ms, corr = peak
            if corr < AUDIO_MISMATCH_CORR:
                bgm_corr = bgm_corr_for(rendered, t0)
                if bgm_corr is not None and bgm_corr >= AUDIO_BGM_DOMINANT_CORR:
                    bgm_dominant_seen = True
                    continue
            candidates.append(
                {
                    "window": [round(t0, 3), round(t0 + win_sec, 3)],
                    "src_window": [
                        round(expected_src_t, 3),
                        round(expected_src_t + win_sec, 3),
                    ],
                    "lag_ms": float(lag_ms),
                    "corr": float(corr),
                    "render_rms_dbfs": round(render_db, 1),
                    "source_rms_dbfs": round(source_db, 1),
                }
            )
        if not candidates:
            if loudest_silent is not None:
                add_skipped(
                    part,
                    "render_silent",
                    video_id=str(video_id),
                    source_origin=str(part.get("source_origin") or ""),
                    **loudest_silent,
                )
            elif source_silent_seen:
                add_skipped(part, "source_silent", video_id=str(video_id))
            elif bgm_dominant_seen:
                add_skipped(part, "bgm_dominant", video_id=str(video_id))
            elif bounds_seen:
                add_skipped(part, "source_bounds", video_id=str(video_id))
            else:
                add_skipped(part, "part_too_short")
            continue
        corrs = [c["corr"] for c in candidates]
        corr = float(np.median(corrs))
        good = [c for c in candidates if c["corr"] >= AUDIO_MISMATCH_CORR]
        lag_ms = float(np.median([c["lag_ms"] for c in (good or candidates)]))
        best = max(candidates, key=lambda c: c["corr"])
        if corr < AUDIO_MISMATCH_CORR:
            status = "mismatch"
        elif abs(lag_ms) > tolerance_ms + 1e-6:
            status = "lag"
        else:
            status = "ok"
        entry = {
            "part": part.get("index"),
            "type": ptype,
            "start": round(part_start, 3),
            "end": round(part_end, 3),
            "window": best["window"],
            "video_id": str(video_id),
            "src_window": best["src_window"],
            "source_origin": str(part.get("source_origin") or ""),
            "lag_ms": round(lag_ms, 1),
            "corr": round(corr, 3),
            "corr_min": round(min(corrs), 3),
            "corr_max": round(max(corrs), 3),
            "windows_checked": len(candidates),
            "render_rms_dbfs": best["render_rms_dbfs"],
            "source_rms_dbfs": best["source_rms_dbfs"],
            "status": status,
        }
        segments.append(entry)

    measured = [s for s in segments if s.get("status") in ("ok", "lag", "mismatch")]
    lag_segments = [s for s in segments if s.get("status") == "lag"]
    mismatch_segments = [s for s in segments if s.get("status") == "mismatch"]
    skipped_count = sum(1 for s in segments if s.get("status") == "skipped")
    black_block, black_issues = _check_black_audio(
        film_pcm,
        sr=AUDIO_CHECK_SR,
        windows=black_wins,
        music_present=music_present,
        music_replace=music_replace,
        range_start=range_start,
        range_end=range_end,
        audio_ok=True,
    )
    issues.extend(black_issues)
    max_lag: float | None = None
    for seg in measured:
        if seg.get("status") == "mismatch":
            continue
        lag_val = abs(float(seg.get("lag_ms", 0.0)))
        if max_lag is None or lag_val > max_lag:
            max_lag = lag_val
    if lag_segments:
        worst = max(lag_segments, key=lambda s: abs(float(s["lag_ms"])))
        parts_txt = ",".join(str(s["part"]) for s in lag_segments)
        msg = (
            f"{len(lag_segments)} 段音频滞后超限（容差 ±{tolerance_ms:g}ms，"
            f"最大 {worst['lag_ms']:+.1f}ms，段索引 {parts_txt}）"
        )
        issues.append(
            {
                "severity": "error",
                "code": "AUDIO_LAG",
                "message": msg,
                "data": {
                    "tolerance_ms": round(float(tolerance_ms), 1),
                    "max_lag_ms": round(float(max_lag or 0.0), 1),
                    "parts": [s["part"] for s in lag_segments],
                    "lags_ms": [s["lag_ms"] for s in lag_segments],
                },
            }
        )
    if mismatch_segments:
        parts_txt = ",".join(str(s["part"]) for s in mismatch_segments)
        min_corr = min(float(s["corr"]) for s in mismatch_segments)
        msg = (
            f"{len(mismatch_segments)} 段成片声轨与源不符（峰值相关 < "
            f"{AUDIO_MISMATCH_CORR:g}，最小 {min_corr:.3f}，段索引 {parts_txt}）"
        )
        issues.append(
            {
                "severity": "error",
                "code": "AUDIO_MISMATCH",
                "message": msg,
                "data": {
                    "threshold": AUDIO_MISMATCH_CORR,
                    "parts": [s["part"] for s in mismatch_segments],
                    "corrs": [s["corr"] for s in mismatch_segments],
                },
            }
        )
    mismatches = [
        {
            "part": s["part"],
            "corr": s["corr"],
            "lag_ms": s["lag_ms"],
            "window": s["window"],
            "video_id": s.get("video_id"),
        }
        for s in mismatch_segments
    ]
    if lag_segments or mismatch_segments:
        status = "fail"
    elif black_block.get("status") == "warn":
        status = "warn"
    elif measured:
        status = "pass"
    else:
        status = "skipped"
    payload: dict[str, Any] = {
        "enabled": True,
        "status": status,
        "tolerance_ms": round(float(tolerance_ms), 1),
        "max_lag_ms": None if max_lag is None else round(float(max_lag), 1),
        "mismatch_corr_threshold": AUDIO_MISMATCH_CORR,
        "bgm_dominant_corr_threshold": AUDIO_BGM_DOMINANT_CORR,
        "source_silence_dbfs": AUDIO_SOURCE_SILENCE_DBFS,
        "silence_dbfs": AUDIO_RENDER_SILENCE_DBFS,
        "segments": segments,
        "mismatches": mismatches,
        "skipped": skipped_count,
        "skipped_reasons": skipped_reasons,
        "black": black_block,
    }
    if status == "skipped":
        structural = {"overlap_crossfade", "transition_crossfade"}
        meaningful = [r for r in skipped_reasons if r not in structural]
        if not segments:
            payload["reason"] = "no_video_parts"
        elif len(meaningful) == 1:
            payload["reason"] = meaningful[0]
        elif len(skipped_reasons) == 1:
            payload["reason"] = next(iter(skipped_reasons))
        else:
            payload["reason"] = "all_skipped"
    return payload, issues


def analyze_qc(
    video: Path,
    *,
    expected_duration: float | None = None,
    expected_cuts: list[float] | None = None,
    internal_cuts: list[Any] | None = None,
    non_cut_windows: list[dict[str, Any]] | None = None,
    only_hard_cuts: bool = False,
    range_t: tuple[float | None, float | None] | None = None,
    cut_tol: float = DEFAULT_CUT_TOL,
    duration_tol: float = DEFAULT_DURATION_TOL,
    black_luma: float = DEFAULT_BLACK_LUMA,
    black_min_sec: float = DEFAULT_BLACK_MIN_SEC,
    audio_parts: list[dict[str, Any]] | None = None,
    music: dict[str, Any] | None = None,
    audio_check: bool = True,
    audio_lag_ms: float = DEFAULT_AUDIO_LAG_MS,
    head_black: float = 0.0,
    black_windows: list[dict[str, Any]] | None = None,
    workspace: Path | None = None,
) -> dict[str, Any]:
    if not isinstance(audio_lag_ms, bool) and (
        not math.isfinite(float(audio_lag_ms)) or float(audio_lag_ms) < 0
    ):
        raise QcError(
            "QC_ARGS",
            "--audio-lag-ms 必须为非负有限数（毫秒）",
            "常用 40（默认）；0 表示零容差",
        )
    if not video.is_file():
        raise QcError("QC_INPUT_NOT_FOUND", f"视频不存在：{video}", "检查路径")
    try:
        info = probe_video(video)
    except FFmpegNotFoundError as e:
        raise QcError("QC_FFMPEG_MISSING", str(e), "安装 ffmpeg 并加入 PATH") from e
    except VideoProbeError as e:
        raise QcError("QC_PROBE_FAILED", str(e), "确认文件是可用视频") from e
    fps = float(info.fps) if info.fps and info.fps > 0 else 25.0
    gray = _decode_gray_frames(video)
    n = len(gray)
    duration = float(info.duration)
    all_spikes = detect_cut_spikes(gray, fps)
    all_black_runs = detect_black_runs(gray, fps, luma=black_luma, min_sec=black_min_sec)
    audio = _audio_stats(video)

    range_info: list[float] | None = None
    range_start, range_end = 0.0, duration
    if range_t is not None:
        rs, re = range_t
        range_start = 0.0 if rs is None else max(0.0, float(rs))
        range_end = duration if re is None else min(duration, float(re))
        if range_start >= duration - 1e-6 or range_end <= range_start + 1e-6:
            raise QcError(
                "QC_ARGS",
                f"--range 无效：{range_start:.3f}–{range_end:.3f}s（视频时长 {duration:.3f}s）",
                "起止都在 0..时长 内且起点<终点",
            )
        range_info = [round(range_start, 3), round(range_end, 3)]
    margin = max(cut_tol, 0.06)
    if range_info is None:
        range_spikes = all_spikes
        skipped_spikes: list[dict[str, float]] = []
        black_runs = all_black_runs
    else:
        range_spikes = [
            s
            for s in all_spikes
            if range_start - margin <= float(s["t"]) <= range_end + margin
        ]
        skipped_spikes = [
            s
            for s in all_spikes
            if not (range_start - margin <= float(s["t"]) <= range_end + margin)
        ]
        black_runs = [
            r
            for r in all_black_runs
            if float(r["end"]) > range_start and float(r["start"]) < range_end
        ]
    window_pad = max(0.06, 2.0 / fps) if fps > 0 else 0.06
    windows = [
        w
        for w in (non_cut_windows or [])
        if isinstance(w, dict)
    ]
    ignored: list[dict[str, Any]] = []
    valid_spikes: list[dict[str, float]] = []
    for s in range_spikes:
        reason = _non_hard_spike_reason(
            float(s["t"]),
            windows,
            black_runs if only_hard_cuts else None,
            window_pad,
        )
        if reason is None:
            valid_spikes.append(s)
        else:
            ignored.append(
                {"t": s["t"], "diff": s["diff"], "reason": reason}
            )
    reported_spikes = valid_spikes if only_hard_cuts else range_spikes
    skipped_count = len(skipped_spikes) + (len(range_spikes) - len(reported_spikes))

    issues: list[dict[str, Any]] = []
    errors = 0
    warnings = 0

    def add_issue(
        severity: str, code: str, message: str, *, hint: str = "", **data: Any
    ) -> None:
        nonlocal errors, warnings
        if severity == "error":
            errors += 1
        else:
            warnings += 1
        item: dict[str, Any] = {"severity": severity, "code": code, "message": message}
        if hint:
            item["hint"] = hint
        if data:
            item["data"] = data
        issues.append(item)

    duration_info: dict[str, Any] = {
        "actual": round(duration, 3),
        "expected": None,
        "delta": None,
        "tolerance": duration_tol,
    }
    if expected_duration is not None:
        delta = duration - float(expected_duration)
        duration_info.update(
            {
                "expected": round(float(expected_duration), 3),
                "delta": round(delta, 3),
                "tolerance": duration_tol,
            }
        )
        if abs(delta) > duration_tol + 1e-9:
            add_issue(
                "error",
                "DURATION_MISMATCH",
                f"时长偏差 {delta:+.3f}s（期望 {expected_duration:.3f}s，实际 {duration:.3f}s，容差 ±{duration_tol:.3f}s）",
                expected=round(float(expected_duration), 3),
                actual=round(duration, 3),
                delta=round(delta, 3),
            )

    internal_times = _internal_cut_times(internal_cuts)
    if range_info is not None:
        internal_times = [
            t
            for t in internal_times
            if range_start - margin <= t <= range_end + margin
        ]
    cuts_check: dict[str, Any] | None = None
    if expected_cuts is not None or internal_times:
        base_expected = list(expected_cuts) if expected_cuts is not None else []
        expected_in_range = (
            [
                t
                for t in base_expected
                if range_start - 1e-6 <= float(t) <= range_end + 1e-6
            ]
            if range_info is not None
            else base_expected
        )
        cuts_check = _check_expected_cuts(
            expected_in_range, valid_spikes, cut_tol, internal=internal_times
        )
        if range_info is not None:
            cuts_check["extra"] = [
                t
                for t in cuts_check["extra"]
                if range_start - 1e-6 <= float(t) <= range_end + 1e-6
            ]
            cuts_check["missing"] = [
                t
                for t in cuts_check["missing"]
                if range_start - 1e-6 <= float(t) <= range_end + 1e-6
            ]
        source_internal: list[dict[str, Any]] = []
        if cuts_check["extra"] and audio_parts:
            remaining_extra, source_internal = _classify_source_internal_spikes(
                cuts_check["extra"],
                valid_spikes,
                audio_parts,
                workspace,
                fps,
            )
            cuts_check["extra"] = remaining_extra
        cuts_check["source_internal"] = source_internal
        cuts_check["expected"] = len(expected_in_range)
        cuts_check["detected"] = len(valid_spikes)
        cuts_check["ignored"] = len(ignored)
        if cuts_check["missing"]:
            add_issue(
                "error",
                "EXPECTED_CUT_MISSING",
                f"缺少期望硬切：{cuts_check['missing']}（检测到 {len(valid_spikes)} 个有效尖峰，忽略 {len(ignored)} 个非硬切尖峰，容差 ±{cut_tol:.2f}s）",
                times=cuts_check["missing"],
            )
        if cuts_check["extra"]:
            extra_suffix = (
                f"（已排除 {len(source_internal)} 个源片内部尖峰，见 cuts.check.source_internal）"
                if source_internal
                else ""
            )
            add_issue(
                "error",
                "UNEXPECTED_CUT",
                f"出现期望之外的硬切尖峰：{cuts_check['extra']}{extra_suffix}",
                hint=(
                    "若该处是源片内部快切/动作尖峰：确认已用 -w 指定工作区、EDL parts 带"
                    "video_id/src_in/src_out 源映射，QC 会把源视频确有可比帧跳变的尖峰归入 "
                    "cuts.check.source_internal；否则检查成片该处是否误切、拼接错位或丢帧"
                ),
                times=cuts_check["extra"],
            )
    internal_matched = len(cuts_check["internal_matched"]) if cuts_check else 0
    internal_ignored = len(cuts_check["internal_ignored"]) if cuts_check else 0

    if head_black <= 0:
        for win in black_windows or []:
            if isinstance(win, dict) and win.get("pos") == "head":
                head_black = max(head_black, float(win.get("end") or 0.0))
        for part in audio_parts or []:
            if (
                isinstance(part, dict)
                and part.get("type") == "black"
                and part.get("pos") == "head"
            ):
                head_black = max(head_black, float(part.get("end") or 0.0))
    if n > 0 and bool(np.all(gray.reshape(n, -1).mean(axis=1) < black_luma)):
        add_issue("error", "BLACK_VIDEO", "全片为黑场")
    else:
        head_black_tol = max(0.05, 2.0 / fps) if fps > 0 else 0.05
        for run in black_runs:
            if run["at_head"] or run["at_tail"]:
                continue
            if (
                head_black > 1e-6
                and float(run["end"]) <= float(head_black) + head_black_tol
            ):
                continue
            add_issue(
                "warn",
                "BLACK_SEGMENT",
                f"中段黑场 {run['start']:.2f}–{run['end']:.2f}s（{run['duration']:.2f}s）",
                start=run["start"],
                end=run["end"],
            )

    if audio.get("available"):
        if float(audio.get("clipped_pct", 0.0)) > 0.1:
            add_issue(
                "warn",
                "AUDIO_CLIPPED",
                f"削波样本 {audio['clipped_pct']}%（>0.1%）",
                clipped_pct=audio["clipped_pct"],
            )
        if float(audio.get("rms_dbfs", 0.0)) < -55.0:
            add_issue(
                "warn",
                "AUDIO_QUIET",
                f"整体电平很低：RMS {audio['rms_dbfs']} dBFS",
                rms_dbfs=audio["rms_dbfs"],
            )

    audio_issues: list[dict[str, Any]] = []
    if not audio_check:
        audio_check_payload = _audio_check_disabled("disabled")
    elif audio_parts is None:
        audio_check_payload = _audio_check_disabled("no_parts")
    else:
        audio_check_payload, audio_issues = _run_audio_check(
            video,
            audio_available=bool(audio.get("available")),
            parts=audio_parts,
            music=music,
            workspace=workspace,
            tolerance_ms=float(audio_lag_ms),
            non_cut_windows=windows,
            range_start=range_start if range_info is not None else None,
            range_end=range_end if range_info is not None else None,
            black_windows=black_windows,
        )
    for issue in audio_issues:
        add_issue(
            str(issue.get("severity") or "warn"),
            str(issue.get("code") or "AUDIO_CHECK"),
            str(issue.get("message") or ""),
            **(issue.get("data") or {}),
        )

    ok = errors == 0
    verdict = "fail" if errors else ("warn" if warnings else "pass")
    return {
        "schema_version": 1,
        "ok": ok,
        "verdict": verdict,
        "video": {
            "path": str(video),
            "width": int(info.width),
            "height": int(info.height),
            "fps": round(fps, 3),
            "duration": round(duration, 3),
            "frames_scanned": n,
        },
        "range": range_info,
        "duration": duration_info,
        "cuts": {
            "detected": len(reported_spikes),
            "spikes": reported_spikes,
            "ignored": len(ignored),
            "ignored_spikes": ignored,
            "skipped": skipped_count,
            "internal_matched": internal_matched,
            "internal_ignored": internal_ignored,
            "check": cuts_check,
        },
        "black_runs": black_runs,
        "audio": audio,
        "audio_check": audio_check_payload,
        "issues": issues,
        "sheet": None,
    }


def _anomaly_times_from_issues(payload: dict[str, Any]) -> list[tuple[float, str]]:
    items: list[tuple[float, str]] = []
    for run in payload.get("black_runs") or []:
        if run.get("at_head") or run.get("at_tail"):
            continue
        items.append((round((float(run["start"]) + float(run["end"])) / 2, 3), "黑场"))
    for issue in payload.get("issues") or []:
        code = issue.get("code")
        data = issue.get("data") or {}
        if code == "BLACK_VIDEO":
            items.append((round(float(payload["video"]["duration"]) / 2, 3), "全黑"))
        elif code in ("EXPECTED_CUT_MISSING", "UNEXPECTED_CUT"):
            for t in data.get("times") or []:
                label = "缺剪点" if code == "EXPECTED_CUT_MISSING" else "多剪点"
                items.append((round(float(t), 3), label))
    dedup: dict[float, str] = {}
    for t, label in sorted(items):
        if t not in dedup:
            dedup[t] = label
    return list(dedup.items())


def write_anomaly_sheet(
    video: Path, payload: dict[str, Any], out_path: Path
) -> dict[str, Any] | None:
    """只在有可定位异常时生成异常帧联系表；无异常返回 None 且不写文件。"""
    picks = _anomaly_times_from_issues(payload)[:MAX_SHEET_CELLS]
    if not picks:
        return None
    from PIL import Image, ImageDraw

    from cutlens.sheet import _grab_frame, _load_font

    cols = 2 if len(picks) <= 2 else (3 if len(picks) <= 9 else 4)
    rows = math.ceil(len(picks) / cols)
    cell_w, cell_h, label_h = 320, 180, 28
    canvas = Image.new(
        "RGB", (cols * cell_w, rows * (cell_h + label_h)), (10, 10, 14)
    )
    draw = ImageDraw.Draw(canvas)
    font = _load_font(16)
    placed = 0
    with tempfile.TemporaryDirectory(prefix="cutlens_qc_sheet_") as td:
        for i, (t, label) in enumerate(picks):
            dest = Path(td) / f"frame_{i:02d}.jpg"
            if not _grab_frame(video, t, dest):
                continue
            r, c = divmod(placed, cols)
            x, y = c * cell_w, r * (cell_h + label_h)
            with Image.open(dest) as im:
                rgb = im.convert("RGB")
                scale = min(cell_w / rgb.width, cell_h / rgb.height)
                nw, nh = max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))
                thumb = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
                canvas.paste(thumb, (x + (cell_w - nw) // 2, y + (cell_h - nh) // 2))
            draw.text(
                (x + 8, y + cell_h + 4),
                f"#{placed + 1} t={t:.2f}s {label}",
                fill=(240, 240, 240),
                font=font,
            )
            placed += 1
    if placed == 0:
        return None
    used_rows = math.ceil(placed / cols)
    if used_rows < rows:
        canvas = canvas.crop((0, 0, canvas.width, used_rows * (cell_h + label_h)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=88)
    return {
        "path": str(out_path.resolve()),
        "cells": placed,
        "times": [round(t, 3) for t, _ in picks[:placed]],
    }


def _format_audio_check_summary(ac: dict[str, Any]) -> str:
    status = str(ac.get("status") or "")
    tol = ac.get("tolerance_ms")
    segs = ac.get("segments") or []
    measured = [
        s for s in segs if s.get("status") in ("ok", "lag", "mismatch")
    ]
    lag_segs = [s for s in segs if s.get("status") == "lag"]
    mis_segs = [s for s in segs if s.get("status") == "mismatch"]
    skipped = int(ac.get("skipped") or 0)
    mx = ac.get("max_lag_ms")
    if status == "fail":
        bits: list[str] = []
        if lag_segs:
            bits.append(
                f"滞后 {len(lag_segs)} 段超 ±{tol:g}ms（最大 |lag| {mx:g}ms）"
            )
        if mis_segs:
            thr = ac.get("mismatch_corr_threshold", AUDIO_MISMATCH_CORR)
            bits.append(f"声轨不符 {len(mis_segs)} 段（corr<{thr:g}）")
        if skipped:
            bits.append(f"跳过 {skipped}")
        return "音频核对 fail：" + "；".join(bits)
    if status == "warn":
        black = ac.get("black") or {}
        warn_wins = [
            w for w in (black.get("windows") or []) if w.get("status") == "warn"
        ]
        bits = []
        if warn_wins:
            first = warn_wins[0]
            bits.append(
                f"黑场有声 {len(warn_wins)} 处（{first.get('pos')} "
                f"{first.get('inner', [0, 0])[0]:.2f}–{first.get('inner', [0, 0])[1]:.2f}s "
                f"{first.get('rms_dbfs')}dBFS）"
            )
        return "音频核对 warn：" + "；".join(bits) if bits else "音频核对 warn"
    if status == "skipped":
        reason = ac.get("reason")
        if not reason:
            black = ac.get("black") or {}
            if black.get("status") == "skipped" and black.get("reason"):
                reason = black.get("reason")
        return f"音频核对 skipped（{reason or 'skipped'}）"
    seg_txt = (
        f"{len(measured)} 段最大 |lag| {mx:g}ms ≤ ±{tol:g}ms"
        if mx is not None
        else f"{len(measured)} 段"
    )
    if skipped:
        seg_txt += f"，跳过 {skipped}"
    return f"音频核对 pass：{seg_txt}"


def format_qc_text(payload: dict[str, Any]) -> str:
    verdict = payload.get("verdict")
    label = {"pass": "QC 通过", "warn": "QC 有警告", "fail": "QC 未通过"}.get(
        str(verdict), str(verdict)
    )
    v = payload["video"]
    audio = payload.get("audio") or {}
    audio_txt = (
        f"音频 {audio.get('rms_dbfs')}dBFS / 峰值 {audio.get('peak_dbfs')}dBFS"
        if audio.get("available")
        else "无音轨"
    )
    issues = payload.get("issues") or []
    errors = sum(1 for i in issues if i.get("severity") == "error")
    warns = sum(1 for i in issues if i.get("severity") != "error")
    range_txt = ""
    if payload.get("range"):
        r0, r1 = payload["range"]
        range_txt = f" · 范围 {r0:.2f}–{r1:.2f}s"
    cuts_info = payload.get("cuts") or {}
    internal_txt = ""
    internal_total = int(cuts_info.get("internal_matched") or 0) + int(
        cuts_info.get("internal_ignored") or 0
    )
    if internal_total > 0:
        internal_txt = (
            f" · 内部剪点 命中 {cuts_info.get('internal_matched', 0)}"
            f"/忽略 {cuts_info.get('internal_ignored', 0)}"
        )
    cuts_check = cuts_info.get("check")
    source_internal_count = (
        len(cuts_check.get("source_internal") or [])
        if isinstance(cuts_check, dict)
        else 0
    )
    if source_internal_count > 0:
        internal_txt += f" · 源片内部尖峰 {source_internal_count}"
    lines = [
        (
            f"{label}：{Path(v['path']).name} · {v['duration']:.3f}s / {v['frames_scanned']}f @ {v['fps']}fps"
            f"{range_txt}"
            f" · 硬切 {payload['cuts']['detected']} · 黑场 {len(payload.get('black_runs') or [])}"
            f" · {audio_txt} · {errors} error / {warns} warn{internal_txt}"
        )
    ]
    audio_check = payload.get("audio_check")
    if isinstance(audio_check, dict) and audio_check.get("enabled"):
        lines.append("  " + _format_audio_check_summary(audio_check))
    for issue in issues:
        issue_line = (
            f"  [{issue.get('severity')}] {issue.get('code')} {issue.get('message')}"
        )
        lines.append(issue_line)
        if issue.get("hint"):
            lines.append(f"    hint: {issue['hint']}")
    sheet = payload.get("sheet")
    if sheet:
        lines.append(f"  异常联系表：{sheet['path']}（{sheet['cells']} 格）")
    return "\n".join(lines)


def _part_type(part: Any) -> str:
    if not isinstance(part, dict):
        return "seg"
    raw = part.get("type")
    if raw is None:
        return "seg"
    return str(raw).strip().lower() or "seg"


def _is_non_hard_cut_type(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).strip().lower()
    if not text:
        return False
    return text not in ("seg", "segment")


def _part_is_non_hard(parts: list[Any] | None, index: int) -> bool:
    if parts is None or index < 0 or index >= len(parts):
        return False
    return _is_non_hard_cut_type(_part_type(parts[index]))


def _is_non_hard_boundary(
    parts: list[Any] | None, after_part: Any, after_type: Any = None
) -> bool:
    """边界任一侧或 after_type 是 overlap/transition/black 等非硬切时，不是硬切。"""
    if _is_non_hard_cut_type(after_type):
        return True
    if parts is None:
        return False
    try:
        idx = int(after_part)
    except (TypeError, ValueError):
        return False
    return _part_is_non_hard(parts, idx) or _part_is_non_hard(parts, idx + 1)


def _part_duration(part: Any, fps: float | None) -> float:
    if not isinstance(part, dict):
        return 0.0
    for key in ("actual_dur", "dur", "duration"):
        raw = part.get(key)
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            return value
    frames = part.get("frames")
    if frames is not None and fps and fps > 0:
        try:
            value = float(frames) / fps
        except (TypeError, ValueError):
            return 0.0
        if math.isfinite(value) and value > 0:
            return value
    return 0.0


def _edl_fps(data: Any) -> float | None:
    if not isinstance(data, dict):
        return None
    fps = _finite_float(data.get("fps"))
    return fps if fps is not None and fps > 0 else None


def _edl_non_cut_windows(
    data: dict[str, Any], parts: list[Any]
) -> list[dict[str, Any]]:
    """从 EDL parts 推导非硬切时间窗（overlap/transition/black + 片头 fade_in / 片尾 fade_out）。"""
    fps = _edl_fps(data)
    windows: list[dict[str, Any]] = []
    cursor = 0.0
    first_seg_end = 0.0
    last_seg_end = 0.0
    last_seg_dur = 0.0
    for part in parts:
        dur = _part_duration(part, fps)
        ptype = _part_type(part)
        if _is_non_hard_cut_type(ptype):
            if dur > 0:
                windows.append(
                    {
                        "type": ptype,
                        "start": round(cursor, 3),
                        "end": round(cursor + dur, 3),
                    }
                )
        else:
            if first_seg_end <= 0:
                first_seg_end = cursor + dur
            last_seg_end = cursor + dur
            last_seg_dur = dur
        cursor += dur
    plan = data.get("plan")
    if isinstance(plan, dict):
        fade_in = _finite_float(plan.get("fade_in")) or 0.0
        black_head = _finite_float(plan.get("black_head")) or 0.0
        # 渲染侧 fade_in 在 black_head / 片头黑 part 之后的内容时间轴上开始
        head = black_head
        for w in windows:
            if w["type"] == "black" and float(w["start"]) <= 1e-6:
                head = max(head, float(w["end"]))
        if fade_in > 0 and first_seg_end > head + 1e-6:
            avail = first_seg_end - head
            fade = min(fade_in, avail)
            if fade > 1e-6:
                window: dict[str, Any] = {
                    "type": "fade_in",
                    "start": round(head, 3),
                    "end": round(head + fade, 3),
                }
                if fade_in < avail - 1e-6 and fps and fps > 0:
                    # 渲染淡入在帧格上完成，末帧跃迁可落在 fade 结束后的 <=1 帧；
                    # ramp_end 夹在首段终点内且按开区间判定，不吞掉真实硬切。
                    ramp_end = min(head + fade + 1.0 / fps, first_seg_end)
                    if ramp_end > head + fade + 1e-6:
                        window["ramp_end"] = (
                            math.ceil(ramp_end * 1000.0) / 1000.0
                        )
                windows.append(window)
        if black_head > 0 and not any(
            w["type"] == "black" and float(w["start"]) <= 1e-6 for w in windows
        ):
            windows.append(
                {
                    "type": "black",
                    "start": 0.0,
                    "end": round(black_head, 3),
                }
            )
        if last_seg_dur > 0:
            fade_out = _finite_float(plan.get("fade_out")) or 0.0
            if fade_out > 0:
                start = max(0.0, last_seg_end - min(fade_out, last_seg_dur))
                windows.append(
                    {
                        "type": "fade_out",
                        "start": round(start, 3),
                        "end": round(last_seg_end, 3),
                    }
                )
    windows.sort(key=lambda w: (float(w["start"]), float(w["end"])))
    return windows


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _part_source_fields(
    part: dict[str, Any], prefix: str = ""
) -> dict[str, Any] | None:
    video = part.get(f"{prefix}video_id")
    if video is None:
        video = part.get(f"{prefix}video")
    src_in = _finite_float(part.get(f"{prefix}src_in"))
    src_out = _finite_float(part.get(f"{prefix}src_out"))
    if not video or src_in is None or src_out is None:
        return None
    if src_in < 0 or src_out <= src_in:
        return None
    return {
        "video_id": str(video),
        "src_in": round(src_in, 6),
        "src_out": round(src_out, 6),
    }


def _infer_plan_part_sources(
    data: Any, raw_parts: list[Any], fps: float | None
) -> dict[int, dict[str, Any]]:
    """旧 cuts.json（parts 无源字段）按 plan.segments 时长与 parts 帧时长反推各段源窗口。"""
    if not isinstance(data, dict):
        return {}
    plan = data.get("plan")
    if not isinstance(plan, dict):
        return {}
    raw_segments = plan.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        return {}
    default_video = plan.get("video")
    segs: list[dict[str, Any]] = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            return {}
        st = _finite_float(seg.get("start_t"))
        en = _finite_float(seg.get("end_t"))
        if st is None or en is None or st < 0 or en <= st:
            return {}
        video = seg.get("video") or default_video
        tail = 0.0
        trans = seg.get("transition_after")
        if isinstance(trans, dict):
            ov = _finite_float(trans.get("overlap"))
            if ov is not None and ov > 0:
                tail = ov
        segs.append(
            {
                "video": None if video is None else str(video),
                "start": st,
                "end": en,
                "tail": tail,
            }
        )
    overlaps = data.get("overlaps")
    if isinstance(overlaps, list):
        for item in overlaps:
            if not isinstance(item, dict):
                continue
            after = item.get("after_segment")
            try:
                after_idx = int(after) - 1
            except (TypeError, ValueError):
                continue
            ov = _finite_float(item.get("overlap", item.get("duration")))
            if (
                ov is not None
                and ov > 0
                and 0 <= after_idx < len(segs)
                and segs[after_idx]["tail"] <= 0
            ):
                segs[after_idx]["tail"] = ov
    tol = max(0.08, (2.0 / fps) if fps and fps > 0 else 0.08)
    mapping: dict[int, dict[str, Any]] = {}
    seg_i = 0
    for pi, part in enumerate(raw_parts):
        if not isinstance(part, dict):
            continue
        ptype = _part_type(part)
        dur = _part_duration(part, fps)
        if ptype == "black" or dur <= 0:
            continue
        if ptype in ("seg", "segment"):
            match: int | None = None
            for j in range(seg_i, len(segs)):
                head = segs[j - 1]["tail"] if j > 0 else 0.0
                expected = (
                    (segs[j]["end"] - segs[j]["start"]) - head - segs[j]["tail"]
                )
                if expected > 1e-6 and abs(dur - expected) <= tol:
                    match = j
                    break
            if match is None:
                continue
            j = match
            head = segs[j - 1]["tail"] if j > 0 else 0.0
            src_in = segs[j]["start"] + head
            src_out = segs[j]["end"] - segs[j]["tail"]
            mapping[pi] = {
                "video_id": segs[j]["video"],
                "src_in": round(src_in, 6),
                "src_out": round(src_out, 6),
                "origin": "plan_segments",
            }
            seg_i = j + 1
        elif ptype in ("overlap", "transition"):
            if seg_i <= 0 or seg_i > len(segs):
                continue
            prev = segs[seg_i - 1]
            if prev["tail"] > 0 and abs(dur - prev["tail"]) > tol:
                continue
            a_out = prev["end"]
            a_in = max(0.0, a_out - dur)
            nxt = segs[seg_i] if seg_i < len(segs) else None
            b_in = nxt["start"] if nxt is not None else a_out
            entry: dict[str, Any] = {
                "a_video_id": prev["video"],
                "a_src_in": round(a_in, 6),
                "a_src_out": round(a_out, 6),
                "b_src_in": round(b_in, 6),
                "b_src_out": round(b_in + dur, 6),
                "origin": "plan_segments",
            }
            if nxt is not None:
                entry["b_video_id"] = nxt["video"]
            mapping[pi] = entry
    return mapping


def _build_edl_parts(
    data: Any, raw_parts: list[Any], fps: float | None
) -> list[dict[str, Any]]:
    """把 cuts.json 的 parts 归一化：输出时间窗 + 源字段（优先新字段，旧格式按 plan 反推）。"""
    if not isinstance(data, dict):
        return []
    inferred = _infer_plan_part_sources(data, raw_parts, fps)
    out: list[dict[str, Any]] = []
    cursor = 0.0
    for i, raw in enumerate(raw_parts):
        part = raw if isinstance(raw, dict) else {}
        ptype = _part_type(raw)
        dur = _part_duration(raw, fps)
        start = cursor
        end = cursor + dur
        cursor = end
        entry: dict[str, Any] = {
            "index": i,
            "type": ptype,
            "start": round(start, 4),
            "end": round(end, 4),
            "duration": round(dur, 4),
        }
        if ptype == "black":
            pos = raw.get("pos") if isinstance(raw, dict) else None
            if pos not in ("head", "tail"):
                pos = None
            entry["pos"] = pos
            out.append(entry)
            continue
        origin: str | None = None
        if ptype in ("seg", "segment"):
            native = _part_source_fields(part)
            if native is not None:
                entry.update(native)
                origin = "parts"
            else:
                inferred_entry = inferred.get(i)
                if inferred_entry and inferred_entry.get("video_id"):
                    entry.update(
                        {
                            "video_id": inferred_entry.get("video_id"),
                            "src_in": inferred_entry.get("src_in"),
                            "src_out": inferred_entry.get("src_out"),
                        }
                    )
                    origin = str(inferred_entry.get("origin") or "plan_segments")
        elif ptype in ("overlap", "transition"):
            native_a = _part_source_fields(part, "a_")
            native_b = _part_source_fields(part, "b_")
            inferred_entry = inferred.get(i) or {}
            if native_a is not None or native_b is not None:
                for key, val in (native_a or {}).items():
                    entry[f"a_{key}"] = val
                for key, val in (native_b or {}).items():
                    entry[f"b_{key}"] = val
                origin = "parts"
            elif inferred_entry:
                for key in (
                    "a_video_id",
                    "a_src_in",
                    "a_src_out",
                    "b_video_id",
                    "b_src_in",
                    "b_src_out",
                ):
                    if inferred_entry.get(key) is not None:
                        entry[key] = inferred_entry[key]
                origin = str(inferred_entry.get("origin") or "plan_segments")
        if origin is not None:
            entry["source_origin"] = origin
        out.append(entry)
    total = cursor
    for entry in out:
        if entry["type"] != "black":
            continue
        if entry.get("pos") in ("head", "tail"):
            continue
        if entry["start"] <= 1e-6:
            entry["pos"] = "head"
        elif total > 0 and entry["end"] >= total - 0.05:
            entry["pos"] = "tail"
        else:
            entry["pos"] = "mid"
    return out


def _edl_music(data: Any) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    raw = data.get("music")
    if raw is None:
        return None
    if isinstance(raw, dict):
        replace = raw.get("replace")
        if replace is None and isinstance(data.get("audio_normalize"), dict):
            replace = data["audio_normalize"].get("music_replace")
        start = _finite_float(raw.get("start"))
        return {
            "replace": bool(replace),
            "path": raw.get("path"),
            "start": round(max(0.0, start), 6) if start is not None else 0.0,
        }
    return {"replace": False, "path": None, "start": 0.0}


def _edl_black_windows(
    data: Any, parts: list[dict[str, Any]], total: float
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    for part in parts:
        if part.get("type") == "black" and part["end"] > part["start"]:
            pos = part.get("pos")
            if pos not in ("head", "tail", "mid"):
                if part["start"] <= 1e-6:
                    pos = "head"
                elif total > 0 and part["end"] >= total - 0.05:
                    pos = "tail"
                else:
                    pos = "mid"
            windows.append(
                {
                    "part": part.get("index"),
                    "pos": pos,
                    "start": float(part["start"]),
                    "end": float(part["end"]),
                }
            )
    plan = data.get("plan") if isinstance(data, dict) else None
    if isinstance(plan, dict):
        black_head = _finite_float(plan.get("black_head")) or 0.0
        if black_head > 0 and not any(
            w["pos"] == "head" and w["start"] <= 1e-6 for w in windows
        ):
            end = min(black_head, total) if total > 0 else black_head
            if end > 0:
                windows.append(
                    {"part": None, "pos": "head", "start": 0.0, "end": round(end, 4)}
                )
        black_tail = _finite_float(plan.get("black_tail")) or 0.0
        if black_tail > 0 and total > 0 and not any(
            w["pos"] == "tail" and abs(w["end"] - total) <= 0.05 for w in windows
        ):
            windows.append(
                {
                    "part": None,
                    "pos": "tail",
                    "start": round(max(0.0, total - black_tail), 4),
                    "end": round(total, 4),
                }
            )
    windows.sort(key=lambda w: w["start"])
    return windows


def load_edl(path: Path) -> dict[str, Any]:
    """读取期望 EDL，返回 duration/cuts/internal_cuts/non_cut_windows。

    - 数字数组：硬切秒列表；
    - render 生成的 cuts.json 完整对象：duration 作期望时长，cuts[].actual_t 作期望剪点，
      按 after_type 与 parts 跳过 overlap/transition/black 等非硬切边界；
      internal_cuts 为保留段内源片快切点（含 out_t），作内部剪点核对（缺失不算错）；
      parts 同时给出非硬切时间窗（含片尾 fade_out）；
    - 旧对象 {duration?, cuts?}：cuts 可为数字数组或含 actual_t 的对象数组。
    """
    if not path.is_file():
        raise QcError("QC_EDL_NOT_FOUND", f"EDL 文件不存在：{path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as e:
        raise QcError("QC_EDL_INVALID", f"EDL 不是合法 JSON：{e}") from e
    duration: float | None = None
    cuts: list[float] | None = None
    raw_cuts: Any = None
    parts: list[Any] | None = None
    internal_cuts: list[dict[str, Any]] = []
    if isinstance(data, list):
        raw_cuts = data
    elif isinstance(data, dict):
        if data.get("duration") is not None:
            try:
                duration = float(data["duration"])
            except (TypeError, ValueError) as e:
                raise QcError("QC_EDL_INVALID", "EDL.duration 必须是秒数") from e
        raw_cuts = data.get("cuts")
        if isinstance(data.get("parts"), list):
            parts = data["parts"]
        raw_internal = data.get("internal_cuts")
        if raw_internal is not None:
            if not isinstance(raw_internal, list):
                raise QcError("QC_EDL_INVALID", "EDL.internal_cuts 必须是数组")
            for i, item in enumerate(raw_internal):
                if isinstance(item, dict):
                    if "out_t" not in item:
                        raise QcError(
                            "QC_EDL_INVALID",
                            f"EDL.internal_cuts[{i}] 对象缺少 out_t 秒数",
                        )
                    value = item["out_t"]
                else:
                    value = item
                if isinstance(value, bool):
                    raise QcError(
                        "QC_EDL_INVALID", f"EDL.internal_cuts[{i}] 不是合法秒数"
                    )
                try:
                    t = float(value)
                except (TypeError, ValueError) as e:
                    raise QcError(
                        "QC_EDL_INVALID",
                        f"EDL.internal_cuts[{i}] 不是合法秒数",
                        "internal_cuts 用含 out_t 的对象数组（render 生成）",
                    ) from e
                if not math.isfinite(t) or t < 0:
                    raise QcError(
                        "QC_EDL_INVALID", "EDL.internal_cuts 不能为负或非有限值"
                    )
                entry: dict[str, Any] = {"out_t": round(t, 3)}
                if isinstance(item, dict):
                    if item.get("segment") is not None:
                        entry["segment"] = item.get("segment")
                    if item.get("source_t") is not None:
                        entry["source_t"] = item.get("source_t")
                internal_cuts.append(entry)
    else:
        raise QcError("QC_EDL_INVALID", "EDL 必须是数组或对象（duration/cuts）")
    if raw_cuts is not None:
        if not isinstance(raw_cuts, list):
            raise QcError(
                "QC_EDL_INVALID", "EDL.cuts 必须是剪点数组（数字或含 actual_t 的对象）"
            )
        cuts = []
        for i, item in enumerate(raw_cuts):
            if isinstance(item, dict):
                if "actual_t" not in item:
                    raise QcError(
                        "QC_EDL_INVALID", f"EDL.cuts[{i}] 对象缺少 actual_t 秒数"
                    )
                value = item["actual_t"]
            else:
                value = item
            if isinstance(value, bool):
                raise QcError("QC_EDL_INVALID", f"EDL.cuts[{i}] 不是合法秒数")
            try:
                t = float(value)
            except (TypeError, ValueError) as e:
                raise QcError(
                    "QC_EDL_INVALID",
                    f"EDL.cuts[{i}] 不是合法秒数",
                    "cuts 用数字数组，或 render 生成的含 actual_t 对象数组",
                ) from e
            if not math.isfinite(t) or t < 0:
                raise QcError("QC_EDL_INVALID", "EDL.cuts 不能为负或非有限值")
            if isinstance(item, dict):
                raw_after = item.get("after_part", i)
                if _is_non_hard_boundary(
                    parts, raw_after, item.get("after_type")
                ):
                    continue
            cuts.append(t)
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise QcError("QC_EDL_INVALID", "EDL.duration 必须为正数")
    windows = _edl_non_cut_windows(data, parts) if parts else []
    fps = _edl_fps(data)
    edl_parts = _build_edl_parts(data, parts, fps) if parts else None
    if edl_parts is not None and not edl_parts:
        edl_parts = None
    total = (
        float(edl_parts[-1]["end"])
        if edl_parts
        else (float(duration) if duration is not None else 0.0)
    )
    black_windows = _edl_black_windows(data, edl_parts or [], total)
    plan = data.get("plan") if isinstance(data, dict) else None
    black_head = 0.0
    fade_in = 0.0
    if isinstance(plan, dict):
        black_head = _finite_float(plan.get("black_head")) or 0.0
        fade_in = _finite_float(plan.get("fade_in")) or 0.0
    for win in black_windows:
        if win["pos"] == "head":
            black_head = max(black_head, float(win["end"]))
    return {
        "duration": duration,
        "cuts": cuts,
        "internal_cuts": internal_cuts,
        "non_cut_windows": windows,
        "parts": edl_parts,
        "music": _edl_music(data),
        "fade_in": fade_in,
        "black_head": black_head,
        "black_windows": black_windows,
    }


def load_edl_expectations(path: Path) -> tuple[float | None, list[float] | None]:
    """读取期望 EDL：返回 (duration, 硬切剪点列表)。"""
    spec = load_edl(path)
    return spec["duration"], spec["cuts"]
