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
  命中计入 cuts.internal_matched 且绝不算 UNEXPECTED_CUT，未命中计入 cuts.internal_ignored 且不算错）
- 可选异常帧联系表：只有显式 --sheet-out 且确有可定位异常时才生成
"""

from __future__ import annotations

import json
import math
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
) -> dict[str, Any]:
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

    def add_issue(severity: str, code: str, message: str, **data: Any) -> None:
        nonlocal errors, warnings
        if severity == "error":
            errors += 1
        else:
            warnings += 1
        item: dict[str, Any] = {"severity": severity, "code": code, "message": message}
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
            add_issue(
                "error",
                "UNEXPECTED_CUT",
                f"出现期望之外的硬切尖峰：{cuts_check['extra']}",
                times=cuts_check["extra"],
            )
    internal_matched = len(cuts_check["internal_matched"]) if cuts_check else 0
    internal_ignored = len(cuts_check["internal_ignored"]) if cuts_check else 0

    if n > 0 and bool(np.all(gray.reshape(n, -1).mean(axis=1) < black_luma)):
        add_issue("error", "BLACK_VIDEO", "全片为黑场")
    else:
        for run in black_runs:
            if run["at_head"] or run["at_tail"]:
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
    lines = [
        (
            f"{label}：{Path(v['path']).name} · {v['duration']:.3f}s / {v['frames_scanned']}f @ {v['fps']}fps"
            f"{range_txt}"
            f" · 硬切 {payload['cuts']['detected']} · 黑场 {len(payload.get('black_runs') or [])}"
            f" · {audio_txt} · {errors} error / {warns} warn{internal_txt}"
        )
    ]
    for issue in issues:
        lines.append(
            f"  [{issue.get('severity')}] {issue.get('code')} {issue.get('message')}"
        )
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


def _edl_non_cut_windows(
    data: dict[str, Any], parts: list[Any]
) -> list[dict[str, Any]]:
    """从 EDL parts 推导非硬切时间窗（overlap/transition/black + 片尾 fade_out）。"""
    fps_raw = data.get("fps")
    try:
        fps = float(fps_raw) if fps_raw is not None else None
    except (TypeError, ValueError):
        fps = None
    windows: list[dict[str, Any]] = []
    cursor = 0.0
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
            last_seg_end = cursor + dur
            last_seg_dur = dur
        cursor += dur
    plan = data.get("plan")
    if isinstance(plan, dict) and last_seg_dur > 0:
        try:
            fade_out = float(plan.get("fade_out", 0) or 0)
        except (TypeError, ValueError):
            fade_out = 0.0
        if math.isfinite(fade_out) and fade_out > 0:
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
    return {
        "duration": duration,
        "cuts": cuts,
        "internal_cuts": internal_cuts,
        "non_cut_windows": windows,
    }


def load_edl_expectations(path: Path) -> tuple[float | None, list[float] | None]:
    """读取期望 EDL：返回 (duration, 硬切剪点列表)。"""
    spec = load_edl(path)
    return spec["duration"], spec["cuts"]
