"""本地语音活动检测（VAD）：短时 RMS + 自适应阈值，纯 DSP、零 token、不依赖 ASR。

ASR 模型不在本地时（transcribe → ASR_UNAVAILABLE）也能定位口播/停顿/切口：
- ffmpeg 解码为单声道 PCM（默认 16 kHz），按 --window 分帧算短时 RMS dB；
- 阈值 = --threshold-db（dBFS）；录音整体偏轻时按 98 分位参考电平自适应下调
  （不扎进底噪、不越过参考电平），近静音音频直接判无语音；
- 先合并短于 --min-silence 的语音间隙，再丢弃短于 --min-speech 的语音段；
- 返回 speech_segments / silence_segments（覆盖全时长，源视频秒）与总时长、参数、响度。

纯能量法只能区分「有声/无声」，不能区分人声与音乐/噪声；需要文字用 transcribe/notes。
"""

from __future__ import annotations

import io
import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace, make_video_id

SPEECH_SCHEMA_VERSION = 1
DEFAULT_WINDOW_SEC = 0.02
DEFAULT_MIN_SPEECH_SEC = 0.2
DEFAULT_MIN_SILENCE_SEC = 0.3
DEFAULT_THRESHOLD_DB = -28.0
DEFAULT_SR = 16000
MIN_SR = 1000
MAX_SR = 192000

# 自适应阈值：98 分位参考电平低于 normal_ref_db 视为偏轻录音，阈值随之下调；
# 最多比参考电平低 adaptive_margin_db，且不落入底噪（10 分位 + noise_margin_db）。
DEFAULT_REFERENCE_PERCENTILE = 98.0
DEFAULT_NORMAL_REF_DB = -20.0
DEFAULT_ADAPTIVE_MARGIN_DB = 12.0
DEFAULT_NOISE_MARGIN_DB = 3.0
DEFAULT_SILENCE_FLOOR_DB = -50.0
# 稀疏响亮语音：p98 仍压在近静音底噪（<= silence_floor_db）但最响帧更高时，
# 参考电平按 最响帧 - sparse_peak_margin_db 抬起，避免静音门误判/阈值沉进底噪。
DEFAULT_SPARSE_PEAK_MARGIN_DB = 20.0

DB_FLOOR = -120.0
CLIP_LEVEL = 0.999
CLIPPED_WARN_RATIO = 0.001
MIN_MERGE_EPS = 1e-9

SPEECH_ARGS_HINT = (
    "示例：cutlens speech clip.mp4 -w ws --window 0.02 --min-speech 0.2 "
    "--min-silence 0.3 --threshold-db -28 --sr 16000"
)
SPEECH_NOT_FOUND_HINT = "先 cutlens prep/analyze 入库后用 video_id，或直接传存在的视频文件路径"
SPEECH_NO_AUDIO_HINT = "该文件没有可解码音轨；换带音轨的视频/音频，或跳过语音活动分析"
SPEECH_FAILED_HINT = "检查文件是否损坏、ffmpeg/ffprobe 是否在 PATH 中"


class SpeechError(RuntimeError):
    """带稳定错误码的语音活动分析失败（CLI 转成结构化 JSON 错误，不打印 traceback）。"""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        hint: str = "",
        exit_code: int = 1,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.exit_code = exit_code

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "hint": self.hint}


def validate_params(
    *,
    window: float,
    min_speech: float,
    min_silence: float,
    threshold_db: float,
    sr: int,
) -> None:
    """参数校验：不合法抛 SPEECH_ARGS（退出码 2）。"""

    def bad(message: str) -> SpeechError:
        return SpeechError(
            "SPEECH_ARGS", message, hint=SPEECH_ARGS_HINT, exit_code=2
        )

    if not math.isfinite(sr) or sr < MIN_SR or sr > MAX_SR:
        raise bad(f"--sr 需在 {MIN_SR}~{MAX_SR} 之间：{sr}")
    if not isinstance(window, (int, float)) or not math.isfinite(window) or window <= 0:
        raise bad(f"--window 必须为正数（秒）：{window}")
    if window * sr < 2:
        raise bad(f"--window × --sr 至少 2 个采样点：window={window}, sr={sr}")
    if not math.isfinite(min_speech) or min_speech < 0:
        raise bad(f"--min-speech 不能为负：{min_speech}")
    if not math.isfinite(min_silence) or min_silence < 0:
        raise bad(f"--min-silence 不能为负：{min_silence}")
    if not math.isfinite(threshold_db) or not (-120.0 < threshold_db <= 0.0):
        raise bad(f"--threshold-db 需在 (-120, 0] dBFS 之间：{threshold_db}")


def _round_db(value: float) -> float:
    out = round(max(DB_FLOOR, value), 2)
    return 0.0 if out == 0 else out


def _rms_dbfs(values: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(values.astype(np.float64) ** 2)))
    return 20.0 * math.log10(max(rms, 1e-6))


def frame_rms_db(pcm: np.ndarray, win: int) -> np.ndarray:
    """按 win 采样点分帧算短时 RMS（dBFS，下限 -120）；末尾不足一帧的样本单独成一帧。"""
    x = np.asarray(pcm, dtype=np.float64)
    n_full = x.size // win
    parts: list[np.ndarray] = []
    if n_full > 0:
        full = x[: n_full * win].reshape(n_full, win)
        parts.append(np.sqrt(np.mean(full * full, axis=1)))
    rem = x.size - n_full * win
    if rem > 0:
        tail = x[n_full * win :]
        parts.append(np.array([float(np.sqrt(np.mean(tail * tail)))]))
    if not parts:
        return np.zeros(0, dtype=np.float64)
    rms = parts[0] if len(parts) == 1 else np.concatenate(parts)
    return 20.0 * np.log10(np.maximum(rms, 1e-6))


def detect_speech(
    pcm: np.ndarray,
    sr: int,
    *,
    window: float = DEFAULT_WINDOW_SEC,
    min_speech: float = DEFAULT_MIN_SPEECH_SEC,
    min_silence: float = DEFAULT_MIN_SILENCE_SEC,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    reference_percentile: float = DEFAULT_REFERENCE_PERCENTILE,
    normal_ref_db: float = DEFAULT_NORMAL_REF_DB,
    adaptive_margin_db: float = DEFAULT_ADAPTIVE_MARGIN_DB,
    noise_margin_db: float = DEFAULT_NOISE_MARGIN_DB,
    silence_floor_db: float = DEFAULT_SILENCE_FLOOR_DB,
    sparse_peak_margin_db: float = DEFAULT_SPARSE_PEAK_MARGIN_DB,
) -> dict[str, Any]:
    """对单声道 PCM（float，-1..1）做语音活动检测，返回段表/总时长/参数/响度。"""
    validate_params(
        window=window,
        min_speech=min_speech,
        min_silence=min_silence,
        threshold_db=threshold_db,
        sr=sr,
    )
    x = np.asarray(pcm, dtype=np.float64).reshape(-1)
    if x.size == 0:
        raise SpeechError(
            "SPEECH_NO_AUDIO",
            "音频没有可分析的样本",
            hint=SPEECH_NO_AUDIO_HINT,
        )
    sr_i = int(sr)
    duration_raw = x.size / sr_i
    duration = round(duration_raw, 3)
    win = max(1, round(sr_i * window))
    db = frame_rms_db(x, win)
    n_frames = int(db.size)

    ref_raw = float(np.percentile(db, reference_percentile))
    floor_db = float(np.percentile(db, 10.0))
    peak_frame_db = float(np.max(db))
    # 静音判定看最响帧：稀疏响亮语音（<2% 帧）不该被 p98 埋成静音
    silent_audio = peak_frame_db <= silence_floor_db
    sparse_audio = False
    ref_db = ref_raw
    if not silent_audio and ref_raw <= silence_floor_db:
        # p98 落在近静音区但存在更响的帧：按最响帧抬参考电平，阈值不沉进底噪
        ref_db = max(ref_raw, peak_frame_db - sparse_peak_margin_db)
        sparse_audio = True
    warnings: list[str] = []
    clipped_ratio = float(np.mean(np.abs(x) >= CLIP_LEVEL))
    if clipped_ratio >= CLIPPED_WARN_RATIO:
        warnings.append("CLIPPED_AUDIO")

    adaptive_shift_db = 0.0
    effective_db = float(threshold_db)
    if silent_audio:
        warnings.append("SILENT_AUDIO")
        mask = np.zeros(n_frames, dtype=bool)
    else:
        adaptive_shift_db = max(0.0, normal_ref_db - ref_db)
        effective_db = float(threshold_db) - adaptive_shift_db
        if adaptive_shift_db > 0.0:
            effective_db = max(effective_db, ref_db - adaptive_margin_db)
            low_guard = floor_db + noise_margin_db
            high_guard = ref_db - noise_margin_db
            if low_guard < high_guard:
                effective_db = max(effective_db, low_guard)
        if sparse_audio:
            effective_db = max(effective_db, silence_floor_db)
        mask = db >= effective_db

    starts = np.arange(n_frames, dtype=np.float64) * win / sr_i
    ends = (
        np.minimum((np.arange(n_frames, dtype=np.float64) + 1.0) * win, x.size) / sr_i
    )
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if not bool(mask[i]):
            i += 1
            continue
        j = i
        while j + 1 < n_frames and bool(mask[j + 1]):
            j += 1
        runs.append((i, j))
        i = j + 1
    spans = [(float(starts[a]), float(ends[b])) for a, b in runs]

    # 先合并短于 min_silence 的语音间隙（严格短于；等长保留为静音）
    merged: list[tuple[float, float]] = []
    for a, b in spans:
        if merged and a - merged[-1][1] < min_silence - MIN_MERGE_EPS:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    # 再丢弃短于 min_speech 的语音段
    kept = [(a, b) for a, b in merged if b - a >= min_speech - MIN_MERGE_EPS]

    speech_segments: list[dict[str, float]] = []
    prev_end = 0.0
    for a, b in kept:
        sa = max(round(a, 3), prev_end)
        sb = min(round(b, 3), duration)
        if sb <= sa:
            continue
        speech_segments.append(
            {
                "start_t": sa,
                "end_t": sb,
                "duration": round(sb - sa, 3),
            }
        )
        prev_end = sb

    silence_segments: list[dict[str, float]] = []
    cursor = 0.0
    for seg in speech_segments:
        if seg["start_t"] > cursor + MIN_MERGE_EPS:
            silence_segments.append(
                {
                    "start_t": cursor,
                    "end_t": seg["start_t"],
                    "duration": round(seg["start_t"] - cursor, 3),
                }
            )
        cursor = seg["end_t"]
    if duration > cursor + MIN_MERGE_EPS:
        silence_segments.append(
            {
                "start_t": cursor,
                "end_t": duration,
                "duration": round(duration - cursor, 3),
            }
        )

    if not speech_segments and not silent_audio:
        warnings.append("NO_SPEECH")
    total_speech_s = round(sum(s["duration"] for s in speech_segments), 3)
    total_silence_s = round(duration - total_speech_s, 3)

    params: dict[str, Any] = {
        "window": float(window),
        "min_speech": float(min_speech),
        "min_silence": float(min_silence),
        "threshold_db": float(threshold_db),
        "effective_threshold_db": round(effective_db, 2),
        "adaptive_shift_db": round(adaptive_shift_db, 2),
        "sr": sr_i,
        "frame_count": n_frames,
        "reference_percentile": float(reference_percentile),
        "reference_db": round(ref_db, 2),
        "noise_floor_db": round(floor_db, 2),
        "peak_frame_db": round(peak_frame_db, 2),
        "normal_ref_db": float(normal_ref_db),
        "adaptive_margin_db": float(adaptive_margin_db),
        "noise_margin_db": float(noise_margin_db),
        "silence_floor_db": float(silence_floor_db),
        "sparse_peak_margin_db": float(sparse_peak_margin_db),
        "silent_audio": silent_audio,
        "sparse_audio": sparse_audio,
    }
    audio: dict[str, Any] = {
        "available": True,
        "rms_dbfs": _round_db(_rms_dbfs(x)),
        "peak_dbfs": _round_db(20.0 * math.log10(max(float(np.max(np.abs(x))), 1e-6))),
    }
    return {
        "duration": duration,
        "speech_segments": speech_segments,
        "silence_segments": silence_segments,
        "speech_count": len(speech_segments),
        "silence_count": len(silence_segments),
        "total_speech_s": total_speech_s,
        "total_silence_s": total_silence_s,
        "params": params,
        "audio": audio,
        "warnings": warnings,
    }


def _require_ffmpeg_tools() -> tuple[str, str]:
    try:
        return require_ffmpeg()
    except Exception as exc:
        raise SpeechError(
            "SPEECH_FAILED",
            str(exc),
            hint=SPEECH_FAILED_HINT,
        ) from exc


def _has_audio_stream(src: str) -> bool:
    """ffprobe 探测音频流：无音轨返回 False；探测失败（损坏/非媒体）抛 SPEECH_FAILED。"""
    _, ffprobe = _require_ffmpeg_tools()
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-select_streams",
            "a",
            src,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        raise SpeechError(
            "SPEECH_FAILED",
            f"媒体探测失败：{src}（{proc.stderr.strip()[:200]}）",
            hint=SPEECH_FAILED_HINT,
        )
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return False
    streams = data.get("streams") if isinstance(data, dict) else None
    if not isinstance(streams, list):
        return False
    return any(
        isinstance(s, dict) and s.get("codec_type") == "audio" for s in streams
    )


def decode_pcm(src: str, sr: int = DEFAULT_SR) -> np.ndarray:
    """ffmpeg 解码为单声道 PCM（float32，-1..1）；无音轨/解码失败抛 SpeechError。"""
    ffmpeg, _ = _require_ffmpeg_tools()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            src,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "wav",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "ignore").strip()
        low = err.lower()
        if (
            "does not contain any stream" in low
            or "matches no streams" in low
            or "output file does not contain any stream" in low
        ):
            raise SpeechError(
                "SPEECH_NO_AUDIO",
                f"文件没有可用音轨：{src}",
                hint=SPEECH_NO_AUDIO_HINT,
            )
        raise SpeechError(
            "SPEECH_FAILED",
            f"音频解码失败：{src}（{err[:200]}）",
            hint=SPEECH_FAILED_HINT,
        )
    try:
        with wave.open(io.BytesIO(proc.stdout), "rb") as w:
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as exc:
        raise SpeechError(
            "SPEECH_FAILED",
            f"音频解码输出无法解析：{src}（{exc}）",
            hint=SPEECH_FAILED_HINT,
        ) from exc
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def resolve_source(ws: Workspace, video: str) -> tuple[str, Path]:
    """接受视频文件路径或已入库 video_id，返回 (video_id, source_path)。"""
    from cutlens.index import FrameIndex

    index = FrameIndex(ws)
    p = Path(video)
    if p.is_file():
        source = p.resolve()
        return make_video_id(source), source
    try:
        vid = index.resolve_video(video)
    except KeyError as exc:
        msg = str(exc.args[0]) if exc.args else str(exc)
        raise SpeechError(
            "SPEECH_NOT_FOUND",
            msg,
            hint=SPEECH_NOT_FOUND_HINT,
        ) from exc
    row = index.get_video(vid)
    if row is None:
        raise SpeechError(
            "SPEECH_NOT_FOUND",
            f"找不到视频记录：{video}",
            hint=SPEECH_NOT_FOUND_HINT,
        )
    source = Path(str(row["path"]))
    if not source.is_file():
        raise SpeechError(
            "SPEECH_NOT_FOUND",
            f"源视频不存在：{source}",
            hint="重新 prep/analyze 入库，或直接传存在的视频文件路径",
        )
    return vid, source


def analyze_speech(
    ws: Workspace,
    video: str,
    *,
    window: float = DEFAULT_WINDOW_SEC,
    min_speech: float = DEFAULT_MIN_SPEECH_SEC,
    min_silence: float = DEFAULT_MIN_SILENCE_SEC,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    sr: int = DEFAULT_SR,
) -> dict[str, Any]:
    """分析视频/音频文件的语音活动：返回结构化段表（源视频秒）。"""
    validate_params(
        window=window,
        min_speech=min_speech,
        min_silence=min_silence,
        threshold_db=threshold_db,
        sr=sr,
    )
    video_id, source = resolve_source(ws, video)
    if not _has_audio_stream(str(source)):
        raise SpeechError(
            "SPEECH_NO_AUDIO",
            f"文件没有音轨，无法做语音活动分析：{source}",
            hint=SPEECH_NO_AUDIO_HINT,
        )
    pcm = decode_pcm(str(source), sr=sr)
    if pcm.size == 0:
        raise SpeechError(
            "SPEECH_NO_AUDIO",
            f"音轨没有可解码的音频样本：{source}",
            hint=SPEECH_NO_AUDIO_HINT,
        )
    core = detect_speech(
        pcm,
        sr,
        window=window,
        min_speech=min_speech,
        min_silence=min_silence,
        threshold_db=threshold_db,
    )
    payload: dict[str, Any] = {
        "schema_version": SPEECH_SCHEMA_VERSION,
        "ok": True,
        "video_id": video_id,
        "video": str(source),
    }
    payload.update(core)
    return payload


def _num(value: Any, default: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return default


def format_speech_md(payload: dict[str, Any], *, limit: int = 40) -> str:
    """紧凑文本摘要：段数/总时长/响度/阈值 + 语音段与静音段列表（默认各最多 40 条）。"""
    params = payload.get("params") or {}
    audio = payload.get("audio") or {}
    speech_segs = payload.get("speech_segments") or []
    silence_segs = payload.get("silence_segments") or []
    name = Path(str(payload.get("video") or "")).name or str(payload.get("video_id") or "")
    lines = [
        f"# 语音活动 {name}（时长 {_num(payload.get('duration'), 0.0):.2f}s）· 本地 DSP · 零 token",
        (
            f"语音 {len(speech_segs)} 段共 {_num(payload.get('total_speech_s'), 0.0):.2f}s"
            f" ｜ 静音 {len(silence_segs)} 段共 {_num(payload.get('total_silence_s'), 0.0):.2f}s"
            f" ｜ RMS {_num(audio.get('rms_dbfs'), DB_FLOOR):.1f} dBFS"
            f" ｜ 峰值 {_num(audio.get('peak_dbfs'), DB_FLOOR):.1f} dBFS"
        ),
        (
            f"阈值 {_num(params.get('effective_threshold_db'), 0.0):.1f} dBFS"
            f"（设定 {_num(params.get('threshold_db'), 0.0):.1f}"
            f"；参考 p{int(_num(params.get('reference_percentile'), 98.0))}"
            f" {_num(params.get('reference_db'), DB_FLOOR):.1f} dBFS"
            f"；窗 {_num(params.get('window'), DEFAULT_WINDOW_SEC):.3f}s"
            f"，min_speech {_num(params.get('min_speech'), 0.0):.2f}s"
            f"，min_silence {_num(params.get('min_silence'), 0.0):.2f}s）"
        ),
    ]
    if payload.get("warnings"):
        lines.append("告警：" + "、".join(str(w) for w in payload["warnings"]))
    for title, segs, empty in (
        ("语音段", speech_segs, "（未检测到语音活动）"),
        ("静音段", silence_segs, "（无静音段）"),
    ):
        lines.append("")
        lines.append(f"## {title}")
        if not segs:
            lines.append(empty)
            continue
        for s in segs[:limit]:
            lines.append(
                f"- {float(s['start_t']):.3f}s ~ {float(s['end_t']):.3f}s"
                f"（{float(s['duration']):.2f}s）"
            )
        if len(segs) > limit:
            lines.append(f"（仅显示前 {limit} 条，共 {len(segs)} 条；--json 取全量）")
    lines.append("")
    lines.append(
        "提示：纯能量法，不能区分人声与音乐/噪声；需要文字用 cutlens transcribe 或 notes。"
    )
    return "\n".join(lines)
