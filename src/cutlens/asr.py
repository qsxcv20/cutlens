"""本地 ASR 回退：探测 faster-whisper 与本地模型，只在本地转写；默认禁止联网下载。

AI 的语音理解靠 notes.audio；缺 ASR 时可用本机 faster-whisper 做只读回退：
- 默认要求 faster_whisper 可 import 且模型在 --model 路径或本地缓存中，
  WhisperModel(..., local_files_only=True)，不发起网络；
- 缺模块/无本地模型返回结构化错误 ASR_UNAVAILABLE，提示跳过语音转写、不要阻塞剪辑；
- 只有显式 --allow-download 才允许联网下载模型。
"""

from __future__ import annotations

import importlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cutlens.video import require_ffmpeg
from cutlens.workspace import Workspace, make_video_id

ASR_SCHEMA_VERSION = 1
ASR_BACKEND = "faster_whisper"
DEFAULT_MODEL = "small"
ASR_CHUNK_SEC = 88.0
ASR_UNAVAILABLE_HINT = (
    "跳过语音转写，notes.audio 留空即可，不要阻塞剪辑流程；"
    "如需启用安装 faster-whisper 并准备本地模型或用 --allow-download"
)
ASR_FAILED_HINT = "检查视频/ffmpeg 与本地模型；缺本地模型可准备本地模型目录或显式加 --allow-download"


class AsrError(RuntimeError):
    """带稳定错误码的转写失败（--json 输出 error:{code,message,hint}，不打印 traceback）。"""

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


@dataclass(frozen=True)
class AsrBackend:
    available: bool
    module: Any | None
    reason: str
    model_requested: str
    model_ref: str | None
    model_source: str | None
    local_files_only: bool
    message: str = ""


def _model_repo_names(model: str) -> list[str]:
    if "/" in model:
        return [model]
    return [f"Systran/faster-whisper-{model}"]


def _hf_cache_dirs() -> list[Path]:
    dirs: list[Path] = []
    hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        dirs.append(Path(hub_cache))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        dirs.append(Path(hf_home) / "hub")
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        dirs.append(Path(xdg) / "huggingface" / "hub")
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
    return dirs


def _local_model_roots() -> list[Path]:
    roots: list[Path] = []
    env = os.environ.get("CUTLENS_ASR_MODEL_DIR")
    if env:
        roots.append(Path(env))
    cutlens_model_dir = os.environ.get("CUTLENS_MODEL_DIR")
    if cutlens_model_dir:
        roots.append(Path(cutlens_model_dir) / "asr")
    roots.append(Path.home() / ".cache" / "cutlens" / "models" / "asr")
    return roots


def _find_model_in_dir(root: Path) -> Path | None:
    try:
        if root.is_file():
            return root if root.name == "model.bin" else None
        if (root / "model.bin").is_file():
            return root
        snapshots = root / "snapshots"
        if snapshots.is_dir():
            candidates = [
                d
                for d in snapshots.iterdir()
                if d.is_dir() and (d / "model.bin").is_file()
            ]
            if candidates:
                def _mtime(p: Path) -> float:
                    try:
                        return p.stat().st_mtime
                    except OSError:
                        return 0.0

                candidates.sort(key=_mtime, reverse=True)
                return candidates[0]
    except OSError:
        return None
    return None


def find_local_model(model: str) -> tuple[str, str] | None:
    """查找本地模型：显式路径 → CUTLENS_ASR_MODEL_DIR/无网本地目录 → HF 缓存。"""
    try:
        p = Path(model)
        if p.exists():
            found = _find_model_in_dir(p)
            if found is not None:
                target = found.parent if found.is_file() else found
                return str(target), "path"
    except OSError:
        pass
    safe_name = model.replace("/", "--").replace("\\", "--")
    for root in _local_model_roots():
        for name in (model, safe_name):
            found = _find_model_in_dir(root / name)
            if found is not None:
                return str(found), "local_cache"
    for cache_root in _hf_cache_dirs():
        for repo in _model_repo_names(model):
            repo_dir = "models--" + repo.replace("/", "--")
            found = _find_model_in_dir(cache_root / repo_dir)
            if found is not None:
                return str(found), "local_cache"
    return None


def detect_backend(
    model: str | None = None, *, allow_download: bool = False
) -> AsrBackend:
    """探测 faster_whisper 是否可 import、本地模型是否存在；默认不联网。"""
    requested = model or DEFAULT_MODEL
    try:
        module = importlib.import_module("faster_whisper")
    except (ImportError, OSError) as exc:  # 未安装 / 依赖损坏都按缺模块处理
        return AsrBackend(
            available=False,
            module=None,
            reason="missing_module",
            model_requested=requested,
            model_ref=None,
            model_source=None,
            local_files_only=True,
            message=f"缺 faster_whisper 模块（{type(exc).__name__}: {exc}）",
        )
    if getattr(module, "WhisperModel", None) is None:
        return AsrBackend(
            available=False,
            module=module,
            reason="missing_module",
            model_requested=requested,
            model_ref=None,
            model_source=None,
            local_files_only=True,
            message="缺 faster_whisper 模块（已导入但缺少 WhisperModel）",
        )
    local = find_local_model(requested)
    if local is not None:
        ref, source = local
        # 找到本地模型时始终只读本地（即使显式 --allow-download 也无需联网）
        return AsrBackend(
            available=True,
            module=module,
            reason="ok",
            model_requested=requested,
            model_ref=ref,
            model_source=source,
            local_files_only=True,
        )
    if allow_download:
        return AsrBackend(
            available=True,
            module=module,
            reason="ok",
            model_requested=requested,
            model_ref=requested,
            model_source="download",
            local_files_only=False,
        )
    return AsrBackend(
        available=False,
        module=module,
        reason="no_local_model",
        model_requested=requested,
        model_ref=None,
        model_source=None,
        local_files_only=True,
        message=(
            f"无本地模型 {requested!r}（默认只读本地缓存、不联网；"
            "允许联网请显式加 --allow-download）"
        ),
    )


def _unavailable_error(status: AsrBackend) -> AsrError:
    return AsrError(
        "ASR_UNAVAILABLE",
        f"ASR 本地回退不可用：{status.message}",
        hint=ASR_UNAVAILABLE_HINT,
        exit_code=1,
    )


def _split_range(start: float, end: float, chunk: float) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    a = start
    while a < end - 1e-6:
        b = min(a + chunk, end)
        spans.append((a, b))
        a = b
    return spans or [(start, end)]


def _resolve_video(ws: Workspace, video: str) -> tuple[str, Path, float]:
    from cutlens.index import FrameIndex
    from cutlens.video import probe_video

    index = FrameIndex(ws)
    p = Path(video)
    if p.is_file():
        source = p.resolve()
        vid = make_video_id(source)
        row = index.get_video(vid)
        duration = float(row["duration"]) if row and row.get("duration") else 0.0
    else:
        try:
            vid = index.resolve_video(video)
        except KeyError as exc:
            msg = str(exc.args[0]) if exc.args else str(exc)
            raise AsrError(
                "ASR_VIDEO_NOT_FOUND",
                msg,
                hint="先 cutlens prep/analyze 入库，或直接传视频文件路径",
                exit_code=1,
            ) from exc
        row = index.get_video(vid)
        if row is None:
            raise AsrError(
                "ASR_VIDEO_NOT_FOUND",
                f"找不到视频记录：{video}",
                hint="先 cutlens prep/analyze 入库，或直接传视频文件路径",
                exit_code=1,
            )
        source = Path(str(row["path"]))
        if not source.is_file():
            raise AsrError(
                "ASR_VIDEO_NOT_FOUND",
                f"源视频不存在：{source}",
                hint="重新 prep/analyze 或直接传存在的视频文件路径",
                exit_code=1,
            )
        duration = float(row.get("duration") or 0.0)
    if duration <= 0:
        try:
            duration = float(probe_video(source).duration)
        except Exception as exc:
            raise AsrError(
                "ASR_VIDEO_FAILED",
                f"无法读取视频信息：{exc}",
                hint="确认视频可用且 ffmpeg/ffprobe 在 PATH 中",
                exit_code=1,
            ) from exc
    return vid, source, duration


def _resolve_range(
    start: float | None, end: float | None, duration: float
) -> tuple[float, float]:
    start_t = 0.0 if start is None else float(start)
    end_t = duration if end is None else float(end)
    if start_t < 0:
        raise AsrError(
            "ASR_ARGS",
            f"--start 不能小于 0：{start_t}",
            hint="示例：--start 0 --end 30",
            exit_code=2,
        )
    if duration > 0 and start_t >= duration:
        raise AsrError(
            "ASR_ARGS",
            f"--start {start_t} 超出视频时长 {duration:.2f}s",
            hint="用 --start/--end 指定源视频秒区间",
            exit_code=2,
        )
    if duration > 0:
        end_t = min(end_t, duration)
    if end_t <= start_t:
        raise AsrError(
            "ASR_ARGS",
            f"--end {end_t} 必须大于 --start {start_t}",
            hint="示例：--start 0 --end 30",
            exit_code=2,
        )
    return start_t, end_t


def _has_audio(path: Path) -> bool:
    try:
        _, ffprobe = require_ffmpeg()
    except Exception as exc:
        raise AsrError(
            "ASR_FAILED",
            f"未找到 ffmpeg/ffprobe：{exc}",
            hint=ASR_FAILED_HINT,
            exit_code=1,
        ) from exc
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
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    return proc.returncode == 0 and '"codec_type"' in proc.stdout


def _extract_wav(source: Path, start: float, end: float, out: Path) -> None:
    try:
        ffmpeg, _ = require_ffmpeg()
    except Exception as exc:
        raise AsrError(
            "ASR_FAILED",
            f"未找到 ffmpeg：{exc}",
            hint=ASR_FAILED_HINT,
            exit_code=1,
        ) from exc
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-to",
            f"{end:.3f}",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(out),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0 or not out.is_file():
        raise AsrError(
            "ASR_FAILED",
            f"抽取音频失败（{start:.2f}s–{end:.2f}s）：{proc.stderr.strip()[:300]}",
            hint=ASR_FAILED_HINT,
            exit_code=1,
        )


def _load_model(status: AsrBackend) -> Any:
    if status.module is None or status.model_ref is None:
        raise AsrError(
            "ASR_UNAVAILABLE",
            "ASR 本地回退不可用：后端或模型未就绪",
            hint=ASR_UNAVAILABLE_HINT,
            exit_code=1,
        )
    whisper_cls = status.module.WhisperModel
    try:
        return whisper_cls(
            status.model_ref,
            device="auto",
            compute_type="default",
            local_files_only=status.local_files_only,
        )
    except Exception as exc:
        raise AsrError(
            "ASR_FAILED",
            f"加载 faster-whisper 模型失败：{exc}",
            hint=ASR_FAILED_HINT,
            exit_code=1,
        ) from exc


def _seg_value(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _first_language(infos: list[Any], requested: str | None) -> tuple[str | None, float | None]:
    language = requested
    probability: float | None = None
    for info in infos:
        lang = _seg_value(info, "language")
        if language is None and isinstance(lang, str) and lang:
            language = lang
        prob = _seg_value(info, "language_probability")
        if isinstance(prob, (int, float)) and not isinstance(prob, bool):
            value = float(prob)
            probability = value if probability is None else max(probability, value)
    return language, probability


def transcribe_video(
    ws: Workspace,
    video: str,
    *,
    model: str | None = None,
    language: str | None = None,
    start: float | None = None,
    end: float | None = None,
    allow_download: bool = False,
) -> dict[str, Any]:
    """本地转写视频语音：先确认后端+模型可用，再抽 16k wav 分段喂给 faster-whisper。"""
    status = detect_backend(model, allow_download=allow_download)
    if not status.available:
        raise _unavailable_error(status)
    video_id, source, duration = _resolve_video(ws, video)
    start_t, end_t = _resolve_range(start, end, duration)
    if not _has_audio(source):
        raise AsrError(
            "ASR_NO_AUDIO",
            f"视频没有音轨，无法转写：{source}",
            hint="跳过语音转写，notes.audio 留空即可，不要阻塞剪辑流程",
            exit_code=1,
        )
    spans = _split_range(start_t, end_t, ASR_CHUNK_SEC)
    whisper_model = _load_model(status)
    cues: list[dict[str, Any]] = []
    infos: list[Any] = []
    with tempfile.TemporaryDirectory(prefix="cutlens-asr-") as tmp:
        tmpdir = Path(tmp)
        for idx, (a, b) in enumerate(spans, start=1):
            wav = tmpdir / f"chunk_{idx:03d}.wav"
            _extract_wav(source, a, b, wav)
            try:
                segments, info = whisper_model.transcribe(str(wav), language=language)
                infos.append(info)
                for seg in segments:
                    text = str(_seg_value(seg, "text") or "").strip()
                    if not text:
                        continue
                    seg_start = float(_seg_value(seg, "start") or 0.0)
                    seg_end_raw = _seg_value(seg, "end")
                    seg_end = float(seg_end_raw) if seg_end_raw is not None else seg_start
                    cues.append(
                        {
                            "start_t": round(a + seg_start, 3),
                            "end_t": round(a + seg_end, 3),
                            "text": text,
                        }
                    )
            except AsrError:
                raise
            except Exception as exc:
                raise AsrError(
                    "ASR_FAILED",
                    f"faster-whisper 转写失败（{a:.2f}s–{b:.2f}s）：{exc}",
                    hint=ASR_FAILED_HINT,
                    exit_code=1,
                ) from exc
    detected_language, probability = _first_language(infos, language)
    meta: dict[str, Any] = {
        "backend": ASR_BACKEND,
        "model": status.model_ref,
        "model_requested": status.model_requested,
        "model_source": status.model_source,
        "local_files_only": status.local_files_only,
        "allow_download": bool(allow_download),
        "language": detected_language,
        "language_requested": language,
        "language_probability": round(probability, 4) if probability is not None else None,
        "range_start_t": round(start_t, 3),
        "range_end_t": round(end_t, 3),
        "video_duration_sec": round(duration, 3),
        "audio_seconds": round(end_t - start_t, 3),
        "chunks": len(spans),
        "segments": len(cues),
        "device": "auto",
        "compute_type": "default",
    }
    return {
        "schema_version": ASR_SCHEMA_VERSION,
        "ok": True,
        "video_id": video_id,
        "video": str(source),
        "cues": cues,
        "text": " ".join(c["text"] for c in cues),
        "meta": meta,
    }


def format_transcript(payload: dict[str, Any]) -> str:
    meta = payload.get("meta") or {}
    cues = payload.get("cues") or []
    lines = ["# cutlens 转写（本地 faster-whisper · 只读）"]
    lines.append(
        f"视频：{payload.get('video')}（{float(meta.get('video_duration_sec') or 0):.1f}s）· "
        f"转写区间 {float(meta.get('range_start_t') or 0):.2f}s–"
        f"{float(meta.get('range_end_t') or 0):.2f}s"
    )
    lines.append(
        f"模型：{meta.get('model')}（来源 {meta.get('model_source')} · "
        f"local_files_only={meta.get('local_files_only')}）· "
        f"语言：{meta.get('language') or '自动'} · {len(cues)} 段"
    )
    if cues:
        for c in cues:
            lines.append(
                f"[{float(c['start_t']):.2f}s ~ {float(c['end_t']):.2f}s] {c['text']}"
            )
    else:
        lines.append("（未识别到语音内容）")
    lines.append(
        "提示：转写只读；要固化到场记用 cutlens notes import <视频> <场记.json>（条目填 audio 字段）。"
    )
    return "\n".join(lines)
