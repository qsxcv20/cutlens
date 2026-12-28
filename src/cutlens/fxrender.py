"""流式帧渲染管线：原始 RGB 帧进出，逐帧套用重叠转场 / 段内效果后编码。

只依赖 ffmpeg + numpy/Pillow（不引入 OpenCV）。约定：
- 帧为 numpy uint8 (H, W, 3) RGB，与成片画布同尺寸（已 scale+pad+fps 对齐）；
- 每帧时间取采样中心 (k+0.5)/fps，转场进度 u=(k+0.5)/N；
- 视频 x264 veryfast crf20 yuv420p（无音轨），音频单独输出无损 PCM WAV（44.1k 立体声），
  整片所有 part 拼好后统一做唯一一次 AAC 编码，避免逐段 AAC priming 漂移。
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np

from cutlens.video import require_ffmpeg


@dataclass
class AudioPlan:
    """音频输入与滤镜（独立音频编码命令：输入从 0 起编号）。"""

    inputs: list[str] = field(default_factory=list)
    filter_complex: str | None = None
    af: str | None = None


def encode_audio_wav(
    audio: AudioPlan,
    out_path: Path,
    *,
    dur: float,
    what: str = "音频",
) -> None:
    """按 AudioPlan 输出无损 PCM WAV（供整片音轨拼接；不做 AAC 编码）。"""
    ffmpeg, _ = require_ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *audio.inputs]
    if audio.filter_complex:
        cmd += ["-filter_complex", audio.filter_complex, "-map", "[aout]"]
    else:
        cmd += ["-map", "0:a:0"]
        if audio.af:
            cmd += ["-af", audio.af]
    cmd += [
        "-vn",
        "-c:a",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-t",
        _dur_text(dur),
        str(out_path),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{what}音频编码失败：{proc.stderr.strip()[:400]}")


def _dur_text(dur: float) -> str:
    return f"{dur:.6f}"


def simple_audio(
    source: Path | None,
    *,
    has_audio: bool,
    src_start: float,
    dur: float,
    fade_out: float = 0.0,
    seam_fade_in: float = 0.0,
    seam_fade_out: float = 0.0,
) -> AudioPlan:
    """单段原声切片（复刻 _encode_cmd 的 af：接缝短淡 / 片尾淡出 / apad 补齐）。"""
    if has_audio and source is not None:
        inputs = ["-ss", f"{src_start:.6f}", "-i", str(source)]
    else:
        inputs = ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
    af_parts: list[str] = []
    if has_audio:
        af_parts.append("asetpts=PTS-STARTPTS")
    if has_audio and seam_fade_in > 0 and dur > 0:
        d_in = min(seam_fade_in, dur / 2 if seam_fade_out > 0 else dur)
        af_parts.append(f"afade=t=in:st=0:d={d_in:.3f}")
    if has_audio and seam_fade_out > 0 and dur > 0:
        d_out = min(seam_fade_out, dur / 2)
        af_parts.append(f"afade=t=out:st={max(0.0, dur - d_out):.3f}:d={d_out:.3f}")
    if fade_out > 0:
        d = min(fade_out, dur)
        st = max(0.0, dur - d)
        af_parts.append(f"afade=t=out:st={st:.3f}:d={d:.3f}")
    if has_audio:
        af_parts.append(f"apad=whole_dur={dur:.3f}")
    return AudioPlan(inputs=inputs, af=",".join(af_parts) or None)


def overlap_audio(
    source_a: Path | None,
    has_audio_a: bool,
    a_src_start: float,
    source_b: Path | None,
    has_audio_b: bool,
    b_src_start: float,
    dur: float,
) -> AudioPlan:
    """重叠窗音频：A 尾切片与 B 头切片等长交叉淡化（acrossfade，三角曲线）。"""
    inputs: list[str] = []
    parts: list[str] = []
    for idx, (src, has, start, tag) in enumerate(
        (
            (source_a, has_audio_a, a_src_start, "aa"),
            (source_b, has_audio_b, b_src_start, "ab"),
        )
    ):
        if has and src is not None:
            inputs += ["-ss", f"{start:.6f}", "-i", str(src)]
        else:
            inputs += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
        parts.append(
            f"[{idx}:a]atrim=0:{dur:.6f},asetpts=PTS-STARTPTS,aresample=44100,"
            f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad=whole_dur={dur:.6f}[{tag}]"
        )
    graph = ";".join(parts) + f";[aa][ab]acrossfade=d={dur:.6f}:c1=tri:c2=tri[aout]"
    return AudioPlan(inputs=inputs, filter_complex=graph)


def _vf_common(width: int, height: int, fps: float) -> str:
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={fps:g},"
        "setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=2"
    )


class RawFrameReader:
    """ffmpeg 解码指定源窗口为固定帧数 RGB24 rawvideo 流（逐帧读取，不落盘）。"""

    def __init__(
        self,
        source: Path,
        start: float,
        frames: int,
        canvas: tuple[int, int],
        fps: float,
        *,
        what: str = "解码视频帧",
    ) -> None:
        self.source = Path(source)
        self.start = float(start)
        self.frames = int(frames)
        self.width, self.height = int(canvas[0]), int(canvas[1])
        self.fps = float(fps)
        self.what = what
        self.frame_bytes = self.width * self.height * 3
        self._proc: subprocess.Popen[bytes] | None = None
        self._err: Any = None
        self._read = 0
        self._last: np.ndarray | None = None
        self._stderr_text = ""

    def _cmd(self) -> list[str]:
        ffmpeg, _ = require_ffmpeg()
        return [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{self.start:.6f}",
            "-i",
            str(self.source),
            "-an",
            "-vf",
            _vf_common(self.width, self.height, self.fps),
            "-frames:v",
            str(self.frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]

    def __enter__(self) -> Self:
        self._err = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            self._cmd(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=self._err,
        )
        self._read = 0
        self._last = None
        return self

    def _read_exact(self, n: int) -> bytes:
        assert self._proc is not None and self._proc.stdout is not None
        chunks: list[bytes] = []
        got = 0
        while got < n:
            chunk = self._proc.stdout.read(n - got)
            if not chunk:
                break
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)

    def _collect_stderr(self) -> str:
        if self._err is not None and not self._stderr_text:
            try:
                self._err.seek(0)
                self._stderr_text = self._err.read().decode("utf-8", errors="replace").strip()
            except (OSError, ValueError):
                pass
        return self._stderr_text

    def read_frame(self) -> np.ndarray:
        if self._proc is None:
            raise RuntimeError(f"{self.what}：读取器未打开")
        buf = self._read_exact(self.frame_bytes)
        if len(buf) == self.frame_bytes:
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 3).copy()
            self._read += 1
            self._last = arr
            return arr
        # 解码提前结束（源窗口比计划短）：用末帧补齐到计划帧数；一帧都没有则报错
        if self._last is None:
            rc = self._proc.wait(timeout=10) if self._proc.poll() is not None else None
            self._stderr_text = self._collect_stderr()
            raise RuntimeError(
                f"{self.what}失败：{self.source.name} @ {self.start:.3f}s 解不出任何帧"
                + (f"（{self._stderr_text[:300]}）" if self._stderr_text else "")
                + (f" rc={rc}" if rc is not None else "")
            )
        return self._last.copy()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        proc = self._proc
        if proc is not None:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except OSError:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
        self._collect_stderr()
        if self._err is not None:
            try:
                self._err.close()
            except OSError:
                pass
        self._proc = None


class FrameEncoder:
    """原始 RGB 帧 → ffmpeg（libx264 视频，无音轨）流式编码器。"""

    def __init__(
        self,
        out_path: Path,
        *,
        canvas: tuple[int, int],
        fps: float,
        frames: int,
        what: str = "编码特效片段",
    ) -> None:
        self.out_path = Path(out_path)
        self.width, self.height = int(canvas[0]), int(canvas[1])
        self.fps = float(fps)
        self.frames = int(frames)
        self.dur = self.frames / self.fps
        self.what = what
        self._proc: subprocess.Popen[bytes] | None = None
        self._err: Any = None
        self._written = 0

    def _cmd(self) -> list[str]:
        ffmpeg, _ = require_ffmpeg()
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:g}",
            "-i",
            "pipe:0",
            "-map",
            "0:v:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-frames:v",
            str(self.frames),
            "-t",
            _dur_text(self.dur),
            str(self.out_path),
        ]
        return cmd

    def _stderr_text(self) -> str:
        if self._err is None:
            return ""
        try:
            self._err.seek(0)
            return self._err.read().decode("utf-8", errors="replace").strip()
        except (OSError, ValueError):
            return ""

    def __enter__(self) -> Self:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._err = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            self._cmd(),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._err,
        )
        self._written = 0
        return self

    def write(self, frame: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError(f"{self.what}：编码器未打开")
        arr = np.ascontiguousarray(frame)
        if arr.dtype != np.uint8 or arr.shape != (self.height, self.width, 3):
            raise RuntimeError(
                f"{self.what}：帧格式错误（应为 uint8 {(self.height, self.width, 3)}，"
                f"得到 {arr.dtype} {arr.shape}）"
            )
        try:
            self._proc.stdin.write(arr.tobytes())
        except (BrokenPipeError, OSError) as e:
            raise RuntimeError(
                f"{self.what}失败：ffmpeg 提前退出（{self._stderr_text()[:400]}）"
            ) from e
        self._written += 1

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        proc = self._proc
        err_text = ""
        rc: int | None = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                rc = proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait(timeout=10)
            err_text = self._stderr_text()
        if self._err is not None:
            try:
                self._err.close()
            except OSError:
                pass
        self._proc = None
        if exc_type is not None:
            # 渲染回调/读取出错：清掉半成品，不掩盖原异常
            try:
                self.out_path.unlink(missing_ok=True)
            except OSError:
                pass
            return
        if rc != 0 or self._written != self.frames:
            try:
                self.out_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(
                f"{self.what}失败：写入 {self._written}/{self.frames} 帧，ffmpeg rc={rc}"
                + (f"：{err_text[:400]}" if err_text else "")
            )


def _ctx_base(
    canvas: tuple[int, int], fps: float, frames: int, params: dict[str, Any], plan_dir: Path | None
) -> dict[str, Any]:
    return {
        "width": int(canvas[0]),
        "height": int(canvas[1]),
        "fps": float(fps),
        "frame_count": int(frames),
        "duration": frames / fps if fps > 0 else 0.0,
        "params": params,
        "plan_dir": str(plan_dir) if plan_dir is not None else None,
    }


def apply_segment_effects(
    frame: np.ndarray,
    local_frame: int,
    effects: list[dict[str, Any]],
    *,
    canvas: tuple[int, int],
    fps: float,
    segment_index: int,
    frame_count: int,
    plan_dir: Path | None = None,
) -> np.ndarray:
    """对段内局部帧号 local_frame 依序应用落在该帧的效果（半开区间 [start_frame, end_frame)）。

    局部帧号相对该段源入点；段内主 part 与相邻重叠 part 共用同一套局部帧号，
    因此同一效果跨主区间/重叠窗口保持连续的 t/u 进度。
    """
    if not effects:
        return frame
    base_ctx = _ctx_base(canvas, fps, frame_count, {}, plan_dir)
    for eff in effects:
        f0, f1 = int(eff["start_frame"]), int(eff["end_frame"])
        if not (f0 <= local_frame < f1):
            continue
        ef = f1 - f0
        li = local_frame - f0
        t = (li + 0.5) / fps
        u = (li + 0.5) / ef
        eff_params = eff["effect"].params
        ctx = dict(base_ctx)
        ctx.update(
            {
                "frame_index": local_frame,
                "effect_frame_index": li,
                "effect_frame_count": ef,
                "effect_index": int(eff.get("index", 0)),
                "effect_type": eff["effect"].type,
                "segment_index": int(segment_index),
                "t": t,
                "u": u,
                "duration": ef / fps,
                "params": eff_params,
            }
        )
        if "planar_quads" in eff:
            ctx["planar_quads"] = eff["planar_quads"]
        frame = eff["hook"](frame, t, u, ctx)
    return frame


def prepare_planar_tracks(
    effects: list[dict[str, Any]],
    *,
    source: Path,
    src_start: float,
    frames: int,
    local_offset: int,
    canvas: tuple[int, int],
    fps: float,
) -> None:
    """为自动色键跟踪的 planar_replace 预扫其效果帧范围，写入 eff['planar_quads']。

    效果帧按段局部帧号 f0..f1-1 标记；本窗口内局部帧 = local_offset + k，
    源时间 = src_start + k/fps。预扫结果键为效果局部帧号 + 效果的 frame_offset，
    与回调里的查表键一致。
    """
    from cutlens.planar import prepare_track_quads

    if fps <= 0:
        return
    max_frames = int(frames)
    for eff in effects:
        spec = eff.get("effect")
        if spec is None or spec.type != "planar_replace":
            continue
        if spec.params.get("track"):
            continue
        f0 = int(eff["start_frame"])
        f1 = int(eff["end_frame"])
        k0 = max(0, f0 - int(local_offset))
        k1 = min(max_frames, f1 - int(local_offset))
        if k1 <= k0:
            eff["planar_quads"] = {}
            continue
        eff["planar_quads"] = prepare_track_quads(
            spec,
            source=Path(source),
            start_t=float(src_start) + k0 / float(fps),
            count=k1 - k0,
            li_start=int(local_offset) + k0 - f0,
            canvas=canvas,
            fps=float(fps),
            what=f"段内效果 planar_replace（effects[{int(eff.get('index', 0)) + 1}]）",
        )


def render_overlap_part(
    out_path: Path,
    *,
    source_a: Path,
    a_src_start: float,
    has_audio_a: bool,
    source_b: Path,
    b_src_start: float,
    has_audio_b: bool,
    frames: int,
    canvas: tuple[int, int],
    fps: float,
    hook: Callable[[np.ndarray, np.ndarray, float, dict[str, Any]], np.ndarray],
    effect_params: dict[str, Any],
    plan_dir: Path | None = None,
    after_segment: int = 1,
    before_segment: int = 2,
    effects_a: list[dict[str, Any]] | None = None,
    a_effect_offset: int = 0,
    a_segment_frames: int | None = None,
    effects_b: list[dict[str, Any]] | None = None,
    b_effect_offset: int = 0,
    b_segment_frames: int | None = None,
    what: str = "重叠转场",
    audio_out: Path | None = None,
    fade_in: float = 0.0,
    fade_in_offset: float = 0.0,
) -> Path:
    """渲染重叠窗：解码 A 尾 N 帧 + B 头 N 帧，先套各自段内效果，再逐帧 hook(out_a, in_b, u, ctx)。

    A 尾/B 头的段内效果按段局部帧号（相对各自源入点）判断是否落在 [start_frame, end_frame)，
    音频交叉淡化输出为无损 PCM WAV（audio_out 给定）供整片统一编码。
    """
    n = int(frames)
    dur = n / fps
    audio = overlap_audio(
        source_a, has_audio_a, a_src_start, source_b, has_audio_b, b_src_start, dur
    )
    if audio_out is not None:
        encode_audio_wav(audio, audio_out, dur=dur, what=what)
    reader_a = RawFrameReader(source_a, a_src_start, n, canvas, fps, what=f"{what}·A 尾解码")
    reader_b = RawFrameReader(source_b, b_src_start, n, canvas, fps, what=f"{what}·B 头解码")
    base_ctx = _ctx_base(canvas, fps, n, effect_params, plan_dir)
    fx_a = list(effects_a or [])
    fx_b = list(effects_b or [])
    if fx_a:
        prepare_planar_tracks(
            fx_a,
            source=source_a,
            src_start=a_src_start,
            frames=n,
            local_offset=int(a_effect_offset),
            canvas=canvas,
            fps=fps,
        )
    if fx_b:
        prepare_planar_tracks(
            fx_b,
            source=source_b,
            src_start=b_src_start,
            frames=n,
            local_offset=int(b_effect_offset),
            canvas=canvas,
            fps=fps,
        )
    frames_a = int(a_segment_frames) if a_segment_frames is not None else n
    frames_b = int(b_segment_frames) if b_segment_frames is not None else n
    with (
        reader_a as ra,
        reader_b as rb,
        FrameEncoder(out_path, canvas=canvas, fps=fps, frames=n, what=what) as enc,
    ):
        for k in range(n):
            fa = ra.read_frame()
            fb = rb.read_frame()
            if fx_a:
                fa = apply_segment_effects(
                    fa,
                    a_effect_offset + k,
                    fx_a,
                    canvas=canvas,
                    fps=fps,
                    segment_index=after_segment,
                    frame_count=frames_a,
                    plan_dir=plan_dir,
                )
            if fx_b:
                fb = apply_segment_effects(
                    fb,
                    b_effect_offset + k,
                    fx_b,
                    canvas=canvas,
                    fps=fps,
                    segment_index=before_segment,
                    frame_count=frames_b,
                    plan_dir=plan_dir,
                )
            u = (k + 0.5) / n
            t = (k + 0.5) / fps
            ctx = dict(base_ctx)
            ctx.update(
                {
                    "frame_index": k,
                    "effect_frame_index": k,
                    "effect_frame_count": n,
                    "u": u,
                    "t": t,
                    "after_segment": after_segment,
                    "before_segment": before_segment,
                }
            )
            out = hook(fa, fb, u, ctx)
            if fade_in > 0:
                g_t = fade_in_offset + k / fps
                if g_t < fade_in:
                    in_factor = max(0.0, g_t / fade_in)
                    out = np.clip(
                        np.rint(out.astype(np.float32) * in_factor), 0, 255
                    ).astype(np.uint8)
            enc.write(out)
    return out_path


def iter_effect_frames(
    source: Path,
    *,
    src_start: float,
    frames: int,
    canvas: tuple[int, int],
    fps: float,
    effects: list[dict[str, Any]],
    plan_dir: Path | None = None,
    segment_index: int = 1,
    fade_out: float = 0.0,
    what: str = "特效段",
    frame_offset: int = 0,
    segment_frames: int | None = None,
    fade_in: float = 0.0,
    fade_in_offset: float = 0.0,
) -> Iterator[np.ndarray]:
    """逐帧解码 + 依序套用落在该帧的段内效果 + 片头淡入/片尾渐隐（线性 RGB 乘法）。"""
    n = int(frames)
    dur = n / fps
    total_frames = int(segment_frames) if segment_frames is not None else n
    read_fade = min(float(fade_out), dur) if fade_out > 0 else 0.0
    fade_start = dur - read_fade if read_fade > 0 else None
    if effects:
        prepare_planar_tracks(
            effects,
            source=source,
            src_start=src_start,
            frames=n,
            local_offset=int(frame_offset),
            canvas=canvas,
            fps=fps,
        )
    with RawFrameReader(source, src_start, n, canvas, fps, what=f"{what}解码") as reader:
        for k in range(n):
            frame = reader.read_frame()
            frame = apply_segment_effects(
                frame,
                frame_offset + k,
                effects,
                canvas=canvas,
                fps=fps,
                segment_index=segment_index,
                frame_count=total_frames,
                plan_dir=plan_dir,
            )
            if fade_start is not None:
                t_frame = k / fps
                if t_frame >= fade_start:
                    factor = max(0.0, 1.0 - (t_frame - fade_start) / read_fade)
                    frame = np.clip(np.rint(frame.astype(np.float32) * factor), 0, 255).astype(np.uint8)
            if fade_in > 0:
                t_frame = k / fps
                g_t = fade_in_offset + t_frame
                if g_t < fade_in:
                    factor = max(0.0, g_t / fade_in)
                    frame = np.clip(np.rint(frame.astype(np.float32) * factor), 0, 255).astype(np.uint8)
            yield frame


def render_fx_segment(
    out_path: Path,
    *,
    source: Path,
    src_start: float,
    frames: int,
    has_audio: bool,
    canvas: tuple[int, int],
    fps: float,
    effects: list[dict[str, Any]],
    plan_dir: Path | None = None,
    segment_index: int = 1,
    fade_out: float = 0.0,
    seam_fade_in: float = 0.0,
    seam_fade_out: float = 0.0,
    what: str = "特效段",
    frame_offset: int = 0,
    segment_frames: int | None = None,
    audio_out: Path | None = None,
    fade_in: float = 0.0,
    fade_in_offset: float = 0.0,
) -> Path:
    """渲染带段内逐帧效果的整段：流式解码→效果链→编码（视频无音轨；音频单独 PCM WAV）。"""
    n = int(frames)
    dur = n / fps
    audio = simple_audio(
        source,
        has_audio=has_audio,
        src_start=src_start,
        dur=dur,
        fade_out=fade_out,
        seam_fade_in=seam_fade_in,
        seam_fade_out=seam_fade_out,
    )
    if audio_out is not None:
        encode_audio_wav(audio, audio_out, dur=dur, what=what)
    with FrameEncoder(out_path, canvas=canvas, fps=fps, frames=n, what=what) as enc:
        for frame in iter_effect_frames(
            source,
            src_start=src_start,
            frames=n,
            canvas=canvas,
            fps=fps,
            effects=effects,
            plan_dir=plan_dir,
            segment_index=segment_index,
            fade_out=fade_out,
            what=what,
            frame_offset=frame_offset,
            segment_frames=segment_frames,
            fade_in=fade_in,
            fade_in_offset=fade_in_offset,
        ):
            enc.write(frame)
    return out_path
