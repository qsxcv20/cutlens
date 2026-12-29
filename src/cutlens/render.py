"""成片渲染：按剪辑计划切段、插入转场素材、合成输出。

计划 = AI（MiMo）写的 JSON（支持多源混剪：每段可指定 video）：
{
  "video": "默认视频路径或 video_id（可省略，若每段都写 video）",
  "intent": "一句话意图",
  "segments": [
    {"video": "片段来源（可省略）", "start_t": 0.0, "end_t": 2.0,
     "reason": "开场", "transition_after": "素材id或省略"}
  ]
}
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cutlens import fxrender
from cutlens.assets import get_asset
from cutlens.effects import (
    EffectError,
    OverlapSpec,
    SegmentEffect,
    check_effect_available,
    normalize_overlap_spec,
    normalize_segment_effects,
    resolve_segment_hook,
    resolve_transition_hook,
)
from cutlens.events import EventStore
from cutlens.index import FrameIndex
from cutlens.matte import (
    MatteError,
    find_cached_matte,
    list_mattes,
    matte_target_label,
    normalize_matte_spec,
    resolve_background,
)
from cutlens.progress import Progress, estimate_render_line
from cutlens.subtitles import (
    SubtitleError,
    analyze_subtitles,
    burn_subtitles_video,
    load_subtitle_config,
    overlay_filter_step,
    overlay_fragment_extra_inputs,
    render_subtitle_overlays,
)
from cutlens.video import VideoInfo, probe_video, require_ffmpeg
from cutlens.workspace import Workspace


class PlanError(ValueError):
    pass


class MusicOptionError(PlanError):
    """音频选项参数非法（--music-volume / --music-duck-db / --target-lufs）。"""

    def __init__(self, code: str, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


MUSIC_VOLUME_DEFAULT = 0.5
MUSIC_AUTO_GAP_LU = 8.0
MUSIC_AUTO_REPLACE_LUFS = -16.0
MUSIC_AUTO_GAIN_DB_MIN = -60.0
MUSIC_AUTO_GAIN_DB_MAX = 40.0
MUSIC_SILENCE_LUFS = -60.0
MUSIC_DUCK_DEFAULT_DB = 8.0
MUSIC_DUCK_MAX_DB = 30.0
MUSIC_DUCK_RATIO = 4.0  # 旧 sidechaincompress 参数（保留常量兼容导入）
MUSIC_DUCK_ATTACK_MS = 20.0
MUSIC_DUCK_RELEASE_MS = 150.0
MUSIC_DUCK_FRAME_SEC = 0.02
MUSIC_DUCK_GATE_RANGE_DB = 30.0
MUSIC_DUCK_GATE_FLOOR_DB = -55.0
AUDIO_SR = 44100
TARGET_LUFS_MIN = -60.0
TARGET_LUFS_MAX = 0.0
TARGET_TRUE_PEAK_DB = -1.0
TARGET_LIMITER_MARGIN_DB = 0.5
TARGET_MAX_PASSES = 5
TARGET_LUFS_TOLERANCE_LU = 1.0


@dataclass
class Segment:
    start_t: float
    end_t: float
    reason: str
    transition_after: str | None
    video: str | None = None
    matte: dict[str, Any] | None = None
    overlap_after: OverlapSpec | None = None
    effects: list[SegmentEffect] = field(default_factory=list)


def load_plan(path: Path) -> dict[str, Any]:
    # utf-8-sig：容忍 PowerShell 等工具写出的 BOM 头
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise PlanError("计划必须是 JSON 对象")
    segs = data.get("segments")
    if not isinstance(segs, list) or not segs:
        raise PlanError("计划缺少 segments（至少一条）")
    for i, s in enumerate(segs):
        if not isinstance(s, dict):
            raise PlanError(f"segments[{i}] 必须是对象")
        try:
            start, end = float(s["start_t"]), float(s["end_t"])
        except (KeyError, TypeError, ValueError) as e:
            raise PlanError(f"segments[{i}] 缺少合法的 start_t/end_t") from e
        if end <= start:
            raise PlanError(f"segments[{i}] 的 end_t 必须大于 start_t")
    return data


def _segments_of(plan: dict[str, Any]) -> list[Segment]:
    out: list[Segment] = []
    for i, s in enumerate(plan["segments"]):
        matte: dict[str, Any] | None = None
        if s.get("matte") is not None:
            try:
                matte = normalize_matte_spec(s["matte"])
            except ValueError as e:
                raise PlanError(f"segments[{i}] matte 字段无效：{e}") from e
        transition_after: str | None = None
        overlap_after: OverlapSpec | None = None
        raw_trans = s.get("transition_after")
        if raw_trans:
            if isinstance(raw_trans, str):
                transition_after = str(raw_trans)
            elif isinstance(raw_trans, dict):
                try:
                    overlap_after = normalize_overlap_spec(raw_trans, index=i)
                except EffectError as e:
                    raise PlanError(str(e)) from e
            else:
                raise PlanError(
                    f"segments[{i}].transition_after 必须是素材 id 字符串"
                    "（旧版插入转场）或重叠转场对象（含 overlap/effect）"
                )
        try:
            effects = normalize_segment_effects(s.get("effects"), index=i)
        except EffectError as e:
            raise PlanError(str(e)) from e
        out.append(
            Segment(
                start_t=float(s["start_t"]),
                end_t=float(s["end_t"]),
                reason=str(s.get("reason", "")),
                transition_after=transition_after,
                video=(str(s["video"]) if s.get("video") else None),
                matte=matte,
                overlap_after=overlap_after,
                effects=effects,
            )
        )
    return out


def _matte_rerun_hint(
    video_id: str,
    target: str | None,
    ws: Workspace,
    *,
    targets: list[str] | None = None,
    exclude: list[str] | None = None,
) -> str:
    tlist = list(targets) if targets is not None else ([target] if target else [])
    parts = [f'cutlens matte {video_id} -w "{ws.root}"']
    for t in tlist:
        parts.append(f' --target "{t.replace(chr(34), chr(92) + chr(34))}"')
    for x in exclude or []:
        parts.append(f' --exclude "{x.replace(chr(34), chr(92) + chr(34))}"')
    return "".join(parts)


def _matte_missing_message(
    seg_no: int,
    video_id: str,
    target: str | None,
    ws: Workspace,
    cached: list[dict[str, Any]],
    *,
    targets: list[str] | None = None,
    exclude: list[str] | None = None,
) -> str:
    tlist = list(targets) if targets is not None else ([target] if target else [])
    if tlist:
        what = "目标「" + " + ".join(tlist) + "」"
    else:
        what = "自动主体"
    if exclude:
        what += "（排除「" + " + ".join(exclude) + "」）"
    has = (
        "已缓存："
        + "；".join(
            f'{c.get("matte_id")} target={matte_target_label(c.get("targets"), c.get("target"))}'
            + (
                " exclude=" + "+".join(c.get("exclude") or [])
                if c.get("exclude")
                else ""
            )
            for c in cached[:5]
        )
        if cached
        else "该视频尚无已缓存蒙版"
    )
    return (
        f"段 {seg_no} 的{what}蒙版未缓存（不会自动下载/推理）。"
        f"先运行：{_matte_rerun_hint(video_id, target, ws, targets=targets, exclude=exclude)}；{has}"
    )


def _transparent_plan_problem(
    *,
    segments: list[Segment],
    backgrounds: list[tuple[int, str]],
    out_path: Path,
    fade_out: float,
    black_tail: float,
    music: Path | None,
    fade_in: float = 0.0,
    black_head: float = 0.0,
) -> str | None:
    """透明通道导出限制检查；返回问题描述或 None（可直出）。"""
    trans = [i for i, kind in backgrounds if kind == "transparent"]
    if not trans:
        return None
    if len(segments) != 1 or len(trans) != 1:
        return (
            "透明背景导出只支持单段成片（当前计划 "
            f"{len(segments)} 段 / 透明段 {len(trans)} 个）；请拆出单个 matte 段后再导出"
        )
    if segments[0].matte is None:
        return "透明背景只支持 matte 段"
    suffix = out_path.suffix.lower()
    if suffix not in {".mov", ".webm"}:
        return (
            "透明背景导出只支持 .mov（ProRes 4444 alpha）或 .webm（VP9 alpha）；"
            f"当前输出 {out_path.suffix or '(无后缀)'} 不支持透明通道（.mp4 无透明通道）"
        )
    if segments[0].transition_after or segments[0].overlap_after:
        return "透明背景导出不支持转场：请去掉该段的 transition_after 再导出"
    if segments[0].effects:
        return "透明背景导出不支持段内 effects：请去掉该段的 effects 再导出（先导出再后期）"
    if fade_out > 0:
        return "透明背景导出不支持淡出黑场（fade_out），会破坏透明通道；请设 fade_out=0"
    if black_tail > 0:
        return "透明背景导出不支持结尾黑屏（black_tail）；请设 black_tail=0"
    if fade_in > 0:
        return "透明背景导出不支持片头淡入（fade_in），会破坏透明通道；请设 fade_in=0"
    if black_head > 0:
        return "透明背景导出不支持片头黑屏（black_head）；请设 black_head=0"
    if music is not None:
        return "透明背景导出不支持混入配乐（BGM）；请去掉 --music 后再导出"
    return None


def _vframe_args(frames: int | None) -> list[str]:
    """精确帧数输出：-frames:v 锁帧数；配合 -t frames/fps 保证流时长与帧数一致。"""
    return ["-frames:v", str(frames)] if frames is not None else []


def _encode_matte_cmd(
    src: Path,
    start: float,
    end: float,
    out: Path,
    *,
    src_has_audio: bool,
    mask_path: Path,
    background: dict[str, Any],
    fade_out: float = 0.0,
    seam_fade_in: float = 0.0,
    seam_fade_out: float = 0.0,
    canvas: tuple[int, int],
    fps: float = 30.0,
    matte: dict[str, Any] | None = None,
    mask_start: float | None = None,
    subtitle_overlays: list[dict[str, Any]] | None = None,
    frames: int | None = None,
    audio_out: Path | None = None,
    fade_in: float = 0.0,
    fade_in_offset: float = 0.0,
) -> list[str]:
    """带 AI 蒙版的片段：源 + alpha 蒙版 + 背景/透明 → alphamerge/overlay。

    matte 提供渲染期效果：feather（蒙版羽化）、outline（描边）、ranges（只在指定段抠像）、
    hide（时段隐藏）；background.kind == transparent 时输出 ProRes 4444(.mov) 或 VP9 alpha(.webm)。
    frames 给定时输出恰好 frames 帧（时长 = frames/fps），避免请求时长 × fps 取整漂移。
    """
    ffmpeg, _ = require_ffmpeg()
    cw, ch = canvas
    dur = max(0.0, end - start)
    if frames is not None and fps > 0:
        dur = float(frames) / float(fps)
    dur_text = f"{dur:.6f}" if frames is not None else f"{dur:.3f}"
    m = matte or {}
    feather = float(m.get("feather") or 0.0)
    outline = m.get("outline")
    ranges = list(m.get("ranges") or [])
    hide = list(m.get("hide") or [])
    transparent = background.get("kind") == "transparent"
    if transparent and out.suffix.lower() not in {".mov", ".webm"}:
        raise PlanError(
            "透明背景导出只支持 .mov（ProRes 4444 alpha）或 .webm（VP9 alpha）；"
            f"当前输出 {out.suffix or '(无后缀)'} 不支持透明通道（.mp4 无透明通道）"
        )
    mask_seek = start if mask_start is None else max(0.0, float(mask_start))
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(src),
        "-ss",
        f"{mask_seek:.3f}",
        "-i",
        str(mask_path),
    ]
    next_idx = 2
    audio_idx = 0
    if not src_has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
        audio_idx = next_idx
        next_idx += 1
    bg_idx: int | None = None
    if background["kind"] == "image":
        cmd += [
            "-loop",
            "1",
            "-framerate",
            f"{fps:g}",
            "-i",
            str(background["path"]),
        ]
        bg_idx = next_idx
        next_idx += 1
    elif background["kind"] == "video":
        cmd += ["-stream_loop", "-1", "-i", str(background["path"])]
        bg_idx = next_idx
        next_idx += 1
    sub_ovs = list(subtitle_overlays or [])
    sub_start = next_idx
    if sub_ovs:
        cmd += overlay_fragment_extra_inputs(sub_ovs, fps=fps, duration=dur)
        next_idx += len(sub_ovs)
    af_parts: list[str] = []
    if src_has_audio:
        af_parts.append("asetpts=PTS-STARTPTS")
    if src_has_audio and seam_fade_in > 0 and dur > 0:
        d_in = min(seam_fade_in, dur / 2 if seam_fade_out > 0 else dur)
        af_parts.append(f"afade=t=in:st=0:d={d_in:.3f}")
    if src_has_audio and seam_fade_out > 0 and dur > 0:
        d_out = min(seam_fade_out, dur / 2)
        af_parts.append(f"afade=t=out:st={max(0.0, dur - d_out):.3f}:d={d_out:.3f}")
    if transparent:
        post = "setpts=PTS-STARTPTS"
    else:
        post = "setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=0.5"
        if fade_in > 0 and fade_in_offset < fade_in and dur > 0:
            if fade_in_offset > 1e-9:
                post += (
                    f",setpts=PTS+{fade_in_offset:.6f}/TB,"
                    f"fade=t=in:st=0:d={fade_in:.6f},setpts=PTS-STARTPTS"
                )
            else:
                post += f",fade=t=in:st=0:d={fade_in:.6f}"
        if fade_out > 0:
            d = min(fade_out, dur)
            st = max(0.0, dur - d)
            post += f",fade=t=out:st={st:.3f}:d={d:.3f}"
            af_parts.append(f"afade=t=out:st={st:.3f}:d={d:.3f}")
    if src_has_audio:
        af_parts.append(f"apad=whole_dur={dur:.3f}")
    af = ",".join(af_parts)

    mchain = f"[1:v]scale={cw}:{ch},fps={fps:g},format=gray,setpts=PTS-STARTPTS"
    if feather > 0:
        mchain += f",gblur=sigma={feather:g}:steps=2"

    def _win_expr(wins: list[Any]) -> str:
        return "+".join(
            f"between(t,{float(w[0]):.3f},{float(w[1]):.3f})" for w in wins
        )

    if ranges:
        mchain += f",lutyuv=y=255:enable='not({_win_expr(ranges)})'"
    if hide:
        mchain += f",lutyuv=y=0:enable='{_win_expr(hide)}'"

    parts: list[str] = [
        (
            f"[0:v]scale={cw}:{ch}:force_original_aspect_ratio=decrease,"
            f"pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2,fps={fps:g},"
            "setpts=PTS-STARTPTS,format=rgba[fg]"
        )
    ]
    if outline:
        parts.append(mchain + "[m0]")
        parts.append("[m0]split=3[ma][mb][mk]")
        n_dil = max(1, round(float(outline["width"])))
        parts.append(f"[mb]{','.join(['dilation'] * n_dil)}[md]")
        parts.append("[md][ma]blend=all_mode=subtract[stroke]")
        ocol = str(outline["color"]).replace("#", "0x")
        parts.append(
            f"color=c={ocol}:s={cw}x{ch}:r={fps:g}:d={dur:.6f},format=rgba[oc]"
        )
        parts.append("[oc][stroke]alphamerge[outline_rgba]")
        parts.append("[fg][mk]alphamerge[keyed]")
    else:
        parts.append(mchain + "[m]")
        parts.append("[fg][m]alphamerge[keyed]")

    if transparent:
        parts.append(
            f"color=c=black@0.0:s={cw}x{ch}:r={fps:g}:d={dur:.6f},format=rgba[base]"
        )
        if outline:
            parts.append("[base][outline_rgba]overlay=shortest=1:format=auto[base2]")
            parts.append(
                "[base2][keyed]overlay=shortest=1:format=auto,format=rgba,"
                "setpts=PTS-STARTPTS[vout]"
            )
        else:
            parts.append(
                "[base][keyed]overlay=shortest=1:format=auto,format=rgba,"
                "setpts=PTS-STARTPTS[vout]"
            )
    else:
        if background["kind"] == "color":
            color = str(background["color"]).replace("#", "0x")
            parts.append(f"color=c={color}:s={cw}x{ch}:r={fps:g}:d={dur:.6f}[bg]")
        else:
            assert bg_idx is not None
            parts.append(
                f"[{bg_idx}:v]scale={cw}:{ch}:force_original_aspect_ratio=increase,"
                f"crop={cw}:{ch},fps={fps:g},setpts=PTS-STARTPTS[bg]"
            )
        if outline:
            parts.append("[bg][outline_rgba]overlay=shortest=1:format=auto[bg2]")
            parts.append(
                "[bg2][keyed]overlay=shortest=1:format=auto,"
                "scale=in_range=full:out_range=limited,format=yuv420p,"
                f"{post}[vout]"
            )
        else:
            parts.append(
                "[bg][keyed]overlay=shortest=1:format=auto,"
                "scale=in_range=full:out_range=limited,format=yuv420p,"
                f"{post}[vout]"
            )
    vout_label = "vout"
    if sub_ovs:
        for k, ov in enumerate(sub_ovs, start=1):
            nxt = f"sv{k}"
            parts.append(
                overlay_filter_step(sub_start + k - 1, ov, vout_label)
                + f"[{nxt}]"
            )
            vout_label = nxt
        final_fmt = "rgba" if transparent else "yuv420p"
        parts.append(f"[{vout_label}]format={final_fmt}[subfinal]")
        vout_label = "subfinal"
    fc = ";".join(parts)
    cmd += [
        "-filter_complex",
        fc,
        "-map",
        f"[{vout_label}]",
    ]
    if audio_out is not None and not transparent:
        # 成片 matte part：视频与无损 PCM WAV 音轨分开输出（统一整片单次 AAC）
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-an",
            *_vframe_args(frames),
            "-t",
            dur_text,
            str(out),
            "-map",
            f"{audio_idx}:a:0",
        ]
        if af:
            cmd += ["-af", af]
        cmd += [
            "-vn",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-t",
            dur_text,
            str(audio_out),
        ]
        return cmd
    cmd += ["-map", f"{audio_idx}:a:0"]
    if af:
        cmd += ["-af", af]
    if transparent:
        suffix = out.suffix.lower()
        if suffix == ".mov":
            cmd += [
                "-c:v",
                "prores_ks",
                "-profile:v",
                "4444",
                "-pix_fmt",
                "yuva444p10le",
                "-vendor",
                "apl0",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "44100",
                "-ac",
                "2",
                *_vframe_args(frames),
                "-t",
                dur_text,
                str(out),
            ]
        else:
            cmd += [
                "-c:v",
                "libvpx-vp9",
                "-pix_fmt",
                "yuva420p",
                "-b:v",
                "0",
                "-crf",
                "30",
                "-auto-alt-ref",
                "0",
                "-c:a",
                "libopus",
                "-b:a",
                "96k",
                "-ar",
                "48000",
                "-ac",
                "2",
                *_vframe_args(frames),
                "-t",
                dur_text,
                str(out),
            ]
    else:
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-t",
            f"{dur:.3f}",
            str(out),
        ]
    return cmd


def _encode_cmd(
    src: Path,
    start: float,
    end: float,
    out: Path,
    *,
    src_has_audio: bool,
    fade_out: float = 0.0,
    seam_fade_in: float = 0.0,
    seam_fade_out: float = 0.0,
    canvas: tuple[int, int] | None = None,
    fps: float = 30.0,
    frames: int | None = None,
    audio_out: Path | None = None,
    fade_in: float = 0.0,
    fade_in_offset: float = 0.0,
) -> list[str]:
    ffmpeg, _ = require_ffmpeg()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(src),
    ]
    if not src_has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
    audio_map = "0:a:0" if src_has_audio else "1:a:0"
    # 帧间隙修复：不用输入 -to（会按容器时长切、视频流常短几十 ms），
    # 改为输入 -ss + 输出 -t；setpts 归零 + tpad 克隆末帧兜底，concat 接缝不再露黑/卡帧。
    video_tail = "setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=0.5"
    if canvas is not None:
        cw, ch = canvas
        # 统一画布 + 居中留边：多源分辨率不一致也能安全 concat（架构师#3）
        vf = (
            f"scale={cw}:{ch}:force_original_aspect_ratio=decrease,"
            f"pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2,fps={fps:g},{video_tail}"
        )
    else:
        vf = f"scale='min(1280,iw)':-2,fps={fps:g},{video_tail}"
    dur = max(0.0, end - start)
    if frames is not None and fps > 0:
        dur = float(frames) / float(fps)
    dur_text = f"{dur:.6f}" if frames is not None else f"{dur:.3f}"
    if fade_in > 0 and fade_in_offset < fade_in and dur > 0:
        # 片头淡入：按内容时间轴偏移 PTS 后再线性淡入，最后归零时间戳
        if fade_in_offset > 1e-9:
            vf += (
                f",setpts=PTS+{fade_in_offset:.6f}/TB,"
                f"fade=t=in:st=0:d={fade_in:.6f},setpts=PTS-STARTPTS"
            )
        else:
            vf += f",fade=t=in:st=0:d={fade_in:.6f}"
    af_parts: list[str] = []
    if src_has_audio:
        af_parts.append("asetpts=PTS-STARTPTS")
    if src_has_audio and seam_fade_in > 0 and dur > 0:
        d_in = min(seam_fade_in, dur / 2 if seam_fade_out > 0 else dur)
        af_parts.append(f"afade=t=in:st=0:d={d_in:.3f}")
    if src_has_audio and seam_fade_out > 0 and dur > 0:
        d_out = min(seam_fade_out, dur / 2)
        af_parts.append(f"afade=t=out:st={max(0.0, dur - d_out):.3f}:d={d_out:.3f}")
    if fade_out > 0:
        d = min(fade_out, dur)
        st = max(0.0, dur - d)
        vf += f",fade=t=out:st={st:.3f}:d={d:.3f}"
        # 渐隐黑同步淡出音频（此前只 fade 视频，声音是硬掐的）
        af_parts.append(f"afade=t=out:st={st:.3f}:d={d:.3f}")
    if src_has_audio:
        # 音频若比视频/片段短，静音补到 dur；输出 -t 统一截齐
        af_parts.append(f"apad=whole_dur={dur:.3f}")
    af = ",".join(af_parts)
    if audio_out is not None:
        # 成片 part：视频单独编码（无音轨），音频输出无损 PCM WAV，供整片统一拼接后
        # 只做一次 AAC 编码，避免每段 AAC priming 在 concat 时逐段累积漂移。
        cmd += [
            "-map",
            "0:v:0",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-an",
            *_vframe_args(frames),
            "-t",
            dur_text,
            str(out),
            "-map",
            audio_map,
        ]
        if af:
            cmd += ["-af", af]
        cmd += [
            "-vn",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-t",
            dur_text,
            str(audio_out),
        ]
        return cmd
    cmd += [
        "-map",
        "0:v:0",
        "-map",
        audio_map,
        "-vf",
        vf,
    ]
    if af:
        cmd += ["-af", af]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "44100",
        "-ac",
        "2",
        *_vframe_args(frames),
        "-t",
        dur_text,
        str(out),
    ]
    return cmd


def _run(cmd: list[str], what: str) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{what} 失败：{proc.stderr.strip()[:400]}")


PART_AUDIO_SR = 44100
PART_AUDIO_CHANNELS = 2
PART_AUDIO_SAMPLE_BYTES = 2


def _parse_plan_seconds(plan: dict[str, Any], key: str) -> float:
    raw = plan.get(key, 0)
    if raw is None or raw == "":
        return 0.0
    if isinstance(raw, bool):
        raise PlanError(f"计划字段 {key} 必须是非负有限数字（秒），收到：{raw!r}")
    try:
        value = float(raw)
    except (TypeError, ValueError) as e:
        raise PlanError(
            f"计划字段 {key} 必须是非负有限数字（秒），收到：{raw!r}"
        ) from e
    if not math.isfinite(value) or value < 0:
        raise PlanError(f"计划字段 {key} 必须是非负有限数字（秒），收到：{raw!r}")
    return value


def _stitch_part_audio(
    part_wavs: list[Path],
    frames: list[int],
    fps: float,
    out_path: Path,
    *,
    fade_in: float = 0.0,
    content_start_frame: int = 0,
) -> None:
    """把各 part 的无损 PCM WAV 按帧网格精确拼接成整片音轨。

    每段按累计帧边界换算目标样本数（round(累计帧 * SR / fps)），多退少补静音，
    保证段间切点样本级对齐、不随段数漂移；并按内容时间轴对片头 fade_in 线性淡入。
    """
    if fps <= 0:
        raise RuntimeError("音频拼接需要正帧率")
    if len(part_wavs) != len(frames):
        raise RuntimeError(f"音频片段数 {len(part_wavs)} ≠ 帧计划数 {len(frames)}")
    sr = PART_AUDIO_SR
    block = PART_AUDIO_CHANNELS * PART_AUDIO_SAMPLE_BYTES
    fade_start = round(max(0, int(content_start_frame)) * sr / fps)
    fade_len = round(fade_in * sr) if fade_in > 0 else 0
    np = None
    if fade_len > 0:
        import numpy as _np

        np = _np
    out_pos = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wout:
        wout.setnchannels(PART_AUDIO_CHANNELS)
        wout.setsampwidth(PART_AUDIO_SAMPLE_BYTES)
        wout.setframerate(sr)

        def _write_raw(raw: bytes, n_frames: int) -> None:
            nonlocal out_pos
            if n_frames <= 0:
                return
            if fade_len > 0 and np is not None:
                lo, hi = out_pos, out_pos + n_frames
                if hi > fade_start and lo < fade_start + fade_len:
                    arr = (
                        np.frombuffer(raw, dtype="<i2")
                        .astype(np.float32)
                        .reshape(-1, PART_AUDIO_CHANNELS)
                    )
                    idx = np.arange(lo, hi, dtype=np.float32)
                    gains = np.clip(
                        (idx - fade_start) / float(fade_len), 0.0, 1.0
                    )[:, None]
                    arr = np.clip(np.rint(arr * gains), -32768, 32767).astype("<i2")
                    raw = arr.tobytes()
            wout.writeframes(raw)
            out_pos += n_frames

        prev_end = 0
        cum_frames = 0
        for wav_path, fr in zip(part_wavs, frames, strict=True):
            cum_frames += max(0, int(fr))
            target_end = round(cum_frames * sr / fps)
            want = max(0, target_end - prev_end)
            prev_end = target_end
            if want <= 0:
                continue
            written = 0
            if not wav_path.is_file():
                raise RuntimeError(f"音频片段缺失：{wav_path}")
            with wave.open(str(wav_path), "rb") as win:
                if (
                    win.getnchannels() != PART_AUDIO_CHANNELS
                    or win.getsampwidth() != PART_AUDIO_SAMPLE_BYTES
                    or win.getframerate() != sr
                ):
                    raise RuntimeError(
                        "音频片段格式不一致（需 44100Hz/2ch/16bit）："
                        f"{wav_path}"
                    )
                while written < want:
                    chunk = win.readframes(min(65536, want - written))
                    if not chunk:
                        break
                    n = len(chunk) // block
                    if n <= 0:
                        break
                    _write_raw(chunk[: n * block], n)
                    written += n
            if written < want:
                _write_raw(b"\x00" * ((want - written) * block), want - written)


def parse_music_volume(value: float | str | None) -> float | str:
    """--music-volume：None→0.5（旧默认）；'auto'；或非负数字。非法抛 MusicOptionError。"""
    if value is None:
        return MUSIC_VOLUME_DEFAULT
    hint = "例如 --music-volume 0.5 或 --music-volume auto"
    if isinstance(value, bool):
        raise MusicOptionError(
            "MUSIC_VOLUME_INVALID",
            f"--music-volume 只接受 auto 或非负数字，收到：{value!r}",
            hint,
        )
    if isinstance(value, str):
        spec = value.strip().lower()
        if spec == "auto":
            return "auto"
        try:
            num = float(spec)
        except ValueError:
            raise MusicOptionError(
                "MUSIC_VOLUME_INVALID",
                f"--music-volume 只接受 auto 或非负数字，收到：{value!r}",
                hint,
            ) from None
    else:
        try:
            num = float(value)
        except (TypeError, ValueError):
            raise MusicOptionError(
                "MUSIC_VOLUME_INVALID",
                f"--music-volume 只接受 auto 或非负数字，收到：{value!r}",
                hint,
            ) from None
    if not math.isfinite(num):
        raise MusicOptionError(
            "MUSIC_VOLUME_INVALID",
            f"--music-volume 必须是有限非负数字或 auto，收到：{value!r}",
            hint,
        )
    if num < 0:
        raise MusicOptionError(
            "MUSIC_VOLUME_INVALID",
            f"--music-volume 不能为负数，收到：{value!r}",
            "音量倍率应 ≥ 0（0=静音 BGM）；自动对齐请用 --music-volume auto",
        )
    return num


def normalize_music_duck_db(value: float | str | None) -> float:
    """--music-duck-db：None→8；数字范围 0..30。非法抛 MusicOptionError。"""
    if value is None:
        return MUSIC_DUCK_DEFAULT_DB
    if isinstance(value, bool):
        num = float("nan")
    else:
        try:
            num = float(value)
        except (TypeError, ValueError):
            raise MusicOptionError(
                "MUSIC_DUCK_DB_INVALID",
                f"--music-duck-db 只接受 0..{MUSIC_DUCK_MAX_DB:g} 的数字，收到：{value!r}",
                "例如 --music-duck-db 8",
            ) from None
    if not math.isfinite(num) or num < 0 or num > MUSIC_DUCK_MAX_DB:
        raise MusicOptionError(
            "MUSIC_DUCK_DB_INVALID",
            f"--music-duck-db 超出范围 0..{MUSIC_DUCK_MAX_DB:g}：{value!r}",
            "默认 8 dB；0 表示不压低，最大 30 dB",
        )
    return num


def resolve_music_duck(duck: bool | None, volume_spec: float | str) -> bool:
    """三态 duck：显式开/关优先；未指定时 auto 默认开、显式数值默认关（保旧行为）。"""
    if duck is None:
        return volume_spec == "auto"
    return bool(duck)


def normalize_target_lufs(value: float | str | None) -> float | None:
    """--target-lufs：None→关闭；有限数字 -60..0 LUFS。非法抛 MusicOptionError。"""
    if value is None:
        return None
    if isinstance(value, bool):
        num = float("nan")
    else:
        try:
            num = float(str(value).strip()) if isinstance(value, str) else float(value)
        except (TypeError, ValueError):
            raise MusicOptionError(
                "TARGET_LUFS_INVALID",
                f"--target-lufs 只接受 {TARGET_LUFS_MIN:g}..{TARGET_LUFS_MAX:g} 的数字，收到：{value!r}",
                "例如 --target-lufs -16",
            ) from None
    if (
        not math.isfinite(num)
        or num < TARGET_LUFS_MIN
        or num > TARGET_LUFS_MAX
    ):
        raise MusicOptionError(
            "TARGET_LUFS_INVALID",
            f"--target-lufs 超出范围 {TARGET_LUFS_MIN:g}..{TARGET_LUFS_MAX:g} LUFS：{value!r}",
            "常用目标：-16（网络视频）/ -14（流媒体）/ -23（广播）；不传则保持原响度",
        )
    return float(num)


_LUFS_RE = re.compile(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS")
_TRUE_PEAK_RE = re.compile(
    r"True peak:.*?Peak:\s*(-?(?:\d+(?:\.\d+)?|inf))\s*dBFS", re.DOTALL
)


def _parse_true_peak(stderr: str) -> float | None:
    matches = _TRUE_PEAK_RE.findall(stderr or "")
    if not matches:
        return None
    try:
        val = float(matches[-1])
    except ValueError:
        return None
    return None if not math.isfinite(val) else round(val, 2)


def _parse_lufs(stderr: str) -> float | None:
    matches = _LUFS_RE.findall(stderr or "")
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def measure_loudness_lufs(
    path: Path,
    *,
    start: float = 0.0,
    duration: float | None = None,
) -> float | None:
    """ffmpeg ebur128 实测综合响度（LUFS）；无音轨/静音（≤-60 LUFS）/失败返回 None。"""
    ffmpeg, _ = require_ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-nostats"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    if duration is not None and duration > 0:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += [
        "-i",
        str(path),
        "-vn",
        "-af",
        (
            "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            "ebur128=framelog=quiet"
        ),
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return None
    val = _parse_lufs(proc.stderr)
    if val is None or val <= MUSIC_SILENCE_LUFS:
        return None
    return round(val, 2)


def measure_loudness_peak(path: Path) -> tuple[float | None, float | None]:
    """ffmpeg ebur128 实测 (综合响度 LUFS, 真峰值 dBTP)；无音轨/失败返回 (None, None)。"""
    ffmpeg, _ = require_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-vn",
            "-af",
            (
                "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                "ebur128=peak=true:framelog=quiet"
            ),
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return None, None
    val = _parse_lufs(proc.stderr)
    lufs = round(val, 2) if val is not None else None
    return lufs, _parse_true_peak(proc.stderr)


def _decode_pcm_f32(
    path: Path, *, audio_filter: str | None = None
) -> np.ndarray | None:
    """解码成 44.1k 立体声 float32 PCM（shape n×2）；无音轨/失败返回 None。"""
    ffmpeg, _ = require_ffmpeg()
    af = audio_filter or (
        "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"
    )
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vn",
            "-af",
            af,
            "-f",
            "f32le",
            "-ac",
            "2",
            "-ar",
            str(AUDIO_SR),
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or len(proc.stdout) < 8:
        return None
    arr = np.frombuffer(proc.stdout, dtype="<f4")
    n = (arr.size // 2) * 2
    if n <= 0:
        return None
    return arr[:n].reshape(-1, 2).astype(np.float32, copy=True)


def _fit_pcm(pcm: np.ndarray, n_samples: int) -> np.ndarray:
    if pcm.shape[0] == n_samples:
        return pcm
    if pcm.shape[0] > n_samples:
        return pcm[:n_samples]
    pad = np.zeros((n_samples - pcm.shape[0], pcm.shape[1]), dtype=pcm.dtype)
    return np.concatenate([pcm, pad], axis=0)


def _duck_gain_curve(
    original_pcm: np.ndarray | None,
    n_samples: int,
    duck_db: float,
    *,
    sr: int = AUDIO_SR,
) -> tuple[np.ndarray, float | None, np.ndarray]:
    """基于原声短时 RMS 包络生成 BGM 增益自动化（确定性、样本级）。

    门限按原声响段（p99）自适应下探 30dB 并设 -55dBFS 地板：有声段目标增益
    恰为 -duck_db、静音段 0dB；攻击/释放一阶平滑避免咔哒。原声无法解码时
    退化为全程固定 -duck_db。返回 (gain_lin[n_samples], gate_threshold_db, active)。
    """
    hop = max(1, round(sr * MUSIC_DUCK_FRAME_SEC))
    n_frames = max(1, math.ceil(n_samples / hop))
    if original_pcm is None or original_pcm.size == 0:
        gain_lin = np.full(
            n_samples, 10.0 ** (-float(duck_db) / 20.0), dtype=np.float32
        )
        return gain_lin, None, np.ones(n_frames, dtype=bool)
    mono = original_pcm.astype(np.float64)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    total = n_frames * hop
    if mono.size < total:
        mono = np.pad(mono, (0, total - mono.size))
    else:
        mono = mono[:total]
    frames = mono.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    ref = float(np.percentile(db, 99.0))
    threshold = max(MUSIC_DUCK_GATE_FLOOR_DB, ref - MUSIC_DUCK_GATE_RANGE_DB)
    active = db >= threshold
    target = np.where(active, -float(duck_db), 0.0)
    frame_sec = hop / float(sr)
    attack = max(1e-6, MUSIC_DUCK_ATTACK_MS / 1000.0)
    release = max(1e-6, MUSIC_DUCK_RELEASE_MS / 1000.0)
    a_coef = 1.0 - math.exp(-frame_sec / attack)
    r_coef = 1.0 - math.exp(-frame_sec / release)
    g_db = np.empty(n_frames, dtype=np.float64)
    state = 0.0
    for i in range(n_frames):
        tgt = float(target[i])
        coef = a_coef if tgt < state else r_coef
        state += coef * (tgt - state)
        g_db[i] = state
    centers = (np.arange(n_frames, dtype=np.float64) + 0.5) * hop
    sample_idx = np.arange(n_samples, dtype=np.float64)
    g_db_samples = np.interp(sample_idx, centers, g_db)
    gain_lin = np.power(10.0, g_db_samples / 20.0).astype(np.float32)
    return gain_lin, round(threshold, 2), active


def _duck_effective_db(
    bgm_pcm: np.ndarray | None,
    gain_lin: np.ndarray,
    active: np.ndarray | None,
    *,
    sr: int = AUDIO_SR,
) -> float | None:
    """按 BGM 能量加权实测有声段的平均压低量（dB），写入 duck_effective_db。"""
    if bgm_pcm is None or active is None or not bool(active.any()):
        return None
    hop = max(1, round(sr * MUSIC_DUCK_FRAME_SEC))
    n = min(bgm_pcm.shape[0], gain_lin.shape[0])
    if n <= 0:
        return None
    b = bgm_pcm[:n].astype(np.float64)
    if b.ndim == 2:
        b = b.mean(axis=1)
    g = gain_lin[:n].astype(np.float64)
    frame_idx = np.minimum(np.arange(n) // hop, active.size - 1)
    mask = active[frame_idx]
    if not bool(mask.any()):
        return None
    w = b[mask] ** 2
    num = float(w.sum())
    den = float((w * (g[mask] ** 2)).sum())
    if num <= 1e-12 or den <= 1e-18:
        return None
    return round(10.0 * math.log10(num / den), 2)


def _apply_target_lufs(out_path: Path, target_lufs: float | None) -> dict[str, Any]:
    """终混响度目标：实测 before → 增益 + 真峰值限幅编码 → 复测校正（≤5 遍）。

    返回写入 cuts.json/事件的音频信息块；target_lufs=None 时不触碰成片。
    hit_target=实测是否落在目标 ±TARGET_LUFS_TOLERANCE_LU 内；residual_lu=实测−目标
    （负=偏小）；未达标（受真峰值限幅限制）时 warning 给出残差与原因。
    """
    block: dict[str, Any] = {
        "enabled": target_lufs is not None,
        "target_lufs": round(float(target_lufs), 2) if target_lufs is not None else None,
        "measured_lufs_before": None,
        "measured_lufs_after": None,
        "true_peak_db": None,
        "gain_db": None,
        "limiter_db": None,
        "limited": False,
        "passes": 0,
        "hit_target": False,
        "residual_lu": None,
        "warning": None,
        "skipped_reason": None,
    }
    if target_lufs is None:
        return block
    if not out_path.is_file() or not _probe_has_audio(out_path):
        block["skipped_reason"] = "no_audio（成片无音轨，跳过响度目标对齐）"
        return block
    before_lufs, before_tp = measure_loudness_peak(out_path)
    if before_lufs is None or before_lufs <= MUSIC_SILENCE_LUFS:
        block["measured_lufs_before"] = before_lufs
        block["skipped_reason"] = "silent_audio（成片静音/不可测，跳过响度目标对齐）"
        return block
    block["measured_lufs_before"] = round(float(before_lufs), 2)
    ffmpeg, _ = require_ffmpeg()
    tmp = out_path.with_name(f"{out_path.stem}_lufs{out_path.suffix}")
    if out_path.suffix.lower() == ".webm":
        audio_args = ["-c:a", "libopus", "-b:a", "160k", "-ac", "2"]
    else:
        audio_args = [
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(AUDIO_SR),
            "-ac",
            "2",
        ]
    gain_db = float(target_lufs) - float(before_lufs)
    used_gain = gain_db
    margin_db = TARGET_LIMITER_MARGIN_DB
    last_lufs: float | None = None
    last_tp: float | None = None
    tried = 0
    try:
        for attempt in range(TARGET_MAX_PASSES):
            tried = attempt + 1
            used_gain = gain_db
            limit_lin = 10.0 ** ((TARGET_TRUE_PEAK_DB - margin_db) / 20.0)
            af = (
                f"volume={used_gain:.4f}dB,"
                f"alimiter=limit={limit_lin:.6f}:attack=5:release=50:"
                "level=0:latency=1"
            )
            _run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(out_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-c:v",
                    "copy",
                    "-af",
                    af,
                    *audio_args,
                    str(tmp),
                ],
                "响度目标对齐",
            )
            after_lufs, after_tp = measure_loudness_peak(tmp)
            if after_lufs is None:
                break
            last_lufs, last_tp = after_lufs, after_tp
            lufs_err = float(target_lufs) - float(after_lufs)
            tp_bad = after_tp is not None and after_tp > TARGET_TRUE_PEAK_DB + 1e-6
            if not tp_bad and abs(lufs_err) <= 0.4:
                break
            if tp_bad and after_tp is not None:
                margin_db += max(0.3, after_tp - TARGET_TRUE_PEAK_DB + 0.2)
            if abs(lufs_err) > 0.1:
                gain_db += lufs_err
        if last_lufs is not None and tmp.is_file():
            os.replace(tmp, out_path)
            block["measured_lufs_after"] = round(float(last_lufs), 2)
            block["true_peak_db"] = (
                round(float(last_tp), 2)
                if last_tp is not None and math.isfinite(last_tp)
                else None
            )
            block["gain_db"] = round(used_gain, 2)
            block["limiter_db"] = round(TARGET_TRUE_PEAK_DB - margin_db, 2)
            predicted_peak = (
                float(before_tp) + used_gain
                if before_tp is not None and math.isfinite(before_tp)
                else None
            )
            block["limited"] = bool(
                predicted_peak is not None
                and predicted_peak > TARGET_TRUE_PEAK_DB - margin_db
            )
            residual = round(float(last_lufs) - float(target_lufs), 2)
            block["residual_lu"] = residual
            block["hit_target"] = abs(residual) <= TARGET_LUFS_TOLERANCE_LU
            if not block["hit_target"]:
                block["warning"] = (
                    f"响度目标未达标：实测 {float(last_lufs):.2f} LUFS，目标 "
                    f"{float(target_lufs):g} LUFS，残差 {residual:+.2f} LU"
                    f"（受真峰值 {TARGET_TRUE_PEAK_DB:.1f} dBTP 限幅限制，可能达不到目标）"
                )
            block["passes"] = tried
        else:
            block["skipped_reason"] = (
                "loudness_align_failed（响度对齐后无法复测，已保留原音轨）"
            )
    finally:
        if tmp.exists():
            tmp.unlink()
    return block


def _loudness_event_message(block: dict[str, Any]) -> str:
    tgt = float(block.get("target_lufs") or 0.0)
    if block.get("skipped_reason"):
        return f"响度目标 {tgt:g} LUFS：跳过（{block['skipped_reason']}）"
    tp = block.get("true_peak_db")
    tp_text = f"{float(tp):.2f} dBTP" if tp is not None else "未知"
    before = block.get("measured_lufs_before")
    after = block.get("measured_lufs_after")
    before_s = f"{float(before):.2f}" if before is not None else "-"
    after_s = f"{float(after):.2f}" if after is not None else "-"
    msg = (
        f"响度目标 {tgt:g} LUFS：实测 {before_s} → {after_s} LUFS"
        f"（真峰值 {tp_text}{'，已限幅' if block.get('limited') else ''}）"
    )
    if block.get("warning"):
        msg += f" · 警告：{block['warning']}"
    return msg


def _estimate_original_lufs(
    segments: list[Segment],
    src_paths: list[Path],
    has_audio: list[bool],
) -> float | None:
    """dry-run 估算原声综合响度：按计划段从源文件取音频拼接后 ebur128 实测。"""
    if not segments or len(src_paths) != len(segments) or len(has_audio) != len(segments):
        return None
    if not all(has_audio):
        return None
    ffmpeg, _ = require_ffmpeg()
    parts: list[str] = []
    labels: list[str] = []
    for i, (seg, path) in enumerate(zip(segments, src_paths, strict=True)):
        del path
        start = max(0.0, float(seg.start_t))
        end = max(start, float(seg.end_t))
        if end - start <= 0:
            return None
        parts.append(
            f"[{i}:a:0]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[a{i}]"
        )
        labels.append(f"[a{i}]")
    if len(labels) == 1:
        graph = parts[0] + ";[a0]ebur128=framelog=quiet[out]"
    else:
        graph = (
            ";".join(parts)
            + f";{''.join(labels)}concat=n={len(labels)}:v=0:a=1[c];"
            + "[c]ebur128=framelog=quiet[out]"
        )
    cmd = [ffmpeg, "-hide_banner", "-nostats"]
    for path in src_paths:
        cmd += ["-i", str(path)]
    cmd += ["-filter_complex", graph, "-map", "[out]", "-f", "null", "-"]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return None
    val = _parse_lufs(proc.stderr)
    if val is None or val <= MUSIC_SILENCE_LUFS:
        return None
    return round(val, 2)


def _music_audio_decision(
    *,
    original_lufs: float | None,
    music_lufs: float | None,
    original_has_audio: bool,
    volume_spec: float | str,
    replace: bool,
    duck_requested: bool,
    duck_db: float,
    auto_gap_lu: float = MUSIC_AUTO_GAP_LU,
    auto_target_lufs: float = MUSIC_AUTO_REPLACE_LUFS,
) -> dict[str, Any]:
    """由实测 LUFS 算 BGM 增益（auto/numeric）与 duck 决策，render/dry-run 共用。"""
    auto_fallback: str | None = None
    duck_applied = False
    duck_skipped_reason: str | None = None
    duck_threshold_db: float | None = None
    if volume_spec == "auto":
        volume_mode = "auto"
        if music_lufs is None:
            gain_db = 0.0
            auto_fallback = "music_silent_or_unmeasurable（BGM 无有效音频，增益按 0 dB）"
        elif replace:
            gain_db = float(auto_target_lufs) - float(music_lufs)
        elif original_lufs is None:
            gain_db = float(auto_target_lufs) - float(music_lufs)
            auto_fallback = (
                "original_missing_or_silent（原声无音轨/静音，改按绝对目标 "
                f"{float(auto_target_lufs):g} LUFS 对齐 BGM）"
            )
        else:
            gain_db = float(original_lufs) - float(auto_gap_lu) - float(music_lufs)
        gain_db = max(MUSIC_AUTO_GAIN_DB_MIN, min(MUSIC_AUTO_GAIN_DB_MAX, gain_db))
        volume = 10.0 ** (gain_db / 20.0)
        computed_gain_db: float | None = round(gain_db, 2)
    else:
        volume_mode = "numeric"
        volume = float(volume_spec)
        computed_gain_db = round(20.0 * math.log10(volume), 2) if volume > 0 else None

    if duck_requested:
        if replace:
            duck_skipped_reason = "music-replace（BGM 替换原声，无原声可作侧链，跳过 duck）"
        elif not original_has_audio:
            duck_skipped_reason = "original_no_audio（原声无音轨，跳过 duck）"
        elif float(duck_db) <= 0:
            duck_skipped_reason = "duck_db_zero（--music-duck-db=0，不压低）"
        elif original_lufs is None:
            duck_skipped_reason = "original_silent（原声静音/不可测，跳过 duck）"
        else:
            duck_applied = True
            duck_threshold_db = round(
                max(
                    MUSIC_DUCK_GATE_FLOOR_DB,
                    float(original_lufs) - MUSIC_DUCK_GATE_RANGE_DB,
                ),
                2,
            )
    return {
        "volume_mode": volume_mode,
        "volume": round(volume, 6),
        "computed_gain_db": computed_gain_db,
        "original_lufs": round(original_lufs, 2) if original_lufs is not None else None,
        "music_lufs": round(music_lufs, 2) if music_lufs is not None else None,
        "auto_fallback": auto_fallback,
        "duck_requested": bool(duck_requested),
        "duck": duck_applied,
        "duck_db": float(duck_db),
        "duck_effective_db": round(float(duck_db), 2) if duck_applied else None,
        "duck_threshold_db": duck_threshold_db,
        "duck_skipped_reason": duck_skipped_reason,
    }


def _music_no_audio_decision(
    *,
    volume_spec: float | str,
    replace: bool,
    duck_requested: bool,
    duck_db: float,
    auto_gap_lu: float,
    auto_target_lufs: float,
) -> dict[str, Any]:
    """BGM 文件没有音频流：跳过混入/duck，auto 增益按 0 dB 回退并记录原因。"""
    info = _music_audio_decision(
        original_lufs=None,
        music_lufs=None,
        original_has_audio=False,
        volume_spec=volume_spec,
        replace=replace,
        duck_requested=False,
        duck_db=duck_db,
        auto_gap_lu=auto_gap_lu,
        auto_target_lufs=auto_target_lufs,
    )
    if volume_spec == "auto":
        info["auto_fallback"] = "music_no_audio（BGM 无音轨，跳过混入，增益按 0 dB）"
    info["duck_requested"] = bool(duck_requested)
    info["duck"] = False
    info["duck_skipped_reason"] = (
        "music_no_audio（BGM 无音轨，跳过混入与 duck）" if duck_requested else None
    )
    return info


def _apply_music(
    out_path: Path,
    music: Path,
    duration: float,
    *,
    volume: float | str = MUSIC_VOLUME_DEFAULT,
    fade_in: float = 1.0,
    fade_out: float = 1.5,
    start: float = 0.0,
    replace: bool = False,
    duck: bool | None = None,
    duck_db: float | str | None = None,
    auto_gap_lu: float = MUSIC_AUTO_GAP_LU,
    auto_target_lufs: float = MUSIC_AUTO_REPLACE_LUFS,
) -> dict[str, Any]:
    """成片混 BGM：默认叠加原声（amix 不做归一），replace=True 时只用 BGM。

    volume 只作用 BGM 轨（原声不动）；淡出锚定成片时长；BGM 不够长时静音补齐不循环。
    volume='auto' 时按 ebur128 实测原声/BGM 综合响度算增益（叠加=原声-8 LU，
    替换=绝对目标 -16 LUFS）；duck 基于原声短时 RMS 包络做平滑增益自动化（有声段
    BGM 实际压低 ≈ duck_db，静音段回到原增益，原声轨不动）。
    返回写入 cuts.json / 事件的处理信息。
    """
    volume_spec = parse_music_volume(volume)
    duck_db_val = normalize_music_duck_db(duck_db)
    duck_requested = resolve_music_duck(duck, volume_spec)
    if not music.is_file():
        raise RuntimeError(f"BGM 文件不存在：{music}")
    dur = max(0.0, float(duration))
    fi = max(0.0, min(float(fade_in), dur))
    fo = max(0.0, min(float(fade_out), dur))
    st = max(0.0, float(start))
    info: dict[str, Any] = {
        "volume_mode": "auto" if volume_spec == "auto" else "numeric",
        "volume": round(float(volume_spec), 6) if volume_spec != "auto" else 1.0,
        "computed_gain_db": None,
        "original_lufs": None,
        "music_lufs": None,
        "auto_fallback": None,
        "duck_requested": duck_requested,
        "duck": False,
        "duck_db": duck_db_val,
        "duck_effective_db": None,
        "duck_threshold_db": None,
        "duck_skipped_reason": None,
    }
    if dur <= 0:
        return info
    if not _probe_has_audio(music):
        return _music_no_audio_decision(
            volume_spec=volume_spec,
            replace=replace,
            duck_requested=duck_requested,
            duck_db=duck_db_val,
            auto_gap_lu=auto_gap_lu,
            auto_target_lufs=auto_target_lufs,
        )
    original_has_audio = _probe_has_audio(out_path)
    need_original = (volume_spec == "auto" and not replace) or (
        duck_requested and not replace
    )
    original_lufs = (
        measure_loudness_lufs(out_path)
        if need_original and original_has_audio
        else None
    )
    music_lufs = (
        measure_loudness_lufs(music, start=st, duration=dur)
        if volume_spec == "auto"
        else None
    )
    info = _music_audio_decision(
        original_lufs=original_lufs,
        music_lufs=music_lufs,
        original_has_audio=original_has_audio,
        volume_spec=volume_spec,
        replace=replace,
        duck_requested=duck_requested,
        duck_db=duck_db_val,
        auto_gap_lu=auto_gap_lu,
        auto_target_lufs=auto_target_lufs,
    )
    vol = float(info["volume"])
    chain = [
        f"atrim=start={st:.3f}:end={st + dur:.3f}",
        "asetpts=PTS-STARTPTS",
        "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo",
        # BGM 比成片短（或 --music-start 偏移后不够长）：尾部静音补齐，不循环
        f"apad=whole_dur={dur:.3f}",
        f"volume={vol:.6f}",
    ]
    if fi > 0:
        chain.append(f"afade=t=in:st=0:d={fi:.3f}")
    if fo > 0:
        chain.append(f"afade=t=out:st={dur - fo:.3f}:d={fo:.3f}")
    bgm_chain = "[1:a]" + ",".join(chain)
    ffmpeg, _ = require_ffmpeg()
    tmp = out_path.with_name(f"{out_path.stem}_music{out_path.suffix}")
    raw_tmp: Path | None = None
    try:
        if replace or not info["duck"]:
            if replace:
                fc = bgm_chain + "[bgm]"
                amap = "[bgm]"
            else:
                fc = (
                    bgm_chain
                    + "[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
                )
                amap = "[aout]"
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(out_path),
                "-i",
                str(music),
                "-filter_complex",
                fc,
                "-map",
                "0:v:0",
                "-map",
                amap,
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                str(AUDIO_SR),
                "-ac",
                "2",
                "-t",
                f"{dur:.3f}",
                str(tmp),
            ]
        else:
            bgm_pcm = _decode_pcm_f32(music, audio_filter=",".join(chain))
            if bgm_pcm is None:
                raise RuntimeError("BGM 解码失败，无法应用 duck")
            n_samples = max(1, round(dur * AUDIO_SR))
            bgm_pcm = _fit_pcm(bgm_pcm, n_samples)
            original_pcm = _decode_pcm_f32(out_path)
            if original_pcm is not None:
                original_pcm = _fit_pcm(original_pcm, n_samples)
            gain_lin, threshold_db, active = _duck_gain_curve(
                original_pcm, n_samples, duck_db_val
            )
            info["duck_threshold_db"] = threshold_db
            eff = _duck_effective_db(bgm_pcm, gain_lin, active)
            info["duck_effective_db"] = (
                eff if eff is not None else round(duck_db_val, 2)
            )
            ducked = (bgm_pcm * gain_lin[:, None]).astype("<f4")
            raw_tmp = out_path.with_name(f"{out_path.stem}_music_duck.raw")
            ducked.tofile(raw_tmp)
            fc = (
                "[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                f"apad=whole_dur={dur:.3f},atrim=start=0:end={dur:.3f}[orig];"
                "[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                f"atrim=start=0:end={dur:.3f}[bgm];"
                "[orig][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
            )
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(out_path),
                "-f",
                "f32le",
                "-ar",
                str(AUDIO_SR),
                "-ac",
                "2",
                "-i",
                str(raw_tmp),
                "-filter_complex",
                fc,
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                str(AUDIO_SR),
                "-ac",
                "2",
                "-t",
                f"{dur:.3f}",
                str(tmp),
            ]
        _run(cmd, "BGM 混入")
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
        if raw_tmp is not None and raw_tmp.exists():
            raw_tmp.unlink()
    return info


def _snap_segments_to_film_beats(
    segments: list[Segment],
    beats_film: list[float],
    source_duration_of: Any,
    *,
    max_shift: float = 0.08,
    min_dur: float = 0.15,
    log: list[dict[str, Any]] | None = None,
    start_time: float = 0.0,
) -> int:
    """把成片时间轴的剪口吸附到配乐节拍（--music 时替代源视频节拍）。

    只挪剪口两侧的相邻段入/出点；违例（段长过短/越界）则放弃该刀。返回吸附刀数；
    start_time 为内容起点在成片时间轴上的偏移（plan.black_head），剪口按成片时间吸附；
    传入 log 时逐刀记录「原剪点 / 候选 / 吸附后 / 位移 / 状态」。
    """
    if not beats_film:
        return 0
    from cutlens.beats import snap_time

    moved = 0
    cursor = max(0.0, float(start_time))
    n = len(segments)
    for i, seg in enumerate(segments):
        dur = seg.end_t - seg.start_t
        boundary = cursor + dur
        target = snap_time(boundary, beats_film, max_shift=max_shift)
        delta = target - boundary
        if abs(delta) > 1e-9:
            ok = False
            src_dur = float(source_duration_of(seg))
            if i < n - 1:
                nxt = segments[i + 1]
                ok = (
                    dur + delta >= min_dur
                    and nxt.end_t - (nxt.start_t + delta) >= min_dur
                    and seg.end_t + delta <= src_dur
                    and nxt.start_t + delta >= 0
                    and seg.end_t + delta > seg.start_t
                    and nxt.start_t + delta < nxt.end_t
                )
                if ok:
                    seg.end_t = round(seg.end_t + delta, 3)
                    nxt.start_t = round(nxt.start_t + delta, 3)
            else:
                ok = (
                    dur + delta >= min_dur
                    and seg.end_t + delta <= src_dur
                    and seg.end_t + delta > seg.start_t
                )
                if ok:
                    seg.end_t = round(seg.end_t + delta, 3)
            if ok:
                dur += delta
                moved += 1
                if log is not None:
                    log.append(
                        {
                            "seg": i + 1,
                            "cut": "seam_after",
                            "before": round(boundary, 3),
                            "candidate": round(target, 3),
                            "after": round(boundary + delta, 3),
                            "shift": round(delta, 3),
                            "candidate_shift": round(delta, 3),
                            "status": "snapped",
                            "reason": "music",
                        }
                    )
            elif log is not None:
                log.append(
                    {
                        "seg": i + 1,
                        "cut": "seam_after",
                        "before": round(boundary, 3),
                        "candidate": round(target, 3),
                        "after": round(boundary, 3),
                        "shift": 0.0,
                        "candidate_shift": round(delta, 3),
                        "status": "abandoned",
                        "reason": "吸附后越界或段长不足，放弃吸附（保持原剪点）",
                    }
                )
        cursor += dur
    return moved


def _emit_event(ev: EventStore | None, step: str, message: str, **kwargs: Any) -> None:
    if ev is not None:
        ev.emit(step, message, **kwargs)


def _apply_snapping(
    ws: Workspace,
    index: FrameIndex,
    segments: list[Segment],
    *,
    default_video_id: str | None,
    src_of: Any,
    ev: EventStore | None,
    snap_beats: bool,
    snap_motion: bool,
    music: Path | None,
    music_start: float,
    fps: float = 30.0,
    head_offset: float = 0.0,
) -> dict[str, Any]:
    """就地完成剪点吸附（配乐节拍 / 源节拍 / 静止点 + 首尾联动）。

    render_plan 与 dry_run_plan 共用本函数——dry-run 的吸附结果与真实渲染一致。
    配乐存在时先用 music.inspect 分析拍格：高/中置信用网格拍（先量化到成片帧格再减
    music_start 偏移，避免吸到帧格之间来回抖），否则回退能量拍。
    返回 {"snaps": [...], "film_beats": [...], "music_offset": float, "music_grid": dict | None}。
    """
    snaps: list[dict[str, Any]] = []
    beats_cache: dict[str, list[float]] = {}
    motion_cache: dict[str, list[float]] = {}
    film_beats: list[float] = []
    music_offset = 0.0
    music_grid: dict[str, Any] | None = None
    if music is not None:
        from cutlens.music import MusicInspectError, inspect_music_file

        try:
            music_grid = inspect_music_file(str(music))
        except MusicInspectError:
            music_grid = None

    def _snap_point(
        t: float, seg_video: str, use_beat: bool, seg_has_audio: bool
    ) -> float:
        from cutlens.beats import snap_time

        if use_beat and seg_has_audio:
            from cutlens.beats import compute_beats

            if seg_video not in beats_cache:
                beats_cache[seg_video] = compute_beats(
                    ws, index.resolve_video(seg_video)
                )["beats_t"]
            s = snap_time(t, beats_cache[seg_video])
            if s != t:
                return s
        if snap_motion:
            from cutlens.motion import motion_zero_times

            if seg_video not in motion_cache:
                motion_cache[seg_video] = motion_zero_times(
                    ws, index.resolve_video(seg_video)
                )
            s = snap_time(t, motion_cache[seg_video])
            if s != t:
                return s
        return t

    use_music_beats = snap_beats and music is not None
    if use_music_beats and music is not None:
        shift = max(0.0, float(music_start))
        trustworthy = bool(
            music_grid and music_grid.get("grid_trusted") and music_grid.get("beats_t")
        )
        if trustworthy and music_grid is not None and fps > 0:
            # 拍格先量化到成片帧格（配乐时间轴），再减起点偏移；目标剪点落在帧边界上
            for b in music_grid["beats_t"]:
                q = round(float(b) * fps) / fps - shift
                if q >= 0 and (not film_beats or q > film_beats[-1] + 1e-9):
                    film_beats.append(round(q, 6))
        else:
            from cutlens.beats import compute_beats_from_file

            music_beats = compute_beats_from_file(str(music))["beats_t"]
            film_beats = [round(b - shift, 3) for b in music_beats if b - shift >= 0]
        music_offset = shift

        def _seg_src_duration(seg: Segment) -> float:
            key = seg.video or default_video_id
            return src_of(key)[1].duration if key else 0.0

        music_log: list[dict[str, Any]] = []
        moved = _snap_segments_to_film_beats(
            segments,
            film_beats,
            _seg_src_duration,
            log=music_log,
            start_time=head_offset,
        )
        snaps.extend(music_log)
        _emit_event(
            ev,
            "render.snap_beats",
            f"按配乐节拍吸附 {moved} 刀（配乐起点偏移 {shift:g}s，可用节拍 {len(film_beats)} 个）",
            detail={
                "moved": moved,
                "beats": len(film_beats),
                "offset": shift,
                "source": "music",
            },
        )

    beat_for_source = snap_beats and not use_music_beats
    if beat_for_source or snap_motion:
        orig_bounds = [(s.start_t, s.end_t) for s in segments]
        attempted: dict[tuple[int, str], dict[str, float]] = {}
        for i, seg in enumerate(segments):
            seg_video = seg.video or default_video_id
            if seg_video is None:
                continue
            _, _, seg_audio = src_of(seg_video)
            orig = orig_bounds[i]
            cand_start = _snap_point(seg.start_t, seg_video, beat_for_source, seg_audio)
            cand_end = _snap_point(seg.end_t, seg_video, beat_for_source, seg_audio)
            seg.start_t, seg.end_t = cand_start, cand_end
            if cand_start != orig[0]:
                attempted[(i + 1, "start")] = {
                    "before": orig[0],
                    "candidate": cand_start,
                }
            if cand_end != orig[1]:
                attempted[(i + 1, "end")] = {"before": orig[1], "candidate": cand_end}
            if seg.end_t - seg.start_t < 0.05:
                seg.start_t, seg.end_t = orig
                _emit_event(
                    ev,
                    "render.snap_skip",
                    f"段 {i + 1} 吸附会吸成负段长，保持原剪点",
                    level="warn",
                )
            elif (seg.start_t, seg.end_t) != orig:
                _emit_event(
                    ev,
                    "render.snap",
                    f"段 {i + 1} 剪点吸附 {orig[0]:.2f}~{orig[1]:.2f}s → "
                    f"{seg.start_t:.2f}~{seg.end_t:.2f}s",
                    detail={"from": list(orig), "to": [seg.start_t, seg.end_t]},
                )
        for i in range(len(segments) - 1):
            a, b = segments[i], segments[i + 1]
            same_src = (a.video or default_video_id) == (
                b.video or default_video_id
            )
            was_contiguous = abs(orig_bounds[i][1] - orig_bounds[i + 1][0]) < 1e-6
            if same_src and was_contiguous and abs(a.end_t - b.start_t) > 1e-6:
                a.end_t = b.start_t
                if a.end_t - a.start_t < 0.05:
                    a.start_t, a.end_t = orig_bounds[i]
                    b.start_t, b.end_t = orig_bounds[i + 1]
                else:
                    _emit_event(
                        ev,
                        "render.snap_link",
                        f"段 {i + 1}/{i + 2} 首尾联动对齐 → {a.end_t:.2f}s",
                    )
        # 尝试过吸附的刀位 → 按最终结果判状态（成功 / 越界或联动回退=放弃）
        for i, seg in enumerate(segments):
            o = orig_bounds[i]
            for cut, orig_t, final_t in (
                ("start", o[0], seg.start_t),
                ("end", o[1], seg.end_t),
            ):
                att = attempted.get((i + 1, cut))
                if abs(final_t - orig_t) <= 1e-9:
                    if att is None:
                        continue
                    snaps.append(
                        {
                            "seg": i + 1,
                            "cut": cut,
                            "before": round(orig_t, 3),
                            "candidate": round(att["candidate"], 3),
                            "after": round(orig_t, 3),
                            "shift": 0.0,
                            "candidate_shift": round(att["candidate"] - orig_t, 3),
                            "status": "abandoned",
                            "reason": "吸附后段长不足/越界或联动回退，放弃吸附（保持原剪点）",
                        }
                    )
                else:
                    cand = att["candidate"] if att is not None else final_t
                    snaps.append(
                        {
                            "seg": i + 1,
                            "cut": cut,
                            "before": round(orig_t, 3),
                            "candidate": round(cand, 3),
                            "after": round(final_t, 3),
                            "shift": round(final_t - orig_t, 3),
                            "candidate_shift": round(cand - orig_t, 3),
                            "status": "snapped",
                            "reason": "snap" if att is not None else "linkage",
                        }
                    )
    return {
        "snaps": snaps,
        "film_beats": film_beats,
        "music_offset": music_offset,
        "music_grid": music_grid,
    }


def _clamp_segments(
    segments: list[Segment],
    *,
    default_video_id: str | None,
    src_of: Any,
    ev: EventStore | None,
) -> None:
    """段尾超出源片长时截到片长（与渲染共用，dry-run 也走这里）。"""
    for i, seg in enumerate(segments):
        key = seg.video or default_video_id
        if key is None:
            continue
        _, info, _ = src_of(key)
        if seg.end_t > info.duration + 0.05:
            _emit_event(
                ev,
                "render.clamp",
                f"段 {i + 1} 超出片长，截到 {info.duration:.2f}s",
                level="warn",
            )
            seg.end_t = info.duration


def _rounded_head_black(black_head: float, fps: float) -> float:
    """片头黑屏按帧取整后的时长（与黑头 part 实际帧数一致）；无黑头返回 0。"""
    if black_head <= 0 or fps <= 0:
        return 0.0
    return max(1, round(black_head * fps)) / fps


def _plan_frame_schedule(durations: list[float], fps: float, compensate: bool) -> list[int]:
    """给每个成片 part 分配整数帧数（每段至少 1 帧）。

    compensate=False：逐段独立 round(d*fps)，误差逐段独立、随段数累积；
    compensate=True：累积帧格取整，第 k 个 part 的结束落在 round(Σd*fps)/fps，
    每一刀相对请求剪点的偏差 ≤ 半帧，不随段数/时长累积。
    """
    frames: list[int] = []
    if not compensate:
        for d in durations:
            frames.append(max(1, round(max(0.0, d) * fps)))
        return frames
    cum = 0.0
    prev = 0
    for d in durations:
        cum += max(0.0, d)
        target = max(prev + 1, round(cum * fps))
        frames.append(target - prev)
        prev = target
    return frames


def _build_parts(
    requested: list[tuple[str, float]], fps: float, compensate: bool
) -> list[dict[str, Any]]:
    """把 [(type, 请求时长)] 变成带整数帧数的 parts（dry-run 与渲染共用，保证同源）。"""
    frames_list = _plan_frame_schedule([d for _, d in requested], fps, compensate)
    parts: list[dict[str, Any]] = []
    for (ptype, req), fr in zip(requested, frames_list, strict=True):
        actual = fr / fps
        parts.append(
            {
                "type": ptype,
                "dur": round(actual, 6),
                "requested_dur": round(req, 6),
                "actual_dur": round(actual, 6),
                "frames": fr,
                "delta_ms": round((actual - req) * 1000.0, 1),
            }
        )
    return parts


def _plan_film_jobs(
    segments: list[Segment],
    *,
    ws: Workspace | None,
    default_video_id: str | None,
    transition_duration: float,
    black_tail: float,
    fps: float,
    compensate: bool,
    plan_dir: Path | None,
    black_head: float = 0.0,
    video_ids: list[str | None] | None = None,
) -> dict[str, Any]:
    """统一成片编排：片头黑屏/重叠转场/段内特效/旧版插入转场/黑尾 → jobs + parts + 元数据。

    render_plan 与 dry_run_plan 共用这一份时间线分配（帧数、源时间窗口、转场重叠区间），
    保证 dry-run 预计时长/parts/剪点与实际成片 cuts.json 同源。
    parts 携带 additive 源信息字段（seg: video_id/src_in/src_out；overlap/transition:
    a_*/b_*；black: pos），供下游 qc 音频核对。
    """
    if fps <= 0:
        raise PlanError("成片帧率必须大于 0")
    n = len(segments)
    resolved_video_ids: list[str | None] = [None] * n
    if video_ids is not None:
        for i in range(n):
            if i < len(video_ids) and video_ids[i] is not None:
                resolved_video_ids[i] = str(video_ids[i])
    elif ws is not None:
        try:
            meta_index = FrameIndex(ws)
            for i, seg in enumerate(segments):
                key = seg.video or default_video_id
                if not key:
                    continue
                try:
                    resolved_video_ids[i] = meta_index.resolve_video(key)
                except KeyError:
                    resolved_video_ids[i] = None
        except Exception:  # noqa: BLE001 - 元数据解析失败不阻断时间线规划
            resolved_video_ids = [None] * n
    lengths = [max(0.0, s.end_t - s.start_t) for s in segments]
    main_durs: list[float] = []
    for i, seg in enumerate(segments):
        eff = lengths[i]
        if eff <= 0:
            raise PlanError(f"段 {i + 1} 时长必须大于 0")
        prev_spec = segments[i - 1].overlap_after if i > 0 else None
        prev_ov = prev_spec.overlap if prev_spec is not None else 0.0
        next_ov = seg.overlap_after.overlap if seg.overlap_after is not None else 0.0
        if seg.overlap_after is not None and i == n - 1:
            raise PlanError(
                f"段 {i + 1} 的 transition_after 是重叠转场，但最后一段之后没有下一段可重叠；"
                "请去掉该重叠或在其后再加一段"
            )
        main_dur = eff - prev_ov - next_ov
        main_durs.append(main_dur)
        if main_dur <= 0:
            raise PlanError(
                f"段 {i + 1} 时长 {eff:g}s 不够重叠：与上一段重叠 {prev_ov:g}s + "
                f"与下一段重叠 {next_ov:g}s，主区间 {main_dur:g}s 必须大于 0"
            )
        if main_dur * fps < 1.0 - 1e-9:
            raise PlanError(
                f"段 {i + 1} 主区间只有 {main_dur:.4f}s，在 {fps:g}fps 下不足 1 帧；请减小 overlap"
            )
        for tag, ov_sec in (("与上一段重叠", prev_ov), ("与下一段重叠", next_ov)):
            if ov_sec > 0 and ov_sec * fps < 1.0 - 1e-9:
                raise PlanError(
                    f"段 {i + 1} {tag} {ov_sec:g}s 在 {fps:g}fps 下不足 1 帧；请至少设 "
                    f"{1.0 / fps:.4f}s（1 帧）"
                )
        if seg.matte is not None and seg.effects:
            raise PlanError(
                f"段 {i + 1} 不能同时使用 matte 与 effects：请拆成单独段或先去掉其中一个"
            )
        if (prev_ov > 0 or next_ov > 0) and seg.matte is not None:
            raise PlanError(
                f"段 {i + 1} 使用 matte 抠像，暂不支持同时参与重叠转场；"
                "请把重叠放在非 matte 段，或改用旧版转场素材 id"
            )
        for j, se in enumerate(seg.effects):
            end = eff if se.end_t is None else se.end_t
            where = f"段 {i + 1} effects[{j + 1}]"
            if se.start_t >= eff:
                raise PlanError(
                    f"{where} 起点 {se.start_t:g}s 超出段时长 {eff:g}s"
                    "（effects 的 start_t/end_t 相对该段源入点，不是成片全局时间）"
                )
            if end > eff + 1e-6:
                raise PlanError(
                    f"{where} 终点 {end:g}s 超出段时长 {eff:g}s"
                    "（end_t 省略则默认到段尾）"
                )
            try:
                check_effect_available(
                    se.effect, plan_dir, kind="segment", what=where
                )
            except EffectError as e:
                raise PlanError(str(e)) from e
        if seg.overlap_after is not None:
            try:
                check_effect_available(
                    seg.overlap_after.effect,
                    plan_dir,
                    kind="transition",
                    what=f"段 {i + 1} transition_after",
                )
            except EffectError as e:
                raise PlanError(str(e)) from e

    jobs: list[dict[str, Any]] = []
    legacy_assets: dict[int, Any] = {}
    missing_transitions: list[int] = []
    if black_head > 0:
        jobs.append({"type": "black", "pos": "head", "dur": black_head})
    for i, seg in enumerate(segments):
        eff = lengths[i]
        jobs.append({"type": "seg", "dur": main_durs[i], "seg_index": i})
        if seg.overlap_after is not None:
            jobs.append(
                {
                    "type": "overlap",
                    "dur": seg.overlap_after.overlap,
                    "after_segment": i,
                    "before_segment": i + 1,
                    "spec": seg.overlap_after,
                }
            )
        elif seg.transition_after:
            asset = get_asset(ws, seg.transition_after) if ws is not None else None
            if asset is not None and Path(str(asset.path)).is_file():
                legacy_assets[i] = asset
                jobs.append(
                    {
                        "type": "transition",
                        "dur": min(float(transition_duration), max(0.2, eff)),
                        "after_segment": i,
                        "asset": asset,
                    }
                )
            else:
                legacy_assets[i] = None
                missing_transitions.append(i)
    if black_tail > 0:
        jobs.append({"type": "black", "pos": "tail", "dur": black_tail})

    requested: list[tuple[str, float]] = [(str(j["type"]), float(j["dur"])) for j in jobs]
    parts = _build_parts(requested, fps, compensate)
    for k, (j, p) in enumerate(zip(jobs, parts, strict=True)):
        j["frames"] = int(p["frames"])
        j["part_index"] = k
    start_frame: list[int] = []
    cum = 0
    for j in jobs:
        start_frame.append(cum)
        cum += int(j["frames"])

    seg_job_idx = {int(j["seg_index"]): k for k, j in enumerate(jobs) if j["type"] == "seg"}
    ov_job_by_after = {
        int(j["after_segment"]): k for k, j in enumerate(jobs) if j["type"] == "overlap"
    }
    seg_src_start: dict[int, float] = {}
    seg_src_end: dict[int, float] = {}
    for i in range(n):
        k = seg_job_idx[i]
        j = jobs[k]
        head = int(jobs[ov_job_by_after[i - 1]]["frames"]) if i > 0 and (i - 1) in ov_job_by_after else 0
        tail = int(jobs[ov_job_by_after[i]]["frames"]) if i in ov_job_by_after else 0
        src_start = segments[i].start_t + head / fps
        src_end = src_start + int(j["frames"]) / fps
        j.update(
            {
                "head_frames": head,
                "tail_frames": tail,
                "local_frames": head + int(j["frames"]) + tail,
                "src_start": src_start,
                "src_end": src_end,
                "out_start": start_frame[k] / fps,
                "effects": [],
            }
        )
        seg_src_start[i] = src_start
        seg_src_end[i] = src_end

    overlaps_meta: list[dict[str, Any]] = []
    for i in range(n):
        if i not in ov_job_by_after:
            continue
        k = ov_job_by_after[i]
        j = jobs[k]
        seg = segments[i]
        assert seg.overlap_after is not None
        # A 的尾窗口紧接其主区间之后；B 的头窗口从 B 段源入点开始（与主区间首尾相接）
        a_src = seg_src_end[i]
        b_src = segments[i + 1].start_t
        j.update({"a_src_start": a_src, "b_src_start": b_src})
        fr = int(j["frames"])
        start_out = start_frame[k] / fps
        overlaps_meta.append(
            {
                "index": len(overlaps_meta) + 1,
                "after_segment": i + 1,
                "before_segment": i + 2,
                "overlap": round(seg.overlap_after.overlap, 6),
                "frames": fr,
                "duration": round(fr / fps, 6),
                "start_t": round(start_out, 3),
                "end_t": round(start_out + fr / fps, 3),
                "start_frame": start_frame[k],
                "end_frame": start_frame[k] + fr,
                "a_src_start": round(a_src, 3),
                "b_src_start": round(b_src, 3),
                "effect": seg.overlap_after.effect.to_dict(),
            }
        )

    effects_meta: list[dict[str, Any]] = []
    for i, seg in enumerate(segments):
        if not seg.effects:
            continue
        k = seg_job_idx[i]
        j = jobs[k]
        main_frames = int(j["frames"])
        head_frames = int(j.get("head_frames", 0))
        tail_frames = int(j.get("tail_frames", 0))
        total_frames = int(j.get("local_frames", head_frames + main_frames + tail_frames))
        # 段局部帧号相对该段源入点：头部重叠占 [0, head)，主区间随后，尾部重叠在最后
        base_out_frame = start_frame[k] - head_frames
        eff_plans: list[dict[str, Any]] = []
        for eidx, se in enumerate(seg.effects):
            where = f"段 {i + 1} effects[{eidx + 1}]"
            f0 = round(se.start_t * fps)
            if se.end_t is None:
                f1 = total_frames
            else:
                f1 = round(se.end_t * fps)
                if f1 > total_frames and se.end_t <= lengths[i] + 1e-6:
                    f1 = total_frames  # 累积取整可能让本地取整比段总帧数多 1 帧
            if f0 >= total_frames:
                if head_frames == 0 and tail_frames == 0:
                    raise PlanError(
                        f"{where} 起点 {se.start_t:g}s 超出可渲染帧范围（主区间 {main_frames} 帧 @ {fps:g}fps）"
                    )
                raise PlanError(
                    f"{where} 起点 {se.start_t:g}s 超出可渲染帧范围（段共 {total_frames} 帧："
                    f"头 {head_frames} + 主 {main_frames} + 尾 {tail_frames} @ {fps:g}fps）"
                )
            f1 = min(f1, total_frames)
            if f1 <= f0:
                raise PlanError(f"{where} 有效帧区间为空，请让 end_t-start_t 至少 1 帧")
            eff_plans.append(
                {
                    "effect": se.effect,
                    "index": eidx,
                    "start_frame": f0,
                    "end_frame": f1,
                    "start_t": se.start_t,
                    "end_t": se.end_t,
                }
            )
            effects_meta.append(
                {
                    "segment": i + 1,
                    "index": eidx + 1,
                    "effect": se.effect.to_dict(),
                    "start_t": round(se.start_t, 3),
                    "end_t": round((lengths[i] if se.end_t is None else se.end_t), 3),
                    "frame_range": [f0, f1],
                    "frames": f1 - f0,
                    "out_start_t": round((base_out_frame + f0) / fps, 3),
                    "out_end_t": round((base_out_frame + f1) / fps, 3),
                }
            )
        j["effects"] = eff_plans

    # 重叠转场两侧段内效果：A 尾窗口对应 A 的局部帧 [head+main, ...)，B 头窗口对应 B 的 [0, head)
    for i in range(n):
        if i not in ov_job_by_after:
            continue
        j = jobs[ov_job_by_after[i]]
        job_a = jobs[seg_job_idx[i]]
        job_b = jobs[seg_job_idx[i + 1]]
        j["effects_a"] = job_a["effects"]
        j["a_effect_offset"] = int(job_a.get("head_frames", 0)) + int(job_a["frames"])
        j["a_segment_frames"] = int(job_a.get("local_frames", 0))
        j["effects_b"] = job_b["effects"]
        j["b_effect_offset"] = 0
        j["b_segment_frames"] = int(job_b.get("local_frames", 0))

    # additive 源信息：供 qc 按成片 parts 对回源音频/源画面
    for j, p in zip(jobs, parts, strict=True):
        jtype = str(j["type"])
        if jtype == "black":
            p["pos"] = str(j.get("pos", "tail"))
        elif jtype == "seg":
            idx = int(j["seg_index"])
            p["video_id"] = resolved_video_ids[idx] if 0 <= idx < n else None
            p["src_in"] = round(float(j["src_start"]), 6)
            p["src_out"] = round(float(j["src_end"]), 6)
        elif jtype == "overlap":
            a_idx = int(j["after_segment"])
            b_idx = int(j["before_segment"])
            fr_dur = int(j["frames"]) / fps
            a_in = float(j["a_src_start"])
            b_in = float(j["b_src_start"])
            p["a_video_id"] = resolved_video_ids[a_idx] if 0 <= a_idx < n else None
            p["a_src_in"] = round(a_in, 6)
            p["a_src_out"] = round(a_in + fr_dur, 6)
            p["b_video_id"] = resolved_video_ids[b_idx] if 0 <= b_idx < n else None
            p["b_src_in"] = round(b_in, 6)
            p["b_src_out"] = round(b_in + fr_dur, 6)
        elif jtype == "transition":
            asset = j.get("asset")
            fr_dur = int(j["frames"]) / fps
            p["a_video_id"] = str(getattr(asset, "id", "") or "") or None
            p["a_src_in"] = 0.0
            p["a_src_out"] = round(fr_dur, 6)
            p["b_video_id"] = None
            p["b_src_in"] = None
            p["b_src_out"] = None

    return {
        "jobs": jobs,
        "requested": requested,
        "parts": parts,
        "seg_job_idx": seg_job_idx,
        "overlaps": overlaps_meta,
        "effects": effects_meta,
        "legacy_assets": legacy_assets,
        "missing_transitions": missing_transitions,
        "total_frames": cum,
        "start_frame": start_frame,
    }


INTERNAL_CUT_EPS = 0.001
SEAM_FRAME_FPS_FALLBACK = 25.0


def _workspace_source_scene_cuts(ws: Workspace, video_id: str) -> list[float]:
    """工作区源片快切点（scene_cuts 缓存/按需检测）；工作区或镜头数据不可用时返回空列表。"""
    try:
        from cutlens.scenes import get_scene_cuts

        raw_cuts = get_scene_cuts(ws, video_id)
    except Exception:  # noqa: BLE001 - 工作区/镜头数据不可用不阻断渲染与预检
        return []
    out: list[float] = []
    for raw in raw_cuts:
        try:
            t = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(t) and t > 0:
            out.append(round(t, 3))
    return sorted(set(out))


def _collect_internal_cuts(
    ws: Workspace | None,
    segments: list[Segment],
    video_ids: list[str | None],
    film: dict[str, Any] | None,
    fps: float,
) -> list[dict[str, Any]]:
    """保留段源区间内的源片快切点 → 成片时间映射（segment 1-based / out_t / source_t，按 out_t 排序）。

    映射与 `_plan_film_jobs` 的源/成片时间线性对齐（含重叠转场头尾窗）；
    快切点严格落在段源区间内（不含段首尾边界本身）才计入。
    """
    if ws is None or film is None or fps <= 0:
        return []
    jobs = film.get("jobs") or []
    seg_job_idx = film.get("seg_job_idx") or {}
    scene_cache: dict[str, list[float]] = {}
    rows: list[dict[str, Any]] = []
    for i, seg in enumerate(segments):
        vid = video_ids[i] if i < len(video_ids) else None
        if not vid:
            continue
        if vid not in scene_cache:
            scene_cache[vid] = _workspace_source_scene_cuts(ws, vid)
        cuts = scene_cache[vid]
        if not cuts:
            continue
        k = seg_job_idx.get(i)
        if k is None or k < 0 or k >= len(jobs):
            continue
        job = jobs[k]
        if job.get("type") != "seg":
            continue
        out_start = float(job.get("out_start", 0.0))
        src_start = float(job.get("src_start", seg.start_t))
        lo = float(seg.start_t) + INTERNAL_CUT_EPS
        hi = float(seg.end_t) - INTERNAL_CUT_EPS
        for cut_t in cuts:
            if lo < cut_t < hi:
                rows.append(
                    {
                        "segment": i + 1,
                        "out_t": round(out_start + (cut_t - src_start), 3),
                        "source_t": round(cut_t, 3),
                    }
                )
    rows.sort(key=lambda r: (r["out_t"], r["segment"], r["source_t"]))
    return rows


def _boundary_probe_time_last(
    src_end: float, seg_start: float, src_fps: float, fps: float
) -> float:
    rate = src_fps if src_fps > 0 else (fps if fps > 0 else SEAM_FRAME_FPS_FALLBACK)
    t = max(src_end - 1.0 / rate - 0.001, seg_start)
    return math.floor(max(0.0, t) * 1000.0) / 1000.0


def _boundary_probe_time_first(src_start: float) -> float:
    return math.ceil(max(0.0, src_start) * 1000.0 - 1e-6) / 1000.0


def _detect_soft_seams(
    segments: list[Segment],
    src_infos: list[dict[str, Any] | None],
    film: dict[str, Any],
    fps: float,
) -> tuple[list[dict[str, Any]], str | None]:
    """相邻硬接缝（seg→seg）两侧源边界单帧的视觉差；低于 qc 硬切阈值标为疑似软跳切。

    只探测接缝边界单帧（不整片解码）；任一帧探测失败返回空列表 + 警告原因。
    """
    from cutlens.qc import DEFAULT_CUT_MIN_DIFF, gray_frame_diff, probe_gray_frame

    jobs = film.get("jobs") or []
    seg_job_idx = film.get("seg_job_idx") or {}
    frame_cache: dict[tuple[str, int], Any] = {}

    def _frame(path: Path, t: float) -> Any:
        key = (str(path), round(t * 1000.0))
        if key not in frame_cache:
            try:
                frame_cache[key] = probe_gray_frame(path, t)
            except Exception:  # noqa: BLE001 - 单帧探测失败按不可探测处理
                frame_cache[key] = None
        return frame_cache[key]

    seams: list[dict[str, Any]] = []
    for i in range(len(segments) - 1):
        k_cur = seg_job_idx.get(i)
        k_nxt = seg_job_idx.get(i + 1)
        if k_cur is None or k_nxt is None or k_nxt != k_cur + 1:
            continue
        job_a = jobs[k_cur]
        job_b = jobs[k_nxt]
        info_a = src_infos[i] if i < len(src_infos) else None
        info_b = src_infos[i + 1] if i + 1 < len(src_infos) else None
        if not info_a or not info_b:
            return [], (
                f"无法探测段 {i + 1}→段 {i + 2} 边界帧（缺源信息），已跳过软接缝预检"
            )
        left_t = _boundary_probe_time_last(
            float(job_a.get("src_end", segments[i].end_t)),
            float(segments[i].start_t),
            float(info_a.get("fps") or 0.0),
            fps,
        )
        right_t = _boundary_probe_time_first(
            float(job_b.get("src_start", segments[i + 1].start_t))
        )
        frame_a = _frame(Path(str(info_a["path"])), left_t)
        frame_b = _frame(Path(str(info_b["path"])), right_t)
        if frame_a is None or frame_b is None:
            return [], (
                f"无法探测段 {i + 1}→段 {i + 2} 边界帧，已跳过软接缝预检"
                "（确认源文件可读且 ffmpeg 可用）"
            )
        diff = gray_frame_diff(frame_a, frame_b)
        soft = diff < DEFAULT_CUT_MIN_DIFF
        seam: dict[str, Any] = {
            "out_t": round(float(job_b.get("out_start", 0.0)), 3),
            "after_segment": i + 1,
            "before_segment": i + 2,
            "left_source_t": round(left_t, 3),
            "right_source_t": round(right_t, 3),
            "diff": round(diff, 4),
            "threshold": DEFAULT_CUT_MIN_DIFF,
            "soft": soft,
        }
        if soft:
            seam["hint"] = (
                f"段 {i + 1}→段 {i + 2} 接缝视觉差 {diff:.3f} < {DEFAULT_CUT_MIN_DIFF:g}，"
                "成片可能检不出硬切（qc EXPECTED_CUT_MISSING）而像未剪断的软跳切："
                "换差异更大的入出点，或加转场/重叠"
            )
        seams.append(seam)
    return seams, None


def _build_qc_preflight(
    segments: list[Segment],
    src_infos: list[dict[str, Any] | None],
    film: dict[str, Any] | None,
    fps: float,
    internal_cuts: list[dict[str, Any]],
) -> dict[str, Any]:
    warnings: list[str] = []
    soft_seams: list[dict[str, Any]] = []
    if film is not None and fps > 0:
        soft_seams, probe_warning = _detect_soft_seams(
            segments, src_infos, film, fps
        )
        if probe_warning:
            warnings.append(probe_warning)
        for seam in soft_seams:
            if seam.get("soft"):
                warnings.append(
                    f"软接缝：段 {seam['after_segment']}→段 {seam['before_segment']} "
                    f"@成片 {seam['out_t']:.2f}s 视觉差 {seam['diff']:.3f}"
                    f"（{seam.get('hint', '')}）"
                )
    return {
        "internal_cuts": internal_cuts,
        "soft_seams": soft_seams,
        "warnings": warnings,
    }


def _nearest_beat(t: float, beats: list[float]) -> tuple[float | None, float | None]:
    if not beats:
        return None, None
    b = min(beats, key=lambda x: abs(x - t))
    return round(b, 3), round((t - b) * 1000.0, 1)


def _compact_music_grid(mg: dict[str, Any] | None) -> dict[str, Any] | None:
    if not mg:
        return None
    keys = (
        "bpm",
        "bpm_conf",
        "bpm_conf_score",
        "grid_t",
        "bar_t",
        "first_beat_t",
        "beat_source",
        "grid_trusted",
        "beats_t",
        "warnings",
    )
    return {k: mg.get(k) for k in keys}


def _build_cut_timeline(
    requested: list[tuple[str, float]],
    parts: list[dict[str, Any]],
    fps: float,
    *,
    music_grid: dict[str, Any] | None = None,
    music_offset: float = 0.0,
    compensate: bool = False,
) -> dict[str, Any]:
    """成片时间轴：实际接缝 / 请求接缝 / 逐刀请求→实剪偏差 / 配乐拍点误差。

    cuts_fixed：开启帧补偿时，相对「逐段独立取整」改变了落点的刀数。
    """
    music_film_beats: list[float] = []
    if music_grid:
        for b in music_grid.get("beats_t") or []:
            t = round(float(b) - music_offset, 3)
            if t >= 0:
                music_film_beats.append(t)
    alt_frames = (
        _plan_frame_schedule([d for _, d in requested], fps, False)
        if compensate
        else []
    )
    alt_cum = 0
    seams_out: list[float] = []
    seams_planned: list[float] = []
    cuts: list[dict[str, Any]] = []
    abs_deltas: list[float] = []
    beat_errs: list[float] = []
    cum_frames = 0
    cum_req = 0.0
    seg_no = 0
    fixed_count = 0
    for j in range(len(parts) - 1):
        ptype = str(parts[j]["type"])
        if ptype == "seg":
            seg_no += 1
        cum_frames += int(parts[j]["frames"])
        cum_req += float(requested[j][1])
        actual_exact = cum_frames / fps
        seams_out.append(round(actual_exact, 3))
        seams_planned.append(round(cum_req, 3))
        if compensate:
            alt_cum += int(alt_frames[j])
        if ptype == "black":
            # 黑场结束边界不是内容硬切（此前会记成 segment:0 / after_type=black）
            continue
        delta_ms = round((actual_exact - cum_req) * 1000.0, 1)
        abs_deltas.append(abs(actual_exact - cum_req))
        comp_fixed = bool(compensate and alt_cum != cum_frames)
        if comp_fixed:
            fixed_count += 1
        nearest, beat_err = _nearest_beat(actual_exact, music_film_beats)
        if beat_err is not None:
            beat_errs.append(abs(beat_err))
        cuts.append(
            {
                "index": j + 1,
                "after_part": j,
                "after_type": parts[j]["type"],
                "segment": seg_no,
                "requested_t": round(cum_req, 3),
                "actual_t": round(actual_exact, 3),
                "delta_ms": delta_ms,
                "nearest_beat_t": nearest,
                "beat_err_ms": beat_err,
                "comp_fixed": comp_fixed,
            }
        )
    n = len(cuts)
    stats = {
        "cuts": n,
        "max_abs_delta_ms": round(max(abs_deltas) * 1000.0, 1) if abs_deltas else 0.0,
        "mean_abs_delta_ms": round(sum(abs_deltas) / n * 1000.0, 1) if n else 0.0,
        "max_abs_beat_err_ms": round(max(beat_errs), 1) if beat_errs else None,
        "mean_abs_beat_err_ms": (
            round(sum(beat_errs) / len(beat_errs), 1) if beat_errs else None
        ),
    }
    return {
        "seams_out": seams_out,
        "seams_planned": seams_planned,
        "cuts": cuts,
        "cuts_fixed": fixed_count,
        "cut_stats": stats,
    }


def _probe_frames(path: Path) -> int | None:
    """用 ffprobe 取视频流实际帧数；nb_frames 缺失时回退逐包计数。"""
    _, ffprobe = require_ffmpeg()

    def _stream_entry(entries: str, extra: list[str]) -> dict[str, Any] | None:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                entries,
                "-of",
                "json",
                *extra,
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            return None
        try:
            data = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError:
            return None
        streams = data.get("streams") or []
        if streams and isinstance(streams[0], dict):
            return streams[0]
        return None

    st = _stream_entry("stream=nb_frames", [])
    val = st.get("nb_frames") if st else None
    if isinstance(val, str) and val.isdigit():
        return int(val)
    st = _stream_entry("stream=nb_read_packets", ["-count_packets"])
    val = st.get("nb_read_packets") if st else None
    if isinstance(val, str) and val.isdigit():
        return int(val)
    return None


SEAM_FADE_SEC = 0.05
AUDIO_NORM_MIN_JUMP_DB = 1.0
AUDIO_NORM_MAX_ATTEN_DB = 24.0
AUDIO_NORM_RAMP_IN_SEC = 0.35
AUDIO_NORM_RAMP_OUT_SEC = 0.45


def _normalize_film_audio(
    audio_path: Path,
    parts: list[dict[str, Any]],
    *,
    duration: float | None = None,
) -> int:
    """跨段响度对齐（默认温和版）：只压较响一侧的接缝边界，不压整段/不碰 BGM。

    以 flow-check 同一套取样窗（接缝前 0.25s / 后段起点 +0.05s 起 0.25s）测两侧 RMS；
    差 >1dB 时把较响一侧的窗口用 ffmpeg 音量包络平滑压到较静一侧的水平：
    - 右侧更响：段首压到目标并保持约 0.30s，再用 0.45s 缓升回原音量；
    - 左侧更响：接缝前 0.35s 缓降，窗口内保持到接缝。
    仅在原声轨上执行（在 BGM 混入/替换之前），所以 --music-replace 时 BGM 不被压。
    成片管线里 audio_path 是拼接后的无损 WAV，输出仍为 PCM（不引入额外 AAC 代）。
    返回实际调整的接缝数。
    """
    from cutlens.flowcheck import rms_at

    seg_spans: list[tuple[float, float, bool]] = []
    acc = 0.0
    pending_overlap = False
    for part in parts:
        dur = max(0.0, float(part.get("dur") or 0.0))
        if part.get("type") == "seg":
            seg_spans.append((acc, acc + dur, pending_overlap))
            pending_overlap = False
        elif part.get("type") == "overlap":
            pending_overlap = True
        acc += dur
    if len(seg_spans) < 2:
        return 0

    events: list[tuple[float, float, float, float]] = []
    adjusted = 0
    for k in range(len(seg_spans) - 1):
        boundary = seg_spans[k][1]
        next_start, next_after_overlap = seg_spans[k + 1][0], seg_spans[k + 1][2]
        if next_after_overlap:
            # 重叠窗已由转场合成 + 音频交叉淡化处理，跳过跨重叠的响度包络
            continue
        l0 = max(0.0, boundary - 0.3)
        left = rms_at(audio_path, l0, 0.25)
        right = rms_at(audio_path, next_start + 0.05, 0.25)
        if left <= 1e-5 or right <= 1e-5:
            continue
        ldb = 20 * math.log10(left)
        rdb = 20 * math.log10(right)
        delta = rdb - ldb
        if abs(delta) <= AUDIO_NORM_MIN_JUMP_DB:
            continue
        adjusted += 1
        if delta > 0:
            g = max(-AUDIO_NORM_MAX_ATTEN_DB, ldb - rdb)
            t_e = next_start + 0.05 + 0.25
            events.append((next_start, g, t_e, g))
            events.append((t_e, g, t_e + AUDIO_NORM_RAMP_OUT_SEC, 0.0))
        else:
            g = max(-AUDIO_NORM_MAX_ATTEN_DB, rdb - ldb)
            t_a = max(0.0, l0 - AUDIO_NORM_RAMP_IN_SEC)
            if l0 > t_a:
                events.append((t_a, 0.0, l0, g))
            events.append((l0, g, boundary, g))
    if not events:
        return 0

    terms: list[str] = []
    for t0, db0, t1, db1 in events:
        if t1 <= t0:
            continue
        if db1 == db0:
            terms.append(f"if(between(t,{t0:.4f},{t1:.4f}),{db0:.3f},0)")
        else:
            span = t1 - t0
            terms.append(
                f"if(between(t,{t0:.4f},{t1:.4f}),"
                f"{db0:.3f}+({db1:.3f}-{db0:.3f})*(t-{t0:.4f})/{span:.4f},0)"
            )
    expr = "pow(10,(" + "+".join(terms) + ")/20)"
    ffmpeg, _ = require_ffmpeg()
    if duration is not None:
        film_dur = float(duration)
    else:
        try:
            film_dur = probe_video(audio_path).duration
        except Exception:  # noqa: BLE001 - WAV 无视频流时按段时长回退
            film_dur = sum(max(0.0, float(p.get("dur") or 0.0)) for p in parts)
    tmp = audio_path.with_name(f"{audio_path.stem}_norm{audio_path.suffix}")
    try:
        _run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(audio_path),
                "-vn",
                # asetnsamples=64：volume 的 eval=frame 每帧才取值，细帧才能让 50ms 级包络准确
                "-af",
                f"asetnsamples=n=64:p=0,volume=volume='{expr}':eval=frame",
                "-c:a",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-t",
                f"{film_dur:.6f}",
                str(tmp),
            ],
            "响度均衡",
        )
        os.replace(tmp, audio_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return adjusted


def render_plan(
    ws: Workspace,
    plan: dict[str, Any],
    out_path: Path,
    *,
    transition_duration: float = 1.0,
    snap_beats: bool = False,
    snap_motion: bool = False,
    out_fps: float | None = None,
    fps_compensate: bool | None = None,
    music: Path | None = None,
    music_volume: float | str = MUSIC_VOLUME_DEFAULT,
    music_fade_in: float = 1.0,
    music_fade_out: float = 1.5,
    music_start: float = 0.0,
    music_replace: bool = False,
    music_duck: bool | None = None,
    music_duck_db: float | str | None = None,
    music_auto_gap_lu: float = MUSIC_AUTO_GAP_LU,
    music_auto_target_lufs: float = MUSIC_AUTO_REPLACE_LUFS,
    target_lufs: float | str | None = None,
    audio_normalize: bool = True,
    plan_path: Path | None = None,
    progress: Progress | None = None,
    subtitle_files: list[Path] | None = None,
    subtitle_cues: list[dict[str, Any]] | None = None,
    subtitle_style: dict[str, Any] | None = None,
    keep_work: bool = False,
) -> Path:
    volume_spec = parse_music_volume(music_volume)
    duck_db_val = normalize_music_duck_db(music_duck_db)
    duck_requested = resolve_music_duck(music_duck, volume_spec)
    target_lufs_val = normalize_target_lufs(target_lufs)
    ws.ensure()
    conn = ws.connect()
    try:
        ev = EventStore(conn)
        index = FrameIndex(ws)
        segments = _segments_of(plan)
        default_video_id: str | None = None
        if plan.get("video"):
            default_video_id = index.resolve_video(str(plan["video"]))

        src_cache: dict[str, tuple[Path, VideoInfo, bool]] = {}

        def _src_of(video_key: str) -> tuple[Path, VideoInfo, bool]:
            vid = index.resolve_video(video_key)
            if vid not in src_cache:
                row = index.get_video(vid)
                if row is None:
                    raise KeyError(f"视频未入索引：{video_key}")
                p = Path(str(row["path"]))
                src_cache[vid] = (p, probe_video(p), _probe_has_audio(p))
            return src_cache[vid]

        intent = str(plan.get("intent", ""))
        fade_out = float(plan.get("fade_out", 0) or 0)
        black_tail = float(plan.get("black_tail", 0.5 if fade_out > 0 else 0) or 0)
        fade_in = _parse_plan_seconds(plan, "fade_in")
        black_head = _parse_plan_seconds(plan, "black_head")
        # 默认温和响度均衡只作用原声轨；--music-replace 时原声会被整轨丢弃，直接跳过、不压 BGM
        apply_norm = bool(audio_normalize) and not music_replace
        audio_norm_info: dict[str, Any] = {
            "enabled": bool(audio_normalize),
            "applied": False,
            "music_replace": bool(music_replace),
            "seam_fade_ms": (
                round(SEAM_FADE_SEC * 1000) if apply_norm else 0
            ),
            "max_attenuation_db": AUDIO_NORM_MAX_ATTEN_DB,
            "seams_adjusted": 0,
            "skipped_reason": None,
        }
        if not audio_normalize:
            audio_norm_info["skipped_reason"] = "disabled（--no-audio-normalize）"
        elif music_replace:
            audio_norm_info["skipped_reason"] = "music-replace（BGM 替换原声，不压 BGM）"

        # 统一画布：按首个源定宽高，所有 part/转场/黑场一致（否则多源 concat 翻车）
        canvas: tuple[int, int] | None = None
        primary_fps = 0.0
        seg0 = segments[0].video or default_video_id if segments else None
        if seg0:
            _, info0, _ = _src_of(seg0)
            primary_fps = info0.fps
            cw = max(2, min(1280, info0.width)) // 2 * 2
            ch = max(2, round(info0.height * cw / max(1, info0.width))) // 2 * 2
            canvas = (cw, ch)

        # 成片帧率：默认跟主素材（≤30），别把 23.976/24fps 硬拉 30 用重复帧补（顿挫，用户体验官实测）
        if out_fps is None:
            render_fps = round(min(primary_fps, 30.0), 3) if primary_fps > 0 else 30.0
        else:
            render_fps = float(out_fps)
        if render_fps <= 0:
            raise PlanError("成片帧率必须大于 0")
        # 帧补偿默认只在 --fps auto（未显式指定 out_fps）时开启；显式 fps 保持旧行为，可用开关覆盖
        compensate = (out_fps is None) if fps_compensate is None else bool(fps_compensate)

        total = sum(s.end_t - s.start_t for s in segments)
        if progress is not None:
            progress.reset_timer()
            progress.notice(estimate_render_line(len(segments), total))
        ev.emit(
            "render.start",
            f"开始成片：{len(segments)} 段，计划净时长 {total:.1f}s"
            + (f"，意图「{intent}」" if intent else ""),
            detail={
                "segments": len(segments),
                "planned_duration": total,
                "intent": intent,
            },
        )
        head_black = _rounded_head_black(black_head, render_fps)
        snap_info = _apply_snapping(
            ws,
            index,
            segments,
            default_video_id=default_video_id,
            src_of=_src_of,
            ev=ev,
            snap_beats=snap_beats,
            snap_motion=snap_motion,
            music=music,
            music_start=music_start,
            fps=render_fps,
            head_offset=head_black,
        )
        _clamp_segments(
            segments,
            default_video_id=default_video_id,
            src_of=_src_of,
            ev=ev,
        )
        plan_dir = plan_path.parent if plan_path is not None else None
        seg_video_ids: list[str | None] = []
        for seg in segments:
            seg_key = seg.video or default_video_id
            if seg_key is None:
                seg_video_ids.append(None)
                continue
            try:
                seg_video_ids.append(index.resolve_video(seg_key))
            except KeyError:
                seg_video_ids.append(None)
        film = _plan_film_jobs(
            segments,
            ws=ws,
            default_video_id=default_video_id,
            transition_duration=transition_duration,
            black_tail=black_tail,
            fps=render_fps,
            compensate=compensate,
            plan_dir=plan_dir,
            black_head=head_black,
            video_ids=seg_video_ids,
        )
        internal_cuts = _collect_internal_cuts(
            ws, segments, seg_video_ids, film, render_fps
        )

        # matte 只读缓存：提前解析全部段，缺蒙版/背景非法在编码前就失败（不隐式下载/推理）
        resolved_mattes: dict[int, dict[str, Any]] = {}
        matte_missing: list[str] = []
        for i, seg in enumerate(segments):
            if seg.matte is None:
                continue
            seg_video = seg.video or default_video_id
            if seg_video is None:
                raise PlanError(f"段 {i + 1} 指定了 matte 但未指定 video")
            _src_path, src_info, _ = _src_of(seg_video)
            vid = index.resolve_video(seg_video)
            bg = None
            try:
                bg = resolve_background(seg.matte["background"])
            except MatteError as e:
                raise PlanError(f"段 {i + 1} 的 matte 背景无效：{e.message}") from e
            mres = find_cached_matte(
                ws,
                video_id=vid,
                info=src_info,
                targets=seg.matte["targets"],
                exclude=seg.matte["exclude"],
                model=seg.matte["model"],
                start_t=seg.start_t,
                end_t=seg.end_t,
            )
            if mres is None:
                cached = list_mattes(ws, video_id=vid)
                matte_missing.append(
                    _matte_missing_message(
                        i + 1,
                        vid,
                        seg.matte["target"],
                        ws,
                        cached,
                        targets=seg.matte["targets"],
                        exclude=seg.matte["exclude"],
                    )
                )
                continue
            resolved_mattes[i] = {
                "result": mres,
                "background": bg,
                "spec": seg.matte,
                "target": seg.matte["target"],
                "targets": seg.matte["targets"],
            }
        if matte_missing:
            raise PlanError(
                "成片所需的抠像蒙版未缓存：\n  " + "\n  ".join(matte_missing)
            )

        subtitle_cfg: dict[str, Any] | None = None
        try:
            subtitle_cfg = load_subtitle_config(
                plan,
                plan_path=plan_path,
                extra_files=subtitle_files,
                extra_cues=subtitle_cues,
                style_patch=subtitle_style,
            )
        except SubtitleError as e:
            detail = e.message + (f"（{e.hint}）" if e.hint else "")
            raise PlanError(f"字幕配置无效：{detail}") from e

        # 透明通道：仅支持单段 matte 直出（不经过 parts/concat，避免 alpha 丢失）
        transparent_problem = _transparent_plan_problem(
            segments=segments,
            backgrounds=[
                (i, str(r["background"].get("kind") or ""))
                for i, r in resolved_mattes.items()
            ],
            out_path=out_path,
            fade_out=fade_out,
            black_tail=black_tail,
            music=music,
            fade_in=fade_in,
            black_head=black_head,
        )
        if transparent_problem:
            raise PlanError(transparent_problem)
        if any(r["background"].get("kind") == "transparent" for r in resolved_mattes.values()):
            seg = segments[0]
            seg_video = seg.video or default_video_id
            if seg_video is None or canvas is None:
                raise PlanError("透明通道导出缺少有效视频/画布")
            source, _info, src_has_audio = _src_of(seg_video)
            mres = resolved_mattes[0]
            mlabel = matte_target_label(mres["targets"])
            trans_dur = max(0.0, seg.end_t - seg.start_t)
            sub_tmp = (
                tempfile.TemporaryDirectory(prefix="cutlens_subs_")
                if subtitle_cfg is not None
                else None
            )
            sub_meta: dict[str, Any] | None = None
            sub_overlays: list[dict[str, Any]] = []

            def _sub_progress(i: int, t: int) -> None:
                if progress is not None:
                    progress.update(f"渲染字幕 {i}/{t}…")

            try:
                if subtitle_cfg is not None and sub_tmp is not None:
                    if progress is not None:
                        progress.update("渲染字幕层…", force=True)
                    prep = render_subtitle_overlays(
                        subtitle_cfg,
                        canvas=canvas,
                        duration=trans_dur,
                        out_dir=Path(sub_tmp.name),
                        progress_cb=_sub_progress,
                    )
                    sub_meta = prep["meta"]
                    sub_overlays = prep["overlays"]
                    if sub_overlays:
                        ev.emit(
                            "render.subtitles",
                            f"烧录字幕 {sub_meta['rendered']}/{sub_meta['count']} 条"
                            f"（透明通道直出 · 字体 {sub_meta['style']['font']} · {sub_meta['style']['position']}）",
                            detail={
                                "count": sub_meta["count"],
                                "rendered": sub_meta["rendered"],
                                "files": sub_meta["files"],
                                "style": sub_meta["style"],
                                "transparent": True,
                            },
                        )
                    else:
                        ev.emit(
                            "render.subtitles",
                            f"字幕 {sub_meta['count']} 条：无有效可渲染条目（跳过叠加）",
                            level="warn",
                        )
                if progress is not None:
                    progress.update(
                        f"透明通道导出 1/1：[{source.name}] "
                        f"{seg.start_t:.2f}~{seg.end_t:.2f}s（{out_path.suffix.lower()}）",
                        force=True,
                    )
                ev.emit(
                    "render.segment",
                    f"切段 1/1：[{source.name}] {seg.start_t:.2f}s ~ {seg.end_t:.2f}s（透明通道直出）",
                    detail={
                        "start_t": seg.start_t,
                        "end_t": seg.end_t,
                        "reason": seg.reason,
                        "source": source.name,
                    },
                )
                ev.emit(
                    "render.matte",
                    f"段 1 套用抠像蒙版：目标「{mlabel}」（matte_id={mres['result']['matte_id']}）",
                    detail={
                        "segment": 1,
                        "matte_id": mres["result"]["matte_id"],
                        "target": mres["target"],
                        "targets": mres["targets"],
                        "transparent": True,
                    },
                )
                if progress is not None:
                    progress.update("透明通道编码：ProRes 4444 / VP9 alpha…", force=True)
                r_start = float(
                    (mres["result"].get("source_range") or {}).get("start") or 0.0
                )
                _run(
                    _encode_matte_cmd(
                        source,
                        seg.start_t,
                        seg.end_t,
                        out_path,
                        src_has_audio=src_has_audio,
                        mask_path=Path(str(mres["result"]["mask_path"])),
                        background=mres["background"],
                        fade_out=0.0,
                        seam_fade_in=0.0,
                        seam_fade_out=0.0,
                        canvas=canvas,
                        fps=render_fps,
                        matte=mres["spec"],
                        mask_start=max(0.0, seg.start_t - r_start),
                        subtitle_overlays=sub_overlays or None,
                    ),
                    "透明通道成片导出",
                )
                trans_lufs_info = _apply_target_lufs(out_path, target_lufs_val)
                if target_lufs_val is not None:
                    ev.emit(
                        "render.loudness",
                        _loudness_event_message(trans_lufs_info),
                        level="warn" if trans_lufs_info.get("warning") else "info",
                        detail=dict(trans_lufs_info),
                    )
                out_info = probe_video(out_path)
                trans_audio = dict(audio_norm_info)
                trans_audio["applied"] = False
                trans_audio["skipped_reason"] = "transparent 单段直出，不做跨段音频均衡"
                ev.emit(
                    "render.audio_normalize",
                    "音频均衡：跳过（透明通道单段直出，未做跨段均衡）",
                    detail=trans_audio,
                )
                cuts_file = out_path.with_suffix(out_path.suffix + ".cuts.json")
                trans_frames = _probe_frames(out_path)
                trans_actual = (
                    trans_frames / render_fps
                    if trans_frames is not None
                    else float(out_info.duration)
                )
                trans_planned = (
                    trans_frames
                    if trans_frames is not None
                    else max(1, round(trans_dur * render_fps))
                )
                trans_part = {
                    "type": "seg",
                    "dur": round(trans_actual, 6),
                    "requested_dur": round(trans_dur, 6),
                    "actual_dur": round(trans_actual, 6),
                    "frames": trans_planned,
                    "delta_ms": round((trans_actual - trans_dur) * 1000.0, 1),
                    "video_id": seg_video_ids[0] if seg_video_ids else None,
                    "src_in": round(seg.start_t, 6),
                    "src_out": round(seg.end_t, 6),
                }
                trans_status = (
                    "unverified"
                    if trans_frames is None
                    else ("ok" if abs(trans_frames - trans_planned) <= 1 else "mismatch")
                )
                trans_fc = [
                    {
                        "part": 0,
                        "type": "seg",
                        "planned": trans_planned,
                        "actual": trans_frames,
                        "delta": (
                            trans_frames - trans_planned
                            if trans_frames is not None
                            else None
                        ),
                        "status": trans_status,
                    }
                ]
                if trans_status == "mismatch":
                    ev.emit(
                        "render.frame_mismatch",
                        f"透明通道成片实际 {trans_frames} 帧 ≠ 估算 {trans_planned} 帧",
                        level="warn",
                        detail=trans_fc[0],
                    )
                cuts_payload = {
                    "schema_version": 3,
                    "seams_out": [],
                    "seams_planned": [],
                    "cuts": [],
                    "cuts_fixed": 0,
                    "cut_stats": {
                        "cuts": 0,
                        "max_abs_delta_ms": 0.0,
                        "mean_abs_delta_ms": 0.0,
                        "max_abs_beat_err_ms": None,
                        "mean_abs_beat_err_ms": None,
                    },
                    "parts": [trans_part],
                    "snaps": snap_info["snaps"],
                    "beats_film": snap_info["film_beats"],
                    "music_offset": snap_info["music_offset"],
                    "fps_compensate": False,
                    "music_grid": _compact_music_grid(snap_info.get("music_grid")),
                    "frame_check": trans_fc,
                    "frame_mismatches": sum(
                        1 for c in trans_fc if c["status"] == "mismatch"
                    ),
                    "overlaps": [],
                    "effects": [],
                    "internal_cuts": internal_cuts,
                    "plan": {
                        **plan,
                        "fade_in": fade_in,
                        "black_head": black_head,
                    },
                    "fade_out": round(fade_out, 3),
                    "black_tail": round(black_tail, 3),
                    "fade_in": round(fade_in, 3),
                    "black_head": round(black_head, 3),
                    "plan_path": str(plan_path.resolve()) if plan_path is not None else None,
                    "mattes": [
                        {
                            "segment": 1,
                            "matte_id": mres["result"]["matte_id"],
                            "target": mres["target"],
                            "targets": mres["targets"],
                            "exclude": mres["spec"]["exclude"],
                            "mask_path": mres["result"]["mask_path"],
                            "transparent": True,
                        }
                    ],
                    "subtitles": sub_meta,
                    "fps": render_fps,
                    "audio_normalize": trans_audio,
                    "audio": trans_lufs_info,
                    "duration": round(out_info.duration, 3),
                    "music": None,
                }
                cuts_file.write_text(
                    json.dumps(cuts_payload, ensure_ascii=False), encoding="utf-8"
                )
                if progress is not None:
                    progress.finish(f"渲染完成：{out_path.name} · {out_info.duration:.1f}s")
                ev.emit(
                    "render.done",
                    f"成片完成：{out_path}（时长 {out_info.duration:.1f}s · 透明通道）",
                    detail={"out": str(out_path), "duration": out_info.duration, "transparent": True},
                )
                return out_path
            finally:
                if sub_tmp is not None:
                    sub_tmp.cleanup()

        work = out_path.parent / (out_path.stem + "_parts")
        work.mkdir(parents=True, exist_ok=True)
        part_files: list[Path] = []
        audio_files: list[Path] = []
        trans_count = 0
        overlap_count = 0

        # 统一 jobs（片头黑屏/段/重叠转场/旧版转场素材/黑尾）：帧数、源时间窗口与 dry-run 同源
        requested: list[tuple[str, float]] = film["requested"]
        parts: list[dict[str, Any]] = film["parts"]
        jobs: list[dict[str, Any]] = film["jobs"]
        part_frames = [int(p["frames"]) for p in parts]
        frame_check: list[dict[str, Any]] = []
        missing_transitions = set(film["missing_transitions"])
        head_black_frames = 0
        if jobs and jobs[0]["type"] == "black" and jobs[0].get("pos") == "head":
            head_black_frames = int(jobs[0]["frames"])
        film_start_frames = [int(x) for x in film["start_frame"]]

        def _part_head_fade(part_idx: int) -> tuple[float, float]:
            """该 part 在内容时间轴（black_head 之后）上的片头淡入参数。"""
            if fade_in <= 0 or part_idx < 0 or part_idx >= len(film_start_frames):
                return 0.0, 0.0
            off = (film_start_frames[part_idx] - head_black_frames) / render_fps
            if off < 0 or off >= fade_in:
                return 0.0, max(0.0, off)
            return fade_in, off

        # 预先解析特效回调（内建/自定义插件/字体图片资源），配置问题在编码前失败
        # 先解析段内效果（重叠转场 job 的 effects_a/effects_b 与相邻 seg job 共享同一份字典）
        for j in jobs:
            if j["type"] != "seg":
                continue
            for eff in j.get("effects", []):
                try:
                    eff["hook"] = resolve_segment_hook(
                        eff["effect"],
                        plan_dir,
                        what=f"段 {j['seg_index'] + 1} effects[{eff['index'] + 1}]",
                    )
                except EffectError as e:
                    raise PlanError(str(e)) from e
        for j in jobs:
            if j["type"] != "overlap":
                continue
            spec: OverlapSpec = j["spec"]
            try:
                j["hook"] = resolve_transition_hook(
                    spec.effect,
                    plan_dir,
                    what=f"段 {j['after_segment'] + 1}→{j['before_segment'] + 1} 重叠转场",
                )
            except EffectError as e:
                raise PlanError(str(e)) from e
            for side, seg_no in (
                ("effects_a", int(j["after_segment"]) + 1),
                ("effects_b", int(j["before_segment"]) + 1),
            ):
                for eff in j.get(side, []):
                    if "hook" in eff:
                        continue
                    try:
                        eff["hook"] = resolve_segment_hook(
                            eff["effect"],
                            plan_dir,
                            what=f"段 {seg_no} effects[{eff['index'] + 1}]",
                        )
                    except EffectError as e:
                        raise PlanError(str(e)) from e

        def _verify_part(idx: int, path: Path) -> None:
            planned = part_frames[idx]
            actual = _probe_frames(path)
            if actual is None:
                status = "unverified"
            elif abs(actual - planned) <= 1:
                status = "ok"
            else:
                status = "mismatch"
            entry = {
                "part": idx,
                "type": requested[idx][0],
                "planned": planned,
                "actual": actual,
                "delta": (actual - planned) if actual is not None else None,
                "status": status,
            }
            frame_check.append(entry)
            if status == "mismatch":
                assert actual is not None
                ev.emit(
                    "render.frame_mismatch",
                    f"片段 {idx} 实际 {actual} 帧 ≠ 计划 {planned} 帧（差 {actual - planned:+d}）",
                    level="warn",
                    detail=entry,
                )

        pi = 0
        nseg = len(segments)

        for j in jobs:
            jtype = j["type"]
            if jtype == "seg":
                i = int(j["seg_index"])
                seg = segments[i]
                seg_video = seg.video or default_video_id
                if seg_video is None:
                    raise PlanError(f"segments[{i}] 未指定 video，计划也没有默认 video")
                source, _info, src_has_audio = _src_of(seg_video)
                part = work / f"part_{i:03d}.mp4"
                part_audio = work / f"part_{i:03d}.wav"
                part_fade_in, part_fade_off = _part_head_fade(pi)
                if progress is not None:
                    progress.update(
                        f"切段 {i + 1}/{nseg}：[{source.name}] "
                        f"{seg.start_t:.2f}~{seg.end_t:.2f}s · 已有转场 {trans_count}"
                    )
                ev.emit(
                    "render.segment",
                    f"切段 {i + 1}/{nseg}：[{source.name}] "
                    f"{seg.start_t:.2f}s ~ {seg.end_t:.2f}s"
                    + (f"（{seg.reason}）" if seg.reason else ""),
                    detail={
                        "start_t": seg.start_t,
                        "end_t": seg.end_t,
                        "reason": seg.reason,
                        "source": source.name,
                    },
                )
                mres = resolved_mattes.get(i)
                has_head_ov = int(j.get("head_frames", 0)) > 0
                has_tail_ov = int(j.get("tail_frames", 0)) > 0
                if mres is not None:
                    if canvas is None:
                        raise PlanError("matte 渲染需要有效画布（源视频尺寸缺失）")
                    mlabel = matte_target_label(mres["targets"])
                    ev.emit(
                        "render.matte",
                        f"段 {i + 1} 套用抠像蒙版：目标「{mlabel}」"
                        f"（matte_id={mres['result']['matte_id']}）",
                        detail={
                            "segment": i + 1,
                            "matte_id": mres["result"]["matte_id"],
                            "target": mres["target"],
                            "targets": mres["targets"],
                            "exclude": mres["spec"]["exclude"],
                        },
                    )
                    range_start = float(
                        (mres["result"].get("source_range") or {}).get("start") or 0.0
                    )
                    seg_cmd = _encode_matte_cmd(
                        source,
                        seg.start_t,
                        seg.end_t,
                        part,
                        src_has_audio=src_has_audio,
                        mask_path=Path(str(mres["result"]["mask_path"])),
                        background=mres["background"],
                        fade_out=(fade_out if i == nseg - 1 else 0.0),
                        seam_fade_in=(
                            SEAM_FADE_SEC if apply_norm and i > 0 else 0.0
                        ),
                        seam_fade_out=(
                            SEAM_FADE_SEC if apply_norm and i < nseg - 1 else 0.0
                        ),
                        canvas=canvas,
                        fps=render_fps,
                        matte=mres["spec"],
                        mask_start=max(0.0, seg.start_t - range_start),
                        frames=part_frames[pi],
                        audio_out=part_audio,
                        fade_in=part_fade_in,
                        fade_in_offset=part_fade_off,
                    )
                    _run(seg_cmd, f"切段 {i + 1}")
                elif j.get("effects"):
                    if canvas is None:
                        raise PlanError("段内特效渲染需要有效画布（源视频尺寸缺失）")
                    if progress is not None:
                        eff_desc = "、".join(
                            f"{e['effect'].type}" for e in j["effects"]
                        )
                        progress.update(
                            f"特效段 {i + 1}/{nseg}：[{source.name}] "
                            f"{part_frames[pi]} 帧逐帧处理（{eff_desc}）",
                            force=True,
                        )
                    try:
                        fxrender.render_fx_segment(
                            part,
                            source=source,
                            src_start=float(j["src_start"]),
                            frames=part_frames[pi],
                            has_audio=src_has_audio,
                            canvas=canvas,
                            fps=render_fps,
                            effects=j["effects"],
                            plan_dir=plan_dir,
                            segment_index=i + 1,
                            fade_out=(fade_out if i == nseg - 1 else 0.0),
                            seam_fade_in=(
                                SEAM_FADE_SEC
                                if apply_norm and i > 0 and not has_head_ov
                                else 0.0
                            ),
                            seam_fade_out=(
                                SEAM_FADE_SEC
                                if apply_norm and i < nseg - 1 and not has_tail_ov
                                else 0.0
                            ),
                            what=f"段 {i + 1} 特效",
                            frame_offset=int(j.get("head_frames", 0)),
                            segment_frames=int(
                                j.get("local_frames", part_frames[pi])
                            ),
                            audio_out=part_audio,
                            fade_in=part_fade_in,
                            fade_in_offset=part_fade_off,
                        )
                    except EffectError as e:
                        raise PlanError(str(e)) from e
                else:
                    seg_cmd = _encode_cmd(
                        source,
                        float(j["src_start"]),
                        float(j["src_end"]),
                        part,
                        src_has_audio=src_has_audio,
                        fade_out=(fade_out if i == nseg - 1 else 0.0),
                        seam_fade_in=(
                            SEAM_FADE_SEC
                            if apply_norm and i > 0 and not has_head_ov
                            else 0.0
                        ),
                        seam_fade_out=(
                            SEAM_FADE_SEC
                            if apply_norm and i < nseg - 1 and not has_tail_ov
                            else 0.0
                        ),
                        canvas=canvas,
                        fps=render_fps,
                        frames=part_frames[pi],
                        audio_out=part_audio,
                        fade_in=part_fade_in,
                        fade_in_offset=part_fade_off,
                    )
                    _run(seg_cmd, f"切段 {i + 1}")
                _verify_part(pi, part)
                pi += 1
                part_files.append(part)
                audio_files.append(part_audio)
                if i in missing_transitions:
                    ev.emit(
                        "render.transition_missing",
                        f"转场素材 {seg.transition_after} 不存在，跳过",
                        level="warn",
                    )
            elif jtype == "overlap":
                i = int(j["after_segment"])
                seg_a = segments[i]
                seg_b = segments[i + 1]
                assert seg_a.overlap_after is not None
                if canvas is None:
                    raise PlanError("重叠转场渲染需要有效画布（源视频尺寸缺失）")
                va = seg_a.video or default_video_id
                vb = seg_b.video or default_video_id
                if va is None or vb is None:
                    raise PlanError("重叠转场两侧的段必须各自指定 video 或计划默认 video")
                source_a, _ia, audio_a = _src_of(va)
                source_b, _ib, audio_b = _src_of(vb)
                ov_path = work / f"overlap_{i:03d}.mp4"
                ov_audio = work / f"overlap_{i:03d}.wav"
                ov_fade_in, ov_fade_off = _part_head_fade(pi)
                spec = seg_a.overlap_after
                fr = int(j["frames"])
                dur_ov = fr / render_fps
                overlap_count += 1
                ev.emit(
                    "render.overlap",
                    f"重叠转场 {spec.effect.type}：段 {i + 1}→{i + 2} 重叠 {dur_ov:.3f}s/{fr} 帧"
                    f"（{source_a.name} {float(j['a_src_start']):.2f}s 尾 × "
                    f"{source_b.name} {float(j['b_src_start']):.2f}s 头）",
                    detail={
                        "after_segment": i + 1,
                        "before_segment": i + 2,
                        "overlap": round(spec.overlap, 3),
                        "duration": round(dur_ov, 3),
                        "frames": fr,
                        "effect": spec.effect.to_dict(),
                        "a_src_start": round(float(j["a_src_start"]), 3),
                        "b_src_start": round(float(j["b_src_start"]), 3),
                    },
                )
                if progress is not None:
                    progress.update(
                        f"重叠转场 {overlap_count}：段 {i + 1}→{i + 2} "
                        f"{spec.effect.type} {dur_ov:.2f}s（{fr} 帧逐帧合成）",
                        force=True,
                    )
                try:
                    fxrender.render_overlap_part(
                        ov_path,
                        source_a=source_a,
                        a_src_start=float(j["a_src_start"]),
                        has_audio_a=audio_a,
                        source_b=source_b,
                        b_src_start=float(j["b_src_start"]),
                        has_audio_b=audio_b,
                        frames=fr,
                        canvas=canvas,
                        fps=render_fps,
                        hook=j["hook"],
                        effect_params=spec.effect.params,
                        plan_dir=plan_dir,
                        after_segment=i + 1,
                        before_segment=i + 2,
                        effects_a=j.get("effects_a") or [],
                        a_effect_offset=int(j.get("a_effect_offset", 0)),
                        a_segment_frames=int(j.get("a_segment_frames") or fr),
                        effects_b=j.get("effects_b") or [],
                        b_effect_offset=int(j.get("b_effect_offset", 0)),
                        b_segment_frames=int(j.get("b_segment_frames") or fr),
                        what=f"重叠转场 段{i + 1}→段{i + 2}",
                        audio_out=ov_audio,
                        fade_in=ov_fade_in,
                        fade_in_offset=ov_fade_off,
                    )
                except EffectError as e:
                    raise PlanError(str(e)) from e
                _verify_part(pi, ov_path)
                pi += 1
                part_files.append(ov_path)
                audio_files.append(ov_audio)
            elif jtype == "transition":
                i = int(j["after_segment"])
                asset = j["asset"]
                tpart = work / f"trans_{i:03d}.mp4"
                tpart_audio = work / f"trans_{i:03d}.wav"
                trans_fade_in, trans_fade_off = _part_head_fade(pi)
                dur = requested[pi][1]
                ev.emit(
                    "render.transition",
                    f"插入转场「{asset.name}」（{dur:.1f}s）到段 {i + 1} 之后",
                    detail={"asset_id": asset.id, "duration": dur},
                )
                _run(
                    _encode_cmd(
                        asset.path,
                        0.0,
                        dur,
                        tpart,
                        src_has_audio=False,
                        canvas=canvas,
                        fps=render_fps,
                        frames=part_frames[pi],
                        audio_out=tpart_audio,
                        fade_in=trans_fade_in,
                        fade_in_offset=trans_fade_off,
                    ),
                    f"转场 {i + 1}",
                )
                _verify_part(pi, tpart)
                pi += 1
                part_files.append(tpart)
                audio_files.append(tpart_audio)
                trans_count += 1
                if progress is not None:
                    progress.update(
                        f"切段 {i + 1}/{nseg} · 转场 {trans_count} "
                        f"「{asset.name}」{dur:.1f}s",
                        force=True,
                    )
            elif jtype == "black":
                ffmpeg, _ = require_ffmpeg()
                if canvas is not None:
                    bw, bh = canvas
                else:
                    _, last_info, _ = _src_of(segments[-1].video or default_video_id or "")
                    bw = min(1280, last_info.width)
                    bh = round(last_info.height * bw / last_info.width) // 2 * 2
                black_pos = str(j.get("pos") or "tail")
                black = work / (
                    "head_black.mp4" if black_pos == "head" else "tail_black.mp4"
                )
                black_audio = black.with_suffix(".wav")
                black_frames = part_frames[pi]
                black_dur = black_frames / render_fps
                black_dur_text = f"{black_dur:.6f}"
                if progress is not None:
                    label = "开头黑屏" if black_pos == "head" else "结尾黑屏"
                    progress.update(f"{label} {black_dur:.1f}s…", force=True)
                if black_pos == "head":
                    ev.emit("render.black_head", f"开头黑屏 {black_dur:.1f}s")
                else:
                    ev.emit("render.black_tail", f"追加结尾黑屏 {black_dur:.1f}s")
                _run(
                    [
                        ffmpeg,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=c=black:s={bw}x{bh}:r={render_fps:g}:d={black_dur:.6f}",
                        "-f",
                        "lavfi",
                        "-i",
                        "anullsrc=r=44100:cl=stereo",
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
                        *_vframe_args(black_frames),
                        "-t",
                        black_dur_text,
                        str(black),
                        "-map",
                        "1:a:0",
                        "-vn",
                        "-c:a",
                        "pcm_s16le",
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        "-t",
                        black_dur_text,
                        str(black_audio),
                    ],
                    "开头黑屏" if black_pos == "head" else "结尾黑屏",
                )
                _verify_part(pi, black)
                pi += 1
                part_files.append(black)
                audio_files.append(black_audio)
            else:
                raise RuntimeError(f"未知成片片段类型：{jtype}")
        if pi != len(parts):
            raise RuntimeError(f"片段计划不一致：已编码 {pi} 段，计划 {len(parts)} 段")
        if len(audio_files) != len(part_files):
            raise RuntimeError(
                f"音频片段计划不一致：{len(audio_files)} ≠ 视频片段 {len(part_files)}"
            )
        part_meta = parts

        # 音轨：各 part 的无损 PCM WAV 按帧网格拼成整片，再做响度均衡，最后只编码一次 AAC
        film_audio = work / "film_audio.wav"
        _stitch_part_audio(
            audio_files,
            part_frames,
            render_fps,
            film_audio,
            fade_in=fade_in,
            content_start_frame=head_black_frames,
        )
        film_dur = sum(part_frames) / render_fps
        concat_list = work / "concat.txt"
        concat_list.write_text(
            "".join(f"file '{p.resolve().as_posix()}'\n" for p in part_files),
            encoding="utf-8",
        )
        if progress is not None:
            progress.update(f"合成 {len(part_files)} 个片段…", force=True)
        ev.emit("render.concat", f"合成 {len(part_files)} 个片段 → {out_path.name}")
        ffmpeg, _ = require_ffmpeg()
        video_concat = work / "video_concat.mp4"
        _run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                str(video_concat),
            ],
            "合成",
        )
        if apply_norm:
            if progress is not None:
                progress.update("音频均衡：跨段响度对齐…", force=True)
            adjusted = _normalize_film_audio(film_audio, part_meta, duration=film_dur)
            audio_norm_info["applied"] = True
            audio_norm_info["seams_adjusted"] = adjusted
            ev.emit(
                "render.audio_normalize",
                f"音频均衡：对齐 {adjusted} 刀接缝响度 + 接缝 "
                f"{round(SEAM_FADE_SEC * 1000)}ms 短淡（原声轨，BGM 不压）",
                detail=audio_norm_info,
            )
        elif audio_normalize and music_replace:
            ev.emit(
                "render.audio_normalize",
                "音频均衡：跳过（--music-replace 用 BGM 替换原声，不压 BGM 轨）",
                detail=audio_norm_info,
            )
        else:
            ev.emit(
                "render.audio_normalize",
                "音频均衡：已关闭（--no-audio-normalize）",
                detail=audio_norm_info,
            )
        # 视频流（concat -c copy）+ 整片音轨（唯一一次 AAC 编码）封装成片
        if progress is not None:
            progress.update("封装成片音轨（单次 AAC 编码）…", force=True)
        _run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video_concat),
                "-i",
                str(film_audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(out_path),
            ],
            "音轨封装",
        )
        # 接缝输出时间轴落盘：flow-check 据此在成片上取样（架构师#1）
        # parts 带类型：flow-check 按"相邻有声段"取样，转场两侧都查（剪辑师残留#1）
        music_info: dict[str, Any] | None = None
        if music is not None:
            film_info = probe_video(out_path)
            if progress is not None:
                progress.update(
                    f"BGM {'替换原声' if music_replace else '混入'}：{music.name}…",
                    force=True,
                )
            music_info = _apply_music(
                out_path,
                music,
                film_info.duration,
                volume=volume_spec,
                fade_in=music_fade_in,
                fade_out=music_fade_out,
                start=music_start,
                replace=music_replace,
                duck=duck_requested,
                duck_db=duck_db_val,
                auto_gap_lu=music_auto_gap_lu,
                auto_target_lufs=music_auto_target_lufs,
            )
            if music_info["volume_mode"] == "auto":
                gain = music_info.get("computed_gain_db")
                vol_text = f"auto→{float(gain):+.1f}dB" if gain is not None else "auto"
            else:
                vol_text = f"{float(volume_spec):g}"
            music_msg = (
                "BGM "
                + ("替换原声" if music_replace else "混入")
                + f"：{music.name}（音量 {vol_text}，淡入 {music_fade_in:g}s，"
                f"淡出 {music_fade_out:g}s，起点 {music_start:g}s"
            )
            if music_info["duck"]:
                music_msg += f"，duck {float(music_info['duck_db']):g}dB"
                eff = music_info.get("duck_effective_db")
                if eff is not None:
                    music_msg += f"（实际≈{float(eff):.1f}dB）"
            elif music_info["duck_requested"]:
                music_msg += f"，duck 跳过（{music_info['duck_skipped_reason']}）"
            ev.emit(
                "render.music",
                music_msg + "）",
                detail={
                    "music": str(music),
                    "volume": music_info["volume"],
                    "volume_mode": music_info["volume_mode"],
                    "computed_gain_db": music_info["computed_gain_db"],
                    "original_lufs": music_info["original_lufs"],
                    "music_lufs": music_info["music_lufs"],
                    "auto_fallback": music_info["auto_fallback"],
                    "duck_requested": music_info["duck_requested"],
                    "duck": music_info["duck"],
                    "duck_db": music_info["duck_db"],
                    "duck_effective_db": music_info.get("duck_effective_db"),
                    "duck_threshold_db": music_info["duck_threshold_db"],
                    "duck_skipped_reason": music_info["duck_skipped_reason"],
                    "fade_in": music_fade_in,
                    "fade_out": music_fade_out,
                    "start": music_start,
                    "replace": music_replace,
                },
            )
        sub_meta: dict[str, Any] | None = None
        if subtitle_cfg is not None:
            if canvas is None:
                raise PlanError("字幕烧录需要有效画布（源视频尺寸缺失）")
            pre_info = probe_video(out_path)
            film_dur = float(pre_info.duration or 0.0)
            if film_dur <= 0:
                raise PlanError("字幕烧录需要有效成片时长")
            if progress is not None:
                progress.update("渲染字幕层…", force=True)

            def _sub_progress(i: int, t: int) -> None:
                if progress is not None:
                    progress.update(f"渲染字幕 {i}/{t}…")

            with tempfile.TemporaryDirectory(prefix="cutlens_subs_") as td:
                prep = render_subtitle_overlays(
                    subtitle_cfg,
                    canvas=canvas,
                    duration=film_dur,
                    out_dir=Path(td),
                    progress_cb=_sub_progress,
                )
                sub_meta = prep["meta"]
                if prep["overlays"]:
                    ev.emit(
                        "render.subtitles",
                        f"烧录字幕 {sub_meta['rendered']}/{sub_meta['count']} 条"
                        f"（字体 {sub_meta['style']['font']} · 字号 {sub_meta['style']['size']}px · "
                        f"{sub_meta['style']['position']}）",
                        detail={
                            "count": sub_meta["count"],
                            "rendered": sub_meta["rendered"],
                            "files": sub_meta["files"],
                            "style": sub_meta["style"],
                        },
                    )
                    if progress is not None:
                        progress.update(f"烧录字幕 {sub_meta['rendered']} 条…", force=True)
                    tmp_out = out_path.with_name(out_path.stem + ".subtmp" + out_path.suffix)
                    try:
                        burn_subtitles_video(
                            out_path,
                            tmp_out,
                            overlays=prep["overlays"],
                            fps=render_fps,
                            duration=film_dur,
                        )
                        os.replace(tmp_out, out_path)
                    except Exception:
                        tmp_out.unlink(missing_ok=True)
                        raise
                else:
                    ev.emit(
                        "render.subtitles",
                        f"字幕 {sub_meta['count']} 条：无有效可渲染条目（跳过叠加）",
                        level="warn",
                    )
        audio_lufs_info = _apply_target_lufs(out_path, target_lufs_val)
        if target_lufs_val is not None:
            ev.emit(
                "render.loudness",
                _loudness_event_message(audio_lufs_info),
                level="warn" if audio_lufs_info.get("warning") else "info",
                detail=dict(audio_lufs_info),
            )
        timeline = _build_cut_timeline(
            requested,
            parts,
            render_fps,
            music_grid=snap_info.get("music_grid"),
            music_offset=float(snap_info["music_offset"]),
            compensate=compensate,
        )
        seams_out = timeline["seams_out"]
        out_info = probe_video(out_path)
        cuts_file = out_path.with_suffix(out_path.suffix + ".cuts.json")
        cuts_payload = {
            "schema_version": 3,
            "seams_out": seams_out,
            "seams_planned": timeline["seams_planned"],
            "cuts": timeline["cuts"],
            "cuts_fixed": timeline["cuts_fixed"],
            "cut_stats": timeline["cut_stats"],
            "parts": part_meta,
            "snaps": snap_info["snaps"],
            "beats_film": snap_info["film_beats"],
            "music_offset": snap_info["music_offset"],
            "fps_compensate": compensate,
            "music_grid": _compact_music_grid(snap_info.get("music_grid")),
            "frame_check": frame_check,
            "frame_mismatches": sum(
                1 for c in frame_check if c["status"] == "mismatch"
            ),
            "overlaps": film["overlaps"],
            "effects": film["effects"],
            "internal_cuts": internal_cuts,
            "plan": {
                **plan,
                "fade_in": fade_in,
                "black_head": black_head,
            },
            "fade_out": round(fade_out, 3),
            "black_tail": round(black_tail, 3),
            "fade_in": round(fade_in, 3),
            "black_head": round(black_head, 3),
            "plan_path": str(plan_path.resolve()) if plan_path is not None else None,
            "mattes": [
                {
                    "segment": i + 1,
                    "matte_id": resolved_mattes[i]["result"]["matte_id"],
                    "target": resolved_mattes[i]["target"],
                    "targets": resolved_mattes[i]["targets"],
                    "exclude": resolved_mattes[i]["spec"]["exclude"],
                    "mask_path": resolved_mattes[i]["result"]["mask_path"],
                    "source_range": resolved_mattes[i]["result"].get("source_range"),
                }
                for i in sorted(resolved_mattes)
            ],
            "subtitles": sub_meta,
            "fps": render_fps,
            "audio_normalize": audio_norm_info,
            "audio": audio_lufs_info,
            "duration": round(out_info.duration, 3),
            "music": (
                {
                    "path": str(music),
                    "replace": music_replace,
                    "volume": (music_info or {}).get("volume", music_volume),
                    "volume_mode": (music_info or {}).get("volume_mode", "numeric"),
                    "computed_gain_db": (music_info or {}).get("computed_gain_db"),
                    "original_lufs": (music_info or {}).get("original_lufs"),
                    "music_lufs": (music_info or {}).get("music_lufs"),
                    "auto_fallback": (music_info or {}).get("auto_fallback"),
                    "duck_requested": (music_info or {}).get("duck_requested", False),
                    "duck": (music_info or {}).get("duck", False),
                    "duck_db": (music_info or {}).get("duck_db", duck_db_val),
                    "duck_effective_db": (music_info or {}).get("duck_effective_db"),
                    "duck_threshold_db": (music_info or {}).get("duck_threshold_db"),
                    "duck_skipped_reason": (music_info or {}).get(
                        "duck_skipped_reason"
                    ),
                    "fade_in": music_fade_in,
                    "fade_out": music_fade_out,
                    "start": music_start,
                }
                if music is not None
                else None
            ),
        }
        cuts_file.write_text(
            json.dumps(cuts_payload, ensure_ascii=False), encoding="utf-8"
        )
        if timeline["cuts"]:
            cs = timeline["cut_stats"]
            ev.emit(
                "render.cuts",
                f"剪点校对：{cs['cuts']} 刀 · 请求→实剪最大偏差 {cs['max_abs_delta_ms']}ms"
                f"（均值 {cs['mean_abs_delta_ms']}ms）· 帧补偿{'开' if compensate else '关'}"
                + (
                    f"（校正 {timeline['cuts_fixed']} 处）"
                    if compensate
                    else ""
                )
                + (
                    f" · 拍点误差最大 {cs['max_abs_beat_err_ms']}ms"
                    if cs["max_abs_beat_err_ms"] is not None
                    else ""
                ),
                detail={
                    "cut_stats": cs,
                    "cuts_fixed": timeline["cuts_fixed"],
                    "fps_compensate": compensate,
                },
            )
        if progress is not None:
            progress.finish(f"渲染完成：{out_path.name} · {out_info.duration:.1f}s")
        ev.emit(
            "render.done",
            f"成片完成：{out_path}（时长 {out_info.duration:.1f}s）",
            detail={
                "out": str(out_path),
                "duration": out_info.duration,
                "cuts_fixed": timeline["cuts_fixed"],
                "fps_compensate": compensate,
                "work_kept": bool(keep_work),
            },
        )
        if not keep_work:
            shutil.rmtree(work, ignore_errors=True)
        return out_path
    finally:
        conn.close()


def _probe_has_audio(path: Path) -> bool:
    _, ffprobe = require_ffmpeg()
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
    if proc.returncode != 0:
        return False
    return '"codec_type"' in proc.stdout


def _dry_run_original_estimate(
    segments: list[Segment],
    keys: list[str | None],
    src_of: Any,
    unresolved: bool,
) -> dict[str, Any]:
    """dry-run 原声估算：返回 lufs（全段有音轨时实测拼接）/ all_audio / any_audio。"""
    out: dict[str, Any] = {"lufs": None, "all_audio": False, "any_audio": False}
    if unresolved or not segments or len(keys) != len(segments):
        return out
    paths: list[Path] = []
    flags: list[bool] = []
    for key in keys:
        if key is None:
            return out
        try:
            path, _, has_audio = src_of(str(key))
        except (KeyError, OSError, RuntimeError):
            return out
        paths.append(path)
        flags.append(bool(has_audio))
    if not paths:
        return out
    out["any_audio"] = bool(any(flags))
    out["all_audio"] = bool(all(flags))
    if out["all_audio"]:
        out["lufs"] = _estimate_original_lufs(segments, paths, flags)
    return out


def _dry_run_music_audio(
    *,
    music: Path | None,
    music_ok: bool,
    segments: list[Segment],
    keys: list[str | None],
    src_of: Any,
    duration: float,
    music_start: float,
    volume_spec: float | str,
    replace: bool,
    duck_requested: bool,
    duck_db: float,
    auto_gap_lu: float,
    auto_target_lufs: float,
    unresolved: bool,
    target_lufs: float | None = None,
    original_estimate: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """dry-run 的配乐处理预演：按源段估算原声响度 + 实测 BGM 响度，复用渲染同一决策。"""
    if music is None:
        return None
    info: dict[str, Any] = {
        "path": str(music),
        "exists": bool(music_ok),
        "replace": bool(replace),
        "start": float(music_start),
        "volume_mode": "auto" if volume_spec == "auto" else "numeric",
        "volume": round(float(volume_spec), 6) if volume_spec != "auto" else 1.0,
        "computed_gain_db": None,
        "original_lufs": None,
        "music_lufs": None,
        "auto_fallback": None,
        "duck_requested": bool(duck_requested),
        "duck": False,
        "duck_db": float(duck_db),
        "duck_effective_db": None,
        "duck_threshold_db": None,
        "duck_skipped_reason": None,
    }
    if not music_ok:
        return info
    try:
        music_has_audio = _probe_has_audio(music)
    except (OSError, RuntimeError):
        music_has_audio = False
    if not music_has_audio:
        info.update(
            _music_no_audio_decision(
                volume_spec=volume_spec,
                replace=replace,
                duck_requested=duck_requested,
                duck_db=float(duck_db),
                auto_gap_lu=auto_gap_lu,
                auto_target_lufs=auto_target_lufs,
            )
        )
        return info
    need_original = (
        (volume_spec == "auto" and not replace)
        or (duck_requested and not replace)
        or (target_lufs is not None and not replace)
    )
    original_lufs: float | None = None
    original_has_audio = False
    if need_original:
        est = (
            original_estimate
            if original_estimate is not None
            else _dry_run_original_estimate(segments, keys, src_of, unresolved)
        )
        original_has_audio = bool(est.get("all_audio"))
        if original_has_audio:
            original_lufs = est.get("lufs")
    music_lufs = (
        measure_loudness_lufs(music, start=float(music_start), duration=duration)
        if (volume_spec == "auto" or target_lufs is not None) and duration > 0
        else None
    )
    info.update(
        _music_audio_decision(
            original_lufs=original_lufs,
            music_lufs=music_lufs,
            original_has_audio=original_has_audio,
            volume_spec=volume_spec,
            replace=replace,
            duck_requested=duck_requested,
            duck_db=float(duck_db),
            auto_gap_lu=auto_gap_lu,
            auto_target_lufs=auto_target_lufs,
        )
    )
    return info


def _dry_run_audio_target(
    target_lufs: float | None,
    music_audio: dict[str, Any] | None,
    orig_est: dict[str, Any],
    music_replace: bool,
) -> dict[str, Any]:
    """dry-run 终混响度目标估算块（与 cuts.json 的 audio 块同字段）。"""
    block: dict[str, Any] = {
        "enabled": target_lufs is not None,
        "target_lufs": round(float(target_lufs), 2) if target_lufs is not None else None,
        "measured_lufs_before": None,
        "measured_lufs_after": None,
        "true_peak_db": None,
        "gain_db": None,
        "limiter_db": None,
        "limited": False,
        "passes": 0,
        "hit_target": False,
        "residual_lu": None,
        "warning": None,
        "estimated": True,
        "skipped_reason": None,
    }
    if target_lufs is None:
        return block
    has_audio = False
    est_before: float | None = None
    music_lufs = music_audio.get("music_lufs") if music_audio is not None else None
    if music_audio is not None and music_lufs is not None:
        has_audio = True
        gain = music_audio.get("computed_gain_db")
        music_out = float(music_lufs) + (float(gain) if gain is not None else 0.0)
        if music_replace:
            est_before = round(music_out, 2)
        else:
            orig_l = music_audio.get("original_lufs")
            if orig_l is None:
                orig_l = orig_est.get("lufs")
            if orig_l is None:
                est_before = round(music_out, 2)
            else:
                est_before = round(
                    10.0
                    * math.log10(
                        10.0 ** (float(orig_l) / 10.0)
                        + 10.0 ** (music_out / 10.0)
                    ),
                    2,
                )
    else:
        has_audio = bool(orig_est.get("any_audio"))
        if orig_est.get("lufs") is not None:
            est_before = round(float(orig_est["lufs"]), 2)
    if not has_audio:
        block["skipped_reason"] = "no_audio（成片无音轨，跳过响度目标对齐）"
        return block
    block["measured_lufs_before"] = est_before
    block["measured_lufs_after"] = round(float(target_lufs), 2)
    block["gain_db"] = (
        round(float(target_lufs) - est_before, 2) if est_before is not None else None
    )
    block["hit_target"] = True
    block["residual_lu"] = 0.0
    return block


def dry_run_plan(
    ws: Workspace,
    plan: dict[str, Any],
    out_path: Path,
    *,
    transition_duration: float = 1.0,
    out_fps: float | None = None,
    fps_compensate: bool | None = None,
    music: Path | None = None,
    snap_beats: bool = False,
    snap_motion: bool = False,
    music_start: float = 0.0,
    music_volume: float | str = MUSIC_VOLUME_DEFAULT,
    music_replace: bool = False,
    music_duck: bool | None = None,
    music_duck_db: float | str | None = None,
    music_auto_gap_lu: float = MUSIC_AUTO_GAP_LU,
    music_auto_target_lufs: float = MUSIC_AUTO_REPLACE_LUFS,
    target_lufs: float | str | None = None,
    audio_normalize: bool = True,
    plan_path: Path | None = None,
    subtitle_files: list[Path] | None = None,
    subtitle_cues: list[dict[str, Any]] | None = None,
    subtitle_style: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """只预检、不渲染：核源片/越界/转场素材/配乐/字幕，并模拟吸附与夹取。

    吸附/夹取直接复用 render_plan 的 _apply_snapping/_clamp_segments，
    因此 snaps / seams_out / parts 与渲染后 cuts.json 同源（仅不编码）。
    """
    volume_spec = parse_music_volume(music_volume)
    duck_db_val = normalize_music_duck_db(music_duck_db)
    duck_requested = resolve_music_duck(music_duck, volume_spec)
    target_lufs_val = normalize_target_lufs(target_lufs)
    index = FrameIndex(ws)
    segments = _segments_of(plan)
    fade_out = float(plan.get("fade_out", 0) or 0)
    black_tail = float(plan.get("black_tail", 0.5 if fade_out > 0 else 0) or 0)
    fade_in = _parse_plan_seconds(plan, "fade_in")
    black_head = _parse_plan_seconds(plan, "black_head")
    errors: list[str] = []
    warnings: list[str] = []
    subtitle_cfg: dict[str, Any] | None = None
    try:
        subtitle_cfg = load_subtitle_config(
            plan,
            plan_path=plan_path,
            extra_files=subtitle_files,
            extra_cues=subtitle_cues,
            style_patch=subtitle_style,
        )
    except SubtitleError as e:
        detail = e.message + (f"（{e.hint}）" if e.hint else "")
        errors.append(f"字幕配置无效：{detail}")
    default_video_id: str | None = None
    if plan.get("video"):
        try:
            default_video_id = index.resolve_video(str(plan["video"]))
        except KeyError as e:
            errors.append(str(e))
    rows: dict[str, dict[str, Any] | None] = {}

    def _row_of(key: str) -> dict[str, Any] | None:
        if key not in rows:
            try:
                rows[key] = index.get_video(index.resolve_video(key))
            except KeyError:
                rows[key] = None
        return rows[key]

    src_info_cache: dict[str, tuple[Path, VideoInfo, bool]] = {}

    def _src_of(key: str) -> tuple[Path, VideoInfo, bool]:
        if key not in src_info_cache:
            row = _row_of(key)
            if row is None:
                raise KeyError(f"视频未入索引：{key}")
            path = Path(str(row["path"]))
            info = VideoInfo(
                path=path,
                duration=float(row["duration"] or 0.0),
                width=int(row["width"] or 0),
                height=int(row["height"] or 0),
                fps=float(row["fps"] or 0.0),
            )
            try:
                has_audio = path.is_file() and _probe_has_audio(path)
            except (OSError, RuntimeError):
                has_audio = False
            src_info_cache[key] = (path, info, has_audio)
        return src_info_cache[key]

    keys: list[str | None] = []
    planned = 0.0
    primary_fps = 0.0
    unresolved = False
    for i, seg in enumerate(segments):
        key = seg.video or default_video_id
        keys.append(key)
        if key is None:
            errors.append(f"段 {i + 1} 未指定 video，计划也没有默认 video")
            unresolved = True
            continue
        row = _row_of(key)
        if row is None:
            errors.append(f"段 {i + 1} 视频未入索引：{key}（先 cutlens prep/analyze）")
            unresolved = True
            continue
        if i == 0:
            primary_fps = float(row["fps"] or 0.0)
        dur_total = float(row["duration"] or 0.0)
        start, end = float(seg.start_t), float(seg.end_t)
        planned += max(0.0, end - start)
        if start < 0:
            errors.append(f"段 {i + 1} start_t={start:g}s < 0")
        if end <= start:
            errors.append(f"段 {i + 1} end_t={end:g}s 必须大于 start_t={start:g}s")
        if start >= dur_total:
            errors.append(f"段 {i + 1} start_t={start:.2f}s 超出片长 {dur_total:.2f}s")

    seg_video_ids: list[str | None] = []
    src_infos: list[dict[str, Any] | None] = []
    for key in keys:
        row = _row_of(key) if key is not None else None
        if row is None:
            seg_video_ids.append(None)
            src_infos.append(None)
        else:
            seg_video_ids.append(str(row["id"]))
            src_infos.append(
                {
                    "path": Path(str(row["path"])),
                    "fps": float(row["fps"] or 0.0),
                }
            )

    if out_fps is None:
        fps = round(min(primary_fps, 30.0), 3) if primary_fps > 0 else 30.0
    else:
        fps = float(out_fps)
    if fps <= 0:
        errors.append("成片帧率必须大于 0")
    compensate = (out_fps is None) if fps_compensate is None else bool(fps_compensate)

    music_ok = music is not None and music.is_file()
    if music is not None and not music_ok:
        errors.append(f"BGM 文件不存在：{music}")

    snap_info: dict[str, Any] = {
        "snaps": [],
        "film_beats": [],
        "music_offset": 0.0,
        "music_grid": None,
    }
    clamped_idx: set[int] = set()
    head_black = _rounded_head_black(black_head, fps)
    if not unresolved:
        snap_info = _apply_snapping(
            ws,
            index,
            segments,
            default_video_id=default_video_id,
            src_of=_src_of,
            ev=None,
            snap_beats=snap_beats,
            snap_motion=snap_motion,
            music=music if music_ok else None,
            music_start=music_start,
            fps=fps,
            head_offset=head_black,
        )
        for i, seg in enumerate(segments):
            key = keys[i]
            row_i = _row_of(key) if key is not None else None
            if row_i is None:
                continue
            dur_total = float(row_i["duration"] or 0.0)
            if seg.end_t > dur_total + 0.05:
                warnings.append(
                    f"段 {i + 1} end_t={seg.end_t:.2f}s 超出片长 {dur_total:.2f}s，"
                    f"渲染时会截到 {dur_total:.2f}s"
                )
                clamped_idx.add(i)
        _clamp_segments(
            segments,
            default_video_id=default_video_id,
            src_of=_src_of,
            ev=None,
        )

    seg_views: list[dict[str, Any]] = []
    bg_kinds: list[tuple[int, str]] = []
    expected = 0.0
    if not unresolved:
        for i, seg in enumerate(segments):
            row = _row_of(keys[i] or "")
            if row is None:
                continue
            start, end = float(seg.start_t), float(seg.end_t)
            eff = max(0.0, end - start)
            view: dict[str, Any] = {
                "index": i + 1,
                "video_id": str(row["id"]),
                "start_t": round(start, 3),
                "end_t": round(end, 3),
                "duration": round(eff, 3),
                "reason": seg.reason,
                "transition_after": seg.transition_after,
                "clamped": i in clamped_idx,
            }
            if seg.overlap_after is not None:
                view["overlap_after"] = seg.overlap_after.to_dict()
            if seg.effects:
                view["effects"] = [se.to_dict() for se in seg.effects]
            if seg.transition_after:
                asset = get_asset(ws, seg.transition_after)
                if asset is None or not Path(str(asset.path)).is_file():
                    warnings.append(
                        f"段 {i + 1} 转场素材 {seg.transition_after} 不存在，渲染时会跳过"
                    )
                    view["transition_duration"] = 0.0
                else:
                    td = min(float(transition_duration), max(0.2, eff))
                    view["transition_duration"] = round(td, 3)
                    view["transition_asset"] = str(asset.name)
            if seg.matte is not None:
                vid = str(row["id"])
                _src_path, src_info, _ = _src_of(str(keys[i]))
                spec = seg.matte
                mview: dict[str, Any] = {
                    "target": spec["target"],
                    "targets": spec["targets"],
                    "exclude": spec["exclude"],
                    "background": spec["background"],
                    "feather": spec["feather"],
                    "outline": spec["outline"],
                    "ranges": spec["ranges"],
                    "hide": spec["hide"],
                }
                try:
                    bg_info = resolve_background(spec["background"])
                except MatteError as e:
                    errors.append(f"段 {i + 1} 的 matte 背景无效：{e.message}")
                    mview["cached"] = False
                    bg_info = None
                if bg_info is not None:
                    mview["background_kind"] = bg_info["kind"]
                    bg_kinds.append((i, str(bg_info["kind"])))
                mres = find_cached_matte(
                    ws,
                    video_id=vid,
                    info=src_info,
                    targets=spec["targets"],
                    exclude=spec["exclude"],
                    model=spec["model"],
                    start_t=seg.start_t,
                    end_t=seg.end_t,
                )
                if mres is None:
                    cached = list_mattes(ws, video_id=vid)
                    errors.append(
                        _matte_missing_message(
                            i + 1,
                            vid,
                            spec["target"],
                            ws,
                            cached,
                            targets=spec["targets"],
                            exclude=spec["exclude"],
                        )
                    )
                    mview["cached"] = False
                else:
                    mview.update(
                        {
                            "cached": True,
                            "matte_id": mres["matte_id"],
                            "mask_path": mres["mask_path"],
                            "source_range": mres.get("source_range"),
                            "mask_offset": round(
                                max(
                                    0.0,
                                    seg.start_t
                                    - float(
                                        (mres.get("source_range") or {}).get("start")
                                        or 0.0
                                    ),
                                ),
                                3,
                            ),
                        }
                    )
                view["matte"] = mview
            seg_views.append(view)

    if not unresolved:
        trans_problem = _transparent_plan_problem(
            segments=segments,
            backgrounds=bg_kinds,
            out_path=out_path,
            fade_out=fade_out,
            black_tail=black_tail,
            music=music,
            fade_in=fade_in,
            black_head=black_head,
        )
        if trans_problem:
            errors.append(trans_problem)
    film: dict[str, Any] | None = None
    if not unresolved and fps > 0:
        try:
            film = _plan_film_jobs(
                segments,
                ws=ws,
                default_video_id=default_video_id,
                transition_duration=transition_duration,
                black_tail=black_tail,
                fps=fps,
                compensate=compensate,
                plan_dir=plan_path.parent if plan_path is not None else None,
                black_head=head_black,
                video_ids=seg_video_ids,
            )
        except PlanError as e:
            errors.append(str(e))
    if film is not None:
        requested_dry: list[tuple[str, float]] = film["requested"]
        parts_dry: list[dict[str, Any]] = film["parts"]
        expected = sum(int(p["frames"]) for p in parts_dry) / fps
        timeline_dry = _build_cut_timeline(
            requested_dry,
            parts_dry,
            fps,
            music_grid=snap_info.get("music_grid"),
            music_offset=float(snap_info["music_offset"]),
            compensate=compensate,
        )
        overlaps_dry = film["overlaps"]
        effects_dry = film["effects"]
    else:
        parts_dry = []
        expected = 0.0
        timeline_dry = {
            "seams_out": [],
            "seams_planned": [],
            "cuts": [],
            "cuts_fixed": 0,
            "cut_stats": {
                "cuts": 0,
                "max_abs_delta_ms": 0.0,
                "mean_abs_delta_ms": 0.0,
                "max_abs_beat_err_ms": None,
                "mean_abs_beat_err_ms": None,
            },
        }
        overlaps_dry = []
        effects_dry = []
    part_meta = parts_dry
    internal_cuts_dry = _collect_internal_cuts(ws, segments, seg_video_ids, film, fps)
    qc_preflight = _build_qc_preflight(
        segments, src_infos, film, fps, internal_cuts_dry
    )
    subtitle_report: dict[str, Any] | None = None
    if subtitle_cfg is not None:
        subtitle_report = {
            "schema_version": 1,
            "files": list(subtitle_cfg.get("files") or []),
            "count": len(subtitle_cfg.get("cues") or []),
            "rendered": 0,
            "range": None,
            "style": None,
            "cues": [],
            "warnings": [],
        }
        canvas_dry: tuple[int, int] | None = None
        if not unresolved and keys:
            row0 = _row_of(keys[0] or "")
            if row0 is not None and int(row0["width"] or 0) > 0 and int(row0["height"] or 0) > 0:
                cw0 = max(2, min(1280, int(row0["width"]))) // 2 * 2
                ch0 = max(
                    2,
                    round(int(row0["height"]) * cw0 / max(1, int(row0["width"]))),
                ) // 2 * 2
                canvas_dry = (cw0, ch0)
        if canvas_dry is not None and expected > 0 and fps > 0:
            try:
                sub_analysis = analyze_subtitles(
                    subtitle_cfg, canvas=canvas_dry, duration=float(expected)
                )
                subtitle_report.update(sub_analysis)
                for w in sub_analysis["warnings"]:
                    warnings.append(f"字幕：{w['message']}")
            except SubtitleError as e:
                detail = e.message + (f"（{e.hint}）" if e.hint else "")
                errors.append(f"字幕无效：{detail}")
    notes = [
        (
            "dry-run 只预检与估算，不写出成片/片段文件；"
            "吸附/帧数分配/剪点校正与渲染共用同一套逻辑，parts/seams/cuts 与渲染后 cuts.json 同源"
        )
    ]
    if unresolved:
        notes.append("存在未入索引/未指定视频的段，本次未模拟吸附与夹取")
    orig_est = (
        _dry_run_original_estimate(segments, keys, _src_of, unresolved)
        if (music is not None or target_lufs_val is not None)
        else {"lufs": None, "all_audio": False, "any_audio": False}
    )
    music_audio = _dry_run_music_audio(
        music=music,
        music_ok=music_ok,
        segments=segments,
        keys=keys,
        src_of=_src_of,
        duration=float(expected) if expected > 0 else float(planned),
        music_start=music_start,
        volume_spec=volume_spec,
        replace=music_replace,
        duck_requested=duck_requested,
        duck_db=duck_db_val,
        auto_gap_lu=music_auto_gap_lu,
        auto_target_lufs=music_auto_target_lufs,
        unresolved=unresolved,
        target_lufs=target_lufs_val,
        original_estimate=orig_est,
    )
    if music_audio is not None and (
        music_audio["volume_mode"] == "auto" or music_audio["duck_requested"]
    ):
        notes.append("配乐 auto 响度 / duck 数值为按源段预估值，成片以 render 实测为准")
    audio_target = _dry_run_audio_target(
        target_lufs_val, music_audio, orig_est, music_replace
    )
    if target_lufs_val is not None:
        notes.append(
            "终混响度目标字段为 dry-run 估算，成片以 render 实测为准；"
            "受真峰值限制（≤ -1.0 dBTP 限幅）可能达不到目标"
        )
    cuts_path = Path(str(out_path) + ".cuts.json")
    report: dict[str, Any] = {
        "ok": not errors,
        "dry_run": True,
        "errors": errors,
        "warnings": warnings,
        "out": str(out_path.resolve()),
        "planned_duration": round(planned, 3),
        "expected_duration": round(expected, 3),
        "fps": round(fps, 3),
        "fps_compensate": compensate,
        "fade_out": round(fade_out, 3),
        "black_tail": round(black_tail, 3),
        "fade_in": round(fade_in, 3),
        "black_head": round(black_head, 3),
        "music": str(music) if music is not None else None,
        "music_offset": round(float(snap_info["music_offset"]), 3),
        "music_grid": _compact_music_grid(snap_info.get("music_grid")),
        "snap": {"beats": bool(snap_beats), "motion": bool(snap_motion)},
        "audio_normalize": {
            "enabled": bool(audio_normalize),
            "seam_fade_ms": round(SEAM_FADE_SEC * 1000) if audio_normalize else 0,
        },
        "audio": audio_target,
        "target_lufs": audio_target["target_lufs"],
        "measured_lufs_before": audio_target["measured_lufs_before"],
        "measured_lufs_after": audio_target["measured_lufs_after"],
        "true_peak_db": audio_target["true_peak_db"],
        "snaps": snap_info["snaps"],
        "beats_film": snap_info["film_beats"],
        "seams_out": timeline_dry["seams_out"],
        "seams_planned": timeline_dry["seams_planned"],
        "cuts": timeline_dry["cuts"],
        "cuts_fixed": timeline_dry["cuts_fixed"],
        "cut_stats": timeline_dry["cut_stats"],
        "parts": part_meta,
        "overlaps": overlaps_dry,
        "effects": effects_dry,
        "segments": seg_views,
        "qc_preflight": qc_preflight,
        "subtitles": subtitle_report,
        "will_write": [str(out_path.resolve()), str(cuts_path.resolve())],
        "notes": notes,
    }
    if music_audio is not None:
        report["music_audio"] = music_audio
        report["volume_mode"] = music_audio["volume_mode"]
        report["computed_gain_db"] = music_audio["computed_gain_db"]
        report["original_lufs"] = music_audio["original_lufs"]
        report["music_lufs"] = music_audio["music_lufs"]
        report["music_duck"] = music_audio["duck"]
        report["music_duck_db"] = music_audio["duck_db"]
        report["music_duck_effective_db"] = music_audio.get("duck_effective_db")
        report["music_duck_requested"] = music_audio["duck_requested"]
        report["music_duck_skipped_reason"] = music_audio["duck_skipped_reason"]
    return report


_CUT_NAMES = {"start": "入点", "end": "出点", "seam_after": "接缝"}
_REASON_NAMES = {
    "music": "配乐节拍",
    "snap": "源节拍/静止点",
    "linkage": "首尾联动",
}


def format_dry_run(report: dict[str, Any]) -> str:
    verdict = "可渲染" if report["ok"] else "不可渲染"
    lines = [
        "# render 预检（dry-run · 不写文件）",
        (
            f"结论：{verdict} · 预计成片 {report['expected_duration']:.2f}s"
            f"（计划净时长 {report['planned_duration']:.2f}s）· 帧率 {report['fps']:g}"
        ),
        f"输出：{report['out']}",
    ]
    if "cuts" in report:
        cs = report.get("cut_stats") or {}
        line = (
            f"剪点：{cs.get('cuts', 0)} 刀 · 请求→实剪最大偏差 "
            f"{float(cs.get('max_abs_delta_ms') or 0.0):.1f}ms"
            f"（均值 {float(cs.get('mean_abs_delta_ms') or 0.0):.1f}ms）"
            f" · 帧补偿{'开' if report.get('fps_compensate') else '关'}"
        )
        if report.get("fps_compensate"):
            line += f"（校正 {report.get('cuts_fixed', 0)} 处）"
        if cs.get("max_abs_beat_err_ms") is not None:
            line += f" · 配乐拍点误差最大 {float(cs['max_abs_beat_err_ms']):.1f}ms"
        lines.append(line)
    pre = report.get("qc_preflight")
    if isinstance(pre, dict):
        internal = pre.get("internal_cuts") or []
        seams = pre.get("soft_seams") or []
        soft_count = sum(1 for s in seams if isinstance(s, dict) and s.get("soft"))
        lines.append(
            f"qc 预检：内部源剪点 {len(internal)} 个 · 硬接缝 {len(seams)} 处"
            f" · 疑似软接缝 {soft_count} 处"
        )
        for ic in internal[:8]:
            lines.append(
                f"  - 内部剪点 段{ic.get('segment')} 源 {float(ic.get('source_t', 0.0)):.2f}s"
                f" → 成片 {float(ic.get('out_t', 0.0)):.2f}s"
            )
        if len(internal) > 8:
            lines.append(
                f"  - …共 {len(internal)} 个内部剪点（完整见 --json qc_preflight.internal_cuts）"
            )
        for s in seams:
            if not isinstance(s, dict):
                continue
            state = "疑似软跳切（qc 可能检不出硬切）" if s.get("soft") else "明显硬切"
            lines.append(
                f"  - 接缝 段{s.get('after_segment')}→段{s.get('before_segment')}"
                f" @成片 {float(s.get('out_t', 0.0)):.2f}s："
                f"视觉差 {float(s.get('diff', 0.0)):.3f}"
                f"（阈值 {float(s.get('threshold', 0.0)):g}）· {state}"
            )
        for w in pre.get("warnings") or []:
            lines.append(f"  ! {w}")
    if report["errors"]:
        lines.append("错误：")
        lines.extend(f"  ✗ {e}" for e in report["errors"])
    if report["warnings"]:
        lines.append("警告：")
        lines.extend(f"  ! {w}" for w in report["warnings"])
    snap_cfg = report.get("snap", {})
    snaps = report.get("snaps") or []
    if snaps:
        lines.append("吸附预演：")
        for s in snaps:
            cut_name = _CUT_NAMES.get(str(s.get("cut")), str(s.get("cut")))
            ok = s.get("status") == "snapped"
            status = "吸附成功" if ok else "越界放弃"
            reason = _REASON_NAMES.get(str(s.get("reason")), str(s.get("reason") or ""))
            if ok:
                lines.append(
                    f"  - 段 {s['seg']} {cut_name}：原剪点 {s['before']:.2f}s → "
                    f"吸附后 {s['after']:.2f}s · 位移 {s['shift']:+.2f}s · "
                    f"{status}（{reason}）"
                )
            else:
                lines.append(
                    f"  - 段 {s['seg']} {cut_name}：原剪点 {s['before']:.2f}s → "
                    f"吸附后 {s['after']:.2f}s · 位移 {s['shift']:+.2f}s · "
                    f"{status}（候选 {s['candidate']:.2f}s；{reason}）"
                )
    elif snap_cfg.get("beats") or snap_cfg.get("motion"):
        lines.append("吸附预演：无剪口位移（未命中节拍/静止点）")
    if report.get("beats_film"):
        lines.append(
            f"配乐节拍：{len(report['beats_film'])} 个"
            f"（成片时间轴，偏移 {report.get('music_offset', 0):g}s）"
        )
    ovs = report.get("overlaps") or []
    if ovs:
        fr_total = sum(int(o.get("frames", 0)) for o in ovs)
        dur_total = sum(float(o.get("duration", 0.0)) for o in ovs)
        lines.append(
            f"重叠转场：{len(ovs)} 处 · 共 {fr_total} 帧（重叠时长合计 {dur_total:.2f}s，成片相应净缩短）"
        )
        for o in ovs:
            lines.append(
                f"  - 段 {o['after_segment']}→{o['before_segment']}：{o['effect']['type']} "
                f"重叠 {float(o.get('overlap', 0)):g}s → {o['frames']} 帧/{float(o.get('duration', 0)):.2f}s"
                f" @ 成片 {float(o.get('start_t', 0)):.2f}~{float(o.get('end_t', 0)):.2f}s"
            )
    fxs = report.get("effects") or []
    if fxs:
        lines.append(
            f"段内特效：{len(fxs)} 个 · 共 {sum(int(e.get('frames', 0)) for e in fxs)} 帧"
        )
        for e in fxs:
            lines.append(
                f"  - 段 {e['segment']} #{e['index']}：{e['effect']['type']} "
                f"成片 {float(e.get('out_start_t', 0)):.2f}~{float(e.get('out_end_t', 0)):.2f}s"
                f"（{e['frames']} 帧；段内相对 {float(e.get('start_t', 0)):g}~{float(e.get('end_t', 0)):g}s）"
            )
    lines.append("分段：")
    for s in report["segments"]:
        tail = ""
        if s.get("transition_after"):
            td = float(s.get("transition_duration", 0.0))
            tail = (
                f" → 转场 {s['transition_after']}（{td:g}s）"
                if td > 0
                else f" → 转场 {s['transition_after']}（缺料，跳过）"
            )
        oa = s.get("overlap_after")
        if isinstance(oa, dict):
            oa_fx = (oa.get("effect") or {}).get("type", "?")
            tail += f" → 重叠 {float(oa.get('overlap', 0)):g}s {oa_fx}"
        if s.get("effects"):
            tail += " → 特效 " + ",".join(
                str(x.get("effect", {}).get("type", "?")) for x in s["effects"]
            )
        clamp = "（超长已截）" if s.get("clamped") else ""
        m = s.get("matte")
        if isinstance(m, dict):
            mtarget = matte_target_label(m.get("targets"), m.get("target"))
            if m.get("exclude"):
                mtarget += " 排除" + "+".join(m.get("exclude") or [])
            mstate = (
                f"已缓存 {m.get('matte_id')}"
                if m.get("cached")
                else "缺缓存（先跑 cutlens matte）"
            )
            extras: list[str] = []
            if m.get("background_kind") == "transparent":
                extras.append("透明")
            if float(m.get("feather") or 0) > 0:
                extras.append(f"羽化 {float(m['feather']):g}px")
            if m.get("outline"):
                ol = m["outline"]
                extras.append(f"描边 {float(ol['width']):g}px {ol.get('color')}")
            if m.get("ranges"):
                extras.append("仅 " + ",".join(f"{a:g}-{b:g}s" for a, b in m["ranges"]))
            if m.get("hide"):
                extras.append("隐藏 " + ",".join(f"{a:g}-{b:g}s" for a, b in m["hide"]))
            if extras:
                mstate += "（" + " · ".join(extras) + "）"
            tail += f" → matte「{mtarget}」{mstate}"
        lines.append(
            f"  - 段 {s['index']} [{s['video_id']}] {s['start_t']:.2f}~{s['end_t']:.2f}s"
            f"（{s['duration']:.2f}s）{clamp}{tail} {s['reason']}"
        )
    sub = report.get("subtitles")
    if isinstance(sub, dict):
        st = sub.get("style") or {}
        sub_line = (
            f"字幕：{sub.get('count', 0)} 条（可渲染 {sub.get('rendered', 0)} 条）"
        )
        rng = sub.get("range")
        if isinstance(rng, dict) and "start" in rng and "end" in rng:
            sub_line += f" · 时间 {rng['start']:.2f}–{rng['end']:.2f}s"
        if isinstance(st, dict) and st:
            sub_line += (
                f" · 字体 {st.get('font')} · 字号 {st.get('size')}px"
                f" · {st.get('position')}"
            )
        if sub.get("files"):
            sub_line += " · 文件 " + "；".join(str(x) for x in sub["files"])
        lines.append(sub_line)
    if report.get("music"):
        lines.append(f"配乐：{report['music']}")
    ma = report.get("music_audio")
    if isinstance(ma, dict) and (
        ma.get("volume_mode") == "auto" or ma.get("duck_requested")
    ):
        parts: list[str] = []
        if ma.get("volume_mode") == "auto":
            seg = "音量 auto"
            gain = ma.get("computed_gain_db")
            if gain is not None:
                seg += f" → {float(gain):+.1f} dB（倍率 {float(ma.get('volume') or 0):.3g}）"
            if ma.get("original_lufs") is not None:
                seg += f" · 原声 {float(ma['original_lufs']):.1f} LUFS"
            if ma.get("music_lufs") is not None:
                seg += f" · BGM {float(ma['music_lufs']):.1f} LUFS"
            if ma.get("auto_fallback"):
                seg += f" · 回退：{ma['auto_fallback']}"
            parts.append(seg)
        else:
            parts.append(f"音量 {float(ma.get('volume') or 0):g}")
        if ma.get("duck"):
            thr = ma.get("duck_threshold_db")
            eff = ma.get("duck_effective_db")
            seg = f"duck 开启 {float(ma.get('duck_db') or 0):g}dB"
            extra: list[str] = []
            if eff is not None:
                extra.append(f"预估实际≈{float(eff):.1f}dB")
            if thr is not None:
                extra.append(f"阈值 {float(thr):.1f} dB")
            parts.append(seg + (f"（{'，'.join(extra)}）" if extra else ""))
        elif ma.get("duck_requested"):
            parts.append(f"duck 跳过（{ma.get('duck_skipped_reason') or '-'}）")
        lines.append("配乐处理：" + " · ".join(parts))
    audio_cfg = report.get("audio_normalize")
    if isinstance(audio_cfg, dict):
        if audio_cfg.get("enabled"):
            lines.append("音频：默认温和均衡（跨段响度对齐 + 接缝 50ms 短淡；BGM 轨不压）")
        else:
            lines.append("音频：均衡已关闭（--no-audio-normalize）")
    au = report.get("audio")
    if isinstance(au, dict) and au.get("target_lufs") is not None:
        tgt = float(au["target_lufs"])
        if au.get("skipped_reason"):
            lines.append(f"响度目标：{tgt:g} LUFS · 跳过（{au['skipped_reason']}）")
        else:
            before = au.get("measured_lufs_before")
            before_s = f"估算 {float(before):.1f} → " if before is not None else ""
            lines.append(
                f"响度目标：{tgt:g} LUFS（{before_s}{tgt:.1f} LUFS；"
                "真峰值 ≤ -1.0 dBTP 限幅，受真峰值限制可能达不到目标；"
                "dry-run 估算，成片以 render 实测为准）"
            )
    for note in report.get("notes", []):
        lines.append(f"注：{note}")
    return "\n".join(lines)


# ── render --preflight / --verify ──────────────────────────────────────

PREFLIGHT_VERIFY_EXIT_CODE = 3
VERIFY_ISSUE_LIMIT = 8
FLOW_OK_MIN_SCORE = 7
_PREFLIGHT_ERROR_MAX = 160


def _clip_short(value: Any, limit: int = 80) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1] + "…"


def _preflight_lint_block(
    plan: dict[str, Any],
    plan_path: Path | None,
    *,
    recipe_name: str = "high-energy",
    style: str | None = None,
) -> dict[str, Any]:
    from cutlens.lint import run_lint
    from cutlens.recipes import get_recipe

    try:
        report = run_lint(
            plan,
            get_recipe(recipe_name),
            plan_path=plan_path,
            style=style or None,
        )
    except Exception as e:  # noqa: BLE001 - lint 失败计入预检错误
        return {
            "ok": False,
            "errors": [{"code": "LINT_ERROR", "message": _clip_short(str(e))}],
            "error_count": 1,
            "warning_count": 0,
            "suppressed": 0,
            "style": None,
        }
    return {
        "ok": not report.errors,
        "errors": [
            {"code": f.rule, "message": _clip_short(f.message)}
            for f in report.errors[:VERIFY_ISSUE_LIMIT]
        ],
        "error_count": len(report.errors),
        "warning_count": len(report.warnings),
        "suppressed": len(report.suppressed),
        "style": report.style,
    }


def _preflight_repeats_block(
    ws: Workspace | None, plan_path: Path | None
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": True,
        "candidates": 0,
        "cross_segment": 0,
        "source_overlaps": 0,
        "skipped": False,
        "warning": None,
    }
    if ws is None or plan_path is None:
        out["skipped"] = True
        return out
    from cutlens.repeats import RepeatParams, scan_plan

    try:
        payload = scan_plan(ws, plan_path, RepeatParams())
    except Exception as e:  # noqa: BLE001 - 重复扫描失败只作警告
        out["skipped"] = True
        out["warning"] = f"重复检查跳过：{_clip_short(e, 120)}"
        return out
    candidates = list(payload.get("candidates") or [])
    out["candidates"] = len(candidates)
    out["cross_segment"] = sum(
        1 for c in candidates if isinstance(c, dict) and c.get("cross_segment")
    )
    out["source_overlaps"] = len(list(payload.get("source_overlaps") or []))
    return out


def build_preflight(
    plan: dict[str, Any],
    plan_path: Path | None,
    dry_report: dict[str, Any],
    *,
    ws: Workspace | None = None,
    recipe_name: str = "high-energy",
    lint_style: str | None = None,
) -> dict[str, Any]:
    """汇总预检：lint（error 阻断）+ repeats（只告警）+ dry-run qc_preflight。"""
    lint = _preflight_lint_block(
        plan, plan_path, recipe_name=recipe_name, style=lint_style
    )
    repeats = _preflight_repeats_block(ws, plan_path)
    qc_pre = dry_report.get("qc_preflight") if isinstance(dry_report, dict) else {}
    qc_pre = qc_pre if isinstance(qc_pre, dict) else {}
    internal = list(qc_pre.get("internal_cuts") or [])
    seams = list(qc_pre.get("soft_seams") or [])
    soft = [s for s in seams if isinstance(s, dict) and s.get("soft")]
    qc_warnings = [str(w) for w in (qc_pre.get("warnings") or [])]
    qc_summary = {
        "internal_cuts": len(internal),
        "soft_seams": len(soft),
        "seams": len(seams),
        "warnings": len(qc_warnings),
    }
    render_errors = [str(e) for e in (dry_report.get("errors") or [])]
    render_warnings = [str(w) for w in (dry_report.get("warnings") or [])]
    errors: list[str] = [
        _clip_short(
            f"lint {item['code']}: {item['message']}", _PREFLIGHT_ERROR_MAX
        )
        for item in lint["errors"]
    ]
    errors.extend(_clip_short(e, _PREFLIGHT_ERROR_MAX) for e in render_errors)
    if not dry_report.get("ok", True) and not render_errors:
        errors.append("render 校验未通过")
    warnings: list[str] = []
    warnings.extend(_clip_short(w, _PREFLIGHT_ERROR_MAX) for w in render_warnings)
    warnings.extend(_clip_short(w, _PREFLIGHT_ERROR_MAX) for w in qc_warnings)
    if repeats.get("warning"):
        warnings.append(_clip_short(str(repeats["warning"]), _PREFLIGHT_ERROR_MAX))
    rep_warn = int(repeats["candidates"]) + int(repeats["source_overlaps"])
    if rep_warn:
        warnings.append(
            f"重复画面候选 {repeats['candidates']}（跨段 {repeats['cross_segment']}）"
            f"；同源区间重用 {repeats['source_overlaps']} 处"
        )
    counts = {
        "lint": int(lint["warning_count"]),
        "render": len(render_warnings),
        "repeats": rep_warn + (1 if repeats.get("warning") else 0),
        "qc_preflight": len(qc_warnings),
    }
    counts["total"] = sum(int(v) for v in counts.values())
    return {
        "ok": not errors,
        "lint": lint,
        "repeats": repeats,
        "qc_preflight": qc_summary,
        "errors": errors,
        "warnings": warnings[:VERIFY_ISSUE_LIMIT],
        "warning_counts": counts,
        "dry_run_ok": bool(dry_report.get("ok")),
    }


def build_preflight_error(message: str) -> dict[str, Any]:
    """预检前置步骤（如计划解析）直接失败时的紧凑块。"""
    return {
        "ok": False,
        "lint": {
            "ok": False,
            "errors": [],
            "error_count": 0,
            "warning_count": 0,
            "suppressed": 0,
            "style": None,
        },
        "repeats": {
            "ok": True,
            "candidates": 0,
            "cross_segment": 0,
            "source_overlaps": 0,
            "skipped": True,
            "warning": None,
        },
        "qc_preflight": {
            "internal_cuts": 0,
            "soft_seams": 0,
            "seams": 0,
            "warnings": 0,
        },
        "errors": [_clip_short(message, _PREFLIGHT_ERROR_MAX)],
        "warnings": [],
        "warning_counts": {
            "lint": 0,
            "render": 0,
            "repeats": 0,
            "qc_preflight": 0,
            "total": 0,
        },
        "dry_run_ok": False,
    }


def format_preflight_text(preflight: dict[str, Any]) -> str:
    lint = preflight.get("lint") or {}
    repeats = preflight.get("repeats") or {}
    qc = preflight.get("qc_preflight") or {}
    counts = preflight.get("warning_counts") or {}
    ok = bool(preflight.get("ok"))
    line = (
        f"preflight ok={'true' if ok else 'false'}"
        f" | lint errors={int(lint.get('error_count') or 0)}"
        f" warnings={int(lint.get('warning_count') or 0)}"
        f" | repeats candidates={int(repeats.get('candidates') or 0)}"
        f" cross={int(repeats.get('cross_segment') or 0)}"
        f" overlaps={int(repeats.get('source_overlaps') or 0)}"
        f" | qc_preflight internal_cuts={int(qc.get('internal_cuts') or 0)}"
        f" soft_seams={int(qc.get('soft_seams') or 0)}"
        f" | warnings={int(counts.get('total') or 0)}"
    )
    if ok:
        return line
    lines = [line]
    for err in list(preflight.get("errors") or [])[:VERIFY_ISSUE_LIMIT]:
        lines.append(f"错误: {_clip_short(err, _PREFLIGHT_ERROR_MAX)}")
    return "\n".join(lines)


def _summarize_qc_payload(qc_payload: dict[str, Any]) -> dict[str, Any]:
    issues = [i for i in (qc_payload.get("issues") or []) if isinstance(i, dict)]
    cuts = qc_payload.get("cuts")
    cuts = cuts if isinstance(cuts, dict) else {}
    check = cuts.get("check")
    check = check if isinstance(check, dict) else {}
    ac = qc_payload.get("audio_check")
    ac = ac if isinstance(ac, dict) else {}
    duration_ok = True
    dur = qc_payload.get("duration")
    if isinstance(dur, dict) and dur.get("expected") is not None:
        duration_ok = not any(i.get("code") == "DURATION_MISMATCH" for i in issues)
    return {
        "ok": bool(qc_payload.get("ok")),
        "verdict": qc_payload.get("verdict"),
        "issues": [
            {
                "code": str(item.get("code") or ""),
                "message": _clip_short(item.get("message")),
            }
            for item in issues[:VERIFY_ISSUE_LIMIT]
        ],
        "issue_count": len(issues),
        "audio_check": {
            "status": str(ac.get("status") or "skipped"),
            "max_lag_ms": ac.get("max_lag_ms"),
            "mismatches": len(ac.get("mismatches") or []),
            "skipped": int(ac.get("skipped") or 0),
        },
        "cuts": {
            "expected": int(check.get("expected") or 0) if check else 0,
            "detected": int(cuts.get("detected") or 0),
            "missing": len(check.get("missing") or []) if check else 0,
            "extra": len(check.get("extra") or []) if check else 0,
        },
        "duration_ok": duration_ok,
    }


def _summarize_flow_report(flow_report: dict[str, Any]) -> dict[str, Any]:
    findings = [
        f for f in (flow_report.get("findings") or []) if isinstance(f, dict)
    ]
    by_rule: dict[str, int] = {}
    for finding in findings:
        rule = str(finding.get("rule") or "")
        by_rule[rule] = by_rule.get(rule, 0) + 1
    score = int(flow_report.get("score") or 0)
    errors = sum(1 for f in findings if f.get("level") == "error")
    return {
        "ok": score >= FLOW_OK_MIN_SCORE and errors == 0,
        "score": score,
        "verdict": flow_report.get("verdict"),
        "recipe": flow_report.get("recipe"),
        "style": flow_report.get("style"),
        "counts": {
            "findings": len(findings),
            "warn": len(findings) - errors,
            "error": errors,
            "by_rule": dict(sorted(by_rule.items())),
        },
        "issues": [
            {
                "rule": str(f.get("rule") or ""),
                "level": str(f.get("level") or "warn"),
                "message": _clip_short(f.get("message")),
            }
            for f in findings[:VERIFY_ISSUE_LIMIT]
        ],
    }


def build_verify_payload(
    qc_payload: dict[str, Any] | None,
    flow_report: dict[str, Any] | None,
    *,
    qc_error: str | None = None,
    flow_error: str | None = None,
    flow_recipe: str | None = None,
    flow_style: str | None = None,
) -> dict[str, Any]:
    if qc_payload is None:
        qc: dict[str, Any] = {
            "ok": False,
            "verdict": "fail",
            "issues": [
                {
                    "code": "VERIFY_QC_FAILED",
                    "message": _clip_short(qc_error or "qc 未执行"),
                }
            ],
            "issue_count": 1,
            "audio_check": {
                "status": "skipped",
                "max_lag_ms": None,
                "mismatches": 0,
                "skipped": 0,
            },
            "cuts": {
                "expected": 0,
                "detected": 0,
                "missing": 0,
                "extra": 0,
            },
            "duration_ok": False,
        }
    else:
        qc = _summarize_qc_payload(qc_payload)
    if flow_report is None:
        flow: dict[str, Any] = {
            "ok": False,
            "score": 0,
            "verdict": _clip_short(flow_error or "flow-check 未执行"),
            "recipe": flow_recipe,
            "style": flow_style,
            "counts": {
                "findings": 0,
                "warn": 0,
                "error": 1,
                "by_rule": {},
            },
            "issues": [
                {
                    "rule": "FLOW_ERROR",
                    "level": "error",
                    "message": _clip_short(flow_error or "flow-check 未执行"),
                }
            ],
        }
    else:
        flow = _summarize_flow_report(flow_report)
        if flow.get("recipe") is None and flow_recipe is not None:
            flow["recipe"] = flow_recipe
        if flow.get("style") is None and flow_style is not None:
            flow["style"] = flow_style
    return {
        "qc": qc,
        "flow_check": flow,
        "failed": not qc["ok"] or not flow["ok"],
    }


VERIFY_FLOW_RECIPES = {
    "standard": "high-energy",
    "long_take": "long-take",
    "full_clip": "high-energy",
}


def resolve_verify_flow(
    plan: dict[str, Any] | None, recipe_name: str | None = None
) -> tuple[str, str, bool]:
    """解析 --verify 的 (lint style, flow 配方, 是否抑制 A2 长度警告)。

    未显式给 recipe_name 时按 plan 顶层 style 映射：standard→high-energy、
    long_take/story→long-take、full_clip→high-energy 且不报 A2 节奏长度；
    显式 recipe_name 优先（full_clip 的 A2 抑制只在按 style 自动映射时生效）。
    """
    from cutlens.lint import normalize_lint_style
    from cutlens.recipes import get_recipe

    raw_style = plan.get("style") if isinstance(plan, dict) else None
    try:
        style = normalize_lint_style(raw_style)
    except ValueError:
        style = "standard"
    if recipe_name not in (None, ""):
        name = str(recipe_name)
        try:
            get_recipe(name)
        except KeyError as e:
            message = str(e.args[0]) if e.args else f"未知配方：{name}"
            raise ValueError(message) from None
        return style, name, False
    name = VERIFY_FLOW_RECIPES.get(style, "high-energy")
    return style, name, style == "full_clip"


def run_verify(
    out_path: Path,
    *,
    ws: Workspace | None = None,
    plan: dict[str, Any] | None = None,
    recipe_name: str | None = None,
    audio_check: bool = True,
    audio_lag_ms: float | None = None,
) -> dict[str, Any]:
    """成片验收：qc(--expected-edl cuts.json，含 audio_check) + flow-check。

    recipe_name 省略时 flow-check 配方按 plan 顶层 style 映射（见
    resolve_verify_flow）；显式 recipe_name 覆盖映射。
    """
    cuts_path = Path(str(out_path) + ".cuts.json")
    cuts_plan = plan
    qc_payload: dict[str, Any] | None = None
    qc_error: str | None = None
    try:
        from cutlens.qc import DEFAULT_AUDIO_LAG_MS, analyze_qc, load_edl

        workspace = Path(ws.root).resolve() if ws is not None else None
        edl: dict[str, Any] | None = None
        if cuts_path.is_file():
            edl = load_edl(cuts_path)
            if cuts_plan is None:
                try:
                    raw = json.loads(cuts_path.read_text(encoding="utf-8-sig"))
                    if isinstance(raw, dict) and isinstance(raw.get("plan"), dict):
                        cuts_plan = raw["plan"]
                except (OSError, ValueError):
                    cuts_plan = None
        lag_ms = DEFAULT_AUDIO_LAG_MS if audio_lag_ms is None else float(audio_lag_ms)
        if edl is not None:
            qc_payload = analyze_qc(
                out_path,
                expected_duration=edl.get("duration"),
                expected_cuts=edl.get("cuts"),
                internal_cuts=list(edl.get("internal_cuts") or []),
                non_cut_windows=list(edl.get("non_cut_windows") or []),
                audio_parts=edl.get("parts"),
                music=edl.get("music"),
                audio_check=audio_check,
                audio_lag_ms=lag_ms,
                head_black=float(edl.get("black_head") or 0.0),
                black_windows=edl.get("black_windows"),
                workspace=workspace,
            )
        else:
            qc_payload = analyze_qc(
                out_path,
                audio_check=False,
                audio_lag_ms=lag_ms,
                workspace=workspace,
            )
    except Exception as e:  # noqa: BLE001 - 验收失败写入 verify 块
        qc_error = str(e)
    flow_report: dict[str, Any] | None = None
    flow_error: str | None = None
    flow_recipe: str | None = None
    flow_style: str | None = None
    try:
        from cutlens.flowcheck import flow_check

        flow_style, flow_recipe, suppress_a2_length = resolve_verify_flow(
            cuts_plan if isinstance(cuts_plan, dict) else None, recipe_name
        )
        video_id: str | None = None
        if ws is not None and isinstance(cuts_plan, dict) and cuts_plan.get("video"):
            try:
                video_id = FrameIndex(ws).resolve_video(str(cuts_plan["video"]))
            except Exception:  # noqa: BLE001 - 未索引时只按成片做流畅度体检
                video_id = None
        flow_report = flow_check(
            out_path,
            plan=cuts_plan if isinstance(cuts_plan, dict) else None,
            recipe_name=flow_recipe,
            ws=ws if video_id is not None else None,
            video_id=video_id,
            style=flow_style,
            suppress_a2_length=suppress_a2_length,
        )
    except Exception as e:  # noqa: BLE001
        flow_error = str(e)
    return build_verify_payload(
        qc_payload,
        flow_report,
        qc_error=qc_error,
        flow_error=flow_error,
        flow_recipe=flow_recipe,
        flow_style=flow_style,
    )


def format_verify_text(verify: dict[str, Any]) -> str:
    qc = verify.get("qc") if isinstance(verify.get("qc"), dict) else {}
    flow = (
        verify.get("flow_check")
        if isinstance(verify.get("flow_check"), dict)
        else {}
    )
    ac = qc.get("audio_check") if isinstance(qc.get("audio_check"), dict) else {}
    cuts = qc.get("cuts") if isinstance(qc.get("cuts"), dict) else {}
    counts = flow.get("counts") if isinstance(flow.get("counts"), dict) else {}
    failed = bool(verify.get("failed"))
    line = (
        f"verify ok={'false' if failed else 'true'}"
        f" | qc={qc.get('verdict')} ok={'true' if qc.get('ok') else 'false'}"
        f" issues={int(qc.get('issue_count') or 0)}"
        f" audio_check={ac.get('status') or 'skipped'}"
        f"(max_lag_ms={ac.get('max_lag_ms')},"
        f"mismatches={int(ac.get('mismatches') or 0)},"
        f"skipped={int(ac.get('skipped') or 0)})"
        f" cuts={int(cuts.get('detected') or 0)}/{int(cuts.get('expected') or 0)}"
        f" | flow_check ok={'true' if flow.get('ok') else 'false'}"
        f" score={int(flow.get('score') or 0)}/10"
        f" findings={int(counts.get('findings') or 0)}"
    )
    if not failed:
        return line
    details: list[str] = []
    qc_issues = [i for i in (qc.get("issues") or []) if isinstance(i, dict)]
    if qc_issues:
        details.append(
            f"qc {qc_issues[0].get('code')}: {_clip_short(qc_issues[0].get('message'))}"
        )
    flow_issues = [i for i in (flow.get("issues") or []) if isinstance(i, dict)]
    if flow_issues:
        details.append(
            f"flow {flow_issues[0].get('rule')}: {_clip_short(flow_issues[0].get('message'))}"
        )
    if details:
        line += "\n  " + "；".join(details)
    return line
