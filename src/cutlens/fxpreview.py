"""预览命令内核：只解码所选源帧、执行某段 effects（内建 + 自定义插件），输出带标签拼图。

不渲染任何视频、不调用编码器；回调 ctx 与正式渲染（fxrender.apply_segment_effects）一致：
width/height/fps/frame_count/duration/params/plan_dir/frame_index/effect_frame_index/
effect_frame_count/effect_index/effect_type/segment_index/t/u。画布与默认 render_fps
按 render_plan 同规则取计划主源（segments[0].video 或 plan.video）决定；--frames 是
所选段源视频的 0 基帧号，仅用所选段源帧率换算源时间与段局部渲染帧号。planar_replace
自动色键与正式渲染一样先预扫效果帧范围（prepare_track_quads），插值/平滑与成片一致，
默认阈值按真实绿板调校（key_color=#008000、hue_range=45、min_saturation=0.25、
min_area_fraction=0.001 等，见 effects.py 的 planar_replace 说明）；track JSON 同时
接受 4 个 [x,y] 角点与扁平 8 数字 [x1,y1,x2,y2,x3,y3,x4,y4] 两种 quad 写法。
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cutlens.effects import EffectError, resolve_segment_hook
from cutlens.fxrender import RawFrameReader, apply_segment_effects

_FRAME_SPLIT_RE = re.compile(r"[\s,，;；]+")
_FRAME_INT_RE = re.compile(r"^[+-]?\d+$")
_SHEET_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
_LABEL_FONT_CANDIDATES = (
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)


class PreviewError(ValueError):
    """预览失败（带结构化 code/message/hint，供 CLI 输出中文 JSON 错误）。"""

    def __init__(self, code: str, message: str, hint: str = "", exit_code: int = 1) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.exit_code = exit_code


def parse_frames_spec(spec: str) -> list[int]:
    """解析 --frames '48,300'（逗号/空白分隔的 0 基源帧号），去重保序。"""
    tokens = [t for t in _FRAME_SPLIT_RE.split(str(spec or "").strip()) if t]
    if not tokens:
        raise PreviewError(
            "PREVIEW_BAD_FRAMES",
            f"--frames 为空或无效：{spec!r}（示例：--frames 48,300）",
            "帧号是源视频的 0 基帧号，逗号分隔",
            2,
        )
    out: list[int] = []
    for tok in tokens:
        if not _FRAME_INT_RE.match(tok):
            raise PreviewError(
                "PREVIEW_BAD_FRAMES",
                f"--frames 里的 {tok!r} 不是整数帧号（示例：--frames 48,300）",
                "帧号是源视频的 0 基帧号，逗号分隔",
                2,
            )
        val = int(tok)
        if val not in out:
            out.append(val)
    return out


def _resolve_video(
    raw: str | None,
    workspace: Path | None,
    *,
    label: str,
    segment_no: int | None = None,
) -> Path:
    if not raw:
        if segment_no is not None:
            msg = f"段 {segment_no} 未指定 video，计划也没有默认 video"
        else:
            msg = f"{label}未指定（计划 segments[0].video 与 plan.video 都为空）"
        raise PreviewError(
            "PREVIEW_NO_VIDEO",
            msg,
            "在计划的 video 或该段 video 写源视频路径（或工作区视频 id）",
            2,
        )
    p = Path(raw)
    if p.is_file():
        return p.resolve()
    ws_root = Path(workspace) if workspace is not None else Path("cutlens-ws")
    db = ws_root / "cutlens.sqlite"
    if db.is_file():
        from cutlens.index import FrameIndex
        from cutlens.workspace import Workspace

        index = FrameIndex(Workspace(ws_root))
        try:
            vid = index.resolve_video(raw)
        except KeyError:
            vid = None
        if vid is not None:
            row = index.get_video(vid)
            if row is not None:
                sp = Path(str(row["path"]))
                if sp.is_file():
                    return sp.resolve()
                raise PreviewError(
                    "PREVIEW_NO_VIDEO",
                    f"工作区索引里的{label}文件不存在：{sp}",
                    "重新 cutlens prep 入库，或把计划 video 改成存在的文件路径",
                    1,
                )
    raise PreviewError(
        "PREVIEW_NO_VIDEO",
        f"找不到{label}：{raw}（既不是本地文件，也不在工作区索引中）",
        f"检查 video 路径，或先 cutlens prep 把视频入库到 {ws_root}",
        2,
    )


def _load_label_font(size: int) -> Any:
    for cand in _LABEL_FONT_CANDIDATES:
        cp = Path(cand)
        if cp.is_file():
            try:
                return ImageFont.truetype(str(cp), size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _save_contact_sheet(
    rendered: list[np.ndarray],
    frames_meta: list[dict[str, Any]],
    out_path: Path,
    canvas: tuple[int, int],
) -> None:
    n = len(rendered)
    cols = max(1, math.ceil(math.sqrt(float(max(1, n)))))
    rows = math.ceil(max(1, n) / cols)
    cell_w = 360
    cell_h = max(2, round(cell_w * canvas[1] / max(1, canvas[0])))
    label_h = 24
    pad = 6
    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = pad + rows * (cell_h + label_h + pad)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (14, 14, 18))
    draw = ImageDraw.Draw(sheet)
    font = _load_label_font(14)
    for idx, (arr, meta) in enumerate(zip(rendered, frames_meta, strict=True)):
        r, c = divmod(idx, cols)
        x = pad + c * (cell_w + pad)
        y = pad + r * (cell_h + label_h + pad)
        thumb = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8)).resize(
            (cell_w, cell_h), Image.Resampling.BILINEAR
        )
        sheet.paste(thumb, (x, y))
        label = f"#{idx + 1} f={meta['src_frame']} t={float(meta['src_t']):.2f}s"
        draw.text((x + 4, y + cell_h + 4), label, fill=(235, 235, 240), font=font)
    suffix = out_path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        sheet.save(out_path, format="JPEG", quality=88)
    elif suffix == ".png":
        sheet.save(out_path, format="PNG")
    else:
        sheet.save(out_path, format="WEBP", quality=88)


def preview_segment(
    plan_path: Path,
    segment_no: int,
    *,
    frames: str | None = None,
    count: int = 6,
    sheet: Path | None = None,
    workspace: Path | None = None,
) -> dict[str, Any]:
    """执行计划某段 effects 于选定源帧，写出带标签拼图并返回结构化结果。"""
    t_start = time.perf_counter()
    from cutlens.render import _segments_of, load_plan
    from cutlens.video import probe_video

    plan_file = Path(plan_path)
    if not plan_file.is_file():
        raise PreviewError(
            "PREVIEW_PLAN_NOT_FOUND",
            f"计划文件不存在：{plan_file}",
            "检查 PLAN 路径（由 AI 写出的剪辑计划 JSON）",
            1,
        )
    try:
        plan = load_plan(plan_file)
    except Exception as e:
        raise PreviewError(
            "PREVIEW_PLAN_INVALID",
            f"计划文件无效：{e}",
            "检查计划 JSON 格式与 segments 的 start_t/end_t",
            1,
        ) from e
    try:
        segments = _segments_of(plan)
    except Exception as e:
        raise PreviewError(
            "PREVIEW_PLAN_INVALID",
            f"计划中的 effects 无效：{e}",
            "检查 effects 类型/参数（如 planar_replace 的 image/track/参数）",
            1,
        ) from e
    n_seg = len(segments)
    if segment_no < 1 or segment_no > n_seg:
        raise PreviewError(
            "PREVIEW_BAD_SEGMENT",
            f"段号 {segment_no} 超出计划范围（共 {n_seg} 段，段号从 1 开始）",
            f"用 --segment 1..{n_seg}（与计划 segments 顺序一致）",
            2,
        )
    seg = segments[segment_no - 1]
    if not seg.effects:
        raise PreviewError(
            "PREVIEW_NO_EFFECTS",
            f"段 {segment_no} 没有 effects，无特效可预览",
            "先在该段计划里写 effects（如 planar_replace / mask_focus / custom）",
            1,
        )
    plan_dir = plan_file.resolve().parent
    default_raw = str(plan["video"]) if plan.get("video") else None
    selected_raw = seg.video or default_raw
    primary_raw = segments[0].video or default_raw
    source = _resolve_video(
        selected_raw, workspace, label="源视频", segment_no=segment_no
    )
    primary_source = _resolve_video(primary_raw, workspace, label="主源视频")
    try:
        info = probe_video(source)
    except Exception as e:
        raise PreviewError(
            "PREVIEW_VIDEO_FAILED",
            f"无法读取源视频信息：{source}（{e}）",
            "确认 ffmpeg/ffprobe 可用且源文件是有效视频",
            1,
        ) from e
    if primary_source == source:
        primary_info = info
    else:
        try:
            primary_info = probe_video(primary_source)
        except Exception as e:
            raise PreviewError(
                "PREVIEW_VIDEO_FAILED",
                f"无法读取主源视频信息：{primary_source}（{e}）",
                "确认 ffmpeg/ffprobe 可用且主源文件是有效视频（画布/帧率按主源决定）",
                1,
            ) from e
    src_fps = float(info.fps or 0.0)
    if src_fps <= 0:
        raise PreviewError(
            "PREVIEW_VIDEO_FAILED",
            f"源视频帧率无效：{source}（fps={info.fps!r}）",
            "用 ffprobe 检查源视频帧率",
            1,
        )
    primary_fps = float(primary_info.fps or 0.0)
    if primary_fps <= 0:
        raise PreviewError(
            "PREVIEW_VIDEO_FAILED",
            f"主源视频帧率无效：{primary_source}（fps={primary_info.fps!r}）",
            "用 ffprobe 检查主源视频帧率",
            1,
        )
    # 画布与默认帧率跟 render_plan 同规则：取计划主源（segments[0].video 或 plan.video）
    cw = max(2, min(1280, int(primary_info.width))) // 2 * 2
    ch = max(2, round(primary_info.height * cw / max(1, int(primary_info.width)))) // 2 * 2
    canvas = (cw, ch)
    render_fps = round(min(primary_fps, 30.0), 3) or 30.0

    start_frame = max(0, math.ceil(seg.start_t * src_fps - 1e-6))
    end_frame_excl = math.ceil(seg.end_t * src_fps - 1e-6)
    if info.duration and info.duration > 0:
        total_src = round(info.duration * src_fps)
        if total_src > 0:
            end_frame_excl = min(end_frame_excl, total_src)
    if end_frame_excl <= start_frame:
        raise PreviewError(
            "PREVIEW_BAD_SEGMENT",
            f"段 {segment_no} 的源帧范围为空（{seg.start_t:g}–{seg.end_t:g}s @ {src_fps:g}fps）",
            "检查该段 start_t/end_t 是否落在源视频时长内",
            2,
        )

    if frames is not None:
        chosen = parse_frames_spec(frames)
        for i in chosen:
            if i < start_frame or i >= end_frame_excl:
                raise PreviewError(
                    "PREVIEW_BAD_FRAMES",
                    f"帧 {i} 不在段 {segment_no} 的源帧范围内（允许 {start_frame}..{end_frame_excl - 1}）",
                    "帧号是源视频的 0 基帧号（不是计划秒数或成片帧号）",
                    2,
                )
    else:
        if count < 1:
            raise PreviewError(
                "PREVIEW_BAD_FRAMES",
                f"--count 必须是 >=1 的整数（当前 {count}）",
                "例如 --count 6",
                2,
            )
        n_range = end_frame_excl - start_frame
        if count >= n_range:
            chosen = list(range(start_frame, end_frame_excl))
        elif count == 1:
            chosen = [start_frame]
        else:
            picked = [
                start_frame + round(i * (n_range - 1) / float(count - 1))
                for i in range(count)
            ]
            chosen = []
            for v in picked:
                if not chosen or chosen[-1] != v:
                    chosen.append(v)

    seg_total_frames = max(1, round((seg.end_t - seg.start_t) * render_fps))
    chosen_locals: list[int] = []
    for src_frame in chosen:
        local = round((src_frame - start_frame) * render_fps / src_fps)
        chosen_locals.append(max(0, min(seg_total_frames - 1, local)))
    effs: list[dict[str, Any]] = []
    effects_meta: list[dict[str, Any]] = []
    for eidx, se in enumerate(seg.effects):
        what = f"段 {segment_no} effects[{eidx + 1}]"
        f0 = round(se.start_t * render_fps)
        f1_raw = seg_total_frames if se.end_t is None else round(se.end_t * render_fps)
        f1 = min(f1_raw, seg_total_frames)
        if f0 >= seg_total_frames:
            raise PreviewError(
                "PREVIEW_FX_FAILED",
                f"{what} 起点 {se.start_t:g}s 超出段可渲染帧范围"
                f"（{seg_total_frames} 帧 @ {render_fps:g}fps）",
                "缩短 start_t 或检查段落时长",
                1,
            )
        if f1 <= f0:
            raise PreviewError(
                "PREVIEW_FX_FAILED",
                f"{what} 有效帧区间为空（start_t={se.start_t:g}s，end_t={se.end_t}）",
                "让 end_t-start_t 至少 1 帧",
                1,
            )
        try:
            hook = resolve_segment_hook(se.effect, plan_dir, what=what)
        except EffectError as e:
            raise PreviewError(
                "PREVIEW_FX_FAILED",
                f"特效不可用：{e}",
                "检查 image/track 路径与 JSON、效果参数或 custom 模块",
                1,
            ) from e
        eff_entry: dict[str, Any] = {
            "effect": se.effect,
            "index": eidx,
            "start_frame": f0,
            "end_frame": f1,
            "hook": hook,
        }
        if (
            se.effect.type == "planar_replace"
            and not se.effect.params.get("track")
            and any(f0 <= loc < f1 for loc in chosen_locals)
        ):
            from cutlens.planar import prepare_track_quads

            try:
                eff_entry["planar_quads"] = prepare_track_quads(
                    se.effect,
                    source=source,
                    start_t=float(seg.start_t) + f0 / float(render_fps),
                    count=f1 - f0,
                    li_start=0,
                    canvas=canvas,
                    fps=render_fps,
                    what=what,
                )
            except EffectError as e:
                raise PreviewError(
                    "PREVIEW_FX_FAILED",
                    f"自动色键预扫失败：{e}",
                    "检查源视频、ffmpeg 与 planar_replace 跟踪参数"
                    "（key_color/hue_range/min_saturation/min_area_fraction 等）",
                    1,
                ) from e
        effs.append(eff_entry)
        effects_meta.append(
            {
                "index": eidx + 1,
                "type": se.effect.type,
                "start_t": se.start_t,
                "end_t": se.end_t,
                "params": dict(se.effect.params),
            }
        )

    rendered: list[np.ndarray] = []
    frames_meta: list[dict[str, Any]] = []
    for cell_idx, (src_frame, local) in enumerate(
        zip(chosen, chosen_locals, strict=True)
    ):
        t_src = src_frame / src_fps
        try:
            with RawFrameReader(
                source, t_src, 1, canvas, src_fps, what="预览解码源帧"
            ) as reader:
                frame = reader.read_frame()
        except Exception as e:
            raise PreviewError(
                "PREVIEW_VIDEO_FAILED",
                f"解码源帧 {src_frame} 失败：{e}",
                "检查源视频是否完整、ffmpeg 是否可用",
                1,
            ) from e
        try:
            out = apply_segment_effects(
                frame,
                local,
                effs,
                canvas=canvas,
                fps=render_fps,
                segment_index=segment_no,
                frame_count=seg_total_frames,
                plan_dir=plan_dir,
            )
        except EffectError as e:
            raise PreviewError(
                "PREVIEW_FX_FAILED",
                f"特效执行失败（源帧 {src_frame}）：{e}",
                "检查效果参数与源帧内容（自动色键找不到目标时该帧原样透传）",
                1,
            ) from e
        except Exception as e:
            raise PreviewError(
                "PREVIEW_FX_FAILED",
                f"特效执行失败（源帧 {src_frame}）：{type(e).__name__}: {e}",
                "检查效果参数、自定义插件与源帧内容",
                1,
            ) from e
        rendered.append(out)
        frames_meta.append(
            {
                "src_frame": int(src_frame),
                "src_t": round(t_src, 3),
                "sheet_cell": cell_idx + 1,
            }
        )

    if sheet is None:
        sheet_path = plan_dir / f"{plan_file.stem}_seg{segment_no}_preview.jpg"
    else:
        sheet_path = Path(sheet).expanduser()
        if not sheet_path.is_absolute():
            sheet_path = Path.cwd() / sheet_path
    sheet_path = sheet_path.resolve()
    suffix = sheet_path.suffix.lower()
    if suffix not in _SHEET_SUFFIXES:
        raise PreviewError(
            "PREVIEW_SHEET_FAILED",
            f"不支持的拼图后缀：{sheet_path.suffix or '(无)'}（{sheet_path}）",
            "用 .jpg / .png / .webp 作为 --sheet 输出路径",
            1,
        )
    if sheet_path.exists() and sheet_path.is_dir():
        raise PreviewError(
            "PREVIEW_SHEET_FAILED",
            f"拼图输出路径是一个目录：{sheet_path}",
            "给 --sheet 指定文件名（如 preview.jpg）",
            1,
        )
    try:
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        _save_contact_sheet(rendered, frames_meta, sheet_path, canvas)
    except PreviewError:
        raise
    except Exception as e:
        raise PreviewError(
            "PREVIEW_SHEET_FAILED",
            f"写预览拼图失败：{sheet_path}（{type(e).__name__}: {e}）",
            "检查 --sheet 路径是否可写、目录是否可创建",
            1,
        ) from e

    elapsed = round(time.perf_counter() - t_start, 3)
    return {
        "schema_version": 1,
        "ok": True,
        "segment": int(segment_no),
        "frames": frames_meta,
        "effects": effects_meta,
        "sheet": str(sheet_path),
        "elapsed_s": elapsed,
    }


def format_preview(payload: dict[str, Any]) -> str:
    frames = payload.get("frames") or []
    effs = payload.get("effects") or []
    lines = [
        (
            f"预览：段 {payload.get('segment')} · {len(frames)} 帧 · "
            f"特效 {len(effs)} 个 · 拼图 {payload.get('sheet')}"
        )
    ]
    for f in frames:
        lines.append(
            f"  #{f.get('sheet_cell')} 源帧 {f.get('src_frame')}"
            f"（t={float(f.get('src_t', 0.0)):.3f}s）"
        )
    for e in effs:
        end_t = e.get("end_t")
        end_text = "-" if end_t is None else f"{float(end_t):g}s"
        lines.append(
            f"  效果#{e.get('index')} {e.get('type')} "
            f"start_t={float(e.get('start_t', 0.0)):g}s end_t={end_text}"
        )
    return "\n".join(lines)
