"""cutlens 命令行入口。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from typer.core import TyperGroup

from cutlens import __version__

_SWITCH_FLAGS = (
    "--snap-beats",
    "--snap-motion",
    "--music-replace",
    "--subtitle-box",
    "--fps-compensate",
    "--no-fps-compensate",
)
_BOOL_WORDS = {"true", "false", "1", "0", "yes", "no", "on", "off"}
_AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}


def _switch_value_error(args: list[str]) -> str | None:
    """纯开关不接受 true/false 这类值：返回可行动的用法错误文案。"""
    for i, token in enumerate(args):
        for flag in _SWITCH_FLAGS:
            if token == flag:
                if i + 1 < len(args) and args[i + 1].lower() in _BOOL_WORDS:
                    return (
                        f"{flag} 是纯开关，不带值：直接写 {flag} 即可"
                        f"（不要写 {flag} {args[i + 1]}）"
                    )
            elif token.startswith(flag + "="):
                return f"{flag} 是纯开关，不带值：直接写 {flag} 即可（不要写 {token}）"
    return None


class CutlensGroup(TyperGroup):
    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        err = _switch_value_error(args)
        if err:
            ctx.fail(err)
        return super().parse_args(ctx, args)


app = typer.Typer(
    add_completion=False,
    cls=CutlensGroup,
    help="cutlens — AI 剪辑工具箱：给 AI Agent 当手的剪辑 CLI——向量/变化曲线筛掉重复帧、只读该读的，出成片；质量/速度不降、token 低于直接喂视频。",
)

WorkspaceOpt = Annotated[
    Path,
    typer.Option("--workspace", "-w", help="工作区目录（帧/特征/事件/素材都存在这里）"),
]


_WS_DEFAULT_HINTED = False


def _open_ws(workspace: Path):
    global _WS_DEFAULT_HINTED
    from cutlens.workspace import Workspace

    ws = Workspace(workspace).ensure()
    if not _WS_DEFAULT_HINTED and Path(workspace) == Path("cutlens-ws"):
        _WS_DEFAULT_HINTED = True
        typer.secho(
            f"提示：未指定 -w/--workspace，使用默认工作区 {ws.root.resolve()}"
            "（下次可加 -w <路径> 指定）",
            fg=typer.colors.YELLOW,
            err=True,
        )
    return ws


def _resolve_music(ws, value: str) -> Path:
    """--music 取值：本地音频文件路径，或工作区里 kind=music 的素材 id。"""
    p = Path(value)
    if p.is_file():
        return p
    from cutlens.assets import get_asset

    asset = get_asset(ws, value)
    if asset is not None and asset.kind == "music" and Path(asset.path).is_file():
        return Path(asset.path)
    raise FileNotFoundError(
        f"BGM 找不到：{value}（既不是音频文件，也不是工作区 music 素材 id）"
    )


def _print_render_guidance(made: Path, workspace: Path) -> None:
    """成片后的下一步引导：体检 / 账单 / 过程界面，素材库为空时提示导入。"""
    from cutlens.assets import list_assets

    out = made.resolve()
    typer.echo("下一步：")
    typer.echo(f'  流畅度体检  cutlens flow-check "{out}"')
    typer.echo(f"  消耗账单    cutlens bill -w {workspace}")
    typer.echo(f"  过程界面    cutlens view -w {workspace}")
    if not list_assets(_open_ws(workspace)):
        typer.echo(
            "提示：素材库为空——要加转场/特效素材，先 "
            f"cutlens asset import <素材目录> -r -w {workspace}"
        )


def _version_callback(value: bool) -> None:
    # 选项级回调 + is_eager：在"缺子命令"报错之前就打印并退出
    if value:
        typer.echo(f"cutlens {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option(
            "--version", help="显示版本", is_eager=True, callback=_version_callback
        ),
    ] = False,
) -> None:
    global _WS_DEFAULT_HINTED
    _WS_DEFAULT_HINTED = False


@app.command()
def analyze(
    video: Annotated[Path, typer.Argument(help="视频文件路径")],
    fps: Annotated[float, typer.Option("--fps", help="抽帧频率（帧/秒）")] = 1.0,
    embedder: Annotated[
        str,
        typer.Option(
            "--embedder", help="特征后端：hash（离线）/ clip（语义，需可选依赖）"
        ),
    ] = "hash",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（schema_version/video_id/时长/帧数；纯开关）"),
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="不输出 stderr 进度/预估（纯开关）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""抽帧 → 提特征 → 入索引（过程事件写入工作区，view 可实时看）。

    示例：cutlens analyze 我的视频.mp4 -w .\ws
    """
    from cutlens.analyze import analyze_video
    from cutlens.index import FrameIndex
    from cutlens.progress import Progress

    if not video.is_file():
        typer.secho(f"视频不存在：{video}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    progress = Progress(enabled=not quiet)
    try:
        ws = _open_ws(workspace)
        video_id = analyze_video(
            ws, video, fps=fps, embedder_name=embedder, progress=progress
        )
    except Exception as e:
        typer.secho(f"分析失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    row = FrameIndex(ws).get_video(video_id) or {}
    if as_json:
        payload = {
            "schema_version": 1,
            "ok": True,
            "video_id": video_id,
            "workspace": str(ws.root.resolve()),
            "name": str(row.get("name", video.name)),
            "duration": float(row.get("duration") or 0.0),
            "frame_count": int(row.get("frame_count") or 0),
            "fps": float(row.get("fps") or 0.0),
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        return
    typer.secho(
        f"完成：video_id={video_id}（工作区 {workspace.resolve()}）",
        fg=typer.colors.GREEN,
    )
    typer.echo(f"查看过程：cutlens view -w {workspace}")


@app.command()
def search(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    query: Annotated[str | None, typer.Argument(help="检索词（需 clip 后端）")] = None,
    image: Annotated[Path | None, typer.Option("--image", help="以图搜帧")] = None,
    top_k: Annotated[int, typer.Option("--top-k", help="返回条数")] = 8,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """在帧索引里检索，输出命中时间码。"""
    from cutlens.index import FrameIndex
    from cutlens.search import search_frames

    ws = _open_ws(workspace)
    try:
        video_id = FrameIndex(ws).resolve_video(video)
        hits = search_frames(
            ws,
            video_id,
            query=query if image is None else None,
            image=image,
            top_k=top_k,
        )
    except Exception as e:
        typer.secho(f"检索失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if not hits:
        typer.echo("无命中")
        return
    typer.secho(f"命中 {len(hits)} 条：", fg=typer.colors.GREEN)
    for h in hits:
        typer.echo(f"  {h.score:.3f}  {h.frame.t:7.2f}s  {h.frame.path.name}")


asset_app = typer.Typer(
    add_completion=False,
    help="素材库：转场/特效/贴纸等素材的导入与检索，供 AI 剪辑取用。",
)
app.add_typer(asset_app, name="asset")


@asset_app.command("import")
def asset_import(
    path: Annotated[
        Path,
        typer.Argument(help="素材文件或目录（剪映等工具的素材目录可 -r 批量导入）"),
    ],
    kind: Annotated[
        str,
        typer.Option(
            "--kind", "-k", help="transition | effect | overlay | sticker | music"
        ),
    ] = "transition",
    name: Annotated[
        str | None, typer.Option("--name", help="自定义名称（单文件时有效）")
    ] = None,
    tags: Annotated[
        str, typer.Option("--tags", "-t", help="逗号分隔标签，如 火焰,转场")
    ] = "",
    recursive: Annotated[
        bool, typer.Option("-r", "--recursive", help="递归扫描目录")
    ] = False,
    embedder: Annotated[
        str, typer.Option("--embedder", help="hash（离线）/ clip（可文本检索）")
    ] = "hash",
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """导入素材入库（复制进工作区、生成预览、提特征）。"""
    from cutlens.assets import import_assets

    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    try:
        imported = import_assets(
            _open_ws(workspace),
            path,
            kind=kind,
            name=name,
            tags=tag_list,
            embedder_name=embedder,
            recursive=recursive,
        )
    except Exception as e:
        typer.secho(f"导入失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    typer.secho(f"已导入 {len(imported)} 个素材：", fg=typer.colors.GREEN)
    for a in imported:
        typer.echo(f"  {a.id}  [{a.kind}]  {a.name}")


@asset_app.command("list")
def asset_list(
    kind: Annotated[str | None, typer.Option("--kind", help="按类型过滤")] = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """列出素材库。"""
    from cutlens.assets import list_assets

    assets = list_assets(_open_ws(workspace), kind)
    if not assets:
        typer.echo("素材库为空，先运行 cutlens asset import")
        return
    typer.secho(f"素材 {len(assets)} 个：", fg=typer.colors.CYAN)
    for a in assets:
        tags = ",".join(a.tags) if a.tags else "-"
        typer.echo(
            f"  {a.id}  [{a.kind:10s}]  {a.name}  tags={tags}  embedder={a.embedder}"
        )


@asset_app.command("search")
def asset_search(
    query: Annotated[
        str | None, typer.Argument(help="检索词（需 clip 后端素材）")
    ] = None,
    image: Annotated[Path | None, typer.Option("--image", help="以图搜素材")] = None,
    kind: Annotated[str | None, typer.Option("--kind", help="按类型过滤")] = None,
    top_k: Annotated[int, typer.Option("--top-k")] = 8,
    embedder: Annotated[str, typer.Option("--embedder")] = "hash",
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """语义检索素材（给 AI 剪辑选转场/特效用）。"""
    from cutlens.assets import search_assets

    try:
        hits = search_assets(
            _open_ws(workspace),
            query=query if image is None else None,
            image=image,
            kind=kind,
            embedder_name=embedder,
            top_k=top_k,
        )
    except Exception as e:
        typer.secho(f"检索失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    for h in hits:
        typer.echo(f"  {h.score:.3f}  [{h.asset.kind}]  {h.asset.name}  {h.asset.id}")


@asset_app.command("rm")
def asset_rm(
    asset_id: Annotated[str, typer.Argument(help="素材 ID")],
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """移除素材。"""
    from cutlens.assets import remove_asset

    if remove_asset(_open_ws(workspace), asset_id):
        typer.secho(f"已移除 {asset_id}", fg=typer.colors.GREEN)
    else:
        typer.secho(f"素材不存在：{asset_id}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)


@app.command()
def sheet(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    cells: Annotated[
        int | None,
        typer.Option(
            "--cells",
            help="格子数（单图 4/8/16；--chapters 时默认按章长/快切自适应 4–12）",
        ),
    ] = None,
    start: Annotated[float | None, typer.Option("--start", help="起点秒")] = None,
    end: Annotated[float | None, typer.Option("--end", help="终点秒")] = None,
    fps: Annotated[
        float | None,
        typer.Option(
            "--fps",
            help=(
                "[联系表模式] 每秒取几张（给 --fps 或 --range 即启用新联系表："
                "默认 4×4=16 格、格宽≥240px、烧源时间码、长段自动降采样；需 0<fps≤120）"
            ),
        ),
    ] = None,
    range_spec: Annotated[
        str | None,
        typer.Option(
            "--range",
            help=(
                "[联系表模式] 源时间范围 START-END（分隔符 - : ~，可省略首或尾，"
                "如 0-54、10:20、5~15）；长段自动降格保清晰"
            ),
        ),
    ] = None,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="输出 jpg")] = None,
    chapters: Annotated[
        bool,
        typer.Option(
            "--chapters",
            help="按章生成自适应故事板（4–12 格/章、单格≥300px、烧时间码、带清单缓存；纯开关）",
        ),
    ] = False,
    scene_threshold: Annotated[
        float,
        typer.Option("--scene-threshold", help="快切检测阈值（--chapters 取帧用；默认 0.2）"),
    ] = 0.2,
    force: Annotated[
        bool,
        typer.Option("--force", help="忽略缓存重新生成故事板（纯开关）"),
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="不输出 stderr 进度/预估（纯开关）")
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（拼图路径/清单/格数；纯开关）"),
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """拼图故事板：多帧拼一张图（烧时间码），一眼看一段；--chapters 按章批量出。

    新：`--fps 2 --range 10-20`（或只给其一）走联系表模式——自定义 fps/源时间段、默认 4×4=16 格、
    格宽≥240px、烧源时间码、长段自动降采样、写同名 .json 清单；不支持与 --chapters 同用。
    """
    from cutlens.index import FrameIndex
    from cutlens.progress import Progress, estimate_storyboards_line
    from cutlens.sheet import (
        make_chapter_storyboards,
        make_range_sheet,
        make_sheet,
        parse_range_spec,
    )
    from cutlens.shots import build_shot_table

    ws = _open_ws(workspace)
    progress = Progress(enabled=not quiet)
    boards: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    made_path: Path | None = None
    manifest: dict[str, Any] | None = None
    new_mode = fps is not None or range_spec is not None
    try:
        video_id = FrameIndex(ws).resolve_video(video)
        if new_mode:
            if chapters:
                raise ValueError(
                    "--chapters 不能与 --fps/--range 同用：按章故事板请单独用 --chapters"
                )
            r_start = start
            r_end = end
            if range_spec is not None:
                if start is not None or end is not None:
                    raise ValueError(
                        "--range 与 --start/--end 不能同用：二选一（--range 直接写 START-END）"
                    )
                r_start, r_end = parse_range_spec(range_spec)
            manifest = make_range_sheet(
                ws,
                video_id,
                start_t=r_start,
                end_t=r_end,
                fps=fps,
                cells=cells,
                out_path=out,
            )
        elif chapters:
            table = build_shot_table(ws, video_id, scene_threshold=scene_threshold)
            row = FrameIndex(ws).get_video(video_id)
            if row is not None:
                progress.notice(
                    estimate_storyboards_line(
                        float(row.get("duration") or 0.0),
                        chapters=len(table["chapters"]),
                    )
                )
            made = make_chapter_storyboards(
                ws,
                video_id,
                table["chapters"],
                table.get("scene_cuts_t") or [],
                cells=cells,
                force=force,
                on_progress=(lambda msg: progress.update(msg, force=True)),
            )
            boards = list(made["storyboards"])
            errors = list(made["storyboard_errors"])
            progress.finish(
                f"故事板就绪：{len(boards)} 张"
                + (f" · {len(errors)} 章失败" if errors else "")
            )
        else:
            made_path = make_sheet(
                ws,
                video_id,
                start_t=start,
                end_t=end,
                cells=cells or 4,
                out_path=out,
            )
    except Exception as e:
        progress.finish("拼图失败")
        typer.secho(f"拼图失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if new_mode:
        assert manifest is not None
        if as_json:
            typer.echo(
                json.dumps(manifest, ensure_ascii=False, separators=(",", ":"))
            )
        else:
            rg = manifest["range"]
            auto = "是" if manifest["auto_downsampled"] else "否"
            typer.secho(f"拼图：{manifest['sheet']}", fg=typer.colors.GREEN)
            typer.echo(
                f"区间 {rg['start']:.2f}–{rg['end']:.2f}s · 请求 {manifest['requested_fps']:g}fps"
                f" → 实际 {manifest['effective_fps']:g}fps（自动降采样：{auto}）· "
                f"{manifest['cells']} 格 {manifest['cols']}×{manifest['rows']} · "
                f"估算可省读 {manifest['saved_reads']} 张（估算）"
            )
            typer.echo(f"清单：{manifest['manifest']}")
        return
    if chapters:
        if as_json:
            typer.echo(
                json.dumps(
                    {
                        "schema_version": 1,
                        "video_id": video_id,
                        "storyboards": boards,
                        "errors": errors,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        else:
            for b in boards:
                typer.echo(
                    f"章{b['chapter']} 拼图（{b['cells']} 格，"
                    f"{'缓存' if b.get('cached') else '新生成'}）：{b['path']}"
                )
                typer.echo(f"  清单：{b['manifest']}")
            for err in errors:
                typer.secho(
                    f"章{err['chapter']} 拼图失败：{err['error']}",
                    fg=typer.colors.RED,
                    err=True,
                )
        if errors and not boards:
            raise typer.Exit(1)
        return
    assert made_path is not None
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "schema_version": 1,
                    "video_id": video_id,
                    "sheet": str(made_path.resolve()),
                    "cells": cells or 4,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return
    typer.secho(f"拼图：{made_path.resolve()}", fg=typer.colors.GREEN)


@app.command()
def knife(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    at: Annotated[float, typer.Option("--at", help="关注的时间点（秒）")],
    window: Annotated[float, typer.Option("--window", help="前后窗口（秒）")] = 0.6,
    fps: Annotated[float, typer.Option("--fps", help="窗口内加密抽帧率")] = 30.0,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """精刀位：高能窗口真帧加密，输出动作峰/静止点（帧级精度，零 token）。"""
    from cutlens.index import FrameIndex
    from cutlens.motion import dense_knife

    ws = _open_ws(workspace)
    try:
        video_id = FrameIndex(ws).resolve_video(video)
        result = dense_knife(ws, video_id, at, window=window, fps=fps)
    except Exception as e:
        typer.secho(f"精刀位失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    peaks = "、".join(f"{t:.3f}s" for t in result["peaks_t"]) or "（无）"
    zeros = "、".join(f"{t:.3f}s" for t in result["zeros_t"]) or "（无）"
    typer.echo(
        f"窗口 {result['window'][0]:.2f}~{result['window'][1]:.2f}s（{result['frames']} 真帧 @{result['fps']:.0f}fps）"
    )
    typer.echo(f"  动作峰（精刀位）：{peaks}")
    typer.echo(f"  静止点（安全刀位）：{zeros}")


@app.command()
def beats(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    show_all: Annotated[
        bool,
        typer.Option(
            "--all", help="输出全部节拍点（默认只显示前 80 个；纯开关，不带值）"
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出 JSON（schema_version/beats_t/silences/响度；默认不含包络数组，纯开关）",
        ),
    ] = False,
    full: Annotated[
        bool,
        typer.Option("--full", help="仅 --json 时生效：连同包络数组一起输出（体积大）"),
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""卡点表：音频能量/节拍点/静默段（本地 DSP，零 token）；--all 全量、--json 精简机读、--full 带包络。

    示例：cutlens beats 我的视频.mp4 -w .\ws --json
    """
    from cutlens.beats import beats_payload, compute_beats, format_beats_md
    from cutlens.index import FrameIndex

    ws = _open_ws(workspace)
    try:
        video_id = FrameIndex(ws).resolve_video(video)
        table = compute_beats(ws, video_id)
    except Exception as e:
        if Path(video).suffix.lower() in _AUDIO_SUFFIXES:
            typer.secho(
                f"音频未入索引：{video} 是音频文件，beats 只分析已入库视频。"
                f'先入库作 BGM：cutlens asset import "{video}" -k music -w {workspace}'
                "（render --music 直接用素材id）；或传已入库视频（cutlens analyze/prep 后）。",
                fg=typer.colors.RED,
                err=True,
            )
        else:
            typer.secho(f"节拍分析失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        typer.echo(
            json.dumps(
                beats_payload(table, full=full),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    else:
        typer.echo(format_beats_md(table, limit=None if show_all else 80))


music_app = typer.Typer(
    add_completion=False,
    help="配乐分析：BPM/拍格/置信度/能量段落/响度（本地 DSP，零 token）。",
)
app.add_typer(music_app, name="music")


def _music_source_ws(ws: Any, source: str) -> Path | None:
    from cutlens.assets import get_asset

    asset = get_asset(ws, source)
    if asset is None:
        return None
    return Path(asset.path)


@music_app.command("inspect")
def music_inspect(
    source: Annotated[
        str, typer.Argument(help="音频/视频文件路径，或已入库的素材 id（asset import -k music）")
    ],
    show_all: Annotated[
        bool,
        typer.Option("--all", help="文本输出列出全部拍点（默认只列前 16 个；纯开关）"),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出 JSON（ok/bpm/bpm_conf/拍格/beats_t/energy_sections/loudness；失败也给 JSON；纯开关）",
        ),
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""分析一首 BGM：BPM/拍格/置信度/拍点/能量段落/响度。

    输入可以是本地音频/视频文件，也可以是已入库素材 id。BPM 低置信时会告警并回退能量拍。
    示例：cutlens music inspect bgm.mp3 --json
    """
    from cutlens.music import MusicInspectError, format_music_report, inspect_music_file

    def _fail(exc: MusicInspectError) -> None:
        if as_json:
            typer.echo(
                json.dumps(
                    {"schema_version": 1, "ok": False, "error": exc.to_dict()},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        else:
            msg = f"音乐分析失败：{exc.message}"
            if exc.hint:
                msg += f"\n提示：{exc.hint}"
            typer.secho(msg, fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    src = Path(source)
    if not src.is_file():
        looks_like_path = src.suffix.lower() in _AUDIO_SUFFIXES or len(src.parts) > 1 or src.is_absolute()
        if looks_like_path:
            _fail(
                MusicInspectError(
                    "SOURCE_NOT_FOUND",
                    f"找不到音频文件：{source}",
                    "检查路径；或把 BGM 入库：cutlens asset import <文件> -k music -w <ws>，再传素材 id",
                )
            )
        try:
            ws = _open_ws(workspace)
            found = _music_source_ws(ws, source)
        except (OSError, ValueError, KeyError):
            found = None
        if found is None or not found.is_file():
            _fail(
                MusicInspectError(
                    "SOURCE_NOT_FOUND",
                    f"找不到音频文件或素材：{source}",
                    "传本地音频路径，或先 asset import -k music 后传素材 id",
                )
            )
        src = found
    try:
        payload = inspect_music_file(str(src))
    except MusicInspectError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    else:
        typer.echo(format_music_report(payload, max_beats=None if show_all else 16))


recipe_app = typer.Typer(
    add_completion=False,
    help="审美配方卡：把「好看」写成可执行模板（高燃/温情/vlog）。",
)
app.add_typer(recipe_app, name="recipe")


@recipe_app.command("list")
def recipe_list() -> None:
    """列出内置配方。"""
    from cutlens.recipes import list_recipes

    for r in list_recipes():
        typer.secho(f"{r.name:12s}  {r.title}  —— {r.use_case}", fg=typer.colors.CYAN)


@recipe_app.command("show")
def recipe_show(
    name: Annotated[str, typer.Argument(help="配方名，如 high-energy")],
) -> None:
    """显示配方详情与导演填空规范。"""
    from cutlens.recipes import get_recipe, recipe_director_block

    try:
        r = get_recipe(name)
    except KeyError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    typer.echo(recipe_director_block(r))


@app.command()
def lint(
    plan_file: Annotated[Path, typer.Argument(help="剪辑计划 JSON")],
    recipe_name: Annotated[
        str, typer.Option("--recipe", "-r", help="对照的配方")
    ] = "high-energy",
    as_json: Annotated[
        bool, typer.Option("--json", help="输出 JSON（ok/errors/warnings/findings；纯开关）")
    ] = False,
    strict: Annotated[
        bool, typer.Option("--strict", help="warn 也算不通过（退出码 3；默认只有 error 才 3）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """对剪辑计划做镜头规范校验（机器可查的「好看」底线）。

    退出码：0 通过（默认 warn 不改码）/ 3 有 error（或 --strict 下有任一项）/ 1 读取或解析失败。
    示例：cutlens lint plan.json --json
    """
    from cutlens.lint import format_findings, lint_plan
    from cutlens.recipes import get_recipe
    from cutlens.render import load_plan

    del workspace  # 占位：统一接受 -w，lint 只读计划文件本身
    try:
        plan = load_plan(plan_file)
        findings = lint_plan(plan, get_recipe(recipe_name), plan_path=plan_file)
    except Exception as e:
        typer.secho(f"lint 失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    errors = [f for f in findings if f.level == "error"]
    if as_json:
        payload = {
            "schema_version": 1,
            "ok": not errors,
            "errors": len(errors),
            "warnings": len(findings) - len(errors),
            "findings": [f.to_dict() for f in findings],
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    else:
        typer.echo(format_findings(findings))
    if errors or (strict and findings):
        raise typer.Exit(3)


@app.command()
def auto(
    video: Annotated[Path, typer.Argument(help="视频文件")],
    recipe_name: Annotated[
        str, typer.Option("--recipe", "-r", help="配方名")
    ] = "high-energy",
    fps: Annotated[float, typer.Option("--fps", help="抽帧频率")] = 1.0,
    render_out: Annotated[
        Path | None, typer.Option("--render", help="直接出片路径（默认只出草稿计划）")
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="输出 JSON（video_id/plan_path/plan/lint；纯开关）")
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="不输出 stderr 进度/预估（纯开关）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""一键流程：analyze→节拍→草稿计划（落盘 工作区/plan.json）→lint→(render)，全程过程可见。

    示例：cutlens auto 我的视频.mp4 -w .\ws --render out.mp4
    """
    from cutlens.auto import run_auto
    from cutlens.progress import Progress

    progress = Progress(enabled=not quiet)
    try:
        result = run_auto(
            _open_ws(workspace),
            video,
            fps=fps,
            recipe_name=recipe_name,
            render_out=render_out,
            progress=progress,
        )
    except Exception as e:
        progress.finish("auto 中断")
        typer.secho(f"auto 失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        typer.echo(
            json.dumps(
                {"schema_version": 1, "ok": True, **result},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return
    typer.secho(
        f"video_id={result['video_id']}  草稿 {len(result['plan']['segments'])} 段  节拍 {result['beats']} 个",
        fg=typer.colors.GREEN,
    )
    if result.get("plan_path"):
        typer.echo(f"草稿计划：{Path(result['plan_path']).resolve()}")
    if "output" in result:
        typer.secho(f"成片：{result['output']}", fg=typer.colors.GREEN)
        _print_render_guidance(Path(result["output"]), workspace)
    elif result.get("plan_path"):
        typer.echo(
            f'下一步：改完计划后出片 → cutlens render "{Path(result["plan_path"]).resolve()}" '
            f"-o out.mp4 -w {workspace}（或加 --render 直接出片）"
        )


@app.command()
def flow_check(
    rendered: Annotated[Path, typer.Argument(help="成片 mp4")],
    plan_file: Annotated[
        Path | None, typer.Option("--plan", help="剪辑计划 JSON")
    ] = None,
    recipe_name: Annotated[str, typer.Option("--recipe", "-r")] = "high-energy",
    as_json: Annotated[
        bool, typer.Option("--json", help="输出 JSON（score/verdict/findings；纯开关）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""成片流畅度体检：音频跳变/接缝/节奏问题，答案先行。

    示例：cutlens flow-check out.mp4 --plan plan.json -w .\ws --json
    """
    from cutlens.flowcheck import flow_check as fc
    from cutlens.flowcheck import format_flow_report
    from cutlens.index import FrameIndex
    from cutlens.render import load_plan

    try:
        plan = load_plan(plan_file) if plan_file else None
    except Exception as e:
        typer.secho(f"flow-check 失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    ws = None
    video_id = None
    if plan is not None:
        ws = _open_ws(workspace)
        try:
            video_id = FrameIndex(ws).resolve_video(str(plan.get("video", "")))
        except (KeyError, ValueError):
            video_id = None
    report = fc(rendered, plan=plan, recipe_name=recipe_name, ws=ws, video_id=video_id)
    if as_json:
        typer.echo(
            json.dumps(
                {"schema_version": 1, **report},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    else:
        typer.echo(format_flow_report(report))


@app.command()
def bill(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（同素材基线/分项估算/假设；纯开关）"),
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""消耗账单（估算上界·内容账）：同素材基线下的 R_est、ASR/文本/视觉分项、假设清单。

    示例：cutlens bill -w .\ws --json
    """
    from cutlens.budget import format_bill, workspace_bill

    bill_data = workspace_bill(_open_ws(workspace))
    if as_json:
        typer.echo(
            json.dumps(
                {"schema_version": 1, **bill_data},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return
    typer.echo(format_bill(bill_data))


@app.command()
def scorecard(
    as_json: Annotated[
        bool, typer.Option("--json", help="输出 JSON（tokens/timing/coverage/hints；纯开关）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""只读记分卡：从工作区重建 token 估算 / 耗时 / 场记覆盖（验收用，不改任何东西）。

    示例：cutlens scorecard -w .\ws
    """
    from cutlens.scorecard import format_scorecard
    from cutlens.scorecard import scorecard as build_scorecard

    card = build_scorecard(_open_ws(workspace))
    if as_json:
        typer.echo(json.dumps(card, ensure_ascii=False, separators=(",", ":")))
        return
    typer.echo(format_scorecard(card))


case_app = typer.Typer(
    add_completion=False, help="案例库：剪成过的计划+理由，按需借参考。"
)
app.add_typer(case_app, name="case")


@case_app.command("save")
def case_save(
    plan_file: Annotated[Path, typer.Argument(help="剪辑计划 JSON")],
    name: Annotated[str, typer.Option("--name", help="案例名")] = "",
    note: Annotated[str, typer.Option("--note", help="为什么这样剪（关键！）")] = "",
    recipe_name: Annotated[str, typer.Option("--recipe", "-r")] = "",
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """把成功的计划存成案例（含「为什么」，供以后借参考）。"""
    from cutlens.render import load_plan
    from cutlens.taste import save_case

    plan = load_plan(plan_file)
    cid = save_case(
        _open_ws(workspace),
        name or plan_file.stem,
        plan,
        note,
        recipe=recipe_name,
    )
    typer.secho(f"案例已存：{cid}", fg=typer.colors.GREEN)


@case_app.command("list")
def case_list(workspace: WorkspaceOpt = Path("cutlens-ws")) -> None:
    """列出案例库。"""
    from cutlens.taste import list_cases

    cases = list_cases(_open_ws(workspace))
    if not cases:
        typer.echo("案例库为空。剪出满意的片子后用 cutlens case save 记一笔。")
        return
    for c in cases:
        typer.echo(
            f"{c['id']}  [{c['recipe'] or '-'}]  {c['name']}  —— {c['note'][:50]}"
        )


@app.command()
def taste(workspace: WorkspaceOpt = Path("cutlens-ws")) -> None:
    """口味画像：历次偏好/取舍积累（越用越懂你）。"""
    from cutlens.taste import taste_profile

    typer.echo(taste_profile(_open_ws(workspace)))


@app.command()
def score(
    plan_file: Annotated[Path, typer.Argument(help="剪辑计划 JSON")],
    recipe_name: Annotated[str, typer.Option("--recipe", "-r")] = "high-energy",
    as_json: Annotated[
        bool, typer.Option("--json", help="输出 JSON（score/verdict/details；纯开关）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """对比评分：变体之间比出相对好坏（代理分，人做终审）。

    示例：cutlens score plan.json --json
    """
    from cutlens.recipes import get_recipe
    from cutlens.render import load_plan
    from cutlens.taste import score_plan

    del workspace  # 占位：统一接受 -w；score 只读计划文件本身
    try:
        result = score_plan(load_plan(plan_file), get_recipe(recipe_name))
    except Exception as e:
        typer.secho(f"评分失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        typer.echo(
            json.dumps(
                {"schema_version": 1, **result},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return
    typer.echo(result["verdict"])


@app.command()
def polish(
    plan_file: Annotated[Path, typer.Argument(help="剪辑计划 JSON")],
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="抛光后计划输出（不给则只出报告）")
    ] = None,
    recipe_name: Annotated[str, typer.Option("--recipe", "-r")] = "high-energy",
    radius: Annotated[float, typer.Option("--radius", help="每刀最多挪多少秒")] = 0.2,
    delta: Annotated[
        float, typer.Option("--delta", help="体检报告里每刀试着挪多少秒")
    ] = 0.1,
    as_json: Annotated[
        bool, typer.Option("--json", help="输出 JSON（rows + polish 报告；纯开关）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""剪点体检（挪刀看看）：每刀挪一挪的能量对比；-o 落刀成抛光计划。

    零 token：全部本地计算。抛光结果是建议，最终以人裁为准。
    示例：cutlens polish plan.json -w .\ws --json
    """
    from cutlens.energy import format_sensitivity_md, sensitivity
    from cutlens.polish import polish_plan
    from cutlens.recipes import get_recipe
    from cutlens.render import load_plan

    if not plan_file.is_file():
        typer.secho(
            f"计划文件不存在：{plan_file}"
            f"（计划由 AI 写，或先 cutlens auto <视频> -w {workspace} 生成草稿）",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)
    ws = _open_ws(workspace)
    try:
        plan = load_plan(plan_file)
        recipe = get_recipe(recipe_name)
        rows = sensitivity(ws, plan, recipe, delta=delta)
    except Exception as e:
        typer.secho(f"体检失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    polished_report: dict[str, Any] | None = None
    if out is not None:
        try:
            polished, report = polish_plan(ws, plan, recipe, radius=radius)
        except Exception as e:
            typer.secho(f"抛光失败：{e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from e
        out.write_text(
            json.dumps(polished, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        polished_report = {**report, "out": str(out.resolve())}
    if as_json:
        payload = {
            "schema_version": 1,
            "rows": rows,
            "out": str(out.resolve()) if out is not None else None,
            "polish": polished_report,
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        return
    typer.echo(format_sensitivity_md(rows))
    if out is not None and polished_report is not None:
        typer.secho(
            f"抛光完成：不顺分 {polished_report['E_before']:.3f} → {polished_report['E_after']:.3f}（越小越顺）"
            f"，挪了 {len(polished_report['moves'])} 刀 → {out.resolve()}",
            fg=typer.colors.GREEN,
        )
        for m in polished_report["moves"]:
            typer.echo(
                f"  段{m['seg']} {'入点' if m['kind'] == 'start' else '出点'}"
                f" {m['from']}s → {m['to']}s"
            )


notes_app = typer.Typer(
    add_completion=False,
    help="场记（语义固化）：AI 第一遍读懂后写入理解，反复剪辑只查这里。",
)
app.add_typer(notes_app, name="notes")


@notes_app.command("import")
def notes_import(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    file: Annotated[
        Path,
        typer.Argument(
            help='场记 JSON（镜级/章级均可）：[{"shot":1,"text":"…"}] 或 [{"chapter":1,"start_t":0,"end_t":60,"text":"…"}]'
        ),
    ],
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """把 AI 的理解批量固化入库（反复剪辑不再重读视频）。"""
    from cutlens.index import FrameIndex
    from cutlens.notes import import_notes_file

    if not file.is_file():
        typer.secho(
            f"场记文件不存在：{file}（先写场记 JSON，再 notes import）",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)
    ws = _open_ws(workspace)
    try:
        video_id = FrameIndex(ws).resolve_video(video)
        n = import_notes_file(ws, video_id, file)
    except Exception as e:
        typer.secho(f"写入场记失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    typer.secho(f"已固化 {n} 条场记（video_id={video_id}）", fg=typer.colors.GREEN)


@notes_app.command("clear")
def notes_clear(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """清空该视频的场记（重新做第一遍理解时用）。"""
    from cutlens.index import FrameIndex
    from cutlens.notes import clear_notes

    ws = _open_ws(workspace)
    try:
        video_id = FrameIndex(ws).resolve_video(video)
        n = clear_notes(ws, video_id)
    except Exception as e:
        typer.secho(f"清理失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    typer.secho(f"已清空 {n} 条场记", fg=typer.colors.GREEN)


@app.command()
def audio(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """按镜头段导出音频剪辑（16kHz wav），供 ASR 转写进场记。无音轨则提示。"""
    from cutlens.audio import export_shot_audio
    from cutlens.index import FrameIndex

    ws = _open_ws(workspace)
    try:
        video_id = FrameIndex(ws).resolve_video(video)
        clips = export_shot_audio(ws, video_id)
    except Exception as e:
        typer.secho(f"导出失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if not clips:
        typer.echo("该视频没有音轨（或无可导出音频），跳过语音转写。")
        return
    typer.secho(f"导出 {len(clips)} 个音频片段（供 ASR）：", fg=typer.colors.GREEN)
    for c in clips:
        typer.echo(
            f"  shot#{c.shot_index} part{c.part}  {c.start_t:.2f}s ~ {c.end_t:.2f}s  {c.path}"
        )
    typer.echo("转写后用 cutlens notes import 写入（条目加 audio 字段）。")


@app.command()
def shots(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出紧凑 JSON（schema_version/frames_dir/rep_frame_path/dup_of_t；纯开关）",
        ),
    ] = False,
    summary: Annotated[
        bool,
        typer.Option(
            "--summary",
            help="瘦身速览：章摘要 + 一行一镜 + 章级拼图路径/快切点（先读拼图再回单帧）",
        ),
    ] = False,
    no_storyboard: Annotated[
        bool,
        typer.Option(
            "--no-storyboard",
            help="不生成章级故事板拼图（只出镜头表；纯开关）",
        ),
    ] = False,
    stable: Annotated[
        bool,
        typer.Option(
            "--stable",
            help=(
                "附带稳定段 hold（相邻帧动量≤0.03 持续≥3s 的静帧/照片流；"
                "口播/字幕变化的区间用音频起伏门控断开）；只加 holds/stable 字段，"
                "不改镜头切分与编号（纯开关）"
            ),
        ),
    ] = False,
    scene_threshold: Annotated[
        float,
        typer.Option(
            "--scene-threshold",
            help="快切检测阈值（ffmpeg scene，默认 0.2；越小越敏感）",
        ),
    ] = 0.2,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="不输出 stderr 进度/预估（纯开关）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""导出镜头表：特征索引摊成结构化文本 + 章级故事板（默认生成，缓存复用）。

    读图默认先读每章一张拼图（4–12 格、烧时间码），小字/表情/刀口核验再回单帧；
    带「⚠与Xs重复·可跳过读图」的镜头不用读；快切点见 scene_cuts_t。
    示例：cutlens shots 我的视频.mp4 -w .\ws --summary
    """
    from cutlens.index import FrameIndex
    from cutlens.progress import Progress, estimate_shots_line
    from cutlens.shots import (
        build_shot_table,
        format_shot_table_md,
        format_shot_table_summary,
        shot_table_json,
    )

    ws = _open_ws(workspace)
    progress = Progress(enabled=not quiet)
    try:
        video_id = FrameIndex(ws).resolve_video(video)
        row = FrameIndex(ws).get_video(video_id)
        if row is not None:
            progress.notice(
                estimate_shots_line(
                    float(row.get("duration") or 0.0),
                    with_storyboards=not no_storyboard,
                )
            )
        table = build_shot_table(
            ws,
            video_id,
            build_storyboards=not no_storyboard,
            scene_threshold=scene_threshold,
            progress=progress,
            stable=stable,
        )
        progress.finish(
            f"镜头表就绪：{len(table['shots'])} 镜 · "
            f"故事板 {len(table['storyboards'])} 张"
            + ("（--no-storyboard 已关）" if no_storyboard else "")
        )
    except Exception as e:
        progress.finish("镜头表导出失败")
        typer.secho(f"导出失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        typer.echo(shot_table_json(table))
    elif summary:
        typer.echo(format_shot_table_summary(table))
    else:
        typer.echo(format_shot_table_md(table))


@app.command()
def render(
    plan_file: Annotated[Path, typer.Argument(help="剪辑计划 JSON（AI 写的）")],
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="成片输出路径")
    ] = None,
    transition_duration: Annotated[
        float, typer.Option("--transition-duration", help="转场素材时长上限（秒）")
    ] = 1.0,
    snap_beats: Annotated[
        bool,
        typer.Option(
            "--snap-beats",
            help="剪点吸附到音频节拍点（±80ms；有 --music 时改吸配乐节拍，含 --music-start 偏移；纯开关不带值）",
        ),
    ] = False,
    snap_motion: Annotated[
        bool,
        typer.Option(
            "--snap-motion",
            help="剪点吸附到画面静止点（±80ms，接缝更顺；同开 --snap-beats 时静止点兜底，适合空镜/B-roll；纯开关不带值）",
        ),
    ] = False,
    out_fps_str: Annotated[
        str | None,
        typer.Option(
            "--fps",
            help="成片帧率：auto（默认，跟主素材且 ≤30，避免重复帧顿挫）/ 24 / 30 / 任意正数",
        ),
    ] = None,
    fps_compensate: Annotated[
        bool | None,
        typer.Option(
            "--fps-compensate/--no-fps-compensate",
            help=(
                "帧补偿：按成片帧率给每段分配整数帧、让剪点落在帧格上（默认：--fps auto 开、"
                "显式 --fps N 关以保旧行为）；cuts.json 记录请求→实剪偏差、拍点误差与实测帧数"
            ),
        ),
    ] = None,
    music: Annotated[
        str | None,
        typer.Option(
            "--music",
            help="BGM 音频文件路径（或工作区 music 素材 id）：混入成片（默认叠加原声）",
        ),
    ] = None,
    music_volume: Annotated[
        float,
        typer.Option(
            "--music-volume",
            help="BGM 音量倍率（默认 0.5；只作用 BGM 轨，成片原声不动）",
        ),
    ] = 0.5,
    music_fade_in: Annotated[
        float, typer.Option("--music-fade-in", help="BGM 淡入秒数（默认 1.0）")
    ] = 1.0,
    music_fade_out: Annotated[
        float,
        typer.Option("--music-fade-out", help="BGM 淡出秒数（锚定成片结尾，默认 1.5）"),
    ] = 1.5,
    music_start: Annotated[
        float,
        typer.Option("--music-start", help="BGM 从源文件第几秒开始取（默认 0）"),
    ] = 0.0,
    music_replace: Annotated[
        bool,
        typer.Option(
            "--music-replace",
            help="纯开关不带值：只用 BGM 替换原声（默认叠加原声；与 --music-volume 同用时音量仍生效）",
        ),
    ] = False,
    audio_normalize: Annotated[
        bool,
        typer.Option(
            "--audio-normalize/--no-audio-normalize",
            help=(
                "默认开：跨段响度对齐（温和压较响一侧的接缝边界）+ 接缝 50ms 音频短淡；"
                "--no-audio-normalize 关闭；--music-replace 时只替换不压 BGM"
            ),
        ),
    ] = True,
    subtitle: Annotated[
        list[Path] | None,
        typer.Option(
            "--subtitle",
            "-s",
            help=(
                "外挂字幕文件（.srt，可重复；时间轴按成片秒；相对当前目录）；"
                "样式可用 --subtitle-* 或 plan.subtitles.style"
            ),
        ),
    ] = None,
    subtitle_font: Annotated[
        str | None,
        typer.Option(
            "--subtitle-font",
            help="字幕字体名或字体文件路径（默认 Microsoft YaHei/微软雅黑，自动找中文字体）",
        ),
    ] = None,
    subtitle_size: Annotated[
        int | None,
        typer.Option("--subtitle-size", help="字幕字号（像素，默认按画面短边自动）"),
    ] = None,
    subtitle_color: Annotated[
        str | None,
        typer.Option("--subtitle-color", help="字幕文字颜色（#RRGGBB/颜色名，默认 #ffffff）"),
    ] = None,
    subtitle_outline_color: Annotated[
        str | None,
        typer.Option("--subtitle-outline-color", help="字幕描边颜色（默认 #000000）"),
    ] = None,
    subtitle_outline: Annotated[
        int | None,
        typer.Option("--subtitle-outline", help="字幕描边宽度（像素，默认按字号自动；0=无描边）"),
    ] = None,
    subtitle_shadow: Annotated[
        int | None,
        typer.Option("--subtitle-shadow", help="字幕阴影偏移（像素，默认 0）"),
    ] = None,
    subtitle_position: Annotated[
        str | None,
        typer.Option("--subtitle-position", help="字幕位置：bottom（默认）/ top / center"),
    ] = None,
    subtitle_margin_v: Annotated[
        int | None,
        typer.Option("--subtitle-margin-v", help="字幕上下边距（像素，默认按画面自动）"),
    ] = None,
    subtitle_margin_h: Annotated[
        int | None,
        typer.Option(
            "--subtitle-margin-h", help="字幕左右边距（像素，同时决定自动换行宽度，默认自动）"
        ),
    ] = None,
    subtitle_box: Annotated[
        bool,
        typer.Option(
            "--subtitle-box",
            help="给字幕加半透明背景条（纯开关）；颜色/透明度用 plan.subtitles.style.box_color/box_opacity",
        ),
    ] = False,
    subtitle_text: Annotated[
        list[str] | None,
        typer.Option(
            "--subtitle-text",
            help="直接给一句字幕文案（可重复；须同时给 --subtitle-start 与 --subtitle-end，时间按成片秒）",
        ),
    ] = None,
    subtitle_start: Annotated[
        list[float] | None,
        typer.Option("--subtitle-start", help="内联字幕开始秒（成片时间轴，可重复，与 --subtitle-text/--subtitle-end 一一对应）"),
    ] = None,
    subtitle_end: Annotated[
        list[float] | None,
        typer.Option("--subtitle-end", help="内联字幕结束秒（成片时间轴，可重复，与 --subtitle-text/--subtitle-start 一一对应）"),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="只预检与估算、不写任何文件（核源片/越界/转场素材/配乐+预计时长；纯开关）",
        ),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="输出 JSON（预检报告或成片结果；纯开关）")
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="不输出 stderr 进度/预估（纯开关）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""按计划切段 + 插入转场素材 + 合成成片；--music 可混入 BGM（叠加/替换、音量、淡入淡出）。

    示例：cutlens render plan.json -o out.mp4 -w .\ws --dry-run --json
    """
    from cutlens.progress import Progress
    from cutlens.render import dry_run_plan, format_dry_run, load_plan, render_plan

    if not plan_file.is_file():
        typer.secho(
            f"计划文件不存在：{plan_file}（计划由 AI 写，或先 cutlens auto <视频> -w {workspace} 生成草稿）",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)
    out_path = out or plan_file.with_suffix(".mp4")
    ws = _open_ws(workspace)
    progress = Progress(enabled=not quiet)
    made: Path | None = None
    report: dict[str, Any] | None = None
    music_path: Path | None = None
    try:
        out_fps: float | None = None
        if out_fps_str is not None and out_fps_str.strip().lower() != "auto":
            try:
                out_fps = float(out_fps_str)
            except ValueError:
                raise ValueError(
                    f"--fps 只接受 auto 或正数数字，收到：{out_fps_str}"
                ) from None
            if out_fps <= 0:
                raise ValueError("--fps 必须大于 0")
        music_path = _resolve_music(ws, music) if music else None
        plan = load_plan(plan_file)
        sub_style: dict[str, Any] = {}
        if subtitle_font is not None:
            sub_style["font"] = subtitle_font
        if subtitle_size is not None:
            sub_style["size"] = subtitle_size
        if subtitle_color is not None:
            sub_style["color"] = subtitle_color
        if subtitle_outline_color is not None:
            sub_style["outline_color"] = subtitle_outline_color
        if subtitle_outline is not None:
            sub_style["outline"] = subtitle_outline
        if subtitle_shadow is not None:
            sub_style["shadow"] = subtitle_shadow
        if subtitle_position is not None:
            sub_style["position"] = subtitle_position
        if subtitle_margin_v is not None:
            sub_style["margin_v"] = subtitle_margin_v
        if subtitle_margin_h is not None:
            sub_style["margin_h"] = subtitle_margin_h
        if subtitle_box:
            sub_style["box"] = True
        sub_files = list(subtitle) if subtitle else None
        sub_patch = sub_style or None
        sub_texts = list(subtitle_text) if subtitle_text else []
        sub_starts = list(subtitle_start) if subtitle_start else []
        sub_ends = list(subtitle_end) if subtitle_end else []
        sub_cues: list[dict[str, Any]] | None = None
        if sub_texts or sub_starts or sub_ends:
            if not (len(sub_texts) == len(sub_starts) == len(sub_ends)):
                raise ValueError(
                    "--subtitle-text / --subtitle-start / --subtitle-end 的个数必须相同"
                    f"（当前 {len(sub_texts)}/{len(sub_starts)}/{len(sub_ends)}）；"
                    "每句一组：--subtitle-text 文案 --subtitle-start 起秒 --subtitle-end 止秒"
                )
            sub_cues = [
                {"start": s, "end": e, "text": t}
                for t, s, e in zip(sub_texts, sub_starts, sub_ends, strict=True)
            ]
        if dry_run:
            report = dry_run_plan(
                ws,
                plan,
                out_path,
                transition_duration=transition_duration,
                out_fps=out_fps,
                fps_compensate=fps_compensate,
                music=music_path,
                snap_beats=snap_beats,
                snap_motion=snap_motion,
                music_start=music_start,
                audio_normalize=audio_normalize,
                plan_path=plan_file,
                subtitle_files=sub_files,
                subtitle_cues=sub_cues,
                subtitle_style=sub_patch,
            )
        else:
            made = render_plan(
                ws,
                plan,
                out_path,
                transition_duration=transition_duration,
                snap_beats=snap_beats,
                snap_motion=snap_motion,
                out_fps=out_fps,
                fps_compensate=fps_compensate,
                music=music_path,
                music_volume=music_volume,
                music_fade_in=music_fade_in,
                music_fade_out=music_fade_out,
                music_start=music_start,
                music_replace=music_replace,
                audio_normalize=audio_normalize,
                plan_path=plan_file,
                progress=progress,
                subtitle_files=sub_files,
                subtitle_cues=sub_cues,
                subtitle_style=sub_patch,
            )
    except Exception as e:
        progress.finish("渲染中断")
        typer.secho(f"渲染失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if report is not None:
        if as_json:
            typer.echo(
                json.dumps(
                    {"schema_version": 1, **report},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        else:
            typer.echo(format_dry_run(report))
        if not report["ok"]:
            raise typer.Exit(1)
        return
    if made is None:
        typer.secho("渲染失败：未产出成片", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    if as_json:
        from cutlens.video import probe_video

        info = probe_video(made)
        payload = {
            "schema_version": 1,
            "ok": True,
            "output": str(made.resolve()),
            "duration": round(info.duration, 3),
            "fps": round(info.fps, 3),
        }
        cuts_candidate = Path(str(made) + ".cuts.json")
        if cuts_candidate.is_file():
            try:
                cuts_data = json.loads(cuts_candidate.read_text(encoding="utf-8"))
                payload["cuts_file"] = str(cuts_candidate.resolve())
                payload["fps_compensate"] = bool(cuts_data.get("fps_compensate"))
                payload["cuts_fixed"] = int(cuts_data.get("cuts_fixed") or 0)
                cs_info = cuts_data.get("cut_stats")
                if isinstance(cs_info, dict):
                    payload["cut_stats"] = cs_info
                mg_info = cuts_data.get("music_grid")
                if isinstance(mg_info, dict):
                    payload["music_bpm"] = mg_info.get("bpm")
                    payload["music_conf"] = mg_info.get("bpm_conf")
                sub_info = cuts_data.get("subtitles")
                if isinstance(sub_info, dict):
                    payload["subtitles"] = {
                        "count": sub_info.get("count", 0),
                        "rendered": sub_info.get("rendered", 0),
                        "range": sub_info.get("range"),
                        "files": sub_info.get("files") or [],
                        "style": sub_info.get("style"),
                        "warnings": sub_info.get("warnings") or [],
                    }
            except (OSError, ValueError):
                pass
        typer.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        return
    typer.secho(f"成片：{made.resolve()}", fg=typer.colors.GREEN)
    if music_path is not None:
        typer.echo(
            f"BGM：{music_path.name}（{'替换原声' if music_replace else '叠加原声'}，"
            f"音量 {music_volume:g}，淡入 {music_fade_in:g}s，淡出 {music_fade_out:g}s，"
            f"起点 {music_start:g}s）"
        )
    cuts_candidate = Path(str(made) + ".cuts.json")
    if cuts_candidate.is_file():
        try:
            cuts_data = json.loads(cuts_candidate.read_text(encoding="utf-8"))
            cs_info = cuts_data.get("cut_stats")
            if isinstance(cs_info, dict) and int(cs_info.get("cuts") or 0) > 0:
                line = (
                    f"剪点：{cs_info['cuts']} 刀 · 请求→实剪最大偏差 "
                    f"{float(cs_info.get('max_abs_delta_ms') or 0):g}ms"
                    f" · 帧补偿{'开' if cuts_data.get('fps_compensate') else '关'}"
                )
                if cuts_data.get("fps_compensate"):
                    line += f"（校正 {cuts_data.get('cuts_fixed', 0)} 处）"
                if cs_info.get("max_abs_beat_err_ms") is not None:
                    line += f" · 配乐拍点误差最大 {float(cs_info['max_abs_beat_err_ms']):g}ms"
                typer.echo(line)
            sub_info = cuts_data.get("subtitles")
            if isinstance(sub_info, dict):
                st = sub_info.get("style") or {}
                rng = sub_info.get("range")
                rng_s = (
                    f" · 时间 {rng['start']:.2f}–{rng['end']:.2f}s"
                    if isinstance(rng, dict) and "start" in rng and "end" in rng
                    else ""
                )
                typer.echo(
                    f"字幕：{sub_info.get('rendered', 0)}/{sub_info.get('count', 0)} 条{rng_s}"
                    f" · 字体 {st.get('font', '-')} · 字号 {st.get('size', '-')}px"
                    f" · {st.get('position', '-')}"
                )
        except (OSError, ValueError):
            pass
    _print_render_guidance(made, workspace)


@app.command()
def prep(
    videos: Annotated[
        list[Path], typer.Argument(help="一个或多个视频文件（一次入库全部）")
    ],
    fps: Annotated[float, typer.Option("--fps", help="抽帧频率（帧/秒）")] = 1.0,
    audio: Annotated[
        bool,
        typer.Option(
            "--audio/--no-audio", help="同时按镜头段导出 16kHz wav 供 ASR（默认开）"
        ),
    ] = True,
    storyboard: Annotated[
        bool,
        typer.Option(
            "--storyboard/--no-storyboard",
            help="同时生成章级故事板拼图（6–12 格/章、烧时间码；默认开）",
        ),
    ] = True,
    as_json: Annotated[
        bool, typer.Option("--json", help="输出 JSON（逐视频摘要+错误；纯开关）")
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="不输出 stderr 进度/预估（纯开关）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""多源一条龙入库：analyze→节拍→镜头表→章级故事板→音频导出（已入库自动跳过分析，单个失败不拖垮整批）。

    往返从「每源 4 次」压成 1 次。示例：cutlens prep a.mp4 b.mp4 c.mp4 -w .\ws --json
    """
    from cutlens.prep import prep_many
    from cutlens.progress import Progress

    progress = Progress(enabled=not quiet)
    try:
        result = prep_many(
            _open_ws(workspace),
            list(videos),
            fps=fps,
            with_audio=audio,
            with_storyboards=storyboard,
            progress=progress,
        )
    except Exception as e:
        progress.finish("入库中断")
        typer.secho(f"prep 失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        typer.echo(
            json.dumps(
                {"schema_version": 1, **result},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        if not result["ok"]:
            raise typer.Exit(1)
        return
    for v in result["videos"]:
        boards = v.get("storyboards") or []
        typer.echo(
            f"{v['video_id']}  {v['name']}  {v['duration']:.1f}s  {v['frame_count']}帧  "
            f"{v['shots']}镜  {v.get('scene_cuts', 0)}切点  {v['beats']}拍  "
            f"拼图{len(boards)}张  音频片段 {v['audio_clips']}  "
            f"{'（新分析）' if v['analyzed'] else '（已入库，跳过分析）'}"
        )
        typer.echo(f"    帧目录：{v['frames_dir']}")
        for b in boards:
            typer.echo(f"    章{b['chapter']} 拼图（{b['cells']} 格）：{b['path']}")
    for err in result["errors"]:
        typer.secho(f"失败：{err['path']} → {err['error']}", fg=typer.colors.RED, err=True)
    if result["videos"] and not result["errors"]:
        first = result["videos"][0]["video_id"]
        typer.echo(
            f"下一步：速览镜头 → cutlens shots {first} -w {workspace} --summary；"
            "默认先读每章拼图（格内时间码），小字/表情/刀口核验再按镜行单帧名回单帧；"
            "带「重复·可跳过读图」的不用读（故事板默认生成并缓存，--no-storyboard 可关）"
        )
    if not result["ok"]:
        raise typer.Exit(1)


@app.command()
def matte(
    video: Annotated[str, typer.Argument(help="视频文件路径或已入库 video_id")],
    target: Annotated[
        list[str] | None,
        typer.Option(
            "--target",
            "-t",
            help=(
                "任意物体目标（自然语言；建议英文，如 \"red apple on the desk\"；"
                "常见中文词自动转英文；可重复，多个目标都保留；省略=自动画面主体）"
            ),
        ),
    ] = None,
    exclude: Annotated[
        list[str] | None,
        typer.Option(
            "--exclude",
            "-x",
            help="要排除/抠掉的目标（可重复；从保留结果里减去该区域）",
        ),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="合成输出成片：只保留目标、其余消失/换背景（不带 -o 只生成/复用蒙版缓存）",
        ),
    ] = None,
    background: Annotated[
        str,
        typer.Option(
            "--background",
            "-b",
            help=(
                "合成背景：颜色名/#RRGGBB、图片路径、视频路径（循环铺底），或 transparent"
                "（透明通道，需 -o 且 .mov/.webm）；默认 #000000；仅配合 -o，预览图固定棋盘格"
            ),
        ),
    ] = "#000000",
    transparent: Annotated[
        bool,
        typer.Option(
            "--transparent",
            help="透明通道导出（等价 --background transparent；需 -o 且 .mov/.webm）；纯开关",
        ),
    ] = False,
    feather: Annotated[
        float,
        typer.Option("--feather", help="蒙版边缘羽化半径（像素，≥0；合成阶段生效）"),
    ] = 0.0,
    outline: Annotated[
        float | None,
        typer.Option("--outline", help="主体描边宽度（像素，>0；合成阶段生效）"),
    ] = None,
    outline_color: Annotated[
        str,
        typer.Option("--outline-color", help="描边颜色（颜色名/#RRGGBB，默认 #ffffff）"),
    ] = "#ffffff",
    ranges: Annotated[
        str | None,
        typer.Option(
            "--ranges",
            help="只在指定时间段抠像（其余显示原片），如 \"0-2,4-6\"（秒，段内相对；仅配合 -o）",
        ),
    ] = None,
    hide: Annotated[
        str | None,
        typer.Option(
            "--hide",
            help="在指定时间段隐藏目标（显示背景），如 \"1-2.5\"（秒，段内相对；仅配合 -o）",
        ),
    ] = None,
    start: Annotated[
        float,
        typer.Option("--start", help="按需只抠源视频这一段：起点（秒，默认 0）"),
    ] = 0.0,
    end: Annotated[
        float | None,
        typer.Option("--end", help="按需只抠源视频这一段：终点（秒，默认到片尾）"),
    ] = None,
    preview_video: Annotated[
        bool,
        typer.Option(
            "--preview-video",
            help="另生成动态预览视频 preview.mp4（棋盘格底合成，便于看逐帧闪烁）；纯开关",
        ),
    ] = False,
    mask_out: Annotated[
        Path | None,
        typer.Option("--mask-out", help="另存一份灰度蒙版视频（.mp4）到指定路径"),
    ] = None,
    model: Annotated[
        str, typer.Option("--model", help="模型：auto（默认 ISNet 通用物体）")
    ] = "auto",
    device: Annotated[
        str, typer.Option("--device", help="推理设备：auto / dml（GPU）/ cpu")
    ] = "auto",
    force: Annotated[
        bool, typer.Option("--force", help="忽略缓存重新生成蒙版（纯开关）")
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出一行 JSON（matte_id/mask_path/preview_path/coverage/warnings 等；失败也输出 error）；纯开关",
        ),
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="不输出 stderr 进度（纯开关）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""任意物体抠蒙版：生成缓存 alpha 蒙版视频 + 预览拼图；-o 合成只留目标、其余消失/换背景。

    例：cutlens matte video.mp4 -w .\ws --target "white flowers on the desk" --json
        cutlens matte video.mp4 -w .\ws --target "水果" -o fruit.mp4
        cutlens matte video.mp4 -w .\ws -t "cat" -t "dog" -x "collar" -o out.mp4
        cutlens matte video.mp4 -w .\ws -t "fruit" --feather 6 --outline 4 --background bg.mp4 --preview-video -o out.mp4
        cutlens matte video.mp4 -w .\ws -t "fruit" --background transparent -o cutout.mov
    不给 --target 时自动抠画面主体。指定 target 但定位不到会报 TARGET_NOT_FOUND，不会悄悄退回自动主体。
    """
    import shutil

    from cutlens.matte import (
        MatteError,
        generate_matte,
        normalize_matte_spec,
        resolve_background,
    )
    from cutlens.progress import Progress
    from cutlens.render import PlanError, render_plan

    ws = _open_ws(workspace)
    progress = Progress(enabled=not quiet)
    if model.strip().lower() not in {"auto", "isnet", "isnet-general"}:
        msg = f"不支持的 --model：{model}（只支持 auto / isnet）"
        if as_json:
            typer.echo(
                json.dumps(
                    {
                        "schema_version": 1,
                        "ok": False,
                        "error": {"code": "MODEL_INVALID", "message": msg, "hint": ""},
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        else:
            typer.secho(msg, fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    try:
        raw_spec: dict[str, object] = {
            "targets": list(target or []),
            "exclude": list(exclude or []),
            "background": "transparent" if transparent else background,
            "model": "auto",
            "feather": feather,
            "outline": (
                {"width": outline, "color": outline_color}
                if outline is not None
                else None
            ),
            "ranges": ranges or [],
            "hide": hide or [],
        }
        try:
            spec = normalize_matte_spec(raw_spec)
        except ValueError as e:
            raise MatteError(
                "PARAM_INVALID",
                str(e),
                hint="检查 --target/--exclude/--feather/--outline/--ranges/--hide 的取值",
            ) from e
        bg_info = resolve_background(spec["background"])
        if bg_info["kind"] == "transparent":
            if out is None:
                raise MatteError(
                    "OUTPUT_INVALID",
                    "透明通道导出需要同时指定 -o 输出 .mov 或 .webm",
                    hint="例如 -o out.mov（ProRes 4444 alpha）或 -o out.webm（VP9 alpha）；不输出成片时无需透明背景",
                )
            if out.suffix.lower() not in {".mov", ".webm"}:
                raise MatteError(
                    "OUTPUT_INVALID",
                    f"透明通道导出只支持 .mov 或 .webm，当前输出 {out.suffix or '(无后缀)'} 不支持",
                    hint="把 -o 改成 out.mov（ProRes 4444 alpha）或 out.webm（VP9 alpha）；.mp4 没有透明通道",
                )
        if (feather > 0 or outline is not None or spec["ranges"] or spec["hide"]) and out is None:
            # 只是合成参数，不生成成片时提示但仍允许只生成蒙版
            progress.update("提示：--feather/--outline/--ranges/--hide 只在 -o 合成时生效")
        result = generate_matte(
            ws,
            ref=video,
            targets=spec["targets"],
            exclude=spec["exclude"],
            model=model,
            device=device,
            force=force,
            status=lambda msg: progress.update(msg),
            start=start,
            end=end,
            preview_video=preview_video,
        )
        if out is not None:
            rng = result.get("source_range") or {}
            seg_start = float(rng.get("start", 0.0) or 0.0)
            seg_end = float(rng.get("end", result["duration"]) or result["duration"])
            plan = {
                "video": result["video_id"],
                "intent": "matte 抠像合成输出",
                "fade_out": 0,
                "black_tail": 0,
                "segments": [
                    {
                        "start_t": round(seg_start, 3),
                        "end_t": round(seg_end, 3),
                        "reason": "matte 抠像合成输出",
                        "matte": {
                            "targets": spec["targets"],
                            "exclude": spec["exclude"],
                            "background": spec["background"],
                            "model": "auto",
                            "feather": spec["feather"],
                            "outline": spec["outline"],
                            "ranges": spec["ranges"],
                            "hide": spec["hide"],
                        },
                    }
                ],
            }
            made = render_plan(
                ws,
                plan,
                out,
                plan_path=None,
                audio_normalize=False,
                progress=progress,
            )
            result["output"] = str(made.resolve())
        if mask_out is not None:
            mask_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(result["mask_path"], mask_out)
            result["mask_out"] = str(mask_out.resolve())
        progress.finish(
            f"抠像蒙版{'缓存命中' if result['cached'] else '生成完成'}："
            f"matte_id={result['matte_id']}（{result['width']}x{result['height']}@{result['fps']:g}fps）"
        )
    except MatteError as e:
        progress.finish("抠像失败")
        if as_json:
            typer.echo(
                json.dumps(
                    {"schema_version": 1, "ok": False, "error": e.to_dict()},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        else:
            typer.secho(f"抠像失败[{e.code}]：{e.message}", fg=typer.colors.RED, err=True)
            if e.hint:
                typer.secho(f"提示：{e.hint}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(1) from e
    except PlanError as e:
        progress.finish("抠像失败")
        if as_json:
            typer.echo(
                json.dumps(
                    {
                        "schema_version": 1,
                        "ok": False,
                        "error": {
                            "code": "RENDER_INVALID",
                            "message": str(e)[:500],
                            "hint": "检查 -o 后缀与 --ranges/--hide/--feather/--outline/--background 组合",
                        },
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        else:
            typer.secho(f"抠像合成失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    except Exception as e:  # CLI 统一错误出口
        progress.finish("抠像失败")
        if as_json:
            typer.echo(
                json.dumps(
                    {
                        "schema_version": 1,
                        "ok": False,
                        "error": {"code": "MATTE_FAILED", "message": str(e)[:500], "hint": ""},
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        else:
            typer.secho(f"抠像失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        typer.echo(
            json.dumps(
                {"schema_version": 1, **result},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return
    typer.secho(
        f"抠像蒙版：{'缓存命中' if result['cached'] else '已生成'}  matte_id={result['matte_id']}",
        fg=typer.colors.GREEN,
    )
    tlist = result.get("targets") or []
    xlist = result.get("exclude") or []
    tgt_label = " + ".join(tlist) if tlist else "(自动)"
    mode = "指定目标" if tlist else "自动主体"
    typer.echo(
        f"  {mode}：{tgt_label}"
        + (f" · 排除 {' + '.join(xlist)}" if xlist else "")
        + f" · prompt={result.get('prompt') or '-'.join(result.get('prompts') or []) or '-'} · "
        f"{result['width']}x{result['height']}@{result['fps']:g}fps · "
        f"模型 {result['model']}（{result['provider']}）"
    )
    rng = result.get("source_range") or {}
    seg_start = float(rng.get("start", 0.0) or 0.0)
    seg_end = float(rng.get("end", result["duration"]) or result["duration"])
    if seg_start > 0.0005 or seg_end < float(result.get("duration") or 0.0) - 0.0005:
        typer.echo(f"  范围：仅 {seg_start:g}s ~ {seg_end:g}s（按需缓存）")
    cov = result.get("coverage") or {}
    typer.echo(
        f"  覆盖：mean {cov.get('mean', 0) * 100:.1f}% · min {cov.get('min', 0) * 100:.1f}% · "
        f"max {cov.get('max', 0) * 100:.1f}%（{result['frames']} 帧）· "
        f"候选匹配 {result.get('match_count', 0)} · 需复核 {'是' if result.get('needs_review') else '否'}"
    )
    for w in result.get("warnings") or []:
        typer.secho(f"  警告[{w.get('code')}]：{w.get('message')}", fg=typer.colors.YELLOW, err=True)
    typer.echo(f"  蒙版：{result['mask_path']}")
    typer.echo(f"  预览：{result['preview_path']}")
    if result.get("preview_video_path"):
        typer.echo(f"  动态预览：{result['preview_video_path']}")
    if result.get("mask_out"):
        typer.echo(f"  蒙版副本：{result['mask_out']}")
    if result.get("output"):
        typer.secho(f"  成片：{result['output']}", fg=typer.colors.GREEN)
    else:
        tflags = "".join(f' --target "{t}"' for t in tlist) + "".join(
            f' --exclude "{x}"' for x in xlist
        )
        typer.echo(
            f'  下一步：出片 → cutlens matte "{video}" -w "{workspace}"'
            + tflags
            + " -o out.mp4"
        )


@app.command()
def read_log(
    paths: Annotated[
        list[Path], typer.Argument(help="本轮 read_image 读过的图（拼图/单帧路径，可多个）")
    ],
    kind: Annotated[
        str | None,
        typer.Option("--kind", help="强制类别 sheet|frame|other；默认按路径自动判断"),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（记录数/分类；纯开关）"),
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""读图计量：批量记录已 read_image 过的图（本地 0 token，供 scorecard 数读图数）。

    验收试剪时用：读完一轮图后一条命令记账。
    示例：cutlens read-log ws\sheets\a_ch1_8.jpg ws\frames\v\frame_000001.jpg -w .\ws
    """
    from cutlens.reads import record_reads

    if kind is not None and kind not in {"sheet", "frame", "other"}:
        typer.secho("--kind 只能是 sheet / frame / other", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    ws = _open_ws(workspace)
    res = record_reads(ws, paths, kind=kind)
    if as_json:
        typer.echo(
            json.dumps(
                {"schema_version": 1, **res}, ensure_ascii=False, separators=(",", ":")
            )
        )
        return
    typer.echo(
        f"已记读图 {res['recorded']} 张：拼图 {res['sheets']} · 单帧 {res['frames']} · "
        f"其他 {res['other']}"
    )


@app.command()
def status(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（workspace/videos/events/hint；纯开关）"),
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""工作区概览：视频、帧、事件。

    示例：cutlens status -w .\ws --json
    """
    from cutlens.events import EventStore
    from cutlens.index import FrameIndex

    ws = _open_ws(workspace)
    conn = ws.connect()
    try:
        events = EventStore(conn).count()
    finally:
        conn.close()
    videos = FrameIndex(ws).list_videos()
    hint = (
        f"先入库：cutlens prep <视频...> -w {workspace}"
        if not videos
        else f"看镜头：cutlens shots {videos[0]['id']} -w {workspace} --summary"
    )
    if as_json:
        payload = {
            "schema_version": 1,
            "workspace": str(ws.root.resolve()),
            "videos": [
                {
                    "id": str(v["id"]),
                    "name": str(v["name"]),
                    "duration": float(v["duration"]),
                    "frame_count": int(v["frame_count"]),
                    "embedder": str(v["embedder"]),
                }
                for v in videos
            ],
            "video_count": len(videos),
            "events": events,
            "hint": hint,
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        return
    typer.secho(f"工作区：{ws.root.resolve()}", fg=typer.colors.CYAN)
    typer.echo(f"  视频   {len(videos)}")
    for v in videos:
        typer.echo(
            f"    {v['id']}  {v['name']}  {v['duration']:.1f}s  "
            f"{v['frame_count']}帧  embedder={v['embedder']}"
        )
    typer.echo(f"  事件   {events}")
    typer.echo(f"  下一步 {hint}")


@app.command()
def view(
    workspace: WorkspaceOpt = Path("cutlens-ws"),
    host: Annotated[str, typer.Option("--host", help="监听地址")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="端口")] = 8765,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="自动打开浏览器")
    ] = True,
) -> None:
    """启动过程界面：浏览器里实时看 AI 剪辑过程（事件流、素材库、证据帧）。"""
    import webbrowser

    import uvicorn

    from cutlens.web.server import create_app

    ws = _open_ws(workspace)
    url = f"http://{host}:{port}"
    typer.secho(f"过程界面：{url}（Ctrl+C 退出）", fg=typer.colors.CYAN)
    if open_browser:
        webbrowser.open(url)
    uvicorn.run(create_app(ws), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    app()
