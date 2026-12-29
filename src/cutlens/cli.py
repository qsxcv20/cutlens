"""cutlens 命令行入口。"""

from __future__ import annotations

import contextlib
import json
import keyword
import math
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from typer.core import TyperGroup

from cutlens import __version__
from cutlens import output as _output_budget

_SWITCH_FLAGS = (
    "--snap-beats",
    "--snap-motion",
    "--music-replace",
    "--music-duck",
    "--no-music-duck",
    "--subtitle-box",
    "--fps-compensate",
    "--no-fps-compensate",
    "--only-hard-cuts",
    "--no-audio-check",
    "--allow-download",
    "--no-output-budget",
    "--only-cross-segment",
    "--brief",
    "--preflight",
    "--verify",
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
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._budget_override: int | None = None
        self._clean_args: list[str] = []

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        err = _switch_value_error(args)
        if err:
            ctx.fail(err)
        cleaned, override, budget_err = _output_budget.extract_global_flags(args)
        if budget_err:
            ctx.fail(budget_err)
        self._budget_override = override
        self._clean_args = cleaned
        return super().parse_args(ctx, cleaned)

    def _command_label(self, args: list[str]) -> str:
        first_idx = next(
            (i for i, token in enumerate(args) if not token.startswith("-")), None
        )
        if first_idx is None:
            return "cutlens"
        first = args[first_idx]
        command = self.commands.get(first)
        if command is not None and hasattr(command, "commands"):
            sub_commands = getattr(command, "commands", {})
            for token in args[first_idx + 1 :]:
                if token == "--":
                    break
                if not token.startswith("-"):
                    if token in sub_commands:
                        return f"{first} {token}"
                    return first
            return first
        return first

    def invoke(self, ctx: Any) -> Any:
        clean_args = self._clean_args
        label = self._command_label(clean_args)
        if _output_budget.should_bypass_budget(clean_args, label):
            return super().invoke(ctx)
        limit = _output_budget.resolve_budget_limit(self._budget_override)
        if limit <= 0:
            return super().invoke(ctx)
        capture = _output_budget.StdoutCapture(sys.stdout)
        original = sys.stdout
        sys.stdout = capture
        try:
            return super().invoke(ctx)
        finally:
            sys.stdout = original
            captured = capture.getvalue()
            try:
                result = _output_budget.apply_output_budget(
                    captured, limit, args=clean_args, command=label
                )
            except Exception as exc:  # noqa: BLE001 - 预算失败不能拖垮命令
                result = _output_budget.BudgetResult(
                    output=_output_budget.emergency_truncate(captured, limit),
                    spilled=False,
                    warning=f"警告：输出预算处理失败（{exc}），已安全降级截断\n",
                )
            if result.warning:
                with contextlib.suppress(OSError):
                    sys.stderr.write(result.warning)
            with contextlib.suppress(OSError):
                original.write(result.output)
                flush = getattr(original, "flush", None)
                if callable(flush):
                    flush()


app = typer.Typer(
    add_completion=False,
    cls=CutlensGroup,
    help=(
        "cutlens — AI 剪辑工具箱：给 AI Agent 当手的剪辑 CLI——向量/变化曲线筛掉重复帧、"
        "只读该读的，出成片；质量/速度不降、token 低于直接喂视频。"
        "全局输出预算：--max-output N（stdout 字符数，0=关闭；默认 6000 或 "
        "CUTLENS_OUTPUT_BUDGET）--no-output-budget；超预算自动落盘并用 "
        "cutlens result show/list 读取。"
    ),
)

WorkspaceOpt = Annotated[
    Path,
    typer.Option("--workspace", "-w", help="工作区目录（帧/特征/事件/素材都存在这里）"),
]

FieldsOpt = Annotated[
    str | None,
    typer.Option(
        "--fields",
        help=(
            "仅 --json 时生效：只输出所列字段（逗号分隔，支持点路径，"
            "如 video_id,segments.start_t,segments.end_t；schema_version/ok 始终保留；"
            "--brief 精简 JSON 可能无 schema_version，只保留 ok）；"
            "纯文本输出忽略"
        ),
    ),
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


def _emit_json(payload: dict[str, Any], fields: str | None = None) -> None:
    if fields is not None:
        from cutlens.agentout import FieldsError, project_payload

        try:
            payload = project_payload(payload, fields)
        except FieldsError as e:
            _emit_json_error(e.code, e.message, e.hint)
            raise typer.Exit(2) from None
    typer.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _emit_json_error(code: str, message: str, hint: str = "") -> None:
    err: dict[str, str] = {"code": code, "message": message}
    if hint:
        err["hint"] = hint
    _emit_json({"schema_version": 1, "ok": False, "error": err})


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
    fields: FieldsOpt = None,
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
        _emit_json(payload, fields)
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
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出 JSON（schema_version/video_id/count/hits[score,t,path]；纯开关）",
        ),
    ] = False,
    fields: FieldsOpt = None,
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
        if as_json:
            _emit_json_error(
                "SEARCH_FAILED", str(e), "检查视频是否已 analyze、检索词与 --embedder 是否匹配"
            )
        else:
            typer.secho(f"检索失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        _emit_json(
            {
                "schema_version": 1,
                "ok": True,
                "video_id": video_id,
                "count": len(hits),
                "hits": [
                    {
                        "score": h.score,
                        "t": h.frame.t,
                        "frame_id": h.frame.id,
                        "idx": h.frame.idx,
                        "path": str(h.frame.path),
                    }
                    for h in hits
                ],
            },
            fields,
        )
        return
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
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（schema_version/count/assets；纯开关）"),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """列出素材库。"""
    from cutlens.assets import list_assets

    assets = list_assets(_open_ws(workspace), kind)
    if as_json:
        _emit_json(
            {
                "schema_version": 1,
                "ok": True,
                "count": len(assets),
                "assets": [a.to_dict() for a in assets],
            },
            fields,
        )
        return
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
    as_json: Annotated[
        bool,
        typer.Option(
            "--json", help="输出 JSON（schema_version/count/hits[score,asset]；纯开关）"
        ),
    ] = False,
    fields: FieldsOpt = None,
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
        if as_json:
            _emit_json_error(
                "ASSET_SEARCH_FAILED",
                str(e),
                "检查检索词/--kind/--embedder，或先 asset import 素材",
            )
        else:
            typer.secho(f"检索失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        _emit_json(
            {
                "schema_version": 1,
                "ok": True,
                "count": len(hits),
                "hits": [
                    {"score": h.score, "asset": h.asset.to_dict()} for h in hits
                ],
            },
            fields,
        )
        return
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
    fields: FieldsOpt = None,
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
            _emit_json(manifest, fields)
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
            _emit_json(
                {
                    "schema_version": 1,
                    "video_id": video_id,
                    "storyboards": boards,
                    "errors": errors,
                },
                fields,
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
        _emit_json(
            {
                "schema_version": 1,
                "video_id": video_id,
                "sheet": str(made_path.resolve()),
                "cells": cells or 4,
            },
            fields,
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
    fields: FieldsOpt = None,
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
        _emit_json(beats_payload(table, full=full), fields)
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
    fields: FieldsOpt = None,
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
        _emit_json(payload, fields)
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
    style: Annotated[
        str,
        typer.Option(
            "--style",
            help="镜头节奏风格：standard / long_take / story / full_clip（覆盖 plan 的 style；long_take/story 保留长段+少量精剪只抑制节奏建议，full_clip 不报 R1/R2/R3 节奏建议）",
        ),
    ] = "",
    summary: Annotated[
        bool,
        typer.Option(
            "--summary",
            help="精简输出：只给计数/规则分布/抑制数，error 仍列明细（纯开关）",
        ),
    ] = False,
    brief: Annotated[
        bool,
        typer.Option(
            "--brief",
            help="极简输出：文本一行摘要；配合 --json 只留 ok/errors/warnings/suppressed（纯开关，优先于 --summary）",
        ),
    ] = False,
    strict: Annotated[
        bool, typer.Option("--strict", help="warn 也算不通过（退出码 3；默认只有 error 才 3）")
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """对剪辑计划做镜头规范校验（机器可查的「好看」底线）。

    默认 standard 按配方检查节奏；计划顶层写 "style":"full_clip"（或 --style full_clip）
    表示要整段保留，不报 R1/R2/R3 节奏建议，仍校验转场/理由/抠像/字幕等正确性。
    退出码：0 通过（默认 warn 不改码）/ 3 有 error（或 --strict 下有任一项）/ 1 读取或解析失败。
    示例：cutlens lint plan.json --json；cutlens lint plan.json --style full_clip --summary --json
    """
    from cutlens.lint import count_by_rule, format_report, run_lint
    from cutlens.recipes import get_recipe
    from cutlens.render import load_plan

    del workspace  # 占位：统一接受 -w，lint 只读计划文件本身
    try:
        plan = load_plan(plan_file)
        report = run_lint(
            plan,
            get_recipe(recipe_name),
            plan_path=plan_file,
            style=style or None,
        )
    except Exception as e:
        if as_json:
            payload = {
                "schema_version": 1,
                "ok": False,
                "error": {
                    "code": "LINT_FAILED",
                    "message": str(e),
                    "hint": "检查 plan JSON、--recipe 与 --style 取值",
                },
            }
            _emit_json(payload)
        else:
            typer.secho(f"lint 失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    errors, warnings = report.errors, report.warnings
    if as_json:
        if brief:
            from cutlens.agentout import build_lint_brief

            payload = build_lint_brief(report)
        elif summary:
            payload = {
                "schema_version": 1,
                "ok": not errors,
                "style": report.style,
                "errors": len(errors),
                "warnings": len(warnings),
                "suppressed": len(report.suppressed),
                "rule_counts": count_by_rule(report.findings),
                "suppressed_rules": count_by_rule(report.suppressed),
                "findings": [f.to_dict() for f in errors],
            }
        else:
            payload = {
                "schema_version": 1,
                "ok": not errors,
                "errors": len(errors),
                "warnings": len(warnings),
                "style": report.style,
                "suppressed": len(report.suppressed),
                "findings": [f.to_dict() for f in report.findings],
            }
        _emit_json(payload, fields)
    elif brief:
        from cutlens.agentout import format_lint_brief_text

        typer.echo(format_lint_brief_text(report))
    else:
        typer.echo(format_report(report, summary=summary))
    if errors or (strict and report.findings):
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
    fields: FieldsOpt = None,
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
        _emit_json({"schema_version": 1, "ok": True, **result}, fields)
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
    fields: FieldsOpt = None,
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
        _emit_json({"schema_version": 1, **report}, fields)
    else:
        typer.echo(format_flow_report(report))


@app.command()
def qc(
    video: Annotated[Path, typer.Argument(help="成片/视频文件（本地只读体检）")],
    expected_edl: Annotated[
        Path | None,
        typer.Option(
            "--expected-edl",
            help="期望时间线 JSON：数组=硬切秒列表，或 {duration?,cuts?}；render cuts.json 含 parts 时自动跳过 overlap/transition/black 非硬切边界与窗口，internal_cuts（保留段内源片快切点）按内部剪点核对（不报 UNEXPECTED_CUT、缺失不报错）；含 parts 时默认做音频核对（成片逐段 vs 源音频同步/内容 + 黑场静音，源视频用 -w 工作区只读解析），--no-audio-check 关闭、--audio-lag-ms 调容差；显式 --expect-* 会覆盖对应字段",
        ),
    ] = None,
    expect_duration: Annotated[
        float | None,
        typer.Option("--expect-duration", help="期望成片时长（秒）"),
    ] = None,
    expect_cuts: Annotated[
        str | None,
        typer.Option(
            "--expect-cuts",
            help="期望硬切时间（秒，逗号/空格分隔，如 2.0,5.5）",
        ),
    ] = None,
    range_spec: Annotated[
        str | None,
        typer.Option(
            "--range",
            help="只检查成片该时间窗内的硬切/黑场/期望剪点（START-END 秒，如 60-75；增量复检用）",
        ),
    ] = None,
    duration_tol: Annotated[
        float, typer.Option("--duration-tol", help="时长容差（秒，默认 0.15）")
    ] = 0.15,
    cut_tol: Annotated[
        float, typer.Option("--cut-tol", help="硬切匹配容差（秒，默认 0.10）")
    ] = 0.10,
    black_luma: Annotated[
        float, typer.Option("--black-luma", help="黑场平均亮度阈值 0–255（默认 12）")
    ] = 12.0,
    black_min_sec: Annotated[
        float, typer.Option("--black-min-sec", help="黑场最短持续秒（默认 0.20）")
    ] = 0.20,
    sheet_out: Annotated[
        Path | None,
        typer.Option(
            "--sheet-out",
            help="可选：仅当存在可定位异常时写异常帧联系表 JPG（默认不生成任何图片）",
        ),
    ] = None,
    only_hard_cuts: Annotated[
        bool,
        typer.Option(
            "--only-hard-cuts",
            help="只统计真实硬切：cuts.spikes/detected 排除 overlap/transition/black/fade_in 窗口与黑场边界（纯开关）",
        ),
    ] = False,
    no_audio_check: Annotated[
        bool,
        typer.Option(
            "--no-audio-check",
            help="关闭 --expected-edl（含 parts 的 render cuts.json）默认启用的音频核对（纯开关）",
        ),
    ] = False,
    audio_lag_ms: Annotated[
        float,
        typer.Option(
            "--audio-lag-ms",
            help="音频核对容差（毫秒，默认 40）：|成片相对源音频滞后| 超过即 fail；±0.35s 归一化互相关",
        ),
    ] = 40.0,
    brief: Annotated[
        bool,
        typer.Option(
            "--brief",
            help="极简输出：文本一行（verdict/issues/audio_check 摘要）；配合 --json 只留核心键（纯开关）",
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出一行紧凑 JSON（pass/fail + 异常列表；纯开关）"),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""成片紧凑体检：硬切尖峰/黑场/响度/期望时长与剪点/音频核对，默认零图片、低 token。

    与 flow-check 互补：flow-check 查接缝/配方；qc 直接量成片（低分辨率帧扫描 + 音频统计），
    给 pass / warn / fail 和紧凑异常列表；只有显式 --sheet-out 且确有异常时才出图。
    统一接受 -w/--workspace：qc 不写工作区；音频核对时只读工作区解析源视频（video_id→路径）。
    --expected-edl 为含 parts 的 render cuts.json 时默认逐段核对成片音频与源音频的同步/内容
    及黑场静音（--no-audio-check 关闭，--audio-lag-ms 容差默认 40ms）。
    退出码：0 通过（warn 不改码）/ 3 有 error / 1 输入或解析失败。
    示例：cutlens qc out.mp4 --json
    示例：cutlens qc out.mp4 -w .\ws --json
    示例：cutlens qc out.mp4 --expect-duration 3.0 --expect-cuts 2.0 --json
    示例：cutlens qc out.mp4 --range 60-75 --json（只查改动区间，未改段不重看）
    示例：cutlens qc out.mp4 --expected-edl edl.json --sheet-out qc_anomaly.jpg --json
    示例：cutlens qc out.mp4 --expected-edl edl.json --only-hard-cuts --json
    示例：cutlens qc out.mp4 --expected-edl out.mp4.cuts.json -w .\ws --audio-lag-ms 40 --json
    示例：cutlens qc out.mp4 --expected-edl out.mp4.cuts.json --no-audio-check --json
    """
    from cutlens.qc import (
        QcError,
        analyze_qc,
        format_qc_text,
        load_edl,
        write_anomaly_sheet,
    )

    try:
        exp_dur: float | None = None
        exp_cuts: list[float] | None = None
        exp_internal: list[Any] = []
        non_cut_windows: list[dict[str, Any]] = []
        audio_parts: list[dict[str, Any]] | None = None
        music: dict[str, Any] | None = None
        head_black = 0.0
        black_windows: list[dict[str, Any]] | None = None
        if expected_edl is not None:
            edl_spec = load_edl(expected_edl)
            exp_dur = edl_spec["duration"]
            exp_cuts = edl_spec["cuts"]
            exp_internal = list(edl_spec.get("internal_cuts") or [])
            non_cut_windows = list(edl_spec["non_cut_windows"])
            audio_parts = edl_spec.get("parts")
            music = edl_spec.get("music")
            head_black = float(edl_spec.get("black_head") or 0.0)
            black_windows = edl_spec.get("black_windows")
        if expect_duration is not None:
            if not math.isfinite(expect_duration) or expect_duration <= 0:
                raise QcError("QC_ARGS", "--expect-duration 必须为正数")
            exp_dur = float(expect_duration)
        if expect_cuts is not None:
            raw_parts = [
                p
                for p in expect_cuts.replace("，", ",").replace(" ", ",").split(",")
                if p.strip()
            ]
            try:
                exp_cuts = [float(p) for p in raw_parts]
            except ValueError as e:
                raise QcError(
                    "QC_ARGS",
                    f"--expect-cuts 无法解析：{expect_cuts!r}",
                    "用逗号分隔秒数，如 2.0,5.5",
                ) from e
            if any(not math.isfinite(x) or x < 0 for x in exp_cuts):
                raise QcError("QC_ARGS", "--expect-cuts 不能为负或非有限值")
        if duration_tol < 0 or cut_tol < 0 or black_min_sec < 0:
            raise QcError("QC_ARGS", "容差/最短黑场阈值不能为负")
        if not math.isfinite(audio_lag_ms) or audio_lag_ms < 0:
            raise QcError(
                "QC_ARGS",
                "--audio-lag-ms 必须为非负有限数（毫秒）",
                "常用 40（默认）；0 表示零容差",
            )
        if not (0 <= black_luma <= 255):
            raise QcError("QC_ARGS", "--black-luma 必须在 0–255")
        range_t: tuple[float | None, float | None] | None = None
        if range_spec:
            from cutlens.sheet import parse_range_spec

            try:
                range_t = parse_range_spec(range_spec)
            except ValueError as e:
                raise QcError("QC_ARGS", str(e)) from e
        payload = analyze_qc(
            video,
            expected_duration=exp_dur,
            expected_cuts=exp_cuts,
            internal_cuts=exp_internal,
            non_cut_windows=non_cut_windows,
            only_hard_cuts=only_hard_cuts,
            range_t=range_t,
            cut_tol=cut_tol,
            duration_tol=duration_tol,
            black_luma=black_luma,
            black_min_sec=black_min_sec,
            audio_parts=audio_parts,
            music=music,
            audio_check=not no_audio_check,
            audio_lag_ms=audio_lag_ms,
            head_black=head_black,
            black_windows=black_windows,
            workspace=workspace,
        )
        if sheet_out is not None:
            payload["sheet"] = write_anomaly_sheet(video, payload, sheet_out)
    except QcError as e:
        if as_json:
            _emit_json(
                {"schema_version": 1, "ok": False, "error": e.to_dict()}
            )
        else:
            msg = f"qc 失败：{e.message}" + (f"（{e.hint}）" if e.hint else "")
            typer.secho(msg, fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    except Exception as e:
        if as_json:
            _emit_json_error("QC_FAILED", str(e), "检查文件路径与 ffmpeg/ffprobe")
        else:
            typer.secho(f"qc 失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        if brief:
            from cutlens.agentout import build_qc_brief

            _emit_json(build_qc_brief(payload), fields)
        else:
            _emit_json(payload, fields)
    elif brief:
        from cutlens.agentout import format_qc_brief_text

        typer.echo(format_qc_brief_text(payload))
    else:
        typer.echo(format_qc_text(payload))
    if not payload["ok"]:
        raise typer.Exit(3)


@app.command()
def bill(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（同素材基线/分项估算/假设；纯开关）"),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""消耗账单（估算上界·内容账）：同素材基线下的 R_est、ASR/文本/视觉分项、假设清单。

    示例：cutlens bill -w .\ws --json
    """
    from cutlens.budget import format_bill, workspace_bill

    bill_data = workspace_bill(_open_ws(workspace))
    if as_json:
        _emit_json({"schema_version": 1, **bill_data}, fields)
        return
    typer.echo(format_bill(bill_data))


@app.command()
def scorecard(
    as_json: Annotated[
        bool, typer.Option("--json", help="输出 JSON（tokens/timing/coverage/hints；纯开关）")
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""只读记分卡：从工作区重建 token 估算 / 耗时 / 场记覆盖（验收用，不改任何东西）。

    示例：cutlens scorecard -w .\ws
    """
    from cutlens.scorecard import format_scorecard
    from cutlens.scorecard import scorecard as build_scorecard

    card = build_scorecard(_open_ws(workspace))
    if as_json:
        _emit_json(card, fields)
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
    fields: FieldsOpt = None,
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
        _emit_json({"schema_version": 1, **result}, fields)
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
    fields: FieldsOpt = None,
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
        _emit_json(payload, fields)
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


def _load_notes_manifest(manifest: Path) -> list[dict[str, Any]]:
    if not manifest.is_file():
        raise ValueError(f"清单文件不存在：{manifest}")
    try:
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    except Exception as e:
        raise ValueError(f"清单不是合法 JSON：{e}") from e
    raw = data.get("items") if isinstance(data, dict) else data
    if not isinstance(raw, list) or not raw:
        raise ValueError("清单必须是非空数组，或含 items 数组的对象")
    base = manifest.parent
    items: list[dict[str, Any]] = []
    for i, e in enumerate(raw, 1):
        if not isinstance(e, dict):
            raise TypeError(f"清单第 {i} 项必须是对象")
        video = str(e.get("video", "")).strip()
        file_s = str(e.get("file", "")).strip()
        if not video or not file_s:
            raise ValueError(f"清单第 {i} 项需要 video 与 file")
        fp = Path(file_s)
        if not fp.is_absolute():
            fp = base / fp
        items.append({"video": video, "file": fp})
    return items


@notes_app.command("import")
def notes_import(
    video: Annotated[
        str | None,
        typer.Argument(help="视频路径或 video_id（--manifest 模式下可省略）"),
    ] = None,
    file: Annotated[
        Path | None,
        typer.Argument(
            help='场记 JSON（--manifest 模式下可省略）：[{"shot":1,"text":"…"}] 或 [{"chapter":1,"start_t":0,"end_t":60,"text":"…"}]'
        ),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help='批量清单 JSON：数组或 {"items":[{"video":"…","file":"…"}]}；file 相对路径按清单所在目录解析',
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出 JSON（schema_version/ok/video_id/imported 或 results；失败也给 JSON；纯开关）",
        ),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """把 AI 的理解批量固化入库（反复剪辑不再重读视频）。

    单条：cutlens notes import <视频> <场记.json> [--json]
    批量：cutlens notes import --manifest notes_manifest.json [--json]
    """
    from cutlens.index import FrameIndex
    from cutlens.notes import import_notes_file

    if manifest is not None:
        if video is not None or file is not None:
            msg = "用了 --manifest 就不要再给 VIDEO/FILE"
            if as_json:
                _emit_json_error("NOTES_ARGS", msg, "批量请只传 --manifest <清单.json>")
            else:
                typer.secho(f"用法错误：{msg}", fg=typer.colors.RED, err=True)
            raise typer.Exit(2)
        try:
            items = _load_notes_manifest(manifest)
        except (ValueError, TypeError) as e:
            if as_json:
                _emit_json_error(
                    "NOTES_MANIFEST_INVALID", str(e), "检查清单 JSON 与 file 路径"
                )
            else:
                typer.secho(f"清单无效：{e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from e
        ws = _open_ws(workspace)
        results: list[dict[str, Any]] = []
        failures = 0
        for item in items:
            v_in, fp = str(item["video"]), Path(item["file"])
            if not fp.is_file():
                failures += 1
                err = {
                    "code": "NOTES_FILE_NOT_FOUND",
                    "message": f"场记文件不存在：{fp}",
                }
                results.append(
                    {"video": v_in, "file": str(fp), "ok": False, "error": err}
                )
                continue
            try:
                video_id = FrameIndex(ws).resolve_video(v_in)
                n = import_notes_file(ws, video_id, fp)
            except Exception as e:  # noqa: BLE001 - 批量逐项隔离失败，继续其它条目
                failures += 1
                code = (
                    "NOTES_VIDEO_NOT_FOUND"
                    if isinstance(e, KeyError)
                    else "NOTES_IMPORT_FAILED"
                )
                results.append(
                    {
                        "video": v_in,
                        "file": str(fp),
                        "ok": False,
                        "error": {"code": code, "message": str(e)},
                    }
                )
                continue
            results.append(
                {
                    "video": v_in,
                    "file": str(fp),
                    "video_id": video_id,
                    "ok": True,
                    "imported": n,
                }
            )
        ok = failures == 0
        if as_json:
            _emit_json(
                {
                    "schema_version": 1,
                    "ok": ok,
                    "count": len(results),
                    "succeeded": len(results) - failures,
                    "failed": failures,
                    "results": results,
                },
                fields,
            )
        else:
            typer.secho(
                f"批量导入完成：成功 {len(results) - failures} / 共 {len(results)}"
                f"（失败 {failures}）",
                fg=typer.colors.GREEN if ok else typer.colors.RED,
                err=not ok,
            )
            for r in results:
                if r["ok"]:
                    typer.echo(
                        f"  OK {r['video_id']} ← {r['file']}：已固化 {r['imported']} 条场记"
                    )
                else:
                    typer.echo(f"  FAIL {r['video']} ← {r['file']}：{r['error']['message']}")
        if not ok:
            raise typer.Exit(1)
        return

    if video is None or file is None:
        msg = "缺少 VIDEO 和 FILE（或改用 --manifest 批量导入）"
        if as_json:
            _emit_json_error("NOTES_ARGS", msg, "单条：notes import <视频> <场记.json>")
        else:
            typer.secho(f"用法错误：{msg}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    if not file.is_file():
        msg = f"场记文件不存在：{file}（先写场记 JSON，再 notes import）"
        if as_json:
            _emit_json_error("NOTES_FILE_NOT_FOUND", msg)
        else:
            typer.secho(msg, fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    ws = _open_ws(workspace)
    try:
        video_id = FrameIndex(ws).resolve_video(video)
        n = import_notes_file(ws, video_id, file)
    except Exception as e:
        if as_json:
            code = (
                "NOTES_VIDEO_NOT_FOUND"
                if isinstance(e, KeyError)
                else "NOTES_IMPORT_FAILED"
            )
            _emit_json_error(code, str(e), "检查视频是否已 analyze、场记 JSON 条目格式")
        else:
            typer.secho(f"写入场记失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        _emit_json(
            {
                "schema_version": 1,
                "ok": True,
                "video_id": video_id,
                "imported": n,
                "file": str(file),
            },
            fields,
        )
    else:
        typer.secho(f"已固化 {n} 条场记（video_id={video_id}）", fg=typer.colors.GREEN)


@notes_app.command("clear")
def notes_clear(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（schema_version/ok/video_id/cleared；纯开关）"),
    ] = False,
    fields: FieldsOpt = None,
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
        if as_json:
            _emit_json_error("NOTES_CLEAR_FAILED", str(e), "检查视频是否已 analyze")
        else:
            typer.secho(f"清理失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        _emit_json(
            {
                "schema_version": 1,
                "ok": True,
                "video_id": video_id,
                "cleared": n,
            },
            fields,
        )
    else:
        typer.secho(f"已清空 {n} 条场记", fg=typer.colors.GREEN)


@notes_app.command("list")
def notes_list(
    video: Annotated[
        str | None,
        typer.Argument(
            help="视频路径或 video_id；省略则列出已有场记的视频及条数"
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（视频总览或该视频全部场记；纯开关）"),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """查看已有场记：不带 VIDEO 列出有场记的视频；带 VIDEO 返回该视频全部场记。"""
    from cutlens.index import FrameIndex
    from cutlens.notes import format_notes_text, list_noted_videos, notes_payload

    ws = _open_ws(workspace)
    if video is None:
        rows = list_noted_videos(ws)
        if as_json:
            _emit_json(
                {
                    "schema_version": 1,
                    "ok": True,
                    "count": len(rows),
                    "videos": rows,
                },
                fields,
            )
            return
        if not rows:
            typer.echo("暂无视频场记（先 cutlens analyze，再 notes import）")
            return
        typer.echo(f"场记总览（{len(rows)} 个视频）：")
        for r in rows:
            typer.echo(
                f"  {r['video_id']}  {r['name']}  {r['duration']:.1f}s  "
                f"镜头 {r['shot_count']} 条 · 章级 {r['chapter_count']} 条"
            )
        typer.echo("查看详情：cutlens notes show <video_id> [-w <workspace>]")
        return
    try:
        video_id = FrameIndex(ws).resolve_video(video)
        payload = notes_payload(ws, video_id)
    except Exception as e:
        if as_json:
            code = (
                "NOTES_VIDEO_NOT_FOUND"
                if isinstance(e, KeyError)
                else "NOTES_READ_FAILED"
            )
            _emit_json_error(code, str(e), "先 cutlens status 查看工作区现有视频")
        else:
            typer.secho(f"读取场记失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        _emit_json({"schema_version": 1, "ok": True, **payload}, fields)
    else:
        typer.echo(format_notes_text(payload))


@notes_app.command("show")
def notes_show(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（video_id/shots/chapters/计数；纯开关）"),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """查看某个视频的全部场记（镜头级 + 章级，不再打开 sqlite）。"""
    from cutlens.index import FrameIndex
    from cutlens.notes import format_notes_text, notes_payload

    ws = _open_ws(workspace)
    try:
        video_id = FrameIndex(ws).resolve_video(video)
        payload = notes_payload(ws, video_id)
    except Exception as e:
        if as_json:
            code = (
                "NOTES_VIDEO_NOT_FOUND"
                if isinstance(e, KeyError)
                else "NOTES_READ_FAILED"
            )
            _emit_json_error(code, str(e), "先 cutlens status 查看工作区现有视频")
        else:
            typer.secho(f"读取场记失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        _emit_json({"schema_version": 1, "ok": True, **payload}, fields)
    else:
        typer.echo(format_notes_text(payload))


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
def transcribe(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="faster-whisper 模型路径或模型名（默认 small；默认只读本地缓存，不联网）",
        ),
    ] = None,
    language: Annotated[
        str | None,
        typer.Option("--language", help="语言代码（如 zh / en）；默认让后端自动检测"),
    ] = None,
    start: Annotated[
        float | None,
        typer.Option("--start", help="起始秒（源视频秒；默认 0）"),
    ] = None,
    end: Annotated[
        float | None,
        typer.Option("--end", help="结束秒（源视频秒；默认到视频结尾）"),
    ] = None,
    allow_download: Annotated[
        bool,
        typer.Option(
            "--allow-download",
            help="允许联网下载模型（默认禁止：只读本地路径/缓存）",
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（cues/meta/schema_version；纯开关）"),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""本地 ASR 回退：用本机 faster-whisper 转写语音（默认只读本地，不联网）。

    默认只读本地：缺 faster_whisper 或本地模型时返回 ASR_UNAVAILABLE（退出码 1），
    提示跳过语音转写、notes.audio 留空即可，不阻塞剪辑；需要启用时安装
    faster-whisper 并准备本地模型，或显式加 --allow-download。
    输出 cues 的时间是源视频秒（start_t/end_t/text）。
    示例：cutlens transcribe ws\clip.mp4 -w .\ws --language zh --json
    """
    from cutlens.asr import AsrError, format_transcript, transcribe_video

    ws = _open_ws(workspace)
    try:
        payload = transcribe_video(
            ws,
            video,
            model=model,
            language=language,
            start=start,
            end=end,
            allow_download=allow_download,
        )
    except AsrError as e:
        if as_json:
            _emit_json_error(e.code, e.message, e.hint)
        else:
            typer.secho(f"转写失败：{e.message}", fg=typer.colors.RED, err=True)
            if e.hint:
                typer.secho(f"提示：{e.hint}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(e.exit_code) from None
    except Exception as e:  # noqa: BLE001 - 兜底成结构化错误，不向用户泄 traceback
        if as_json:
            _emit_json_error(
                "ASR_FAILED",
                str(e),
                "检查视频/ffmpeg 与本地模型；缺本地模型可显式加 --allow-download",
            )
        else:
            typer.secho(f"转写失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    if as_json:
        _emit_json(payload, fields)
        return
    typer.echo(format_transcript(payload))


@app.command()
def speech(
    video: Annotated[str, typer.Argument(help="视频路径或 video_id")],
    window: Annotated[
        float,
        typer.Option("--window", help="短时 RMS 窗长（秒，默认 0.02）"),
    ] = 0.02,
    min_speech: Annotated[
        float,
        typer.Option("--min-speech", help="最短语音段（秒），更短的语音段丢弃（默认 0.2）"),
    ] = 0.2,
    min_silence: Annotated[
        float,
        typer.Option("--min-silence", help="最短静音间隙（秒），更短的间隙并入语音（默认 0.3）"),
    ] = 0.3,
    threshold_db: Annotated[
        float,
        typer.Option(
            "--threshold-db",
            help="语音阈值 dBFS（默认 -28；整体偏轻的录音按 98 分位参考电平自适应下调）",
        ),
    ] = -28.0,
    sr: Annotated[
        int,
        typer.Option("--sr", help="分析采样率 Hz（默认 16000）"),
    ] = 16000,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help=(
                "输出 JSON（speech_segments/silence_segments/total_speech_s/"
                "total_silence_s/params/audio；失败也给 JSON；纯开关）"
            ),
        ),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""语音活动检测（本地 DSP，零 token，不依赖 ASR）：返回源视频秒的语音段/静音段。

    不依赖 faster-whisper 模型：短时 RMS + 自适应阈值定位口播/停顿/切口；
    --min-silence 合并更短的语音间隙，--min-speech 丢弃更短的语音段。
    纯能量法不能区分人声与音乐/噪声；需要文字用 transcribe（本地 ASR）或 notes。
    示例：cutlens speech clip.mp4 -w .\ws --json
    """
    from cutlens.speech import (
        SPEECH_FAILED_HINT,
        SpeechError,
        analyze_speech,
        format_speech_md,
    )

    def _fail(exc: SpeechError) -> None:
        if as_json:
            _emit_json_error(exc.code, exc.message, exc.hint)
        else:
            typer.secho(f"语音活动分析失败：{exc.message}", fg=typer.colors.RED, err=True)
            if exc.hint:
                typer.secho(f"提示：{exc.hint}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(exc.exit_code)

    ws = _open_ws(workspace)
    try:
        payload = analyze_speech(
            ws,
            video,
            window=window,
            min_speech=min_speech,
            min_silence=min_silence,
            threshold_db=threshold_db,
            sr=sr,
        )
    except SpeechError as e:
        _fail(e)
    except Exception as e:  # noqa: BLE001 - 兜底成结构化错误，不向用户泄 traceback
        _fail(SpeechError("SPEECH_FAILED", str(e), hint=SPEECH_FAILED_HINT))
    if as_json:
        _emit_json(payload, fields)
        return
    typer.echo(format_speech_md(payload))


def _active_budget_limit(ctx: Any = None) -> int:
    """当前生效的输出预算字符数（含 --max-output 覆盖；关闭预算时按默认 6000）。"""
    limit: int | None = None
    if ctx is not None:
        with contextlib.suppress(Exception):
            command = getattr(ctx.find_root(), "command", None)
            override = getattr(command, "_budget_override", None)
            if isinstance(override, int):
                limit = override
    if limit is None:
        limit = _output_budget.resolve_budget_limit()
    if limit <= 0:
        limit = _output_budget.DEFAULT_BUDGET_CHARS
    return limit


def _brief_output_target(ctx: Any = None) -> int:
    """--brief 紧凑输出的字符目标：预算内留 2 字符余量（换行）。"""
    return max(200, _active_budget_limit(ctx) - 2)


@app.command()
def shots(
    ctx: typer.Context,
    videos: Annotated[
        list[str] | None,
        typer.Argument(help="视频路径或 video_id（可多个；--all 时可省略）"),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出紧凑 JSON（单视频：schema_version/frames_dir/rep_frame_path/dup_of_t；多视频/--all：results；纯开关）",
        ),
    ] = False,
    summary: Annotated[
        bool,
        typer.Option(
            "--summary",
            help="瘦身速览：章摘要 + 一行一镜 + 章级拼图路径/快切点（先读拼图再回单帧）",
        ),
    ] = False,
    brief: Annotated[
        bool,
        typer.Option(
            "--brief",
            help=(
                "紧凑简报（优先于 --summary）：文本每视频几行；配合 --json 输出精简 JSON"
                "（video_id/时长/镜头数/每镜起止+动量/快切点/章拼图路径），"
                "4 视频也压在默认输出预算内（纯开关）"
            ),
        ),
    ] = False,
    all_videos: Annotated[
        bool,
        typer.Option(
            "--all",
            help="一次处理工作区全部已索引视频（返回批量 results；纯开关）",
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
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""导出镜头表：特征索引摊成结构化文本 + 章级故事板（默认生成，缓存复用）。

    读图默认先读每章一张拼图（4–12 格、烧时间码），小字/表情/刀口核验再回单帧；
    带「⚠与Xs重复·可跳过读图」的镜头不用读；快切点见 scene_cuts_t。
    单视频输出保持旧结构；多个 VIDEO 或 --all 输出批量 results（单进程完成，避免
    循环启动 10 次进程）。批量 --json 每项含完整 table；想省上下文用 --summary 或 --brief
    （--brief 对 --json 也生效：4 视频精简结构压在默认 6000 字符预算内，不再落盘）。
    示例：cutlens shots 我的视频.mp4 -w .\ws --summary；cutlens shots --all --summary
    示例：cutlens shots id1 id2 id3 id4 --json --brief --no-storyboard
    """
    from cutlens.index import FrameIndex
    from cutlens.progress import Progress, estimate_shots_line
    from cutlens.shots import (
        build_shot_table,
        build_shots_batch_brief_payload,
        build_shots_brief_payload,
        format_shot_table_md,
        format_shot_table_summary,
        format_shots_batch_brief_text_fit,
        format_shots_brief_text_fit,
        shot_table_json,
    )

    ws = _open_ws(workspace)
    index = FrameIndex(ws)
    targets: list[str] = list(videos or [])
    if all_videos and targets:
        msg = "用了 --all 就不要再给 VIDEO"
        if as_json:
            _emit_json_error("SHOTS_ARGS", msg, "二选一：给视频列表，或 --all")
        else:
            typer.secho(f"用法错误：{msg}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    batch_mode = all_videos or len(targets) > 1
    if all_videos:
        targets = [str(r["id"]) for r in index.list_videos()]
        if not targets:
            msg = "工作区还没有已索引视频（先运行 cutlens analyze）"
            if as_json:
                _emit_json_error("SHOTS_NO_VIDEOS", msg)
            else:
                typer.secho(msg, fg=typer.colors.RED, err=True)
            raise typer.Exit(1)
    elif not targets:
        msg = "缺少 VIDEO：请给至少一个视频路径/video_id，或用 --all"
        if as_json:
            _emit_json_error("SHOTS_ARGS", msg)
        else:
            typer.secho(f"用法错误：{msg}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)

    progress = Progress(enabled=not quiet)
    if not batch_mode:
        video = targets[0]
        try:
            video_id = index.resolve_video(video)
            row = index.get_video(video_id)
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
            if as_json:
                _emit_json_error(
                    "SHOTS_FAILED", str(e), "检查视频是否已 analyze、工作区是否正确"
                )
            else:
                typer.secho(f"导出失败：{e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from e
        if as_json:
            if brief:
                _emit_json(
                    build_shots_brief_payload(
                        table, max_chars=_brief_output_target(ctx)
                    ),
                    fields,
                )
            elif fields is None:
                typer.echo(shot_table_json(table))
            else:
                _emit_json(json.loads(shot_table_json(table)), fields)
        elif brief:
            typer.echo(
                format_shots_brief_text_fit(
                    table, max_chars=_brief_output_target(ctx)
                )
            )
        elif summary:
            typer.echo(format_shot_table_summary(table))
        else:
            typer.echo(format_shot_table_md(table))
        return

    results: list[dict[str, Any]] = []
    blocks: list[str] = []
    failures = 0
    for i, raw_video in enumerate(targets, start=1):
        if not quiet:
            progress.update(f"镜头表 {i}/{len(targets)}：{raw_video}", force=True)
        try:
            video_id = index.resolve_video(raw_video)
            table = build_shot_table(
                ws,
                video_id,
                build_storyboards=not no_storyboard,
                scene_threshold=scene_threshold,
                progress=progress,
                stable=stable,
            )
            results.append(
                {"video_id": video_id, "ok": True, "table": json.loads(shot_table_json(table))}
            )
            if not as_json and not brief:
                block = (
                    format_shot_table_summary(table)
                    if summary
                    else format_shot_table_md(table)
                )
                blocks.append(f"===== {video_id}（{raw_video}）=====\n{block}")
        except Exception as e:  # noqa: BLE001 - 批量逐视频隔离失败，继续其它视频
            failures += 1
            results.append(
                {
                    "video": raw_video,
                    "ok": False,
                    "error": {"code": "SHOTS_FAILED", "message": str(e)},
                }
            )
            if not as_json and not brief:
                blocks.append(f"===== {raw_video}（失败）=====\n导出失败：{e}")
    progress.finish(
        f"批量镜头表：成功 {len(results) - failures} / 共 {len(results)}（失败 {failures}）"
    )
    ok = failures == 0
    if as_json:
        if brief:
            _emit_json(
                build_shots_batch_brief_payload(
                    results, max_chars=_brief_output_target(ctx)
                ),
                fields,
            )
        else:
            _emit_json(
                {
                    "schema_version": 1,
                    "ok": ok,
                    "count": len(results),
                    "succeeded": len(results) - failures,
                    "failed": failures,
                    "results": results,
                },
                fields,
            )
    elif brief:
        typer.echo(
            format_shots_batch_brief_text_fit(
                results, max_chars=_brief_output_target(ctx)
            )
        )
    else:
        typer.echo("\n\n".join(blocks))
    if not ok:
        raise typer.Exit(1)


plan_app = typer.Typer(
    add_completion=False,
    help="计划快照与增量 delta：改完 plan 只读变更段，不重读全文。",
)
app.add_typer(plan_app, name="plan")


def _plansnap_error(e: Any, as_json: bool) -> None:
    if as_json:
        _emit_json_error(e.code, e.message, e.hint)
    else:
        msg = f"错误：{e.message}"
        if e.hint:
            msg += f"（{e.hint}）"
        typer.secho(msg, fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


def _snapshot_brief(snap: dict[str, Any]) -> dict[str, Any]:
    return {
        "snapshot": snap["snapshot"],
        "rev": snap["rev"],
        "created": snap["created"],
        "segment_count": snap["segment_count"],
    }


def _auto_snapshot(
    ws: Any, plan: dict[str, Any], plan_file: Path, source: str
) -> dict[str, Any] | None:
    from cutlens.plansnap import PlansnapError, save_snapshot

    try:
        return save_snapshot(ws.root, plan, source=source, source_plan=plan_file)
    except (PlansnapError, OSError) as e:
        typer.secho(
            f"提示：plan 快照未写入（{e}）；不影响成片",
            fg=typer.colors.YELLOW,
            err=True,
        )
        return None


@plan_app.command("diff")
def plan_diff(
    plan_file: Annotated[Path, typer.Argument(help="要对比的新计划 JSON（AI 刚改完的）")],
    against: Annotated[
        str,
        typer.Option(
            "--against",
            help="对比基准：last（上次快照，默认）或快照 id/唯一前缀",
        ),
    ] = "last",
    summary: Annotated[
        bool, typer.Option("--summary", help="只输出一行 delta 摘要（纯开关）")
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help=(
                "输出紧凑 JSON（schema_version/ok/against/new/changed/summary/counts/"
                "unchanged_count/unchanged_indexes/added/removed/modified/global/film；"
                "纯开关）"
            ),
        ),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """新 plan 只与上次/指定快照比，只输出 delta（未变段可跳过重读）。

    示例：cutlens plan diff plan.json --against last --json
    """
    from cutlens.plansnap import (
        PlansnapError,
        diff_plan,
        format_diff_text,
        load_plan_document,
        resolve_snapshot,
    )

    try:
        plan = load_plan_document(plan_file)
        snap = resolve_snapshot(workspace, against)
        delta = diff_plan(snap["plan"], plan)
    except PlansnapError as e:
        _plansnap_error(e, as_json)
        return
    if as_json:
        new_fp = str(delta["new_fingerprint"])
        payload = {
            "schema_version": 1,
            "ok": True,
            "against": {
                "snapshot": snap["snapshot"],
                "rev": snap["rev"],
                "created_at": snap["created_at"],
                "source": snap["source"],
                "source_plan": snap["source_plan"],
            },
            "new": {
                "fingerprint": new_fp,
                "rev": new_fp[:12],
                "segment_count": delta["counts"]["segments"],
                "plan": str(plan_file.resolve()),
            },
            "changed": delta["changed"],
            "summary": delta["summary"],
            "counts": delta["counts"],
            "unchanged_count": delta["unchanged_count"],
            "unchanged_indexes": delta["unchanged_indexes"],
            "added": delta["added"],
            "removed": delta["removed"],
            "modified": delta["modified"],
            "global": delta["global"],
            "film": delta["film"],
        }
        _emit_json(payload, fields)
        return
    if summary:
        typer.echo(delta["summary"])
        return
    typer.echo(format_diff_text(delta))


@plan_app.command("snapshots")
def plan_snapshots(
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出 JSON（schema_version/ok/count/latest/snapshots；纯开关）",
        ),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """列出工作区里的 plan 快照（时间/来源/段数，标出 latest）。"""
    from cutlens.plansnap import list_snapshots

    data = list_snapshots(workspace)
    if as_json:
        _emit_json(
            {
                "schema_version": 1,
                "ok": True,
                "workspace": str(workspace.resolve()),
                **data,
            },
            fields,
        )
        return
    typer.secho(
        f"plan 快照：{data['count']} 个（工作区 {workspace.resolve()}）",
        fg=typer.colors.CYAN,
    )
    if not data["count"]:
        typer.echo(
            f"尚无快照：cutlens render <plan.json> --dry-run -w {workspace} 会自动留痕，"
            f"或 cutlens plan snapshot <plan.json> -w {workspace}"
        )
        return
    for snap in data["snapshots"]:
        mark = "*" if snap["latest"] else " "
        plan_s = f"  {snap['source_plan']}" if snap["source_plan"] else ""
        typer.echo(
            f"{mark} {snap['rev']}  {snap['created_at']}  {snap['segment_count']} 段  "
            f"{snap['source'] or '-'}{plan_s}"
        )


@plan_app.command("snapshot")
def plan_snapshot(
    plan_file: Annotated[Path, typer.Argument(help="要留快照的剪辑计划 JSON")],
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help=(
                "输出 JSON（schema_version/ok/snapshot/rev/created/created_at/"
                "segment_count/source/source_plan；纯开关）"
            ),
        ),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    """手动把 plan 存成内容寻址快照（并更新 latest；同内容幂等）。"""
    from cutlens.plansnap import PlansnapError, load_plan_document, save_snapshot

    try:
        plan = load_plan_document(plan_file)
        snap = save_snapshot(
            workspace, plan, source="manual", source_plan=plan_file
        )
    except PlansnapError as e:
        _plansnap_error(e, as_json)
        return
    except OSError as e:
        _plansnap_error(
            PlansnapError(
                "SNAPSHOT_WRITE_FAILED",
                f"快照写入失败：{e}",
                f"检查工作区 {workspace} 的写权限与磁盘空间后重试",
            ),
            as_json,
        )
        return
    if as_json:
        _emit_json(
            {
                "schema_version": 1,
                "ok": True,
                "workspace": str(workspace.resolve()),
                "plan": str(plan_file.resolve()),
                **snap,
            },
            fields,
        )
        return
    verb = "已保存" if snap["created"] else "快照已存在（同内容幂等）"
    typer.secho(
        f"{verb}：{snap['rev']}（{snap['segment_count']} 段）",
        fg=typer.colors.GREEN,
    )
    typer.echo(f"目录：{snap['snapshots_dir']}")


@app.command()
def preview(
    plan_file: Annotated[Path, typer.Argument(help="剪辑计划 JSON（AI 写的）")],
    segment: Annotated[
        int,
        typer.Option("--segment", "-s", help="要预览的段号（1 开始，按计划 segments 顺序）"),
    ],
    frames: Annotated[
        str | None,
        typer.Option(
            "--frames",
            help=(
                "要预览的源视频 0 基帧号，逗号分隔（如 '48,300'；须落在该段源范围内）；"
                "省略则按 --count 均匀采样"
            ),
        ),
    ] = None,
    count: Annotated[
        int,
        typer.Option("--count", help="默认均匀采样帧数（默认 6；省略 --frames 时生效）"),
    ] = 6,
    sheet: Annotated[
        Path | None,
        typer.Option(
            "--sheet",
            help="预览拼图输出路径（.jpg/.png；默认在计划目录 <plan>_seg<N>_preview.jpg）",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出 JSON（frames/effects/sheet/elapsed_s；纯开关）"),
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""段特效预览：在选定源帧上执行该段 effects（内建 + 自定义插件），写出带标签拼图，不渲染视频。

    回调 ctx 与正式渲染一致（params/plan_dir/fps/width/height/effect_frame_index 等）：
    画布与 render_fps 按 render_plan 同规则取计划主源（segments[0].video 或 plan.video）；
    --frames 是所选段源视频的 0 基帧号。只解码所选源帧，不编码任何视频。
    planar_replace 的 track JSON：{"quads":{"<帧号>":\[\[x,y]×4]}} 或扁平写法
    {"quads":{"<帧号>":\[x1,y1,x2,y2,x3,y3,x4,y4]}}（两种等价；numpy 数组亦可），
    四点须构成凸四边形（任意循环/顺逆顺序会归一化为 TL→TR→BR→BL；凹陷/自交/共线在
    lint/预检即报错）；自动色键模式在预览时与正式渲染一样预扫效果帧范围（插值+平滑）；
    自动跟踪默认 key_color=#008000、hue_range=45、min_saturation=0.25、min_value=0.25、
    min_area_fraction=0.001、smooth_window=5，连通域面积占帧比例小于 min_area_fraction
    的噪点视为未检出（按缺失帧插值/透传）。
    示例：cutlens preview plan.json --segment 1 --frames 48,300 --json
    示例：cutlens preview plan.json --segment 2 --count 6 --sheet pre.jpg
    """
    from cutlens.fxpreview import PreviewError, format_preview, preview_segment

    try:
        payload = preview_segment(
            plan_file,
            segment,
            frames=frames,
            count=count,
            sheet=sheet,
            workspace=workspace,
        )
    except PreviewError as e:
        if as_json:
            _emit_json_error(e.code, e.message, e.hint)
        else:
            typer.secho(f"preview 失败[{e.code}]：{e.message}", fg=typer.colors.RED, err=True)
            if e.hint:
                typer.secho(f"提示：{e.hint}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(e.exit_code) from None
    except Exception as e:
        if as_json:
            _emit_json_error(
                "PREVIEW_FAILED",
                f"预览失败：{type(e).__name__}: {e}",
                "检查计划、源视频与特效参数",
            )
        else:
            typer.secho(f"预览失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        _emit_json(payload, fields)
        return
    typer.echo(format_preview(payload))


def _emit_preflight_failure(
    preflight: dict[str, Any],
    *,
    as_json: bool,
    brief: bool,
    fields: str | None,
) -> None:
    from cutlens.render import format_preflight_text

    if as_json:
        payload: dict[str, Any] = {
            "ok": False,
            "stage": "preflight",
            "errors": preflight.get("errors") or [],
            "preflight": preflight,
        }
        if not brief:
            payload = {"schema_version": 1, **payload}
        _emit_json(payload, fields)
        return
    typer.echo(format_preflight_text(preflight))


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
        str | None,
        typer.Option(
            "--music-volume",
            help=(
                "BGM 音量倍率（默认 0.5；只作用 BGM 轨，成片原声不动）或 auto："
                "ffmpeg ebur128 实测 LUFS 自动对齐（叠加=比原声低 8 LU，--music-replace 对齐 -16 LUFS）"
            ),
        ),
    ] = None,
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
    music_duck: Annotated[
        bool | None,
        typer.Option(
            "--music-duck/--no-music-duck",
            help=(
                "自动压低配乐（按原声短时 RMS 包络生成 BGM 增益自动化："
                "原声响时 BGM 压低、安静处回升）："
                "--music-volume auto 时默认开，显式数值默认关；替换模式/原声无音轨时自动跳过并记录"
            ),
        ),
    ] = None,
    music_duck_db: Annotated[
        str | None,
        typer.Option(
            "--music-duck-db",
            help="duck 压低深度 dB（默认 8，范围 0..30；0=不压低）",
        ),
    ] = None,
    target_lufs: Annotated[
        str | None,
        typer.Option(
            "--target-lufs",
            help=(
                "终混响度目标 LUFS（默认关闭；设置后对最终混音按 ebur128 双遍对齐到目标"
                " ±1 LU，真峰值限幅 ≤ -1.0 dBTP；叠加/替换都生效；无音轨时跳过并记录）"
            ),
        ),
    ] = None,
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
            help=(
                "只预检与估算、不写出成片/片段文件（核源片/越界/转场素材/配乐+预计时长；"
                "成功后仅在工作区留 plan 快照；纯开关）"
            ),
        ),
    ] = False,
    preflight: Annotated[
        bool,
        typer.Option(
            "--preflight",
            help=(
                "渲染前预检：自动跑 lint + repeats 计划检查（跨段重复候选/同源区间重用仅告警）"
                " + dry-run 的 qc_preflight（soft_seams/internal_cuts）；有 lint error 或"
                " render 校验失败时不渲染、不写输出文件，输出紧凑错误摘要并退出码 3"
                "（渲染失败仍为 1）；配合 --dry-run 时在 dry-run 输出附带 preflight 汇总；"
                "配合 --json/--brief/--fields 可用（纯开关）"
            ),
        ),
    ] = False,
    verify: Annotated[
        bool,
        typer.Option(
            "--verify",
            help=(
                "渲染后自动验收：对成片跑 qc（等价 qc out.mp4 --expected-edl out.mp4.cuts.json"
                " -w ws，含 audio_check）与 flow-check；flow 配方按 plan 顶层 style 自动映射"
                "（standard→high-energy、long_take/story→long-take、full_clip 抑制 A2 长度警告），"
                "--flow-recipe 可覆盖；结果写入输出 JSON 的 verify 块"
                "（qc/flow_check/failed）并在文本输出加 1-2 行摘要；verify.failed=true"
                "（qc 有 error 或 flow-check 得分 <7）时 JSON ok=false、成片保留但"
                "退出码 3（渲染失败仍为 1）；纯开关，--dry-run 下不渲染故跳过验收"
            ),
        ),
    ] = False,
    flow_recipe: Annotated[
        str | None,
        typer.Option(
            "--flow-recipe",
            help=(
                "render --verify 的 flow-check 评分配方（覆盖按 plan style 的自动映射；"
                "可选 high-energy / long-take / warm-story / vlog-quick，未知配方退 2）"
            ),
        ),
    ] = None,
    brief: Annotated[
        bool,
        typer.Option(
            "--brief",
            help="极简输出：文本 1-2 行摘要；配合 --json 只留核心键（纯开关）",
        ),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="输出 JSON（预检报告或成片结果；纯开关）")
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="不输出 stderr 进度/预估（纯开关）")
    ] = False,
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""按计划切段 + 插入转场素材 + 合成成片；--music 可混入 BGM（叠加/替换、音量、淡入淡出）。

    --preflight 渲染前自动跑 lint/repeats/qc_preflight，失败不渲染并退出 3；
    --verify 渲染后自动 qc(--expected-edl cuts.json)+flow-check，失败保留成片并退出 3。
    退出码：0 成功 / 3 预检或验收未通过 / 1 输入或渲染失败。
    示例：cutlens render plan.json -o out.mp4 -w .\ws --preflight --verify --json --brief
    """
    from cutlens.progress import Progress
    from cutlens.render import (
        MusicOptionError,
        build_preflight,
        build_preflight_error,
        dry_run_plan,
        format_dry_run,
        format_preflight_text,
        format_verify_text,
        load_plan,
        normalize_music_duck_db,
        normalize_target_lufs,
        parse_music_volume,
        render_plan,
        run_verify,
    )

    try:
        volume_spec = parse_music_volume(music_volume)
        duck_db_val = normalize_music_duck_db(music_duck_db)
        target_lufs_val = normalize_target_lufs(target_lufs)
    except MusicOptionError as e:
        if as_json:
            _emit_json_error(e.code, e.message, e.hint)
        else:
            typer.secho(
                f"参数错误（{e.code}）：{e.message}", fg=typer.colors.RED, err=True
            )
            if e.hint:
                typer.secho(f"提示：{e.hint}", err=True)
        raise typer.Exit(2) from None
    if flow_recipe is not None:
        from cutlens.recipes import BUILTIN_RECIPES, get_recipe

        try:
            get_recipe(flow_recipe)
        except KeyError:
            message = (
                f"未知配方：{flow_recipe}"
                f"（可选 {' / '.join(sorted(BUILTIN_RECIPES))}）"
            )
            hint = "用 cutlens recipe list 查看全部内置配方"
            if as_json:
                _emit_json_error("FLOW_RECIPE_INVALID", message, hint)
            else:
                typer.secho(
                    f"参数错误（FLOW_RECIPE_INVALID）：{message}",
                    fg=typer.colors.RED,
                    err=True,
                )
                typer.secho(f"提示：{hint}", err=True)
            raise typer.Exit(2) from None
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
    plan: dict[str, Any] | None = None
    preflight_block: dict[str, Any] | None = None
    preflight_failed = False
    render_started = False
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
        dry_kwargs: dict[str, Any] = {
            "transition_duration": transition_duration,
            "out_fps": out_fps,
            "fps_compensate": fps_compensate,
            "music": music_path,
            "snap_beats": snap_beats,
            "snap_motion": snap_motion,
            "music_start": music_start,
            "music_volume": volume_spec,
            "music_replace": music_replace,
            "music_duck": music_duck,
            "music_duck_db": duck_db_val,
            "target_lufs": target_lufs_val,
            "audio_normalize": audio_normalize,
            "plan_path": plan_file,
            "subtitle_files": sub_files,
            "subtitle_cues": sub_cues,
            "subtitle_style": sub_patch,
        }
        if dry_run:
            report = dry_run_plan(ws, plan, out_path, **dry_kwargs)
            if preflight:
                preflight_block = build_preflight(
                    plan, plan_file, report, ws=ws
                )
                report["preflight"] = preflight_block
                if not preflight_block["ok"]:
                    report["ok"] = False
                    existing_errors = {str(e) for e in report.get("errors") or []}
                    for err in preflight_block.get("errors") or []:
                        if str(err) not in existing_errors:
                            report.setdefault("errors", []).append(str(err))
            if report["ok"] and plan is not None:
                snap = _auto_snapshot(ws, plan, plan_file, "render --dry-run")
                if snap is not None:
                    report["plan_snapshot"] = _snapshot_brief(snap)
        else:
            if preflight:
                dry_probe = dry_run_plan(ws, plan, out_path, **dry_kwargs)
                preflight_block = build_preflight(plan, plan_file, dry_probe, ws=ws)
                if not preflight_block["ok"]:
                    preflight_failed = True
            if not preflight_failed:
                render_started = True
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
                    music_volume=volume_spec,
                    music_fade_in=music_fade_in,
                    music_fade_out=music_fade_out,
                    music_start=music_start,
                    music_replace=music_replace,
                    music_duck=music_duck,
                    music_duck_db=duck_db_val,
                    target_lufs=target_lufs_val,
                    audio_normalize=audio_normalize,
                    plan_path=plan_file,
                    progress=progress,
                    subtitle_files=sub_files,
                    subtitle_cues=sub_cues,
                    subtitle_style=sub_patch,
                )
    except typer.Exit:
        raise
    except Exception as e:
        if preflight and not render_started:
            progress.finish("预检未通过")
            _emit_preflight_failure(
                build_preflight_error(str(e)),
                as_json=as_json,
                brief=brief,
                fields=fields,
            )
            raise typer.Exit(3) from e
        progress.finish("渲染中断")
        typer.secho(f"渲染失败：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if preflight_failed:
        progress.finish("预检未通过")
        assert preflight_block is not None
        _emit_preflight_failure(
            preflight_block, as_json=as_json, brief=brief, fields=fields
        )
        raise typer.Exit(3)
    if report is not None:
        if brief:
            if as_json:
                from cutlens.agentout import build_render_dry_brief

                brief_payload = build_render_dry_brief(report)
                if preflight_block is not None:
                    brief_payload["preflight"] = preflight_block
                _emit_json(brief_payload, fields)
            else:
                from cutlens.agentout import format_render_dry_brief_text

                typer.echo(format_render_dry_brief_text(report))
                if preflight_block is not None:
                    typer.echo(format_preflight_text(preflight_block))
            if preflight_block is not None and not preflight_block["ok"]:
                raise typer.Exit(3)
            if not report["ok"]:
                raise typer.Exit(1)
            return
        if as_json:
            _emit_json({"schema_version": 1, **report}, fields)
        else:
            typer.echo(format_dry_run(report))
            if preflight_block is not None:
                typer.echo(format_preflight_text(preflight_block))
            snap_info = report.get("plan_snapshot")
            if isinstance(snap_info, dict):
                typer.echo(
                    f"plan 快照：{snap_info['rev']}（{snap_info['segment_count']} 段；"
                    f"改完用 cutlens plan diff {plan_file} --against last）"
                )
        if preflight_block is not None and not preflight_block["ok"]:
            raise typer.Exit(3)
        if not report["ok"]:
            raise typer.Exit(1)
        return
    if made is None:
        typer.secho("渲染失败：未产出成片", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    snap = (
        _auto_snapshot(ws, plan, plan_file, "render") if plan is not None else None
    )
    verify_block: dict[str, Any] | None = None
    if verify:
        verify_block = run_verify(
            made, ws=ws, plan=plan, recipe_name=flow_recipe
        )
    verify_failed = bool(verify_block and verify_block.get("failed"))
    if as_json:
        from cutlens.video import probe_video

        info = probe_video(made)
        payload = {
            "schema_version": 1,
            "ok": not verify_failed,
            "output": str(made.resolve()),
            "duration": round(info.duration, 3),
            "fps": round(info.fps, 3),
        }
        if preflight_block is not None:
            payload["preflight"] = preflight_block
        if verify_block is not None:
            payload["verify"] = verify_block
        if snap is not None:
            payload["plan_snapshot"] = _snapshot_brief(snap)
        brief_cuts: dict[str, Any] = {}
        cuts_candidate = Path(str(made) + ".cuts.json")
        if cuts_candidate.is_file():
            try:
                cuts_data = json.loads(cuts_candidate.read_text(encoding="utf-8"))
                if isinstance(cuts_data, dict):
                    brief_cuts = cuts_data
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
                m_info = cuts_data.get("music")
                if isinstance(m_info, dict):
                    payload["music"] = m_info
                    payload["volume_mode"] = m_info.get("volume_mode")
                    payload["computed_gain_db"] = m_info.get("computed_gain_db")
                    payload["original_lufs"] = m_info.get("original_lufs")
                    payload["music_lufs"] = m_info.get("music_lufs")
                    payload["music_duck_effective_db"] = m_info.get(
                        "duck_effective_db"
                    )
                a_info = cuts_data.get("audio")
                if isinstance(a_info, dict):
                    payload["audio"] = a_info
                    payload["target_lufs"] = a_info.get("target_lufs")
                    payload["measured_lufs_before"] = a_info.get(
                        "measured_lufs_before"
                    )
                    payload["measured_lufs_after"] = a_info.get(
                        "measured_lufs_after"
                    )
                    payload["true_peak_db"] = a_info.get("true_peak_db")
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
        if brief:
            from cutlens.agentout import build_render_brief

            brief_payload = build_render_brief(payload, brief_cuts)
            if preflight_block is not None:
                brief_payload["preflight"] = preflight_block
            if verify_block is not None:
                brief_payload["verify"] = verify_block
            _emit_json(brief_payload, fields)
        else:
            _emit_json(payload, fields)
        if verify_failed:
            raise typer.Exit(3)
        return
    if brief:
        from cutlens.agentout import format_render_brief_text
        from cutlens.video import probe_video

        try:
            brief_duration = round(probe_video(made).duration, 3)
        except Exception:  # noqa: BLE001 - brief 摘要不能因探针失败拖垮成片回执
            brief_duration = 0.0
        brief_cuts_text: dict[str, Any] = {}
        cuts_brief_path = Path(str(made) + ".cuts.json")
        if cuts_brief_path.is_file():
            try:
                parsed_cuts = json.loads(cuts_brief_path.read_text(encoding="utf-8"))
                if isinstance(parsed_cuts, dict):
                    brief_cuts_text = parsed_cuts
            except (OSError, ValueError):
                brief_cuts_text = {}
        sub_brief = brief_cuts_text.get("subtitles")
        warn_count = (
            len(sub_brief.get("warnings") or [])
            if isinstance(sub_brief, dict)
            else 0
        )
        typer.echo(
            format_render_brief_text(
                ok=not verify_failed,
                output=str(made.resolve()),
                duration=brief_duration,
                segment_count=len((plan or {}).get("segments") or []),
                warnings=warn_count,
            )
        )
        if preflight_block is not None:
            typer.echo(format_preflight_text(preflight_block))
        if verify_block is not None:
            typer.echo(format_verify_text(verify_block))
        if verify_failed:
            raise typer.Exit(3)
        return
    typer.secho(f"成片：{made.resolve()}", fg=typer.colors.GREEN)
    cuts_candidate = Path(str(made) + ".cuts.json")
    cuts_data_nj: dict[str, Any] = {}
    if cuts_candidate.is_file():
        try:
            cuts_data_nj = json.loads(cuts_candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cuts_data_nj = {}
    if music_path is not None:
        m_info = cuts_data_nj.get("music")
        m_dict = m_info if isinstance(m_info, dict) else {}
        if volume_spec == "auto":
            vol_text = "auto"
            if m_dict.get("computed_gain_db") is not None:
                vol_text += f"→{float(m_dict['computed_gain_db']):+.1f}dB"
        else:
            vol_text = f"{float(volume_spec):g}"
        bgm_line = (
            f"BGM：{music_path.name}（{'替换原声' if music_replace else '叠加原声'}，"
            f"音量 {vol_text}，淡入 {music_fade_in:g}s，淡出 {music_fade_out:g}s，"
            f"起点 {music_start:g}s"
        )
        if m_dict.get("duck"):
            bgm_line += f"，duck {float(m_dict.get('duck_db') or 0):g}dB"
            eff = m_dict.get("duck_effective_db")
            if eff is not None:
                bgm_line += f"（实际≈{float(eff):.1f}dB）"
        elif m_dict.get("duck_requested") and m_dict.get("duck_skipped_reason"):
            bgm_line += f"，duck 跳过（{m_dict['duck_skipped_reason']}）"
        typer.echo(bgm_line + "）")
    a_dict = cuts_data_nj.get("audio")
    if isinstance(a_dict, dict) and a_dict.get("target_lufs") is not None:
        tgt_l = float(a_dict["target_lufs"])
        if a_dict.get("skipped_reason"):
            typer.echo(f"响度目标：{tgt_l:g} LUFS 跳过（{a_dict['skipped_reason']}）")
        else:
            b_l = a_dict.get("measured_lufs_before")
            a_l = a_dict.get("measured_lufs_after")
            tp_l = a_dict.get("true_peak_db")
            typer.echo(
                f"响度目标：{tgt_l:g} LUFS（实测 "
                f"{float(b_l):.2f} → {float(a_l):.2f} LUFS"
                + (f"，真峰值 {float(tp_l):.2f} dBTP" if tp_l is not None else "")
                + "）"
            )
    if cuts_data_nj:
        try:
            cuts_data = cuts_data_nj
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
    if snap is not None:
        typer.echo(
            f"plan 快照：{snap['rev']}（{snap['segment_count']} 段；"
            f"改完用 cutlens plan diff {plan_file} --against last）"
        )
    if preflight_block is not None:
        typer.echo(format_preflight_text(preflight_block))
    if verify_block is not None:
        typer.echo(format_verify_text(verify_block))
    if verify_failed:
        raise typer.Exit(3)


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
    fields: FieldsOpt = None,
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
        _emit_json({"schema_version": 1, **result}, fields)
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
    video: Annotated[
        str,
        typer.Argument(
            help=(
                "视频/图片文件路径或已入库 video_id；图片支持 jpg/jpeg/png/webp/bmp，"
                "直接输出 RGBA PNG 抠像（无需 prep）"
            )
        ),
    ],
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
            "--image-out",
            help=(
                "视频：合成输出成片（只保留目标、其余消失/换背景）；"
                "图片：RGBA PNG 抠像输出路径（.png）；不带 -o 只生成/复用缓存"
            ),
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
    fields: FieldsOpt = None,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""任意物体抠蒙版：视频生成缓存 alpha 蒙版视频 + 预览拼图；-o 合成只留目标、其余消失/换背景；图片直接输出 RGBA PNG 抠像。

    例：cutlens matte video.mp4 -w .\ws --target "white flowers on the desk" --json
        cutlens matte video.mp4 -w .\ws --target "水果" -o fruit.mp4
        cutlens matte video.mp4 -w .\ws -t "cat" -t "dog" -x "collar" -o out.mp4
        cutlens matte video.mp4 -w .\ws -t "fruit" --feather 6 --outline 4 --background bg.mp4 --preview-video -o out.mp4
        cutlens matte video.mp4 -w .\ws -t "fruit" --background transparent -o cutout.mov
        cutlens matte photo.jpg -w .\ws -o cutout.png
        cutlens matte photo.jpg -w .\ws -t "person" --exclude "hat" --feather 2 --outline 3 -o cutout.png
    图片输入（jpg/jpeg/png/webp/bmp，无需 prep/视频）：直接输出 RGBA PNG（原图 RGB + alpha），默认存工作区 mattes 缓存，-o/--out/--image-out 写到指定 .png。
    不给 --target 时自动抠画面主体。指定 target 但定位不到会报 TARGET_NOT_FOUND，不会悄悄退回自动主体。
    """
    import shutil

    from cutlens.matte import (
        MatteError,
        generate_matte,
        is_image_ref,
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
        if is_image_ref(video):
            bad_params: list[str] = []
            if start != 0.0 or end is not None:
                bad_params.append("--start/--end")
            if ranges:
                bad_params.append("--ranges")
            if hide:
                bad_params.append("--hide")
            if preview_video:
                bad_params.append("--preview-video")
            if mask_out is not None:
                bad_params.append("--mask-out")
            if transparent or background.strip().lower() != "#000000":
                bad_params.append("--background/--transparent")
            if bad_params:
                raise MatteError(
                    "PARAM_INVALID",
                    f"图片输入不支持视频专用参数：{'、'.join(bad_params)}（图片是静态单帧，没有时间轴/成片合成）",
                    hint=(
                        "图片输入直接输出 RGBA 透明底 PNG：cutlens matte photo.jpg -w ws -o cutout.png；"
                        "支持 --target/--exclude/--feather/--outline/--json"
                    ),
                )
            if out is not None:
                if out.exists() and out.is_dir():
                    raise MatteError(
                        "OUTPUT_INVALID",
                        f"图片抠像输出需要 .png 文件路径，不是目录：{out}",
                        hint="例如 -o cutout.png",
                    )
                if out.suffix.lower() != ".png":
                    raise MatteError(
                        "OUTPUT_INVALID",
                        f"图片抠像输出只支持 .png（当前 {out.suffix or '(无后缀)'}）；"
                        ".jpg 等格式没有透明通道",
                        hint="把 -o/--image-out 改成 .png 路径，例如 -o cutout.png",
                    )
            result = generate_matte(
                ws,
                ref=video,
                targets=spec["targets"],
                exclude=spec["exclude"],
                model=model,
                device=device,
                force=force,
                status=lambda msg: progress.update(msg),
                feather=spec["feather"],
                outline=spec["outline"],
                image_out=out,
            )
            progress.finish(
                f"图片抠像{'缓存命中' if result['cached'] else '生成完成'}："
                f"matte_id={result['matte_id']}（{result['width']}x{result['height']}）"
            )
        else:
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
        _emit_json({"schema_version": 1, **result}, fields)
        return
    if result.get("source_kind") == "image":
        typer.secho(
            f"图片抠像：{'缓存命中' if result['cached'] else '已生成'}  matte_id={result['matte_id']}",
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
            f"{result['width']}x{result['height']} · "
            f"模型 {result['model']}（{result['provider']}）"
        )
        cov = result.get("coverage") or {}
        typer.echo(
            f"  覆盖：{cov.get('mean', 0) * 100:.1f}% · 候选匹配 {result.get('match_count', 0)} · "
            f"需复核 {'是' if result.get('needs_review') else '否'}"
        )
        for w in result.get("warnings") or []:
            typer.secho(
                f"  警告[{w.get('code')}]：{w.get('message')}",
                fg=typer.colors.YELLOW,
                err=True,
            )
        typer.secho(f"  抠像 PNG：{result['image_out']}", fg=typer.colors.GREEN)
        typer.echo(f"  蒙版：{result['mask_path']}")
        typer.echo(f"  预览：{result['preview_path']}")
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
def repeats(
    video: Annotated[
        str | None,
        typer.Argument(
            help="视频路径或 video_id（需已 analyze/prep）；与 --plan 二选一"
        ),
    ] = None,
    plan: Annotated[
        Path | None,
        typer.Option(
            "--plan",
            help="剪辑计划 JSON（按段顺序拼成片时间轴检测跨段重复画面 + 同源区间重用；与 VIDEO 二选一）",
        ),
    ] = None,
    min_frames: Annotated[
        int | None,
        typer.Option(
            "--min-frames",
            help=(
                "连续命中帧段至少多少帧才算一段重复候选（默认 2：排除单帧巧合；"
                "可设 1 查看含单帧的全部命中段）"
            ),
        ),
    ] = None,
    window: Annotated[
        int | None,
        typer.Option(
            "--window",
            help="已弃用兼容别名，等价 --min-frames（默认同为 2）",
        ),
    ] = None,
    frame_threshold: Annotated[
        float,
        typer.Option(
            "--frame-threshold",
            help=(
                "逐帧命中线（连续命中段内每帧余弦 ≥ 它才算命中；低于它即断裂、不合并；"
                "默认 0.95）"
            ),
        ),
    ] = 0.95,
    threshold: Annotated[
        float,
        typer.Option(
            "--threshold",
            help="命中段均值置信阈值（run 平均余弦 ≥ 它才列为候选；默认 0.985）",
        ),
    ] = 0.985,
    min_gap: Annotated[
        float,
        typer.Option(
            "--min-gap",
            help="两重复帧对起始的最小时间间隔秒（默认 1.0；非均匀时间轴逐帧对过滤）",
        ),
    ] = 1.0,
    max_candidates: Annotated[
        int,
        typer.Option(
            "--max-candidates",
            help=(
                "最多返回候选数（默认 10；--only-cross-segment 时同段候选只计数"
                "不占名额）"
            ),
        ),
    ] = 10,
    sheet: Annotated[
        bool,
        typer.Option(
            "--sheet",
            help="为高置信候选生成紧凑联系表（≤5 候选；无候选不写图；纯开关）",
        ),
    ] = False,
    only_cross_segment: Annotated[
        bool,
        typer.Option(
            "--only-cross-segment",
            help=(
                "仅 --plan 有效：只报告跨段候选（cross_segment=true），过滤同段"
                "（within_segment=true）候选；source_overlaps 仍单独报告；纯开关不带值"
            ),
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help=(
                "输出单行 JSON（schema_version/ok/mode/params/candidates/"
                "source_overlaps/stats/sheet_path/hint；候选含 "
                "within_segment/cross_segment/left_segment/right_segment"
                "（单视频为 false/null）；纯开关）"
            ),
        ),
    ] = False,
    fields: FieldsOpt = None,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="不输出 stderr 进度（纯开关）")
    ] = False,
    workspace: WorkspaceOpt = Path("cutlens-ws"),
) -> None:
    r"""本地全量逐帧帧对帧重复扫描：无固定 window 门槛，计算评分筛候选交大模型/人判断。

    全量逐帧对比：每一帧与全片每个合法帧对逐帧独立算余弦（按 lag×位置分块仅为
    向量化省内存，不抽样、不设固定滑窗/窗口门槛）；逐帧 ≥--frame-threshold 为命中，
    连续命中的任意长度帧段汇总成 run，低于阈值的帧即断裂、不合并；--min-frames
    （默认 2，可设 1）只定义成段至少几帧，默认排除单帧巧合；frames≥--min-frames
    且 mean_similarity≥--threshold 才列为候选，按 evidence_score
    （Σ(max(0,(sim-frame_threshold)/(1-frame-threshold)))）、帧数、均值排序，聚类
    去重后按 --max-candidates 截断；--window 是 --min-frames 的已弃用兼容别名。
    非均匀时间轴逐帧对按 min-gap 过滤；0 模型调用、不自动删。候选带 evidence_score、
    hit_frames/hit_ratio/all_hit、coverage、min/mean similarity、exact/near/static/
    needs_llm_review。最终由大模型或人判断是否故意重复。
    --plan 按段顺序在成片时间轴对比，并另查同源区间重用；plan 候选另带
    left_segment/right_segment/within_segment/cross_segment（按左右帧位置映射计划
    段号，标同段 vs 跨段）；单视频候选的 within_segment/cross_segment 恒为 false、
    段号为 null。--only-cross-segment（仅 --plan、纯开关）只报告 cross_segment=true
    的候选（同段候选不占 --max-candidates 名额；source_overlaps 仍单独报告）；
    stats 含 total_candidates/cross_segment_candidates/same_segment_candidates，
    配合 --json --fields 可只投影所需字段与计数。
    示例：cutlens repeats 我的视频.mp4 -w .\ws --json
    示例：cutlens repeats --plan plan.json -w .\ws --sheet
    示例：cutlens repeats --plan plan.json -w .\ws --only-cross-segment --json --fields candidates.index,candidates.cross_segment,stats.cross_segment_candidates
    """
    from cutlens.repeats import (
        DEFAULT_MIN_FRAMES,
        RepeatArgsError,
        RepeatError,
        RepeatParams,
        format_repeats_text,
        scan_plan,
        scan_single,
    )

    def _fail(code: str, message: str, hint: str, exit_code: int) -> None:
        if as_json:
            _emit_json_error(code, message, hint)
        else:
            typer.secho(f"repeats 失败：{message}", fg=typer.colors.RED, err=True)
            if hint:
                typer.secho(f"提示：{hint}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(exit_code)

    usage_hint = (
        "单视频：cutlens repeats <VIDEO> -w <ws>；"
        "按计划：cutlens repeats --plan plan.json -w <ws>（二选一）"
    )
    if plan is not None and video is not None:
        _fail(
            "REPEATS_ARGS",
            "VIDEO 与 --plan 只能二选一：给了 VIDEO 就不要再给 --plan",
            usage_hint,
            2,
        )
    if only_cross_segment and plan is None:
        _fail(
            "REPEATS_ARGS",
            "--only-cross-segment 仅用于 --plan 模式：单视频没有计划段，无法判断跨段/同段",
            "按计划扫描：cutlens repeats --plan plan.json --only-cross-segment -w <ws>",
            2,
        )
    if plan is None and (video is None or not str(video).strip()):
        _fail(
            "REPEATS_ARGS",
            "缺少 VIDEO 或 --plan：需要指定单视频，或用 --plan 按剪辑计划扫成片时间轴",
            usage_hint,
            2,
        )
    if min_frames is not None and window is not None:
        _fail(
            "REPEATS_ARGS",
            "--min-frames 与 --window 只能给一个（--window 是 --min-frames 的兼容别名）",
            "直接用 --min-frames N（默认 2；设 1 可看单帧命中）",
            2,
        )
    resolved_min_frames = (
        window
        if window is not None
        else min_frames if min_frames is not None else DEFAULT_MIN_FRAMES
    )
    try:
        params = RepeatParams(
            min_frames=resolved_min_frames,
            frame_threshold=frame_threshold,
            threshold=threshold,
            min_gap=min_gap,
            max_candidates=max_candidates,
        )
    except RepeatArgsError as e:
        _fail(e.code, e.message, e.hint, 2)
    try:
        ws = _open_ws(workspace)
        if plan is not None:
            payload = scan_plan(
                ws,
                plan,
                params,
                sheet=sheet,
                only_cross_segment=only_cross_segment,
            )
        else:
            assert video is not None
            payload = scan_single(ws, str(video), params, sheet=sheet)
    except RepeatError as e:
        _fail(e.code, e.message, e.hint, 2 if e.code == "REPEATS_ARGS" else 1)
    except Exception as e:  # noqa: BLE001 - CLI 统一转结构化错误
        _fail(
            "REPEATS_FAILED",
            f"重复扫描失败：{e}",
            "检查工作区、视频索引与计划文件；先 cutlens analyze/prep 把视频入库",
            1,
        )
    if as_json:
        _emit_json(payload, fields)
        return
    typer.echo(format_repeats_text(payload))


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
    fields: FieldsOpt = None,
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
        _emit_json({"schema_version": 1, **res}, fields)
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
    fields: FieldsOpt = None,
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
        _emit_json(payload, fields)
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
def explain(
    topic: Annotated[
        str | None,
        typer.Argument(
            help="主题名（如 plan/fade/transitions/mask_focus/planar_replace/music/qc/"
            "subtitles/matte/repeats/plan_diff/fields；省略或 --list 列出全部）"
        ),
    ] = None,
    list_topics: Annotated[
        bool,
        typer.Option("--list", help="列出全部主题与一行说明（纯开关）"),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help='输出 JSON：{"ok":true,"topic":...,"text":...} 或 {"ok":true,"topics":[{name,summary}]}（纯开关）',
        ),
    ] = False,
) -> None:
    r"""紧凑参数参考：按主题查真实参数名/默认值/示例，省去读大段 help 的 token。

    示例：cutlens explain --list
    示例：cutlens explain plan
    示例：cutlens explain --list --json
    示例：cutlens explain qc --json
    """
    from cutlens.explain import format_topic_list, get_topic, topic_details, topic_names

    if list_topics or topic is None:
        if as_json:
            _emit_json({"ok": True, "topics": topic_details()})
        else:
            typer.echo(format_topic_list())
        return
    detail = get_topic(topic)
    if detail is None:
        names = "、".join(topic_names())
        message = f"未知主题：{topic}"
        hint = f"可用主题：{names}；或运行 cutlens explain --list"
        if as_json:
            _emit_json_error("EXPLAIN_UNKNOWN_TOPIC", message, hint)
        else:
            typer.secho(f"{message}（{hint}）", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    if as_json:
        _emit_json({"ok": True, "topic": detail["topic"], "text": detail["text"]})
    else:
        typer.echo(detail["text"])


result_app = typer.Typer(
    add_completion=False,
    help="选择性读取超预算落盘的完整输出（默认只给安全摘要，避免二次全量倾倒）。",
)
app.add_typer(result_app, name="result")


def _result_fail(
    as_json: bool, code: str, message: str, hint: str, exit_code: int
) -> None:
    if as_json:
        _emit_json_error(code, message, hint)
    else:
        typer.secho(f"result 失败[{code}]：{message}", fg=typer.colors.RED, err=True)
        if hint:
            typer.secho(f"提示：{hint}", fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(exit_code)


@result_app.command("show")
def result_show_cmd(
    ctx: typer.Context,
    path: Annotated[str, typer.Argument(help="已落盘输出文件路径（JSON 或文本）")],
    fields: Annotated[
        str | None,
        typer.Option(
            "--fields",
            help="仅 JSON：只输出所列字段（逗号分隔，支持点路径；复用 agentout 投影）",
        ),
    ] = None,
    json_path: Annotated[
        str | None,
        typer.Option(
            "--path",
            help="仅 JSON：取嵌套子树（点路径，如 segments 或 segments.0.start_t）",
        ),
    ] = None,
    limit: Annotated[
        str | None,
        typer.Option("--limit", help="JSON 数组切片长度 / 文本 --grep 命中上限（默认 20）"),
    ] = None,
    offset: Annotated[
        str | None,
        typer.Option("--offset", help="JSON 数组 / 文本 --grep 起始偏移（默认 0）"),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="输出单行 JSON（默认只给摘要；纯开关）"),
    ] = False,
    head: Annotated[
        str | None, typer.Option("--head", help="仅文本：前 N 行")
    ] = None,
    tail: Annotated[
        str | None, typer.Option("--tail", help="仅文本：后 N 行")
    ] = None,
    lines: Annotated[
        str | None, typer.Option("--lines", help="仅文本：行范围 A-B（1 起始）")
    ] = None,
    grep: Annotated[
        str | None,
        typer.Option("--grep", help="仅文本：按子串匹配行（命中数默认 20，可配合 --limit/--offset）"),
    ] = None,
    brief: Annotated[
        bool,
        typer.Option(
            "--brief",
            help=(
                "仅 JSON：对选中值输出紧凑摘要（对象数组→每项标量字段截断+计数+item_keys；"
                "对象→标量字段+嵌套集合长度/路径），受输出预算约束（纯开关）"
            ),
        ),
    ] = False,
) -> None:
    r"""选择性读取落盘输出：默认只显示结构/开头摘要，再用 --fields/--path/--limit 或 head/tail/lines/grep 取片段。

    示例：cutlens result show "<file>" --json
    示例：cutlens result show "<file>" --fields video_id,segments.start_t --json
    示例：cutlens result show "<file>" --path segments --limit 5 --offset 0 --json
    示例：cutlens result show "<file>" --path results --brief --json
    示例：cutlens result show "<file>.txt" --head 40
    示例：cutlens result show "<file>.txt" --grep "候选" --limit 20
    """
    try:
        rendered = _output_budget.result_show(
            path=path,
            fields=fields,
            json_path=json_path,
            limit=limit,
            offset=offset,
            as_json=as_json,
            head=head,
            tail=tail,
            lines=lines,
            grep=grep,
            brief=brief,
            max_chars=_brief_output_target(ctx),
        )
    except _output_budget.ResultError as exc:
        _result_fail(as_json, exc.code, exc.message, exc.hint, exc.exit_code)
    typer.echo(rendered)


@result_app.command("list")
def result_list_cmd(
    workspace: Annotated[
        Path | None,
        typer.Option(
            "--workspace", "-w", help="工作区目录（列出 <ws>/outputs 与 <ws>/.cutlens/outputs）"
        ),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="输出单行 JSON（时间/命令/大小/路径；纯开关）")
    ] = False,
) -> None:
    """列出已落盘输出：默认当前缓存目录；给 -w 列工作区 outputs；CUTLENS_OUTPUT_DIR 优先。"""
    try:
        rendered = _output_budget.result_list(
            workspace=str(workspace) if workspace is not None else None,
            as_json=as_json,
        )
    except _output_budget.ResultError as exc:
        _result_fail(as_json, exc.code, exc.message, exc.hint, exc.exit_code)
    typer.echo(rendered)


fx_app = typer.Typer(
    add_completion=False,
    help=(
        "自定义特效起步：fx list 列出 fxpresets 预设与 fxkit 工具；"
        "fx new 生成可直接挂进计划 effects 的 custom 插件文件。"
    ),
)
app.add_typer(fx_app, name="fx")

_FX_PLAN_TEMPLATE = {
    "type": "custom",
    "start_t": 0,
    "end_t": 1.5,
}
_FX_RESERVED_GLOBALS = frozenset({"fxkit", "fxpresets", "np", "PRESET", "DEFAULTS"})


def _fx_fail(as_json: bool, code: str, message: str, hint: str = "", exit_code: int = 2) -> None:
    if as_json:
        _emit_json_error(code, message, hint)
    else:
        typer.secho(f"fx 失败[{code}]：{message}", fg=typer.colors.RED, err=True)
        if hint:
            typer.secho(f"提示：{hint}", fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(exit_code)


def _fx_catalog() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    from cutlens import fxkit, fxpresets

    presets = [
        {
            "name": name,
            "summary": spec["summary"],
            "params": {
                key: {"default": meta["default"], "doc": meta["doc"]}
                for key, meta in spec["params"].items()
            },
        }
        for name, spec in fxpresets.PRESETS.items()
    ]
    helpers = [{"name": name, "doc": doc} for name, doc in fxkit.HELP.items()]
    return presets, helpers


def _fx_fmt_default(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _fx_format_list_text(
    presets: list[dict[str, Any]], helpers: list[dict[str, str]]
) -> str:
    lines = [
        (
            f"特效预设 {len(presets)} 个（计划写 "
            '{"type":"custom","params":{"preset":"<名称>",...}}，其余键进 ctx["params"]）：'
        )
    ]
    for item in presets:
        lines.append(f"- {item['name']}：{item['summary']}")
        bits = [
            f"{key}={_fx_fmt_default(meta['default'])}（{meta['doc']}）"
            for key, meta in item["params"].items()
        ]
        lines.append("  参数：" + "；".join(bits))
    lines.append(
        f"fxkit 工具 {len(helpers)} 个（自写插件 from cutlens import fxkit；详见 cutlens fx list --json）："
    )
    for h in helpers:
        lines.append(f"- {h['name']}：{h['doc']}")
    lines.append(
        "起步：cutlens fx list --json → cutlens fx new myfx.py [--preset ripple] → "
        "把输出片段写进计划 effects → cutlens preview plan.json --segment 1 --frames 48,300 --json"
    )
    return "\n".join(lines)


@fx_app.command("list")
def fx_list(
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出单行 JSON（schema_version/ok/presets/helpers；纯开关）",
        ),
    ] = False,
    fields: FieldsOpt = None,
) -> None:
    """列出特效预设（名称/说明/参数默认值与说明）和 fxkit 工具（名称/说明）。

    示例：cutlens fx list
    示例：cutlens fx list --json --fields presets.name,presets.summary,helpers.name
    """
    presets, helpers = _fx_catalog()
    if as_json:
        _emit_json(
            {
                "schema_version": 1,
                "ok": True,
                "presets": presets,
                "helpers": helpers,
            },
            fields,
        )
        return
    typer.echo(_fx_format_list_text(presets, helpers))


def _fx_plan_snippet(module_name: str, callable_name: str) -> dict[str, Any]:
    return {
        **_FX_PLAN_TEMPLATE,
        "params": {"module": module_name, "callable": callable_name},
    }


def _fx_preset_plugin_source(
    preset_name: str, callable_name: str, module_name: str
) -> str:
    from cutlens.fxpresets import PRESETS

    spec = PRESETS[preset_name]
    defaults = "\n".join(
        f"    {key!r}: {meta['default']!r},"
        for key, meta in spec["params"].items()
    )
    plan_line = json.dumps(
        _fx_plan_snippet(module_name, callable_name),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        f'"""自定义段内特效（cutlens fx new 生成）：封装预设 {preset_name}。\n\n'
        f"说明：{spec['summary']}\n"
        "用法：计划 effects 写\n"
        f"  {plan_line}\n"
        "DEFAULTS 是预设参数默认值（可直接改）；计划 params 里的同名键会覆盖它们。\n"
        "契约：fn(frame, t, u, ctx) -> uint8 RGB (H, W, 3) 同尺寸帧。\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        "import cutlens.fxkit as fxkit  # noqa: F401 - 自写效果时可复用 fxkit 工具\n"
        "import cutlens.fxpresets as fxpresets\n\n"
        f"PRESET = {preset_name!r}\n\n"
        "DEFAULTS = {\n"
        f"{defaults}\n"
        "}\n\n\n"
        f"def {callable_name}(frame, t, u, ctx):\n"
        f'    """{preset_name} 预设封装：合并 DEFAULTS 与计划 params 后调用 fxpresets.{preset_name}。"""\n'
        "    ctx = dict(ctx or {})\n"
        "    params = dict(DEFAULTS)\n"
        '    params.update(ctx.get("params") or {})\n'
        '    ctx["params"] = params\n'
        f"    out = fxpresets.{preset_name}(frame, t, u, ctx)\n"
        "    # 想叠加自写效果时可用 fxkit（shift/scale/vignette_mask/blend_screen…），例如：\n"
        '    # return fxkit.shift(out, dx=2.0 * fxkit.envelope(t, float(ctx.get("duration") or 0.0)))\n'
        "    return out\n"
    )


def _fx_skeleton_plugin_source(callable_name: str, module_name: str) -> str:
    plan_line = json.dumps(
        _fx_plan_snippet(module_name, callable_name),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        '"""自定义段内特效骨架（cutlens fx new 生成）。\n\n'
        "契约：fn(frame, t, u, ctx) -> uint8 RGB (H, W, 3) 同尺寸帧。\n"
        'ctx["params"] 是计划 params；ctx["duration"] 是效果时长（秒）；t 为效果内秒数。\n'
        "用法：计划 effects 写\n"
        f"  {plan_line}\n"
        "可用工具（from cutlens import fxkit）：easing/smoothstep/envelope、coords、\n"
        "sample_bilinear/remap/warp、shift/translate/scale、radial_weight/vignette_mask/\n"
        "linear_gradient、parse_color/blend_add/blend_screen、noise/to_uint8。\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        "import numpy as np\n\n"
        "import cutlens.fxkit as fxkit\n\n\n"
        f"def {callable_name}(frame, t, u, ctx):\n"
        '    """示例：包络驱动的横向平移 + 轻微暗角；改函数体实现自己的效果。"""\n'
        "    ctx = dict(ctx or {})\n"
        '    p = ctx.get("params") or {}\n'
        '    duration = float(ctx.get("duration") or 0.0)\n'
        '    shift_px = float(p.get("shift_px", 12.0))\n'
        '    strength = float(p.get("strength", 0.6))\n'
        "    env = fxkit.envelope(t, duration)\n"
        "    out = fxkit.shift(frame, dx=shift_px * strength * env, dy=0.0)\n"
        "    if strength > 0.0 and env > 0.0:\n"
        "        h, w = out.shape[:2]\n"
        "        mask = fxkit.vignette_mask(w, h, radius=0.6, softness=0.5)\n"
        "        k = (mask * 0.25 * strength * env)[..., None]\n"
        "        out = fxkit.to_uint8(out.astype(np.float32) * (1.0 - k))\n"
        "    return out\n"
    )


@fx_app.command("new")
def fx_new(
    output: Annotated[Path, typer.Argument(help="要生成的 custom 插件 .py 路径")],
    preset: Annotated[
        str | None,
        typer.Option(
            "--preset",
            help="基于 fxpresets 预设生成封装（如 ripple；省略则生成 fxkit 骨架）",
        ),
    ] = None,
    callable_name: Annotated[
        str,
        typer.Option("--callable", help="生成的段内回调函数名（默认 apply）"),
    ] = "apply",
    force: Annotated[
        bool, typer.Option("--force", help="覆盖已存在的文件（纯开关）")
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出单行 JSON（path/module/callable/preset/plan/snippet；纯开关）",
        ),
    ] = False,
) -> None:
    """生成 custom 插件起步文件（import cutlens.fxkit；--preset 封装 fxpresets 预设）。

    生成文本包含可粘贴进计划的 effects 片段；已有文件需 --force 才覆盖；
    未知预设/文件已存在等错误输出结构化 code（JSON 模式）并以退出码 2 结束。
    示例：cutlens fx new myfx.py
    示例：cutlens fx new ripple_fx.py --preset ripple --callable apply --json
    示例：cutlens fx new myfx.py --force
    """
    from cutlens import fxpresets

    preset_name: str | None = None
    if preset is not None:
        key = str(preset).strip().lower().replace("-", "_")
        if key not in fxpresets.PRESETS:
            _fx_fail(
                as_json,
                "FX_PRESET_UNKNOWN",
                f"未知特效预设 {preset!r}（可选 {'/'.join(fxpresets.PRESETS)}）",
                "用 cutlens fx list 查看预设名与参数",
                2,
            )
        preset_name = key
    fn_name = str(callable_name).strip()
    if (
        not fn_name
        or not fn_name.isidentifier()
        or keyword.iskeyword(fn_name)
        or fn_name.startswith("_")
        or fn_name in _FX_RESERVED_GLOBALS
    ):
        _fx_fail(
            as_json,
            "FX_BAD_CALLABLE",
            f"--callable 不是合法函数名：{callable_name!r}",
            "用字母/数字/下划线且不以数字或下划线开头，例如 --callable apply",
            2,
        )
    out_path = Path(output).expanduser()
    if out_path.exists() and out_path.is_dir():
        _fx_fail(
            as_json,
            "FX_OUTPUT_INVALID",
            f"输出路径是一个目录：{out_path}",
            "给一个 .py 文件名，例如 cutlens fx new myfx.py",
            2,
        )
    if out_path.suffix == "":
        out_path = out_path.with_name(out_path.name + ".py")
    elif out_path.suffix.lower() != ".py":
        _fx_fail(
            as_json,
            "FX_OUTPUT_INVALID",
            f"插件输出必须是 .py 文件：{output}",
            "例如 cutlens fx new myfx.py",
            2,
        )
    if out_path.exists() and out_path.is_dir():
        _fx_fail(
            as_json,
            "FX_OUTPUT_INVALID",
            f"输出路径是一个目录：{out_path}",
            "给一个 .py 文件名，例如 cutlens fx new myfx.py",
            2,
        )
    if out_path.exists() and not force:
        _fx_fail(
            as_json,
            "FX_FILE_EXISTS",
            f"文件已存在：{out_path}（未覆盖）",
            "加 --force 覆盖，或换一个输出路径",
            2,
        )
    module_name = out_path.name
    source = (
        _fx_preset_plugin_source(preset_name, fn_name, module_name)
        if preset_name is not None
        else _fx_skeleton_plugin_source(fn_name, module_name)
    )
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(source, encoding="utf-8")
        resolved = out_path.resolve()
    except OSError as e:
        _fx_fail(
            as_json,
            "FX_WRITE_FAILED",
            f"写入插件失败：{out_path}（{type(e).__name__}: {e}）",
            "检查输出目录是否存在且可写",
            1,
        )
    plan = _fx_plan_snippet(module_name, fn_name)
    snippet = json.dumps(plan, ensure_ascii=False, separators=(",", ":"))
    if as_json:
        _emit_json(
            {
                "schema_version": 1,
                "ok": True,
                "path": str(resolved),
                "output": str(resolved),
                "module": module_name,
                "callable": fn_name,
                "preset": preset_name,
                "plan": plan,
                "snippet": snippet,
                "plan_snippet": snippet,
            }
        )
        return
    typer.echo(f"已生成自定义特效插件：{resolved}")
    typer.echo("计划里这样用（module 相对计划目录；计划在别处时改成相对路径）：")
    typer.echo(snippet)
    if preset_name is not None:
        typer.echo(
            f"基于预设 {preset_name}：DEFAULTS 可调默认参数，计划 params 同名键会覆盖；"
            "参数说明见 cutlens fx list"
        )
    else:
        typer.echo("示例骨架用 fxkit 的 envelope + shift + vignette_mask；按需改函数体。")
    typer.echo("预览效果：cutlens preview plan.json --segment 1 --frames 48,300 --json")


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
