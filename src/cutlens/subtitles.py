"""视频字幕（烧录）：SRT / plan 内联 cues → 成片时间轴字幕层 → 叠加进成片。

设计：
- 字幕时间轴按**成片时间轴**（切段 + 转场 + 黑尾之后），单位秒；cue 结束时间超出成片时长会截断并告警。
- 支持 SRT 文件（UTF-8/UTF-16/GB18030）与 plan 内联 cues（{start,end,text}）。
- 样式归一化 + 基于 PIL 的逐条字幕层（PNG RGBA）：中文字体、自动换行、描边/阴影/背景条/位置/边距。
  普通成片在最终成片后叠加；透明/matte 单段直出在编码前叠加，两者共用同一套排版与样式，alpha 不丢失。
- 错误用 SubtitleError（稳定 code + hint）；dry-run / lint 复用同一份解析与排版检查。
"""

from __future__ import annotations

import html
import math
import re
import shutil
import struct
import subprocess
from bisect import bisect_right
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageColor, ImageDraw, ImageFont

from cutlens.video import require_ffmpeg

SUBTITLE_SCHEMA_VERSION = 1
MAX_CUES = 5000
MAX_CUE_CHARS = 2000
SRT_SUFFIX = ".srt"

STYLE_DEFAULTS: dict[str, Any] = {
    "font": None,
    "size": None,
    "color": "#ffffff",
    "outline_color": "#000000",
    "outline": None,
    "shadow": 0.0,
    "shadow_color": "#000000",
    "shadow_opacity": 0.6,
    "position": "bottom",
    "margin_v": None,
    "margin_h": None,
    "line_height": 1.25,
    "box": False,
    "box_color": "#000000",
    "box_opacity": 0.55,
    "bold": False,
}
STYLE_KEYS = frozenset(STYLE_DEFAULTS)
_POSITIONS = {
    "bottom": "bottom",
    "bottom_center": "bottom",
    "底": "bottom",
    "底部": "bottom",
    "top": "top",
    "top_center": "top",
    "顶": "top",
    "顶部": "top",
    "center": "center",
    "middle": "center",
    "mid": "center",
    "中": "center",
    "居中": "center",
}

# 常见字体族 → (常规, 粗体) 文件候选；用户也可直接传字体文件路径
_FONT_FAMILY_FILES: dict[str, tuple[str, str]] = {
    "microsoft yahei": ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
    "微软雅黑": ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
    "msyh": ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
    "microsoft yahei ui": ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
    "simhei": ("C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simhei.ttf"),
    "黑体": ("C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simhei.ttf"),
    "simsun": ("C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/simsun.ttc"),
    "宋体": ("C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/simsun.ttc"),
    "dengxian": ("C:/Windows/Fonts/Deng.ttf", "C:/Windows/Fonts/Dengb.ttf"),
    "等线": ("C:/Windows/Fonts/Deng.ttf", "C:/Windows/Fonts/Dengb.ttf"),
    "arial": ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    "pingfang sc": (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ),
    "pingfang": (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ),
    "noto sans cjk sc": (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ),
    "noto sans cjk": (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ),
    "dejavu sans": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
}
_GENERIC_FONT_FILES: tuple[tuple[str, str], ...] = (
    ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
    ("C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simhei.ttf"),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/PingFang.ttc"),
    ("/Library/Fonts/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf"),
)

_TIME_LINE_RE = re.compile(
    r"^\s*(\d{1,3}):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*"
    r"(\d{1,3}):(\d{1,2}):(\d{1,2})[,.](\d{1,3})"
)


class SubtitleError(ValueError):
    """带稳定错误码的字幕错误。"""

    def __init__(self, code: str, message: str, *, hint: str = ""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict[str, str]:
        out = {"code": self.code, "message": self.message}
        if self.hint:
            out["hint"] = self.hint
        return out


# ---------------------------------------------------------------------------
# 样式 / cue 归一化
# ---------------------------------------------------------------------------


def _norm_color(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 必须是颜色名或 #RRGGBB")
    try:
        rgb = ImageColor.getrgb(value.strip())
    except ValueError as e:
        raise ValueError(f"{field} 不是合法颜色：{value}") from e
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _norm_number(
    value: Any,
    field: str,
    *,
    minv: float | None = None,
    maxv: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} 必须是数字")  # noqa: TRY004
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field} 必须是有限数字")
    if minv is not None and num < minv:
        raise ValueError(f"{field} 不能小于 {minv:g}")
    if maxv is not None and num > maxv:
        raise ValueError(f"{field} 不能大于 {maxv:g}")
    return num


def _norm_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} 必须是 true/false")  # noqa: TRY004
    return value


def normalize_style(value: Any, *, base: dict[str, Any] | None = None) -> dict[str, Any]:
    """归一化字幕样式；base 非空时基于 base 覆盖（用于 CLI 样式补丁叠加）。"""
    out: dict[str, Any] = dict(STYLE_DEFAULTS if base is None else base)
    if value is None:
        return out
    if not isinstance(value, dict):
        raise ValueError("subtitles.style 必须是对象")  # noqa: TRY004
    if "stroke" in value:
        if "outline" in value:
            raise ValueError("subtitles.style 同时给了 stroke 和 outline，只保留一个即可")
        value = {("outline" if k == "stroke" else k): v for k, v in value.items()}
    unknown = set(value) - STYLE_KEYS
    if unknown:
        raise ValueError(
            "subtitles.style 不支持的字段："
            + "、".join(sorted(str(k) for k in unknown))
            + "（支持 " + "/".join(sorted(STYLE_KEYS)) + "/stroke（outline 别名））"
        )
    for key, raw in value.items():
        if key == "font":
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("style.font 必须是非空字符串（字体名或字体文件路径）")
            out["font"] = raw.strip()
        elif key == "size":
            out["size"] = _norm_number(raw, "style.size", minv=4, maxv=500)
        elif key in ("color", "outline_color", "shadow_color", "box_color"):
            out[key] = _norm_color(raw, f"style.{key}")
        elif key == "outline":
            out["outline"] = _norm_number(raw, "style.outline", minv=0, maxv=100)
        elif key == "shadow":
            out["shadow"] = _norm_number(raw, "style.shadow", minv=0, maxv=100)
        elif key in ("shadow_opacity", "box_opacity"):
            out[key] = _norm_number(raw, f"style.{key}", minv=0, maxv=1)
        elif key in ("margin_v", "margin_h"):
            out[key] = _norm_number(raw, f"style.{key}", minv=0, maxv=2000)
        elif key == "line_height":
            out["line_height"] = _norm_number(raw, "style.line_height", minv=0.8, maxv=3.0)
        elif key == "position":
            if not isinstance(raw, str):
                raise ValueError("style.position 必须是 bottom/top/center")
            pos = _POSITIONS.get(raw.strip().lower())
            if pos is None:
                raise ValueError(
                    f"style.position 只支持 bottom/top/center，收到：{raw}"
                )
            out["position"] = pos
        elif key in ("box", "bold"):
            out[key] = _norm_bool(raw, f"style.{key}")
    return out


def _norm_cue(raw: Any, *, where: str, allow_empty: bool = False) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} 必须是对象 {{start,end,text}}")  # noqa: TRY004
    unknown = set(raw) - {"start", "end", "start_t", "end_t", "text"}
    if unknown:
        raise ValueError(
            f"{where} 不支持的字段："
            + "、".join(sorted(str(k) for k in unknown))
            + "（支持 start/end/text，start_t/end_t 亦可）"
        )
    raw_start = raw.get("start", raw.get("start_t"))
    raw_end = raw.get("end", raw.get("end_t"))
    if raw_start is None or raw_end is None:
        raise ValueError(f"{where} 缺少 start/end")
    start = _norm_number(raw_start, f"{where}.start", minv=0)
    end = _norm_number(raw_end, f"{where}.end", minv=0)
    if end <= start:
        raise ValueError(f"{where} 的 end 必须大于 start")
    text_raw = raw.get("text")
    if not isinstance(text_raw, str):
        raise ValueError(f"{where}.text 必须是字符串")  # noqa: TRY004
    text = _clean_cue_text(text_raw)
    if not text:
        if allow_empty:
            return None
        raise ValueError(f"{where}.text 不能为空")
    if len(text) > MAX_CUE_CHARS:
        raise ValueError(f"{where}.text 过长（上限 {MAX_CUE_CHARS} 字）")
    return {"start": round(start, 3), "end": round(end, 3), "text": text}


def _clean_cue_text(raw: str) -> str:
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"(?i)<br\s*/?>", "\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"\{\\[^}]*\}", "", s)
    lines = [ln.rstrip() for ln in s.split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# SRT 解析 / 文件读取 / 配置加载
# ---------------------------------------------------------------------------


def _hms_to_sec(h: str, m: str, sec: str, ms: str) -> float:
    frac = int(ms.ljust(3, "0")[:3]) / 1000.0
    return int(h) * 3600 + int(m) * 60 + int(sec) + frac


def parse_srt(text: str) -> list[dict[str, Any]]:
    """解析 SRT 文本（容错 BOM/CRLF/无序号/缺空行；保留多行文本，去 HTML 标签）。"""
    s = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = s.split("\n")
    cues: list[dict[str, Any]] = []
    i = 0
    n = len(lines)
    while i < n:
        while i < n and not lines[i].strip():
            i += 1
        if i >= n:
            break
        if re.fullmatch(r"\d+", lines[i].strip()):
            i += 1
            if i >= n:
                raise SubtitleError(
                    "SUBTITLE_PARSE_FAILED",
                    f"SRT 第 {i} 行：序号后缺少时间轴",
                )
        if "-->" not in lines[i]:
            raise SubtitleError(
                "SUBTITLE_PARSE_FAILED",
                f"SRT 第 {i + 1} 行不是时间轴（应为 HH:MM:SS,mmm --> HH:MM:SS,mmm）：{lines[i][:80]}",
                hint="确认是标准 SRT 文件；也支持直接用 plan 内联 cues",
            )
        m = _TIME_LINE_RE.match(lines[i])
        if not m:
            raise SubtitleError(
                "SUBTITLE_PARSE_FAILED",
                f"SRT 第 {i + 1} 行时间码格式无效：{lines[i][:80]}",
                hint="时间码格式应为 HH:MM:SS,mmm --> HH:MM:SS,mmm",
            )
        start = _hms_to_sec(m.group(1), m.group(2), m.group(3), m.group(4))
        end = _hms_to_sec(m.group(5), m.group(6), m.group(7), m.group(8))
        if end <= start:
            raise SubtitleError(
                "SUBTITLE_PARSE_FAILED",
                f"SRT 第 {i + 1} 行：结束时间 {end:.3f}s 必须大于开始时间 {start:.3f}s",
            )
        i += 1
        text_lines: list[str] = []
        while i < n and lines[i].strip():
            if text_lines and "-->" in lines[i] and _TIME_LINE_RE.match(lines[i]):
                # 容忍缺失空行的连续两条字幕
                break
            if (
                text_lines
                and re.fullmatch(r"\d+", lines[i].strip())
                and i + 1 < n
                and "-->" in lines[i + 1]
                and _TIME_LINE_RE.match(lines[i + 1])
            ):
                # 下一条的序号：容忍缺失空行
                break
            text_lines.append(lines[i])
            i += 1
        clean = _clean_cue_text("\n".join(text_lines))
        if not clean:
            continue
        if len(clean) > MAX_CUE_CHARS:
            raise SubtitleError(
                "SUBTITLE_PARSE_FAILED",
                f"SRT 第 {i} 行附近：单条字幕文本过长（上限 {MAX_CUE_CHARS} 字）",
            )
        cues.append({"start": round(start, 3), "end": round(end, 3), "text": clean})
    if not cues:
        raise SubtitleError(
            "SUBTITLE_EMPTY",
            "字幕文件里没有可用字幕条目",
            hint="检查文件内容是否为空，或时间轴是否为标准 SRT 格式",
        )
    if len(cues) > MAX_CUES:
        raise SubtitleError(
            "SUBTITLE_TOO_MANY",
            f"字幕条目过多（{len(cues)} 条，上限 {MAX_CUES}）",
            hint="拆分片段或合并字幕",
        )
    return cues


def _read_text_file(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError as e:
        raise SubtitleError(
            "SUBTITLE_READ_FAILED", f"字幕文件读取失败：{path}（{e}）"
        ) from e
    encodings: tuple[str, ...] = ("utf-8-sig",)
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16", "utf-8-sig")
    else:
        encodings = ("utf-8-sig", "gb18030", "utf-16")
    for enc in encodings:
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise SubtitleError(
        "SUBTITLE_ENCODING_INVALID",
        f"字幕文件编码无法识别：{path}",
        hint="请另存为 UTF-8（或 UTF-16/GB18030）后再试",
    )


def load_subtitle_file(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SubtitleError(
            "SUBTITLE_NOT_FOUND",
            f"字幕文件不存在：{path}",
            hint="检查 --subtitle / plan.subtitles.file 路径（相对 plan 文件的路径按 plan 所在目录解析）",
        )
    suffix = path.suffix.lower()
    if suffix != SRT_SUFFIX:
        raise SubtitleError(
            "SUBTITLE_FORMAT_UNSUPPORTED",
            f"暂不支持的字幕格式：{path.suffix or '(无后缀)'}（目前支持 .srt）",
            hint="请提供 .srt 字幕，或用 plan 内联 cues；ASS 样式可写成 subtitles.style",
        )
    text = _read_text_file(path)
    try:
        return parse_srt(text)
    except SubtitleError as e:
        raise SubtitleError(
            e.code, f"{path.name}：{e.message}", hint=e.hint
        ) from e


def load_subtitle_config(
    plan: dict[str, Any],
    *,
    plan_path: Path | None = None,
    extra_files: list[Path] | None = None,
    extra_cues: list[Any] | None = None,
    style_patch: dict[str, Any] | None = None,
    check_files: bool = True,
    base_dir: Path | None = None,
) -> dict[str, Any] | None:
    """读取/校验 plan.subtitles（可兼容单数 subtitle）并合并 CLI 附加项。

    返回 {"cues":[...], "style":{...}, "files":[...]}；没有字幕配置时返回 None。
    """
    raw = plan.get("subtitles")
    if raw is None and "subtitle" in plan:
        raw = plan.get("subtitle")
    plan_base = (
        plan_path.parent if plan_path is not None else (base_dir or Path.cwd())
    )
    file_specs: list[str] = []
    inline_raw: list[Any] = []
    style_raw: Any = None
    if raw is not None:
        if isinstance(raw, str):
            file_specs.append(raw)
        elif isinstance(raw, list):
            inline_raw = list(raw)
        elif isinstance(raw, dict):
            unknown = set(raw) - {"file", "cues", "style"}
            if unknown:
                raise SubtitleError(
                    "SUBTITLE_INVALID",
                    "subtitles 不支持的字段："
                    + "、".join(sorted(str(k) for k in unknown))
                    + "（支持 file/cues/style）",
                    hint='例：{"subtitles": "subs.srt"} 或 {"subtitles": {"cues": [...], "style": {...}}}',
                )
            fv = raw.get("file")
            if isinstance(fv, str):
                file_specs.append(fv)
            elif isinstance(fv, list):
                for item in fv:
                    if not isinstance(item, str):
                        raise SubtitleError(
                            "SUBTITLE_INVALID", "subtitles.file 必须是路径字符串或字符串列表"
                        )
                    file_specs.append(item)
            elif fv is not None:
                raise SubtitleError(
                    "SUBTITLE_INVALID", "subtitles.file 必须是路径字符串或字符串列表"
                )
            cv = raw.get("cues")
            if cv is not None:
                if not isinstance(cv, list):
                    raise SubtitleError(
                        "SUBTITLE_INVALID",
                        "subtitles.cues 必须是 [{start,end,text}, ...] 数组",
                    )
                inline_raw = list(cv)
            style_raw = raw.get("style")
        else:
            raise SubtitleError(
                "SUBTITLE_INVALID",
                "subtitles 必须是 SRT 路径字符串、cue 数组，或 {file?, cues?, style?} 对象",
            )
    extra_list = [str(p) for p in (extra_files or [])]
    extra_inline = list(extra_cues or [])
    if raw is None and not extra_list and not style_patch and not extra_inline:
        return None
    try:
        style = normalize_style(style_raw)
        if style_patch:
            style = normalize_style(style_patch, base=style)
    except ValueError as e:
        raise SubtitleError("SUBTITLE_STYLE_INVALID", str(e)) from e

    cues: list[dict[str, Any]] = []
    files: list[str] = []
    for spec in [*file_specs, *extra_list]:
        if not isinstance(spec, str) or not spec.strip():
            raise SubtitleError("SUBTITLE_INVALID", "字幕文件路径不能为空")
        p = Path(spec).expanduser()
        if not p.is_absolute():
            # CLI 附加文件相对当前目录；plan 内写的相对 plan 所在目录
            base = plan_base if spec in file_specs else Path.cwd()
            p = base / p
        resolved = p.resolve()
        if not check_files and spec in file_specs:
            files.append(str(resolved))
            continue
        cues.extend(load_subtitle_file(resolved))
        files.append(str(resolved))
    all_inline = [
        (f"subtitles.cues[{idx}]", item) for idx, item in enumerate(inline_raw)
    ] + [
        (f"字幕[{idx + 1}]", item) for idx, item in enumerate(extra_inline)
    ]
    for where, item in all_inline:
        try:
            cue = _norm_cue(item, where=where)
        except ValueError as e:
            raise SubtitleError("SUBTITLE_INVALID", str(e)) from e
        if cue is not None:
            cues.append(cue)
    if not cues:
        if not check_files and file_specs and not inline_raw:
            return {"schema_version": SUBTITLE_SCHEMA_VERSION, "cues": [], "style": style, "files": files}
        raise SubtitleError(
            "SUBTITLE_EMPTY",
            "字幕配置里没有任何字幕条目",
            hint="检查 subtitles.file 是否为空，或 subtitles.cues 是否为空数组",
        )
    if len(cues) > MAX_CUES:
        raise SubtitleError(
            "SUBTITLE_TOO_MANY",
            f"字幕条目过多（{len(cues)} 条，上限 {MAX_CUES}）",
        )
    cues.sort(key=lambda c: (float(c["start"]), float(c["end"])))
    return {
        "schema_version": SUBTITLE_SCHEMA_VERSION,
        "cues": cues,
        "style": style,
        "files": files,
    }


# ---------------------------------------------------------------------------
# 字体 / 排版 / 渲染
# ---------------------------------------------------------------------------


def _u16(data: bytes, off: int) -> int:
    return int(struct.unpack_from(">H", data, off)[0])


def _u32(data: bytes, off: int) -> int:
    return int(struct.unpack_from(">I", data, off)[0])


@lru_cache(maxsize=64)
def _font_cmap(path: str) -> tuple[Any, ...] | None:
    """读 TTF/TTC/OTF 的 Unicode cmap（format 12/4），返回可查询的码点结构；解析失败返回 None。"""
    try:
        data = Path(path).read_bytes()
        base = 0
        if data[:4] == b"ttcf":
            if _u32(data, 8) < 1:
                return None
            base = _u32(data, 12)
        num_tables = _u16(data, base + 4)
        cmap_off: int | None = None
        for i in range(num_tables):
            rec = base + 12 + i * 16
            if data[rec : rec + 4] == b"cmap":
                cmap_off = _u32(data, rec + 8)
                break
        if cmap_off is None:
            return None
        num_rec = _u16(data, cmap_off + 2)
        best4: int | None = None
        best12: int | None = None
        for i in range(num_rec):
            rec = cmap_off + 4 + i * 8
            sub = cmap_off + _u32(data, rec + 4)
            fmt = _u16(data, sub)
            if fmt == 12 and best12 is None:
                best12 = sub
            elif fmt == 4 and best4 is None:
                best4 = sub
        if best12 is not None:
            ng = _u32(data, best12 + 12)
            groups = tuple(
                (
                    _u32(data, best12 + 16 + i * 12),
                    _u32(data, best12 + 20 + i * 12),
                    _u32(data, best12 + 24 + i * 12),
                )
                for i in range(ng)
            )
            return ("12", tuple(g[0] for g in groups), groups)
        if best4 is not None:
            seg = _u16(data, best4 + 6) // 2
            end_base = best4 + 14
            start_base = end_base + seg * 2 + 2
            delta_base = start_base + seg * 2
            ro_base = delta_base + seg * 2
            covered: set[int] = set()
            for i in range(seg):
                end = _u16(data, end_base + i * 2)
                start = _u16(data, start_base + i * 2)
                delta = _u16(data, delta_base + i * 2)
                ro = _u16(data, ro_base + i * 2)
                if start > end:
                    continue
                limit = min(end, 0xFFFE)
                if ro == 0:
                    for cp in range(start, limit + 1):
                        if ((cp + delta) & 0xFFFF) != 0:
                            covered.add(cp)
                    continue
                ro_addr = ro_base + i * 2
                for cp in range(start, limit + 1):
                    off = ro_addr + ro + (cp - start) * 2
                    if off + 1 >= len(data):
                        continue
                    gid = (data[off] << 8) | data[off + 1]
                    if gid != 0 and ((gid + delta) & 0xFFFF) != 0:
                        covered.add(cp)
            return ("set", frozenset(covered))
    except (OSError, struct.error, IndexError, ValueError):
        return None
    return None


def _cmap_has(cmap: tuple[Any, ...], cp: int) -> bool:
    if cmap[0] == "set":
        return cp in cmap[1]
    starts: tuple[int, ...] = cmap[1]
    groups: tuple[tuple[int, int, int], ...] = cmap[2]
    idx = bisect_right(starts, cp) - 1
    if idx < 0:
        return False
    start, end, gid = groups[idx]
    return start <= cp <= end and (gid + (cp - start)) != 0


def _needed_chars(texts: list[str]) -> set[int]:
    out: set[int] = set()
    for text in texts:
        for ch in text:
            cp = ord(ch)
            if ch.isspace() or cp < 32 or ch in "\u200b\u200c\u200d\ufeff":
                continue
            out.add(cp)
    return out


def _missing_chars(font_path: str, needed: set[int]) -> set[int]:
    cmap = _font_cmap(font_path)
    if cmap is None:
        return set()
    return {cp for cp in needed if not _cmap_has(cmap, cp)}


def _default_font_path(bold: bool) -> tuple[str, str] | None:
    for normal, bold_file in _GENERIC_FONT_FILES:
        chosen = bold_file if bold and Path(bold_file).is_file() else normal
        if Path(chosen).is_file():
            return chosen, Path(chosen).name
    return None


def _font_fallback_candidates(bold: bool) -> list[str]:
    out: list[str] = []
    for normal, bold_file in (*_GENERIC_FONT_FILES, *_FONT_FAMILY_FILES.values()):
        chosen = bold_file if bold and Path(bold_file).is_file() else normal
        if chosen not in out and Path(chosen).is_file():
            out.append(chosen)
    return out


def _primary_font(
    font_name: str | None, bold: bool
) -> tuple[str, str, list[dict[str, str]]]:
    """解析请求字体；名字未知/本机缺失时回退到默认字体并给出告警（不再硬失败）。"""
    warnings: list[dict[str, str]] = []
    requested = font_name.strip() if isinstance(font_name, str) and font_name.strip() else None
    if requested:
        p = Path(requested).expanduser()
        if p.is_file():
            return str(p.resolve()), p.stem, warnings
        key = re.sub(r"\s+", " ", requested).lower()
        pair = _FONT_FAMILY_FILES.get(key)
        if pair is not None:
            chosen = pair[1] if bold and Path(pair[1]).is_file() else pair[0]
            if Path(chosen).is_file():
                return chosen, requested, warnings
        fb = _default_font_path(bold)
        if fb is None:
            raise SubtitleError(
                "SUBTITLE_FONT_NOT_FOUND",
                f"找不到字体「{requested}」，本机也没有可回退的默认中文字体",
                hint="请安装中文字体，或在 subtitles.style.font 里写本机存在的字体文件路径",
            )
        warnings.append(
            {
                "code": "SUBTITLE_FONT_FALLBACK",
                "message": f"找不到字体「{requested}」（或本机未安装），已回退到默认字体 {fb[1]}",
            }
        )
        return fb[0], fb[1], warnings
    fb = _default_font_path(bold)
    if fb is None:
        raise SubtitleError(
            "SUBTITLE_FONT_NOT_FOUND",
            "找不到可用的默认字幕字体",
            hint="请安装中文字体，或在 subtitles.style.font 里指定字体文件路径",
        )
    return fb[0], fb[1], warnings


def _resolve_layout_style(
    style: dict[str, Any],
    canvas: tuple[int, int],
    *,
    texts: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """解析字体/字号/边距/换行参数；缺字时自动回退到覆盖更全的字体并告警。"""
    cw, ch = canvas
    portrait = ch > cw
    bold = bool(style.get("bold"))
    font_path, font_actual, warnings = _primary_font(style.get("font"), bold)
    if texts:
        needed = _needed_chars(texts)
        if needed:
            missing = _missing_chars(font_path, needed)
            if missing:
                best_path, best_missing = font_path, missing
                for cand in _font_fallback_candidates(bold):
                    if cand == font_path:
                        continue
                    cand_missing = _missing_chars(cand, needed)
                    if len(cand_missing) < len(best_missing):
                        best_path, best_missing = cand, cand_missing
                        if not cand_missing:
                            break
                if best_path != font_path:
                    old_actual = font_actual
                    font_path = best_path
                    font_actual = Path(best_path).name
                    missing = best_missing
                    warnings.append(
                        {
                            "code": "SUBTITLE_FONT_FALLBACK",
                            "message": f"字体 {old_actual} 缺少部分字符，已回退到 {font_actual} 以正常显示",
                        }
                    )
                if missing:
                    chars = "".join(chr(c) for c in sorted(missing)[:12])
                    more = "…" if len(missing) > 12 else ""
                    warnings.append(
                        {
                            "code": "SUBTITLE_GLYPH_MISSING",
                            "message": (
                                f"字体 {font_actual} 不含这些字符：{chars}{more}（共 {len(missing)} 个），"
                                "可能显示成方块；建议换字体或改文案"
                            ),
                        }
                    )
    # 字号/边距默认值：横屏字号 4.5% 画高、竖屏 5% 画高；底边距横 8%/竖 15%，左右 5%
    if style.get("size") is not None:
        size = round(float(style["size"]))
    else:
        size = max(8, round(ch * (0.05 if portrait else 0.045)))
    outline = (
        round(float(style["outline"]))
        if style.get("outline") is not None
        else max(1, round(size * 0.06))
    )
    shadow = round(float(style.get("shadow") or 0.0))
    margin_v = (
        round(float(style["margin_v"]))
        if style.get("margin_v") is not None
        else max(4, round(ch * (0.15 if portrait else 0.08)))
    )
    margin_h = (
        round(float(style["margin_h"]))
        if style.get("margin_h") is not None
        else max(4, round(cw * 0.05))
    )
    line_height_px = max(1, round(size * float(style.get("line_height") or 1.25)))
    box = bool(style.get("box"))
    box_pad_x = outline + round(size * 0.35) if box else 0
    box_pad_y = outline + round(size * 0.18) if box else 0
    max_text_w = max(8, cw - 2 * margin_h - 2 * outline - 2 * shadow)
    # 每行字数上限（CJK 计 1、ASCII 计 0.5）：横屏 ≤15 字、竖屏 ≤11 字
    max_units = 11 if portrait else 15
    out: dict[str, Any] = dict(style)
    out.update(
        {
            "font_path": font_path,
            "font_actual": font_actual,
            "font_px": size,
            "outline_px": outline,
            "shadow_px": shadow,
            "margin_v_px": margin_v,
            "margin_h_px": margin_h,
            "line_height_px": line_height_px,
            "box_pad_x": box_pad_x,
            "box_pad_y": box_pad_y,
            "max_text_w": max_text_w,
            "max_units": max_units,
            "portrait": portrait,
            "canvas": [cw, ch],
        }
    )
    return out, warnings


_WRAP_TOKEN_RE = re.compile(
    r"\s+|[A-Za-z0-9]+(?:['’\-_][A-Za-z0-9]+)*[.,;:!?)]*"
    r"|[^\sA-Za-z0-9][，。、；：？！）》】」』”’,.;:?!)\]…]*"
)


def _split_wrap_tokens(para: str) -> list[str]:
    """英文/数字按词成词，CJK 按字成词且把收尾标点粘在前一个字上（避免标点落行首）。"""
    return _WRAP_TOKEN_RE.findall(para)


def _char_units(ch: str) -> float:
    return 0.5 if ord(ch) < 128 else 1.0


def _text_units(text: str) -> float:
    return sum(_char_units(ch) for ch in text if not ch.isspace())


_BREAK_PUNCT = set("，。、；：？！）》】」』”’,.;:!?)…")


def _wrap_text(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_w: float,
    draw: ImageDraw.ImageDraw,
    max_units: float | None = None,
) -> list[str]:
    """自动换行：同时受像素宽度与每行字数上限约束；英文按词、中文按字。

    优先在标点后断行并尽量等分行长（动态规划）；超长段落退回贪心换行。
    """
    lines: list[str] = []

    def width(s: str) -> float:
        return float(draw.textlength(s, font=font))

    def wrap_greedy(para: str, limit: float | None) -> list[str]:
        para_lines: list[str] = []
        cur = ""
        pending_space = False
        for tok in _split_wrap_tokens(para):
            if not tok.strip():
                if cur:
                    pending_space = True
                continue
            sep = " " if pending_space and cur else ""
            cand = cur + sep + tok
            if (limit is None or _text_units(cand) <= limit + 1e-9) and width(cand) <= max_w:
                cur = cand
                pending_space = False
                continue
            if cur:
                para_lines.append(cur.rstrip())
                cur = ""
                pending_space = False
            if width(tok) <= max_w and (limit is None or _text_units(tok) <= limit + 1e-9):
                cur = tok
                continue
            for ch in tok:
                if not cur or (
                    width(cur + ch) <= max_w
                    and (limit is None or _text_units(cur + ch) <= limit + 1e-9)
                ):
                    cur += ch
                else:
                    para_lines.append(cur)
                    cur = ch
        if cur or not para_lines:
            para_lines.append(cur.rstrip())
        return para_lines

    def wrap_punct_balanced(para: str) -> list[str] | None:
        norm = re.sub(r"\s+", " ", para).strip()
        atoms: list[str] = []
        space_before: list[bool] = []
        pending = False
        for tok in _split_wrap_tokens(norm):
            if not tok.strip():
                pending = True
                continue
            atoms.append(tok)
            space_before.append(pending and len(atoms) > 1)
            pending = False
        n = len(atoms)
        if n == 0 or n > 120:
            return None
        cache: dict[tuple[int, int], tuple[str, float, float]] = {}

        def seg(i: int, j: int) -> tuple[str, float, float]:
            key = (i, j)
            got = cache.get(key)
            if got is not None:
                return got
            parts = [atoms[i]]
            for t in range(i + 1, j):
                if space_before[t]:
                    parts.append(" ")
                parts.append(atoms[t])
            s = "".join(parts)
            val = (s, _text_units(s), width(s))
            cache[key] = val
            return val

        total = _text_units(norm)
        inf = float("inf")
        for k in range(1, min(n, 20) + 1):
            avg = total / k
            prev = [inf] * (n + 1)
            prev[0] = 0.0
            backs: list[list[int]] = []
            for layer in range(k):
                cur = [inf] * (n + 1)
                back = [-1] * (n + 1)
                remaining = k - layer - 1
                max_j = n - remaining
                for i in range(n):
                    if prev[i] == inf:
                        continue
                    for j in range(i + 1, max_j + 1):
                        s, u, w = seg(i, j)
                        del s
                        if w > max_w + 1e-9 or (max_units is not None and u > max_units + 1e-9):
                            break
                        last = layer == k - 1 and j == n
                        cost = prev[i] + (u - avg) ** 2
                        if not last and atoms[j - 1][-1] not in _BREAK_PUNCT:
                            cost += 20.0
                        if cost < cur[j]:
                            cur[j] = cost
                            back[j] = i
                backs.append(back)
                prev = cur
            if prev[n] < inf:
                out: list[str] = []
                j = n
                for layer in range(k - 1, -1, -1):
                    i = backs[layer][j]
                    out.append(seg(i, j)[0])
                    j = i
                out.reverse()
                return out
        return None

    for para in text.split("\n"):
        if not para.strip():
            lines.append("")
            continue
        if max_units is not None:
            picked = wrap_punct_balanced(para)
            if picked is not None:
                lines.extend(picked)
                continue
        para_lines = wrap_greedy(para, max_units)
        if max_units is not None and len(para_lines) > 1:
            target = max(1, math.ceil(_text_units(para) / len(para_lines) - 1e-9))
            if target < max_units:
                trial = wrap_greedy(para, float(target))
                if len(trial) == len(para_lines):
                    para_lines = trial
        lines.extend(para_lines)
    return lines


def resolve_style_public(rs: dict[str, Any]) -> dict[str, Any]:
    """给 cuts.json / dry-run / JSON 的公开样式摘要（不含本机字体绝对路径以外的内部量）。"""
    return {
        "font": rs["font_actual"],
        "size": rs["font_px"],
        "color": rs["color"],
        "outline": rs["outline_px"],
        "outline_color": rs["outline_color"],
        "shadow": rs["shadow_px"],
        "shadow_color": rs["shadow_color"],
        "shadow_opacity": rs["shadow_opacity"],
        "position": rs["position"],
        "margin_v": rs["margin_v_px"],
        "margin_h": rs["margin_h_px"],
        "line_height": rs["line_height"],
        "box": bool(rs["box"]),
        "box_color": rs["box_color"],
        "box_opacity": rs["box_opacity"],
        "bold": bool(rs["bold"]),
    }


def _rgba(color: str, opacity: float = 1.0) -> tuple[int, int, int, int]:
    rgb = ImageColor.getrgb(color)
    alpha = max(0, min(255, round(opacity * 255)))
    return (rgb[0], rgb[1], rgb[2], alpha)


def _layout_cue(
    text: str,
    rs: dict[str, Any],
    *,
    draw: ImageDraw.ImageDraw | None = None,
) -> dict[str, Any]:
    _, ch = rs["canvas"]
    font = ImageFont.truetype(rs["font_path"], rs["font_px"])
    scratch = draw if draw is not None else ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    lines = _wrap_text(text, font, rs["max_text_w"], scratch, rs.get("max_units"))
    widths = [float(scratch.textlength(line, font=font)) for line in lines]
    line_h = int(rs["line_height_px"])
    block_w = max(widths) if widths else 0.0
    block_h = max(1, len(lines)) * line_h
    pos = rs["position"]
    if pos == "top":
        block_top = float(rs["margin_v_px"])
    elif pos == "center":
        block_top = (ch - block_h) / 2.0
    else:
        block_top = ch - float(rs["margin_v_px"]) - block_h
    return {
        "lines": lines,
        "widths": widths,
        "block_w": block_w,
        "block_h": block_h,
        "block_top": block_top,
        "font": font,
        "line_h": line_h,
    }


def _render_cue_image(
    text: str, rs: dict[str, Any]
) -> tuple[Image.Image, int, int, int] | None:
    cw, ch = rs["canvas"]
    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    lay = _layout_cue(text, rs, draw=draw)
    lines: list[str] = lay["lines"]
    font: ImageFont.FreeTypeFont = lay["font"]
    block_w: float = lay["block_w"]
    block_h: int = lay["block_h"]
    top: float = lay["block_top"]
    line_h: int = lay["line_h"]
    cx = cw / 2.0
    size = int(rs["font_px"])
    outline = int(rs["outline_px"])
    shadow = int(rs["shadow_px"])

    if rs["box"]:
        pad_x = int(rs["box_pad_x"])
        pad_y = int(rs["box_pad_y"])
        x0 = round(cx - block_w / 2.0 - pad_x)
        x1 = round(cx + block_w / 2.0 + pad_x)
        y0 = round(top - pad_y)
        y1 = round(top + block_h + pad_y)
        radius = max(2, round(size * 0.15))
        draw.rounded_rectangle(
            (x0, y0, x1, y1),
            radius=radius,
            fill=_rgba(rs["box_color"], float(rs["box_opacity"])),
        )

    def draw_lines(
        fill: tuple[int, int, int, int],
        stroke_fill: tuple[int, int, int, int],
        dx: int = 0,
        dy: int = 0,
    ) -> None:
        for idx, line in enumerate(lines):
            if not line:
                continue
            y = top + idx * line_h + line_h / 2.0 + dy
            draw.text(
                (round(cx + dx), round(y)),
                line,
                font=font,
                fill=fill,
                anchor="mm",
                stroke_width=outline,
                stroke_fill=stroke_fill,
            )

    if shadow > 0:
        sh = _rgba(rs["shadow_color"], float(rs["shadow_opacity"]))
        draw_lines(sh, sh, dx=shadow, dy=shadow)
    draw_lines(_rgba(rs["color"], 1.0), _rgba(rs["outline_color"], 1.0))

    bbox = img.getbbox()
    if bbox is None:
        return None
    cropped = img.crop(bbox)
    return cropped, max(0, int(bbox[0])), max(0, int(bbox[1])), len(lines)


def _clamp_cues(
    cues: list[dict[str, Any]], duration: float
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    warnings: list[dict[str, str]] = []
    active: list[dict[str, Any]] = []
    dur = max(0.0, float(duration))
    for idx, cue in enumerate(cues, start=1):
        start = float(cue["start"])
        end = float(cue["end"])
        if start >= dur - 0.0005:
            warnings.append(
                {
                    "code": "SUBTITLE_OUT_OF_RANGE",
                    "message": f"第 {idx} 条字幕开始于 {start:.3f}s，超出成片时长 {dur:.3f}s，已跳过",
                }
            )
            continue
        if end > dur + 0.0005:
            warnings.append(
                {
                    "code": "SUBTITLE_CLAMPED",
                    "message": f"第 {idx} 条字幕结束于 {end:.3f}s，超出成片时长 {dur:.3f}s，已截断",
                }
            )
            end = dur
        if end - start < 0.02:
            warnings.append(
                {
                    "code": "SUBTITLE_TOO_SHORT",
                    "message": f"第 {idx} 条字幕有效时长不足 0.02s，已跳过",
                }
            )
            continue
        active.append({"start": start, "end": end, "text": cue["text"]})
    for i in range(len(active) - 1):
        a, b = active[i], active[i + 1]
        if float(b["start"]) < float(a["end"]) - 1e-6:
            warnings.append(
                {
                    "code": "SUBTITLE_OVERLAP",
                    "message": (
                        f"第 {i + 1} 条（{float(a['start']):.3f}–{float(a['end']):.3f}s）与"
                        f"第 {i + 2} 条（{float(b['start']):.3f}–{float(b['end']):.3f}s）时间重叠，"
                        "同屏可能叠字"
                    ),
                }
            )
    return active, warnings


def _layout_metrics_for_warnings(
    active: list[dict[str, Any]], rs: dict[str, Any]
) -> list[dict[str, str]]:
    """排版检查：超高/超宽/行数/阅读速度（dry-run 与渲染共用）。"""
    warnings: list[dict[str, str]] = []
    _, ch = rs["canvas"]
    max_w = float(rs["max_text_w"])
    for idx, cue in enumerate(active, start=1):
        lay = _layout_cue(cue["text"], rs)
        top = float(lay["block_top"])
        bottom = top + float(lay["block_h"])
        if top < -0.5 or bottom > ch + 0.5:
            warnings.append(
                {
                    "code": "SUBTITLE_OVERFLOW",
                    "message": f"第 {idx} 条字幕排版后超出画面高度（{len(lay['lines'])} 行），可能被裁切",
                }
            )
        widest = max((float(w) for w in lay["widths"]), default=0.0)
        if widest > max_w + 0.5:
            warnings.append(
                {
                    "code": "SUBTITLE_OVERFLOW",
                    "message": (
                        f"第 {idx} 条字幕换行后行宽 {widest:.0f}px 仍超出可用宽度 {max_w:.0f}px，"
                        "可能被裁切（可减小 size 或 margin_h）"
                    ),
                }
            )
        if len(lay["lines"]) > 2:
            warnings.append(
                {
                    "code": "SUBTITLE_TOO_MANY_LINES",
                    "message": (
                        f"第 {idx} 条字幕换行为 {len(lay['lines'])} 行（建议 ≤2 行），"
                        "可拆成多条 cue 或缩短文案"
                    ),
                }
            )
        dur = max(0.001, float(cue["end"]) - float(cue["start"]))
        cps = len(re.sub(r"\s+", "", cue["text"])) / dur
        if cps > 9.0 + 1e-6:
            warnings.append(
                {
                    "code": "SUBTITLE_TOO_FAST",
                    "message": f"第 {idx} 条字幕约 {cps:.1f} 字/秒（建议 ≤9），可能读不完",
                }
            )
    return warnings


def _time_range(active: list[dict[str, Any]]) -> dict[str, float] | None:
    if not active:
        return None
    return {
        "start": round(min(float(c["start"]) for c in active), 3),
        "end": round(max(float(c["end"]) for c in active), 3),
    }


def _prepare_layout(
    config: dict[str, Any], *, canvas: tuple[int, int], duration: float
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
    active, warnings = _clamp_cues(config["cues"], duration)
    rs, font_warnings = _resolve_layout_style(
        config["style"], canvas, texts=[str(c["text"]) for c in active]
    )
    warnings.extend(font_warnings)
    warnings.extend(_layout_metrics_for_warnings(active, rs))
    return rs, active, warnings


def analyze_subtitles(
    config: dict[str, Any], *, canvas: tuple[int, int], duration: float
) -> dict[str, Any]:
    """dry-run 用：解析样式/字体、截断 cue、估算排版与告警（不写文件）。"""
    rs, active, warnings = _prepare_layout(config, canvas=canvas, duration=duration)
    return {
        "schema_version": SUBTITLE_SCHEMA_VERSION,
        "files": list(config.get("files") or []),
        "count": len(config["cues"]),
        "rendered": len(active),
        "range": _time_range(active),
        "style": resolve_style_public(rs),
        "cues": active,
        "warnings": warnings,
    }


def render_subtitle_overlays(
    config: dict[str, Any],
    *,
    canvas: tuple[int, int],
    duration: float,
    out_dir: Path,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """把 cue 渲染成透明 PNG 字幕层（含位置）；返回 overlays + 元数据。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    rs, active, warnings = _prepare_layout(config, canvas=canvas, duration=duration)
    overlays: list[dict[str, Any]] = []
    rendered_cues: list[dict[str, Any]] = []
    total = len(active)
    for idx, cue in enumerate(active, start=1):
        res = _render_cue_image(cue["text"], rs)
        if res is None:
            continue
        img, x, y, n_lines = res
        png = out_dir / f"cue_{idx:04d}.png"
        img.save(png, format="PNG", optimize=False)
        overlays.append(
            {
                "index": idx,
                "path": str(png),
                "x": x,
                "y": y,
                "start": round(float(cue["start"]), 3),
                "end": round(float(cue["end"]), 3),
                "text": cue["text"],
                "lines": n_lines,
            }
        )
        rendered_cues.append(
            {
                "start": round(float(cue["start"]), 3),
                "end": round(float(cue["end"]), 3),
                "text": cue["text"],
                "lines": n_lines,
            }
        )
        if progress_cb is not None:
            progress_cb(idx, total)
    return {
        "overlays": overlays,
        "warnings": warnings,
        "meta": {
            "schema_version": SUBTITLE_SCHEMA_VERSION,
            "files": list(config.get("files") or []),
            "count": len(config["cues"]),
            "rendered": len(overlays),
            "range": _time_range(active),
            "style": resolve_style_public(rs),
            "cues": rendered_cues,
            "warnings": warnings,
        },
    }


# ---------------------------------------------------------------------------
# ffmpeg 叠加
# ---------------------------------------------------------------------------


def overlay_filter_step(index: int, ov: dict[str, Any], prev_label: str) -> str:
    start = float(ov["start"])
    end = float(ov["end"])
    enable = f"gte(t,{start:.3f})*lt(t,{end:.3f})"
    return (
        f"[{prev_label}][{index}:v]overlay=x={int(ov['x'])}:y={int(ov['y'])}:"
        f"format=auto:eof_action=pass:enable='{enable}'"
    )


def burn_subtitles_video(
    src: Path,
    dst: Path,
    *,
    overlays: list[dict[str, Any]],
    fps: float,
    duration: float,
) -> None:
    """把字幕 PNG 层叠加到已成片视频（保留原音频 copy，只重编码视频）。"""
    if not overlays:
        shutil.copyfile(src, dst)
        return
    ffmpeg, _ = require_ffmpeg()
    dur = max(0.02, float(duration))
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
    ]
    for ov in overlays:
        cmd += [
            "-loop",
            "1",
            "-framerate",
            f"{fps:g}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(ov["path"]),
        ]
    parts: list[str] = []
    prev = "0:v"
    for idx, ov in enumerate(overlays, start=1):
        out_label = f"sv{idx}"
        parts.append(overlay_filter_step(idx, ov, prev) + f"[{out_label}]")
        prev = out_label
    cmd += [
        "-filter_complex",
        ";".join(parts),
        "-map",
        f"[{prev}]",
        "-map",
        "0:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-t",
        f"{dur:.3f}",
    ]
    if dst.suffix.lower() in {".mp4", ".mov", ".m4v"}:
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(dst))
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if proc.returncode != 0 or not dst.is_file():
        dst.unlink(missing_ok=True)
        err = (proc.stderr or "").strip()[-500:]
        raise SubtitleError(
            "SUBTITLE_BURN_FAILED",
            f"字幕烧录失败：{err or 'ffmpeg 未产出文件'}",
            hint="检查成片是否完整、字幕条数是否过多或磁盘空间",
        )


def overlay_fragment_extra_inputs(
    overlays: list[dict[str, Any]], *, fps: float, duration: float
) -> list[str]:
    """给已有 ffmpeg 命令追加字幕 PNG 循环输入参数（透明/matte 单段直出用）。"""
    args: list[str] = []
    for ov in overlays:
        args += [
            "-loop",
            "1",
            "-framerate",
            f"{fps:g}",
            "-t",
            f"{max(0.02, float(duration)):.3f}",
            "-i",
            str(ov["path"]),
        ]
    return args
