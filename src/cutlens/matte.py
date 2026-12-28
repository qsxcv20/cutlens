"""任意物体抠蒙版（AI matte）：自然语言目标/自动主体 → 缓存灰度蒙版视频 + 预览拼图。

对 AI Agent 的入口（v1）：
- 不传 target：ISNet 自动显著主体（全帧逐帧）
- --target "英文/中文物体描述"：CLIPSeg 关键帧定位 + ISNet 裁剪精修（失败帧回退 CLIPSeg 蒙版）
无框选坐标/手动画笔；模型权重按需下载到 CUTLENS_MODEL_DIR（默认 ~/.cache/cutlens/models），
sha256 固定；渲染只读缓存（render 缺蒙版时报错并给重跑命令）。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from cutlens.video import VideoInfo, probe_video, require_ffmpeg
from cutlens.workspace import Workspace, make_video_id

CACHE_VERSION = 1
MATTE_SCHEMA_VERSION = 1
DEFAULT_MAX_SIDE = 1280
MATTE_MAX_FPS = 30.0
# 掩膜对比：固定 remap（避免逐帧 min-max 造成亮度/面积抖动）；0.5 像素阈值算 coverage
ALPHA_LOW = 0.08
ALPHA_HIGH = 0.86
TEMPORAL_SMOOTH = 0.30
CLIP_THRESHOLD = 0.35
CLIP_GATE_LOW = 0.10
CLIP_GATE_HIGH = 0.35
CLIP_FALLBACK_LOW = 0.30
CLIP_FALLBACK_HIGH = 0.65
TARGET_MIN_PEAK = 0.50
CLIP_KEYFRAME_FPS = 2.0
PREVIEW_THUMB_W = 360
PREVIEW_COLS = 3
PREVIEW_MAX_ROWS = 6
PREVIEW_VIDEO_MAX_W = 480
PREVIEW_VIDEO_MAX_FPS = 15.0
MAX_FEATHER_PX = 100.0
MAX_OUTLINE_PX = 100.0
RANGE_COVER_TOL = 0.02
VIDEO_BG_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".flv", ".ts", ".mts"}
IMAGE_BG_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
IMAGE_INPUT_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
UNSUPPORTED_IMAGE_SUFFIXES = {
    ".gif",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
    ".avif",
    ".svg",
    ".ico",
    ".jfif",
    ".tga",
    ".pcx",
}

PROGRESS_LINE_MIN_INTERVAL = 0.15

FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/PingFang.ttc",
)


class MatteError(RuntimeError):
    """带稳定错误码的抠像失败（--json 会输出 error:{code,message,hint,candidates}）。"""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        hint: str = "",
        candidates: list[dict[str, Any]] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.candidates = candidates or []

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
        }
        if self.candidates:
            out["candidates"] = self.candidates
        return out


# ---------------------------------------------------------------------------
# 模型注册与下载（不打包进 wheel；按需落用户缓存，sha256 校验）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelFile:
    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo: str
    license: str
    files: dict[str, ModelFile]


MODELS: dict[str, ModelSpec] = {
    "isnet": ModelSpec(
        name="isnet-general-fp16",
        repo="imgly/isnet-general-onnx",
        license="MIT (imgly/isnet-general-onnx; ISNet/DIS Apache-2.0)",
        files={
            "model": ModelFile(
                path="onnx/model_fp16.onnx",
                sha256="2eb4b5dda7ec41c617e59706e5aafa1f978c9a5f983d2518d9f0ae4d6eb04f20",
                size=88152708,
            )
        },
    ),
    "clipseg": ModelSpec(
        name="clipseg-rd64-refined-fp32",
        repo="Xenova/clipseg-rd64-refined",
        license="Apache-2.0 (CIDAS/clipseg-rd64-refined; Xenova ONNX)",
        files={
            "model": ModelFile(
                path="onnx/model.onnx",
                sha256="25c50e9a236fa16f309aafd54d363adb7cee9cc7ead8d93cf31a2610f8af4b37",
                size=545422359,
            ),
            "tokenizer": ModelFile(
                path="tokenizer.json",
                sha256="342739d4a4b111d4b1bda83a96f5c518e1b162cc597252ac89ded17681791d31",
                size=2224080,
            ),
        },
    ),
}

MODEL_ALIASES = {"auto": "auto", "isnet": "isnet", "isnet-general": "isnet"}


def model_cache_dir() -> Path:
    env = os.environ.get("CUTLENS_MODEL_DIR")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "cutlens" / "models"


def _model_endpoints() -> list[str]:
    eps: list[str] = []
    for key in ("CUTLENS_MODEL_ENDPOINT", "HF_ENDPOINT"):
        val = os.environ.get(key, "").strip()
        if val:
            eps.append(val.rstrip("/"))
    eps.extend(["https://hf-mirror.com", "https://huggingface.co"])
    out: list[str] = []
    for ep in eps:
        if ep not in out:
            out.append(ep)
    return out


def _file_urls(spec: ModelSpec, f: ModelFile) -> list[str]:
    return [
        f"{ep}/{spec.repo}/resolve/main/{f.path}" for ep in _model_endpoints()
    ]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _local_model_paths(spec_name: str) -> dict[str, Path]:
    spec = MODELS[spec_name]
    base = model_cache_dir()
    out: dict[str, Path] = {}
    for key, f in spec.files.items():
        suffix = Path(f.path).suffix
        out[key] = base / f"{spec.name}_{key}{suffix}"
    return out


def ensure_model(
    spec_name: str,
    *,
    on_status: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    """确保模型文件存在且校验通过；失败抛出带 URL/放置路径的错误。"""
    spec = MODELS[spec_name]
    paths = _local_model_paths(spec_name)
    for key, f in spec.files.items():
        dest = paths[key]
        ok_marker = dest.with_suffix(dest.suffix + ".ok")
        if dest.is_file() and ok_marker.is_file():
            try:
                marker = ok_marker.read_text(encoding="utf-8").strip()
            except OSError:
                marker = ""
            if marker == f.sha256 and dest.stat().st_size == f.size:
                continue
        if dest.is_file() and dest.stat().st_size == f.size:
            if _sha256_file(dest) == f.sha256:
                ok_marker.write_text(f.sha256 + "\n", encoding="utf-8")
                continue
            dest.unlink(missing_ok=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        urls = _file_urls(spec, f)
        last_err = ""
        downloaded = False
        for url in urls:
            if on_status is not None:
                mb = f.size / (1024 * 1024)
                on_status(f"下载模型 {spec.name}/{key}（{mb:.0f}MB）：{url}")
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "cutlens/0.1 (matte)"}
                )
                with urllib.request.urlopen(req, timeout=60) as resp, part.open(
                    "wb"
                ) as out:
                    total = int(resp.headers.get("Content-Length") or f.size)
                    got = 0
                    last_report = 0.0
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        got += len(chunk)
                        now = time.monotonic()
                        if (
                            on_status is not None
                            and now - last_report >= 0.5
                            and total > 0
                        ):
                            last_report = now
                            on_status(
                                f"下载模型 {spec.name}/{key}：{got * 100 // total}%"
                            )
                if part.stat().st_size != f.size:
                    raise ValueError(
                        f"大小不符（收到 {part.stat().st_size}，期望 {f.size}）"
                    )
                actual = _sha256_file(part)
                if actual != f.sha256:
                    raise ValueError(
                        f"sha256 不符（收到 {actual[:16]}…，期望 {f.sha256[:16]}…）"
                    )
                os.replace(part, dest)
                ok_marker.write_text(f.sha256 + "\n", encoding="utf-8")
                downloaded = True
                break
            except (OSError, urllib.error.URLError, ValueError) as e:
                last_err = str(e)[:200]
                part.unlink(missing_ok=True)
                continue
        if not downloaded:
            hint = (
                f"可手动下载 {urls[0]} 另存为 {paths[key]}"
                f"（sha256={f.sha256}，{f.size} 字节），再重跑；"
                "或用环境变量 CUTLENS_MODEL_ENDPOINT / CUTLENS_MODEL_DIR 指向可用镜像/目录。"
            )
            raise MatteError(
                "MODEL_DOWNLOAD_FAILED",
                f"模型 {spec.name}/{key} 下载失败：{last_err or '所有镜像不可用'}",
                hint=hint,
            )
    return paths


# ---------------------------------------------------------------------------
# 规格解析 / 提示词 / 目标翻译
# ---------------------------------------------------------------------------


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def parse_time_ranges(text: str) -> list[list[float]]:
    """解析 "0-2,4-6" 为 [[0.0,2.0],[4.0,6.0]]（秒）。"""
    s = text.strip()
    if not s:
        return []
    out: list[list[float]] = []
    for part in re.split(r"[,，;；]+", s):
        p = part.strip()
        if not p:
            continue
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[-~—]\s*(\d+(?:\.\d+)?)", p)
        if not m:
            raise ValueError(f"时间段格式无效：{part}（应为 起-止 秒，如 0-2,4-6）")
        a, b = float(m.group(1)), float(m.group(2))
        if not a < b:
            raise ValueError(f"时间段终点必须大于起点：{part}")
        out.append([round(a, 3), round(b, 3)])
    if not out:
        raise ValueError("时间段不能为空")
    return out


def _clean_target_entries(value: Any, field: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items: list[Any] = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise ValueError(f"matte.{field} 必须是字符串或字符串列表")  # noqa: TRY004
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            raise ValueError(f"matte.{field} 的每一项必须是字符串")  # noqa: TRY004
        s = re.sub(r"\s+", " ", item.strip())
        if not s:
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def _merge_target_lists(*lists: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for items in lists:
        for item in items:
            key = item.lower()
            if key not in seen:
                seen.add(key)
                out.append(item)
    return out


def _targets_from_args(
    target: str | None, targets: list[str] | None
) -> list[str]:
    t1 = _clean_target_entries(target, "target")
    t2 = _clean_target_entries(targets, "targets")
    return _merge_target_lists(t1, t2)


def _clean_windows(value: Any, field: str) -> list[list[float]]:
    if value is None:
        return []
    if isinstance(value, str):
        return parse_time_ranges(value)
    if not isinstance(value, (list, tuple)):
        raise ValueError(  # noqa: TRY004
            f"matte.{field} 必须是 [start,end] 区间列表或 \"a-b,c-d\" 字符串"
        )
    out: list[list[float]] = []
    for idx, item in enumerate(value):
        if isinstance(item, str):
            parsed = parse_time_ranges(item)
            if len(parsed) != 1:
                raise ValueError(f"matte.{field}[{idx}] 只能是一个区间")
            a, b = parsed[0]
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            if isinstance(item[0], bool) or isinstance(item[1], bool):
                raise ValueError(f"matte.{field}[{idx}] 必须是数字区间 [start,end]")  # noqa: TRY004
            try:
                a, b = float(item[0]), float(item[1])
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"matte.{field}[{idx}] 必须是数字区间 [start,end]"
                ) from e
        else:
            raise ValueError(f"matte.{field}[{idx}] 必须是 [start,end] 区间")
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError(f"matte.{field}[{idx}] 必须是有限数字")
        if a < 0:
            raise ValueError(f"matte.{field}[{idx}] 起点不能为负")
        if b <= a:
            raise ValueError(f"matte.{field}[{idx}] 终点必须大于起点")
        out.append([round(a, 3), round(b, 3)])
    return out


def normalize_outline(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("matte.outline 必须是数字宽度，或 {width, color}")  # noqa: TRY004
    if isinstance(value, (int, float)):
        width = float(value)
        raw_color = "#ffffff"
    elif isinstance(value, dict):
        unknown = set(value) - {"width", "color"}
        if unknown:
            raise ValueError(
                "matte.outline 不支持的字段："
                + "、".join(sorted(str(k) for k in unknown))
                + "（支持 width/color）"
            )
        if "width" not in value:
            raise ValueError("matte.outline 缺少 width")
        wv = value["width"]
        if isinstance(wv, bool) or not isinstance(wv, (int, float)):
            raise ValueError("matte.outline.width 必须是数字")  # noqa: TRY004
        width = float(wv)
        cv = value.get("color", "#ffffff")
        if not isinstance(cv, str) or not cv.strip():
            raise ValueError("matte.outline.color 必须是颜色名或 #RRGGBB")
        raw_color = cv.strip()
    else:
        raise ValueError("matte.outline 必须是数字宽度，或 {width, color}")  # noqa: TRY004
    if not math.isfinite(width) or width <= 0:
        raise ValueError("matte.outline.width 必须大于 0")
    if width > MAX_OUTLINE_PX:
        raise ValueError(f"matte.outline.width 过大（上限 {MAX_OUTLINE_PX:g} 像素）")
    from PIL import ImageColor

    try:
        rgb = ImageColor.getrgb(raw_color)
    except ValueError as e:
        raise ValueError(f"matte.outline.color 不是合法颜色：{raw_color}") from e
    hexc = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    return {"width": round(width, 3), "color": hexc}


def normalize_matte_spec(value: Any) -> dict[str, Any]:
    """plan 的 `matte` 字段归一化。

    支持目标字符串，或对象：
    {target?, targets?, exclude?, background?, model?, feather?, outline?, ranges?, hide?}
    """
    allowed = {
        "target",
        "targets",
        "exclude",
        "background",
        "model",
        "feather",
        "outline",
        "ranges",
        "hide",
    }
    if isinstance(value, str):
        targets = _clean_target_entries(value, "target")
        raw: dict[str, Any] = {}
    elif isinstance(value, dict):
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(
                "matte 不支持的字段："
                + "、".join(sorted(str(k) for k in unknown))
                + "（支持 target/targets/exclude/background/model/feather/outline/ranges/hide）"
            )
        raw = value
        raw_t = raw.get("target")
        if raw_t is not None and not isinstance(raw_t, str):
            raise ValueError("matte.target 必须是字符串")
        targets = _merge_target_lists(
            _clean_target_entries(raw_t, "target"),
            _clean_target_entries(raw.get("targets"), "targets"),
        )
    else:
        raise ValueError(  # noqa: TRY004 - 调用方统一按 ValueError 捕获
            "matte 必须是目标字符串，或对象 {target?, background?, ...}"
        )
    exclude = _clean_target_entries(raw.get("exclude"), "exclude")
    raw_bg = raw.get("background", "#000000")
    if not isinstance(raw_bg, str) or not raw_bg.strip():
        raise ValueError(
            "matte.background 必须是颜色名/#RRGGBB、图片/视频路径或 transparent"
        )
    background = raw_bg.strip()
    raw_model = raw.get("model", "auto")
    if not isinstance(raw_model, str) or raw_model.strip().lower() not in MODEL_ALIASES:
        raise ValueError("matte.model 只支持 auto 或 isnet")
    model = MODEL_ALIASES[raw_model.strip().lower()]
    raw_f = raw.get("feather", 0)
    if raw_f is None:
        raw_f = 0
    if isinstance(raw_f, bool) or not isinstance(raw_f, (int, float)):
        raise ValueError("matte.feather 必须是非负数字（像素）")  # noqa: TRY004
    feather = float(raw_f)
    if not math.isfinite(feather) or feather < 0:
        raise ValueError("matte.feather 必须是非负数字（像素）")
    if feather > MAX_FEATHER_PX:
        raise ValueError(f"matte.feather 过大（上限 {MAX_FEATHER_PX:g} 像素）")
    outline = normalize_outline(raw.get("outline"))
    ranges = _clean_windows(raw.get("ranges"), "ranges")
    hide = _clean_windows(raw.get("hide"), "hide")
    target = targets[0] if len(targets) == 1 else None
    return {
        "target": target,
        "targets": targets,
        "exclude": exclude,
        "background": background,
        "model": model,
        "feather": round(feather, 3),
        "outline": outline,
        "ranges": ranges,
        "hide": hide,
    }


def matte_target_label(targets: list[str] | None, target: str | None = None) -> str:
    items = list(targets or [])
    if not items and target:
        items = [target]
    return " + ".join(items) if items else "(auto)"


# 常见中文目标词 → 英文（CLIPSeg 只按英文 CLIP 文本训练；未命中的中文原样送，通常定位不到会报 TARGET_NOT_FOUND）
TARGET_ZH_EN: tuple[tuple[str, str], ...] = (
    ("白色花", "white flowers"),
    ("白花", "white flowers"),
    ("鲜花", "flowers"),
    ("花朵", "flowers"),
    ("花束", "bouquet"),
    ("水果", "fruit"),
    ("苹果", "apple"),
    ("香蕉", "banana"),
    ("橙子", "orange"),
    ("橘子", "tangerine"),
    ("葡萄", "grapes"),
    ("西瓜", "watermelon"),
    ("草莓", "strawberry"),
    ("柠檬", "lemon"),
    ("桃子", "peach"),
    ("梨", "pear"),
    ("菠萝", "pineapple"),
    ("樱桃", "cherry"),
    ("相框", "picture frame"),
    ("画框", "picture frame"),
    ("照片", "photo"),
    ("眼镜", "glasses"),
    ("手表", "watch"),
    ("手机", "phone"),
    ("电脑", "laptop"),
    ("杯子", "cup"),
    ("瓶子", "bottle"),
    ("盒子", "box"),
    ("箱子", "box"),
    ("书本", "book"),
    ("书", "book"),
    ("桌子", "table"),
    ("椅子", "chair"),
    ("沙发", "sofa"),
    ("台灯", "lamp"),
    ("灯", "lamp"),
    ("包", "bag"),
    ("鞋子", "shoes"),
    ("鞋", "shoes"),
    ("衣服", "clothes"),
    ("帽子", "hat"),
    ("玩具", "toy"),
    ("玩偶", "doll"),
    ("食物", "food"),
    ("面包", "bread"),
    ("蛋糕", "cake"),
    ("汽车", "car"),
    ("自行车", "bicycle"),
    ("车", "car"),
    ("猫", "cat"),
    ("狗", "dog"),
    ("鸟", "bird"),
    ("鱼", "fish"),
    ("动物", "animal"),
    ("树", "tree"),
    ("房子", "house"),
    ("人物", "person"),
    ("女孩", "girl"),
    ("男孩", "boy"),
    ("女人", "woman"),
    ("男人", "man"),
    ("人", "person"),
    ("花", "flowers"),
)


def prompt_for_target(target: str) -> str:
    """把目标文本转成 CLIPSeg 可用的英文提示（保留英文原样；常见中文词替换）。"""
    s = target.strip()
    if not re.search(r"[\u4e00-\u9fff]", s):
        return s
    for zh, en in TARGET_ZH_EN:
        if zh in s:
            s = s.replace(zh, f" {en} ")
    s = re.sub(r"[\u4e00-\u9fff]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,，。")
    return s or target.strip()


def normalize_target_key(target: str | None) -> str:
    if target is None:
        return "auto"
    return "target:" + re.sub(r"\s+", " ", target.strip().lower())


# ---------------------------------------------------------------------------
# 几何 / 缓存 key / 源解析
# ---------------------------------------------------------------------------


def matte_geometry(info: VideoInfo) -> tuple[int, int, float]:
    """蒙版分辨率/帧率：长边 ≤1280（与 render 画布一致），帧率 = min(源fps, 30)。"""
    w = max(2, int(info.width or 2))
    h = max(2, int(info.height or 2))
    if w >= h:
        cw = max(2, min(DEFAULT_MAX_SIDE, w)) // 2 * 2
        ch = max(2, round(h * cw / w)) // 2 * 2
    else:
        ch = max(2, min(DEFAULT_MAX_SIDE, h)) // 2 * 2
        cw = max(2, round(w * ch / h)) // 2 * 2
    fps = info.fps if info.fps and info.fps > 0 else 30.0
    fps = round(min(fps, MATTE_MAX_FPS), 3)
    return cw, ch, fps


def image_matte_geometry(width: int, height: int) -> tuple[int, int]:
    """图片抠像内部工作尺寸：长边 ≤1280 保持原尺寸；更大时等比缩小（输出仍按原图尺寸）。"""
    w = max(1, int(width))
    h = max(1, int(height))
    if max(w, h) <= DEFAULT_MAX_SIDE:
        return w, h
    if w >= h:
        cw = DEFAULT_MAX_SIDE
        ch = max(2, round(h * cw / w))
    else:
        ch = DEFAULT_MAX_SIDE
        cw = max(2, round(w * ch / h))
    return cw, ch


def matte_dirs(ws: Workspace) -> Path:
    return ws.root / "mattes"


def build_matte_id(
    *,
    video_id: str,
    source: Path,
    info: VideoInfo,
    target: str | None = None,
    targets: list[str] | None = None,
    exclude: list[str] | None = None,
    model: str = "auto",
    start: float = 0.0,
    end: float | None = None,
) -> str:
    st = source.stat()
    cw, ch, fps = matte_geometry(info)
    tlist = _targets_from_args(target, targets)
    elist = _clean_target_entries(exclude, "exclude")
    spec = MODELS["isnet"]
    model_sig = spec.name + ":" + spec.files["model"].sha256
    if tlist or elist:
        cs = MODELS["clipseg"]
        model_sig += "+" + cs.name + ":" + cs.files["model"].sha256
    if not elist and len(tlist) <= 1:
        # 单目标/自动主体的旧 key 保持一致，历史缓存继续命中
        spec_sig = normalize_target_key(tlist[0] if tlist else None)
    else:
        spec_sig = "targets:" + ",".join(
            sorted({_norm_key(t) for t in tlist})
        ) + "|exclude:" + ",".join(sorted({_norm_key(t) for t in elist}))
    parts = [
        f"v{CACHE_VERSION}",
        video_id,
        f"{st.st_size}:{st.st_mtime_ns}",
        spec_sig,
        model_sig,
        f"{cw}x{ch}@{fps:g}",
    ]
    dur = float(info.duration or 0.0)
    partial = start > 0.0005 or (end is not None and end < dur - 0.0005)
    if partial:
        range_end = dur if end is None else min(float(end), dur)
        parts.append(f"range:{max(0.0, float(start)):.3f}-{range_end:.3f}")
    payload = "|".join(parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class SourceRef:
    video_id: str
    path: Path
    info: VideoInfo
    registered_new: bool = False


def resolve_source(ws: Workspace, ref: str) -> SourceRef:
    """接受已存在视频文件或工作区 video_id；未索引的文件补一条轻量视频记录（不抽帧）。"""
    from cutlens.index import FrameIndex

    p = Path(ref)
    index = FrameIndex(ws)
    registered = False
    if p.is_file():
        source = p.resolve()
        info = probe_video(source)
        video_id = make_video_id(source)
        row = index.get_video(video_id)
        if row is None or row.get("embedder") == "none":
            conn = ws.connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO videos"
                    " (id, path, name, duration, width, height, fps, embedder, dim, frame_count, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        video_id,
                        str(source),
                        source.name,
                        info.duration,
                        info.width,
                        info.height,
                        info.fps,
                        "none",
                        0,
                        0,
                        datetime.now(UTC).isoformat(timespec="milliseconds"),
                    ),
                )
                conn.commit()
            finally:
                conn.close()
            registered = True
        return SourceRef(video_id, source, info, registered)
    try:
        video_id = index.resolve_video(ref)
    except KeyError as e:
        raise MatteError(
            "SOURCE_NOT_FOUND",
            str(e),
            hint="传视频文件路径或已入库的 video_id；或先运行 cutlens prep <视频> -w <ws>",
        ) from e
    row = index.get_video(video_id)
    if row is None:
        raise MatteError("SOURCE_NOT_FOUND", f"视频未入索引：{ref}")
    source = Path(str(row["path"]))
    if not source.is_file():
        raise MatteError(
            "SOURCE_NOT_FOUND",
            f"源视频文件不存在：{source}",
            hint="检查素材是否被移动/删除；重新 prep/analyze",
        )
    return SourceRef(video_id, source.resolve(), probe_video(source), registered)


def is_image_ref(ref: str) -> bool:
    """判断输入是否按图片处理（支持直接抠像的图片后缀，或可识别但暂不支持的图片后缀）。"""
    sfx = Path(ref).suffix.lower()
    return sfx in IMAGE_INPUT_SUFFIXES or sfx in UNSUPPORTED_IMAGE_SUFFIXES


@dataclass(frozen=True)
class ImageSourceRef:
    image_id: str
    path: Path
    width: int
    height: int


def _load_image_rgb(source: Path, ref_label: str) -> Image.Image:
    try:
        with Image.open(source) as im:
            im.load()
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as e:
        raise MatteError(
            "IMAGE_DECODE_FAILED",
            f"图片无法读取（文件损坏或不是有效图片）：{ref_label}（{str(e)[:120]}）",
            hint="确认图片完整；支持 jpg/jpeg/png/webp/bmp",
        ) from e
    if rgb.size[0] < 1 or rgb.size[1] < 1:
        raise MatteError(
            "IMAGE_DECODE_FAILED",
            f"图片尺寸无效：{ref_label}（{rgb.size[0]}x{rgb.size[1]}）",
            hint="确认图片内容完整；支持 jpg/jpeg/png/webp/bmp",
        )
    return rgb


def resolve_image_source(ref: str) -> tuple[ImageSourceRef, Image.Image]:
    """图片输入：校验格式/存在/可解码，返回源信息 + 摆正的 RGB 图（不读视频索引、不 prep）。"""
    p = Path(ref)
    sfx = p.suffix.lower()
    if sfx not in IMAGE_INPUT_SUFFIXES:
        raise MatteError(
            "IMAGE_FORMAT_UNSUPPORTED",
            f"不支持的图片格式：{sfx or '(无后缀)'}（支持 jpg/jpeg/png/webp/bmp）",
            hint="把图片另存为 .png 或 .jpg 后重试（gif/tiff/heic 等格式暂不支持直接抠像）",
        )
    if not p.is_file():
        raise MatteError(
            "SOURCE_NOT_FOUND",
            f"图片文件不存在：{ref}",
            hint="检查图片路径是否正确；支持 jpg/jpeg/png/webp/bmp；视频仍可传视频路径或 video_id",
        )
    source = p.resolve()
    rgb = _load_image_rgb(source, ref)
    w, h = rgb.size
    return ImageSourceRef(make_video_id(source), source, w, h), rgb


def build_image_matte_id(
    *,
    image_id: str,
    source: Path,
    width: int,
    height: int,
    target: str | None = None,
    targets: list[str] | None = None,
    exclude: list[str] | None = None,
    model: str = "auto",
) -> str:
    """图片抠像缓存 key：源文件指纹 + 目标/排除规格 + 模型签名 + 原图尺寸。"""
    st = source.stat()
    tlist = _targets_from_args(target, targets)
    elist = _clean_target_entries(exclude, "exclude")
    spec = MODELS["isnet"]
    model_sig = spec.name + ":" + spec.files["model"].sha256
    if tlist or elist:
        cs = MODELS["clipseg"]
        model_sig += "+" + cs.name + ":" + cs.files["model"].sha256
    if not elist and len(tlist) <= 1:
        spec_sig = normalize_target_key(tlist[0] if tlist else None)
    else:
        spec_sig = "targets:" + ",".join(
            sorted({_norm_key(t) for t in tlist})
        ) + "|exclude:" + ",".join(sorted({_norm_key(t) for t in elist}))
    parts = [
        f"v{CACHE_VERSION}",
        "image",
        image_id,
        f"{st.st_size}:{st.st_mtime_ns}",
        spec_sig,
        model_sig,
        f"{width}x{height}",
    ]
    payload = "|".join(parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# ORT 推理封装
# ---------------------------------------------------------------------------


def _load_ort() -> Any:
    try:
        import onnxruntime as ort
    except ImportError as e:  # pragma: no cover - 取决于可选依赖
        raise MatteError(
            "MATTE_EXTRA_MISSING",
            "缺少抠像依赖 onnxruntime（可选 extra `matte`）",
            hint="运行 uv sync --extra matte 后重试（Windows GPU 用 onnxruntime-directml）",
        ) from e
    return ort


def _session_options(ort: Any) -> Any:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return so


def _available_providers(ort: Any) -> list[str]:
    try:
        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return []


def _pick_isnet_provider(ort: Any, device: str) -> str:
    avail = _available_providers(ort)
    dev = device.strip().lower()
    if dev in ("", "auto"):
        if "DmlExecutionProvider" in avail:
            return "DmlExecutionProvider"
        if "CUDAExecutionProvider" in avail:
            return "CUDAExecutionProvider"
        return "CPUExecutionProvider"
    if dev in ("dml", "directml", "gpu"):
        if "DmlExecutionProvider" in avail:
            return "DmlExecutionProvider"
        raise MatteError(
            "DEVICE_UNAVAILABLE",
            "本机 onnxruntime 没有 DmlExecutionProvider（--device dml 不可用）",
            hint="Windows 请安装 extra `matte`（onnxruntime-directml）；或改用 --device auto/cpu",
        )
    if dev == "cuda":
        if "CUDAExecutionProvider" in avail:
            return "CUDAExecutionProvider"
        raise MatteError(
            "DEVICE_UNAVAILABLE",
            "本机 onnxruntime 没有 CUDAExecutionProvider",
            hint="改用 --device auto/dml/cpu",
        )
    if dev == "cpu":
        return "CPUExecutionProvider"
    raise MatteError(
        "DEVICE_INVALID",
        f"未知 --device：{device}（支持 auto / dml / cpu）",
    )


def _create_isnet_session(
    model_path: Path, device: str = "auto"
) -> tuple[Any, str, str]:
    ort = _load_ort()
    provider = _pick_isnet_provider(ort, device)
    so = _session_options(ort)
    try:
        sess = ort.InferenceSession(
            str(model_path), sess_options=so, providers=[provider]
        )
    except Exception as e:
        if provider != "CPUExecutionProvider" and device.strip().lower() in ("", "auto"):
            sess = ort.InferenceSession(
                str(model_path),
                sess_options=_session_options(ort),
                providers=["CPUExecutionProvider"],
            )
            provider = "CPUExecutionProvider"
        else:
            raise MatteError(
                "MODEL_LOAD_FAILED",
                f"加载 ISNet 模型失败（{provider}）：{str(e)[:240]}",
                hint="可试 --device cpu；或检查模型文件是否损坏",
            ) from e
    return sess, provider, str(getattr(ort, "__version__", ""))


def _create_clipseg_session(model_path: Path) -> tuple[Any, str, str]:
    """CLIPSeg 在 DirectML 上有 Squeeze 兼容问题，固定走 CPU（fp32 模型）。"""
    ort = _load_ort()
    so = _session_options(ort)
    try:
        sess = ort.InferenceSession(
            str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
    except Exception as e:
        raise MatteError(
            "MODEL_LOAD_FAILED",
            f"加载 CLIPSeg 文本定位模型失败（CPU）：{str(e)[:240]}",
            hint="检查缓存模型是否完整；可删缓存重下",
        ) from e
    return sess, "CPUExecutionProvider", str(getattr(ort, "__version__", ""))


def _isnet_predict(sess: Any, img: Image.Image) -> np.ndarray:
    """ISNet 显著主体预测：输入 1024×1024[-0.5,0.5]，输出 0..1 alpha（目标图尺寸）。"""
    w, h = img.size
    im = img.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    arr = np.asarray(im).astype(np.float32) / 255.0
    arr = (arr - 0.5).transpose(2, 0, 1)[None]
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: np.ascontiguousarray(arr, dtype=np.float32)})[0]
    pred = np.asarray(out, dtype=np.float32)
    if pred.ndim == 4:
        pred = pred[0, 0]
    elif pred.ndim == 3:
        pred = pred[0]
    pred = np.clip(pred, 0.0, 1.0)
    m = Image.fromarray((pred * 255).astype(np.uint8), "L").resize(
        (w, h), Image.Resampling.LANCZOS
    )
    return np.asarray(m).astype(np.float32) / 255.0


def _remap_alpha(raw: np.ndarray, low: float = ALPHA_LOW, high: float = ALPHA_HIGH) -> np.ndarray:
    return np.clip((raw - low) / max(1e-6, high - low), 0.0, 1.0)


def _clipseg_prob(
    sess: Any, tokenizer: Any, img: Image.Image, prompt: str
) -> np.ndarray:
    im = img.convert("RGB").resize((352, 352), Image.Resampling.LANCZOS)
    arr = np.asarray(im).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    px = ((arr - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    enc = tokenizer.encode(prompt)
    ids = np.asarray([enc.ids], dtype=np.int64)
    mask = np.asarray([enc.attention_mask], dtype=np.int64)
    out = sess.run(
        None,
        {"input_ids": ids, "attention_mask": mask, "pixel_values": px},
    )[0]
    logits = np.asarray(out, dtype=np.float32)
    if logits.ndim == 3:
        logits = logits[0]
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def _make_tokenizer(tokenizer_path: Path) -> Any:
    try:
        from tokenizers import Tokenizer
    except ImportError as e:  # pragma: no cover
        raise MatteError(
            "MATTE_EXTRA_MISSING",
            "按文本目标抠像需要 tokenizers（可选 extra `matte`）",
            hint="uv sync --extra matte",
        ) from e
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.enable_truncation(max_length=77)
    tok.enable_padding(length=77, pad_id=49407, pad_token="<|endoftext|>")
    return tok


# ---------------------------------------------------------------------------
# 连通域与目标框（在 352×352 CLIPSeg 概率图上算）
# ---------------------------------------------------------------------------


def _components(binary: np.ndarray, prob: np.ndarray | None = None) -> list[dict[str, Any]]:
    """4 邻域连通域（352² 小图，足够快）；返回按面积/置信度排序的 bbox 列表。"""
    h, w = binary.shape
    seen = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(binary)
    comps: list[dict[str, Any]] = []
    for sy, sx in zip(ys.tolist(), xs.tolist(), strict=False):
        if seen[sy, sx]:
            continue
        stack = [(sy, sx)]
        seen[sy, sx] = True
        minx = maxx = sx
        miny = maxy = sy
        area = 0
        score_sum = 0.0
        while stack:
            y, x = stack.pop()
            area += 1
            minx = min(minx, x)
            maxx = max(maxx, x)
            miny = min(miny, y)
            maxy = max(maxy, y)
            if prob is not None:
                score_sum += float(prob[y, x])
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        comps.append(
            {
                "area": area,
                "bbox": [minx / w, miny / h, (maxx + 1) / w, (maxy + 1) / h],
                "score": score_sum / max(1, area) if prob is not None else 0.0,
                "mass": score_sum,
            }
        )
    comps.sort(key=lambda c: (c["mass"], c["area"]), reverse=True)
    return comps


def _expand_bbox_norm(
    bbox: list[float], *, margin: float = 0.25, min_side: float = 0.06
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    bw = max(1e-4, x1 - x0)
    bh = max(1e-4, y1 - y0)
    mx = max(0.015, bw * margin)
    my = max(0.015, bh * margin)
    x0 -= mx
    y0 -= my
    x1 += mx
    y1 += my
    if x1 - x0 < min_side:
        cx = (x0 + x1) / 2
        x0, x1 = cx - min_side / 2, cx + min_side / 2
    if y1 - y0 < min_side:
        cy = (y0 + y1) / 2
        y0, y1 = cy - min_side / 2, cy + min_side / 2
    return (
        max(0.0, min(1.0, x0)),
        max(0.0, min(1.0, y0)),
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
    )


def resolve_background(value: str) -> dict[str, Any]:
    """matte 背景：颜色名/#RRGGBB、图片、视频文件路径，或 transparent（透明通道）。"""
    from PIL import ImageColor

    v = value.strip()
    if v.lower() in {"transparent", "透明"}:
        return {"kind": "transparent", "value": v}
    p = Path(v)
    if p.is_file():
        is_video_suffix = p.suffix.lower() in VIDEO_BG_SUFFIXES
        is_image_suffix = p.suffix.lower() in IMAGE_BG_SUFFIXES
        image_ok = False
        if not is_video_suffix:
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception:  # noqa: BLE001 - 图片打不开按后缀决定直接报错还是按视频再试
                image_ok = False
            else:
                image_ok = True
        if image_ok:
            return {"kind": "image", "path": str(p.resolve())}
        if is_image_suffix:
            raise MatteError(
                "BACKGROUND_INVALID",
                f"背景图片无法读取：{value}",
                hint="确认图片文件完整；或改用视频/颜色背景",
            )
        try:
            vinfo = probe_video(p)
        except Exception as e:
            if is_video_suffix:
                raise MatteError(
                    "BACKGROUND_INVALID",
                    f"背景视频无法读取：{value}（{str(e)[:120]}）",
                    hint="确认视频文件完整，或换图片/颜色背景",
                ) from e
        else:
            return {
                "kind": "video",
                "path": str(p.resolve()),
                "duration": round(float(vinfo.duration or 0.0), 3),
                "width": vinfo.width,
                "height": vinfo.height,
            }
        raise MatteError(
            "BACKGROUND_INVALID",
            f"背景文件既不是可读图片，也不是可读视频：{value}",
            hint="背景支持颜色名/#RRGGBB、图片、视频（mp4/mov/mkv/webm 等）或 transparent",
        )
    try:
        rgb = ImageColor.getrgb(v)
    except ValueError as e:
        raise MatteError(
            "BACKGROUND_INVALID",
            f"背景既不是图片/视频文件，也不是合法颜色：{value}",
            hint=(
                "颜色用 #RRGGBB / 颜色名（如 #000000、black、green），"
                "或传存在的图片/视频路径，或 transparent（透明通道）"
            ),
        ) from e
    hexc = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    return {"kind": "color", "color": hexc, "value": v}


# ---------------------------------------------------------------------------
# 读取现有缓存
# ---------------------------------------------------------------------------


def _load_manifest(matte_dir: Path) -> dict[str, Any] | None:
    mp = matte_dir / "manifest.json"
    if not mp.is_file():
        return None
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _manifest_targets(manifest: dict[str, Any]) -> list[str]:
    raw = manifest.get("targets")
    if isinstance(raw, list):
        return _clean_target_entries(raw, "targets")
    t = manifest.get("target")
    if isinstance(t, str):
        cleaned = _clean_target_entries(t, "target")
        if cleaned:
            return [cleaned[0]]
    return []


def _manifest_exclude(manifest: dict[str, Any]) -> list[str]:
    raw = manifest.get("exclude")
    if isinstance(raw, list):
        return _clean_target_entries(raw, "exclude")
    return []


def _spec_matches_manifest(
    manifest: dict[str, Any], tlist: list[str], elist: list[str]
) -> bool:
    want_t = sorted({_norm_key(t) for t in tlist})
    want_e = sorted({_norm_key(t) for t in elist})
    have_t = sorted({_norm_key(t) for t in _manifest_targets(manifest)})
    have_e = sorted({_norm_key(t) for t in _manifest_exclude(manifest)})
    return want_t == have_t and want_e == have_e


def _manifest_range(
    manifest: dict[str, Any], fallback_end: float = 0.0
) -> tuple[float, float]:
    rs = manifest.get("source_range")
    if isinstance(rs, dict):
        try:
            a = float(rs.get("start", 0.0) or 0.0)
            b = float(rs.get("end", fallback_end) or fallback_end)
            if b >= a:
                return a, b
        except (TypeError, ValueError):
            pass
    dur = manifest.get("duration")
    try:
        end = float(dur) if dur is not None else float(fallback_end)
    except (TypeError, ValueError):
        end = float(fallback_end)
    return 0.0, end


def _result_from_manifest(
    ws: Workspace, matte_dir: Path, manifest: dict[str, Any], *, cached: bool
) -> dict[str, Any]:
    alpha = matte_dir / str(manifest.get("alpha_file") or "alpha.mp4")
    preview = matte_dir / str(manifest.get("preview_file") or "preview.jpg")
    out = dict(manifest)
    out.pop("alpha_file", None)
    out.pop("preview_file", None)
    pv_name = out.pop("preview_video_file", None)
    pv_path: str | None = None
    if pv_name:
        pv_file = matte_dir / str(pv_name)
        if pv_file.is_file():
            pv_path = str(pv_file.resolve())
    gen_elapsed = manifest.get("elapsed_s")
    rs, re_ = _manifest_range(manifest)
    full_duration = float(manifest.get("duration") or re_ or 0.0)
    out.update(
        {
            "ok": True,
            "cached": cached,
            "elapsed_s": 0.0 if cached else (gen_elapsed or 0.0),
            "generation_elapsed_s": gen_elapsed,
            "needs_review": (
                bool(manifest.get("needs_review"))
                if "needs_review" in manifest
                else bool(manifest.get("warnings"))
            ),
            "targets": _manifest_targets(manifest),
            "exclude": _manifest_exclude(manifest),
            "match_count": int(manifest.get("match_count") or 0),
            "source_range": {
                "start": round(rs, 3),
                "end": round(min(re_, full_duration), 3) if full_duration > 0 else round(re_, 3),
            },
            "matte_dir": str(matte_dir.resolve()),
            "mask_path": str(alpha.resolve()),
            "preview_path": str(preview.resolve()),
            "preview_video_path": pv_path,
            "manifest_path": str((matte_dir / "manifest.json").resolve()),
        }
    )
    return out


def resolve_matte(
    ws: Workspace,
    *,
    video_id: str,
    source: Path,
    info: VideoInfo,
    target: str | None = None,
    targets: list[str] | None = None,
    exclude: list[str] | None = None,
    model: str = "auto",
    start: float = 0.0,
    end: float | None = None,
) -> dict[str, Any] | None:
    """按确定性 matte_id 查缓存；不触发下载/推理。校验清单与文件。"""
    tlist = _targets_from_args(target, targets)
    elist = _clean_target_entries(exclude, "exclude")
    mid = build_matte_id(
        video_id=video_id,
        source=source,
        info=info,
        target=target,
        targets=targets,
        exclude=elist,
        model=model,
        start=start,
        end=end,
    )
    mdir = matte_dirs(ws) / mid
    manifest = _load_manifest(mdir)
    if manifest is None:
        return None
    if (
        manifest.get("cache_version") != CACHE_VERSION
        or manifest.get("matte_id") != mid
        or manifest.get("video_id") != video_id
        or not _spec_matches_manifest(manifest, tlist, elist)
    ):
        return None
    alpha = mdir / str(manifest.get("alpha_file") or "alpha.mp4")
    preview = mdir / str(manifest.get("preview_file") or "preview.jpg")
    if not alpha.is_file() or not preview.is_file():
        return None
    return _result_from_manifest(ws, mdir, manifest, cached=True)


# ---------------------------------------------------------------------------
# 图片抠像缓存（ws/mattes/<id>/{alpha.png,cutout.png,preview.jpg,manifest.json}）
# ---------------------------------------------------------------------------


def _image_result_from_manifest(
    ws: Workspace,
    matte_dir: Path,
    manifest: dict[str, Any],
    *,
    cached: bool,
    image_out_path: str | Path,
) -> dict[str, Any]:
    alpha = matte_dir / str(manifest.get("alpha_file") or "alpha.png")
    preview = matte_dir / str(manifest.get("preview_file") or "preview.jpg")
    out = dict(manifest)
    for key in ("alpha_file", "preview_file", "cutout_file", "cutout_effects"):
        out.pop(key, None)
    gen_elapsed = manifest.get("elapsed_s")
    out.update(
        {
            "ok": True,
            "cached": cached,
            "source_kind": "image",
            "elapsed_s": 0.0 if cached else float(gen_elapsed or 0.0),
            "generation_elapsed_s": gen_elapsed,
            "needs_review": (
                bool(manifest.get("needs_review"))
                if "needs_review" in manifest
                else bool(manifest.get("warnings"))
            ),
            "targets": _manifest_targets(manifest),
            "exclude": _manifest_exclude(manifest),
            "match_count": int(manifest.get("match_count") or 0),
            "matte_dir": str(matte_dir.resolve()),
            "mask_path": str(alpha.resolve()),
            "image_out": str(Path(image_out_path).resolve()),
            "preview_path": str(preview.resolve()),
            "manifest_path": str((matte_dir / "manifest.json").resolve()),
        }
    )
    return out


def _load_image_cache(
    ws: Workspace,
    *,
    image_id: str,
    source: Path,
    width: int,
    height: int,
    tlist: list[str],
    elist: list[str],
    model: str,
) -> tuple[str, Path, dict[str, Any]] | None:
    mid = build_image_matte_id(
        image_id=image_id,
        source=source,
        width=width,
        height=height,
        targets=tlist,
        exclude=elist,
        model=model,
    )
    mdir = matte_dirs(ws) / mid
    manifest = _load_manifest(mdir)
    if manifest is None:
        return None
    if (
        manifest.get("cache_version") != CACHE_VERSION
        or manifest.get("matte_id") != mid
        or manifest.get("source_kind") != "image"
        or not _spec_matches_manifest(manifest, tlist, elist)
    ):
        return None
    alpha = mdir / str(manifest.get("alpha_file") or "alpha.png")
    if not alpha.is_file():
        return None
    return mid, mdir, manifest


def resolve_image_matte(
    ws: Workspace,
    *,
    source: Path,
    width: int,
    height: int,
    target: str | None = None,
    targets: list[str] | None = None,
    exclude: list[str] | None = None,
    model: str = "auto",
) -> dict[str, Any] | None:
    """按确定性 image matte_id 查缓存；不触发下载/推理。校验清单与文件。"""
    tlist = _targets_from_args(target, targets)
    elist = _clean_target_entries(exclude, "exclude")
    hit = _load_image_cache(
        ws,
        image_id=make_video_id(source),
        source=source,
        width=width,
        height=height,
        tlist=tlist,
        elist=elist,
        model=model,
    )
    if hit is None:
        return None
    _mid, mdir, manifest = hit
    cutout = mdir / str(manifest.get("cutout_file") or "cutout.png")
    preview = mdir / str(manifest.get("preview_file") or "preview.jpg")
    if not cutout.is_file() or not preview.is_file():
        return None
    return _image_result_from_manifest(
        ws, mdir, manifest, cached=True, image_out_path=cutout
    )


def find_cached_matte(
    ws: Workspace,
    *,
    video_id: str,
    info: VideoInfo,
    target: str | None = None,
    targets: list[str] | None = None,
    exclude: list[str] | None = None,
    model: str = "auto",
    start_t: float,
    end_t: float,
) -> dict[str, Any] | None:
    """渲染用：找能覆盖 [start_t,end_t] 的已缓存蒙版（整段或按需范围缓存）。"""
    tlist = _targets_from_args(target, targets)
    elist = _clean_target_entries(exclude, "exclude")
    base = matte_dirs(ws)
    if not base.is_dir():
        return None
    best: tuple[tuple[float, float, float], dict[str, Any]] | None = None
    for mp in sorted(base.glob("*/manifest.json")):
        mdir = mp.parent
        manifest = _load_manifest(mdir)
        if manifest is None:
            continue
        if (
            manifest.get("cache_version") != CACHE_VERSION
            or manifest.get("video_id") != video_id
            or not _spec_matches_manifest(manifest, tlist, elist)
        ):
            continue
        alpha = mdir / str(manifest.get("alpha_file") or "alpha.mp4")
        preview = mdir / str(manifest.get("preview_file") or "preview.jpg")
        if not alpha.is_file() or not preview.is_file():
            continue
        rs, re_ = _manifest_range(manifest, fallback_end=float(info.duration or 0.0))
        if rs > start_t + RANGE_COVER_TOL or re_ < end_t - RANGE_COVER_TOL:
            continue
        res = _result_from_manifest(ws, mdir, manifest, cached=True)
        # 优先选择跨度最小（按需范围）且起点最贴近的缓存
        key = (round(max(0.0, re_ - rs), 3), round(abs(rs), 3), round(rs, 3))
        if best is None or key < best[0]:
            best = (key, res)
    return best[1] if best is not None else None


def list_mattes(ws: Workspace, *, video_id: str | None = None) -> list[dict[str, Any]]:
    """列出工作区已有蒙版（给 render 缺缓存时列可选项）。"""
    base = matte_dirs(ws)
    if not base.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for mp in sorted(base.glob("*/manifest.json")):
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(m, dict):
            continue
        if video_id is not None and m.get("video_id") != video_id:
            continue
        rs, re_ = _manifest_range(m)
        out.append(
            {
                "matte_id": m.get("matte_id"),
                "video_id": m.get("video_id"),
                "target": m.get("target"),
                "targets": _manifest_targets(m),
                "exclude": _manifest_exclude(m),
                "target_mode": m.get("target_mode"),
                "model": m.get("model"),
                "fps": m.get("fps"),
                "width": m.get("width"),
                "height": m.get("height"),
                "coverage": m.get("coverage"),
                "source_range": {"start": round(rs, 3), "end": round(re_, 3)},
            }
        )
    return out


def matte_usage(ws: Workspace) -> dict[str, Any]:
    """本地抠像台账：扫工作区 mattes/*/manifest.json（0 token，记耗时/帧/模型/设备）。"""
    base = matte_dirs(ws)
    runs = 0
    seconds = 0.0
    frames = 0
    models: set[str] = set()
    devices: set[str] = set()
    if base.is_dir():
        for mp in sorted(base.glob("*/manifest.json")):
            m = _load_manifest(mp.parent)
            if m is None or m.get("cache_version") != CACHE_VERSION:
                continue
            runs += 1
            try:
                seconds += float(m.get("elapsed_s") or 0.0)
                frames += int(m.get("frames") or 0)
            except (TypeError, ValueError):
                pass
            if m.get("model"):
                models.add(str(m["model"]))
            if m.get("text_model"):
                models.add(str(m["text_model"]))
            if m.get("provider"):
                devices.add(str(m["provider"]))
    model_list = sorted(models)
    device_list = sorted(devices)
    return {
        "matte_runs": runs,
        "matte_seconds": round(seconds, 2),
        "matte_frames": frames,
        "matte_models": model_list,
        "matte_model": ", ".join(model_list),
        "matte_devices": device_list,
        "matte_device": ", ".join(device_list),
        "tokens": 0,
        "note": (
            "本地抠像 0 token（不计入 token 账）；matte_seconds 为生成耗时"
            "（含首次模型下载/准备，缓存命中与渲染复用不计）；耗时计入本地耗时账"
        ),
    }


# ---------------------------------------------------------------------------
# 预览拼图（原图 | 蒙版 | 合成，棋盘格底）
# ---------------------------------------------------------------------------


def _load_font(size: int) -> Any:
    for cand in FONT_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _checkerboard(w: int, h: int, cell: int = 16) -> Image.Image:
    ys, xs = np.mgrid[0:h, 0:w]
    vals = np.where(((xs // cell) + (ys // cell)) % 2 == 0, 78, 132).astype(np.uint8)
    rgb = np.stack([vals, vals, vals], axis=-1)
    return Image.fromarray(rgb, "RGB")


def _zoom_to_width(img: Image.Image, width: int) -> Image.Image:
    w, h = img.size
    if w == width:
        return img
    nh = max(2, round(h * width / max(1, w)))
    return img.resize((width, nh), Image.Resampling.LANCZOS)


def build_preview_sheet(
    samples: list[dict[str, Any]],
    *,
    target: str | None,
    target_mode: str,
    model: str,
    provider: str,
    coverage: dict[str, float],
    warnings: list[dict[str, str]],
    prompt: str | None = None,
) -> Image.Image:
    """三列（原图/蒙版/棋盘格合成）× 最多 4 行；每行带 t / coverage 标签。"""
    font = _load_font(16)
    small = _load_font(14)
    rows = samples[:PREVIEW_MAX_ROWS]
    if not rows:
        img = Image.new("RGB", (PREVIEW_THUMB_W * 3, 180), (24, 26, 32))
        return img
    cell_h = max(2, rows[0]["rgb"].size[1])
    pad = 12
    gap = 8
    label_h = 26
    header_h = 62
    w = pad * 2 + PREVIEW_COLS * PREVIEW_THUMB_W + (PREVIEW_COLS - 1) * gap
    h = (
        header_h
        + len(rows) * (cell_h + label_h)
        + (len(rows) - 1) * gap
        + pad
    )
    sheet = Image.new("RGB", (w, h), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    title = f"matte: target={target or '(auto)'} ({target_mode}) · model={model} · {provider}"
    draw.text((pad, 10), title, fill=(240, 242, 248), font=font)
    sub = (
        f"coverage mean {coverage.get('mean', 0) * 100:.1f}% · "
        f"min {coverage.get('min', 0) * 100:.1f}% · max {coverage.get('max', 0) * 100:.1f}%"
    )
    if prompt and prompt != target:
        sub += f" · prompt={prompt}"
    if warnings:
        sub += " · warnings: " + ",".join(w.get("code", "?") for w in warnings[:3])
    draw.text((pad, 34), sub, fill=(176, 184, 198), font=small)
    y = header_h
    for s in rows:
        rgb: Image.Image = s["rgb"]
        alpha_img: Image.Image = s["alpha_img"]
        cov = float(s.get("coverage", 0.0))
        # 列 1 原图
        sheet.paste(rgb, (pad, y))
        # 列 2 蒙版
        x2 = pad + PREVIEW_THUMB_W + gap
        sheet.paste(alpha_img.convert("RGB"), (x2, y))
        # 列 3 棋盘格合成
        x3 = x2 + PREVIEW_THUMB_W + gap
        bg = _checkerboard(rgb.size[0], rgb.size[1])
        alpha_f = np.asarray(alpha_img, dtype=np.float32)[..., None] / 255.0
        rgb_f = np.asarray(rgb, dtype=np.float32)
        bg_f = np.asarray(bg, dtype=np.float32)
        comp = (rgb_f * alpha_f + bg_f * (1.0 - alpha_f)).clip(0, 255).astype(np.uint8)
        comp_img = Image.fromarray(comp, "RGB")
        if cov < 0.0005:
            cd = ImageDraw.Draw(comp_img)
            cd.rectangle(
                (0, comp_img.size[1] // 2 - 14, comp_img.size[0], comp_img.size[1] // 2 + 14),
                fill=(0, 0, 0),
            )
            cd.text(
                (8, comp_img.size[1] // 2 - 10),
                "EMPTY / 未检出",
                fill=(255, 120, 100),
                font=small,
            )
        sheet.paste(comp_img, (x3, y))
        label = f"t={float(s.get('t', 0)):.3f}s  cov={cov * 100:.1f}%"
        if cov < 0.0005:
            label += "  EMPTY/未检出"
        ly = y + cell_h + 5
        draw.text((pad, ly), label, fill=(214, 220, 232), font=small)
        draw.text((x2, ly), "alpha mask", fill=(150, 156, 170), font=small)
        draw.text((x3, ly), "composite (checker)", fill=(150, 156, 170), font=small)
        y += cell_h + label_h + gap
    return sheet


# ---------------------------------------------------------------------------
# 帧解码/蒙版编码与主流程
# ---------------------------------------------------------------------------


def _decode_frames(
    source: Path,
    w: int,
    h: int,
    fps: float,
    *,
    start: float = 0.0,
    duration: float | None = None,
) -> tuple[subprocess.Popen[bytes], int, list[str]]:
    ffmpeg, _ = require_ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if start > 0.0005:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(source)]
    if duration is not None:
        cmd += ["-t", f"{max(0.001, duration):.6f}"]
    cmd += [
        "-vf",
        f"fps={fps:g},scale={w}:{h}:flags=bicubic",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    return proc, w * h * 3, cmd


def _start_encoder(
    out_path: Path, w: int, h: int, fps: float, crf: int = 12
) -> subprocess.Popen[bytes]:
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
        "gray",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:g}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "gray",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    return proc


def _extract_rgb_frame(
    source: Path,
    w: int,
    h: int,
    fps: float,
    *,
    start: float = 0.0,
    duration: float | None = None,
) -> list[Image.Image]:
    """把 2fps 关键帧解码为 PIL 图列表（与 mask 同尺寸）；供 CLIPSeg 定位。"""
    ffmpeg, _ = require_ffmpeg()
    kf_fps = min(CLIP_KEYFRAME_FPS, fps)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if start > 0.0005:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(source)]
    if duration is not None:
        cmd += ["-t", f"{max(0.001, duration):.6f}"]
    cmd += [
        "-vf",
        f"fps={kf_fps:g},scale={w}:{h}:flags=bicubic",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise MatteError(
            "SOURCE_DECODE_FAILED",
            f"源视频解码失败：{proc.stderr.decode('utf-8', 'replace')[:300]}",
        )
    frame_bytes = w * h * 3
    imgs: list[Image.Image] = []
    raw = proc.stdout
    for off in range(0, len(raw) - frame_bytes + 1, frame_bytes):
        arr = np.frombuffer(raw, dtype=np.uint8, count=frame_bytes, offset=off)
        imgs.append(Image.fromarray(arr.reshape(h, w, 3), "RGB"))
    return imgs


def _target_tracking_plan(
    source: Path,
    w: int,
    h: int,
    fps: float,
    *,
    prompt: str,
    tokenizer: Any,
    clipseg_sess: Any,
    status: Callable[[str], None] | None,
    kf_imgs: list[Image.Image] | None = None,
) -> dict[str, Any]:
    """CLIPSeg 关键帧定位：返回每关键帧概率图、bbox 序列、峰值与候选。"""
    if kf_imgs is None:
        kf_imgs = _extract_rgb_frame(source, w, h, fps)
    kf_fps = min(CLIP_KEYFRAME_FPS, fps)
    prob_maps: list[np.ndarray] = []
    bboxes: list[list[float] | None] = []
    peak = 0.0
    best_peak = -1.0
    best_candidates: list[dict[str, Any]] = []
    multi_frames = 0
    max_good = 0
    for i, im in enumerate(kf_imgs):
        if status is not None:
            status(f"目标定位 CLIPSeg 关键帧 {i + 1}/{len(kf_imgs)}（{prompt}）")
        prob = _clipseg_prob(clipseg_sess, tokenizer, im, prompt)
        prob_maps.append(prob.astype(np.float16))
        p = float(prob.max())
        peak = max(peak, p)
        comps = _components(prob > CLIP_THRESHOLD, prob)
        if comps:
            # 只保留面积像样的候选（过滤噪点）
            good = [c for c in comps if c["area"] >= 8]
            if good:
                bboxes.append(good[0]["bbox"])
                max_good = max(max_good, len(good))
                if len(good) >= 2 and good[1]["area"] >= 0.25 * good[0]["area"]:
                    multi_frames += 1
                if p > best_peak:
                    best_peak = p
                    best_candidates = [
                        {
                            "bbox": [round(v, 4) for v in c["bbox"]],
                            "area_frac": round(c["area"] / (352 * 352), 5),
                            "mean_prob": round(c["score"], 3),
                        }
                        for c in good[:5]
                    ]
            else:
                bboxes.append(None)
        else:
            bboxes.append(None)
    return {
        "kf_fps": kf_fps,
        "kf_count": len(kf_imgs),
        "prob_maps": prob_maps,
        "bboxes": bboxes,
        "peak": peak,
        "best_candidates": best_candidates,
        "multi_frames": multi_frames,
        "match_count": max(max_good, len(best_candidates)),
    }


def _interp_prob(
    prob_maps: list[np.ndarray], kf_fps: float, t: float
) -> np.ndarray:
    if not prob_maps:
        return np.zeros((352, 352), dtype=np.float32)
    if len(prob_maps) == 1:
        return prob_maps[0].astype(np.float32)
    pos = max(0.0, t * kf_fps)
    i0 = math.floor(pos)
    frac = pos - i0
    if i0 >= len(prob_maps) - 1:
        return prob_maps[-1].astype(np.float32)
    if i0 < 0:
        return prob_maps[0].astype(np.float32)
    a = prob_maps[i0].astype(np.float32)
    b = prob_maps[i0 + 1].astype(np.float32)
    return a * (1.0 - frac) + b * frac


def _interp_bbox(
    bboxes: list[list[float] | None], kf_fps: float, t: float
) -> list[float] | None:
    if not bboxes:
        return None
    if len(bboxes) == 1:
        return bboxes[0]
    pos = max(0.0, t * kf_fps)
    i0 = math.floor(pos)
    frac = pos - i0
    if i0 >= len(bboxes) - 1:
        return bboxes[-1]
    a, b = bboxes[i0], bboxes[i0 + 1]
    if a is not None and b is not None:
        return [a[k] * (1.0 - frac) + b[k] * frac for k in range(4)]
    if a is not None and b is None:
        return a if frac < 0.5 else None
    if a is None and b is not None:
        return None if frac < 0.5 else b
    return None


def _alpha_from_tracking(
    t_rel: float,
    frame_img: Image.Image,
    *,
    w: int,
    h: int,
    tracking: dict[str, Any],
    isnet_sess: Any,
) -> tuple[np.ndarray, bool]:
    """单目标：CLIPSeg 插值概率图 + bbox 裁剪 ISNet 精修；失败帧回退 CLIPSeg 蒙版。"""
    prob = _interp_prob(tracking["prob_maps"], tracking["kf_fps"], t_rel)
    bbox = _interp_bbox(tracking["bboxes"], tracking["kf_fps"], t_rel)
    p_img = Image.fromarray((prob * 255.0).clip(0, 255).astype(np.uint8), "L").resize(
        (w, h), Image.Resampling.BILINEAR
    )
    pfull = np.asarray(p_img).astype(np.float32) / 255.0

    def _fallback() -> np.ndarray:
        return np.clip(
            (pfull - CLIP_FALLBACK_LOW)
            / max(1e-6, CLIP_FALLBACK_HIGH - CLIP_FALLBACK_LOW),
            0.0,
            1.0,
        )

    if bbox is None:
        return _fallback(), False
    x0n, y0n, x1n, y1n = _expand_bbox_norm(bbox)
    fx0 = max(0, min(w - 1, round(x0n * w)))
    fy0 = max(0, min(h - 1, round(y0n * h)))
    fx1 = max(fx0 + 1, min(w, round(x1n * w)))
    fy1 = max(fy0 + 1, min(h, round(y1n * h)))
    crop = frame_img.crop((fx0, fy0, fx1, fy1))
    if crop.size[0] >= 4 and crop.size[1] >= 4:
        crop_raw = _isnet_predict(isnet_sess, crop)
        crop_a = _remap_alpha(crop_raw)
        full = np.zeros((h, w), dtype=np.float32)
        full[fy0:fy1, fx0:fx1] = crop_a
        gate = np.clip(
            (pfull - CLIP_GATE_LOW) / max(1e-6, CLIP_GATE_HIGH - CLIP_GATE_LOW),
            0.0,
            1.0,
        )
        comb = full * gate
        crop_cov = float((crop_raw > 0.5).mean())
        if crop_cov >= 0.01 and float((comb > 0.5).mean()) >= 0.0004:
            return comb, True
    return _fallback(), False


def _process_frames(
    source: Path,
    *,
    w: int,
    h: int,
    fps: float,
    target: str | None,
    isnet_sess: Any,
    tracking: dict[str, Any] | None = None,
    trackings: list[dict[str, Any]] | None = None,
    exclude_trackings: list[dict[str, Any]] | None = None,
    alpha_path: Path,
    status: Callable[[str], None] | None,
    progress_cb: Callable[[int, int], None] | None = None,
    source_start: float = 0.0,
    duration_hint: float | None = None,
) -> dict[str, Any]:
    """逐帧推理 → 编码 alpha mp4（灰度），同时留存预览缩略图。"""
    proc, frame_bytes, _ = _decode_frames(
        source, w, h, fps, start=source_start, duration=duration_hint
    )
    assert proc.stdout is not None and proc.stderr is not None
    enc = _start_encoder(alpha_path, w, h, fps)
    assert enc.stdin is not None and enc.stderr is not None
    keep_trackings: list[dict[str, Any]] = []
    if trackings is not None:
        keep_trackings = list(trackings)
    elif tracking is not None:
        keep_trackings = [tracking]
    excl_trackings = list(exclude_trackings or [])
    coverages: list[float] = []
    empty_frames = 0
    isnet_frames = 0
    clip_fallback_frames = 0
    prev_alpha: np.ndarray | None = None
    # 预览候选：只留少量帧原始字节（均布网格 + 首/末/最小覆盖/最大覆盖），绝不累积每帧
    cand_raw: dict[int, tuple[bytes, bytes, float, float]] = {}
    min_cov = 2.0
    max_cov = -1.0
    min_idx = max_idx = 0
    last_raw: tuple[bytes, bytes, float, float] | None = None
    n_est: int | None = None
    if duration_hint is not None and duration_hint > 0:
        n_est = max(1, round(duration_hint * fps))
    grid_idx: set[int] = set()
    if n_est is not None:
        if n_est <= PREVIEW_MAX_ROWS:
            grid_idx = set(range(n_est))
        else:
            grid_idx = {
                round(k * (n_est - 1) / (PREVIEW_MAX_ROWS - 1))
                for k in range(PREVIEW_MAX_ROWS)
            }
    idx = 0
    t0 = time.monotonic()
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            t_rel = idx / fps
            t_abs = source_start + t_rel
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            frame_img = Image.fromarray(arr, "RGB")

            if target is None:
                raw = _isnet_predict(isnet_sess, frame_img)
                alpha = _remap_alpha(raw)
            else:
                keep_alphas: list[np.ndarray] = []
                any_isnet = False
                for tr in keep_trackings:
                    a, used_isnet = _alpha_from_tracking(
                        t_rel, frame_img, w=w, h=h, tracking=tr, isnet_sess=isnet_sess
                    )
                    keep_alphas.append(a)
                    any_isnet = any_isnet or used_isnet
                if keep_alphas:
                    alpha = np.maximum.reduce(keep_alphas)
                else:
                    alpha = np.zeros((h, w), dtype=np.float32)
                if any_isnet:
                    isnet_frames += 1
                else:
                    clip_fallback_frames += 1
            if excl_trackings:
                excl_alphas: list[np.ndarray] = []
                for tr in excl_trackings:
                    ea, _ = _alpha_from_tracking(
                        t_rel, frame_img, w=w, h=h, tracking=tr, isnet_sess=isnet_sess
                    )
                    excl_alphas.append(ea)
                alpha = np.clip(alpha - np.maximum.reduce(excl_alphas), 0.0, 1.0)
            cov = float((alpha > 0.5).mean())
            if target is not None and cov <= 0.0:
                prev_alpha = None
                alpha_sm = alpha
            else:
                if prev_alpha is not None and TEMPORAL_SMOOTH > 0:
                    alpha_sm = (
                        (1.0 - TEMPORAL_SMOOTH) * alpha
                        + TEMPORAL_SMOOTH * prev_alpha
                    )
                else:
                    alpha_sm = alpha
                prev_alpha = alpha_sm
                cov = float((alpha_sm > 0.5).mean())
            if target is not None and cov < 0.0005:
                # 极小残片视为该帧未检出（与预览 EMPTY/失败阈值一致）
                empty_frames += 1
                alpha_sm = np.zeros_like(alpha_sm)
                prev_alpha = None
                cov = 0.0
            a_u8 = (np.clip(alpha_sm, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            try:
                enc.stdin.write(a_u8.tobytes())
            except (BrokenPipeError, OSError) as e:
                raise MatteError(
                    "MASK_ENCODE_FAILED",
                    f"蒙版视频编码中断：{str(e)[:160]}",
                ) from e
            coverages.append(cov)
            entry = (bytes(buf), a_u8.tobytes(), cov, t_abs)
            if cov < min_cov:
                min_cov = cov
                min_idx = idx
            if cov > max_cov:
                max_cov = cov
                max_idx = idx
            last_raw = entry
            if idx == 0 or idx in grid_idx or idx == min_idx or idx == max_idx:
                cand_raw[idx] = entry
            protected = grid_idx | {0, min_idx, max_idx}
            for key_i in list(cand_raw):
                if key_i not in protected:
                    del cand_raw[key_i]
            idx += 1
            if status is not None and (
                idx == 1 or time.monotonic() - t0 >= PROGRESS_LINE_MIN_INTERVAL
            ):
                status(f"生成蒙版 {idx} 帧（{target or '自动主体'}）")
                t0 = time.monotonic()
            if progress_cb is not None:
                progress_cb(idx, 0)
    finally:
        try:
            enc.stdin.close()
        except OSError:
            pass
        proc.stdout.close()
    rc_enc = enc.wait()
    enc_err = enc.stderr.read().decode("utf-8", "replace")[:300] if enc.stderr else ""
    rc_dec = proc.wait()
    dec_err = proc.stderr.read().decode("utf-8", "replace")[:300] if proc.stderr else ""
    if rc_dec != 0:
        raise MatteError("SOURCE_DECODE_FAILED", f"源视频解码失败：{dec_err}")
    if rc_enc != 0:
        raise MatteError("MASK_ENCODE_FAILED", f"蒙版视频编码失败：{enc_err}")
    n = idx
    if n == 0:
        raise MatteError("SOURCE_DECODE_FAILED", "没有解码出任何视频帧")
    cov_arr = np.asarray(coverages, dtype=np.float32)
    mean_cov = float(cov_arr.mean())
    min_cov_v = float(cov_arr.min())
    max_cov_v = float(cov_arr.max())
    # 最终预览候选：首/末/最小覆盖/最大覆盖优先，再用均布网格补到 ≤6 行
    if last_raw is not None:
        cand_raw[n - 1] = last_raw
    cand_indices: list[int] = []
    for ci in (0, n - 1, min_idx, max_idx):
        if ci in cand_raw and ci not in cand_indices:
            cand_indices.append(ci)
    for ci in sorted(cand_raw):
        if len(cand_indices) >= PREVIEW_MAX_ROWS:
            break
        if ci not in cand_indices:
            cand_indices.append(ci)
    cand_indices = sorted(cand_indices)[:PREVIEW_MAX_ROWS]
    return {
        "frames": n,
        "coverages": coverages,
        "coverage": {
            "mean": round(mean_cov, 6),
            "min": round(min_cov_v, 6),
            "max": round(max_cov_v, 6),
        },
        "empty_frames": empty_frames,
        "isnet_frames": isnet_frames,
        "clip_fallback_frames": clip_fallback_frames,
        "candidate_indices": cand_indices,
        "cand_raw": cand_raw,
        "min_coverage": min_cov_v,
        "max_coverage": max_cov_v,
        "last_raw": last_raw,
    }


def _build_samples_from_candidates(
    proc_info: dict[str, Any],
    *,
    w: int,
    h: int,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for ci in proc_info["candidate_indices"]:
        raw = proc_info["cand_raw"].get(ci)
        if raw is None:
            continue
        rgb_b, alpha_b, cov, t = raw
        rgb_full = np.frombuffer(rgb_b, dtype=np.uint8).reshape(h, w, 3)
        alpha_full = np.frombuffer(alpha_b, dtype=np.uint8).reshape(h, w)
        tw = min(PREVIEW_THUMB_W, w)
        th = max(2, round(h * tw / w))
        rgb_img = Image.fromarray(rgb_full, "RGB").resize(
            (tw, th), Image.Resampling.LANCZOS
        )
        alpha_img = Image.fromarray(alpha_full, "L").resize(
            (tw, th), Image.Resampling.LANCZOS
        )
        samples.append({"t": t, "coverage": cov, "rgb": rgb_img, "alpha_img": alpha_img})
    return samples


def _render_preview_video(
    source: Path,
    mask_path: Path,
    out_path: Path,
    *,
    width: int,
    height: int,
    fps: float,
    frames: int,
    range_start: float = 0.0,
) -> None:
    ffmpeg, _ = require_ffmpeg()
    pw = max(2, min(PREVIEW_VIDEO_MAX_W, width)) // 2 * 2
    ph = max(2, round(height * pw / max(1, width))) // 2 * 2
    pv_fps = round(min(fps, PREVIEW_VIDEO_MAX_FPS), 3)
    dur = max(0.02, frames / fps) if fps > 0 else max(0.02, frames / 30.0)
    tmp_out = out_path.with_name(out_path.name + ".tmp.mp4")
    with tempfile.TemporaryDirectory(prefix="cutlens_matte_pv_") as td:
        bg_png = Path(td) / "checker.png"
        _checkerboard(pw, ph, cell=max(8, pw // 24)).save(bg_png)
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
        if range_start > 0.0005:
            cmd += ["-ss", f"{range_start:.3f}"]
        cmd += ["-t", f"{dur:.3f}", "-i", str(source), "-i", str(mask_path)]
        cmd += ["-loop", "1", "-framerate", f"{pv_fps:g}", "-i", str(bg_png)]
        fc = ";".join(
            [
                (
                    f"[0:v]scale={pw}:{ph}:force_original_aspect_ratio=decrease,"
                    f"pad={pw}:{ph}:(ow-iw)/2:(oh-ih)/2,fps={pv_fps:g},format=rgba[fg]"
                ),
                f"[1:v]scale={pw}:{ph},fps={pv_fps:g},format=gray[m]",
                "[fg][m]alphamerge[keyed]",
                f"[2:v]scale={pw}:{ph},fps={pv_fps:g},format=rgb24[bg]",
                "[bg][keyed]overlay=shortest=1:format=auto,format=yuv420p[v]",
            ]
        )
        cmd += [
            "-filter_complex",
            fc,
            "-map",
            "[v]",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-t",
            f"{dur:.3f}",
            str(tmp_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not tmp_out.is_file():
            tmp_out.unlink(missing_ok=True)
            err = proc.stderr.decode("utf-8", "replace")[:300]
            raise MatteError(
                "PREVIEW_VIDEO_FAILED",
                f"动态预览视频生成失败：{err}",
                hint="蒙版缓存本身已保留；可稍后重跑 --preview-video，或检查 ffmpeg 编码器",
            )
        os.replace(tmp_out, out_path)


def ensure_preview_video(
    matte_dir: Path, manifest: dict[str, Any], source: Path
) -> dict[str, Any]:
    """确保缓存目录有动态预览 preview.mp4（棋盘格底 + alpha 合成），并登记到 manifest。"""
    pv = matte_dir / "preview.mp4"
    manifest = dict(manifest)
    if not pv.is_file():
        width = int(manifest.get("width") or 0)
        height = int(manifest.get("height") or 0)
        fps = float(manifest.get("fps") or 0.0)
        frames = int(manifest.get("frames") or 0)
        if width <= 0 or height <= 0 or fps <= 0 or frames <= 0:
            raise MatteError(
                "PREVIEW_VIDEO_FAILED",
                "蒙版清单缺少尺寸/帧率/帧数，无法生成动态预览",
            )
        alpha = matte_dir / str(manifest.get("alpha_file") or "alpha.mp4")
        rs, _ = _manifest_range(manifest)
        _render_preview_video(
            source,
            alpha,
            pv,
            width=width,
            height=height,
            fps=fps,
            frames=frames,
            range_start=rs,
        )
    if manifest.get("preview_video_file") != "preview.mp4":
        manifest["preview_video_file"] = "preview.mp4"
        (matte_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return manifest


# ---------------------------------------------------------------------------
# 单张图片抠像：CLIPSeg 定位 + ISNet 精修 → RGBA PNG（原图 RGB + alpha 蒙版）
# ---------------------------------------------------------------------------


def _image_validate_effects(
    feather: Any, outline: Any
) -> tuple[float, dict[str, Any] | None]:
    if isinstance(feather, bool) or not isinstance(feather, (int, float)):
        raise MatteError("PARAM_INVALID", "feather 必须是非负数字（像素）")
    f = float(feather)
    if not math.isfinite(f) or f < 0:
        raise MatteError("PARAM_INVALID", "feather 必须是非负数字（像素）")
    if f > MAX_FEATHER_PX:
        raise MatteError(
            "PARAM_INVALID", f"feather 过大（上限 {MAX_FEATHER_PX:g} 像素）"
        )
    try:
        outline_norm = normalize_outline(outline)
    except ValueError as e:
        raise MatteError("PARAM_INVALID", str(e)) from e
    return round(f, 3), outline_norm


def _image_effects_dict(
    feather: float, outline: dict[str, Any] | None
) -> dict[str, Any]:
    return {"feather": round(float(feather), 3), "outline": outline}


def _dilate_mask(mask: np.ndarray, steps: int) -> np.ndarray:
    cur = mask
    for _ in range(max(0, steps)):
        h, w = cur.shape
        p = np.pad(cur, 1, mode="edge")
        out = p[1 : h + 1, 1 : w + 1].copy()
        for dy in range(3):
            for dx in range(3):
                np.maximum(out, p[dy : dy + h, dx : dx + w], out=out)
        cur = out
    return cur


def render_image_cutout(
    rgb_img: Image.Image,
    alpha_u8: np.ndarray,
    *,
    feather: float = 0.0,
    outline: dict[str, Any] | None = None,
) -> Image.Image:
    """原图 RGB + alpha 蒙版 → RGBA 抠像；羽化/描边对应视频渲染期的同名效果。"""
    mask_img = Image.fromarray(alpha_u8, "L")
    if feather > 0:
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=float(feather)))
    mask = np.asarray(mask_img, dtype=np.uint8)
    rgb_u8 = np.asarray(rgb_img.convert("RGB"), dtype=np.uint8)
    if not outline:
        return Image.fromarray(np.dstack([rgb_u8, mask]), "RGBA")
    from PIL import ImageColor

    oc = ImageColor.getrgb(str(outline.get("color") or "#ffffff"))
    ol_rgb = np.asarray(oc[:3], dtype=np.float32)
    stroke_n = max(1, round(float(outline.get("width") or 1)))
    dil = _dilate_mask(mask, stroke_n)
    stroke = (
        np.clip(dil.astype(np.int16) - mask.astype(np.int16), 0, 255).astype(
            np.float32
        )
        / 255.0
    )
    fg_a = mask.astype(np.float32) / 255.0
    out_a = fg_a + stroke * (1.0 - fg_a)
    rgb_f = rgb_u8.astype(np.float32)
    rgb_out = (
        rgb_f * fg_a[..., None]
        + ol_rgb[None, None, :] * (stroke * (1.0 - fg_a))[..., None]
    ) / np.maximum(out_a[..., None], 1e-6)
    rgba = np.dstack([np.clip(rgb_out, 0.0, 255.0), out_a * 255.0])
    return Image.fromarray(np.round(rgba).astype(np.uint8), "RGBA")


def _write_image_file(
    img: Image.Image, path: Path, *, fmt: str = "PNG", **save_kw: Any
) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            img.save(tmp, format=fmt, **save_kw)
            os.replace(tmp, path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    except OSError as e:
        raise MatteError(
            "OUTPUT_INVALID",
            f"抠像输出写入失败：{path}（{str(e)[:160]}）",
            hint="检查输出目录是否存在/可写",
        ) from e


def _copy_file_to(src: Path, dst: Path) -> None:
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        try:
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    except OSError as e:
        raise MatteError(
            "OUTPUT_INVALID",
            f"抠像输出写入失败：{dst}（{str(e)[:160]}）",
            hint="检查输出目录是否存在/可写",
        ) from e


def _build_image_preview(
    rgb_img: Image.Image,
    alpha_u8: np.ndarray,
    *,
    coverage: float,
    cov_stats: dict[str, float],
    target_label: str | None,
    target_mode: str,
    provider: str,
    warnings: list[dict[str, str]],
    prompt: str | None,
) -> Image.Image:
    w, h = rgb_img.size
    tw = min(PREVIEW_THUMB_W, w)
    th = max(2, round(h * tw / max(1, w)))
    rgb_t = rgb_img.resize((tw, th), Image.Resampling.LANCZOS)
    alpha_t = Image.fromarray(alpha_u8, "L").resize((tw, th), Image.Resampling.LANCZOS)
    return build_preview_sheet(
        [{"t": 0.0, "coverage": coverage, "rgb": rgb_t, "alpha_img": alpha_t}],
        target=target_label,
        target_mode=target_mode,
        model=MODELS["isnet"].name,
        provider=provider,
        coverage=cov_stats,
        warnings=warnings,
        prompt=prompt,
    )


def _image_prompt_trackings(
    source: Path,
    rgb_img: Image.Image,
    *,
    w: int,
    h: int,
    tlist: list[str],
    elist: list[str],
    tokenizer: Any,
    clipseg_sess: Any,
    status: Callable[[str], None] | None,
) -> dict[str, Any]:
    """单张图片的 CLIPSeg 定位（复用视频的 tracking 结构，关键帧仅 1 张）。"""
    keep_prompts = [(t, prompt_for_target(t)) for t in tlist]
    excl_prompts = [(x, prompt_for_target(x)) for x in elist]
    prompt_cache: dict[str, dict[str, Any]] = {}

    def _track(p: str) -> dict[str, Any]:
        if p not in prompt_cache:
            if status is not None:
                status(f"CLIPSeg 定位目标「{p}」（单张图片）…")
            prompt_cache[p] = _target_tracking_plan(
                source,
                w,
                h,
                float(CLIP_KEYFRAME_FPS),
                prompt=p,
                tokenizer=tokenizer,
                clipseg_sess=clipseg_sess,
                status=status,
                kf_imgs=[rgb_img],
            )
        return prompt_cache[p]

    prompts_out: list[str] = []
    excl_prompts_out: list[str] = []
    keep_trackings: list[dict[str, Any]] = []
    exclude_trackings: list[dict[str, Any]] = []
    warnings_pre: list[dict[str, str]] = []
    missing_keep: list[tuple[str, dict[str, Any]]] = []
    match_count = 0
    for t, p in keep_prompts:
        if p not in prompts_out:
            prompts_out.append(p)
        tr = _track(p)
        peak = float(tr.get("peak") or 0.0)
        if peak < TARGET_MIN_PEAK:
            missing_keep.append((t, tr))
        else:
            keep_trackings.append(tr)
            mc = tr.get("match_count")
            if mc is None:
                mc = len(tr.get("best_candidates") or [])
            match_count = max(match_count, int(mc))
    if missing_keep and not keep_trackings:
        _first_t, first_tr = missing_keep[0]
        missing_names = "、".join(t for t, _ in missing_keep)
        peak_min = min(float(tr.get("peak") or 0.0) for _, tr in missing_keep)
        raise MatteError(
            "TARGET_NOT_FOUND",
            f"目标「{missing_names}」定位置信度不足（峰值 {peak_min:.2f} < {TARGET_MIN_PEAK}）",
            hint=(
                "换更具体/常见的英文描述（如 \"white flowers on the desk\"、\"a red apple\"）；"
                "或省略 --target 先看自动主体是否能抠到；不会静默改用自动主体"
            ),
            candidates=list(first_tr.get("best_candidates") or []),
        )
    if missing_keep and keep_trackings:
        miss_names = "、".join(t for t, _ in missing_keep)
        warnings_pre.append(
            {
                "code": "TARGET_PARTIAL_MISSING",
                "message": f"部分目标未定位到：{miss_names}（这些目标不会出现在蒙版里）",
            }
        )
    for x, p in excl_prompts:
        if p not in excl_prompts_out:
            excl_prompts_out.append(p)
        tr = _track(p)
        peak = float(tr.get("peak") or 0.0)
        if peak < TARGET_MIN_PEAK:
            warnings_pre.append(
                {
                    "code": "EXCLUDE_NOT_FOUND",
                    "message": f"排除目标「{x}」未定位到（峰值 {peak:.2f}），已忽略该排除项",
                }
            )
        else:
            exclude_trackings.append(tr)
    return {
        "prompts_out": prompts_out,
        "excl_prompts_out": excl_prompts_out,
        "keep_trackings": keep_trackings,
        "exclude_trackings": exclude_trackings,
        "warnings_pre": warnings_pre,
        "match_count": match_count,
    }


def generate_image_matte(
    ws: Workspace,
    *,
    ref: str,
    target: str | None = None,
    targets: list[str] | None = None,
    exclude: list[str] | None = None,
    model: str = "auto",
    device: str = "auto",
    force: bool = False,
    status: Callable[[str], None] | None = None,
    start: float = 0.0,
    end: float | None = None,
    preview_video: bool = False,
    feather: float = 0.0,
    outline: Any = None,
    image_out: str | Path | None = None,
) -> dict[str, Any]:
    """单张图片抠像：不走 prep/视频解码，直接输出 RGBA PNG（原图 RGB + alpha 蒙版）。"""
    t_start = time.monotonic()
    ws.ensure()
    bad_params: list[str] = []
    if start not in (0, 0.0) or end is not None:
        bad_params.append("--start/--end")
    if preview_video:
        bad_params.append("--preview-video")
    if bad_params:
        raise MatteError(
            "PARAM_INVALID",
            f"图片输入不支持视频专用参数：{'、'.join(bad_params)}（图片是静态单帧，没有时间轴/动态预览）",
            hint="图片输入直接输出 RGBA 透明底 PNG：cutlens matte photo.jpg -w ws -o cutout.png",
        )
    norm_model = (
        MODEL_ALIASES.get(model.strip().lower(), "") if isinstance(model, str) else ""
    )
    if not norm_model:
        raise MatteError("MODEL_INVALID", f"不支持的模型：{model}（只支持 auto/isnet）")
    try:
        tlist = _targets_from_args(target, targets)
        elist = _clean_target_entries(exclude, "exclude")
    except ValueError as e:
        raise MatteError("PARAM_INVALID", str(e)) from e
    feather_v, outline_v = _image_validate_effects(feather, outline)
    out_path: Path | None = None
    if image_out is not None:
        out_path = Path(image_out)
        if out_path.exists() and out_path.is_dir():
            raise MatteError(
                "OUTPUT_INVALID",
                f"图片抠像输出需要 .png 文件路径，不是目录：{out_path}",
                hint="例如 -o cutout.png",
            )
        if out_path.suffix.lower() != ".png":
            raise MatteError(
                "OUTPUT_INVALID",
                f"图片抠像输出只支持 .png（当前 {out_path.suffix or '(无后缀)'}）；"
                ".jpg 等格式没有透明通道",
                hint="把 -o 改成 .png 路径，例如 -o cutout.png",
            )
    src, rgb_img = resolve_image_source(ref)
    source = src.path
    w, h = src.width, src.height
    work_w, work_h = image_matte_geometry(w, h)
    work_img = (
        rgb_img
        if (work_w, work_h) == (w, h)
        else rgb_img.resize((work_w, work_h), Image.Resampling.LANCZOS)
    )
    effects = _image_effects_dict(feather_v, outline_v)

    if not force:
        hit = _load_image_cache(
            ws,
            image_id=src.image_id,
            source=source,
            width=w,
            height=h,
            tlist=tlist,
            elist=elist,
            model=norm_model,
        )
        if hit is not None:
            _mid, mdir, manifest = hit
            alpha_file = mdir / str(manifest.get("alpha_file") or "alpha.png")
            cutout_file = mdir / str(manifest.get("cutout_file") or "cutout.png")
            preview_file = mdir / str(manifest.get("preview_file") or "preview.jpg")
            with Image.open(alpha_file) as aim:
                alpha_u8 = np.asarray(aim.convert("L"), dtype=np.uint8)
            if not preview_file.is_file():
                cov_prev = float((alpha_u8 > 127).mean())
                cov_r = round(cov_prev, 6)
                cov_stats_prev = manifest.get("coverage") or {
                    "mean": cov_r,
                    "min": cov_r,
                    "max": cov_r,
                }
                prev_img = _build_image_preview(
                    rgb_img,
                    alpha_u8,
                    coverage=cov_prev,
                    cov_stats=cov_stats_prev,
                    target_label=matte_target_label(tlist) if tlist else None,
                    target_mode="specified" if tlist else "auto",
                    provider=str(manifest.get("provider") or ""),
                    warnings=list(manifest.get("warnings") or []),
                    prompt=manifest.get("prompt"),
                )
                _write_image_file(prev_img, preview_file, fmt="JPEG", quality=90)
            if manifest.get("cutout_effects") != effects or not cutout_file.is_file():
                cutout_img = render_image_cutout(
                    rgb_img, alpha_u8, feather=feather_v, outline=outline_v
                )
                _write_image_file(cutout_img, cutout_file, fmt="PNG")
                manifest = dict(manifest)
                manifest["cutout_effects"] = effects
                (mdir / "manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            final_out = out_path if out_path is not None else cutout_file
            if out_path is not None and out_path.resolve() != cutout_file.resolve():
                _copy_file_to(cutout_file, out_path)
            return _image_result_from_manifest(
                ws, mdir, manifest, cached=True, image_out_path=final_out
            )

    isnet_paths = ensure_model("isnet", on_status=status)
    isnet_sess, provider, ort_version = _create_isnet_session(
        isnet_paths["model"], device=device
    )
    keep_prompts = [(t, prompt_for_target(t)) for t in tlist]
    excl_prompts = [(x, prompt_for_target(x)) for x in elist]
    prompts_out: list[str] = []
    excl_prompts_out: list[str] = []
    keep_trackings: list[dict[str, Any]] = []
    exclude_trackings: list[dict[str, Any]] = []
    warnings_pre: list[dict[str, str]] = []
    match_count = 0
    if keep_prompts or excl_prompts:
        clip_paths = ensure_model("clipseg", on_status=status)
        tokenizer = _make_tokenizer(clip_paths["tokenizer"])
        clipseg_sess, _, _ = _create_clipseg_session(clip_paths["model"])
        tr_info = _image_prompt_trackings(
            source,
            work_img,
            w=work_w,
            h=work_h,
            tlist=tlist,
            elist=elist,
            tokenizer=tokenizer,
            clipseg_sess=clipseg_sess,
            status=status,
        )
        prompts_out = tr_info["prompts_out"]
        excl_prompts_out = tr_info["excl_prompts_out"]
        keep_trackings = tr_info["keep_trackings"]
        exclude_trackings = tr_info["exclude_trackings"]
        warnings_pre = tr_info["warnings_pre"]
        match_count = int(tr_info["match_count"])
    prompt = prompts_out[0] if len(prompts_out) == 1 else None
    target_label = matte_target_label(tlist) if tlist else None

    isnet_frames = 0
    clip_fallback_frames = 0
    if tlist:
        keep_alphas: list[np.ndarray] = []
        any_isnet = False
        for tr in keep_trackings:
            a, used_isnet = _alpha_from_tracking(
                0.0, work_img, w=work_w, h=work_h, tracking=tr, isnet_sess=isnet_sess
            )
            keep_alphas.append(a)
            any_isnet = any_isnet or used_isnet
        if keep_alphas:
            alpha = np.maximum.reduce(keep_alphas)
        else:
            alpha = np.zeros((work_h, work_w), dtype=np.float32)
        if any_isnet:
            isnet_frames = 1
        else:
            clip_fallback_frames = 1
    else:
        raw = _isnet_predict(isnet_sess, work_img)
        alpha = _remap_alpha(raw)
        isnet_frames = 1
    if exclude_trackings:
        excl_alphas: list[np.ndarray] = []
        for tr in exclude_trackings:
            ea, _ = _alpha_from_tracking(
                0.0, work_img, w=work_w, h=work_h, tracking=tr, isnet_sess=isnet_sess
            )
            excl_alphas.append(ea)
        alpha = np.clip(alpha - np.maximum.reduce(excl_alphas), 0.0, 1.0)
    work_a_u8 = (np.clip(alpha, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if (work_w, work_h) != (w, h):
        alpha_u8 = np.asarray(
            Image.fromarray(work_a_u8, "L").resize(
                (w, h), Image.Resampling.LANCZOS
            ),
            dtype=np.uint8,
        )
    else:
        alpha_u8 = work_a_u8
    cov = float((alpha_u8 > 127).mean())
    if tlist:
        if cov < 0.0005:
            raise MatteError(
                "TARGET_NOT_FOUND",
                f"目标「{target_label}」未检出（覆盖 {cov * 100:.2f}%）",
                hint="目标可能太小/被遮挡/描述不准；换英文更具体描述，或省略 --target 用自动主体",
                candidates=(
                    list(keep_trackings[0].get("best_candidates") or [])
                    if keep_trackings
                    else []
                ),
            )
    elif cov < 0.001:
        raise MatteError(
            "EMPTY_MATTE",
            f"自动主体蒙版几乎为空（覆盖 {cov * 100:.2f}%）",
            hint="图片可能过暗/主体不明显/背景太杂；可传 --target 明确目标",
        )
    cov_r = round(cov, 6)
    cov_stats = {"mean": cov_r, "min": cov_r, "max": cov_r}
    warnings: list[dict[str, str]] = list(warnings_pre)
    if cov < 0.01:
        warnings.append(
            {
                "code": "LOW_COVERAGE",
                "message": f"覆盖仅 {cov * 100:.2f}%，确认目标是否太小/未被抠到",
            }
        )
    if cov > 0.70 or cov > 0.98:
        warnings.append(
            {
                "code": "HIGH_COVERAGE",
                "message": "蒙版覆盖过高，可能整张图被选中/背景未去掉",
            }
        )
    if tlist:
        ambiguous = any(
            int(tr.get("multi_frames") or 0) >= 1 for tr in keep_trackings
        ) or (match_count >= 2 and len(keep_trackings) >= 2)
        if ambiguous:
            warnings.append(
                {
                    "code": "TARGET_AMBIGUOUS",
                    "message": "图中出现多个同类候选，每个目标当前只保留最匹配的一个（目标可写更具体）",
                }
            )
    preview = _build_image_preview(
        work_img,
        work_a_u8,
        coverage=cov,
        cov_stats=cov_stats,
        target_label=target_label,
        target_mode="specified" if tlist else "auto",
        provider=provider,
        warnings=warnings,
        prompt=prompt,
    )
    cutout_img = render_image_cutout(
        rgb_img, alpha_u8, feather=feather_v, outline=outline_v
    )
    st = source.stat()
    parent = matte_dirs(ws)
    parent.mkdir(parents=True, exist_ok=True)
    mid = build_image_matte_id(
        image_id=src.image_id,
        source=source,
        width=w,
        height=h,
        targets=tlist,
        exclude=elist,
        model=norm_model,
    )
    mdir = parent / mid
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{mid}.", dir=str(parent)))
    uses_text = bool(keep_prompts or excl_prompts)
    try:
        Image.fromarray(alpha_u8, "L").save(tmp_dir / "alpha.png", format="PNG")
        cutout_img.save(tmp_dir / "cutout.png", format="PNG")
        preview.save(tmp_dir / "preview.jpg", format="JPEG", quality=90)
        manifest: dict[str, Any] = {
            "schema_version": MATTE_SCHEMA_VERSION,
            "cache_version": CACHE_VERSION,
            "matte_id": mid,
            "source_kind": "image",
            "image_id": src.image_id,
            "source": {
                "path": str(source),
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
            },
            "target": tlist[0] if len(tlist) == 1 else None,
            "targets": tlist,
            "exclude": elist,
            "target_mode": "specified" if tlist else "auto",
            "prompt": prompt,
            "prompts": prompts_out,
            "prompts_exclude": excl_prompts_out,
            "model": MODELS["isnet"].name,
            "model_sha256": MODELS["isnet"].files["model"].sha256,
            "model_license": MODELS["isnet"].license,
            "text_model": MODELS["clipseg"].name if uses_text else None,
            "text_model_sha256": (
                MODELS["clipseg"].files["model"].sha256 if uses_text else None
            ),
            "provider": provider,
            "ort_version": ort_version,
            "width": w,
            "height": h,
            "frames": 1,
            "alpha_file": "alpha.png",
            "preview_file": "preview.jpg",
            "cutout_file": "cutout.png",
            "cutout_effects": effects,
            "coverage_definition": "fraction of pixels with alpha > 0.5",
            "coverage": cov_stats,
            "match_count": match_count,
            "refine": {
                "isnet_frames": isnet_frames,
                "clipseg_fallback_frames": clip_fallback_frames,
                "alpha_low": ALPHA_LOW,
                "alpha_high": ALPHA_HIGH,
            },
            "warnings": warnings,
            "needs_review": bool(warnings),
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "samples": [{"t": 0.0, "coverage": round(cov, 4)}],
        }
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if mdir.exists():
            shutil.rmtree(mdir)
        os.replace(tmp_dir, mdir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    cache_cutout = mdir / "cutout.png"
    if out_path is not None and out_path.resolve() != cache_cutout.resolve():
        _write_image_file(cutout_img, out_path, fmt="PNG")
    final_manifest = _load_manifest(mdir)
    assert final_manifest is not None
    final_out = out_path if out_path is not None else cache_cutout
    return _image_result_from_manifest(
        ws, mdir, final_manifest, cached=False, image_out_path=final_out
    )


def generate_matte(
    ws: Workspace,
    *,
    ref: str,
    target: str | None = None,
    targets: list[str] | None = None,
    exclude: list[str] | None = None,
    model: str = "auto",
    device: str = "auto",
    force: bool = False,
    status: Callable[[str], None] | None = None,
    start: float = 0.0,
    end: float | None = None,
    preview_video: bool = False,
    feather: float = 0.0,
    outline: Any = None,
    image_out: str | Path | None = None,
) -> dict[str, Any]:
    """生成（或复用）抠像蒙版：视频缓存 alpha.mp4；图片（jpg/jpeg/png/webp/bmp）直接输出 RGBA PNG。"""
    if is_image_ref(ref):
        return generate_image_matte(
            ws,
            ref=ref,
            target=target,
            targets=targets,
            exclude=exclude,
            model=model,
            device=device,
            force=force,
            status=status,
            start=start,
            end=end,
            preview_video=preview_video,
            feather=feather,
            outline=outline,
            image_out=image_out,
        )
    t_start = time.monotonic()
    ws.ensure()
    src = resolve_source(ws, ref)
    source, info = src.path, src.info
    norm_model = (
        MODEL_ALIASES.get(model.strip().lower(), "") if isinstance(model, str) else ""
    )
    if not norm_model:
        raise MatteError("MODEL_INVALID", f"不支持的模型：{model}（只支持 auto/isnet）")
    try:
        tlist = _targets_from_args(target, targets)
        elist = _clean_target_entries(exclude, "exclude")
    except ValueError as e:
        raise MatteError("PARAM_INVALID", str(e)) from e
    dur_total = float(info.duration or 0.0)
    try:
        r_start = float(start or 0.0)
        r_end = dur_total if end is None else min(float(end), dur_total)
    except (TypeError, ValueError) as e:
        raise MatteError("PARAM_INVALID", "时间范围 start/end 必须是数字（秒）") from e
    if not (math.isfinite(r_start) and math.isfinite(r_end)):
        raise MatteError("PARAM_INVALID", "时间范围 start/end 必须是有限数字")
    if r_start < 0:
        raise MatteError("PARAM_INVALID", f"start 不能为负：{r_start:g}")
    if dur_total > 0 and r_start >= dur_total:
        raise MatteError(
            "PARAM_INVALID",
            f"start={r_start:g}s 超出源视频时长 {dur_total:.3f}s",
            hint="--start/--end 单位为秒，需 0 ≤ start < end ≤ 源时长",
        )
    if r_end <= r_start:
        raise MatteError(
            "PARAM_INVALID",
            f"时间范围无效：start={r_start:g}s end={r_end:g}s（源时长 {dur_total:.3f}s）",
            hint="需 0 ≤ start < end ≤ 源时长；end 省略表示到片尾",
        )
    if r_start <= 0.0005 and r_end >= dur_total - 0.0005:
        r_start = 0.0
        r_end = dur_total
    range_len = max(0.001, r_end - r_start)
    full_range = r_start <= 0.0 and r_end >= dur_total - 0.0005
    w, h, fps = matte_geometry(info)
    mid = build_matte_id(
        video_id=src.video_id,
        source=source,
        info=info,
        targets=tlist,
        exclude=elist,
        model=norm_model,
        start=r_start,
        end=None if full_range else r_end,
    )
    mdir = matte_dirs(ws) / mid
    if not force:
        cached = resolve_matte(
            ws,
            video_id=src.video_id,
            source=source,
            info=info,
            targets=tlist,
            exclude=elist,
            model=norm_model,
            start=r_start,
            end=None if full_range else r_end,
        )
        if cached is not None:
            if preview_video:
                c_manifest = _load_manifest(Path(str(cached["matte_dir"])))
                if c_manifest is not None:
                    c_manifest = ensure_preview_video(
                        Path(str(cached["matte_dir"])), c_manifest, source
                    )
                    cached = _result_from_manifest(
                        ws, Path(str(cached["matte_dir"])), c_manifest, cached=True
                    )
            return cached

    isnet_paths = ensure_model("isnet", on_status=status)
    isnet_sess, provider, ort_version = _create_isnet_session(
        isnet_paths["model"], device=device
    )
    keep_prompts: list[tuple[str, str]] = [
        (t, prompt_for_target(t)) for t in tlist
    ]
    excl_prompts: list[tuple[str, str]] = [
        (x, prompt_for_target(x)) for x in elist
    ]
    prompt: str | None = None
    prompts_out: list[str] = []
    excl_prompts_out: list[str] = []
    tokenizer = None
    clipseg_sess = None
    keep_trackings: list[dict[str, Any]] = []
    exclude_trackings: list[dict[str, Any]] = []
    warnings_pre: list[dict[str, str]] = []
    missing_keep: list[tuple[str, dict[str, Any]]] = []
    match_count = 0
    if keep_prompts or excl_prompts:
        clip_paths = ensure_model("clipseg", on_status=status)
        tokenizer = _make_tokenizer(clip_paths["tokenizer"])
        clipseg_sess, _, _ = _create_clipseg_session(clip_paths["model"])
        kf_imgs = _extract_rgb_frame(
            source, w, h, fps, start=r_start, duration=range_len
        )
        prompt_cache: dict[str, dict[str, Any]] = {}

        def _track(p: str) -> dict[str, Any]:
            if p not in prompt_cache:
                if status is not None:
                    status(f"CLIPSeg 定位目标「{p}」（关键帧 {len(kf_imgs)} 张）…")
                prompt_cache[p] = _target_tracking_plan(
                    source,
                    w,
                    h,
                    fps,
                    prompt=p,
                    tokenizer=tokenizer,
                    clipseg_sess=clipseg_sess,
                    status=status,
                    kf_imgs=kf_imgs,
                )
            return prompt_cache[p]

        for t, p in keep_prompts:
            if p not in prompts_out:
                prompts_out.append(p)
            tr = _track(p)
            peak = float(tr.get("peak") or 0.0)
            if peak < TARGET_MIN_PEAK:
                missing_keep.append((t, tr))
            else:
                keep_trackings.append(tr)
                mc = tr.get("match_count")
                if mc is None:
                    mc = len(tr.get("best_candidates") or [])
                match_count = max(match_count, int(mc))
        if missing_keep and not keep_trackings:
            _first_t, first_tr = missing_keep[0]
            missing_names = "、".join(t for t, _ in missing_keep)
            peak_min = min(float(tr.get("peak") or 0.0) for _, tr in missing_keep)
            raise MatteError(
                "TARGET_NOT_FOUND",
                f"目标「{missing_names}」定位置信度不足（峰值 {peak_min:.2f} < {TARGET_MIN_PEAK}）",
                hint=(
                    "换更具体/常见的英文描述（如 \"white flowers on the desk\"、\"a red apple\"）；"
                    "或省略 --target 先看自动主体是否能抠到；不会静默改用自动主体"
                ),
                candidates=list(first_tr.get("best_candidates") or []),
            )
        if missing_keep and keep_trackings:
            miss_names = "、".join(t for t, _ in missing_keep)
            warnings_pre.append(
                {
                    "code": "TARGET_PARTIAL_MISSING",
                    "message": f"部分目标未定位到：{miss_names}（这些目标不会出现在蒙版里）",
                }
            )
        for x, p in excl_prompts:
            if p not in excl_prompts_out:
                excl_prompts_out.append(p)
            tr = _track(p)
            peak = float(tr.get("peak") or 0.0)
            if peak < TARGET_MIN_PEAK:
                warnings_pre.append(
                    {
                        "code": "EXCLUDE_NOT_FOUND",
                        "message": f"排除目标「{x}」未定位到（峰值 {peak:.2f}），已忽略该排除项",
                    }
                )
            else:
                exclude_trackings.append(tr)
    prompt = prompts_out[0] if len(prompts_out) == 1 else None

    st = source.stat()
    parent = matte_dirs(ws)
    parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{mid}.", dir=str(parent)))
    try:
        alpha_tmp = tmp_dir / "alpha.mp4"
        target_label = matte_target_label(tlist) if tlist else None
        proc_info = _process_frames(
            source,
            w=w,
            h=h,
            fps=fps,
            target=target_label,
            isnet_sess=isnet_sess,
            tracking=None,
            trackings=keep_trackings,
            exclude_trackings=exclude_trackings,
            alpha_path=alpha_tmp,
            status=status,
            source_start=r_start,
            duration_hint=range_len,
        )
        cov_stats = proc_info["coverage"]
        if tlist:
            if cov_stats["mean"] < 0.0005:
                raise MatteError(
                    "TARGET_NOT_FOUND",
                    f"目标「{target_label}」未检出（平均覆盖 {cov_stats['mean'] * 100:.2f}%）",
                    hint="目标可能太小/被遮挡/描述不准；换英文更具体描述，或省略 --target 用自动主体",
                    candidates=(
                        list(keep_trackings[0].get("best_candidates") or [])
                        if keep_trackings
                        else []
                    ),
                )
        elif cov_stats["mean"] < 0.001:
            raise MatteError(
                "EMPTY_MATTE",
                f"自动主体蒙版几乎为空（平均覆盖 {cov_stats['mean'] * 100:.2f}%）",
                hint="素材可能过暗/纹理过少；可传 --target 明确目标",
            )
        samples = _build_samples_from_candidates(proc_info, w=w, h=h)
        warnings: list[dict[str, str]] = list(warnings_pre)
        if cov_stats["mean"] < 0.01:
            warnings.append(
                {
                    "code": "LOW_COVERAGE",
                    "message": f"平均覆盖仅 {cov_stats['mean'] * 100:.2f}%，确认目标是否太小/未被抠到",
                }
            )
        if cov_stats["mean"] > 0.70 or cov_stats["max"] > 0.98:
            warnings.append(
                {
                    "code": "HIGH_COVERAGE",
                    "message": "蒙版覆盖过高，可能整帧被选中/背景未去掉",
                }
            )
        if tlist:
            if proc_info["empty_frames"] > 0:
                warnings.append(
                    {
                        "code": "TARGET_EMPTY_FRAMES",
                        "message": (
                            f"{proc_info['empty_frames']}/{proc_info['frames']} 帧未检出目标"
                            "（目标可能离开画面/被遮挡/被排除），这些帧蒙版为空"
                        ),
                    }
                )
            frames = proc_info["frames"]
            if (
                frames >= 4
                and cov_stats["mean"] > 0.005
                and cov_stats["max"] - cov_stats["min"] > 0.30
                and cov_stats["max"] > 2.5 * max(1e-6, cov_stats["mean"])
            ):
                warnings.append(
                    {
                        "code": "TEMPORAL_FLICKER",
                        "message": (
                            f"逐帧覆盖波动较大（{cov_stats['min'] * 100:.1f}%–"
                            f"{cov_stats['max'] * 100:.1f}%），建议看预览确认边缘/遮挡"
                        ),
                    }
                )
            ambiguous = any(
                int(tr.get("kf_count") or 0) >= 2
                and int(tr.get("multi_frames") or 0)
                >= max(1, int(tr.get("kf_count") or 0) // 3)
                for tr in keep_trackings
            )
            if ambiguous or (match_count >= 2 and len(keep_trackings) >= 2):
                warnings.append(
                    {
                        "code": "TARGET_AMBIGUOUS",
                        "message": "多帧/多目标出现多个同类候选，每个目标当前只保留最匹配的一个（目标可写更具体）",
                    }
                )
        preview = build_preview_sheet(
            samples,
            target=target_label,
            target_mode="specified" if tlist else "auto",
            model=MODELS["isnet"].name,
            provider=provider,
            coverage=cov_stats,
            warnings=warnings,
            prompt=prompt,
        )
        preview_tmp = tmp_dir / "preview.jpg"
        preview.save(preview_tmp, quality=90)
        uses_text = bool(keep_prompts or excl_prompts)
        manifest: dict[str, Any] = {
            "schema_version": MATTE_SCHEMA_VERSION,
            "cache_version": CACHE_VERSION,
            "matte_id": mid,
            "video_id": src.video_id,
            "source": {
                "path": str(source),
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
            },
            "source_range": {
                "start": round(r_start, 3),
                "end": round(r_end, 3),
            },
            "target": tlist[0] if len(tlist) == 1 else None,
            "targets": tlist,
            "exclude": elist,
            "target_mode": "specified" if tlist else "auto",
            "prompt": prompt,
            "prompts": prompts_out,
            "prompts_exclude": excl_prompts_out,
            "model": MODELS["isnet"].name,
            "model_sha256": MODELS["isnet"].files["model"].sha256,
            "model_license": MODELS["isnet"].license,
            "text_model": MODELS["clipseg"].name if uses_text else None,
            "text_model_sha256": (
                MODELS["clipseg"].files["model"].sha256 if uses_text else None
            ),
            "provider": provider,
            "ort_version": ort_version,
            "width": w,
            "height": h,
            "fps": fps,
            "duration": round(info.duration, 3),
            "frames": proc_info["frames"],
            "alpha_file": "alpha.mp4",
            "preview_file": "preview.jpg",
            "coverage_definition": "fraction of pixels with alpha > 0.5",
            "coverage": cov_stats,
            "empty_frames": proc_info["empty_frames"],
            "match_count": match_count,
            "refine": {
                "isnet_frames": proc_info["isnet_frames"],
                "clipseg_fallback_frames": proc_info["clip_fallback_frames"],
                "temporal_smooth": TEMPORAL_SMOOTH,
                "alpha_low": ALPHA_LOW,
                "alpha_high": ALPHA_HIGH,
            },
            "warnings": warnings,
            "needs_review": bool(warnings),
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "samples": [
                {"t": round(float(s["t"]), 3), "coverage": round(float(s["coverage"]), 4)}
                for s in samples
            ],
        }
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if mdir.exists():
            shutil.rmtree(mdir)
        os.replace(tmp_dir, mdir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    final_manifest = _load_manifest(mdir)
    assert final_manifest is not None
    if preview_video:
        final_manifest = ensure_preview_video(mdir, final_manifest, source)
    return _result_from_manifest(ws, mdir, final_manifest, cached=False)
