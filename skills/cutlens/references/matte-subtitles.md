# 抠蒙版（matte）与字幕（subtitles）

## 抠蒙版（matte：视频蒙版缓存 / 图片直接 RGBA PNG）

预览图只在需确认目标/边缘时读：

```bash
uv run --no-sync python -m cutlens matte <视频或video_id> -w ws [--target "white flowers on the desk"] [--exclude "x"] [-o out] [--background color|img|vid|transparent] [--transparent] [--feather N] [--outline W] [--outline-color C] [--ranges "0-2,4-6"] [--hide "1.2-1.6"] [--start S] [--end E] [--preview-video] [--mask-out mask.mp4] [--model auto|isnet] [--device auto|dml|cpu] [--force] [--json]
```

- 省略 `--target` 抠自动主体（ISNet ~88MB）；传 `--target` 用 CLIPSeg 文本定位（~545MB CPU）+ ISNet 精修。**不要框选/给坐标**，写自然语言英文短语；多个 `-t` 取并集，`-x` 排除。
- `preview_path` 为「原图｜alpha｜棋盘格合成」拼图；`warnings`：`LOW_COVERAGE/TARGET_EMPTY_FRAMES/TARGET_AMBIGUOUS/TARGET_PARTIAL_MISSING/EXCLUDE_NOT_FOUND`；`needs_review=true` 要复核；逐帧闪烁用 `--preview-video`（`preview_video_path`）。`TARGET_NOT_FOUND` 不静默回退。`--start S --end E` 只抠该段。
- 出片默认其余变黑；渲染期效果不重算蒙版：`--feather 4`、`--outline 3 --outline-color "#ffcc00"`、`--ranges "0.5-2.5"`（窗外恢复原片）、`--hide "1.2-1.6"`（隐藏目标显示背景；相对段起点，hide 优先）、`--background`（颜色/图/视频/`transparent`）。
- 透明导出只支持 `-o .mov`（ProRes 4444 alpha）或 `-o .webm`（VP9 alpha），仅单段直出：无转场/effects/BGM，`fade_in=black_head=fade_out=black_tail=0`；`.mp4` 报 `OUTPUT_INVALID`。`--mask-out mask.mp4` 另存蒙版。
- 写进 plan 段：`"matte": "水果"` 或对象 `{"target","targets","exclude","background","model","feather","outline":{"width","color"},"ranges","hide"}`。`render` 只读缓存：缺蒙版提前报错并给重跑命令（`--dry-run` 也检查）。缓存 `ws/mattes/<id>/{alpha.mp4,manifest.json,preview.jpg[,preview.mp4]}`，换效果/复剪不重算。
- 限制：同段 `matte` 与 `effects` 互斥、`matte` 段不参与相邻重叠（lint R9）；透明导出另不支持重叠/转场/effects/BGM/四头尾字段，违规在 dry-run/渲染报错（lint 不查）；违者中文 `PlanError`。`render --dry-run` 不写出片，成功留 plan 快照。
- 依赖 `uv sync --extra matte`；模型缓存 `~/.cache/cutlens/models/`；`bill/scorecard` 不把抠像算 token。
- 错误：`matte --json` 失败也单行 `{ok:false,error:{code,message,hint,candidates?}}`，退出 1（`--model` 非法 `MODEL_INVALID` 退出 2）。常见码 `TARGET_NOT_FOUND/SOURCE_NOT_FOUND/MODEL_DOWNLOAD_FAILED/PARAM_INVALID/OUTPUT_INVALID/BACKGROUND_INVALID/PREVIEW_VIDEO_FAILED`。

### 图片输入（直接 RGBA PNG，无需 prep）

```bash
uv run --no-sync python -m cutlens matte photo.jpg -w ws -o cutout.png
uv run --no-sync python -m cutlens matte photo.jpg -w ws -t "person" -x "hat" --feather 2 --outline 3 --outline-color "#ffcc00" --json
```

- 支持 `jpg/jpeg/png/webp/bmp`（按后缀，不查索引/不 prep）；EXIF 自动摆正。不支持的格式报 `IMAGE_FORMAT_UNSUPPORTED`；缺文件 `SOURCE_NOT_FOUND`；损坏 `IMAGE_DECODE_FAILED`。
- `-t`/`-x`/`--feather`/`--outline`/`--outline-color` 同视频，作用于 cutout。输出 **RGBA PNG**（RGB=原图像素，alpha=蒙版）。`-o/--out/--image-out` 只接受 `.png`（非 `.png` → `OUTPUT_INVALID`）；省略写 `<ws>/mattes/<id>/cutout.png`，JSON `image_out` 返回。
- 缓存 `<ws>/mattes/<id>/{alpha.png,cutout.png,preview.jpg,manifest.json}`；改 `--feather/--outline` 命中缓存只重渲 cutout，`--force` 才重算蒙版。
- 内部推理长边 ≤1280 等比缩小，结果 LANCZOS 放大回原图分辨率；`coverage` 按 alpha>127 比例。
- 视频专用参数对图片报 `PARAM_INVALID`：`--start/--end`、`--ranges`、`--hide`、`--preview-video`、`--mask-out`、非默认的 `--background/--transparent`。
- JSON 含 `source_kind:"image",image_out,mask_path,preview_path,width,height,coverage,warnings,needs_review,cached,...`；`warnings` 非空则 `needs_review=true`；自动主体覆盖 <0.1% 报 `EMPTY_MATTE`。错误码另有 `IMAGE_FORMAT_UNSUPPORTED/IMAGE_DECODE_FAILED/EMPTY_MATTE/TARGET_NOT_FOUND(candidates?)`。见 `explain matte`。

## 字幕（subtitles，烧录进画面）

只烧录进画面（无外挂/软字幕轨）。仅 `.srt`（UTF-8/UTF-8 BOM/UTF-16/GB18030 自动识别；容错 BOM/CRLF/缺序号/缺空行/HTML 标签/`<br>`）；`.ass` 报 `SUBTITLE_FORMAT_UNSUPPORTED`（样式用 `subtitles.style`）。

三种输入可混用（合并后按 start/end 排序）：

1. CLI `--subtitle subs.srt`（可重复，相对当前目录）；
2. plan 顶层 `"subtitles": "subs.srt"` / `{"file":"subs.srt","cues":[...],"style":{...}}` / `[{"start":0.4,"end":2.2,"text":"第一句"}, ...]`（SRT 相对 plan 目录）；
3. CLI 单句 `--subtitle-text "文案" --subtitle-start 0.4 --subtitle-end 2.2`（三列表个数必须一致，可重复成多句）。

**时间语义：cue 的 start/end 一律是成片秒**，不是源时间。

样式（`subtitles.style`，CLI `--subtitle-*` 覆盖同名项）：`font`（默认找本机中文字体；未知/缺失回退并给 `SUBTITLE_FONT_FALLBACK`，缺字换更全字体、仍缺给 `SUBTITLE_GLYPH_MISSING`）、`size`（默认横 4.5%/竖 5%×画高）、`color`、`outline`/`outline_color`、`shadow`/`shadow_color`/`shadow_opacity`、`position bottom|top|center`、`margin_v`/`margin_h`（默认底横 8%/竖 15%、左右 5%）、`line_height`、`box`/`box_color`/`box_opacity`、`bold`（`italic` 不支持）。

- 自动换行：横 ≤15 字/竖 ≤11 字。`--subtitle-box` 是纯开关（只开不关）。
- `--dry-run` 预检告警：`SUBTITLE_TOO_FAST`、`SUBTITLE_TOO_MANY_LINES`、`SUBTITLE_OVERLAP`、`SUBTITLE_OVERFLOW`、`SUBTITLE_FONT_FALLBACK`、`SUBTITLE_GLYPH_MISSING`、`SUBTITLE_OUT_OF_RANGE`/`SUBTITLE_CLAMPED`/`SUBTITLE_TOO_SHORT`；先按告警修正再出片。`--dry-run` 不写出片/片段，成功后留 plan 快照（`plan_snapshot`）。
- 普通成片与 matte 透明单段直出都支持；出片后按需抽帧核验画面（勿整片逐帧读图）。
- 报告：`--json` 与 `cuts.json.subtitles` 含 `count/rendered/range/files/style/warnings`；`cues` 有逐条起止/行数/文本；`render --json --fields` 只取需要字段（如 `duration,subtitles.count,subtitles.warnings`）。
- 错误码：`SUBTITLE_NOT_FOUND/PARSE_FAILED/FORMAT_UNSUPPORTED/ENCODING_INVALID/EMPTY/TOO_MANY/INVALID/STYLE_INVALID/FONT_NOT_FOUND/BURN_FAILED`；坏配置在编码前失败，不写坏成片。
- 未支持：ASS 透传、逐字动效/花字、从场记/ASR 自动生成 SRT。专题总览见 `explain subtitles`；配乐来源见 `cc0-music.md`。
