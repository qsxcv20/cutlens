# 抠蒙版（matte）与字幕（subtitles）

## 抠蒙版（matte，任意物体；视频蒙版缓存 / 图片直接 RGBA PNG）

先预览再出片（预览图只在需要确认目标/边缘时读）：

```powershell
uv run --no-sync python -m cutlens matte <视频或video_id> -w ws [--target "white flowers on the desk"] --json
```

图片输入（第 15 批，jpg/jpeg/png/webp/bmp，无需 prep/视频）：直接出 RGBA PNG，见下方「图片输入（RGBA PNG）」节。

- 省略 `--target` 抠自动主体（只下 ISNet 约 88MB）；传 `--target` 用 CLIPSeg 定位（约 545MB CPU）+ ISNet 精修。**不要框选/给坐标**，直接写自然语言，建议英文短语，常见中文词会自动转。多个 `--target/-t` 取并集；`--exclude/-x` 从结果减去（也可搭配自动主体）。
- 返回的 `preview_path` 是「原图｜alpha 蒙版｜棋盘格合成」预览拼图（最多 6 行：首/末/min/max 覆盖 + 均布帧）。要确认选对物体、边缘/孔洞/漏帧时读它；`warnings` 看 `LOW_COVERAGE/TARGET_EMPTY_FRAMES/TARGET_AMBIGUOUS/TARGET_PARTIAL_MISSING/EXCLUDE_NOT_FOUND` 等；`needs_review=true` 要复核；`match_count` 多候选数。逐帧闪烁用 `--preview-video`（`preview.mp4`，路径在 `preview_video_path`）。
- target 定位失败返回 `TARGET_NOT_FOUND`（不静默退回自动主体）→ 换更具体的英文描述。`--start S --end E` 只抠源视频该段（缓存按范围）。
- 出片：`matte <视频> -w ws --target "..." [-o out.mp4]`（默认其余变黑）。渲染期效果不重算蒙版：`--feather 4`、`--outline 3 --outline-color "#ffcc00"`、`--ranges "0.5-2.5"`（窗外恢复原片）、`--hide "1.2-1.6"`（隐藏目标显示背景；相对段起点秒，hide 优先）、`--background` 颜色/图片/视频循环/`transparent`。
- 透明导出只支持 `-o .mov`（ProRes 4444 alpha）或 `-o .webm`（VP9 alpha），且只能单段直出（无转场/fade_out/black_tail/BGM）；`.mp4` 会报 `OUTPUT_INVALID`。`--mask-out mask.mp4` 另存蒙版。
- 或写进 plan 段：`"matte": "水果"` / `"matte": {"targets": ["花","相框"], "exclude": ["相框"], "background": "#000000", "feather": 4, "outline": {"width": 3, "color": "#ffcc00"}, "ranges": [[0.5,2.5]], "hide": [[1.2,1.6]]}`。`render` 只读缓存：缺蒙版提前报错并给重跑命令（`--dry-run` 也检查）。缓存 `ws/mattes/<matte_id>/{alpha.mp4,manifest.json,preview.jpg[,preview.mp4]}`，换背景/羽化/描边/时段/复剪不重算。**限制（第 11 批沿用）**：同一段 `matte` 与 `effects` 互斥；`matte` 段不参与相邻重叠转场（前/后段重叠都拒）；透明背景单段直出也不支持重叠/effects/转场/fade_out/black_tail/BGM，均报中文 `PlanError`/lint R9。`render --dry-run` 不写出片，成功后仅在工作区 `<ws>/plans/` 留 plan 快照。
- 错误结构：`matte --json` 失败也 stdout 一行 `{ok:false,error:{code,message,hint,candidates?}}`，退出 1（`--model` 非法 `MODEL_INVALID` 退出 2）。常见码：`TARGET_NOT_FOUND/SOURCE_NOT_FOUND/MODEL_DOWNLOAD_FAILED/PARAM_INVALID/OUTPUT_INVALID/BACKGROUND_INVALID/PREVIEW_VIDEO_FAILED`；图片输入另有 `IMAGE_FORMAT_UNSUPPORTED/IMAGE_DECODE_FAILED/EMPTY_MATTE`（见下节）。
- 需装依赖：`uv sync --extra matte`。模型缓存 `~/.cache/cutlens/models/`（`CUTLENS_MODEL_DIR`/`CUTLENS_MODEL_ENDPOINT` 可改；权重不入仓库）。
- `bill/scorecard` 不把本地抠像算成 token；`scorecard.timing.matte_*` 记耗时/帧数/模型/设备（图片抠像 `frames:1` 也计入台账，0 token）。

### 图片输入（第 15 批：直接出 RGBA PNG，无需 prep）

```powershell
# 自动主体：直接抠出主体，输出原图 RGB + alpha 的 RGBA PNG
uv run --no-sync python -m cutlens matte photo.jpg -w ws -o cutout.png

# 指定目标 + 排除 + 羽化/描边，全部作用在输出的 cutout 上
uv run --no-sync python -m cutlens matte photo.jpg -w ws -t "person" -x "hat" --feather 2 --outline 3 --outline-color "#ffcc00" -o cutout.png

# 省略 -o：默认写 <ws>/mattes/<id>/cutout.png，路径在 JSON 的 image_out 返回
uv run --no-sync python -m cutlens matte photo.jpg -w ws -t "white flowers on the desk" --json
```

- **输入格式**：直接支持 `jpg/jpeg/png/webp/bmp`（按后缀识别文件路径，不查视频索引、不 prep）。不支持的图片后缀（`gif/tif/tiff/heic/heif/avif/svg/ico/jfif/tga/pcx`）报 `IMAGE_FORMAT_UNSUPPORTED`；文件不存在 `SOURCE_NOT_FOUND`；损坏/非有效图片 `IMAGE_DECODE_FAILED`；EXIF 方向自动摆正（`ImageOps.exif_transpose`）。
- **管线**：与视频相同的定位→精修流程，作用在单张图：不传 `-t` 用 ISNet 自动主体（只下 ISNet 约 88MB）；传 `-t` 用 CLIPSeg 文本定位 + ISNet 精修（约 545MB CPU），`-x` 排除从保留结果减去；`--target/-t`、`--exclude/-x` 可重复，推理结果缓存在 `ws/mattes/<id>/alpha.png`。
- **输出**：`-o/--out/--image-out` 只接受 `.png` 路径（不是目录；非 `.png` 报 `OUTPUT_INVALID`，`.jpg` 等无透明通道）；省略 `-o` 写默认 `<ws>/mattes/<id>/cutout.png` 并在 JSON `image_out` 返回。PNG 是 **RGBA**：RGB=原图像素（描边区域为描边色），alpha=蒙版（`--feather` 高斯羽化 sigma 像素、`--outline W` 按整数像素膨胀画外沿描边，与视频渲染期同名效果一致）。`--feather/--outline/--outline-color` 是缓存命中后也能重渲染的「cutout 效果」——换效果不重推理（manifest 记 `cutout_effects`）；`--force` 才重算蒙版。
- **大图**：内部推理按长边 ≤1280 等比缩小（`image_matte_geometry`），alpha 结果再 LANCZOS 放大回**原图分辨率**，输出 `width×height` 为原图尺寸（`coverage` 按放回原图的 alpha>127 比例算）。
- **图片不支持视频专用参数**（报 `PARAM_INVALID`）：`--start/--end`、`--ranges`、`--hide`、`--preview-video`、`--mask-out`、以及非默认的 `--background/--transparent`（默认 `#000000` 允许）；图片是静态单帧，没有时间轴、动态预览或合成背景。`--force`、`--device`、`--model auto`、`--feather`、`--outline`、`--outline-color`、`--target/-t`、`--exclude/-x`、`--json`、`--fields`、`--quiet` 可用。
- **JSON 结果**（`--json` 一行）：`schema_version/ok/cached/source_kind:"image"/matte_id/image_id/target/targets/exclude/target_mode/prompt/prompts/prompts_exclude/model/model_sha256/text_model/provider/ort_version/width/height/frames:1/coverage{mean,min,max}/match_count/refine{isnet_frames,clipseg_fallback_frames,alpha_low,alpha_high}/warnings[]/needs_review/elapsed_s/generation_elapsed_s/matte_dir/mask_path(alpha.png)/image_out/preview_path/manifest_path`；`warnings` 稳定码同视频（`LOW_COVERAGE` 覆盖 <1%、`HIGH_COVERAGE` 覆盖 >70%、`TARGET_AMBIGUOUS` 等），非空则 `needs_review=true`。`preview_path` 是单行三列预览（原图｜alpha｜棋盘格合成）。失败单行错误；`TARGET_NOT_FOUND` 时带 `candidates?`；自动主体覆盖 <0.1% 报 `EMPTY_MATTE`（提示改传 `--target`）。
- **缓存**：`<ws>/mattes/<id>/{alpha.png,cutout.png,preview.jpg,manifest.json}`；`matte_id = sha1("v{CACHE_VERSION}|image|image_id|源文件size:mtime_ns|目标规格|模型sha|原图WxH")[:12]`（目标规格：单目标归一 key；多目标/排除为 `targets:...|exclude:...` 排序归一）。源文件被替换、改目标/排除、改原图尺寸或 `--force` 才重算蒙版；只改 `--feather/--outline` 命中缓存重渲染 cutout。
- **错误码**：`IMAGE_FORMAT_UNSUPPORTED`、`SOURCE_NOT_FOUND`、`IMAGE_DECODE_FAILED`、`TARGET_NOT_FOUND`（带 `candidates?`）、`EMPTY_MATTE`、`PARAM_INVALID`（视频专用参数/参数取值）、`OUTPUT_INVALID`（非 `.png`/目录/写入失败）、`MODEL_INVALID`（`--model` 非 auto/isnet，退出 2）、`MODEL_DOWNLOAD_FAILED`/`MODEL_LOAD_FAILED`（模型缺失/下载失败）；`--json` 结构化、文本走 stderr，退出 1（`MODEL_INVALID` 退出 2）。
- **边界（如实）**：单张静态图、无时间维平滑（视频的 EMA/时域去抖不适用）；`--target` 仍依赖 CLIPSeg 语义，小/遮挡/低对比目标可能只得到粗糙蒙版或定位不到（看 `preview_path` 与 `warnings`）；每个目标只保留最匹配的一个连通区域（`TARGET_AMBIGUOUS` + `match_count`）；不加 `-o` 只写缓存 `cutout.png`（路径在 JSON `image_out`）；输出仅 PNG；gif 动图/HEIC/TIFF 等不支持（先另存 PNG/JPG）；大图内部按 ≤1280 推理会损失细节边缘。

## 字幕（subtitles，烧录进成片画面）

只烧录进画面，不产出外挂/软字幕轨。外挂仅 `.srt`（UTF-8/UTF-8 BOM/UTF-16/GB18030 自动识别；容错 BOM/CRLF/缺序号/缺空行/HTML 标签与 `<br>`）；`.ass` 报 `SUBTITLE_FORMAT_UNSUPPORTED`（样式用 `subtitles.style`）。

三种输入可混用（合并后按 start/end 排序）：

1. CLI `--subtitle subs.srt`（可重复，相对当前目录）；
2. plan 顶层 `"subtitles": "subs.srt"` / `{"file":"subs.srt","cues":[...],"style":{...}}` / `[{"start":0.4,"end":2.2,"text":"第一句"}, ...]`（SRT 相对 plan 目录）；
3. CLI 单句 `--subtitle-text "文案" --subtitle-start 0.4 --subtitle-end 2.2`（三个列表个数必须一致，可重复成多句）。

**时间语义：cue 的 start/end 一律是成片秒**（切段/转场/黑尾/BGM 之后，可跨切点连续显示），不是源时间；给源时间会错位。

样式字段（`subtitles.style`，CLI `--subtitle-*` 覆盖同名项）：
- `font`（默认找本机中文字体；未知/缺失回退并给 `SUBTITLE_FONT_FALLBACK`，缺字换更全字体、仍缺给 `SUBTITLE_GLYPH_MISSING`——不要忽略告警交片）、`size`（默认横 4.5%/竖 5%×画高）、`color`、`outline`(stroke)/`outline_color`、`shadow`/`shadow_color`/`shadow_opacity`、`position bottom|top|center`、`margin_v`/`margin_h`（默认底横 8%/竖 15%、左右 5%）、`line_height`、`box`/`box_color`/`box_opacity`、`bold`（`italic` 不支持）。
- 自动换行：横 ≤15 字/竖 ≤11 字，优先标点断行并均衡行长。`--subtitle-box` 是纯开关（只开不关）。
- `--dry-run` 预检字幕告警：`SUBTITLE_TOO_FAST`（>9 字/秒）、`SUBTITLE_TOO_MANY_LINES`（>2 行）、`SUBTITLE_OVERLAP`、`SUBTITLE_OVERFLOW`、`SUBTITLE_FONT_FALLBACK`、`SUBTITLE_GLYPH_MISSING`、`SUBTITLE_OUT_OF_RANGE`/`SUBTITLE_CLAMPED`/`SUBTITLE_TOO_SHORT`；按告警改文案/时间/样式再出片。`--dry-run` 不写出片/片段，成功后仅在工作区 `<ws>/plans/` 留 plan 快照（`--json` 的 `plan_snapshot`）。
- 普通成片与 matte 透明单段直出都支持；出片后按需抽帧核验中文/描边/位置/不遮关键画面（不要整片逐帧读图）。
- 渲染报告：`--json` 与 `cuts.json.subtitles` 含 `count/rendered/range/files/style/warnings`；`cuts.json.subtitles.cues` 有逐条起止/行数/文本；`render --json` 支持 `--fields` 只取需要的字段（如 `duration,subtitles.count,subtitles.warnings`）。
- 错误码：`SUBTITLE_NOT_FOUND/PARSE_FAILED/FORMAT_UNSUPPORTED/ENCODING_INVALID/EMPTY/TOO_MANY/INVALID/STYLE_INVALID/FONT_NOT_FOUND/BURN_FAILED`；字幕配置坏在编码前失败，不写坏成片。不配置字幕时渲染行为与旧版一致。
- 未支持：ASS 透传、逐字动效/花字、从场记/ASR 自动生成 SRT。
- 配乐来源与许可核对见 `cc0-music.md`（本仓库不内置音频；下载后可用 `asset import -k music` 或 `--music` + `music inspect`）。
