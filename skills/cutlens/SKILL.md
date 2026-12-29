---
name: cutlens
description: '视频剪辑 CLI cutlens：AI 当导演，本地向量索引/镜头表/场记 notes/配乐分析/语音活动 VAD/剪辑计划/渲染/特效预览/抠蒙版（视频或图片）/字幕/QC。Use when the user wants to edit or cut video into a final video, find moments, transcribe speech into notes, import transitions/effects, preview an effect, cut out an object from video or photo, or check an edited video (剪视频/剪成XX/自动剪辑/出成片/找镜头/场记/语音转写/卡点/转场/特效/透视贴图/字幕/抠像/质检). Plan-first, low-token: inspect data first and only read needed frames.'
---

# cutlens — 给 AI Agent 当手剪辑的 CLI

省 token 顺序：本地先算（向量/场记）→ 少往返（批量命令）→ 输出瘦身（`--brief`/`--fields`/`--summary`）→ 未改段不重看；参数先 `cutlens explain --list`（14 主题，省去读整篇 help）。

## 五条硬规矩（优先于快捷示例）

1. **先计划、后开剪**：先理解素材并写计划，把**中文剪辑计划**给用户确认：逐段列「段号｜素材/源起止秒｜时长｜理由｜转场或特效｜预计成片时间」，并给总时长与本次改动段。未获明确同意前不 render、不自写合成器；同意后只改用户点名的段与参数。
2. **未改段不重看**：已确认且未变的段不再看图、不重看故事板、不重跑第一遍理解；只重算受影响段和相邻接缝的数值（时长/帧数/拍点/响度/剪点/黑场）。仅首次理解新素材、新增源区间/视觉判断或数值 QC 异常时才看局部图。**读完图立刻批量记账**：`python -m cutlens read-log <图片...> -w ws`（Kimi Code 用 `Read` 不自动记 `read.image`；不记账 `scorecard`/`bill` 显示「未记录 read.image」）。
3. **验收一条龙、异常才看图**：出片用 `render plan.json -o out.mp4 -w ws --preflight --verify --json --brief`；单独复检 `qc out.mp4 -w ws --json`（只改中段加 `--range START-END`），异常才 `--sheet-out`；禁止重读整片 QC 图/故事板。
4. **改完 plan 先 `plan diff`、只读 delta**：`plan diff plan.json -w ws --json --fields summary,counts.modified,unchanged_indexes,modified.changes.field`（默认 `--against last`，也可给快照 id/前缀）。`unchanged_indexes` 段视为未变，**禁止**重读其 `shots`/`notes`/故事板/单帧；只读 `added/modified/removed/global` 与 `film.affected_range`。快照由 `render --dry-run`/`render` 成功自动留在 `<ws>/plans/`（失败不留；首次可 `plan snapshot plan.json -w ws`）；diff 成片时间是估算，以 dry-run/`<out>.cuts.json` 为准。
5. **出片前查重复、大输出只读回执**：写完/改完 `plan.json`、render 前先 `repeats --plan plan.json -w ws --json`（本地 0 token；候选仅画面相似 `needs_llm_review:true`，**不自动删**，是否故意重复交人/大模型判断；必要时 `--sheet`）。任何命令超全局输出预算（默认 6000 字符；`CUTLENS_OUTPUT_BUDGET` 可调，`--max-output N`/`--no-output-budget` 覆盖）时完整输出落盘并给回执（数组带 `item_keys`）；之后只用 `result show` 取字段/行（JSON `--brief` 或 `--fields/--path/--limit/--offset`，文本 `--head/--tail/--lines/--grep`），**禁止直接 cat/整篇读回落盘文件**。

## 运行方式

在 cutlens 仓库根：`uv run --no-sync python -m cutlens <命令> -w <工作区>`。需 PATH 有 ffmpeg；同一素材用同一 `-w` 与 `video_id`；视频用路径或 id 指认。

Kimi Code / Windows：`cutlens --json | python` 设 `PYTHONUTF8=1`（或 `python -X utf8`）或先写文件按 utf-8 读；子进程用 `[sys.executable, "-m", "cutlens", ...]`（仓库根或 `PYTHONPATH=src`），别用 `uv run cutlens`。

## 省 token 工作流

1. **查参数**：`cutlens explain --list`（14 主题）；`cutlens explain <topic>`（`--json` 给 `{ok,topic,text}`）；`custom` 看 `explain custom`，预设看 `explain fxkit`（1194 字符）/`fx list`，`fx new` 出脚手架。
2. **入库+理解（唯一一次语义理解）**：
   - `prep VIDEO... -w ws --json` 一次 analyze+节拍+镜头表+故事板+音频导出（单源 `analyze VIDEO -w ws --fps 1`），记下 `video_id`。
   - 画面：`shots <vid> -w ws --summary`（只看摘要；多视频/预算紧用 `--brief`，`--json --brief` 精简不落盘）+ 章级故事板（`Read`）；长静止/照片流加 `--stable`；细节才回单帧。长段用 `sheet <vid> --range START-END --fps F -w ws`。**每批图立刻 `read-log`**。
   - 语音：`speech <视频> -w ws --json`（本地 VAD，0 token，源视频秒，分不清人声与音乐）；要文字用 `transcribe <vid> -w ws --json`（默认严格离线；`ASR_UNAVAILABLE` 跳过转写、`notes.audio` 留空继续，仅 `--allow-download` 联网）。
   - 固化场记：`notes import <vid> notes.json -w ws --json`（镜头级 `shot`+`text`+可选 `audio`，章级 `chapter`+`start_t/end_t`+`text`）；多视频 `notes import --manifest m.json --json`。反复剪只查 `notes show <vid> --json`。
3. **写 `plan.json` 并等用户批准**：顶层 `video/intent/style/fade_in/black_head/fade_out/black_tail/subtitles`；段 `start_t/end_t/reason/transition_after/effects/matte`（细节见 `explain`）。`style`：`standard`（默认）/`full_clip`（整段保留原片）/`long_take`（别名 `story`）；后两者只抑制 R1–R3 节奏建议，R4–R10 仍校验，且 `--verify` 按 style 选 flow 配方（见下），长镜头计划写 `long_take`。写完把中文计划给用户；改完稿先 `plan diff`、再 `repeats`。
4. **一条龙出片（仅用户同意后）**：
   `cutlens render plan.json -o out.mp4 -w ws --preflight --verify --json --brief`
   - `--preflight`：自动跑 lint（error 阻断）+ repeats（仅告警）+ dry-run 的 `qc_preflight`（`internal_cuts`/`soft_seams`）；不通过不渲染、不写输出、退出 **3**。
   - `--verify`：渲染后自动 qc（等价 `qc out.mp4 --expected-edl out.mp4.cuts.json -w ws`，含 `audio_check`）+ flow-check；flow 配方按 plan `style` 自动映射（long_take/story→long-take 3–20s；`--flow-recipe NAME` 可覆盖）；失败保留成片、`ok:false`、退出 **3**（渲染失败仍退出 1）。
   - 退出码：0 成功 / 3 预检或验收未通过 / 1 输入或渲染失败。只预检不渲染：`--dry-run --preflight`（`--dry-run` 不写片/cuts.json，成功留 plan 快照）。
   - 输出档：`--brief` 文本 1–2 行；`--json --brief` 只留核心键（render: `ok/errors/warnings/duration/fps/cuts_fixed/frame_mismatches/output/cuts_file/preflight/verify/plan_snapshot`）；要投影加 `--fields`，顺序 **`--json --brief --fields`**，字段按 brief 精简后的键写。`--fields` 仅 `--json` 生效，始终保留 `ok`，非法报 `FIELDS_INVALID` 退出 2。
   - 配乐：`--music bgm.mp3 [--snap-beats]`；`--music-volume auto`（ebur128 实测：叠加比原声低 8 LU，`--music-replace` 对齐 -16 LUFS；auto 默认开 duck）；`--music-duck-db 8`（0..30）；`--target-lufs -16` 终混对齐（真峰值 ≤ -1 dBTP；受真峰值限幅可能达不到目标，看 `hit_target`/`warning`）。见 `references/commands.md`。
   - 头尾：plan 顶层 `fade_in`（片头黑淡入，音画同步）/`black_head`（片头纯黑静音）/`fade_out`（片尾淡出到黑）/`black_tail`（片尾纯黑，`fade_out>0` 未写时默认 0.5）；透明导出要求四者全 0（违规在 dry-run/渲染报错，lint 不查）。
5. **改完只重验改动段**：`plan diff` 读 delta → 只核对受影响段场记/局部图（`notes show`、`sheet --range`、`rep_frame_path`）→ 重跑一条龙或 `render` 后 `qc out.mp4 -w ws --range START-END --json`。有特效先 `preview plan.json -w ws --segment N --json` 目检，别整片重渲试错。
6. **过程可见**：`cutlens view -w ws`；汇报给输出路径、时长、每段理由。

## 需要记住的边界

- 重叠转场 `transition_after:{"overlap":0.6,"effect":"slide"}`（真实重叠、成片净缩短；字符串素材 id 是独立插片不缩短）；段内 `effects`（`mask_focus`/`planar_replace`/`custom`，时间相对段源入点秒）；最后一段不能重叠。仍不可组合：同段 effects×matte、matte 段参与重叠、透明导出×重叠/effects/片头尾淡黑。
- `mask_focus` 关键参数：`shape/width/height/center/keyframes/keyframe_mode(per_segment|global|continuous)/outside_opacity/outside_color/halo_*/rim_*/feather/fade_in/fade_out/pulse/invert/strength/radius/text/font/font_size/image`；`planar_replace`：`image` 必填、`track` JSON（4×[x,y] 或扁平 8 数，须凸四边形，归一 TL→TR→BR→BL）或省略走自动色键（默认绿 `#008000`、`hue_range 45`、`min_saturation 0.25`、`min_value 0.25`、`min_area_fraction 0.001`、`smooth_window 5`）、`expand/feather/background/fit/padding/image_offset/frame_offset`。段内 `custom` 可写 `preset` 简写（10 预设见 `fx list`；不能同写 `module/callable`；仅段内）；组合特效优先用 `chain`（顺序叠加，共享时间窗），参数写错 lint 会报可用参数；不要嵌套 `chain`（参数按类型/范围/枚举校验）。参数 `explain mask_focus|planar_replace|custom|fxkit`。
- 字幕只烧录进画面，cue 时间一律**成片秒**；只支持 SRT（`.ass` 报错）；`--dry-run` 预检字幕告警。抠像 `matte` 视频走缓存、图片直接出 RGBA PNG；plan 里 `render` 只读缓存。详见 `references/matte-subtitles.md`。
- `qc` 的 `--range` 同时限制视觉检查（硬切/黑场/期望剪点/内部剪点）与 `audio_check`（范围外 skip `range`）；顶层 `audio` 统计与时长仍全片。中段黑场是 warn，期望时长/剪点不符是 error。`qc --expected-edl cuts.json` 自动跳过 overlap/transition/black 与 `fade_in` 窗（black_head 之后）/`fade_out` 窗，`internal_cuts` 按内部剪点核对（不计 UNEXPECTED/缺失）；未匹配尖峰按 parts 映射到源内部帧跳变时归 `cuts.check.source_internal` 并移出 `extra`（不报 `UNEXPECTED_CUT`；需 `-w`+带源映射 parts，否则旧行为）；含 `parts` 时默认做 `audio_check`（多窗中位、阈值 0.45、`--no-audio-check` 关、`--audio-lag-ms` 默认 40）。
- `repeats`：本地全量逐帧帧对帧（无固定窗口），默认 `--min-frames 2`、`--frame-threshold 0.95`、`--threshold 0.985`、`--min-gap 1.0`、`--max-candidates 10`；plan 候选带 `cross_segment`/`left_segment`/`right_segment`，`--only-cross-segment` 只看跨段；`source_overlaps` 单独报告。详见 `references/commands.md`。

## references（按需读）

- `references/commands.md`：命令参数/JSON 字段/退出码/示例；`explain` 14 主题（含 custom/fxkit）、render `--preflight/--verify`、cuts.json v3、plan diff、qc audio_check/source_internal、repeats、特效/planar_replace/custom、输出预算与 `result`。
- `references/matte-subtitles.md`：matte（视频蒙版缓存 + 图片 RGBA PNG）与 subtitles 完整参数、错误码、透明导出限制。
- `references/pitfalls.md`：口径/增量纪律/时间码/帧补偿/BGM duck 与 target-lufs/头尾淡入黑场/planar_replace/preview/ASR/repeats/输出预算/Kimi Code 环境/纯开关坑。
- `references/cc0-music.md`：可商用/CC0 配乐来源、许可核对、下载后 `asset import -k music` 或 `--music` + `music inspect`。
