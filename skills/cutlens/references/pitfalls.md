# 约定与坑（按需查）

## 机读、输出档与口径

- `--json` 一行结构化 JSON（失败 `{ok:false,error:{code,message,hint}}`），进度走 stderr；退出码 0 成功（warn 不改码）/1 失败 /2 用法错（`FIELDS_INVALID/...`）/3 lint/qc error、render 预检/验收未通过。
- `--brief`（lint/qc/render/shots/result show）给极简文本或 JSON 核心键（可能无 `schema_version`，保留 `ok`）；`shots --brief` 收缩到预算内（4 视频不落盘）；`result show --brief` 仅 JSON（文本报 `RESULT_ARGS` 退 2）；`--fields` 仅 `--json`、点路径、list 逐元素、非法 `FIELDS_INVALID` 退 2。**顺序 `--json --brief --fields`**，字段按 brief 精简后的键写。
- 估算≠实测：`saved_reads`/`cuts_fixed`/`bill`/`scorecard` 是估算；`frame_check`/`delta_ms`/`beat_err_ms`/`qc` 实测/`audio_check` 的 `lag_ms/corr` 是实测。
- 读图计量：Kimi Code 用 `Read`，不自动记 `read.image`；读完立刻批量 `read-log <路径...> -w ws`。未记账 `reads.status="未记录 read.image"`；`bill` 给按张/按像素双口径。

## 增量剪辑纪律

- 改完 plan 先 `plan diff plan.json -w ws --json`（默认 `--against last`，可给快照 id/前缀）；`unchanged_indexes` 段视为未变，**禁止**重读其 `shots/notes/故事板/单帧`，只读 `added/modified/removed/global` 与 `film.affected_range`。无快照报 `SNAPSHOT_MISSING`：先 `plan snapshot` 或 `render --dry-run`（成功后自动留快照，失败不留；`auto` 不留）。
- 快照语义字段：段 `video/start_t/end_t/reason/transition_after/effects/matte`；全局 `video/intent/style/fade_in/black_head/fade_out/black_tail/subtitles`（`black_tail` 缺省 `fade_out>0?0.5:0`）；空白/键序/未知字段不计。`film` 为计划级估算（主区间=段时长−前/后重叠，旧字符串转场 0.2–1s，后移 `black_head` 再加 `black_tail`），以 dry-run/cuts.json 为准。
- 首次理解才读章级故事板；之后反复剪只查 `notes show --json`。改中间段只读该段场记与局部图（`sheet --range`/`rep_frame_path`），尾部未改段不重看；验收 `qc --json [--range A-B]`，异常才 `--sheet-out`。

## 向量与时间码

- 默认 embedder `hash` 离线；文本搜需 `clip` 并重新入库。向量只管「像不像」，**语义永远来自场记**。快切点 `scene_cuts_t` 是候选参考不是自动刀位（闪白/黑场也计）；抽帧时间码按 `round=up`。

## 帧补偿、BGM 与响度

- `--fps auto` 默认开帧补偿（显式 `--fps N` 默认关）：每刀偏差 ≤半帧不累积；透明单段直出不锁帧。不要自写帧补偿脚本，先 `--dry-run`，事后看 cuts.json v3。
- 配乐先 `music inspect`；`bpm_conf=low` 回退能量拍并带 `LOW_BPM_CONFIDENCE/TEMPO_DRIFT`，别当真值。
- `--music-volume` 默认 0.5 不开 duck；`auto` 用 ebur128 实测：叠加对齐「原声−8 LU」，`--music-replace` 对齐 -16 LUFS；原声无音轨/静音按 -16 LUFS 记 `auto_fallback`；BGM 不可测 0 dB 回退。
- `--music-duck/--no-music-duck`：按原声短时 RMS 包络生成 BGM 增益自动化（非 sidechaincompress；有声压 `--music-duck-db`、静音 0dB）；`--music-duck-db` 0..30 默认 8（0=不压）；`auto` 默认开 duck、显式数值默认关；替换/原声无音轨/静音/`duck_db=0`/BGM 无音频跳过记 `duck_skipped_reason`；**实测压低≈标称**（`duck_effective_db`，按 BGM 能量加权），dry-run 为预估。
- `--target-lufs`（默认关，-60..0 LUFS）：ebur128 ≤5 遍对齐 ±1 LU（`hit_target`），真峰值 ≤-1.0 dBTP；受限幅可能达不到（`residual_lu`/`warning`）；跳过记 `skipped_reason`（前缀 `no_audio/silent_audio/loudness_align_failed`）；非法 `TARGET_LUFS_INVALID` 退 2；字段见 commands。

## lint 风格与 mask_focus

- `--style long_take`（别名 `story`）/`full_clip` 只抑制 R1–R3 建议进 `suppressed`，**R4–R10 照常校验**；`--strict` 下 warn 也判不通过（退出码 3），被抑制项不算失败。
- 长镜头/完整过程计划顶层写 `style:"long_take"`（别名 `story`），`render --verify` 才按 `long-take`（3–20s）验收、不误扣长段；否则默认 `standard`→high-energy；`--flow-recipe NAME` 可覆盖；`full_clip` 自动映射抑制 A2 长度警告。
- `keyframe_mode`（别名 `keyframe_easing`）：默认 `per_segment`；`global` 整段只应用一次 easing；`continuous` 逐通道 PCHIP C1 连续、**忽略 easing**、重复 `t` 后者覆盖、缺 `height` 不补；冲突/非法值报错；`segment`→`per_segment`。

## 本地 ASR

- `transcribe` 默认严格离线（只读本地模型/env）；缺模块/模型报 `ASR_UNAVAILABLE` 退 1 → **跳过转写、`notes.audio` 留空继续剪辑**，别反复重试；只有 `--allow-download` 才联网。`cues` 为源视频秒。

## 特效、planar_replace 与 preview

- 先查内建转场/effects 再考虑 `custom`；字符串 `transition_after:"素材id"` 是独立插片不缩短，对象 `{"overlap":..,"effect":..}` 才是真实重叠。`effects[].start_t/end_t` 是段源入点相对秒；最后一段不能重叠；主区间与重叠各 ≥1 帧。
- 不可组合：同段 effects×matte、matte 段参与重叠、透明导出×重叠/effects。可组合：effects 与相邻重叠共存、`--snap-beats/--snap-motion` 与重叠/effects 同用（吸附后约束非法报 `PlanError`）。
- 写 `custom` 先 `explain custom`；现成特效先 `explain fxkit` / `fx list`（10 预设含 `chain`），优先 `preset` 或 `fx new` 脚手架，不重复手写：`module` 或段内 `preset`（→`fxpresets`/预设名，不可同写，仅段内）二选一、`callable` 默认 `apply`，点号名先试计划目录再按已装模块；**组合特效优先用 `chain`（顺序叠加，共享时间窗），参数写错 lint 会报可用参数；不要嵌套 `chain`**；预设参数（含显式 `module="cutlens.fxpresets"`）在 lint/preview/dry-run/render 校验类型/范围/枚举（未知键列可用参数），手写模块插件只浅校验；段内 `fn(frame,t,u,ctx)` 返回同尺寸 uint8 RGB，异常/尺寸不符包 `EffectError`、渲染转 `PlanError` 并清半成品；dry-run/lint 只加载校验 callable/参数、不跑回调，**本地 Python，只运行可信计划**；`preview` ctx 同实渲。
- `mask_focus`：`width/height` 是画布比例（0.01..2）；`outside_opacity` 默认 .35（1 不压暗）；光晕/描边需 blur 与 strength 都 >0；大 blur 逐帧慢，先 dry-run。
- `planar_replace`：四点须**凸四边形**（任意顺序归一 TL→TR→BR→BL），帧号=`round(t*fps-0.5)+frame_offset`，缺失帧透传；默认色键 `#008000`/hue 45/min_sat .25/min_val .25/min_area .001/smooth 5（非 ML，光照/遮挡/同色会漂）；`feather ≥1` 像素、`<1` 比例；只能作段内 effect（参数见 `explain planar_replace`）。
- `preview`：`--frames` 是所选段源视频 0 基帧号（不是秒/成片帧号）；不编码视频、不写 cuts.json/快照；真实执行 custom（仅可信计划，ctx 同实渲）；一次一段、不渲染重叠转场。
- 验收：dry-run 的 `parts/seams_*/cuts*/cut_stats/overlaps/effects` 与实渲 cuts.json 逐项相等；duration 可能比 `expected_duration` 多 ~20ms（AAC 尾垫）不是帧数错。

## 头尾淡入 / 黑场

- 只在 plan 顶层（秒）：`fade_in` 片头从黑淡入（画面+音频同步）、`black_head` 片头纯黑静音并整体后移内容时间线、`fade_out` 片尾淡出到黑（画面+音频同步）、`black_tail` 片尾纯黑静音（`fade_out>0` 未写时默认 0.5，否则 0）；默认全 0。
- **R10**：非负有限，fade≤30s、black≤60s，否则 lint error。**透明导出**（matte transparent / `--transparent`）只允许单段 `.mov/.webm`、无转场/effects/配乐，且 `fade_in=black_head=fade_out=black_tail=0`；违规在 dry-run/渲染报错（lint 不查）。
- `black_head` 按 `max(1,round(fps*sec))` 取整帧用于 parts 与 `--snap-beats`，生成 `parts[0]{type:black,pos:head}`，`black_tail` 生成尾部 black；`cuts[]` 不含 black 边界（`seams_out` 仍含）；改 `black_head` 平移 plan diff `film_*`。qc 把 fade_in/fade_out/black 当非硬切窗口（`fade_in` 从 `black_head` 后起），片头黑不报中段黑场；flow-check 不报 fade 覆盖的 A0/A1 假跳变。

## 成片 QC 与 audio_check

- `-w` 被接受但不写工作区（音频核对时只读解析源视频）；默认零图。`--range` 同时限制视觉与 `audio_check`（范围外 part/黑窗 skip `range`）；顶层 `audio` 统计与时长仍全片；中段黑场 warn，期望时长/剪点不符 error；`--only-hard-cuts` 只留真实硬切并排除黑场边界。
- `--expected-edl <out>.cuts.json` 自动跳过 overlap/transition/black、fade_in/fade_out、black_head 窗口；`internal_cuts` 命中/忽略都不算 `UNEXPECTED_CUT`/`EXPECTED_CUT_MISSING`；cut 缺 `actual_t`/internal_cut 缺 `out_t` 报 `QC_EDL_INVALID`。
- `--expected-edl` 报 `UNEXPECTED_CUT` 先看是否源片内部快切：带 `-w` 且 EDL parts 有源映射时，按 parts 映射回源时间确有帧跳变的尖峰归 `cuts.check.source_internal` 并移出 `extra`（不判错）；缺工作区/parts/源或探测失败回退旧行为，剩余 `extra` 仍报错带 hint。
- **`audio_check`**：含 `parts` 的 cuts.json 默认启用（`--no-audio-check`→disabled，无 parts→no_parts）。**`lag_ms>0`=成片相对源滞后**；段 corr 中位 <0.45 → `AUDIO_MISMATCH`；lag 超 `--audio-lag-ms`（默认 40ms，0=零容差）→ `AUDIO_LAG`；跳过原因含 `source_silent/render_silent/bgm_dominant/range/forbidden_window`，字段见 commands。`QC_ARGS` 退 1。
- **黑场尾音**：black parts 内缩 0.08s 测 RMS；有配乐 skipped（`music_mixed/music_replace`）；无配乐且 RMS>-50dBFS、`audible_pct`（≥-50dBFS 帧占比）≥75% → `BLACK_AUDIO_TAIL` warn（退 0）。`music.replace` 时整个 `audio_check` skipped（`music_replace`）。
- `--brief` JSON：`ok,verdict,issues[{code,message}],audio_check{status,max_lag_ms,mismatches,skipped},cuts{expected,detected,missing,extra},duration_ok`（恒输出；无期望时长=null；`cuts.extra` 已排除 `source_internal`）。

## repeats 与输出纪律

- `repeats`：本地全量逐帧帧对帧，无固定窗口、允许任意帧偏移；逐帧 ≥`--frame-threshold` 命中，连续成 run，低于阈值断裂；`--min-frames` 默认 2（`--window` 是弃用别名，同给报 `REPEATS_ARGS`）；`evidence_score=Σ max(0,(sim−frame_threshold)/(1−frame_threshold))` 排序、跨 lag 聚类、`--max-candidates` 截断；候选仅画面相似，**不自动删**，`static=true` 更易误报；必要时 `--sheet`；`--min-frames 1` 看单帧。
- plan 候选含 `left_segment/right_segment/within_segment/cross_segment`；单视频恒 `false/null`；不含单视频的 `left_idx/right_idx/*_start_t/*_end_t`（`--fields` 别照抄）。`source_overlaps[]` 是同源区间重用。`--only-cross-segment`（仅 `--plan`）只输出跨段、同段不占名额；单视频报 `REPEATS_ARGS`；`--sheet` 不在纯开关守卫内（`--sheet true` → `REPEATS_NOT_INDEXED`）。
- **输出预算**：默认 6000 字符，`CUTLENS_OUTPUT_BUDGET` 可调（0 关）；`--max-output N`/`--no-output-budget` 覆盖；`-h/--help/--version`/`view` 不捕获；超限落盘（`CUTLENS_OUTPUT_DIR` → `<ws>/outputs` → `~/.cache/cutlens/outputs`），stdout 变回执（`output_budget.full_output` + `hint`；数组带 `length`/`item_keys`（≤40，`item_keys_more`）+下一步命令）；落盘失败内联截断，退出码不变。
- **读取纪律**：拿到回执只用 `result show` 取字段/切片/行（JSON 用 `--brief` 预算内紧凑摘要或 `--fields/--path/--limit/--offset`；文本 `--head/--tail/--lines/--grep` 四选一；模式不可混用），**禁止直接 cat/整篇读回**；`result` 自身也受预算；错误 `RESULT_NOT_FOUND/RESULT_INVALID` 退 1、`RESULT_ARGS` 退 2。

## 其他环境坑

- **纯开关**（不带值；跟布尔词或 `=值` 报用法错退 2）：完整清单见 `commands.md`；`--sheet` 例外（直接写 `--sheet`）。
- **matte 图片**：jpg/jpeg/png/webp/bmp，无需 prep；输出 RGBA PNG，`-o` 只接受 `.png`（否则 `OUTPUT_INVALID`），省略写 `<ws>/mattes/<id>/cutout.png`（`image_out`）。视频专用参数对图片报 `PARAM_INVALID`；换 `--feather/--outline` 命中缓存只重渲 cutout；大图推理长边 ≤1280 再放大回原分辨率。
- **speech**：纯能量法分不清人声/音乐/噪声，只给有声/无声段；`SPEECH_ARGS` 退 2。
- **Kimi Code / Windows**：`--json | python` 设 `PYTHONUTF8=1` 或先写文件按 utf-8 读；子进程用 `[sys.executable,"-m","cutlens",...]`（仓库根或 `PYTHONPATH=src`），别用 `uv run cutlens`；PowerShell 探测本地服务用 `curl.exe --noproxy "*"`；ffmpeg 9 用 `-fps_mode`。`matte`/`subtitles` 细节见 `matte-subtitles.md`。
