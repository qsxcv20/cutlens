# cutlens 命令参考（按需读）

统一约定：在 cutlens 仓库根执行 `uv run --no-sync python -m cutlens <命令> -w <工作区>`；`--json` 的 stdout 只有一行 JSON；所有带 `--json` 的命令都在第 11 批支持 `--fields TEXT`（逗号分隔+点路径，list 逐元素投影，始终保留 `schema_version`/`ok`；无 `--fields` 输出不变；非 `--json` 忽略；非法报 `FIELDS_INVALID` 退出 2，详见下方专节）；**第 13 批**：默认 6000 字符全局输出预算（`--max-output N`/`--no-output-budget`/`CUTLENS_OUTPUT_BUDGET`，超限完整输出落盘 + stdout 回执，用 `result show/list` 选择性读取，详见下方专节）；退出码 0 成功 / 1 失败 / 2 用法错误（含 `FIELDS_INVALID`、`REPEATS_ARGS`、`RESULT_ARGS`）/ 3 lint 或 qc 有 error；输出预算落盘/回执/降级不改变原命令退出码。

**Kimi Code / Windows 实测注意（第 15 批）**：① Kimi Code 里读图工具是 `Read`（不是 `read_image`），读完图后**批量** `cutlens read-log <路径...> -w ws` 记账，否则 `scorecard`/`bill` 的 `reads` 显示「未记录 read.image」；② Windows 上把 `cutlens ... --json` 管道给 python 需要 `PYTHONUTF8=1`（或 `python -X utf8`），或重定向到文件后用 `encoding="utf-8"` 读取（默认 GBK 会解码失败/乱码）；③ 子进程调用用 `[sys.executable, "-m", "cutlens", ...]`（仓库根或 `PYTHONPATH=src`），不依赖全局 bash 包装命令（`uv run cutlens` 在 `cutlens view` 占用 exe 时会 os error 32）；④ `qc` 现在接受 `-w/--workspace`（只读成片，`-w` 被接受但不读写工作区）。

## 入库与分析

| 命令 | 说明 |
|---|---|
| `prep VIDEO... [--json] [--no-storyboard] [-w ws]` | 多源一条龙：analyze→节拍→镜头表→章级故事板→音频导出；已入库自动跳过；单源失败不拖垮整批；`--json` 给每源 `storyboards` 等。 |
| `analyze VIDEO [--fps 1] [-w ws] [--json]` | 素材入向量索引（本地免费）。 |
| `shots VID... [--all] [--summary] [--json] [--stable] [--no-storyboard] [--scene-threshold 0.2] [--quiet] [-w ws]` | 镜头表。单个 VID 输出旧结构；多个 VID 或 `--all` 返回批量 `{ok,count,succeeded,failed,results:[{video_id,ok,table}]}`（单进程完成）。`--json` 单视频含 `scene_cuts_t`/每镜 `subcuts_t`/`sheet_cells`+`sheet_cell`/`rep_frame_path`/`dup_of_t`/`storyboards`；`--summary` 瘦身速览（章摘要+一行一镜+拼图路径/格区间+单帧名+快切点前 10）；`--stable` 加 `holds[]`（`index/start_t/end_t/duration/frames/rep_frame_t/rep_frame/rep_frame_path/mean_diff/max_diff/kind(still\|slow)/saved_reads`）与 `stable{params,hold_count,hold_seconds,frames,saved_reads:估算,hold saves 估算}`；默认不改镜头切分/编号。批量想省上下文用 `--summary`；`--json` 批量每项含完整 table。 |
| `sheet VID [--chapters] [--cells 4\|8\|16] [--force] [--json]` / `sheet VID [--range START-END] [--fps F] [--cells 1..36] [-o out] [--json]` | 故事板或联系表。带 `--fps`/`--range` 即联系表模式：默认 4×4=16 格、单格横 480×270 / 竖 270×480、烧源时间码、超 cells 自动均匀降采样（`auto_downsampled/effective_fps/requested_fps`）、同名 `.json` 清单（`frames[{cell,t,frame_t,source}]`、`saved_reads:估算`）。`--range` 与 `--start/--end`、`--chapters` 互斥；非法参数报中文错误退出 1。 |
| `audio VID [-w ws]` | 按镜头段导出 16kHz 单声道 wav（ASR 用；无音轨提示）。 |
| `transcribe VIDEO [--model NAME_OR_PATH] [--language LANG] [--start S] [--end E] [--allow-download] [--json] [--fields F] [-w ws]` | **本地 ASR 回退（第 12 批）**：faster-whisper 转写视频语音，输出 `{schema_version:1,ok:true,video_id,video,cues[{start_t,end_t,text}],text,meta{backend,model,model_requested,model_source,local_files_only,allow_download,language,language_requested,language_probability,range_start_t,range_end_t,video_duration_sec,audio_seconds,chunks,segments,device,compute_type}}`（`cues` 为源视频秒；长区间 ≤88s 分块加回偏移；`--json` 单行、支持 `--fields`）。**默认严格离线**：只探测本地模型（`--model` 路径、`CUTLENS_ASR_MODEL_DIR`、`CUTLENS_MODEL_DIR/asr`、`~/.cache/cutlens/models/asr`、HF 缓存 `HUGGINGFACE_HUB_CACHE` / `HF_HOME/hub` / `XDG_CACHE_HOME/huggingface/hub` / `~/.cache/huggingface/hub`），`WhisperModel(local_files_only=True)`；缺模块/无本地模型返回 `ASR_UNAVAILABLE`（退出 1，hint 提示跳过语音、`notes.audio` 留空、不阻塞剪辑），不会加载/联网；显式 `--allow-download` 才允许联网下载。其他错误 `ASR_VIDEO_NOT_FOUND/ASR_VIDEO_FAILED/ASR_NO_AUDIO/ASR_ARGS/ASR_FAILED`；结构化单行 JSON、无 traceback。`--allow-download` 是纯开关。 |
| `speech VIDEO [-w ws] [--window 0.02] [--min-speech 0.2] [--min-silence 0.3] [--threshold-db -28] [--sr 16000] [--json] [--fields F]` | **本地语音活动检测（第 15 批，0 token，不依赖 ASR）**：ffmpeg 解码单声道 PCM（默认 16kHz），短时 RMS dB + 自适应阈值；VIDEO 可为视频/音频文件路径或已入库 video_id。输出 `{schema_version:1,ok:true,video_id,video,duration,speech_segments[{start_t,end_t,duration}],silence_segments[{...}],speech_count,silence_count,total_speech_s,total_silence_s,params,audio{available,rms_dbfs,peak_dbfs},warnings[]}`（段为源视频秒、覆盖全时长）。阈值：`--threshold-db`（默认 -28，(-120,0]）减去自适应下调 `max(0, -20 - p98参考)`，下限守「参考-12dB」（且不低于 p10+3dB 底噪护栏，若护栏范围合法）；最响帧 ≤ -50dBFS 判近静音（`SILENT_AUDIO`，无语音段）；p98 ≤ -50 但更响帧存在时按「最响帧 − 20dB」抬参考并标 `params.sparse_audio=true`、有效阈值不低于 -50；`--window×--sr≥2`；先合并短于 `--min-silence` 的间隙（严格短于），再丢弃短于 `--min-speech` 的段。`warnings`：`SILENT_AUDIO`/`CLIPPED_AUDIO`/`NO_SPEECH`。错误：`SPEECH_ARGS`（退出 2：`--sr` 不在 1000..192000、`--window`≤0、`--window×--sr<2`、负 min-speech/min-silence、`--threshold-db` 超界）、`SPEECH_NOT_FOUND`/`SPEECH_NO_AUDIO`/`SPEECH_FAILED`（退出 1）；`--json` 单行结构化错误。纯能量法只能区分有声/无声，不能区分人声与音乐/噪声；要文字用 `transcribe`/`notes`。 |
| `beats VID [--all] [--json] [--full]` | 节拍表；`--json` 精简（不带包络），`--full` 才带包络。 |
| `music inspect SOURCE [--all] [--json]` | 配乐本地 DSP：`bpm/bpm_conf(high\|medium\|low\|none)/grid_t/bar_t/first_beat_t/beat_source/grid_trusted/beats_t/energy_sections/loudness/warnings`。`low` 置信回退能量拍并带 `LOW_BPM_CONFIDENCE`（相位漂移大带 `TEMPO_DRIFT`）；失败 `{ok:false,error:{code,message,hint}}` 退出 1。SOURCE 可为音频/视频路径或素材 id。可商用/CC0 配乐来源与许可核对见 `cc0-music.md`。 |
| `search VID [QUERY] [--image P] [--top-k N] [--json]` | 找帧（clip 后端才能文本搜）。第 11 批新增 `--json`：`{schema_version,ok,video_id,count,hits[{score,t,frame_id,idx,path}]}`，失败单行 `{schema_version,ok:false,error:{code:"SEARCH_FAILED",message,hint}}` 退出 1；可加 `--fields`。 |

## 重复扫描 `repeats`（第 13–14 批，本地 0 token）

`repeats [VIDEO] [-w ws] [--plan PLAN] [--min-frames N] [--window N] [--frame-threshold F] [--threshold F] [--min-gap S] [--max-candidates N] [--only-cross-segment] [--sheet] [--json] [--fields F] [--quiet]`（VIDEO 与 `--plan` 二选一；视频须已 `analyze`/`prep` 入库）。

- **语义**：本地全量逐帧帧对帧余弦对比全片（第 1 帧对全片每个合法后续帧、第 2 帧对全片每个合法后续帧……，向量 L2 归一化，点积=余弦），0 token、不调用大模型；**无固定 10 帧窗口**——不抽样、不设固定滑窗/窗口长度门槛、不把若干帧聚合成块向量、不先算块均值。按 lag×位置分块做矩阵乘（`LAG_BLOCK=128`/`POS_BLOCK=128`）只为向量化/省内存（不构造 N×N 全矩阵，内存 O(N·D)+小块）。**允许任意帧偏移**对齐，重复起点不必落在窗口边界。逐帧余弦 ≥ `--frame-threshold` 记为命中；连续命中帧汇总成**任意长度**的 run，低于阈值的帧即断裂，断裂不合并、不桥接。`--min-frames` 只定义「连续命中至少几帧才算一段」：默认 2 排除单帧巧合（单帧/转场/黑屏不单独报），设 1 可看含单帧的全部命中段。
- **参数**：`--min-frames` 默认 2（须 ≥1 整数；设 1 允许单帧命中段）；`--window` 是 `--min-frames` 的**已弃用兼容别名**（默认同为 2，不能与 `--min-frames` 同时给，否则 `REPEATS_ARGS` 退出 2）；`--frame-threshold` 默认 0.95（(0,1]，逐帧命中线，低于它断裂不合并）；`--threshold` 默认 0.985（(0,1]，run 均值 `mean_similarity` ≥ 它才列候选）；`--min-gap` 默认 1.0 秒（须 ≥0；两重复帧对起始时间间隔下限；非均匀时间轴逐帧对按 `t[s+lag]−t[s] ≥ min_gap` 过滤、不合法帧断开 run；均匀时间轴可按中位帧间隔做 lag 下垫剪枝）；`--max-candidates` 默认 10（须 ≥1；原始候选保留上限 20000）；`--sheet` 是不带值开关（直接写 `--sheet`；写 `--sheet true` 会把 `true` 当作 VIDEO，见错误节；为候选生成紧凑联系表，最多 5 个候选、每候选最多 3 对左右帧；视频写 `<ws>/sheets/repeats_<tag>.jpg`，计划写 `<ws>/sheets/repeats_plan_<tag>.jpg`；**无候选不写图**，`sheet_path:null`）；`--quiet` 不输出 stderr 进度；`--only-cross-segment`（第 15 批，仅 `--plan`、纯开关不带值，在 `_SWITCH_FLAGS` 守卫内：跟布尔词或 `=值` 报用法错退出 2）只报告 `cross_segment=true` 的候选，过滤同段候选（同段只计入 `total_candidates`/`same_segment_candidates`，参与聚类去重但不占 `--max-candidates` 名额）；`source_overlaps` 仍单独报告；单视频模式用它报 `REPEATS_ARGS` 退出 2。
- **准入/计算评分/排序/聚类/截断**：对每个 `frames ≥ min_frames` 的 run（`runs_considered`）汇总 `frames/hit_frames/hit_ratio/all_hit/mean_similarity/min_similarity/coverage/static/起止时间/起止帧/lag_frames/lag_s`；run 内每帧均已 ≥ `frame_threshold`，故 `hit_frames=frames`、`hit_ratio=1.0`、`all_hit=true`；`coverage` 按逐帧 ≥ `--threshold` 的比例（可 <1）。**计算评分** `evidence_score = Σ max(0, (sim − frame_threshold) / (1 − frame_threshold))`（对该 run 每一帧累加；`frame_threshold=1` 时退化为计数 `sim≥1` 的帧；`params.evidence_formula` 输出同一公式）。候选准入：`frames ≥ --min-frames` 且 `mean_similarity ≥ --threshold` 且 `lag_s ≥ --min-gap`；按 `evidence_score`、`frames`、`mean_similarity` 降序（并列取更小 lag/更早起点）排序；跨 lag 按左右区间均重叠 ≥50% 聚类去重（`clusters_merged`）；`--max-candidates` 截断并记 `truncated`。
- **`--json` 输出**：`{schema_version:1, ok:true, mode:"video"|"plan", video_id,name,duration | plan,segment_count, params{min_frames,frame_threshold,threshold,min_gap,max_candidates,static_motion_threshold,evidence_formula,alignment:"any-frame-offset"}, candidates[], source_overlaps[], stats{}, sheet_path, hint}`（`params` 不再含 `window`）。
  - 单视频候选：`index, left_idx, right_idx, left_start_t, left_end_t, right_start_t, right_end_t, lag_frames, lag_s, frames, hit_frames, hit_ratio, all_hit, min_similarity, mean_similarity, coverage, confidence, evidence_score, exact, kind(exact|near), static, within_segment=false, cross_segment=false, left_segment=null, right_segment=null, needs_llm_review`（第 15 批：单视频没有计划段，跨段字段恒 false/null）。`exact`=`min_similarity` ≥0.999（kind=exact，否则 near）；`static`=段内平均动量（左右两侧逐帧相邻余弦差的平均，取较大侧）≤ `static_motion_threshold`（默认 0.015；口播/静景易误判，需人/大模型确认）；`needs_llm_review` 恒为 true；`confidence`=`mean_similarity`；`left_block/right_block` 已移除。
  - `--plan` 候选（与单视频字段集不同）：`index, out_start_t, out_end_t, segment, left_segment, right_segment, within_segment, cross_segment, video_id, src_start_t, src_end_t, left, right, lag_frames, lag_s, frames, hit_frames, hit_ratio, all_hit, min_similarity, mean_similarity, coverage, confidence, evidence_score, exact, kind(exact|near), static, needs_llm_review`；其中 `left/right` 各为 `{out_start_t, out_end_t, segment, video_id, src_start_t, src_end_t, crosses_segments}`（`crosses_segments` 标跨段命中段）。**第 15 批跨段字段**：`left_segment`/`right_segment` 为左右起始帧所在计划段号（1 起）；`cross_segment=true` 当左右起始段不同，或左右任一命中帧区间跨越多段（`within_segment` 为其取反，二者互斥互补，覆盖左右同段与左右不同段）。**plan 候选不含** `left_idx/right_idx/left_start_t/left_end_t/right_start_t/right_end_t`（`--fields` 别照抄单视频字段，否则有候选时报 `FIELDS_INVALID` 退出 2）。成片时间 = 段前累计时长 + (源时间 − 段起点)；按计划段顺序拼 `[start_t,end_t)` 已索引帧检测跨段重复。
  - `source_overlaps[]`（仅 `--plan` 有效，单视频为 `[]`）：同视频段间源区间重叠/相同（短于 `min_frames` 也能发现）：`segment_a, segment_b, video_id, a_start_t, a_end_t, b_start_t, b_end_t, overlap_start_t, overlap_end_t, overlap_s, ratio, identical, kind(identical|overlap)`。
  - `stats`：`frames, lags, comparisons, runs_total, runs_considered, candidates, clusters_merged, truncated, min_frames, elapsed_s`，第 15 批起另有 `total_candidates, cross_segment_candidates, same_segment_candidates`（`candidates`=实际输出候选数；`total_candidates`=已接纳（聚类去重后）的候选总数，`--only-cross-segment` 时大于输出数；`cross_segment_candidates`/`same_segment_candidates` 分别计数跨段/同段；单视频模式 `total_candidates=len(candidates)`、跨段/同段为 0）。（`runs_total`=连续命中段总数含短于 `min_frames` 的；`runs_considered`=frames ≥ min_frames 进入均值/评分判定的段数）。旧 stats 字段 `windows/blocks_scanned/blocks_flagged/window_pairs/runs_raw` 与候选字段 `left_block/right_block` 已移除。
- **错误**（`--json` 给单行 `{schema_version,ok:false,error:{code,message,hint}}`，文本走 stderr 中文红色提示）：`REPEATS_ARGS` 退出 **2**（VIDEO 与 `--plan` 同时/都没给、`--min-frames` 与 `--window` 同时给、`--min-frames`/`--window` <1、阈值不在 (0,1]、负 min-gap、max-candidates<1 等）；`REPEATS_NOT_INDEXED` 退出 1（视频未 analyze/prep 入库或缺帧/向量；含 `--sheet true` 把 `true` 当 VIDEO 的情形）；`REPEATS_PLAN` 退出 1（计划不存在/无效/时间轴内无已索引帧）；`REPEATS_FAILED` 退出 1（其他兜底）。`--fields` 只对 `--json` 生效，非法 `FIELDS_INVALID` 退出 2；候选只代表画面向量相似，**非语义判定、不自动删**，是故意重复还是该保留由大模型/人看图最终判断（`needs_llm_review:true`）。第 15 批补充：`--only-cross-segment` 用于单视频报 `REPEATS_ARGS` 退出 2；带值布尔词/`=值` 走纯开关用法错退出 2；过滤后为空时 hint 会说明同段候选数并提示去掉开关查看（`source_overlaps` 仍单独列出）。
- **示例**：单视频 `cutlens repeats my.mp4 -w ws --json --fields candidates.index,candidates.left_start_t,candidates.right_start_t,candidates.confidence,candidates.kind,candidates.static,candidates.evidence_score,stats`；按计划 `cutlens repeats --plan plan.json -w ws --json --fields candidates.index,candidates.out_start_t,candidates.out_end_t,candidates.segment,candidates.video_id,candidates.src_start_t,candidates.src_end_t,candidates.left.crosses_segments,candidates.confidence,candidates.kind,candidates.static,candidates.frames,candidates.evidence_score,source_overlaps,stats`；只看跨段重用 `cutlens repeats --plan plan.json -w ws --only-cross-segment --json --fields candidates.index,candidates.cross_segment,candidates.left_segment,candidates.right_segment,stats.cross_segment_candidates,stats.same_segment_candidates`；确需看图再 `cutlens repeats --plan plan.json -w ws --sheet`。

## 全局输出预算与 `result`（第 13 批）

- **预算**：默认 **6000 字符**（stdout 字符数）；`CUTLENS_OUTPUT_BUDGET` 可调（非整数/负数回退默认；`0`=关闭）；任意命令任意位置可加 `--max-output N`（也支持 `--max-output=N`；0=关闭）或 `--no-output-budget`（不带值开关；后跟 `true/false/1/0/yes/no/on/off` 等布尔词或写成 `=值` 报用法错退出 2，其他裸值不会被当值消费、可能落到命令/位置参数）；CLI 覆盖 env。未超限：stdout 逐字节不变、退出码不变、stderr 不受影响。`-h/--help/--version` 与 `view` 不捕获不落盘。
- **超限落盘**：完整输出原样写入，目录优先级 `CUTLENS_OUTPUT_DIR` → 显式 `-w/--workspace` 的 `<ws>/outputs` → 无 `-w` 时 `~/.cache/cutlens/outputs`；文件名 `<YYYYMMDD-HHMMSS-mmm>_<安全命令名>_<sha1前10>.json|txt`（同内容幂等复用同文件；异内容极罕见同名加 `-2`… 后缀；独占创建不覆盖）。落盘失败：stderr 警告 + 安全降级为内联截断/摘要回执（JSON 带 `spill_error`/`truncated:true`、`spilled:false`），退出码保持原命令结果。
- **JSON 回执**（stdout 单行）：`schema_version`/`ok` 在最前（保留原值，错误输出保留 `ok:false` 与退出码），随后可内联的小标量摘要、`output_budget{limit_chars, actual_chars, spilled, full_output?, command, root_type, keys/keys_truncated/omitted_keys/omitted_keys_more 或 length/item_types, spill_error?/truncated?}`、`hint`（提示 `result show` 读取）；可含顶层 `full_output`。按预算逐级瘦身，最小保留 `{schema_version,ok,output_budget}`。`--fields` 在预算前生效，回执仍反映字段裁剪。超限后 stdout 不再是原 JSON；从 `output_budget.full_output`（或顶层 `full_output`）取路径。
- **文本回执**：`[输出超预算] 原输出 N 字符 > 预算 M；完整内容已保存：<path>` + `--- 开头 ---` head + `--- 省略 K 字符 ---` + `--- 结尾 ---` tail + 下一步提示（`result show ... --head/--tail/--lines/--grep`）；预算极小时退化为仅路径提示或安全截断。
- **`result show PATH [--fields F] [--path DOTTED] [--limit N] [--offset N] [--json] [--head N] [--tail N] [--lines A-B] [--grep TEXT]`**：读取落盘 JSON/文本；默认**只给摘要**：
  - JSON 默认：`root_type/key_count/keys[{key,type,length?,value?}]`（前 50 键；超长标 `keys_truncated`）或数组 `length/item_types` 或标量预览；`--json` 给 `{schema_version,ok,path,format:"json",size_bytes,chars,...summary,hint}`。
  - JSON 选择器：`--path DOTTED` 取子树（如 `segments`、`segments.0.start_t`、`$` 根）；`--limit/--offset` 对数组切片（先 path 后 slice；非数组报 `RESULT_ARGS`）；`--fields F` 复用 agentout 投影（逗号+点路径、list 逐元素、保留所选对象中存在的 `schema_version/ok`）；顺序 path→切片→fields；选择器输出直接是所选 JSON（不套摘要外壳）。JSON 文件不支持 `--head/--tail/--lines/--grep`。
  - 文本默认：路径/行数/字节/字符/前 3 行预览 + hint；`--json` 给 `{schema_version,ok,path,format:"text",size_bytes,chars,line_count,preview,hint}`。模式四选一：`--head N`、`--tail N`、`--lines A-B`（1 起始，A≤B，也接受单数字）、`--grep TEXT`（子串；命中默认显示 20 条，可 `--limit/--offset` 分页；`--offset` 越界给空页提示）；`--json` 各模式返回带 `mode/.../content` 或 `matches[{line,text}]/match_count/truncated/offset/limit` 的结构化 JSON；文本 `--limit/--offset` 仅可配 `--grep`；文本不支持 `--fields/--path`。
  - **`result show` 自身输出也受全局预算约束**（大结果再次落盘回执，可链式 `--max-output`）。
  - 错误：`RESULT_NOT_FOUND`（路径不存在，退出 1）、`RESULT_INVALID`（坏 JSON/非 UTF-8/读文件失败，退出 1）、`RESULT_ARGS`（参数/语法/范围/模式冲突/字段非法，退出 2）；`--json` 单行结构化错误，文本走 stderr。
- **`result list [-w ws] [--json]`**：列出已落盘输出（新→旧）：无 `-w` 列 `~/.cache/cutlens/outputs`；`-w` 列 `<ws>/outputs` 与 `<ws>/.cutlens/outputs`（去重）；`CUTLENS_OUTPUT_DIR` 优先只列该目录。`--json`：`{schema_version,ok,dirs,count,outputs[{time,timestamp,command,format,size_bytes,size,name,path}]}`；空目录给 `count:0`（文本「暂无落盘输出」）。未知命名 `.json/.txt` 回退 mtime/文件名，落盘命名按约定解析命令/时间。
- **示例**：`cutlens status -w ws --json --max-output 800` → 回执里 `output_budget.full_output` → `cutlens result show "<full_output>" --json`（结构摘要）→ `cutlens result show "<full_output>" --fields workspace,video_count --json` 或 `--path videos --limit 5 --offset 0 --json`；文本 `cutlens result show "<full_output>.txt" --grep "候选" --limit 20`；`cutlens result list -w ws --json`。

## `--fields` JSON 字段投影（第 11 批）

所有带 `--json` 的命令（analyze/search/asset list/search/sheet/beats/lint/auto/flow-check/qc/bill/scorecard/score/plansnap/render/preview/prep/matte/read-log/speech/status/notes/shots 等）均支持 `--fields TEXT`：

- 格式：英文逗号分隔字段名，支持点路径（如 `video_id,segments.start_t,segments.end_t`）；list 逐元素投影（如 `shots.index,shots.start_t` 对 `shots` 每个元素取字段；`modified.changes.field` 会投影每个 modified 的 changes 每个元素的 field）；共享前缀自动合并到同一父对象。
- 始终保留 payload 中存在的 `schema_version` 与 `ok`（元字段在前，其余按 `--fields` 顺序）；字段名必须与完整 `--json` 输出一致。
- 不带 `--fields` 时输出逐字节不变（紧凑单行）；非 `--json` 时忽略 `--fields`（文本输出不变）。
- 字段不存在（列出该层可用字段与 hints；list 内定位到 `path[i].field`；对标量取子字段报「不能取子字段」）、空字段/多余逗号、点路径空段或含空白 → 单行 `{schema_version,ok:false,error:{code:"FIELDS_INVALID",message,hint}}` 退出 **2**（错误响应体本身不做投影）。
- 常用示例：`shots <vid> -w ws --summary --json --fields video_id,shots.index,shots.start_t,shots.end_t`；`render plan.json --dry-run --json --fields expected_duration,segments.start_t,segments.end_t`；`lint plan.json --summary --json --fields errors,warnings,rule_counts`；`plan diff plan.json -w ws --json --fields summary,counts.modified,unchanged_indexes,modified.changes.field`；`qc out.mp4 --json --fields verdict,ok,duration.actual,issues.code`；`plan snapshot plan.json -w ws --json --fields rev,created,segment_count`；`repeats --plan plan.json -w ws --json --fields candidates.index,candidates.out_start_t,candidates.out_end_t,candidates.segment,candidates.video_id,candidates.src_start_t,candidates.src_end_t,candidates.left.crosses_segments,candidates.confidence,candidates.kind,candidates.static,candidates.frames,candidates.evidence_score,source_overlaps,stats`；`preview plan.json --segment 1 --json --fields ok,segment,frames.src_frame,frames.src_t,effects.type,sheet`；`speech clip.mp4 -w ws --json --fields duration,speech_segments.start_t,speech_segments.end_t,total_speech_s,warnings`。
- **第 13 批全局输出预算**：`--fields` 在进入预算前生效；超预算时落盘的是已投影的输出，回执仍保留字段裁剪效果；`result show --fields` 复用同一投影（始终保留所选对象中存在的 `schema_version`/`ok`）。

## plan 快照与增量（第 11 批）

| 命令 | 说明 |
|---|---|
| `plan snapshot PLAN.json [-w ws] [--json] [--fields F]` | 手动保存快照（`source:"manual"`）：按语义字段规范化 plan 后内容寻址写 `<ws>/plans/snapshots/<sha256>.json` 并更新 `<ws>/plans/latest.json`。同内容幂等（`created:false`，不重写快照、仍更新 latest）；损坏/被篡改的快照在同位内容重存时自愈（`created:true`）。`--json`：`schema_version/ok/workspace/plan/snapshot/rev/created/created_at/segment_count/source/source_plan/snapshots_dir`。文本：「已保存/快照已存在（同内容幂等）：rev（N 段）」+ 目录。 |
| `plan snapshots [-w ws] [--json] [--fields F]` | 列出快照（按 `created_at` 倒序，标 `latest`）。`--json`：`schema_version/ok/workspace/count/latest/snapshots[{snapshot,rev,created_at,source,source_plan,segment_count,latest}]/snapshots_dir`；空工作区 `count:0, latest:null` 退出 0；跳过损坏快照文件。文本每行 `* rev 时间 N 段 source 来源plan`。 |
| `plan diff PLAN.json [--against last\|快照id/唯一前缀] [-w ws] [--json] [--summary] [--fields F]` | 新 plan 对比基准快照（默认 `--against last`，也接受 `latest`、完整 64 位 id 或唯一前缀），只输出增量 delta；**只读对比、不新增快照**。文本默认多行：首行摘要（如 `3 段：1 段修改、2 段未变（可跳过重读）`，有全局变更追加 `；全局 N 项变更`）→ `+ 段 N …` / `- 段 N …` / `~ 段 N rev old→new · 变更：field old→new · 时长 a→b` / `全局 field old→new` / `成片 a→b（±d） · 受影响成片时间 x~y` / `未变段（可跳过重读）：1,3`；`--summary` 只输出首行摘要（若同时给 `--json` 则以 JSON 为准）。`--json`：`schema_version/ok/against{snapshot,rev,created_at,source,source_plan}/new{fingerprint,rev,segment_count,plan}/changed/summary/counts{old_segments,segments,added,removed,modified,unchanged,global}/unchanged_count/unchanged_indexes/added[]/removed[]/modified[]/global[]/film{old_duration,new_duration,delta,affected_range}`。 |

- **delta 条目**：`added[]`/`removed[]`：`index`（removed 用 `old_index`）/`rev`/`video`/`start_t`/`end_t`/`duration`/`film_start`/`film_end`/`reason`；`modified[]`：`index`/`old_index`/`rev`/`old_rev`/`changes[{field,old,new}]`/`duration{old,new,delta}`/`film{old_start,old_end,new_start,new_end}`；`global[]`：`{field,old,new}`；`unchanged_indexes` 是新 plan 中未变段的 1 基下标（diff 未提及的段视为未变，禁止重读其 shots/notes/故事板/单帧）。段序插入/删除不把后面未改段误报为修改（段指纹不含下标）；replace 区间内按 6 字段相似度配对，剩余才计新增/删除。
- **语义字段**：段 `video/start_t/end_t/reason/transition_after/effects/matte`；全局 `video/intent/style/fade_out/black_tail/subtitles`（兼容 `subtitle` 别名；`black_tail` 缺省按 `fade_out>0 ? 0.5 : 0`）。忽略 JSON 空白、键序、未知字段；数值按 6 位小数归一；`revision = sha256(规范化 plan)`，`rev` 取前 12 位。
- **自动留痕**：`render PLAN --dry-run` 仅当 `report.ok` 成功、`render PLAN` 仅当成片成功后自动保存快照（`source:"render --dry-run"` / `"render"`）；`--json` 多 `plan_snapshot{snapshot,rev,created,segment_count}`，文本多一行 `plan 快照：rev（N 段；改完用 cutlens plan diff <plan> --against last）`。失败（预检不过/渲染失败/未产出）不写；快照写失败只 stderr 黄字警告「plan 快照未写入…不影响成片」且 `plan_snapshot` 缺省。`auto` 不自动留快照（`auto --render` 走 `render_plan`，不经过 CLI 留痕；需 `plan snapshot` 或 `render --dry-run`）。
- **边界**：`film` 时间线是计划级估算——段主区间=`段时长 − 前重叠 − 后重叠`，旧字符串转场约 `min(1.0, max(0.2, dur))`，`black_tail` 计入；按请求秒计算、不含帧格取整/吸附/实际编码，实际以 `render --dry-run`/`<out>.cuts.json` 为准。`affected_range` 由新增/删除/修改段的成片区间、全局字段影响区间合并得出；无任何变更/影响时为 `null`。
- **错误**（`--json` 结构化 `{schema_version,ok:false,error:{code,message,hint}}`，退出 1；文本为中文错误）：`PLAN_NOT_FOUND`、`PLAN_INVALID`（非 JSON/非对象/缺 segments/段缺合法 start_t/end_t/end_t≤start_t 等，带 JSON 行列号）、`SNAPSHOT_MISSING`（`plans/latest.json` 不存在）、`SNAPSHOT_NOT_FOUND`（引用无效或找不到快照）、`SNAPSHOT_AMBIGUOUS`（前缀匹配多个）、`SNAPSHOT_INVALID`（指针/快照损坏、内容与 id 不一致）、`SNAPSHOT_WRITE_FAILED`（写盘失败，仅 `plan snapshot` 手动命令）。`--fields` 非法另报 `FIELDS_INVALID` 退出 2。

## 场记（语义固化）

| 命令 | 说明 |
|---|---|
| `notes import VID FILE [--json]` | 导入场记 JSON：`[{"shot":1,"text":"…","audio":"可选"}]` 或 `{"notes":[...]}` + 章级 `{"chapter":1,"start_t":0,"end_t":60,"text":"…"}`。`--json` 返回 `{ok,video_id,imported,file}`；失败也是 JSON（`NOTES_FILE_NOT_FOUND/NOTES_VIDEO_NOT_FOUND/NOTES_IMPORT_FAILED`）。 |
| `notes import --manifest M.json [--json]` | 批量导入：`M.json` 为数组 `[{"video":"…","file":"…"}]` 或 `{"items":[…]}`；`file` 相对清单目录；逐项隔离失败，返回 `{ok,count,succeeded,failed,results[]}`；有失败退出 1。 |
| `notes list [VID] [--json]` | 不带 VID 列有场记的视频及条数（`videos[]{video_id,name,duration,shot_count,chapter_count,count}`）；带 VID 同 `show`。 |
| `notes show VID [--json]` | 返回该视频全部场记 `{video_id,name,duration,count,shot_count,chapter_count,shots[],chapters[]}`（反复剪辑只查这里）。 |
| `notes clear VID [--json]` | 清空场记。 |

## 计划与校验

| 命令 | 说明 |
|---|---|
| `lint PLAN.json [-r/--recipe NAME] [--style standard\|long_take\|story\|full_clip] [--summary] [--json] [--strict] [--fields F]` | 计划规则校验：R1 开场钩子、R2 单段时长、R3 信息间隔、R4 转场合法、R5 渐隐黑仅收尾、R6 必填 reason、R7 matte 语法、R8 字幕语法/重叠、R9 重叠转场对象与 `effects`（未知类型/参数、越界、末段重叠、effects+matte 互斥、matte 段参与重叠、自定义模块/callable/字体/图片可用性；R4/R5 跳过对象 transition_after；`full_clip` 不抑制 R9）。**第 11 批**：effects 与相邻重叠不再报错（可共存）；effects+matte 互斥、matte 不参与重叠、effects 越界/空帧区间仍报 R9 error。**第 12 批**：`long_take`（别名 `story`，归一后 style 为 `long_take`）为叙事长镜头档（保留长镜头/少量精剪），`full_clip` 为整段保留原片档；两者都只抑制 R1/R2/R3 节奏建议（进 `suppressed`/`suppressed_rules` 可追溯），R4–R9 结构/正确性照常校验；也可在 plan 顶层写 `"style":"long_take"\|"story"\|"full_clip"`（CLI 覆盖 plan）；未知 style 错误列出 `long_take` 与别名 `story`。`--summary` 只给计数/规则分布/被抑制数（error 仍列明细）；`--json` 常规含 `style/suppressed`，`--summary --json` 含 `rule_counts/suppressed_rules` 且 `findings` 只列 error；`--strict` 不把被抑制建议算失败。退出码 0 / 3 / 1。 |
| `score PLAN.json [--json]` | 只计划代理评分（非成片实测）。 |
| `polish PLAN.json [-o out.json] [--radius] [--delta] [--json]` | 剪点微调建议（本地零 token；建议，由人裁）。 |
| `scorecard [--json]` | 只读工作区记分卡：R_est、读图计量（`reads`，未记录 read.image 时 `measured=false/status="未记录 read.image"` 且明确「0 不代表真没读图」并给 `read_log_command`；记录后按 `read-log` 的 read.image 事件统计）、耗时、场记覆盖等（估算）。 |
| `bill [--json]` | 消耗账单 v2：同素材基线、视觉双口径、文本/ASR 分项、本地抠像耗时台账（估算上界）；第 12 批增顶层 `reads` 与 `hints`（同 scorecard 的未记录提示），文本读图行同步。 |

## 渲染

`render PLAN.json -o out.mp4 -w ws [--dry-run] [--json] [--fields F] [--music BGM] [--music-volume auto|0.5] [--music-replace] [--music-duck|--no-music-duck] [--music-duck-db 8] [--music-fade-in 1] [--music-fade-out 1.5] [--music-start 0] [--snap-beats] [--snap-motion] [--fps auto|N] [--fps-compensate|--no-fps-compensate] [--subtitle FILE]... [--subtitle-text 文案 --subtitle-start S --subtitle-end E]...`

- 纯开关不带值：`--snap-beats --snap-motion --music-replace --music-duck --no-music-duck --fps-compensate --no-fps-compensate`（加 `=true`/`true` 会报用法错误）。
- **BGM `--music-volume auto` / duck（第 12 批）**：`--music-volume` 默认 `0.5`（旧行为不变），也接受 `auto`；`auto` 用 ffmpeg ebur128 实测 LUFS——叠加模式 BGM 对齐「原声综合响度 − 8 LU」，`--music-replace` 对齐 `-16 LUFS`；原声无音轨/静音时改按 `-16 LUFS` 对齐 BGM 并记录 `auto_fallback`；BGM 无音轨/不可测按 0 dB 回退并记录；增益夹 -60..+40 dB。`--music-duck` 用原声作侧链 `sidechaincompress`（ratio 4、attack 20ms、release 250ms、knee 2.5，默认压 8 dB）动态压低 BGM；`--music-duck-db` 范围 `0..30`（0=不压低）。默认策略：`auto` 默认开 duck，显式数值音量默认关；`--music-duck/--no-music-duck` 覆盖；`--music-replace`、原声无音轨、原声静音/不可测、db=0 跳过并写 `duck_skipped_reason`（`music-replace`/`original_no_audio`/`original_silent`/`duck_db_zero`/`music_no_audio`）。非法参数 `MUSIC_VOLUME_INVALID`/`MUSIC_DUCK_DB_INVALID`（`--json` 结构化错误、退出 2）。`cuts.json.music` 与 `render --json` 的 `music` 增 `volume_mode/volume/computed_gain_db/original_lufs/music_lufs/auto_fallback/duck_requested/duck/duck_db/duck_threshold_db/duck_skipped_reason`（`render --json` 顶层也放 `music/volume_mode/computed_gain_db/original_lufs/music_lufs`），文本显示 `音量 auto→…dB`、`duck …dB`/跳过原因，事件 `render.music` detail 同步。`--dry-run --json` 按源段拼接估算原声 LUFS + 实测 BGM LUFS（同决策函数），返回 `music_audio` 及顶层 `volume_mode/computed_gain_db/original_lufs/music_lufs/music_duck/music_duck_db/music_duck_requested/music_duck_skipped_reason`，文本多「配乐处理：…」行并提示为预估、成片以 render 实测为准；不写出片/片段/cuts.json。
- `--fps auto` 默认开帧补偿；显式 `--fps N` 默认关（保旧行为），可显式开关覆盖。
- `--dry-run --json` 与实渲同源规划：`parts/seams_out/seams_planned/cuts/cuts_fixed/cut_stats/music_grid/beats_film/snaps` 与渲染后 `<out>.cuts.json`（schema v3）逐项相等（第 10/11 批含 `overlaps/effects`）。`--dry-run` 只预检与估算：**不写出片/片段/cuts.json**；成功后仅在工作区留 plan 快照（见上节 `plan`，`--json` 多 `plan_snapshot`）；预检失败 `ok:false, errors[]` 且不写快照；`will_write` 只列将要写的成片与 cuts 路径。
- **第 11 批组合规则**：段内 `effects` 可与相邻重叠共存（重叠窗内 A 尾/B 头先套各自段 effects 再进转场）；`--snap-beats`（配乐/源节拍）与 `--snap-motion`（静止点）可与重叠/effects 同用——先吸附改段边界（含首尾联动/越界放弃），再用吸附后时长做重叠/effects 校验与 parts 分配；吸附后若重叠约束非法（重叠≥段时长、主区间/重叠不足 1 帧等）报中文 `PlanError`（dry-run 进 `errors[]`）。仍拒绝：同段 effects×matte、matte 段参与重叠、透明导出带重叠/effects。
- `cuts.json` v3：`seams_out`（实际剪点）、`seams_planned`、`cuts[]`（`index/after_part/after_type/segment/requested_t/actual_t/delta_ms/nearest_beat_t/beat_err_ms/comp_fixed`）、`cut_stats`、`cuts_fixed`、`parts[]`（`type/dur/requested_dur/actual_dur/frames/delta_ms`；第 10 批新增 `type="overlap"`）、`frame_check`（ffprobe 实测）/`frame_mismatches`、`music_grid`、`subtitles`、第 10 批新增 `overlaps[]` 与 `effects[]`（见下节）、**第 15 批新增 `internal_cuts[]`**（保留段内的源片快切点映射到成片：`{segment(1起), out_t, source_t}`，来自工作区 `scenes.get_scene_cuts`（有 `scene_cuts` 缓存读缓存，无缓存按需检测一次并写回；已入库源首次可能有一次性检测耗时），严格落在段源区间内部不含首尾边界；仅未入库/工作区数据不可用/源缺失/检测失败/无快切点时为空数组，不阻断渲染）。透明单段直出不锁帧（`fps_compensate=false`，`overlaps/effects` 为空数组）。
- `render --json` 摘要含 `output/cuts_file/fps/fps_compensate/cuts_fixed/cut_stats/music_bpm/music_conf` 等，第 11 批多 `plan_snapshot{snapshot,rev,created,segment_count}`（成功自动留快照后；写失败或缺省时不出现）；`--dry-run --json` 额外含 `overlaps/effects/segments/subtitles/will_write/qc_preflight`（第 15 批：`qc_preflight{internal_cuts[], soft_seams[], warnings[]}`，见下节「qc 预检与内部剪点」），`overlaps/effects/parts/cuts` 等与实渲 cuts.json 逐项相等。文本渲染成功打印 `plan 快照：rev（N 段；改完用 cutlens plan diff <plan> --against last）`；dry-run 文本同样打印该行并多「qc 预检：内部源剪点 N 个 · 硬接缝 M 处 · 疑似软接缝 K 处」及各接缝/前 8 个内部剪点明细。
- 兼容字段 `matte`/`subtitles` 详见 `matte-subtitles.md`。
- `view -w ws`（默认 http://127.0.0.1:8765）看过程。

## 第 10–11 批：重叠转场与段内逐帧特效（完整参数）

计划字段（旧字符串 `transition_after: "素材id"` 仍走独立插片，不缩短时长、不改旧行为）：

- **重叠转场**：`"transition_after": {"overlap": 0.6, "effect": "slide", "direction": "left"}` 或 `{"overlap":0.6,"effect":{"type":"slide","params":{"direction":"left"}}}`；`duration` 等价 `overlap`；缺省 effect=`dissolve`。顶层其余键并入 effect params。每段主区间 = 段源时长 − 前重叠 − 后重叠，必须 >0 且 ≥1 帧；重叠秒数至少 1 帧；最后一段不能重叠；成片净缩短 Σ 实际重叠秒；重叠窗帧数按成片 fps 由 `_build_parts` 同一套累积帧格分配。**第 11 批**：可与 `--snap-beats/--snap-motion` 同用（吸附先改段边界，再按吸附后时长校验重叠约束与分配帧数）。
- **段内效果**：`"effects": [{"type":"mask_focus","start_t":0.0,"end_t":1.2,"params":{...}}, {"type":"custom","start_t":1.2,"params":{...}}]`；`start_t/end_t` 相对该段源入点秒，`end_t` 省略=段尾；生效帧区间 `[round(start_t*fps), round(end_t*fps))`，相对**段局部帧**（源入点=0；含头/尾重叠帧，`head+main+tail` 连续）；不改时长；多效果按列表顺序叠加。**第 11 批起可与相邻重叠共存**：重叠窗内 A 尾帧、B 头帧先套各自段 `effects`（同一效果跨主区间/重叠窗保持连续 `t/u` 进度），再进转场 `fn(out_frame,in_frame,u,ctx)` 合成。也支持 `{"start_t":..,"end_t":..,"effect":{"type":..,"params":..}}`（或 `"effect":"mask_focus"` 字符串+params）。

### 内建转场参数

| effect | 参数（默认值） | 说明 |
|---|---|---|
| `dissolve` | `easing=linear` | 叠化；easing 可选 `linear/smoothstep/ease_in_out/ease_out/ease_in` |
| `slide` | `direction=left`、`easing=ease_in_out`、`shadow_px=96`、`shadow_strength=.55`、`shadow_color=#000000`、`motion_blur=0` | 整屏推移（left 向左滑出/新画面从左? 实际：left=A 左移出、B 从右滑入；right/up/down 对称）。阴影落在 A 侧、贴边界最强、宽度按画布高/720 缩放；`motion_blur` 0..16 帧内沿运动方向多位置平均 |
| `wipe` | `direction=left`、`easing=ease_in_out`、`feather=.04` | 羽化划像；feather 为画布宽/高比例；left/up 从左上起始揭示，right/down 反向 |
| `shrink_swap` | `easing=smoothstep`、`min_scale=.46`、`slot_span=.235`、`arc=.125`、`radius=28`、`rim_color=#f2c87a`、`rim_px=2`、`rim_strength=.7`、`shadow_px=22`、`shadow_strength=.5`、`shadow_blur=14`、`shadow_color=#000000`、`bg=#14100c`、`vignette=.75` | 三阶段：A 缩至小卡左位+B 右位淡入 → 两张圆角小卡沿上下弧线互换（A 上/B 下）→ B 放大满屏、A 在右位淡出。尺寸按画布高缩放（rim_px/radius 基准 720p）；radius 0=直角；bg/vignette 为暖深背景与暗角 |

内建/自定义转场均为 `fn(out_frame, in_frame, u, ctx)`，`out_frame`=A 滑出帧、`in_frame`=B 滑入帧，`u=(k+0.5)/N`，返回 uint8 RGB `(H,W,3)`。

### 内建段内效果 `mask_focus`

| 参数 | 说明 |
|---|---|
| `shape` | `circle`（默认）/`ellipse`/`rect`/`rounded_rect`/`heart`/`text`/`image` |
| `width=.5`、`height?`、`center=[.5,.5]` | width/height 为画布宽/高比例（0.01..2），center 为归一化中心（可略超出 0..1） |
| `keyframes` | `[{t, width?, height?, center?, scale?}]`，t 相对效果起点秒；省略字段继承顶层的 width/height/center；`scale` 乘基准 width；默认 `keyframe_mode=per_segment` 按 `easing`（默认 `smoothstep`）逐段插值，区间外保持首/尾值 |
| `keyframe_mode`（别名 `keyframe_easing`） | `per_segment`（默认，旧行为）/ `global`（easing 在首尾关键帧整段只应用一次再按归一化位置插值；中间关键帧不再速度归零；两关键帧与旧行为一致）/ `continuous`（逐通道单调三次 Hermite PCHIP，C1 连续速度，忽略 `easing`）。两字段同给同义值合并、冲突报错；别名 `segment`→`per_segment`；非法值报错；无 `keyframes` 时只校验取值不生效。`continuous`：重复 `t` 后者覆盖、缺失 `height` 不补（只对有 height 的关键帧建通道，全程无 height 则 None）、区间外保持首/尾、结果按相邻节点夹取不超调；`global` 重复 `t` 同样后者覆盖；单关键帧/全同 t 恒定。旧计划不写该字段时参数不变 |
| `fade_in=0`、`fade_out=0`、`strength=1` | 强度包络：fade_in 在效果开头线性升，fade_out 在效果结尾前线性降；总乘 strength（0..1） |
| `outside_opacity=.35`、`outside_color=#000000` | 圈外 = 原图×outside_opacity + outside_color×(1−outside_opacity)（再乘包络）。1=不压暗；0=完全换 outside_color（如 `#140c08` 深暖黑配 .045） |
| `feather=0` | 蒙版边缘羽化像素（对 L 蒙版 GaussianBlur） |
| `halo_color=#ffc56b`、`halo_blur=0`、`halo_strength=0` | 圈外光晕：blur(mask)×(1−mask)×2 加色，blur/halo_strength 都 >0 才生效 |
| `rim_color=#ffd98a`、`rim_blur=0`、`rim_strength=0` | 内缘描边：clip((mask−blur(mask))×2) 混入 rim_color；rim_blur/rim_strength 都 >0 才生效 |
| `pulse` | `{amount=0,max .5, hz=1.6, phase=0}`：width/height 乘 1+amount·sin(2π·hz·t+phase) |
| `invert=false` | 反转聚焦区（圈外/圈内互换压暗效果） |
| `radius` | 仅 `rounded_rect` 圆角像素（默认 18% 短边） |
| `text`、`font?`、`font_size=140`、`line_spacing=.08` | `shape=text`：text 必填（`\n` 换行）；font 为相对计划目录路径或系统字体路径，缺省用候选（Windows msyh.ttc/simhei.ttf、macOS PingFang、Linux Noto → Pillow 默认字体）；font_size 为栅格化像素，成品蒙版按 width 等比缩放 |
| `image` | `shape=image`：相对计划目录图片路径；有 alpha 用 alpha，否则用灰度亮度作单通道蒙版（白=聚焦）；按 width 等比缩放，height 给定时等比内接 |

段内回调（内建与 custom 共用）`fn(frame, t, u, ctx)`：`t=(effect_frame_index+0.5)/fps`（相对效果起点秒），`u=(effect_frame_index+0.5)/effect_frame_count`，返回 uint8 RGB `(H,W,3)`。

### 内建段内效果 `planar_replace`（第 15 批）

把海报/封面图片按透视贴到移动/倾斜的四角四边形区域（纯 numpy + PIL，无 OpenCV）。示例：

```json
{"type":"planar_replace","start_t":0.0,"end_t":2.0,
 "params":{"image":"poster.png","track":"track.json","fit":"contain","feather":1.0}}
```

| 参数 | 默认/范围 | 说明 |
|---|---|---|
| `image` | 必填 | 海报图片，相对计划目录的路径（PNG/JPG 等 PIL 可读；RGBA 透明度保留） |
| `track` | 省略=自动色键跟踪 | track JSON 相对计划目录路径；给了就只按 JSON 四边形贴图（缺失帧原样透传，不跑自动跟踪） |
| `frame_offset` | `0`（整数） | 找 track/自动跟踪键时加的帧偏移：`键 = 效果局部帧号 + frame_offset`（效果局部帧 0 基，`round(t*fps-0.5)`） |
| `expand` | `1.0`，`(0,100]` | 围绕四边形质心缩放四角（>1 外扩、<1 内缩） |
| `feather` | `1.0`，`≥0` | 四边形内边缘羽化；`≥1` 按像素，`<1` 按四边形最小边长比例；0=硬边 |
| `background` | `null`（透明） | 画布底色：`#RRGGBB`/颜色名，或 `[top_hex, bottom_hex]` 上下渐变；缺省透明（海报透明处透出原画面） |
| `fit` | `contain` | `contain`（等比完整放入安全区，留 padding 边）/`cover`（铺满裁切）/`stretch`（拉伸铺满安全区） |
| `padding` | `0.02`，`0..0.45` | contain/stretch 安全区内边距（画布比例） |
| `image_offset` | `[0,0]`，各 `-1..1` | 海报在画布内平移（画布宽/高比例） |
| `key_color` | `green`（`#008000`） | 自动色键颜色（色相由该颜色决定，默认 120°） |
| `hue_range` | `45`，`(0,180]` | 色相容差（度）；默认覆盖 75°..165°，含真实绿板 `#6b8155`/`#6f8456`（87°..90°） |
| `min_saturation` | `0.25`，`0..1` | HSV 饱和度下限（真实绿板 sat≈0.34，旧 0.35 会漏检） |
| `min_value` | `0.25`，`0..1` | HSV 明度下限 |
| `min_area_fraction` | `0.001`，`0..1` | 最大连通域面积须 ≥ `max(4 像素, min_area_fraction × 帧面积)`，否则该帧视为未检出（按缺失帧插值/透传）；0=只保留旧 4px 门槛 |
| `smooth_window` | `5`，`1..999` 整数 | 自动跟踪时序平滑窗（四角按窗口均值平滑；缺失帧先按有效帧线性插值，全缺失则全透传） |

- **track JSON**：`{"quads":{"<帧号>":[[x,y],[x,y],[x,y],[x,y]]}}`，也接受**扁平 8 数字写法** `{"quads":{"<帧号>":[x1,y1,x2,y2,x3,y3,x4,y4]}}`（两种等价；list/tuple/numpy 数组均可，如 `(4,2)` 或 `(8,)`；帧号是整数字符串，可带符号；坐标是与源帧同尺度的像素坐标）。每个 quad 必须是**凸四边形**：不能凹陷/自交/三点共线/面积≈0，且透视单应可逆；长度不是 4/8、元素非数字/布尔/非有限值（NaN/Inf）、凹/自交/共线都拒；四个角点可写任意循环或顺/逆时针顺序，两种写法统一归一化为 **TL→TR→BR→BL**（屏幕坐标正绕向、起点取 x+y 最小的角点，与自动跟踪输出一致）。非法 JSON/quad 在 `lint` R9 与 `render --dry-run` 即报中文错误（长度/类型/非有限等格式错误文案同时提示「4 个 [x,y] 角点的数组（TL→TR→BR→BL）」与「8 个数字的扁平数组 [x1,y1,x2,y2,x3,y3,x4,y4]」；凹陷/自交/共线/退化只报中文凸四边形/退化错误，提示角点按 TL→TR→BR→BL 环绕，不含双格式提示）；渲染/预览/hook（含 `ctx.planar_quads` 预扫表）时无效 quad 同样失败（不静默跳过，ctx 值同样兼容两种写法并归一化）；缺失帧原样透传。
- **自动色键跟踪（省略 `track`）**：对效果覆盖帧范围按渲染 fps 解码低分辨率（长边 ≤240px）连续帧 → HSV 色相/饱和度/明度阈值取掩膜 → 最大 4-连通域（面积须 ≥ `max(4 像素, min_area_fraction × 帧面积)`，否则该帧视为未检出）→ 边界点凸包 → 最小面积删点降为 4 角 → 映射回原帧尺度 → 缺失帧线性插值 + `smooth_window` 均值平滑；全缺失则全部透传。默认 `DETECT_DEFAULTS`：`key_color=#008000`、`hue_range=45`（75°..165°，含真实绿板 `#6b8155`/`#6f8456` 的 87°..90°）、`min_saturation=0.25`、`min_value=0.25`、`min_area_fraction=0.001`、`smooth_window=5`；最大连通域面积占帧比例低于 `min_area_fraction`（默认 0.1%）的噪点帧按缺失处理（插值补齐/透传），不把零星色块当目标。`render` 与 `preview` 都先预扫效果帧范围（`prepare_track_quads`，同一套插值/平滑，预览与成片一致）。`ctx` 带 `planar_quads` 时按预扫表查（缺失透传），否则对当前帧单帧检测。
- **贴图合成**：以四边形平均边长 `len_u × len_v` 建海报画布（上限 4096px；`fit`+`padding`+`image_offset`+背景/渐变，RGBA 预乘）→ 海报四角到目标 quad 求透视单应 → 对 quad 包围盒内像素反向映射 + 双线性采样 + alpha 合成（只改 quad 内，quad 外原画面不动）。`expand` 作用在 quad 上；`feather` 按归一化边距 smoothstep 衰减。
- **校验/错误**：`lint` R9 / `dry-run` 通过 `check_effect_available` 只读校验（`image` 可读、`track` 存在且 JSON/quad 合法，quad 两种写法都支持），不逐帧执行；参数未知/非法（含 `min_area_fraction` 越界/非数字）、缺 `image`、track/图片不存在、quad 长度/类型/非有限/退化/凹陷/自交/共线/不可逆、图片不可读均报中文 `EffectError`（lint R9 / dry-run `errors[]` / render 退出 1；格式类错误文案同时提示两种 quad 写法）。`planar_replace` 只能作段内 effect（不能当转场），遵守旧限制：同段 effects×matte 互斥、matte 段不参与重叠、透明导出不支持 effects。
- **如实边界**：自动跟踪是传统色键+凸包，不是 ML/光流——只适合纯色底/纯色框目标（默认绿幕色），光照变化、遮挡、反光、背景有同色物会漂或丢失（只取最大连通域）；四边形是凸包近似，目标被非凸遮挡或严重透视畸变时贴图会溢出/边缘不准；`smooth_window` 会让快速运动略有滞后（设 1 关平滑）；逐像素 numpy 反向映射，4K 画面/长段较慢；无 GPU 加速。

### 自定义插件 `custom`

`{"type":"custom","params":{"module":"fx_plugin.py","callable":"apply", ...任意参数...}}`（转场放在 `transition_after.effect` 下）。`module`：相对 `plan_path` 目录的 `.py` 文件，或先查计划目录同名点分模块文件/包，再按已安装模块 import；无 `plan_path` 时相对路径报错；`callable` 默认 `apply`。模块缓存按 mtime 失效。`ctx` 键：`width,height,fps,frame_index,frame_count,effect_frame_index,effect_frame_count,t,u,duration,params,plan_dir,effect_type,effect_index,segment_index`，转场另有 `after_segment,before_segment`；`ctx["params"]` 含 module/callable 及任意自定义参数。返回值必须是 numpy uint8 `(H,W,3)`；异常/返回 float/错尺寸转成中文 `PlanError`（含模块名与 callable）并删除半成品。**安全：渲染会执行本地 Python 代码，只运行可信计划**；dry-run/lint 仅加载模块检查 callable 存在，不逐帧执行。

### 同源元数据与限制

- `cuts.json` v3 新增：
  - `overlaps[]`: `{index, after_segment, before_segment, overlap, frames, duration, start_t, end_t, start_frame, end_frame, a_src_start, b_src_start, effect:{type,params}}`（段号 1 起；start_t/end_t 为成片秒；a_src_start=A 尾窗口源起点，b_src_start=B 头窗口源起点即 B 段 start_t）。
  - `effects[]`: `{segment, index, effect:{type,params}, start_t, end_t, frame_range:[f0,f1], frames, out_start_t, out_end_t}`（start/end 为段内相对秒；`frame_range` 相对该段局部帧 0 基、含头/尾重叠帧；out_* 为成片秒）。
- `--dry-run --json` 返回 `overlaps/effects` 同名字段，`parts/seams_out/seams_planned/cuts/cuts_fixed/cut_stats/snaps` 与实渲 cuts.json 逐项相等；`format_dry_run` 增「重叠转场：N 处 · 共 F 帧（重叠时长合计 …s）」「段内特效：M 个 · 共 F 帧」摘要。`--dry-run` 不写出片/片段/cuts.json；成功后 CLI 仅在工作区留 plan 快照（见 `plan` 节）。
- 校验/错误（第 11 批现状）：**仍拒绝**——同段 effects 与 matte 互斥、matte 段参与相邻重叠、透明导出不支持重叠/effects；**已放开**——effects 与相邻重叠共存、`--snap-beats/--snap-motion` 与重叠/effects 同用（吸附后重叠≥段时长/主区间不足 1 帧等报中文 `PlanError`，dry-run 进 `errors[]`）。其余：最后一段重叠/重叠≥段时长/不足 1 帧/effects 起点或终点越界/空帧区间/未知类型或参数/缺 module、text、image/插件错型或异常均报中文 `PlanError`（lint 对应 R9）；dry-run 对编排类错误返回 `ok:false, errors[]`，规格解析级错误抛 `PlanError`（CLI 退出 1）。
- 重叠窗音频 `acrossfade d=实际重叠秒 c1=tri c2=tri`（A 尾/B 头各取等长切片，无音轨侧用 anullsrc）；有重叠的接缝不再做旧响度均衡包络；effects 段原声沿用旧 `seam_fade_in/out`、片尾 `fade_out` 与 `apad=whole_dur`，视频 fade_out 由帧管线逐帧乘暗。无音轨源统一产出静音 AAC 轨，所有 part 可 concat -c copy。

## 特效预览 `preview`（第 15 批）

`preview PLAN.json -w ws --segment N [--frames "48,300"] [--count 6] [--sheet PATH] [--json] [--fields F]`

- **作用**：在选定源帧上执行计划某一段的 `effects`（内建 `mask_focus`/`planar_replace` + `custom` 插件），写出一张带标签拼图（每格 `#i f=<源帧号> t=<源秒>s`）；**不编码任何视频、不写片段/cuts.json、不留 plan 快照**。用来在 render 前目检特效（透视贴图位置、蒙版形状、插件输出），别整片重渲试错。
- **画布/帧率**：与 `render_plan` 同规则取计划主源（`segments[0].video` 或 `plan.video`）：宽 `min(1280, 主源宽)`（偶数）、高按比例（偶数）、`render_fps = min(主源fps, 30)`（百分比保留 3 位，无效报错）。`--segment/-s` 段号 1 起（按计划 `segments` 顺序）；`--frames` 帧号属于**所选段**的源视频，按所选段源 fps 换算源秒、再换算为段局部渲染帧号。
- **选帧**：`--frames "48,300"`（逗号/空白分隔的 0 基**源视频帧号**，去重保序，必须落在该段源帧范围 `[ceil(start_t*src_fps), ceil(end_t*src_fps))` 内，越界报 `PREVIEW_BAD_FRAMES` 退出 2）；省略 `--frames` 时按 `--count`（默认 6，须 ≥1）在段源帧范围内均匀采样（段帧数 ≤ count 时取全部）。
- **回调 ctx**：与 `fxrender.apply_segment_effects` 一致（`width/height/fps/frame_count/duration/params/plan_dir/frame_index/effect_frame_index/effect_frame_count/effect_index/effect_type/segment_index/t/u`）；**custom 插件会被实际执行**（同 render，仅限可信计划）。planar_replace 自动色键走同一 `prepare_track_quads` 预扫（插值/平滑与成片一致；默认 `key_color=#008000`、`hue_range=45`、`min_saturation=0.25`、`min_value=0.25`、`min_area_fraction=0.001`、`smooth_window=5`，面积小于门槛的噪点帧按缺失插值/透传）；track JSON 模式接受 4×[x,y] 角点与扁平 8 数字 `[x1,y1,x2,y2,x3,y3,x4,y4]` 两种等价写法，按段局部帧 `+ frame_offset` 查表，缺失帧透传。
- **输出**：默认拼图写 `<计划目录>/<plan 文件名去后缀>_seg<N>_preview.jpg`；`--sheet PATH` 可改路径（支持 `.jpg/.jpeg/.png/.webp`，相对当前目录）。`--json`：`{schema_version:1,ok:true,segment,frames:[{src_frame,src_t,sheet_cell}],effects:[{index(1起),type,start_t,end_t,params}],sheet,elapsed_s}`；文本：`预览：段 N · K 帧 · 特效 M 个 · 拼图 …` + 每格源帧/源秒与效果摘要。`--fields` 可用（错误响应不投影）。
- **错误**（`--json` 单行 `{schema_version,ok:false,error:{code,message,hint}}`，文本走 stderr）：退出 2 的用法类——`PREVIEW_BAD_SEGMENT`（段号越界或段源帧范围为空）、`PREVIEW_BAD_FRAMES`（帧号非法/不在段内、`--count < 1`）、`PREVIEW_NO_VIDEO`（未指定视频或文件不存在）；退出 1 的运行类——`PREVIEW_PLAN_NOT_FOUND`、`PREVIEW_PLAN_INVALID`（计划/effects 无效）、`PREVIEW_NO_EFFECTS`（该段没有 effects）、`PREVIEW_NO_VIDEO`（索引里的视频文件缺失）、`PREVIEW_VIDEO_FAILED`、`PREVIEW_FX_FAILED`（特效/自动跟踪/解码执行失败）、`PREVIEW_SHEET_FAILED`（拼图后缀/路径/写入失败）、`PREVIEW_FAILED`（兜底）。
- **限制**：一次只预览一个段；拼图格宽 360px，细节不清用 `--frames` 挑单帧；每帧单独 ffmpeg 解码所选源帧（帧多会慢）；不写 cuts/快照/事件流；不渲染重叠转场（只有该段 effects）。

## 成片 QC（零图片优先）

`qc VIDEO [-w ws] [--expected-edl EDL.json] [--expect-duration S] [--expect-cuts "t1,t2"] [--only-hard-cuts] [--range START-END] [--duration-tol 0.15] [--cut-tol 0.10] [--black-luma 12] [--black-min-sec 0.20] [--sheet-out PATH] [--json] [--fields F]`

- `-w/--workspace` 现在可与其它命令一样传入（第 15 批；qc 只读成片本身，`-w` 被接受但不读写工作区）。
- 本地低分辨率（64×36 灰度）逐帧扫描 + 音频统计，默认输出一行紧凑 JSON（约 0.5–1.5KB），**不生成图片**：
  - `verdict: pass|warn|fail`、`ok`、`video{width,height,fps,duration,frames_scanned}`、`range`、`duration{actual,expected,delta,tolerance}`
  - `cuts{detected,spikes[{t,diff}],ignored,ignored_spikes[{t,diff,reason}],skipped,internal_matched,internal_ignored,check}`（第 12 批字段：`detected` 为报告的尖峰数；`ignored` 为被非硬切窗口忽略数（带 `--only-hard-cuts` 时另含黑场边界）；`ignored_spikes` 逐项原因；`skipped` 为 `--range` 区间外尖峰 + 被过滤未报告尖峰之和；`check{expected,matched,missing,extra,detected,internal_matched[],internal_ignored[]}` 中 `detected` 始终为有效硬切尖峰数，`expected-detected` 不匹配给 `missing/extra`。**第 15 批**：`internal_matched`/`internal_ignored`（顶层为计数，`check` 内为明细列表 `{expected,actual,delta_ms}` / 秒数列表）来自 EDL 的 `internal_cuts`：内部剪点只与有效硬切尖峰（未落非硬切窗口）按 `cut_tol` 匹配，命中算内部剪点、未命中只记 ignored，**绝不计入 UNEXPECTED_CUT/EXPECTED_CUT_MISSING**；有内部剪点但无期望硬切时也会建 `check`；`--range` 同样过滤内部剪点；文本在存在内部剪点且命中或忽略 >0 时追加 `内部剪点 命中 x/忽略 y`）
  - `black_runs[{start,end,duration,at_head,at_tail}]`、`audio{available,rms_dbfs,peak_dbfs,crest_db,clipped_pct,silence_pct}`（无音轨 `{available:false}`）、`issues[{severity,code,message,data?}]`、`sheet`（默认 null）
- `EDL.json`（第 11/12 批兼容 render 完整 cuts.json）：
  - 数字数组=硬切秒列表；
  - `{duration?,cuts?,internal_cuts?}`：`duration` 作期望时长，`cuts` 可为数字数组或含 `actual_t` 的对象数组；`internal_cuts` 可选（数字数组或含 `out_t` 的对象数组，见下）；
  - render 生成的完整 `<out>.cuts.json`（含 `duration/parts/cuts[]`，第 15 批起含 `internal_cuts[]`）：`duration` 作期望时长，`cuts[].actual_t` 作期望剪点；`internal_cuts` 解析为内部剪点：对象须含 `out_t`（保留了 `segment`/`source_t` 也不报错）、也可直接给秒数；对象缺 `out_t`/非有限/负数/非数组报 `QC_EDL_INVALID`。对象 cut 缺 `actual_t` 报 `QC_EDL_INVALID`。**有 `parts` 时**：按 `after_type` 与 `parts[after_part]`/`parts[after_part+1]` 跳过 `overlap`/`transition`/`black` 等非硬切边界；按 part 类型与时长累加推导非硬切窗口（`overlap`/`transition`/`black`，`parts` 非 `seg/segment` 即非硬切），若 EDL 带 `plan.fade_out>0` 追加末段尾部 `fade_out` 窗口（长度 `min(fade_out, 末段时长)`）；窗口匹配 pad=`max(0.06, 2/fps)`；**`fade_out` 左边界严格开区间且不向左扩 pad**（末段 ≤ fade_out 时也不吞末段起点真实硬切）。窗口内/边界上的尖峰不参与 `check` 期望剪点核对；无 `parts` 时不做窗口过滤与邻接跳过。旧数字数组/`{duration?,cuts?}` 语义不变。
  - 显式 `--expect-duration/--expect-cuts` 覆盖对应字段。
- `--only-hard-cuts`（纯开关，带值报用法错）：`cuts.spikes`/`cuts.detected` 只保留真实硬切（排除非硬切窗口尖峰与黑场边界 `black_boundary`）；不带时 `spikes/detected` 仍为区间内全部尖峰（旧输出语义），`check` 用有效尖峰，忽略项在 `ignored/ignored_spikes`。
- `--range START-END`（也支持 `:`/`~`）：只把硬切/黑场/期望剪点在区间内的报告出来；时长与音频仍按全片汇总；适合「只改中间段」的增量复检。无 EDL 时窗口为空、`ignored=0`（`--range` 仍可能产生 `skipped`）。
- 错误：`DURATION_MISMATCH`（error）、`EXPECTED_CUT_MISSING/UNEXPECTED_CUT`（error）、`BLACK_SEGMENT`（中段黑场 warn，头尾黑不警）、`BLACK_VIDEO`（error）、`AUDIO_CLIPPED/AUDIO_QUIET`（warn）。`ok=false`（有 error）退出码 3；只有 warn 退出 0。
- `--sheet-out PATH`：仅当有可定位异常（黑场/期望剪点缺失/多剪点/全黑）时生成异常帧联系表（≤16 格，烧时间码与标签），无异常不写文件且 `sheet:null`。这是异常时才看的图，**不要每轮全片读图**。
- 输入/参数错误 JSON：`QC_INPUT_NOT_FOUND/QC_EDL_NOT_FOUND/QC_EDL_INVALID/QC_ARGS/QC_DECODE_FAILED/QC_PROBE_FAILED/QC_FFMPEG_MISSING`，退出 1。

### qc 预检与内部剪点（第 15 批）

- **render cuts.json `internal_cuts[]`**：`render` 用工作区源片快切点（`scenes.get_scene_cuts` 缓存/按需检测）按段源区间收集严格落在段内（不含段首尾边界，容差 0.001s）的快切点，线性映射到成片时间：`{segment(1起), out_t, source_t}`，按 `out_t` 排序（有 `scene_cuts` 缓存读缓存，无缓存按需检测一次并写回）。仅未入库/工作区数据不可用/源缺失/检测失败/无快切点时为空数组，不阻断渲染。
- **render dry-run `qc_preflight`**：`{internal_cuts[], soft_seams[], warnings[]}`。`soft_seams` 只检查相邻 `seg→seg` 硬接缝（中间隔 overlap/transition/black part 的跳过）：取 A 源区间最后一帧（`src_end - 1/源fps - 0.001`）与 B 源首帧（`ceil(src_start*1000)/1000`），用 `qc.probe_gray_frame` 解 64×36 灰度算平均绝对差（`qc.DEFAULT_CUT_MIN_DIFF=0.08` 为阈值）；每项 `{out_t, after_segment, before_segment, left_source_t, right_source_t, diff, threshold, soft, hint?}`（`soft=true` 时带 hint：成片可能 qc 检不出硬切/判 EXPECTED_CUT_MISSING，换差异更大的入出点或加转场/重叠）。探测失败时 `soft_seams=[]` 并在 `warnings[]` 写原因，不阻断预检。`dry-run` 文本摘要 `qc 预检：内部源剪点 N 个 · 硬接缝 M 处 · 疑似软接缝 K 处`（列前 8 个内部剪点与全部接缝）。
- **`qc --expected-edl <out>.cuts.json`**：除硬切/窗口外，把 `internal_cuts` 作为「内部剪点」核对：命中写 `cuts.check.internal_matched[{expected,actual,delta_ms}]` 并计入 `cuts.internal_matched`；未命中写 `cuts.check.internal_ignored[秒]` 并计入 `cuts.internal_ignored`；缺失不算 error（`EXPECTED_CUT_MISSING` 只针对 `cuts[]` 硬切），命中也不算 `extra/UNEXPECTED_CUT`（占用该尖峰避免被误报为多剪点）。`--range` 按区间过滤内部剪点。边界：内部剪点读 render 时工作区源片快切点（`scenes.get_scene_cuts`：有 `scene_cuts` 缓存读缓存，无缓存按需检测一次并写回；已入库源首次渲染/dry-run 可能多一次检测耗时；仅未入库/工作区数据不可用/源缺失/检测失败/无快切点时为空数组，不阻断渲染与预检）；`soft_seams` 只在 dry-run，仅探测单帧粗差（不是完整 qc 扫描）。

## 其他命令

| 命令 | 说明 |
|---|---|
| `matte SRC [-t TARGET]... [-x EXCLUDE]... [-o OUT] [--background ...] [--transparent] [--feather N] [--outline W] [--outline-color C] [--ranges ...] [--hide ...] [--start S] [--end E] [--preview-video] [--mask-out FILE] [--model auto] [--device auto\|dml\|cpu] [--force] [--json] [--fields F] [-w ws]` | **任意物体抠蒙版（第 5–6 / 15 批）**：视频/已入库 video_id 生成缓存 `ws/mattes/<id>/{alpha.mp4,manifest.json,preview.jpg[,preview.mp4]}`，`-o` 等价「一段 plan(matte) → render」（背景颜色/图片/视频循环/transparent，透明仅 `.mov`/`.webm` 单段直出）。**图片输入（第 15 批）**：`matte photo.jpg -w ws [-t "person"] [-x "hat"] [--feather 2] [--outline 3] -o cutout.png`，支持 jpg/jpeg/png/webp/bmp（无需 prep），同 CLIPSeg 定位+ISNet 精修/自动主体管线，直接输出 RGBA PNG（原图 RGB + alpha；内部推理长边 ≤1280、输出保持原图分辨率）；省略 `-o` 存 `ws/mattes/<id>/cutout.png`（JSON `image_out`）。图片不支持视频专用参数（`--start/--end/--ranges/--hide/--preview-video/--mask-out/--background/--transparent` → `PARAM_INVALID`）；输出只接受 `.png`（非 `.png` → `OUTPUT_INVALID`）；图片错误 `IMAGE_FORMAT_UNSUPPORTED`/`SOURCE_NOT_FOUND`/`IMAGE_DECODE_FAILED`/`TARGET_NOT_FOUND`/`EMPTY_MATTE`/`PARAM_INVALID`/`OUTPUT_INVALID`（退出 1）、`MODEL_INVALID`（退出 2）。视频与图片完整字段、缓存、错误码见 `matte-subtitles.md`。 |
| `flow-check RENDERED [--plan PLAN] [-r RECIPE] [--json] [-w ws]` | 接缝/配方流畅度体检（`score/verdict/findings`）；与 `qc` 互补。**第 15 批** A1 近静音措辞：接缝两侧 RMS 都 < -50dBFS（`A1_SILENCE_RMS`）时跳过不报；仅一侧近静音时给 A1 warn，`direction` 为 `静音→有声`/`有声→静音`、`silent_side`（left/right）、`left_rms/right_rms`，message `剪点 X.XXs 处{direction}（一侧近静音，听感会「跳」）`（不再拿对数比算无穷大 dB）；两侧都有声才按 `jump_db`（默认 6dB）报「响度跳变」。**第 11 批**：读 `<out>.cuts.json` 的 `parts`——跨 `overlap` 边界（下一段 `after_overlap`）跳过 A1 响度比较（交叉淡化不是硬切跳变）；有 overlap part 时两侧取样窗夹在各自段主区间内（窗尾不扫进交叉淡化）；节奏规则按主段成片 span 时长（不把重叠算进单段时长）；无 cuts.json 时退回旧接缝逻辑。 |
| `review`（Web `/api/review?recipe=&out=`） | 成片验收数据（只读）。**第 11 批**：有 cuts.json/parts 直接用；缺 cuts.json 时优先复用 render 的 `_plan_film_jobs`（同 fps/帧补偿/帧数分配）同源推导 `seg/overlap/transition/black` parts（effects 不改时长），并补 `cuts.overlaps/effects`、时间线段的 `src_main_start_t/src_main_end_t` 与段内 effects；plan/索引不可用才降级简化手动估算（近似，有重叠时以实际 cuts.json 为准）。输出顶层多 `overlaps/effects`；flow findings 的 jump/splice 用 `cuts[].segment/actual_t` 关联段号。 |
| `read-log PATH... [--kind sheet\|frame\|other] [--json] [--fields F] [-w ws]` | 记录读过的拼图/单帧（本地 0 token，供 scorecard/bill 的 `reads` 计真实读图数）。**Kimi Code 适配（第 15 批）**：读图工具是 `Read`（不是 `read_image`），读完图后要手动批量 `cutlens read-log <paths...> -w ws`，否则 `reads` 仍是「未记录 read.image」。**未记录 read.image 时计数 0 不代表真没读图**：`scorecard`/`bill` 会标 `reads.measured=false`、`status="未记录 read.image"`、`note`（含可直接照抄的 `read_log_command`）；`bill --json` 顶层有 `reads` 与 `hints`。`reads` 字段：`measured/status/recorded/images_read/sheet_reads/frame_reads/other_reads/distinct_images/available_sheets/available_single_frames/read_log_command/note`（自报账、非平台 usage 实测）。 |
| `asset import PATH [-k transition\|effect\|overlay\|sticker\|music] [-t tags] [-r]` / `asset list [--kind K] [--json]` / `asset search [QUERY] [--image P] [--kind K] [--top-k N] [--embedder E] [--json]` / `asset rm ID` | 素材库（剪映专有模板不解析，先导出成视频/图片再导入）。第 11 批：`asset list --json` → `{schema_version,ok,count,assets[]}`；`asset search --json` → `{schema_version,ok,count,hits[{score,asset}]}`（失败 `ASSET_SEARCH_FAILED` 退出 1）；两者都支持 `--fields`。 |
| `status [--json]` / `view [-w ws]` | 工作区概览 / 过程界面。 |
