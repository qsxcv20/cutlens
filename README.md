# cutlens — 给 AI Agent 当手的剪辑 CLI

## 唯一目标（2026-12-24 用户定调）

> 做一个能够让 AI Agent 好用的 CLI。作为 AI 的手来剪视频，并且在保质量、保速度的情况下，还要比正常把一堆视频导给 AI 的方案所消耗的 token 更低。

三条同时成立才算达标（验收口径 v0，待实测后锁定）：

- **token 更低**：同素材、同意图，`R = cutlens 实际消耗 ÷ 直接喂视频基线`，基线 `B(S) = Σ源时长(秒) × 1fps × 800 token/帧`（同素材口径，不再用固定 30 分钟线）。硬底线 `R_meas < 1`；目标 `≤ 0.25`；同工作区复剪新增 token `≤ 0.02 × B`。同时报估算上界 `R_est` 与实测 `R_meas`，成绩只认实测。
- **质量不降**：成片过 `lint` R1~R6 + `flow-check` 无红线 + 剪点落拍 + 时长符合意图（±10%）；并与同素材「直接喂视频」成片做盲评非劣（≥3 对素材 × ≥3 位评委，4 维 5 分制）。
- **速度不降**：全程墙钟 `T_total`（分析+理解+导演轮次+渲染+返工+等待）≤ 同素材直接喂视频的 `T_base`；机器段 `analyze+render ≤ 0.15 × 素材时长`；同工作区复剪出片 `≤ 60s`。

现状（诚实声明）：`bill` 已按同素材基线 + 视觉/文本/ASR 分项重算（内容账估算上界，不是实测账单）；`scorecard` 可只读重建耗时与场记覆盖。仍缺：质量盲评、速度基线 `T_base`（同素材直接喂视频）、实测 token 台账 `R_meas`——验收成绩只认 `R_meas`。

**一句话说清**：你说一句话（"剪成 30 秒高燃"），AI（MiMo 在对话里当导演）用 cutlens 当手读懂素材、写剪辑计划、渲染成片；每一步在过程界面里看得见。

## 实测：AI 剪辑同题对照与省 Token 记录（2026-12-28 更新）

> 口径：同一模型（deepseek-v4.1-flash）、逐字相同的题面与三轮修改反馈（R0 初始成片 → R1/R2/R3 连续修改），唯一变量是是否使用 cutlens（对照组 NOTOOL 只用 ffmpeg/ffprobe/python 自写脚本）。Token 取会话 API usage 记录合计（新输入 + 缓存读 + 缓存写 + 输出；不含复核 agent）。

### taskB「圣诞卡点」四轮逐轮消耗：优化前后对比（同题同反馈）

| 轮次 | 旧版 cutlens | 新版 cutlens | NOTOOL（纯 ffmpeg/python） | 新版 vs 旧版 |
|---|---:|---:|---:|---:|
| R0 初始成片（18–30s / 120bpm 0.5s 拍格） | 3.51M | 2.57M | 1.19M | −0.94M（−27%） |
| R1 压到 20–22s | 1.01M | 0.77M | 0.62M | −0.24M（−23%） |
| R2 换 winter_bells 按 96 BPM 重排拍格 | 2.73M | 1.61M | 0.62M | −1.11M（−41%） |
| R3 slide 左滑 + 0.5s 淡入 + fade_out 0.8 + 黑尾 0.5 | 7.05M | 1.15M | 0.71M | −5.90M（−84%） |
| **三轮修改合计（R1–R3）** | **10.79M** | **3.54M** | **1.94M** | **−7.25M（−67%）** |
| **四轮合计** | **14.30M** | **6.11M** | **3.13M** | **−8.19M（−57%）** |
| 工具调用次数（4 轮合计） | 81 | 62 | 33 | −19 |

（优化过程中间第 1 次重跑合计 9.42M；其 R0 因 `qc` 音频核对误报多耗约 2M，修复后为现在的 6.11M。）

### 同题对照三题总览（iter3，旧版 cutlens vs 不用工具）

| 题目 | WITHTOOL（cutlens） | NOTOOL（纯 ffmpeg/python） | 独立复核质量分 WT / NT | 工具调用 WT / NT |
|---|---:|---:|---:|---:|
| A 绿板海报透视替换（720×1280） | 6.86M | 11.57M | 94.9 / 93.6 | 70 / 87 |
| B 圣诞卡点配乐（1280×720） | 14.30M → **6.11M**（新版） | 3.13M | 92.0 / 77.0 | 81 → 62 / 33 |
| C 字幕 + mask_focus 聚光（720×960） | 4.84M | 6.09M | 99.0 / 90.5 | 46 / 63 |
| 合计 | 26.00M → **17.8M**（用新版 B 替换后估算） | 20.79M | 均 95.3 / 87.0 | 197 → 178 / 183 |

说明：A/C 两题仍是旧版实测；若把 B 的新版结果替换进三题合计，WITHTOOL 三题合计为 17.8M，低于 NOTOOL 的 20.8M（−14%）。taskB 单题上 NOTOOL 的 3.13M 更低（新版 cutlens 6.11M，约为其 1.95 倍），但 NOTOOL 终版声轨存在音画错配（自写脚本 bug，独立复核质量 77），新版 cutlens 较旧版在该题低 57%。

### 这一轮为省 Token 做了什么（2026-12-28 优化）

- **文档瘦身**：5 份技能文档 103,655 → 45,290 字符（UTF-8 字节 160KB → 53KB，−67%）；去掉批次变更史与重复段。
- **`cutlens explain <topic>`**：14 个主题的紧凑参考（每条 ≤ 1200 字符），替代读 46k 字符 commands.md / 翻源码（如 `explain mask_focus` 948 字节；含 `explain custom` 自定义段内特效接口、`explain fxkit` 1194 字符）。
- **`--brief` 精简输出档**：`render`/`qc`/`lint` 的文本与 `--json` 缩到核心键（render brief ≈350B、qc brief ≈200B，原 2.5–4.8KB）。
- **`render --preflight --verify` 一键流程**：一次调用跑完 lint + repeats + dry-run 预检 → 渲染 → qc（含 `audio_check`）+ flow-check，替代 5–6 次工具往返；brief JSON 约 1.2KB。
- **原生 `fade_in` / `black_head`**：消除“翻 44KB render.py 找淡入实现”一类源码挖掘（旧 taskB R3 单轮 7.05M → 新版 1.15M）。
- **音频管线重写**：每段独立 AAC → PCM WAV 拼整轨 + 单次 AAC 编码，消除逐段 priming 累积（实测各段漂移 23–327ms → 0.1ms）；`qc --expected-edl` 新增逐段音频同步/内容核对、黑场尾音检查（`--no-audio-check`、`--audio-lag-ms`）。
- **duck 深度校准与 `--target-lufs`**：`--music-duck-db 10` 实测压低 9.2–9.8dB（原 ~6.5dB）；`--target-lufs -16` 实测 −16.2~−16.4 LUFS、真峰值 ≤ −1 dBTP；不可达目标会给出 `hit_target=false` + warning。
- **质量修复**：字幕烧录不再拉长视频（P1）、`fade_in` 窗口随 `black_head` 偏移、`audio_check` 阈值 0.25→0.45 + 多窗中位 + 静音源/BGM 主导跳过、`--brief` `soft_seams` 计数修正、成功渲染默认清理 `<out>_parts/`、`black_head` 取整与 `--snap-beats` 一致等（独立 bug 狩猎 P1×1、P2×3、P3×7 全部修复）。

## 核心理念

- **AI = 对话里的 MiMo，cutlens = 它的手**：抽帧/向量/找素材/渲染是工具，剪辑决策由大模型（MiMo）做，没有独立的 LLM 进程。
- **给 AI Agent 用**：核心命令都有 `--json`（带 `schema_version`，stdout 只吐数据）与 `--fields` 字段投影（第 11 批：逗号分隔+点路径、list 逐元素投影，只留所需字段）；`prep` 多源一条龙入库；`render --dry-run` 先预检、不写出片（成功后仅在工作区留 plan 快照）；改完 plan 用 `plan diff` 只读增量 delta；`lint` 退出码 0 通过 / 3 不通过；**第 13–14 批**：全局输出预算（默认 6000 字符；超限完整输出落盘、stdout 只回单行回执 + `result show/list` 选择性读取）与本地 `repeats` 全量逐帧帧对帧重复扫描（无固定 10 帧窗口；连续命中段 + evidence_score 计算评分，0 token 找候选交大模型/人判断）；每次工具调用都是一次往返，往返越少、输出越瘦，真账越省。**第 15 批**：`planar_replace` 段内透视贴图（track JSON 的 quad 支持 4×[x,y] 角点与扁平 8 数字 `[x1,y1,x2,y2,x3,y3,x4,y4]` 两种等价写法，统一归一化 TL→TR→BR→BL；省略 track 自动色键跟踪默认 `key_color=#008000`、`hue_range=45`、`min_saturation=0.25`、`min_value=0.25`、`min_area_fraction=0.001`、`smooth_window=5`，连通域过小按缺失帧插值/透传）+ `preview` 特效预览（只解码所选源帧，不编码视频）；`speech` 本地语音活动检测（0 token，不依赖 ASR）；`matte` 支持图片输入直接出 RGBA PNG；`qc` 内部源剪点/预检软接缝/接受 `-w`；`repeats` 跨段标记与 `--only-cross-segment`。
- **像素只读一次，决策只读镜头表**——帧向量化入索引后，先用向量/变化曲线告诉 AI「哪些画面变了、哪些重复或没怎么变」，AI 只读该读的帧与 `shots` 的结构化文本（时间码/镜头段/重复候选/素材清单），不逐帧全读（成本设计核心）。第 13–14 批 `repeats` 全量逐帧帧对帧余弦对比全片（无固定 10 帧窗口；按 lag×位置分块仅为向量化/省内存，任意长度连续命中段按 evidence_score 计算评分、排序/去重/截断）；候选只代表画面相似、不自动删，是否故意重复由大模型/人看图判断。
- **过程透明**：AI 的每一步（探测→抽帧→向量化→切段→插转场→成片）都写入事件流，浏览器实时看。
- **素材给 AI 用**：剪映等来源的转场/特效/贴纸入素材库，AI 剪辑时按计划插入成片。

## 安装

需要 [ffmpeg](https://ffmpeg.org/) 在 PATH 中（`ffmpeg -version` 可验证）。

```powershell
cd <cutlens 仓库目录>
uv sync
```

Agent 技能（让 AI 助手按 cutlens 流程工作）：仓库内置 `skills\cutlens\`（`SKILL.md` + `locales\`）。安装时把整个 `skills\cutlens\` 复制到用户技能目录 `~\.config\mimocode\skills\cutlens\`（或项目内 `.mimocode\skills\cutlens\`），新会话即可识别。`SKILL.md` 是给 Agent 的操作说明（读图纪律、工作流与命令表），`README.md` 是给人的安装与参考文档。第 15 批补 Kimi Code 实测适配（读图工具 `Read` 后要 `read-log` 批量记账、Windows 管道 UTF-8、子进程 `python -m cutlens`，见第 12.6 节与 SKILL.md）。

**抠蒙版扩展（`matte` 命令）**：需要 ONNX Runtime + tokenizers，按需安装：

```powershell
uv sync --extra matte   # Windows 装 onnxruntime-directml（GPU），其他平台装 onnxruntime（CPU）
```

首次使用会自动下载并 sha256 校验模型到 `~/.cache/cutlens/models/`（可用 `CUTLENS_MODEL_DIR` 换目录、`CUTLENS_MODEL_ENDPOINT` 换镜像）；模型权重不进仓库/wheel。只跑自动主体（不传 `--target`）只需 ISNet（约 88MB）；传 `--target` 还会下载 CLIPSeg（约 545MB，CPU 推理）。

## 快速开始（AI 剪辑闭环）

> 示例里 `<你的视频.mp4>` 是占位符，换成你自己的文件；**每步的 `-w` 必须是同一个工作区**，
> 漏写会落到默认 `cutlens-ws`，看起来像素材丢了。2 小时素材 1fps ≈ 7200 帧、约 300MB 盘，
> 分析约几分钟，中途可以放心断电重跑（幂等）。

> **运行入口（推荐）**：`uv run --no-sync python -m cutlens <命令> ...`。不触碰 `.venv\Scripts\cutlens.exe`，
> Windows 上别的会话开着 `cutlens view` 占用 exe 时也能用（旧 `uv run cutlens` 在替换 exe 时会报
> `os error 32`）。下文 `uv run cutlens` 均可等价替换为这个入口。

### 硬规矩（第 9/11/13/15 批；AI 剪片必须先守）

1. **先计划、后开剪**：先理解素材并写 `plan.json`，把**中文剪辑计划**（段号｜素材/源起止秒｜时长｜理由｜转场或特效｜预计成片时间）发给用户；用户改完并**明确同意后**才 `render` 原片。未确认前不要 render，也不要自写合成器直接出片。
2. **未改段不重看、验收先零图 QC**：已确认且未变更的段只重算数值（时长偏移/帧数/拍点/响度/剪点/黑场/帧数），不重读图片、不重看故事板；只检查受影响段与相邻接缝。验收先 `qc out.mp4 --json`（局部改动加 `--range START-END`；`qc` 现在也接受 `-w ws`），只有异常才 `--sheet-out` 看异常联系表。读完图用 `cutlens read-log <路径...> -w ws` 批量记账（Kimi Code 读图工具是 `Read`，不记则账单显示未记录）。
3. **改完 plan 先 `plan diff`、只读 delta**：每次改完 `plan.json` 先跑 `plan diff plan.json -w ws --json`（默认对比 `--against last` 上次快照，也可给快照 id/唯一前缀）。diff 未提及的段（`unchanged_indexes`）一律视为未变，**禁止**重读其 `shots`/`notes`/故事板/单帧；只读 `added/modified/removed/global` 与 `film.affected_range`。快照由 `render --dry-run`/`render` 成功后自动留在 `<ws>/plans/`（内容寻址 + latest，同内容幂等；失败不留），也可 `plan snapshot plan.json -w ws` 手动留；`plan diff` 的成片时间是计划级估算，实际帧格/吸附以 `render --dry-run`/`<out>.cuts.json` 为准。
4. **出片前查重复候选、大输出只读回执**：写完/改完 `plan.json`、`render` 前先 `repeats --plan plan.json -w ws --json`（本地 0 token；全量逐帧、无固定窗口，默认 `--min-frames 2` 只报 ≥2 帧连续命中段；plan 候选带 `within_segment/cross_segment`，只关心跨段重用加 `--only-cross-segment`）；只看候选，必要时 `--sheet` 看联系表，不重读全片；候选只代表画面相似、不自动删，是否故意重复交大模型/人判断。有段内特效先 `preview plan.json --segment N [--frames ...]` 目检（不编码视频、不留快照）；`render --dry-run --json` 看 `qc_preflight` 内部源剪点与疑似软接缝（<0.08 可能被 qc 判缺剪点）。任意命令 stdout 超全局输出预算（默认 6000 字符）会落盘成回执，之后只用 `result show` 取所需字段/行，禁止直接整篇读回落盘文件。

```powershell
# 0) 一键流程（推荐先跑这个：分析→节拍→草稿计划（落盘 ws\plan.json）→lint，加 --render 直接出片）
uv run cutlens auto <你的视频.mp4> -w .\ws --render .\auto.mp4

# ——以下为手动分步（进阶）——

# 1) 素材入向量索引（本地免费，只管结构）
uv run cutlens analyze <你的视频.mp4> -w .\ws --fps 1

# 2) 镜头表 + 章级故事板 —— 结构 + 素材清单 + 每章一张拼图（默认生成并缓存）
uv run cutlens shots <你的视频.mp4> -w .\ws --summary
#    --summary 给：章级拼图+清单路径、每镜拼图格区间（#a–#b）/单帧文件名、快切点（前10）；
#    默认先逐章读图（Kimi Code 用 Read；其它环境 read_image）读拼图，小字/表情/刀口核验再按单帧名回单帧（帧目录见头部）
#    读完图立刻批量记账：uv run cutlens read-log <读过的图...> -w .\ws（Kimi Code 不自动记 read.image）
#    稳定段/照片流：--stable 加 holds（低动量≥3s；口播/字幕变化用音频起伏门控断开），
#    只加 holds/stable 字段、不改镜头切分与编号；摘要标「估算省读 N 张（估算）」
uv run cutlens shots <你的视频.mp4> -w .\ws --stable --no-storyboard --summary
#    任意区间联系表：--fps/--range 走新联系表（默认 4×4=16 格、格宽≥240px、烧源时间码、长段自动降采样）
uv run cutlens sheet <你的视频.mp4> -w .\ws --range 54-243 --fps 1

# 3) 第一遍（唯一一次）语义理解：AI 读章级拼图（必要时回单帧）+ ASR 转写语音，写场记固化
uv run cutlens audio <你的视频.mp4> -w .\ws           # 按镜头段导出音频供转写
uv run cutlens transcribe <你的视频.mp4> -w .\ws --json  # 可选：本地 cutlens transcribe（faster-whisper）回退；默认严格离线只读本地模型，缺模块/模型报 ASR_UNAVAILABLE 时跳过语音、audio 留空不阻塞
uv run cutlens speech <你的视频.mp4> -w .\ws --json  # 第 15 批：本地语音活动检测（0 token 不依赖 ASR；语音/静音段，纯能量法分不清人声/音乐）
uv run cutlens notes import <你的视频.mp4> .\notes.json -w .\ws
#    之后反复剪辑只翻场记（画面+语音），永不重读视频（省钱核心）

# 4) AI（MiMo）读带场记的镜头表，写剪辑计划 plan.json
#    → 先把中文计划（每段源起止/时长/理由/转场/预计成片）发给用户确认；用户改完同意后才进第 5 步

# 5) 改完计划先看增量 delta，再预检并渲染成片（用户已批准）
uv run cutlens plan diff .\plan.json -w .\ws --json --fields summary,counts.modified,unchanged_indexes,modified.changes.field
#    未变段（unchanged_indexes）视为未变、不重读其 shots/notes/故事板；首次无快照会报 SNAPSHOT_MISSING，先 render --dry-run 或 plan snapshot
#    写完/改完计划、render 前先查重复画面候选（本地全量逐帧帧对帧，0 token；无固定窗口，任意长度连续命中段；只看候选、必要时 --sheet，不重读全片）
uv run cutlens repeats --plan .\plan.json -w .\ws --json --fields candidates.index,candidates.out_start_t,candidates.out_end_t,candidates.segment,candidates.video_id,candidates.src_start_t,candidates.src_end_t,candidates.left.crosses_segments,candidates.confidence,candidates.kind,candidates.static,candidates.frames,candidates.evidence_score,source_overlaps,stats
uv run cutlens repeats --plan .\plan.json -w .\ws --only-cross-segment --json   # 只看跨段重复（同段只计数不占名额；source_overlaps 仍单独列）
uv run cutlens repeats --plan .\plan.json -w .\ws --sheet   # 仅需看图时：≤5 候选联系表 <ws>/sheets/repeats_plan_*.jpg；无候选不写图
uv run cutlens render .\plan.json -o .\final.mp4 -w .\ws --dry-run --json   # 先看 ok/expected_duration/cuts 与 qc_preflight（internal_cuts/soft_seams）；不写出片，成功后仅在工作区留 plan 快照
uv run cutlens render .\plan.json -o .\final.mp4 -w .\ws --json            # 出片后再留快照（同内容幂等）
#    段内特效先预览（第 15 批）：只解码所选源帧执行该段 effects 写带标签拼图，不编码视频、不留快照
uv run cutlens preview .\plan.json -w .\ws --segment 2 --frames 48,300 --sheet .\pre.jpg --json
#    planar_replace：track JSON 每帧 quad 可写 4×[x,y] 角点或扁平 8 数字 [x1,y1,x2,y2,x3,y3,x4,y4]（等价，凸四边形归一化 TL→TR→BR→BL，lint/preview 会校验）；
#    省略 track 走自动色键跟踪，默认 key_color=#008000、hue_range=45、min_saturation=0.25、min_area_fraction=0.001（小块噪点按缺失帧插值/透传）

# 5d) 成片体检（默认零图片、紧凑 JSON）：改中间段就只用 --range 查受影响区间
uv run cutlens qc .\final.mp4 --json
uv run cutlens qc .\final.mp4 -w .\ws --range 60-75 --expect-duration 30.0 --expect-cuts "61.2,72.8" --json   # qc 现在也接受 -w（只读成片）
uv run cutlens qc .\final.mp4 --expected-edl .\final.mp4.cuts.json --json   # 内部源剪点按内部命中/忽略核对（不算 UNEXPECTED_CUT）
#    仅当有异常想定位画面时才 --sheet-out .\qc_anomaly.jpg（无异常不写文件）

# 5e) 全局输出预算（默认 6000 字符；CUTLENS_OUTPUT_BUDGET 可调，0=关闭；任意命令可加 --max-output N / --no-output-budget）
uv run cutlens status -w .\ws --json --max-output 800   # 超限：完整输出落盘 + stdout 单行回执（output_budget{limit_chars,actual_chars,spilled,full_output,command,...}+小摘要+hint）
uv run cutlens result show "<回执里的 full_output>" --json   # 默认只给结构摘要
uv run cutlens result show "<full_output>" --fields workspace,video_count --json   # 只取所需字段（status 实际字段；也支持 --path videos / --limit N --offset N）
uv run cutlens result show "<full_output>.txt" --grep "候选" --limit 20        # 文本输出：--head N｜--tail N｜--lines A-B｜--grep TEXT
uv run cutlens result list -w .\ws --json   # 列出已落盘输出；不给 -w 列 ~/.cache/cutlens/outputs，CUTLENS_OUTPUT_DIR 优先

# 5a) 加字幕（可选）：SRT 文件 / plan 内联 cues / CLI 单句，按成片时间轴烧录（详见「字幕」章）
uv run cutlens render .\plan.json -o .\final_subs.mp4 -w .\ws --subtitle .\subs.srt
uv run cutlens render .\plan.json -o .\final_subs.mp4 -w .\ws --subtitle .\subs.srt --subtitle-size 40 --subtitle-color "#ffe14d" --subtitle-position bottom --subtitle-box
uv run cutlens render .\plan.json -o .\final_subs.mp4 -w .\ws --subtitle-text "第一句字幕" --subtitle-start 0.4 --subtitle-end 2.2

# 5b) 任意物体抠蒙版（可选）：只留目标、其余消失/换背景（先出蒙版+预览拼图，再 -o 出片）
uv run cutlens matte <视频> -w .\ws --target "white flowers on the desk" --json
uv run cutlens matte <视频> -w .\ws --target "white flowers on the desk" -o .\flowers.mp4
#    多目标保留 + 排除 + 羽化/描边 + 视频背景循环铺底 + 动态预览视频
uv run cutlens matte <视频> -w .\ws -t "white flowers on the desk" -t "picture frame" -x "picture frame" --feather 4 --outline 3 --outline-color "#ffcc00" --background bg.mp4 --preview-video -o out.mp4
#    透明通道导出（-o .mov = ProRes 4444 alpha；-o .webm = VP9 alpha；.mp4 无透明通道会报错）
uv run cutlens matte <视频> -w .\ws -t "水果" --background transparent -o cutout.mov
#    按需只抠源视频某段（--start/--end 秒）+ 时段显示/隐藏（段内相对秒）+ 动态预览
uv run cutlens matte <视频> -w .\ws --start 2 --end 4 --preview-video --json
uv run cutlens matte <视频> -w .\ws -t "水果" --start 2 --end 4 --ranges "0.2-1.2" --hide "0.6-0.8" -o clip.mp4
#    图片输入（第 15 批）：jpg/jpeg/png/webp/bmp 直接抠成 RGBA PNG（无需 prep；输出只接受 .png）
uv run cutlens matte .\photo.jpg -w .\ws -t "person" -x "hat" --feather 2 --outline 3 -o .\cutout.png
#    -o 等价于一段 plan(matte) → render；plan 段里写 "matte": {"targets": [...], "exclude": [...], "background": "...", "feather": 4, "outline": {"width": 3, "color": "#ffcc00"}, "ranges": [[0.2, 1.2]], "hide": [[0.6, 0.8]]}

# 5c) 配乐分析 + 卡点帧补偿（可选）：music inspect 出 BPM/置信/拍格/能量段/响度（本地 DSP 0 token）
uv run cutlens music inspect .\bgm.mp3 --json
#    render --fps auto 默认开启帧补偿（显式 --fps N 默认关；--fps-compensate/--no-fps-compensate 可覆盖）
uv run cutlens render .\plan.json -o .\final.mp4 -w .\ws --music .\bgm.mp3 --snap-beats --fps auto
#    渲染后 <out>.mp4.cuts.json 为 schema v3：每刀 requested_t/actual_t/delta_ms/nearest_beat_t/beat_err_ms，
#    另有 seams_planned/seams_out、parts[].frames/actual_dur/delta_ms、frame_check（实测帧数）、cuts_fixed/cut_stats/music_grid

# 6) 全程可在过程界面里看
uv run cutlens view -w .\ws

# 素材库：剪映等来源的转场/特效批量收编，供 AI 计划引用
uv run cutlens asset import .\素材目录 -k transition -t "转场" -r -w .\ws

# ——多源一条龙 + 机读 + 预检（Agent 常用一条链）——
uv run cutlens prep a.mp4 b.mp4 c.mp4 -w .\ws --json      # 一次入库多源：analyze→节拍→镜头表→章级故事板→音频
uv run cutlens shots <video_id> -w .\ws --summary      # 先读瘦身镜头表（章级拼图路径+拼图格+快切点+重复读图闸门）；机读加 --json
#    大 JSON 用 --fields 只留所需字段（逗号分隔+点路径；list 逐元素投影；始终保留 schema_version/ok；只看部分时省 token）
uv run cutlens shots <video_id> -w .\ws --summary --json --fields video_id,shots.index,shots.start_t,shots.end_t
uv run cutlens sheet <video_id> -w .\ws --chapters     # 单独补/重生成章级故事板（--force 忽略缓存；旧单张用法 --cells 4/8/16）
uv run cutlens render .\plan.json -o .\final.mp4 -w .\ws --dry-run --json  # 预检+吸附预演（原剪点/位移/越界放弃）；不写出片，成功后仅在工作区留 plan 快照
uv run cutlens render .\plan.json -o .\final.mp4 -w .\ws --json            # 真出片（进度/预估走 stderr，stdout 纯 JSON；--quiet 可关进度）
uv run cutlens qc .\final.mp4 --json --fields verdict,ok,duration.actual,issues.code  # 大 QC 结果只取结论/时长/异常码
uv run cutlens scorecard -w .\ws --json                   # 只读记分卡：token 估算 R_est / 耗时 / 场记覆盖
uv run cutlens bill -w .\ws --json                        # 消耗账单（同素材基线：视觉+文本+ASR 分项）
```

### 场记格式（AI 第一遍的理解，固化后反复复用）

两级：**章摘要**（先读这里定位）+ **镜头场记**（下钻细节）：

```json
{
  "notes": [
    { "chapter": 1, "start_t": 0.0, "end_t": 60.0, "text": "本章：兔耳登门挑逗，猫耳嘴硬到脸红" },
    { "shot": 1, "start_t": 0.0, "end_t": 3.5, "text": "女孩递围巾，中景，暖色", "audio": "给你，拿好了" }
  ]
}
```

### 剪辑计划格式（AI 写这个）

```json
{
  "video": "<你的视频.mp4 或 video_id>",
  "intent": "一句话意图",
  "style": "long_take（可选：standard 默认 / long_take 或别名 story=叙事长镜头档，保留长段+少量精剪、仅抑制节奏建议 R1/R2/R3 / full_clip=整段保留原片，同样只抑制节奏建议）",
  "segments": [
    {
      "start_t": 0.0, "end_t": 2.0, "reason": "开场",
      "transition_after": { "overlap": 0.6, "effect": "shrink_swap" }
    },
    {
      "start_t": 0.0, "end_t": 1.6, "reason": "新画面（承接与上一段的重叠）"
    },
    {
      "start_t": 0.0, "end_t": 2.0, "reason": "心形聚焦画面",
      "effects": [
        {
          "type": "mask_focus", "start_t": 0.0, "end_t": 1.2,
          "params": { "shape": "heart", "width": 0.5, "outside_opacity": 0.045,
                      "outside_color": "#140c08", "halo_color": "#ffc56b",
                      "halo_blur": 18, "halo_strength": 0.6,
                      "keyframe_mode": "global",
                      "keyframes": [{"t": 0.0, "width": 0.28}, {"t": 0.35, "width": 0.62}] }
        }
      ]
    }
  ],
  "subtitles": { "file": "subs.srt", "style": { "size": 40, "color": "#ffffff", "position": "bottom" } }
}
```

`transition_after` 两种形态（第 10 批起，同一段二选一）：**字符串**=旧版独立插入转场素材（如 `"transition_after": "素材id"`，additive，不缩短时长，完全兼容）；**对象**=`{"overlap": 秒, "effect": ...}` 重叠转场（两段真实重叠 overlap 秒、两画面逐帧合成、成片时长净缩短）。第 11 批起**含 `effects` 的段可与相邻重叠共存**：重叠窗内 A 尾/B 头先套各自段 `effects` 再进转场合成（`effects` 的 `start_t/end_t` 相对该段源入点，段局部帧含头/尾重叠帧，详见第 7 节）；仍保留的限制：同段 `effects` 与 `matte` 互斥、`matte` 段不参与重叠、透明导出不支持重叠/effects。`effect` 可为 `"dissolve" | "slide" | "wipe" | "shrink_swap" | "custom"` 或 `{"type": "...", "params": {...}}`，顶层其余键（如 `direction`）并入 params，缺省 `dissolve`；内建参数与自定义插件写法见「成本优化」第 7 节。段内 `effects` 是逐帧效果列表：`start_t/end_t` 相对**该段源入点秒**（省略 `end_t`=到段尾），每帧按 `[round(start_t*fps), round(end_t*fps))` 半开生效，不改时长；内建 `mask_focus`（心形/圆/椭圆/矩形/圆角矩形/文字/图片蒙版聚焦+关键帧缓动`keyframe_mode`+压暗/光晕/描边/呼吸）与 `custom`（计划目录相对 `.py` 插件）。**第 15 批新增内建 `planar_replace`**：把海报/封面图透视贴到移动/倾斜的四角区域，`params.image` 必填，`track`（track JSON 每帧 quad 支持 `[[x,y]×4]` 与扁平 8 数字 `[x1,y1,x2,y2,x3,y3,x4,y4]` 两种等价写法（list/tuple/numpy 均可），凸四边形校验后归一化 TL→TR→BR→BL）省略则自动色键跟踪（默认 `key_color=#008000`、`hue_range=45`、`min_saturation=0.25`、`min_value=0.25`、`min_area_fraction=0.001`、`smooth_window=5`；连通域过小视为未检出→插值/透传），另有 `frame_offset/expand/feather/background/fit/padding/image_offset/key_color/hue_range/min_saturation/min_value/min_area_fraction/smooth_window`（完整表见第 12.1 节与 `references/commands.md`）。

字幕字段是顶层可选的 `subtitles`（兼容单数 `subtitle`），可为 SRT 路径、cue 数组或 `{file, cues, style}` 对象；默认不烧字幕，cue 时间一律是成片输出秒。详见下方「字幕」章。`style` 只影响 `lint` 的节奏规则判定（`long_take`/别名 `story` 与 `full_clip` 都只抑制 R1/R2/R3，区别见第 9 节）；`--style long_take|story|full_clip` CLI 覆盖 plan 值。写完计划先发用户确认，**不要直接开始剪**。

## 命令

| 命令 | 作用 |
|------|------|
| `auto VIDEO [-r 配方] [--render out] [--json]` | **一键流程**：分析→节拍→草稿计划（写到 `<工作区>/plan.json`）→lint→(出片) |
| `analyze VIDEO [--fps 1] [--embedder hash\|clip] [--json]` | 抽帧、向量化、入索引（结构，免费） |
| `prep VIDEO... [--fps 1] [--audio/--no-audio] [--storyboard/--no-storyboard] [--json]` | **多源一条龙入库**：analyze→节拍→镜头表→章级故事板→音频导出（已入库自动跳过；单源失败不拖垮整批；`--json` 含每源 `storyboards` 路径；预估含快切检测+故事板并显示 `--no-storyboard` 省时） |
| `shots VIDEO... [--all] [--summary] [--json] [--no-storyboard] [--scene-threshold 0.2] [--stable] [--quiet]` | **镜头表**：默认生成并缓存**章级故事板**（每章一张 4–12 格、单格≥300px、烧时间码；按格数选网格、空位「章尾 END」卡、快切 burst 合并、清晰度选帧、跨段近似去重）；`--summary` 给章级拼图+清单路径、每镜**覆盖格区间** `拼图格#a–#b（N格）` 与单帧文件名、头部快切点（前 10，完整见 `--json scene_cuts_t`；候选刀位参考、不进自动吸附）；带「⚠与Xs重复·可跳过读图」的镜头不用读；`--stable` 只加 `holds`/`stable`（见「成本优化」章），不改镜头切分与编号。**第 9 批**：可一次传多个 VIDEO 或 `--all`，单进程返回批量 `{ok,count,succeeded,failed,results:[{video_id,ok,table}]}`（避免循环启动 10 次进程）；单视频输出结构不变；批量想省上下文用 `--summary` |
| `notes import VIDEO notes.json [--json]` · `notes import --manifest M.json [--json]` | **场记固化**（chapter 章摘要 + shot 画面/语音），反复剪辑只查这里。`--json` 返回 `{ok,video_id,imported,file}`，失败也给结构化 JSON；`--manifest` 批量导入（数组或 `{\"items\":[{\"video\":\"…\",\"file\":\"…\"}]}`，file 相对清单目录）一次进程导多个视频，逐项隔离失败 |
| `notes list [VID] [--json]` · `notes show VID [--json]` · `notes clear VID [--json]` | 查场记：`list` 无 VID 列有场记的视频及条数；带 VID 或 `show` 返回全部镜头/章级场记（不再手查 sqlite）；`clear` 清场记 |
| `beats VIDEO [--all] [--json] [--full]` | **节拍表**：音频能量/节拍点/静默段（本地 DSP 零 token；`--all` 全量；`--json` 精简机读，不带包络；`--full` 才连同包络数组） |
| `transcribe VIDEO [--model NAME_OR_PATH] [--language LANG] [--start S] [--end E] [--allow-download] [--json] [--fields F]` | **本地 ASR 回退（第 12 批）**：用本机 faster-whisper 转写视频语音（输出 `cues[{start_t,end_t,text}]` 为源视频秒 + `text/meta/video_id`；`--json` 单行、`--fields` 可用）。**默认严格离线**：只读本地模型（`--model` 路径 / `CUTLENS_ASR_MODEL_DIR`、`CUTLENS_MODEL_DIR/asr`、`~/.cache/cutlens/models/asr`、HF 缓存），`WhisperModel(local_files_only=True)`；缺模块或本地模型报结构化 `ASR_UNAVAILABLE` 退出 1，提示跳过语音转写、`notes.audio` 留空即可、不阻塞剪辑；只有显式 `--allow-download` 才允许联网下载模型。其他错误码 `ASR_VIDEO_NOT_FOUND/ASR_VIDEO_FAILED/ASR_NO_AUDIO/ASR_ARGS/ASR_FAILED` |
| `speech VIDEO [--window 0.02] [--min-speech 0.2] [--min-silence 0.3] [--threshold-db -28] [--sr 16000] [--json] [--fields F]` | **本地语音活动检测（第 15 批，0 token，不依赖 ASR）**：ffmpeg 解码单声道 PCM → 短时 RMS dB + 自适应阈值（p98 参考，偏轻录音下调；最响帧 ≤ -50dBFS 判 `SILENT_AUDIO`；稀疏响亮语音参考按最响帧 −20dB 抬起）→ 合并短于 `--min-silence` 间隙、丢弃短于 `--min-speech` 段；输出源视频秒的 `speech_segments[{start_t,end_t,duration}]`/`silence_segments`/`speech_count/silence_count/total_speech_s/total_silence_s/params/audio{rms_dbfs,peak_dbfs}/warnings[SILENT_AUDIO\|CLIPPED_AUDIO\|NO_SPEECH]`，覆盖全时长。错误 `SPEECH_ARGS` 退出 2，`SPEECH_NOT_FOUND/SPEECH_NO_AUDIO/SPEECH_FAILED` 退出 1。纯能量法分不清人声/音乐/噪声，只分有声/无声；要文字用 `transcribe`/`notes`。`--fields` 可用 |
| `music inspect SOURCE [--all] [--json]` | **配乐分析**（T26，本地 DSP 零 token）：`SOURCE` 为音频/视频文件路径或已入库素材 id；出 `bpm/bpm_conf(high\|medium\|low\|none)/bpm_conf_score/grid_t(秒/拍)/bar_t/first_beat_t/beat_source(grid\|energy_peaks)/grid_trusted/beats_t/energy_sections[{start,end,level,mean_dbfs}]/loudness{rms_dbfs,peak_dbfs,crest_db}/warnings`。低置信（`LOW_BPM_CONFIDENCE`/`TEMPO_DRIFT`）时 `beats_t` 自动回退能量拍，不把估算当真值；文本只列前 16 个拍点（`--all` 全列）；失败 `--json` 输出 `{schema_version:1,ok:false,error:{code,message,hint}}` 且退出码 1（`SOURCE_NOT_FOUND/NO_AUDIO_STREAM/DECODE_FAILED`） |
| `sheet VIDEO [--cells 4\|8\|16] [--start --end] [--chapters] [--force] [--json] [--quiet]` | **拼图故事板**：多帧拼一张图（烧时间码）；`--chapters` 按章批量出自适应故事板（每章一张、带 `.json` 清单缓存）；`--json` 给路径/清单。**联系表模式**：给 `--fps F` 或 `--range START-END`（分隔符 `- : ~`，可省略首/尾）即启用——默认 4×4=16 格、`--cells 1..36`、格宽≥240px（横 480×270 / 竖 270×480）、烧源时间码、默认范围整段、`requested_fps*span+1 > cells` 时自动均匀降采样（`auto_downsampled:true`、`effective_fps` 保留 `requested_fps`）；写同名 `.json` 清单并返回 `sheet/manifest/range/cells/cols/rows/frame_t/saved_reads(估算)`；非法 fps(须 0<F≤120)/cells/range 报可行动错误；不能与 `--chapters`、`--start/--end` 混用 |
| `read-log PATH... [--kind sheet\|frame\|other] [--json]` | **读图计量**：批量记录 read_image 读过的拼图/单帧（本地 0 token），供 `scorecard`/`bill` 报真实读图数（拼图/单帧分开）。**未记录 read.image 时计数为 0 不代表没读图**：`scorecard`/`bill` 会显式标「未记录 read.image」、给出可直接照抄的 `read_log_command` 与 `reads` 字段（`measured/status/recorded/images_read/sheet_reads/frame_reads/other_reads/distinct_images/available_sheets/available_single_frames/read_log_command/note`）；`--json` 同样含 `reads`（`bill` 顶层另有 `hints`） |
| `matte SRC（视频/图片）[--target "物体描述"\|-t]... [--exclude "要抠掉"\|-x]... [-o out] [--background #RRGGBB\|图片\|视频\|transparent] [--transparent] [--feather N] [--outline W] [--outline-color C] [--ranges "0-2,4-6"] [--hide "1-2"] [--start S] [--end E] [--preview-video] [--mask-out FILE] [--model auto] [--device auto\|dml\|cpu] [--force] [--json] [--quiet]` | **任意物体抠蒙版（AI matte）**：省略 `--target` 自动抠画面主体；`--target` 可重复（多目标取并集）；`--exclude` 可重复（从结果里减掉要抠掉的目标，也可与自动主体搭配）；指定目标定位不到报 `TARGET_NOT_FOUND` 不静默退回自动；多目标中个别找不到给 `TARGET_PARTIAL_MISSING` 警告继续，排除目标找不到给 `EXCLUDE_NOT_FOUND` 警告并忽略。产物缓存 `mattes/<matte_id>/`（灰度 alpha 视频 + manifest + 三列预览拼图最多 6 行：原图/蒙版/棋盘格合成；`--preview-video` 另出棋盘格底动态预览 `preview.mp4`）；`--json` 含 `matte_id/targets/exclude/prompt(s)/coverage/match_count/needs_review/elapsed_s/source_range/preview_video_path/mask_path/preview_path/provider/warnings`，失败是单行 JSON `{ok:false,error:{code,message,hint,candidates?}}`。`-o` 是「一段 plan(matte) → render」的糖：只留目标、其余换 `--background`（默认黑；颜色/图片/视频循环铺底/transparent 透明通道，透明仅 `.mov`/`.webm`）；`--feather` 羽化、`--outline` 描边、`--ranges` 只在某些段抠像（窗外恢复原片）、`--hide` 某些段隐藏目标（显示背景）；`--start/--end` 按需只抠源视频区间（缓存也按需）；`--mask-out` 另存蒙版视频。**第 15 批图片输入**：`matte photo.jpg -w ws [-t ...] [-x ...] [--feather N] [--outline W] -o cutout.png` 支持 jpg/jpeg/png/webp/bmp（无需 prep），直接输出 RGBA PNG（原图 RGB+alpha，原图分辨率；内部推理长边 ≤1280），输出只接受 `.png`（默认 `mattes/<id>/cutout.png`，JSON `image_out`）；视频专用参数对图片报 `PARAM_INVALID`，不支持的格式报 `IMAGE_FORMAT_UNSUPPORTED`，非 `.png` 报 `OUTPUT_INVALID` |
| `preview PLAN.json --segment N [--frames "48,300"] [--count 6] [--sheet PATH] [--json] [--fields F]` | **段特效预览（第 15 批）**：只解码所选源帧，按正式渲染同画布/帧率/回调 ctx 执行该段 `effects`（`mask_focus`/`planar_replace`/`custom`；custom 实际执行、planar_replace 自动跟踪与渲染同样预扫），写带标签拼图（默认 `<计划目录>/<plan>_seg<N>_preview.jpg`，`--sheet` 支持 .jpg/.jpeg/.png/.webp）；**不编码视频、不写 cuts/快照**。`--frames` 是所选段源视频 0 基帧号（须在段源帧范围内），省略按 `--count` 均匀采样；画布/帧率取计划主源（宽 ≤1280、fps ≤30）。`--json` 给 `segment/frames[{src_frame,src_t,sheet_cell}]/effects[{index,type,start_t,end_t,params}]/sheet/elapsed_s`。错误 `PREVIEW_BAD_SEGMENT/PREVIEW_BAD_FRAMES/PREVIEW_NO_VIDEO`(退出 2)、`PREVIEW_PLAN_NOT_FOUND/PREVIEW_PLAN_INVALID/PREVIEW_NO_EFFECTS/PREVIEW_VIDEO_FAILED/PREVIEW_FX_FAILED/PREVIEW_SHEET_FAILED/PREVIEW_FAILED`(退出 1) |
| `render PLAN.json [-o out] [--snap-beats] [--snap-motion] [--music BGM] [--music-volume auto\|N] [--music-replace] [--music-duck\|--no-music-duck] [--music-duck-db DB] [--fps auto] [--fps-compensate\|--no-fps-compensate] [--subtitle FILE]... [--subtitle-text T --subtitle-start S --subtitle-end E]... [--subtitle-font F] [--subtitle-size N] [--subtitle-color C] [--subtitle-outline-color C] [--subtitle-outline N] [--subtitle-shadow N] [--subtitle-position P] [--subtitle-margin-v N] [--subtitle-margin-h N] [--subtitle-box] [--dry-run] [--no-audio-normalize] [--json] [--fields F] [--quiet]` | **成片**：切段+插转场+合成（每段 PTS 归零+末帧兜底，接缝无帧间隙/黑帧跳动）；**第 10 批：原生重叠转场与段内逐帧特效**（对象 `transition_after` → dissolve/slide/wipe/shrink_swap/custom，真实重叠缩短时长、A 尾/B 头逐帧合成、音频 acrossfade；段内 `effects` → 内建 `mask_focus`/`planar_replace`（第 15 批）或 `custom` 插件逐帧渲染、不缩短时长；`cuts.json` v3 增 `overlaps[]/effects[]` 且 `--dry-run` 与之逐项相等）；**第 11 批**：段内 `effects` 可与相邻重叠共存（重叠窗内 A 尾/B 头先套各自段 effects 再进转场）、`--snap-beats/--snap-motion` 可与重叠/effects 同用（先吸附改段边界，吸附后若重叠约束非法报中文 `PlanError`/dry-run `errors[]`）；仍不与 matte 同段/参与重叠，透明导出仍不支持重叠/effects；`--dry-run` 只预检与估算（核源片/越界/转场素材/配乐/字幕+吸附预演；第 15 批增 `qc_preflight{internal_cuts,soft_seams,warnings}`：内部源剪点/硬接缝边界单帧视觉差 <0.08 疑似软接缝），**不写出片/片段/cuts.json，成功后仅在工作区 `<ws>/plans/` 留 plan 快照**；`render` 成功后同样自动留快照（失败不留；快照写失败仅 stderr 警告不影响出片；`plan_snapshot` 进 `--json`）；`auto` 不自动留快照（需 `plan snapshot` 或 `--dry-run`）；`--fps auto` 默认跟主素材（≤30，避免重复帧顿挫）；**帧补偿**：`--fps auto` 默认开（显式 `--fps N` 默认关以保旧行为，可用 `--fps-compensate/--no-fps-compensate` 覆盖）——按成片帧率给每段/转场/黑尾分配整数帧并 `-frames:v N -t N/fps` 精确编码，剪点按累积帧格对齐（每刀请求→实剪偏差 ≤半帧、不随段数累积）；`cuts.json` 升 **schema v3**（见「成本优化」章）；`--music` 混入 BGM（叠加原声/音量/淡入淡出/可替换原声）；**第 12 批**：`--music-volume auto`（ebur128 实测 LUFS：叠加比原声低 8 LU、`--music-replace` 对齐 -16 LUFS、无音轨/静音回退并记录 `auto_fallback`）、`--music-duck/--no-music-duck`（默认 `auto` 开、显式数值关；原声作侧链 `sidechaincompress` 压低 BGM；replace/原声无音轨/db=0 跳过并记录 `duck_skipped_reason`）、`--music-duck-db`（默认 8，范围 0..30）；`cuts.json.music` 与 `render --json` 增 `volume_mode/computed_gain_db/original_lufs/music_lufs/auto_fallback/duck_requested/duck/duck_db/duck_threshold_db/duck_skipped_reason`，`--dry-run --json` 增 `music_audio/volume_mode/computed_gain_db/original_lufs/music_lufs/music_duck/music_duck_db/music_duck_requested/music_duck_skipped_reason`（按源段估算，文本「配乐处理」行）；默认 0.5 无 duck 旧行为不变；有 `--music` 时 `--snap-beats` 改吸配乐节拍（`music inspect` 拍格量化到成片帧格后再吸，低置信回退能量拍）；**默认温和响度均衡**（跨段接缝响度对齐 + 接缝 50ms 音频短淡，只作用原声轨、不压 BGM；`--no-audio-normalize` 关闭）；段可带 `matte`（字符串目标或 `{target?, targets?, exclude?, background?, model?, feather?, outline?, ranges?, hide?}`）→ 渲染前**只读缓存**（整段或覆盖该段的按需范围缓存），缺蒙版/背景非法直接失败并列出已缓存目标与重跑命令（不隐式下载/推理）；透明背景段仅支持单段直出（无转场/fade_out/black_tail/BGM，输出 `.mov`/`.webm`）；**字幕**：`--subtitle` 可重复（.srt，相对当前目录）或 `--subtitle-text/--subtitle-start/--subtitle-end` 单句直给（成片秒），样式 `--subtitle-*` 覆盖 plan.subtitles.style；普通成片与透明/matte 单段直出都支持，详见「字幕」章 |
| `flow-check RENDERED [--plan P] [--recipe 配方] [--json]` | **流畅度体检**：音频跳变/节奏问题，答案先行；报告头显示评分配方，长对白/慢节奏被高燃阈值误判时提示 `--recipe warm-story` 重评（只改评分不改片）；**第 15 批 A1 近静音措辞**：两侧都 < -50dBFS 跳过，仅一侧近静音给 `direction`（`静音→有声`/`有声→静音`）+`silent_side`+`left_rms/right_rms` 的 warn（不算无限 dB）；**第 11 批**：按 `<out>.cuts.json` 的 `parts` 识别 `overlap`——跨重叠边界跳过 A1 响度比较（交叉淡化不是硬切跳变）、取样窗夹在各自主段内、节奏规则按主段成片时长算；无 cuts.json 时退回旧接缝逻辑 |
| `bill [--json]` | **消耗账单 v2**：同素材基线 `R_est`；视觉成本**双口径**：按张估（800/张，偏乐观）与按像素估（拼图像素/单帧像素×800）；文本/ASR 分项（内容账估算上界，非实测，两口径均未标定）；第 12 批增 `reads`（`read.image` 自报账，未记录时明确「0 不代表真没读图」）与 `hints`，文本读图行同步提示 |
| `scorecard [--json]` | **只读记分卡**：`R_est` / `R_pixel_est` / `R_meas` 状态、读图计量（`read-log` 记账的拼图/单帧张数与可用数；`reads.status=未记录 read.image` 时提示 `read_log_command`，「0 不代表真没读图」）、analyze·render 耗时、镜头场记与章摘要覆盖 |
| `recipe list/show NAME` | 审美配方卡（高燃/温情/vlog，可覆盖的起点参数） |
| `lint PLAN.json [-r 配方] [--style standard\|long_take\|story\|full_clip] [--summary] [--json] [--strict]` | 镜头规范校验（R1 钩子/R2 节奏/R3 密度/R4 转场/R5 渐隐黑/R6 理由/R7 `matte` 字段语法/R8 `subtitles` 语法（给 plan 路径时也读 SRT；重叠 cue 记 warn）/R9 重叠转场与 `effects` 规格）；**第 10 批**：R9 校验对象 `transition_after` 与 `effects`（未知类型/参数、越界、区间冲突、末段重叠、effects+matte 互斥、matte 段参与重叠、自定义模块/callable/字体图片可用性；R4/R5 跳过对象转场；`full_clip` 不抑制 R9）；**第 11 批**：effects 与相邻重叠不再报错（可共存），仍校验 effects+matte 同段互斥、matte 段不参与重叠、effects 越界等。**第 9/12 批风格**：`--style full_clip`（整段保留原片）或 `long_take`（别名 `story`，长镜头叙事片：保留长镜头/少量精剪）只抑制节奏建议 R1/R2/R3（被抑制仍进 `suppressed`/`suppressed_rules` 可追溯），R4–R9 结构/正确性照常校验；plan 顶层 `"style":"long_take"\|"story"\|"full_clip"` 同理，CLI `--style` 覆盖 plan；`--summary` 只输出计数/规则分布/被抑制数（error 仍列明细，`--json` 省去逐条 warning）；退出码 0 通过 / 3 有 error（`--strict` 下 warn 也算）/ 1 读入失败 |
| `qc VIDEO [-w ws] [--expected-edl EDL.json] [--expect-duration S] [--expect-cuts "t1,t2"] [--only-hard-cuts] [--range START-END] [--sheet-out PATH] [--json] [--fields F]` | **成片紧凑体检（第 9 批）**：本地 64×36 灰度帧扫描 + 音频统计，默认零图片、一行 JSON（`verdict: pass\|warn\|fail`、`duration`、`cuts.detected/spikes/ignored/ignored_spikes/skipped/check`、`black_runs`、`audio{...}`、`issues`）；`--range` 只报改动区间内的硬切/黑场/期望剪点（增量复检）；**第 11 批 `--expected-edl`** 兼容 render 生成的完整 `cuts.json`：取 `duration` + `cuts[].actual_t`，有 `parts` 时自动识别 `overlap`/`transition`/`black` 非硬切分界与时间窗（并识别片尾 `fade_out` 淡出窗口，左开不吞末段起点真实硬切），返回的 `after_type` 与 `parts` 非硬切邻接的边界跳过、窗口内/边界的尖峰不参与期望剪点核对；旧格式数字数组/`{duration?,cuts?}`/对象 `actual_t` 仍兼容；**第 12 批 `--only-hard-cuts`** 纯开关：`cuts.spikes`/`detected` 也只保留真实硬切（排除非硬切窗口与黑场边界，`ignored`/`ignored_spikes[{t,diff,reason}]` 可追溯）；`check.detected` 始终按有效硬切计数；`--sheet-out` 仅在有可定位异常时生成异常帧联系表（≤16 格）；有 error 退出码 3，仅 warn 退出 0。**第 15 批**：接受 `-w/--workspace`（只读成片，`-w` 不读写工作区）；`--expected-edl` 解析 cuts.json 的 `internal_cuts[]`（`{segment,out_t,source_t}` 或秒数）按内部剪点核对——命中进 `cuts.internal_matched`/`check.internal_matched`，未命中进 `internal_ignored`（不算多剪点、缺失不算错）；`--range` 同步过滤；文本显示「内部剪点 命中 x/忽略 y」 |
| `score PLAN.json [-r 配方] [--json]` | 变体对比代理分（人做终审） |
| `polish PLAN.json [-o out] [--json]` | **剪点体检（挪刀看看）**：每刀挪一挪的对比，-o 落刀抛光（零 token） |
| `case save/list` | 案例库：剪成过的计划+「为什么」，按需借参考 |
| `taste` | 口味画像：历次偏好积累（越用越懂你） |
| `plan snapshot PLAN.json [--json]` | **plan 快照**（第 11 批）：按语义字段规范化后存内容寻址快照 `<ws>/plans/snapshots/<sha256>.json` + 更新 `<ws>/plans/latest.json`；同内容幂等（`created:false`）；`--json` 给 `snapshot/rev/created/created_at/segment_count/source/source_plan/snapshots_dir`；坏快照重存可自愈；写盘失败报 `SNAPSHOT_WRITE_FAILED`；失败不落盘 |
| `plan diff PLAN.json [--against last\|快照id/前缀] [--json] [--summary]` | **计划增量 delta**（第 11 批）：新 plan 对比上次/指定快照（默认 `--against last`），只输出 `added/removed/modified/global`、`modified[].changes[{field,old,new}]`、`unchanged_indexes`（未变段，可跳过重读）、`counts`、`film{old_duration,new_duration,delta,affected_range}`；`--summary` 只一行摘要；`--json` 机读；空白/键序/未知字段不计变更（语义字段见第 8 节）；错误 `SNAPSHOT_MISSING/SNAPSHOT_NOT_FOUND/SNAPSHOT_AMBIGUOUS/SNAPSHOT_INVALID/PLAN_NOT_FOUND/PLAN_INVALID` 退出 1 |
| `plan snapshots [--json]` | 列出 `<ws>/plans/snapshots/` 快照（时间/来源/来源 plan/段数，标 latest）；`--json` 给 `count/latest/snapshots[]/snapshots_dir`；空工作区 `count:0, latest:null` 退出 0 |
| `repeats [VIDEO] [-w ws] [--plan PLAN] [--min-frames N] [--window N] [--frame-threshold F] [--threshold F] [--min-gap S] [--max-candidates N] [--only-cross-segment] [--sheet] [--json] [--fields F] [--quiet]` | **本地全量逐帧帧对帧重复扫描（第 13–14 批，0 token）**：无固定 10 帧窗口——第 1 帧对全片每个合法后续帧……直到最后一帧（按 lag×位置分块向量化只为速度/内存，不抽样、不设固定滑窗门槛、不聚合成块向量）；逐帧余弦 ≥`--frame-threshold`(0.95) 记为命中，连续命中帧汇总成**任意长度**的 run，低于阈值即断裂、不合并/不桥接；`--min-frames`（默认 2）只定义成段至少几帧（默认排除单帧巧合/转场/黑屏；设 1 可看含单帧的全部命中段），`--window` 仅为已弃用兼容别名（等价 `--min-frames`，两者同给报 `REPEATS_ARGS`）。候选准入：`frames ≥ --min-frames` 且 `mean_similarity ≥ --threshold`(0.985) 且 `lag_s ≥ --min-gap`(1.0s)；非均匀时间轴逐帧对按 `t[s+lag]−t[s] ≥ --min-gap` 过滤（不合法帧断开 run）。**计算评分**：`evidence_score = Σ max(0, (sim − frame_threshold)/(1 − frame_threshold))`（对该 run 每一帧累加）；候选按 `evidence_score / frames / confidence` 降序、跨 lag 左右区间均重叠 ≥50% 聚类去重、`--max-candidates`(10) 截断（`truncated` 记录）。`--plan` 按段顺序拼成片帧流检测跨段重复并另查 `source_overlaps`（同源区间重用，短于 `min_frames` 也能发现）；`--sheet` 写 ≤5 候选联系表 `<ws>/sheets/repeats_*.jpg`（无候选不写）。**候选字段**——单视频：`index/left_idx/right_idx/left_start_t/left_end_t/right_start_t/right_end_t/lag_frames/lag_s/frames/hit_frames/hit_ratio/all_hit/min_similarity/mean_similarity/coverage/confidence/evidence_score/exact/kind(exact\|near)/static/needs_llm_review`；`--plan` 候选：`index/out_start_t/out_end_t/segment/video_id/src_start_t/src_end_t/left/right（各含 out_start_t/out_end_t/segment/video_id/src_start_t/src_end_t/crosses_segments）/lag_frames/lag_s/frames/hit_frames/hit_ratio/all_hit/min_similarity/mean_similarity/coverage/confidence/evidence_score/exact/kind/static/needs_llm_review`（plan 候选不含 `left_idx/right_idx/left_start_t/left_end_t/right_start_t/right_end_t`）；**第 15 批** plan 候选增 `left_segment/right_segment/within_segment/cross_segment`（左右落在同段 vs 跨段/跨多段，互斥互补；单视频恒 false/null），`stats` 增 `total_candidates/cross_segment_candidates/same_segment_candidates`；`--only-cross-segment`（仅 `--plan`、纯开关）只输出 `cross_segment=true` 候选（同段只计数/聚类去重、不占 `--max-candidates` 名额；`source_overlaps` 仍单独列；用于单视频报 `REPEATS_ARGS` 退出 2）。`source_overlaps`（仅 `--plan`）。`stats`：`frames/lags/comparisons/runs_total/runs_considered/candidates/clusters_merged/truncated/min_frames/elapsed_s`（+第 15 批跨段/同段计数）。**不自动删**、相似度非语义判定，候选是给大模型/人最终判断的提示（`needs_llm_review:true`）；错误码 `REPEATS_ARGS`(退出2)/`REPEATS_NOT_INDEXED`/`REPEATS_PLAN`/`REPEATS_FAILED`(退出1) |
| `result show PATH [--fields F] [--path DOTTED] [--limit N] [--offset N] [--json] [--head N] [--tail N] [--lines A-B] [--grep TEXT]` | **选择性读取落盘输出（第 13 批）**：JSON 默认只给结构摘要（键/类型/长度，不倾倒全文）；`--path` 取子树、`--limit/--offset` 切片数组、`--fields` 字段投影（可组合）；文本默认开头摘要，`--head/--tail/--lines A-B/--grep TEXT`（四选一；`--grep` 命中默认 20，可 `--limit/--offset` 分页）；`--json` 输出单行 JSON；结果自身也受全局预算约束。错误 `RESULT_NOT_FOUND/RESULT_INVALID`(退出1)、`RESULT_ARGS`(退出2) |
| `result list [-w ws] [--json]` | 列出已落盘输出（时间/命令/大小/路径）：默认 `~/.cache/cutlens/outputs`；`-w` 列 `<ws>/outputs` 与 `<ws>/.cutlens/outputs`；`CUTLENS_OUTPUT_DIR` 优先；`--json` 给 `dirs/count/outputs[]` |
| `search VIDEO [QUERY] [--image P] [--top-k N] [--json]` | 找帧（clip 后端才能文本搜）；第 11 批新增 `--json`：`{schema_version,ok,video_id,count,hits[{score,t,frame_id,idx,path}]}`，失败 `SEARCH_FAILED` 结构化 JSON 退出 1 |
| `asset import/list/search/rm` | 素材库管理（转场/特效/贴纸）；第 11 批 `asset list [--kind K] --json` → `{schema_version,ok,count,assets[]}`、`asset search [QUERY] [--image P] [--kind K] [--top-k N] [--embedder E] --json` → `{schema_version,ok,count,hits[{score,asset}]}`（失败 `ASSET_SEARCH_FAILED`）；`--fields` 同步可用 |
| `status [--json]` / `view` | 工作区概览（含下一步提示）/ 过程界面 |

### 给 AI Agent 的约定（机读 / 往返 / 退出码）

- **机读**：支持 `--json` 的命令在 stdout 只输出**一行 JSON**（顶层带 `schema_version`），提示与错误走 stderr；`--dry-run` 也支持 `--json`。第 9 批把 `notes`（`import/clear/list/show`，含 `--manifest` 批量）和 `shots`（多 VIDEO/`--all`）、`lint`、`qc` 都补齐了 JSON/结构化错误。第 11 批给所有带 `--json` 的命令加 `--fields TEXT`，并给 `search`、`asset list`、`asset search` 补了 `--json`。
- **字段投影 `--fields`（第 11 批；省 token）**：`--json --fields "a,b.c,d.e.f"`（逗号分隔+点路径；对 list 逐元素投影；始终保留 payload 中存在的 `schema_version`/`ok`；字段名须与完整 JSON 输出一致、按顺序输出）。不带 `--fields` 时输出逐字节不变；非 `--json` 时忽略；空字段/坏语法/字段不存在输出单行结构化错误 `{schema_version,ok:false,error:{code:"FIELDS_INVALID",message,hint}}` 并退出 2。常用示例：`shots <vid> -w ws --summary --json --fields video_id,shots.index,shots.start_t,shots.end_t`；`render plan.json --dry-run --json --fields expected_duration,segments.start_t,segments.end_t`；`lint plan.json --summary --json --fields errors,warnings,rule_counts`；`plan diff plan.json --json --fields summary,counts.modified,unchanged_indexes,modified.changes.field`；`qc out.mp4 --json --fields verdict,ok,duration.actual,issues.code`。
- **全局输出预算与 `result`（第 13 批）**：默认 6000 字符（`CUTLENS_OUTPUT_BUDGET` 可调，0=关闭；任意位置可加 `--max-output N`/`--max-output=N`/`--no-output-budget` 不带值开关，CLI 覆盖 env）。未超限 stdout 逐字节不变、退出码不变、stderr 不受影响；超限时完整输出落盘（`CUTLENS_OUTPUT_DIR` > 显式 `-w` → `<ws>/outputs` > 无 `-w` → `~/.cache/cutlens/outputs`；文件名含时间/命令/内容 sha1 前 10），stdout 换成受预算约束的单行 JSON 回执（`schema_version/ok` 在前 + 小标量摘要 + `output_budget{limit_chars,actual_chars,spilled,full_output,command,...}` + `hint`；`--fields` 效果保留）或文本 head/tail+省略+路径；落盘失败 stderr 警告并安全降级为内联截断；`-h/--help/--version` 与 `view` 不捕获。之后只用 `result show <full_output> ...` 选择性读字段/路径/切片/行/`--grep`，或 `result list [-w ws] [--json]` 列已落盘输出；**禁止直接 cat 整个落盘文件**。示例：`status -w ws --json --max-output 800` 回执给 `full_output` → `result show "<full_output>" --json`（默认结构摘要）→ `--fields workspace,video_count --json` 或 `--path videos --limit 5 --offset 0 --json`；文本 `--head 40`/`--lines 10-30`/`--grep "候选" --limit 20`。错误码 `RESULT_NOT_FOUND/RESULT_INVALID` 退出 1、`RESULT_ARGS` 退出 2。
- **出片前重复候选（第 13–15 批）**：写完/改完 `plan.json` 后、`render` 前先 `repeats --plan plan.json -w ws --json`（本地 0 token，全量逐帧帧对帧、无固定窗口；默认 `--min-frames 2` 只报 ≥2 帧连续命中段，单帧巧合/转场/黑屏不报，`--min-frames 1` 可看单帧；只看候选字段，必要时 `--sheet` 看 ≤5 候选联系表，不重读全片）；plan 候选带 `left_segment/right_segment/within_segment/cross_segment`（第 15 批），只关心跨段重用加 `--only-cross-segment`（同段只计数不占名额，`source_overlaps` 仍单独列）；候选只代表画面向量相似，不自动删任何片段，是否故意重复交大模型/人判断（`needs_llm_review:true`）。
- **退出码**：0 成功；1 应用失败（含 `--dry-run` 预检不过、`plan` 快照错误、`repeats` 未入库/计划错、`result` 找不到/无效）；2 用法错误（Typer；含 `--fields` 报 `FIELDS_INVALID`、`repeats` 的 `REPEATS_ARGS`、`result` 的 `RESULT_ARGS`）；3 `lint`/`qc` 有 error（`lint --strict` 下 warn 也算）。超预算落盘/回执不改变原命令退出码；落盘失败安全降级也不改变退出码。
- **计划先审批（硬规矩）**：先输出中文剪辑计划（逐段源起止/时长/理由/转场/预计成片时间）等用户确认，**未获明确同意不 render、不自写合成器出片**；确认后才剪原片，改稿只改点名段。
- **增量复检（硬规矩）**：已确认且未改段不重新读图/不重读故事板，只重算受影响段与相邻接缝的数值；改完先 `qc out.mp4 --range A-B --json`（零图片；`qc` 现在也接受 `-w ws`），只有异常才 `--sheet-out` 看异常格。`render --dry-run --json` 的 `qc_preflight` 先看内部源剪点 `internal_cuts` 与疑似软接缝 `soft_seams`（<0.08 可能被 qc 判缺剪点）；`qc --expected-edl <out>.cuts.json` 把内部剪点按命中/忽略核对（不算 UNEXPECTED_CUT、缺失不报错）。重复剪辑只查 `notes show --json`。
- **plan diff 只读 delta（硬规矩，第 11 批）**：改完 `plan.json` 先 `plan diff plan.json -w ws --json`（默认 `--against last`，可给快照 id/前缀）；diff 未提及的段（`unchanged_indexes`）视为未变、禁止重读其 shots/notes/故事板/单帧，只读 `added/modified/removed/global` 与 `film.affected_range`。快照由 `render --dry-run`/`render` 成功自动落在 `<ws>/plans/`（内容寻址+latest，幂等；失败不留），或 `plan snapshot plan.json -w ws`；`plan snapshots` 列出全部快照。`plan diff` 的成片时间是计划级估算，实际帧格/吸附以 `render --dry-run`/`<out>.cuts.json` 为准。
- **推荐最省路径**：`python -m cutlens prep a.mp4 b.mp4 … -w ws --json`（一次入库多源，已含章级故事板）→ `shots <vid> -w ws --summary [--stable]`（先读章节拼图；镜行给拼图格区间+单帧名，细节才回单帧；大 JSON 加 `--fields`）→ `notes import <vid> notes.json --json`（多个用 `--manifest`，之后反复剪辑只查 `notes show --json`）→ 写 plan 并发用户审批 → `lint plan.json --style full_clip --summary --json`（整段保留原片风格；叙事长镜头用 `--style long_take` 或别名 `story`；普通用 `lint --json`）→ `repeats --plan plan.json -w ws --json`（全量逐帧、无固定窗口查重复画面候选，默认 ≥2 帧连续命中段按 `evidence_score` 排序；看跨段加 `--only-cross-segment`；只看候选、必要时 `--sheet`）→ 有段内特效先 `preview plan.json --segment N --json`（不编码视频）→ `render plan.json --dry-run --json`（看 `qc_preflight`；不写出片；成功后留 plan 快照）→ `render --json` → 改稿先 `plan diff plan.json -w ws --json` 只看 delta → `qc out.mp4 --json`（局部改动 `--range`；可带 `-w ws`）；`flow-check --json` / `bill` / `scorecard` 作参考。读完图用 `read-log <路径...> -w ws` 记账（本地 0 token；Kimi Code 用 `Read` 读图后必须手动批量记）。任何命令超全局输出预算（默认 6000 字符）会给落盘回执，改用 `result show <full_output> --fields/--path/--limit` 或文本 `--head/--tail/--lines/--grep` 取所需，不整篇读回。
- **Kimi Code 适配（第 15 批实测）**：① 读图工具是 `Read`（不是 `read_image`），读完立刻批量 `cutlens read-log <路径...> -w ws` 记账，否则 `scorecard`/`bill` 显示「未记录 read.image」；② Windows 上 `cutlens --json | python` 需要 `PYTHONUTF8=1` / `python -X utf8`，或先重定向到文件再用 `encoding="utf-8"` 读；③ 子进程用 `[sys.executable, "-m", "cutlens", ...]`，不依赖全局 bash 包装器；④ `qc` 现在接受 `-w ws`（只读成片，`-w` 被忽略）。
- **第 15 批新能力速记**：`planar_replace` 段内透视贴图（track JSON 的 quad 两种等价写法：4×[x,y] 或扁平 8 数字 `[x1,y1,x2,y2,x3,y3,x4,y4]`，凸四边形归一化 TL→TR→BR→BL / 省略 track 自动色键默认 `#008000` + `hue_range 45` + `min_saturation 0.25` + `min_area_fraction 0.001`，噪点帧按缺失插值/透传）+ `preview` 特效预览；`qc` 内部源剪点 `internal_cuts`、dry-run `qc_preflight` 软接缝、`qc -w`；`matte photo.jpg -o cutout.png` 图片直接 RGBA PNG；`speech` 本地语音活动 VAD；`repeats` 跨段字段与 `--only-cross-segment`。
- **抽帧时间码**：抽取用 `fps=round=up` 对齐真实像素时间（新工作区 meta 打标）；旧工作区读取时按帧间隔自动补半周期，不重抽也能对齐（`shots`/故事板时间码不再偏 0.5s）。
- **读帧闸门**（向量/动量曲线的用途）：本地先算出「哪里变了、哪些重复或变化很少」——`shots` 的动量（趋势/动作峰/静点）与 `⚠重复·可跳过读图` 标注就是给 AI 的读帧预算表，不逐帧全读；但「变化少 ≠ 不重要」，静止特写仍可按需读图，不删信息。
- **token 口径**：`bill`/`scorecard` 报的是**估算上界**（同素材基线、内容账）；真正验收看实测台账 `R_meas`（当前未接入平台 usage，`scorecard` 会显示未接入）。
- **成本优先顺序（第 8 批起）**：① 有 BGM 先 `music inspect <音频> --json`（BPM/置信/拍格/能量段；低置信看 `warnings` 并接受能量拍回退）→ ② 卡点渲染直接用内置帧补偿：`render … --fps auto [--snap-beats]`，之后只读 `cuts.json` 的 `cuts[]/cut_stats/frame_check` 核剪点，**不要再自写帧补偿脚本或二次重渲**（`--fps auto` 默认补偿；显式 `--fps N` 默认关，可加 `--fps-compensate`）→ ③ 长静帧/照片流先 `shots <vid> --stable --no-storyboard --summary`（一个 hold 只读一张代表帧，`saved_reads` 是估算）→ ④ 长段（如被并成一镜的几十秒到几分钟）先 `sheet <vid> --range START-END --fps F`（默认 16 格/4×4、长段自动降采样；一次读图看全段）→ ⑤ 严格区分估算与实测：`saved_reads`/`cuts_fixed`/`bill` 是估算，`frame_check`/`delta_ms`/`beat_err_ms` 是实测；不要把估算写成实测。

BGM 混入示例：`uv run cutlens render plan.json -o final.mp4 -w .\ws --music bgm.mp3 --music-volume 0.5 --music-fade-in 1 --music-fade-out 1.5 --music-start 0`。
第 12 批自动响度与 duck 示例：
```powershell
# 叠加原声：auto 让 BGM 综合响度比原声低 8 LU，并默认开启原声侧链 duck（默认压 8 dB）
uv run cutlens render plan.json -o final.mp4 -w .\ws --music bgm.mp3 --music-volume auto
# 仅替换原声：auto 对齐 -16 LUFS（replace 模式 duck 自动跳过并记录原因）
uv run cutlens render plan.json -o final.mp4 -w .\ws --music bgm.mp3 --music-replace --music-volume auto
# 显式数值音量（默认 0.5 旧行为、默认不开 duck；需要时显式开/调档，0=不压低）
uv run cutlens render plan.json -o final.mp4 -w .\ws --music bgm.mp3 --music-volume 0.5 --music-duck --music-duck-db 6
# 先预演（--dry-run 按源段估算原声/BGM LUFS 与 duck，不写出片）
uv run cutlens render plan.json -o final.mp4 -w .\ws --music bgm.mp3 --music-volume auto --dry-run --json
```
默认**叠加原声**：`--music-volume` 只调 BGM 轨（成片原声不动），淡出锚定成片结尾；加 `--music-replace` 则只用 BGM 替换原声（`--music-volume` 仍生效）；BGM 不够长时尾部静音补齐、不循环；`--music` 也接受 `asset import -k music` 的素材 id。`--music-volume` 默认 `0.5`（旧行为不变）；`auto` 时用 ffmpeg ebur128 实测：叠加模式 BGM 对齐到「原声综合响度 − 8 LU」，`--music-replace` 对齐到 `-16 LUFS`，原声无音轨/静音时回退到 `-16 LUFS` 并在 `auto_fallback` 记录，BGM 无音轨/不可测按 0 dB 回退同样记录。`--music-duck` 用原声作侧链 `sidechaincompress`（ratio 4、attack 20ms、release 250ms、默认压 8 dB，`--music-duck-db` 0..30，0=不压低）：`--music-volume auto` 时默认开，显式数值音量时默认关，`--music-duck/--no-music-duck` 可覆盖；替换模式、原声无音轨、原声静音/不可测、db=0 时跳过并写入 `duck_skipped_reason`。`--dry-run` 用源段拼接估算原声 LUFS + 实测 BGM LUFS，与 render 共用同一决策函数；数值为预估值，成片以 render 实测为准。可商用/CC0 配乐来源清单见 [`skills/cutlens/references/cc0-music.md`](skills/cutlens/references/cc0-music.md)（下载时须自行核对许可，不要直接扒版权曲）。
有 `--music` 时 `--snap-beats` 改吸**配乐**节拍（按成片时间轴，自动扣掉 `--music-start` 偏移）；成片帧率默认 `--fps auto`（跟随主素材、上限 30，避免 23.976/24fps 被硬拉 30 的重复帧顿挫），可显式 `--fps 24` / `--fps 30` / 任意正数；`--snap-beats` / `--snap-motion` / `--music-replace` 是纯开关，不带值。

## 成本优化（music inspect / 帧补偿与真实剪点 / shots --stable / sheet 联系表）

针对「长会话反复读图、自写脚本补帧、自制联系表」这几类返工与上下文大头，本批把绕路变成内置能力（全部本地计算、0 token）：

### 1) `music inspect`：先分析配乐，再决定卡点/能量段

- 算法：50ms 窗对数能量上升率做 onset 包络（纯音/鼓点都只出单一尖峰）→ 自相关 + 对数先验估速度 → 分数帧相位网格两阶段精修拍长（23.976/29.97 等非整数帧率也不会把拍长卡在整数帧平台）→ 倍频消歧 → 前后半段分数相位漂移检测。
- 输出字段（`--json`）：`bpm, bpm_conf(high|medium|low|none), bpm_conf_score(0..1), grid_t(拍格间隔秒=60/bpm), bar_t(4拍), first_beat_t, beat_source(grid|energy_peaks), grid_trusted, beats_t, phase_drift, energy_sections[{start,end,level(low|mid|high),mean_dbfs}], loudness{rms_dbfs,peak_dbfs,crest_db}, warnings`。
- 置信：`high≥0.6`、`medium≥0.38`、否则 `low`；`medium/low` 时未达 high 的估算仍给出 `bpm`，但 `low` 不用于吸附——`beats_t` 回退 `beats.compute_beats_from_file` 的能量峰并带 `LOW_BPM_CONFIDENCE`（相位漂移 >12% 另带 `TEMPO_DRIFT`）；静音 `bpm=null, bpm_conf=none, SILENT_AUDIO`；过短 `<2s` 带 `SHORT_AUDIO`。
- 能量段：0.5s RMS + 2s 平滑，相对中位数 `>+3dB=high`、`<-4dB=low`，合并 <1s 短段。响度：整体 RMS/峰值 dBFS 与动态 `crest_db=peak-rms`。
- 文本输出默认只列前 16 个拍点（`--all` 全列；`--json` 全量）；实测真实配乐文本 442 字符 / JSON 973 字符。
- **render 接入**：`--music` 存在时 `_apply_snapping` 用 `music_grid`（高/中置信）把拍点先量化到成片帧格 `round(b*fps)/fps` 再减 `music_start` 偏移做吸附；cuts 顶层的 `music_grid` 记录 `bpm/bpm_conf/.../beats_t`，每刀按其实际剪点算 `nearest_beat_t/beat_err_ms`。低置信时吸附回退能量拍，`music_grid.beat_source=energy_peaks` 明示。

### 2) 帧补偿 + 真实剪点（`cuts.json` schema v3）

- 根因（真实会话审计）：`render --fps auto` 首渲逐段独立 `round(d*fps)` 取整 + AAC/容器取整，剪点误差随段数累积（独库 72 段计划越后越晚，最大 +192ms），旧 `cuts.json` 的 `seams_out` 只记请求值/计划差 0，逼得会话自写 `compensate_plan.py` 帧补偿并整片重渲。
- 开关：`--fps auto` 默认**开**；显式 `--fps N` 默认**关**（旧行为不变）；`--fps-compensate/--no-fps-compensate` 三态覆盖；`render_plan/dry_run_plan(fps_compensate=...)`；cuts 里记 `fps_compensate` 布尔。
- 规划：`_plan_frame_schedule` 给每个 part（seg/有效 transition/black 尾，转场与黑尾各自参与取整）分配整数帧：补偿开时累积帧格 `cum += d; target=max(prev+1, round(cum*fps)); frames=target-prev`（每段至少 1 帧；请求累计到第 k 各 part 的落点 = `round(Σd*fps)/fps`，每刀偏差 ≤ 半帧且**不累积**）；关闭时 `max(1, round(d*fps))`。`fade_out` 只改画面/音频淡出、不改时长。
- 编码：`_encode_cmd/_encode_matte_cmd` 新增 `frames`，输出加 `-frames:v N` 且 `-t N/fps`（6 位小数）；黑尾 lavfi `color d=N/fps` 同样锁帧；色块源时长写 6 位小数避免先截断。
- 实测：渲染后 `ffprobe` 逐 part 统计实际帧数写 `frame_check[{part,type,planned,actual,delta,status}]` 与 `frame_mismatches`；>1 帧发 `render.frame_mismatch` 警告事件。探针验证 29.868/23.976/24fps 下 `-frames:v + -t N/fps` 可精确到 N 帧；真实 1080p 源片渲染 5 个 part 的实测帧数 69/82/66/13/9 全部等于计划，Σ=239=成片 ffprobe 帧数。
- `cuts.json` v3 只增不改：保留 `seams_out`（语义=成片实际剪点，按编码帧数累加）、`parts`、`snaps`、`beats_film`、`music_offset`、`plan/plan_path`、`mattes`、`subtitles`、`fps`、`audio_normalize`、`duration`、`music`；新增：
  - `seams_planned`：请求剪点（成片时间轴累计请求时长）；
  - `seams_out`：实际剪点（累计实际帧数/fps，3 位小数）；
  - `parts[]`：`type/dur/requested_dur/actual_dur/frames/delta_ms`（`dur=actual_dur=frames/fps`；单段 `delta_ms` 上限约 1 帧，因起止各自取整）；
  - `cuts[]`：`index(1起)/after_part/after_type/segment(1起)/requested_t/actual_t/delta_ms/nearest_beat_t/beat_err_ms/comp_fixed`（无配乐时 nearest/err 为 null）；
  - `cuts_fixed`：补偿开时相对「逐段独立取整」改变了落点的刀数（关闭时 0）；`cut_stats`：`cuts/max_abs_delta_ms/mean_abs_delta_ms/max_abs_beat_err_ms/mean_abs_beat_err_ms`；
  - `frame_check/frame_mismatches`、`music_grid`。
  - `--dry-run --json` 用同一套 `_build_parts/_build_cut_timeline/_apply_snapping`：`parts/seams_out/seams_planned/cuts/cuts_fixed/cut_stats/music_grid/beats_film/snaps` 与渲染后 cuts.json 逐项相等；`expected_duration=Σframes/fps`。
  - `--json` 渲染摘要新增 `cuts_file/fps_compensate/cuts_fixed/cut_stats/music_bpm/music_conf`；文本/`format_dry_run` 增加「剪点：N 刀 · 请求→实剪最大偏差 …ms · 帧补偿开/关（校正 M 处）· 配乐拍点误差最大 …ms」一行；`render.cuts` 事件同步记录。
- 透明通道单段直出仍不锁帧（保持 alpha 导出路径），cuts v3 中 `fps_compensate=false`、单 part + 实测帧数/估算的 `frame_check`，`cuts=[]`。

### 3) `shots --stable`：稳定段 hold（不改默认）

- 仅在显式 `--stable` 时返回 `holds` 与 `stable`；**默认输出（镜头/章节/边界/字段）完全不变**，场记按 shot index 绑定不受影响。
- 规则：相邻帧动量 `1-cos(v[i],v[i-1])`（`motion.envelope_from_vectors`）≤ `max_diff=0.03` 的链接持续 ≥ `min_sec=3.0s` 即成 hold（覆盖照片流慢推 ≤0.03；`mean_diff≤0.005` 标 `kind=still`，否则 `slow`）；任何一步超过上限（切镜/跳变/字幕大变化）即断。
- 口播门控（宁严勿宽）：对源音轨按 50ms 窗算 RMS dB，若某窗 > `-42dBFS` 且其 1s 邻域内 dB 标准差 ≥ `2.5dB`（语音样音节起伏），记「不稳定时刻」；落在链接区间内就断链——固定机位口播/人声起伏不会被误并；无音轨时 `params.audio_checked=false` 并跳过门控。阈值全部写入 `stable.params`（`max_diff/min_sec/still_max/audio_checked/speech_active_dbfs/speech_mod_std_db/audio_win_sec`）。
- 输出：`holds[{index,start_t,end_t,duration,frames,rep_frame_t,rep_frame,rep_frame_path,mean_diff,max_diff,kind,saved_reads}]`，`stable{params,hold_count,hold_seconds,frames,saved_reads,saved_reads_estimated:true}`；`saved_reads=Σ max(0,frames-1)` 是估算的读图次数节省（一 hold 只读 1 张代表帧即可），摘要/文本明确写「估算省读 N 张（估算值）」；`--summary` 列前 12 段（完整见 `--json`），完整 md 列前 20 段。
- 真实独库 243s 源片（1fps/243 帧）：检出 12 个 hold（39.0s、覆盖 51 帧、估算省读 39 张，其中 still 5 个 / slow 7 个，`audio_checked=true`）；`shots --summary` 2,138 字符（完整 md 6,245），`--stable` 摘要 3,199 字符。合成静帧幻灯片 2 段各 4s → 2 hold；同一静帧配口播样音频 → 0 hold（120 个起伏时刻断链），无口播门控会误并。

### 4) `sheet --fps/--range`：自定义区间联系表

- 触发：给 `--fps` 或 `--range` 即走新 `make_range_sheet`；两者都不给时旧 `--cells 4/8/16` 路径完全不变。
- 采样：`requested_count=floor((end-start)*fps)+1`（含首尾）；≤ `cells` 用请求 fps；> `cells` 自动均匀降为 `cells` 格（`auto_downsampled=true`、`effective_fps=(cells-1)/span`、保留 `requested_fps=原 fps`），避免长段糊成白花图。`cells` 默认 16（4×4），支持 1–36；竖屏源用 270×480 格、横屏 480×270，格宽均 ≥240px；标签条 30px、字体 18px 烧 `#i t=源秒`（末端 -ss 不足时回退前移并在清单记实际 `frame_t`）。
- 优先复用索引内 ±0.12s 的帧（`source=index`），否则 ffmpeg 现抽真帧（`source=grab`）。
- 输出：默认写 `<ws>/sheets/<vid>_rng_<start>-<end>s_<n>c.jpg` + 同名 `.json` 清单；`--json` 返回 `{schema_version,video_id,sheet,manifest,range,requested_fps,effective_fps,auto_downsampled,cells,cols,rows,cell,label_height,frames[{cell,t,frame_t,source}],saved_reads,saved_reads_estimated}`；文本 3 行摘要含「请求 fps → 实际 fps（自动降采样：是/否）… 估算可省读 N 张（估算）」。
- 校验：`0<fps≤120`、`1≤cells≤36`、起点 ∈[0,duration)、终点 >起点 且 ≤ duration+0.05，非法报可行动中文错误并退出 1；`--chapters` 与 `--fps/--range` 互斥；`--range` 与 `--start/--end` 二选一（只给 `--fps` 时可由 `--start/--end` 定范围，默认整段）。
- 真实独库 54–243s（189s）：默认 `--fps 1` 请求 190 点 → 16 格 4×4、`effective_fps=0.079`、3.9s 出图 632KB；目检 16 格画面清晰、`#1 t=54.00s … #16 t=242.94s` 可读，一张图覆盖过去被并成单镜的整段并省去 21 张自制联系表式读图。

### 5) 估算口径与未做项

- **估算值**（均标注 `*_estimated`/「估算」）：`stable.saved_reads`、联系表 `saved_reads`、`cuts_fixed`（相对未补偿的落点变化刀数）；**实测值**：`frame_check` 的 ffprobe 帧数、`cuts[].delta_ms/beat_err_ms`、`cut_stats`、输出 duration/fps、CLI 输出的字符/字节数。
- 未做/边界：未重跑独库全流程 AI 重剪，因此「轮次/读图/token 降 30%」是依据审计权重的估算而非实测对照；`music inspect` 对 5 首真实电影感 BGM 得到 2 首 medium（104.0/113.3 BPM）、3 首 low 回退能量拍并告警（不冒充高置信）；`--stable` 对鼓点/强音乐也会因音频起伏断链（保守）；`--fields` 字段裁已在第 11 批提供（见第 8 节），`--slim` 未做——仍以 `--summary`/`--json`/`--fields` 与联系表为主。

### 6) 第 9 批（T28–T34）：计划先审、增量复检、零图 QC、契约统一

针对「圣诞标语」剪片会话审计（205 轮 / 337 次工具调用、`read_image` 93 次，其中 36 张成片 QC 图；45 次 `shots`、40 次 `notes import` 靠循环循环启动；10 次 `notes import --json` 因不支持该参数失败；整篇 SKILL.md 17,158 字符读入）：

- **两条硬规矩**（写入 `skills/cutlens/SKILL.md` 顶部与 README，AI 剪片必须守）：① 先写中文剪辑计划给用户改并明确同意，之后才 `render` 原片，未确认不得自写合成器出片；② 未改段不重读图片/故事板，只重算受影响段与相邻接缝的数值，验收先 `qc --json [--range]`，异常才看异常帧。
- **notes/shots 契约统一**：`notes import/clear` 支持 `--json` 与结构化错误；新增 `notes list` / `notes show`（不再手查 sqlite）；`notes import --manifest m.json` 一次进程批量导多视频（逐项隔离失败，`ok/succeeded/failed/results[]`）。`shots` 接受多个 VIDEO 或 `--all`，单进程返回批量 `results`（单视频输出结构完全不变；批量想省上下文用 `--summary`）。修掉 os error 32 的稳定入口：`uv run --no-sync python -m cutlens ...`（`src/cutlens/__main__.py`；实测在另一会话 `cutlens view` 占用 PID 17512 时正常）。
- **lint `style=full_clip` / `long_take`（第 12 批别名 `story`）+ `--summary`**：计划顶层 `"style":"full_clip"` 或 `--style full_clip`（整段保留原片）/ `long_take`（叙事长镜头，保留长镜头+少量精剪）只抑制节奏建议 R1/R2/R3，保留 R4–R8（及第 10 批起的 R9）正确性；10×15s 整段保留计划从 21 条 warning（R1×1/R2×10/R3×10）变为 0 findings + 21 suppressed（`suppressed_rules` 可追溯）。`--summary --json` 只给计数/规则分布/error 明细，输出 <320 字符（普通 `--json` 2,240B 量级）；`--strict` 不把被抑制的建议算失败；第 12 批 `long_take` 示例 9 条 R1/R2/R3 全进 suppressed，R4–R9 结构错误照报。
- **`qc` 成片体检（默认零图片）**：64×36 灰度逐帧扫描 + 音频统计，紧凑 JSON 给 `verdict pass|warn|fail`、时长/期望偏差、硬切尖峰、黑场（区分头尾/中段）、RMS/峰值/crest/削波/静音占比与 issues。`--expected-edl file.json`（`{duration?,cuts?}` 或 cuts 数组；第 11 批起也兼容 render 完整 cuts.json，取 `cuts[].actual_t` 并按 `parts` 跳过 overlap 邻接边界；**第 12 批**自动识别 `overlap`/`transition`/`black` 与片尾 `fade_out` 非硬切窗口并排除其尖峰，`fade_out` 左开不吞末段起点硬切，新增 `--only-hard-cuts` 纯开关、`cuts.ignored/ignored_spikes/skipped` 与 `check.detected`）/ `--expect-duration` / `--expect-cuts`；`--range START-END` 只检查修订区间内的硬切/黑场/期望剪点（增量复检）；`--sheet-out` 只在有可定位异常时生成异常帧联系表（≤16 格，无异常不写文件）。有 error 退出 3，仅 warn 退出 0。实测：批次 8 的 8.025s 真实渲染 `qc --json` 662 字符 / 1.5s（pass；4 个硬切 + 尾黑 0.301s）；独库 102.005s 成片 2,328 字符 / 4.3s（pass；68 个硬切尖峰、3,046 帧）；`--range 4.8-7.4` 543 字符，只报区间内 2 个硬切。
- **SKILL 瘦身 + 按需参考**：`SKILL.md` 26,595B / 17,158 字符 → **8,658B / 5,482 字符**（-67.4% 字节 / -68.0% 字符），拆出按需读的 `references/commands.md`、`references/matte-subtitles.md`、`references/pitfalls.md`（仓库与全局 `~/.config/mimocode/skills/cutlens/` 同步、哈希一致）；新增计划先审/增量复检/零图验收硬规矩与 `--range`、`notes show`、批量等新命令。注：当前桌面端 12-25 23:10 更新后技能目录从 47 个骤降为 9 个（多技能同时消失，非 cutlens 描述问题），本会话 `skill_search("cutlens 视频剪辑 自动剪辑")` 仍 `no_match`，需在桌面端插件页重新启用/等目录恢复；瘦身后的文件已就绪，恢复后即可被加载。
- **验证**：新增 5 个测试文件共 22 个测试（lint_style 7 / notes_cli 3 / shots_batch 4 / entrypoint 2 / qc 6），基线 156 → **178 passed**，`ruff` / `ty` 全过。当时未做项（已由第 10 批补齐，见下节 7）：自写重叠转场/逐帧特效的一等公民建模（当时 `transition_after` 是独立插片、非重叠；`qc` 可检成片但 cutlens 渲染仍不支持自定义重叠合成）；`preview --frames/--lowres` 独立命令未做，图像输出由 `sheet --range` 与 `qc --sheet-out` 覆盖（第 15 批已补 `preview` 命令，见第 12.1 节）。

### 7) 第 10 批（T35–T44）：渲染器原生重叠转场与段内逐帧特效

背景：用户明确要求「渲染器要通用地支持重叠转场、段内逐帧特效，这些基础能力一定要支持好」，不再让会话为「两画面一起缩小/互换、新画面放大、全屏滑屏、门板镂空字/爱心蒙版/光晕」自写合成器。本批把两类能力做进 cutlens 渲染器一等公民：新模块 `src/cutlens/effects.py`（规范化 + 内建效果 + 自定义插件加载）与 `src/cutlens/fxrender.py`（ffmpeg rawvideo RGB24 流式逐帧管线）；仍只用 ffmpeg + numpy + Pillow，**不引入 OpenCV 或新 pip 依赖**。

#### 7.1 计划格式与时间线语义（旧计划逐项不变）

- **旧版字符串 `transition_after: "素材id"`**：完全保持旧行为（独立 additive part，总时长=各段+转场+黑尾；旧 178 测试全部原样通过；cuts schema_version 仍为 3）。
- **重叠转场对象**：`transition_after: {"overlap": 0.6, "effect": ...}`（`duration` 可替代 `overlap`；缺省 effect=dissolve）。
  - 每段主区间 = 该段源时长 − 与上一段重叠 − 与下一段重叠，必须 >0 且至少 1 帧；重叠本身也至少 1 帧；**最后一段不允许重叠**。
  - jobs 顺序：`seg`(主区间) → `overlap` → 下一段 …；成片帧数仍由 `_build_parts` 按 `--fps auto`/帧补偿同一套累积帧格分配，`overlap` 请求时长=overlap 秒，实际 `frames/fps`；`expected_duration=Σframes/fps`。总时长净缩短 = Σ(实际重叠秒)。
  - 源窗口连续：A 段 head(上一重叠)+main+tail(下一重叠) 连续占用源帧，重叠 A 尾=`a_src_start`(A 主区间结束源时间)、B 头=`b_src_start`(B 段源入点)，B 主区间紧接着 B 头之后，不重复不跳帧。重叠段若还有旧素材转场，则照旧在重叠之后追加独立 `transition` part。
  - 音频：A 尾切片与 B 头切片等长 `acrossfade=d=重叠秒:c1=tri:c2=tri`（无音轨侧用 `anullsrc` 静音参与交叉淡化）；重叠两侧不再叠加旧版 50ms 接缝短淡/响度包络，避免双淡。
- **段内 `effects`**：`[{"type":"mask_focus"|"custom", "start_t":0.0, "end_t":1.2, "params":{...}}, ...]`，`start_t/end_t` 相对该段源入点秒（`end_t` 省略=到段尾），帧落点 `[round(start_t*fps), round(end_t*fps))` 半开；多效果按列表顺序套用；**不改时长**。**第 11 批**：可与相邻段的重叠共存——段局部帧区间含头/尾重叠帧（`head`/`main`/`tail` 连续编号），重叠窗内 A 尾/B 头**先套各自段的 effects，再进转场合成**，同一效果跨主区间/重叠窗保持连续 `t/u` 进度；`effect` 块写法（`{"start_t":..,"effect":{"type":..,"params":..}}`）也支持。

#### 7.2 内建能力（全部逐帧 numpy uint8 RGB，输入/输出 `(H,W,3)` 同画布）

转场回调签名 `fn(out_frame, in_frame, u, ctx)`（A 滑出帧、B 滑入帧，u=(k+0.5)/N 取采样中心）；段内回调 `fn(frame, t, u, ctx)`。`ctx`：`width,height,fps,frame_index,frame_count,effect_frame_index,effect_frame_count,t,u,duration,params,plan_dir,effect_index,effect_type,segment_index`，转场另有 `after_segment/before_segment`。

- **`dissolve`**：叠化。参数：`easing`（linear/smoothstep/ease_in_out/ease_out/ease_in，默认 linear）。
- **`slide`**：整屏推移，`direction: left|right|up|down`；`shadow_px`（默认 96@720p，按画布高缩放）、`shadow_strength`（默认 .55）、`shadow_color`；阴影落在外滑的 A 侧、贴边界最强、远离边界衰减；`motion_blur: 0..16` 帧内沿运动方向均匀取邻近位置平均；`easing` 默认 ease_in_out。
- **`wipe`**：带羽化边界的划像，`direction` + `feather`（画布比例，默认 .04）+ `easing`。
- **`shrink_swap`**：两画面缩成圆角小卡并互换（对应「两画面一起缩小、互换、新画面放大」）：
  - 阶段1：A 从满屏缩到 `min_scale`(默认 .46)、移到左位，B 以同样大小在右位淡入；阶段2：两张小卡从左右位沿上下弧线（`arc` 默认 .125 画布高，A 上/B 下）互换到对侧；阶段3：B 从左位小卡放大到满屏 1.0，A 留在右位淡出。
  - 参数：`min_scale .1..1`、`slot_span 0..0.5`（默认 .235，左右中心各距画布中心比例）、`arc 0..0.5`、`radius`（圆角 px@720p，默认 28，随画布高与缩放）、`rim_color`（暖金 `#f2c87a`）、`rim_px`（默认 2@720p）、`rim_strength`（默认 .7）；`shadow_px/shadow_strength/shadow_blur/shadow_color`；`bg`（默认 `#14100c` 暖深背景）、`vignette`（0..1，默认 .75 暗角）；`easing`（各阶段相位缓动，默认 smoothstep）。全部用 PIL 圆角/模糊/缩放 + numpy 混合实现，无 OpenCV。
- **`mask_focus`**（段内）：通用蒙版聚焦（对应「门板镂空字透出 / 爱心蒙版 / 光晕」）：
  - `shape`: `circle | ellipse | rect | rounded_rect | heart | text | image`；默认 `width=0.5`（画布宽比例，`height` 可选画布高比例，默认按形状比例）、`center=[0.5,0.5]`（归一化）、`radius`（rounded_rect 圆角 px）。
  - `keyframes`: `[{t, width?, height?, center?, scale?}]`（t 相对效果起点秒，width/height 为画布比例 0.01..2，center 归一化，scale 乘基准 width）；无 keyframes 用静态 `width/height/center`。**第 12 批 `keyframe_mode`（别名 `keyframe_easing`；同时给同义值合并、冲突报错，可选 `per_segment` 默认/`global`/`continuous`，别名 `segment`→`per_segment`）**：`per_segment` 保持旧行为（每段单独 `easing`，默认 smoothstep）；`global` 把 `easing` 只在首尾关键帧整段应用一次再按归一化位置插值（中间关键帧不再速度归零；仅两关键帧时与旧行为一致）；`continuous` 逐通道单调三次 Hermite（PCHIP，Fritsch–Carlson）C1 连续速度，忽略 `easing`；`continuous` 下重复 `t` 后者覆盖、缺失 `height` 不补（只对有 height 的关键帧建通道，全程无 height 则 None）、区间外保持首/尾关键帧、插值按相邻节点夹取不超调（边界与细节见第 9 节）。
  - 强度/时间：`fade_in`/`fade_out`（秒，相对效果起止线性包络）；`strength`（0..1 总强度）；`invert`（反转聚焦区）；`pulse: {amount,hz,phase}`（尺寸呼吸缩放）。
  - 圈外处理：`outside_opacity`（默认 0.35；1=圈外保持原图，越小越暗，0=完全换成 `outside_color`）与 `outside_color`（默认 `#000000`，如 `#140c08` 深暖黑）；`outside_opacity=0.045` + 深暖黑可还原小样爱心效果。
  - 光晕/描边：`feather`（蒙版边缘羽化 px）；`halo_color/halo_blur/halo_strength`（圈外高斯扩散加色光晕）；`rim_color/rim_blur/rim_strength`（蒙版内缘描边高光）。模糊用 PIL GaussianBlur，加色/混合用 float32 numpy。
  - `shape=text`：`text`（支持 `\n`）、`font`（相对计划目录的字体路径或系统候选；默认候选 Windows msyh.ttc/simhei.ttf、macOS PingFang、Linux Noto，最终回退 Pillow 默认字体）、`font_size`（px，默认 140，按渲染时字号栅格化后缩放到 `width` 框）、`line_spacing`（字号比，默认 .08）。文字/图片蒙版自动按 `width` 等比缩放居中（`height` 给定时等比内接）。
  - `shape=image`：`image`（相对计划目录路径）；有透明通道用 alpha，否则用灰度亮度（白=聚焦）。
- **`custom`**（插件）：`{"type":"custom","params":{"module":"fx_plugin.py","callable":"apply", ...任意参数...}}`。`module` 为相对 `plan_path` 目录的 `.py`（先在计划目录找同名点分模块文件/包，再按已安装模块导入；相对路径但未知 plan_path 报错）；`callable` 默认 `apply`。转场用 `fn(out_frame, in_frame, u, ctx)`、段内用 `fn(frame, t, u, ctx)`，返回 numpy uint8 RGB 同尺寸帧；参数可从 `ctx["params"]` 读。**安全边界：插件会在渲染时执行本地 Python 代码，只应运行可信计划**。`dry-run`/`lint` 不执行逐帧回调（手写插件只做浅校验：模块可加载、callable 存在、字体/图片文件存在）；`module` 为 `cutlens.fxpresets`（含 `params.preset` 简写）时另按预设 schema 校验参数（见下条），手写 `.py` 插件不受影响；渲染时回调抛异常或返回非 uint8/错形状会转成含模块与 callable 名的中文 `PlanError`，清理半成品 part，不留残缺成片。
- **M81/M82 特效**：新增 `cutlens.fxkit`（18 工具 + `HELP`）与 `cutlens.fxpresets`（10 个段内预设 + `PRESETS`，含组合链 `chain`：`steps:[{preset,params?}]` 同一时间窗顺序叠加、禁嵌套）；段内 `custom` 可写 `preset` 简写（解析为 `cutlens.fxpresets`/预设名；不能同写 `module/callable`；仅段内）；预设参数（含显式 `module="cutlens.fxpresets"`）在 lint/preview/dry-run/render 按类型化 schema 校验（未知键列可用参数，类型/范围/枚举报中文错误；`chain` 递归校验子步骤并拒未知键；手写插件不变）；新增 `fx list|new`、`explain fxkit`（1194 字符；详见 commands.md）。

#### 7.3 编排、元数据与错误契约

- `_plan_film_jobs` 是 `render_plan` 与 `dry_run_plan` 唯一编排器：统一产出请求顺序（`seg/overlap/transition/black`）、`_build_parts` 帧数、各段源窗口（`head_frames/main/tail`、`src_start/src_end`）、重叠窗（`a_src_start/b_src_start`、成片 `start_frame/end_frame`）、effects 帧区间与成片起止。渲染、cuts、dry-run 消费同一份结果。
- **cuts.json（schema v3 只增不改）**：新增 `overlaps[]` 与 `effects[]`：
  - `overlaps[]`：`index, after_segment, before_segment, overlap, frames, duration, start_t, end_t, start_frame, end_frame, a_src_start, b_src_start, effect{type, params}`。
  - `effects[]`：`segment, index, effect{type, params}, start_t, end_t, frame_range[f0,f1], frames, out_start_t, out_end_t`（`start_t/end_t` 是段内相对秒；`frame_range` 相对该段局部帧 0 基、含头/尾重叠帧；`out_*` 是成片时间）。
  - `parts[].type` 新增 `"overlap"`；`parts/seams_out/seams_planned/cuts/cut_stats/frame_check` 均按真实 part 帧数计算（重叠/effects 段实测）；透明单段直出也输出空 `overlaps:[]/effects:[]`。`dry-run` 报告的 `parts/overlaps/effects/seams_*/cuts/cut_stats` 与实渲 cuts.json 逐项相等；`format_dry_run` 新增「重叠转场：N 处 · 共 F 帧…」与「段内特效：M 个 · 共 F 帧」摘要行。
- **错误（中文可行动，`PlanError` / lint R9）**：未知转场/效果类型、未知参数键、非有限/负值、缺 overlap/module/text/image、重叠≥段时长、重叠不足 1 帧、最后一段重叠、effects 越界/空帧区间、effects 与 matte 同段、matte 段参与重叠、透明导出带 effects/重叠、自定义模块/callable/字体/图片缺失、回调运行期异常/错类型/错形状。**第 11 批**：`effects` 可与相邻重叠共存、`--snap-beats/--snap-motion` 可与重叠/effects 同用（先吸附改段边界，再按吸附后时长校验重叠约束；吸附后若重叠≥主区间/不足 1 帧等报中文 `PlanError`/dry-run `errors[]`，不静默忽略）。`render` CLI 捕获后退出 1；dry-run 把编排类错误放进 `ok:false, errors[]`，规格解析级错误抛 `PlanError`（CLI 同样退出 1）。
- **音频/片尾**：effects 段原声复用旧切片规则（`asetpts`、接缝 50ms 短淡（若相邻重叠则交给交叉淡化）、末段 `fade_out` 音频淡出、`apad=whole_dur`），视频 `fade_out` 在帧管线中按帧时间线性乘暗；无音轨源用 `anullsrc` 静音轨，保证每 part 视频+音频布局一致可 `concat -c copy`。`_normalize_film_audio` 跳过跨重叠的响度包络，其余段照旧。

#### 7.4 实测与验证（第 10 批）

- **测试**：新增 `tests/test_effects.py`（38 项：规格校验、dissolve/slide 四向+阴影+运动模糊/wipe 四向/shrink_swap 三阶段圆角描边背景、mask_focus 心形压暗/光晕/描边/淡入淡出/关键帧移动/脉冲/反转、7 种蒙版形状（含文字与图片）、custom 插件加载/ctx/错类型错形状异常/缺模块缺 callable/相对路径限制）+ `tests/test_overlap_effects.py`（7 项端到端：三源 dissolve+slide 重叠 0.4s×2、effects 段 custom+mask_focus、带音频 fade_out、shrink_swap 重叠、自定义运行期错、全部校验错误、lint R9）；全量 **178 → 223 passed（98.64s）**，`ruff`/`ty` 全过。
- **小样端到端（320×180/160×90，真实 ffmpeg）**：三段各 1.0s、dissolve 0.4s + slide 0.4s 重叠 → parts 帧数 `15/10/5/10/15=55`，`expected_duration=duration=2.2s`（原 3.0s 净短 0.8s），cuts 与 dry-run 的 `parts/overlaps/seams_out/seams_planned/cuts/cut_stats` 逐项相等、`frame_check` 全部 `actual==planned`；抽帧像素验证叠化中点红蓝混合（R/B 均 60..200）、左滑中点左半蓝/右半绿、`shrink_swap` 中点两卡在左右且四角暖深背景；`effects` 段 25 帧：帧0..9 左上角插件标记色、帧10 起标记消失且圆形蒙版中心保留/圈外角落压到约 8%；无音轨源成片带静音 AAC；弯曲插件返回值/抛异常得到中文 `PlanError` 且不产出成片。
- **720p 基准**（合成 1920×1080@25fps 源 → cutlens 画布 1280×720；脚本/产物在 `%TEMP%`，未碰真实工作区）：
  - 重叠：三段各 1.2s、`shrink_swap` 0.6s + `slide`(direction=left, motion_blur=2) 0.4s → 计划 65 帧/2.6s；实测 ffprobe 65 帧、容器 2.623s（AAC 尾垫约 23ms，与旧成片同口径）、frame_mismatch=0、cuts 的 parts/overlaps/cuts 与 dry-run 逐项相等；渲染 4.07s（含 4 个 part 的 x264/AAC 编码、15 帧 shrink_swap PIL 合成、10 帧滑屏运动模糊、concat、音频均衡），dry-run 0.012s。抽帧目检：两张圆角小卡+暖金边+暖深暗背景；滑屏中点左侧蓝场滑出带接缝阴影、右侧绿场滑入带运动模糊过渡，正常。
  - 段内：红场 1.0s + 心形 `mask_focus`（keyframes 0.28→0.62 宽、fade_in/out .1s、outside_opacity .045/`#140c08`、halo_blur 18、rim_blur 3）→ 25 帧；实测 25 帧、容器 1.023s、frame_mismatch=0、cuts 的 effects 与 dry-run 逐项相等；渲染 5.52s（720p 光晕/描边逐帧高斯模糊是主要耗时）、dry-run 0.004s。抽帧目检：红心+暖金光晕+深暖背景正常（单色素材无纹理，实际素材会保留心形内画面细节）。
- **已知边界/未做**：重叠/effects 仍不与 `matte` 同段/参与重叠（同段 effects×matte、matte 段参与任何重叠都明确 `PlanError`/R9 error）；透明通道导出仍不支持重叠/effects；透明单段直出仍走旧路径（cuts 增空 `overlaps/effects`）。**第 11 批已补齐**（见第 8 节）：effects×相邻重叠、`--snap-beats/--snap-motion`×重叠/effects 已放开；`review` 无 cuts.json 时按 render 同源规则推导 parts/overlaps/effects；`flow-check` 跳过跨 overlap 的 A1 比较并夹取样窗；`qc --expected-edl` 兼容 render cuts.json。仍无：自定义插件沙箱/超时/资源隔离（本地可信脚本）、GPU 加速（预置滤镜库见 M81/M82 `fxpresets`）；第 15 批已补独立特效预览命令 `preview`（见第 12.1 节）；`flow-check` 无 cuts.json 时仍退回旧接缝逻辑。

### 8) 第 11 批（M1–M4）：特效×重叠×吸附通用化 / review·flowcheck·qc 重叠感知 / `--fields` / `plan diff` 快照

#### 8.1 M1：段内 effects 与相邻重叠共存、吸附与重叠/effects 通用化

- **重叠共存**：段内 `effects` 不再与相邻重叠互斥：重叠窗内先在 A 尾帧/B 头帧上各套本段 `effects`（按段局部帧号相对本段源入点，`head+main+tail` 连续），再进转场 `fn(out_frame,in_frame,u,ctx)`；同一效果跨主区间/重叠窗保持连续 `t/u` 进度；`effects[].frame_range` 为段局部帧（含头/尾重叠帧）0 基，`out_start_t/out_end_t` 为成片秒；`cut_stats`/`frame_check` 仍按真实 part 帧数实测。旧计划逐项行为与 `dry-run == cuts.json` 不变。
- **吸附同用**：`--snap-beats`（配乐/源节拍）与 `--snap-motion`（静止点）可与重叠转场和段内 `effects` 同时使用：先按旧逻辑吸附改段边界（含首尾联动/越界放弃），再用吸附后时长做 `_plan_film_jobs` 的段长/重叠/effects 校验与 parts 分配。吸附后若重叠约束不合法（重叠 ≥ 段时长、主区间/重叠不足 1 帧等）报中文 `PlanError`（dry-run 放进 `ok:false, errors[]`，不静默）；`snaps` 进 dry-run/cuts 且与实渲逐项相等。
- **保留限制**：同段 `effects` 与 `matte` 互斥；`matte` 段不参与相邻重叠；透明通道单段直出仍不支持重叠/effects/转场/fade_out/black_tail/BGM（中文 `PlanError`/lint R9）。

#### 8.2 M2：review / flow-check / qc 重叠与 EDL 感知

- **review 无 cuts.json 时同源推导**：`build_review` 缺 cuts.json/parts 时优先复用 render 的 `_plan_film_jobs`（同 fps/帧补偿/帧数分配规则）推导 `seg/overlap/transition/black` parts（含 overlap 顺序、旧字符串转场素材、黑尾；effects 不改时长），并补出 `cuts.overlaps/effects`、时间线行 `src_main_start_t/src_main_end_t` 与段内 effects；只有 plan/索引不可用才降级到简化手动估算（近似）。review 输出新增顶层 `overlaps/effects`，flow findings 的 jump/splice 能按 `cuts[].segment/actual_t` 关联段号。
- **flow-check 重叠感知**：有 `<out>.cuts.json` 的 `parts` 时，跨 `overlap` 接缝（下一段带 `after_overlap`）跳过 A1 响度跳变比较（交叉淡化不是硬切跳变）；有 overlap part 时两侧取样窗夹在各自段主区间内，避免窗尾扫进交叉淡化；节奏规则按主段成片 span 时长判拖沓/过碎。无 cuts.json 时退回旧接缝逻辑。
- **qc `--expected-edl` 兼容 render cuts.json**：支持：① 数字数组=硬切秒列表；② `{duration?,cuts?}`（cuts 可为数字或含 `actual_t` 的对象）；③ render 生成的完整 `<out>.cuts.json`（`duration` 作期望时长、`cuts[].actual_t` 作期望剪点；对象有 `parts` 时自动识别 `overlap`/`transition`/`black` 与片尾 `fade_out` 非硬切窗口，按 `after_type` 与 `parts` 邻接跳过非硬切边界，非硬切窗口内/边界上的尖峰不参与期望剪点核对）。**第 12 批**：`fade_out` 窗口左边界严格开区间且不向左扩 pad（末段较短时也不吞末段起点真实硬切）；新增纯开关 `--only-hard-cuts`（`cuts.spikes/detected` 只保留真实硬切并额外排除黑场边界，`ignored/ignored_spikes/skipped` 与 `check.detected` 可追溯）；显式 `--expect-duration/--expect-cuts` 仍覆盖对应字段。边界：对象缺 `actual_t` 报 `QC_EDL_INVALID` 退出 1；不传 `parts` 时对象数组全部按 `actual_t` 计入、不做 overlap 邻接跳过、无窗口可忽略。

#### 8.3 M3：`--fields` 字段投影 + `search`/`asset` `--json`

- 所有带 `--json` 的命令新增 `--fields TEXT`：逗号分隔字段名+点路径（如 `video_id,segments.start_t,segments.end_t`；对 list 逐元素投影；嵌套路径合并到同一父对象）；始终保留 payload 中存在的 `schema_version`/`ok`，输出字段按元字段在前、其后按 `--fields` 顺序。
- 无 `--fields` 输出逐字节不变；非 `--json` 忽略 `--fields`；语法错误/空字段/字段不存在（含 list 内具体元素定位、取子字段但当前值是标量）输出单行 `{schema_version,ok:false,error:{code:"FIELDS_INVALID",message,hint}}` 并退出 **2**（错误响应体本身不投影）。
- 新增 `--json`：`search VIDEO [QUERY] [--image P] [--top-k N] --json` → `{schema_version,ok,video_id,count,hits[{score,t,frame_id,idx,path}]}`（失败 `SEARCH_FAILED`）；`asset list [--kind K] --json` → `{schema_version,ok,count,assets[]}`；`asset search [QUERY] [--image P] [--kind K] [--top-k N] [--embedder E] --json` → `{schema_version,ok,count,hits[{score,asset}]}`（失败 `ASSET_SEARCH_FAILED`）。
- 常用示例见「给 AI Agent 的约定」与 `skills/cutlens/references/commands.md`：`shots … --summary --json --fields video_id,shots.index,shots.start_t,shots.end_t`、`render … --dry-run --json --fields expected_duration,segments.start_t,segments.end_t`、`plan diff plan.json --json --fields summary,counts.modified,unchanged_indexes,modified.changes.field`。

#### 8.4 M4：plan 快照与 `plan diff` 增量

- 新子命令：`plan snapshot PLAN.json [-w ws] [--json]`（手动留快照，`source:"manual"`）；`plan diff PLAN.json [--against last|快照id/唯一前缀] [-w ws] [--json] [--summary]`（默认 `last`，只输出 delta）；`plan snapshots [-w ws] [--json]`（列出全部快照，标 latest）。
- 存储：`<ws>/plans/latest.json` 指针 + `<ws>/plans/snapshots/<sha256>.json` 内容寻址不可变快照（含规范化 plan/created_at/source/source_plan/segment_count）。快照 id=规范化语义 plan 的 sha256（完整 64 位，`rev` 取前 12 位）；同内容重复保存幂等（`created:false`、不重写快照、仍更新 latest）；损坏/被篡改的快照文件在重存同位内容时自愈重写（`created:true`）；`plan snapshots` 跳过坏快照文件。写盘失败：手动 `plan snapshot` 报 `SNAPSHOT_WRITE_FAILED` 退出 1；render 自动留痕失败仅在 stderr 警告「plan 快照未写入…不影响成片」且不出 `plan_snapshot`。
- **自动留痕**：`render PLAN --dry-run` 在 `report.ok` 成功时、`render PLAN` 在成片成功后自动保存快照（`source:"render --dry-run"` / `"render"`，进 `--json` 的 `plan_snapshot{snapshot,rev,created,segment_count}`，文本打印「plan 快照：rev（N 段；改完用 cutlens plan diff <plan> --against last）」）；预检失败/渲染失败/未产出不写。`auto` 不自动留快照（需要时 `plan snapshot` 或 `render --dry-run`）。`plan diff` 只读对比、不新增快照。
- **语义指纹**：只按语义字段规范化——段 `video/start_t/end_t/reason/transition_after/effects/matte`；全局 `video/intent/style/fade_out/black_tail/subtitles`（`subtitle` 别名、`black_tail` 默认 `fade_out>0?0.5:0`）；忽略 JSON 空白、键序、未知字段与非语义字段；数值按 6 位小数归一；段指纹不含下标（插/删段不会把后面未改段误报为修改）。
- **输出**：`--json` 含 `against{snapshot,rev,created_at,source,source_plan}/new{fingerprint,rev,segment_count,plan}/changed/summary/counts{old_segments,segments,added,removed,modified,unchanged,global}/unchanged_count/unchanged_indexes/added[]/removed[]/modified[]/global[]/film{old_duration,new_duration,delta,affected_range}`；`modified[]` 给 `index/old_index/rev/old_rev/changes[{field,old,new}]/duration{old,new,delta}/film{old_start,old_end,new_start,new_end}`；`added/removed` 给 `index|old_index,rev,video,start_t,end_t,duration,film_start,film_end,reason`；`global[]` 给 `{field,old,new}`。文本首行摘要如「3 段：1 段修改、2 段未变（可跳过重读）」+ `~ 段 2 rev … · 变更：end_t 4→5`、`+/- 段`、全局行、`成片 …s→…s · 受影响成片时间 …~…s`、`未变段（可跳过重读）：1,3`；`--summary` 只输出这一行摘要。
- **读取纪律（硬规矩）**：改完 plan 先 `plan diff`；diff 未提及的段（`unchanged_indexes`）一律视为未变，**禁止**重读其 `shots`/`notes`/故事板/单帧；只读 delta 提到的段与 `film.affected_range`。
- **边界**：快照只比较上述语义字段，其它字段改动不算变更；`film` 时间线是计划级估算（按请求秒、overlap 扣减、旧字符串转场约 `min(1,max(0.2,dur))`、black_tail；不含帧格取整/吸附/实际编码），实际以 `render --dry-run`/`<out>.cuts.json` 为准；`--against` 支持 `last`/`latest`、完整 id 或唯一前缀，缺快照 `SNAPSHOT_MISSING`、找不到 `SNAPSHOT_NOT_FOUND`、前缀歧义 `SNAPSHOT_AMBIGUOUS`、坏快照/指针 `SNAPSHOT_INVALID`、坏 plan `PLAN_INVALID`/`PLAN_NOT_FOUND`，均结构化 `--json` 错误退出 1。

#### 8.5 验证与边界（第 11 批）

- 测试：新增 `tests/test_field_trim.py`、`tests/test_fx_overlap_generalization.py`、`tests/test_overlap_qc.py`、`tests/test_plan_diff.py` 及 `test_qc.py`/`test_ux_review.py`/`test_overlap_effects.py` 增补；全量 **282 collected / 281 passed**（1 项 `tests/test_entrypoint.py::test_module_entry_help_and_version` 为 Windows GBK 环境性失败，与本次无关；`PYTHONUTF8=1` 下全过），`ruff`/`ty` 全过（代码改动已合并 main `1e9289a`；本轮仅文档同步，未改 src/tests）。
- 已知边界：`matte` 仍不与重叠/effects 同用（同段互斥、matte 段不参与重叠、透明导出不支持重叠/effects）；自定义插件无沙箱/超时/资源隔离（只运行可信计划）；无 GPU 加速；独立特效预览由第 15 批 `preview` 提供；`auto` 不自动留 plan 快照；`plan diff` 的 film 时间线是计划级估算；`qc --expected-edl` 对象缺 `actual_t` 报 `QC_EDL_INVALID`、无 `parts` 时不做 overlap 邻接跳过；`flow-check` 无 cuts.json 退回旧接缝逻辑；review 同源推导依赖 plan/索引可用，否则降级近似估算；`--fields` 只对 `--json` 生效、错误响应体不投影、字段不存在直接报错不静默省略。

### 9) 第 12 批（M6–M10）：mask 缓动 / QC 非硬切窗口 / lint long_take / BGM auto·duck / 本地 ASR 与读图计量

#### 9.1 M6：`mask_focus` 关键帧缓动 `keyframe_mode`

- `params.keyframe_mode`（同义别名 `keyframe_easing`；两个都写且规范化后值不同报冲突 `EffectError`，相同则合并；别名 `segment`→`per_segment`）。可选 `per_segment`（默认，旧行为）/ `global` / `continuous`；无 `keyframes` 时也接受该字段但只校验取值；非法值报明确错误（lint R9 / dry-run）。
- `per_segment`：保持旧版逐段 `easing`（默认 smoothstep）、区间外保持首/尾值；旧计划参数逐项不变（无 `keyframe_mode` 键）；重复 `t` 旧语义保留。
- `global`：把 `easing` 在首尾关键帧整个时间跨度上只应用一次，再按归一化关键帧位置分段线性插值——中间关键帧不再把速度归零；仅两个关键帧时与旧 `per_segment` 逐值一致；首尾外夹到首/尾关键帧。
- `continuous`：对 width/center x/center y/height 逐通道做单调三次 Hermite（PCHIP，Fritsch–Carlson 节点斜率），跨关键帧速度 C1 连续，忽略 `easing`；重复 `t` 按原顺序保留后出现的关键帧（覆盖前者）；缺失 `height` 的关键帧不补值——只有至少一个有 height 时才建 height 通道，全程无 height 返回 None；`t` 在关键帧区间外保持首/尾关键帧（夹取）；单关键帧恒定；全部 `t` 相同合并为最后一个；插值结果按相邻节点值夹取不超调。
- 实现：`effects.py` 的 `_mask_keyframe_params` / `_mask_params_global` / `_mask_params_continuous` / PCHIP；hook 端与参数函数逐像素一致。验证：新增 `tests/test_mask_easing.py` 24 项（16 个测试函数 + 参数化 6+4 用例），全量收集 **343**；代码合并 main `e1e322c`（`1056bcf`）。

#### 9.2 M7：`qc --expected-edl` 非硬切窗口与 `--only-hard-cuts`

- **自动识别窗口**：EDL 含 `parts` 时按 part 类型（非 `seg`/`segment` 即 `overlap`/`transition`/`black` 等）累加成片时间窗（时长取 `actual_dur`/`dur`/`duration` 或 `frames/fps`）；若 EDL 带 `plan.fade_out>0`，按末段尾部 `min(fade_out, 末段时长)` 追加 `fade_out` 窗口；窗口匹配 pad=`max(0.06, 2/fps)`。
- **仅真实硬切作期望剪点**：`cuts[]` 对象边界若 `after_type` 为非硬切或 `parts[after_part]`/`parts[after_part+1]` 非硬切则跳过；落在非硬切窗口内/边界的检测尖峰不作为期望剪点检测依据（`check` 始终用有效硬切尖峰）。
- **`fade_out` 左开**：末段从真实硬切进入淡出时，`fade_out` 窗口左边界严格开区间（`start+1e-9 < t`）且不向左扩 pad，避免短末段（时长 ≤ fade_out）把进入末段的真实硬切当淡出尖峰过滤。
- **`--only-hard-cuts` 纯开关**（带值报用法错）：`cuts.spikes`/`cuts.detected` 只保留真实硬切，并额外排除黑场边界尖峰（`black_boundary`）；不带该开关时 `spikes/detected` 仍为区间内全部尖峰（旧输出相容），但 `check` 仍使用有效尖峰，被忽略项进 `ignored`/`ignored_spikes[{t,diff,reason}]`。
- **新字段**：`cuts.detected`（报告的尖峰数）、`cuts.spikes`、`cuts.ignored`（被忽略数：不带开关时仅非硬切窗口尖峰，带 `--only-hard-cuts` 时另含黑场边界）、`cuts.ignored_spikes`、`cuts.skipped`（`--range` 区间外尖峰 + 被过滤未报告尖峰数）、`cuts.check.detected`（有效硬切尖峰数）；`check` 的 `expected/matched/missing/extra` 照旧。无 EDL 或 EDL 无 `parts` 时窗口为空、不做忽略/跳过（仅 `--range` 会造成 `skipped`）；旧数字数组/对象格式兼容，对象缺 `actual_t` 报 `QC_EDL_INVALID`。验证：`tests/test_qc_overlap_fix.py` 9 项 + `test_qc.py` 增补；代码合并 main `4d74e1b`（`07aec2f`+`df6d9bd`）。

#### 9.3 M8：`lint` 新增 `long_take` 风格（别名 `story`）

- 计划顶层 `"style":"long_take"` 或 CLI `--style long_take`（大小写/连字符归一）用于**叙事长镜头档**：保留长镜头/少量精剪叙事片；别名 `story` 归一为 `long_take`（输出 `style` 始终为 `long_take`）。
- 只抑制节奏建议 **R1/R2/R3**，被抑制条目保留在 `suppressed`/`suppressed_rules` 可追溯（`--summary --json` 可见计数）；**R4–R9 结构/正确性校验全部保留**（转场/渐隐黑/reason/matte/字幕/effects 规格照报 error）。`--strict` 不把被抑制建议算失败。
- 与 `full_clip` 区别：`full_clip` 语义是「整段保留原片」（不按快剪节奏罚），`long_take` 语义是「叙事长镜头档」（长镜头+少量精剪）；两者都只抑制 R1/R2/R3、都保留 R4–R9，输出 `style` 名不同，按片型选择。未知 style 错误会列出 `long_take` 与别名 `story`。
- 验证：`tests/test_lint_style.py` 增补 + `tests/test_lint.py`；代码合并 main `672aa63`（`d67fccf`）。

#### 9.4 M9：BGM `--music-volume auto` 与 `--music-duck`

- **`--music-volume auto`**：用 ffmpeg `ebur128` 实测 LUFS（`parse_music_volume` 接受 `auto` 或非负数字，非法 `MUSIC_VOLUME_INVALID` 退出 2）：叠加模式 BGM 增益对齐到「原声综合响度 − 8 LU」；`--music-replace` 对齐绝对目标 `-16 LUFS`；原声无音轨/静音时回退按 `-16 LUFS` 对齐 BGM 并在 `auto_fallback` 记录；BGM 无音轨/不可测按 0 dB 并记录；增益夹在 -60..+40 dB。默认仍是 `0.5`（旧行为不变）。
- **`--music-duck/--no-music-duck` + `--music-duck-db`**：原声作侧链 `sidechaincompress`（ratio 4、attack 20ms、release 250ms、knee 2.5、阈值由原声 LUFS 与 duck 深度推出）动态压低 BGM（原声响时降、安静处回升，默认压 8 dB）；`--music-duck-db` 范围 `0..30`（默认 8，0=不压低；非法 `MUSIC_DUCK_DB_INVALID` 退出 2）。默认策略：`--music-volume auto` 默认开 duck，显式数值音量默认关（0.5 旧行为完全不变）；`--music-duck/--no-music-duck` 可显式覆盖。`--music-replace`、原声无音轨、原声静音/不可测、duck_db=0 时自动跳过并写 `duck_skipped_reason`（`music-replace`/`original_no_audio`/`original_silent`/`duck_db_zero`/`music_no_audio`）。
- **字段**：`cuts.json.music` 与 `render --json` 的 `music` 增 `volume_mode/volume/computed_gain_db/original_lufs/music_lufs/auto_fallback/duck_requested/duck/duck_db/duck_threshold_db/duck_skipped_reason`；`render --json` 顶层也放 `music/volume_mode/computed_gain_db/original_lufs/music_lufs`；文本摘要显示 `音量 auto→…dB` 与 `duck …dB`/跳过原因；事件 `render.music` detail 同步。
- **`--dry-run` 估算**：`dry_run_plan` 复用同一决策函数——按计划段从源文件拼接实测原声 LUFS（无法完整解析/未入索引时跳过并标注）+ 实测 BGM LUFS，结果写 `music_audio` 及顶层 `volume_mode/computed_gain_db/original_lufs/music_lufs/music_duck/music_duck_db/music_duck_requested/music_duck_skipped_reason`，文本多「配乐处理：…」行，并提示 dry-run 为按源段预估值、成片以 render 实测为准；不写出片/片段/cuts.json。验证：`tests/test_music_auto.py` 9 项；代码合并 main `de390f3`（`2cdf193`）。
- **素材来源**：本仓库不内置任何音频文件；可商用/CC0 配乐与音效来源见 `skills/cutlens/references/cc0-music.md`（下载时自行核对许可）。

#### 9.5 M10：本地 ASR `cutlens transcribe` 与读图计量提示

- **新增 `cutlens transcribe VIDEO [--model NAME_OR_PATH] [--language L] [--start S] [--end E] [--allow-download] [--json] [--fields F] [-w ws]`**：本地 faster-whisper 回退（默认模型 `small`）。**默认严格离线**：先探测 `faster_whisper` 与本地模型（显式 `--model` 路径、`CUTLENS_ASR_MODEL_DIR`、`CUTLENS_MODEL_DIR/asr`、`~/.cache/cutlens/models/asr`、HF 缓存 `HUGGINGFACE_HUB_CACHE`/`HF_HOME/hub`/`XDG_CACHE_HOME/huggingface/hub`/`~/.cache/huggingface/hub`），`WhisperModel(..., local_files_only=True)`；缺模块或本地模型返回 `ASR_UNAVAILABLE`（退出 1，提示跳过语音转写、`notes.audio` 留空即可、不阻塞剪辑；只有显式 `--allow-download` 才允许联网下载）。其他错误码：`ASR_VIDEO_NOT_FOUND/ASR_VIDEO_FAILED/ASR_NO_AUDIO/ASR_ARGS/ASR_FAILED`，`--json` 结构化单行错误、不打印 traceback。
- 输出：`--json` `{schema_version:1,ok:true,video_id,video,cues[{start_t,end_t,text}],text,meta{backend,model,model_requested,model_source,local_files_only,allow_download,language,language_requested,language_probability,range_start_t,range_end_t,video_duration_sec,audio_seconds,chunks,segments,device,compute_type}}`；`cues` 时间是**源视频秒**（长区间按 ≤88s 分块取 16k wav 后加回源偏移，空文本跳过）；文本输出逐段 `[起~止] 文本` 并提示用 `notes import` 写 `audio`。
- **读图计量未记录明确化**：`read-log`/`scorecard`/`bill` 共用 `reads.read_meter`——未记录 `read.image` 时 `reads.measured=false`、`status="未记录 read.image"`、`note` 明确「0 不代表真没读图」并给可直接照抄的 `read_log_command`；记录后统计 `recorded/images_read/sheet_reads/frame_reads/other_reads/distinct_images/available_sheets/available_single_frames`（自报账、非平台实测）。`bill --json` 顶层含 `reads` 与 `hints`（`scorecard` 的 `reads` 同构，`hints` 同步）；文本读图行提示 `read-log …`。验证：`tests/test_asr.py` 6 项、`tests/test_readlog_hints.py` 4 项；代码合并 main `1be4b24`（`5ffb0b6`）。
- **SKILL 流程**：ASR 不可用时不阻塞——继续画面（`shots --summary`/故事板）+ 场记，`audio` 可留空；不要因 `ASR_UNAVAILABLE` 卡住出片或反复重试下载。

#### 9.6 第 12 批验证与边界（如实）

- 测试收集：`PYTHONUTF8=1 PYTHONPATH=src python -m pytest --collect-only -q` → **343 tests collected**（batch 11 为 282，新增/增补 61 项：`test_mask_easing` 24（16 个测试函数 + 参数化 6+4）、`test_qc_overlap_fix` 9、`test_music_auto` 9、`test_asr` 6、`test_readlog_hints` 4、`test_lint_style` +5、`test_lint` +2、`test_qc` +2，合计 61）。本轮纯文档同步未跑全量长测；定向测试为 6 个相关测试文件（`test_mask_easing`/`test_qc_overlap_fix`/`test_music_auto`/`test_asr`/`test_readlog_hints`/`test_lint_style`，含 `test_lint_style` 既有 7 项）共 64 项通过，`ruff check src tests` 与 `ty check --python .venv/Scripts/python.exe` 全过。
- 沿用边界：ASR 真实 faster-whisper 环境未安装、真实模型未实测（单测用假后端，缺模块/缺本地模型分支均验证）；duck 用原声侧链 sidechaincompress（非离线整段预计算）；仓库不内置音频文件，仅提供 CC0 来源清单；`--dry-run` 配乐 auto/duck 是源段估算，以 render 实测为准；`long_take`/`story` 仅抑制 R1/R2/R3，不豁免 R4–R9；`qc --expected-edl` 的窗口/黑场边界排除依赖 EDL `parts`（无 `parts` 不做窗口过滤）；`--only-hard-cuts` 是纯开关不接受值；`transcribe` 需外部安装 faster-whisper 与本地模型，默认不联网。

### 10) 第 12 批文档同步补充（2026-12-26）

- 本轮仅同步文档/技能参考（未改 src/tests），新参考 `skills/cutlens/references/cc0-music.md` 列可商用/CC0 配乐与音效来源、许可核对提醒、下载后 `asset import -k music` 或 `--music` 路径 + `music inspect` 用法；README 已引用。
- 旧说法核对：`asr_transcribe` 不再是唯一方案（本地 `cutlens transcribe` 为离线回退，ASR 不可用可跳过、`audio` 留空）；`--dry-run` 不写出片/片段/cuts.json，但成功后在工作区留 plan 快照；`long_take` 下 R2/R3 不再报（进 `suppressed`），R4–R9 仍校验；`mask_focus` 默认仍是逐段 easing，新缓动需显式 `keyframe_mode`/`keyframe_easing`。

### 11) 第 13 批（M12→M16 repeats + M13 outputbudget）：全量逐帧重复扫描 / 全局输出预算、落盘回执与 result 读取

#### 11.1 M12→M16：`cutlens repeats` 本地全量逐帧帧对帧重复扫描（0 token；无固定 window 门槛）

命令：`repeats [VIDEO] [-w ws] [--plan PLAN] [--min-frames N] [--window N] [--frame-threshold F] [--threshold F] [--min-gap S] [--max-candidates N] [--sheet] [--json] [--fields F] [--quiet]`（VIDEO 与 `--plan` 二选一；视频须已 `analyze`/`prep` 入库）。

- **算法语义（无固定 10 帧窗口，不要误读成块均值）**：向量 L2 归一化后**全量逐帧帧对帧**算余弦对比全片——第 1 帧对每个合法后续帧、第 2 帧对每个合法后续帧……直到最后一帧；**不抽样、不设固定滑窗/窗口长度门槛、不把若干帧聚合成块向量、也不先算块均值**。按 lag×位置分块做矩阵乘（`LAG_BLOCK=128`/`POS_BLOCK=128`）只为向量化/省内存（不构造 N×N 全矩阵，内存 O(N·D)+小块）；**对齐允许任意帧偏移**，重复起点不必落在窗口边界上。
- **连续命中段（run）与默认排除单帧**：逐帧余弦 ≥ `--frame-threshold`（默认 0.95）记为命中，连续命中帧汇总成**任意长度**的 run；低于 `--frame-threshold` 的帧即断裂，断裂不合并、不桥接。`--min-frames`（默认 **2**，须 ≥1 整数）只定义「连续命中至少几帧才算一段」：默认排除单帧巧合（单帧/转场/黑屏不单独报）；设 `--min-frames 1` 可查看含单帧的全部命中段。`--window` 仅为**已弃用兼容别名**（等价 `--min-frames`，默认同为 2；两者同时给报 `REPEATS_ARGS`，不再默认/强制 10 帧）。
- **准入与 min_gap**：run 帧数 ≥ `--min-frames` 且 run 均值（`mean_similarity`/`confidence`）≥ `--threshold`（默认 0.985）且 `lag_s` ≥ `--min-gap`（默认 1.0 秒）才列为候选；非均匀时间轴（`--plan` 混合不同 fps/时间缺口/重复时间戳）逐帧对按 `t[s+lag] − t[s] ≥ --min-gap` 精确过滤，不合法帧同样断开 run（不按中位帧间隔误剪合法短 lag）；均匀时间轴可用中位间隔对 min_gap 做 lag 下垫剪枝。
- **计算评分与排序/去重/截断**：对每个 `frames ≥ min_frames` 的 run（计入 `runs_considered`）汇总 `frames/hit_frames/hit_ratio/all_hit/mean_similarity/min_similarity/coverage/static/起止时间/起止帧/lag_frames/lag_s`，并计算 `evidence_score = Σ max(0, (frame_similarity − frame_threshold) / (1 − frame_threshold))`（对该 run 每一帧累加；`frame_threshold=1` 时退化为计数 `sim≥1` 的帧）。run 内每帧均已 ≥ `frame_threshold`，故 `hit_frames=frames`、`hit_ratio=1.0`、`all_hit=true`；`coverage` 另按逐帧 ≥ `--threshold` 的比例计算（可 <1）。候选按 `evidence_score`、`frames`、`confidence`（均值）降序（并列取更小 lag/更早起点），跨 lag 按左右区间均重叠 ≥50% 聚类去重（`clusters_merged`），`--max-candidates`（默认 10）截断并记 `truncated`（原始候选保留上限 20000 防极端素材）。
- **候选字段（单视频 vs `--plan` 不同，`--fields` 须按模式选字段）**：
  - 单视频候选：`index, left_idx, right_idx, left_start_t, left_end_t, right_start_t, right_end_t, lag_frames, lag_s, frames, hit_frames, hit_ratio, all_hit, min_similarity, mean_similarity, coverage, confidence, evidence_score, exact, kind(exact|near), static, needs_llm_review`。
  - `--plan` 候选：`index, out_start_t, out_end_t, segment, video_id, src_start_t, src_end_t, left, right, lag_frames, lag_s, frames, hit_frames, hit_ratio, all_hit, min_similarity, mean_similarity, coverage, confidence, evidence_score, exact, kind(exact|near), static, needs_llm_review`（`left/right` 各是 `{out_start_t, out_end_t, segment, video_id, src_start_t, src_end_t, crosses_segments}`；**不含** `left_idx/right_idx/left_start_t/left_end_t/right_start_t/right_end_t`）。
  - `lag_frames`=两段帧偏移（lag）；`lag_s`=两段起点秒间隔；`exact` 表示 `min_similarity` ≥ 0.999（`kind=exact`，否则 `near`）；`static` 表示段内平均动量（左右两侧逐帧相邻余弦差的平均，取较大侧）≤ `static_motion_threshold`（默认 0.015，口播/静景避免误当确定重复）；`confidence`=`mean_similarity`；`needs_llm_review` 恒为 true。`left_block/right_block` 已移除。
- **stats**：`frames, lags, comparisons, runs_total, runs_considered, candidates, clusters_merged, truncated, min_frames, elapsed_s`（`runs_total`=连续命中段总数含短于 `min_frames` 的；`runs_considered`=`frames ≥ min_frames` 进入均值/评分判定的段数；`lags`=参与对比的 lag 数（均匀时间轴 min_gap 剪枝后可能小于 `frames-1`）；`comparisons`=参与对比的帧对数）。旧 stats 字段 `windows/window_pairs/blocks_scanned/blocks_flagged/runs_raw` 与候选字段 `left_block/right_block` 已移除。
- **`--plan` 模式**：按计划段顺序把各段 `[start_t, end_t)` 的已索引帧拼成成片帧流（成片时间 = 段前累计时长 + (源时间 − 段起点)）跑同一检测，能发现跨段重复（候选字段如上「`--plan` 候选」所列，成片坐标 `out_start_t/out_end_t`、段号 `segment`、源时间 `src_start_t/src_end_t`、`left/right` 含 `crosses_segments`；不输出单视频的 `left_idx/right_idx/left_start_t/left_end_t/right_start_t/right_end_t`）；顶层含 `mode:"plan", plan, segment_count`。另做**同源区间重用**检查 `source_overlaps[]`（同一 video 的段间源区间重叠/相同，**短于 `min_frames` 也能发现**）：`segment_a, segment_b, video_id, a_start_t, a_end_t, b_start_t, b_end_t, overlap_start_t, overlap_end_t, overlap_s, ratio, identical, kind(identical|overlap)`。
- **`--sheet` 联系表**：为候选生成紧凑联系表，最多画 **5 个候选**、每候选最多 3 对左右帧并排（不足补首尾/均布采样）；视频模式写 `<ws>/sheets/repeats_<tag>.jpg`，计划模式写 `<ws>/sheets/repeats_plan_<tag>.jpg`（`sheet_path` 返回绝对路径）；**无候选不写图**（`sheet_path:null`），缺图/坏图用占位格继续。只在需要看图确认时用；候选文本/JSON 已够判断时不用。`--sheet` 是不带值开关，直接写 `--sheet`（写成 `--sheet true` 会把 `true` 当 VIDEO）。
- **错误码**：`REPEATS_ARGS`（退出 2：VIDEO 与 `--plan` 同时给/都没给、`--min-frames` 与 `--window` 同时给、`--min-frames`/`--window` <1、阈值不在 (0,1]、负 `min_gap`、`max_candidates<1` 等）、`REPEATS_NOT_INDEXED`（退出 1：视频未入库/缺向量，hint 先 `analyze`/`prep`）、`REPEATS_PLAN`（退出 1：计划文件缺失/无效/时间轴内无已索引帧）、`REPEATS_FAILED`（退出 1 兜底）；`--json` 结构化错误；`--fields` 只对 `--json` 生效（非法 `FIELDS_INVALID` 退出 2）。
- **边界/声明**：本地预筛 0 模型调用；**不自动删任何片段**；候选只表示「画面向量相似」，**不是语义判定**，是给大模型/人最终判断的提示（`needs_llm_review:true`），是否故意重复、该不该删必须交大模型/人看候选或联系表判断；只覆盖已抽帧索引的帧（默认单帧重合/转场/黑屏不报，需 `--min-frames 1` 才列出单帧命中段；短同源复用靠 `source_overlaps`）；`static` 是启发式标记。
- **测试与合并**：`tests/test_repeats.py` **33 项**（含 2~3 帧/30 帧连续命中默认可报、12+12 与 9+9 断裂不桥接、9 高 + 1 低帧断裂、单帧默认排除但 `--min-frames 1` 可报、`--window` 为兼容别名（`--window 1`≡`--min-frames 1`、两者同给 `REPEATS_ARGS`）、偏移重复、0.99 噪声与 `evidence_score` 计算、evidence 排序/截断/聚类去重、非均匀时间轴逐帧对 min_gap 过滤、乱序/倒放只记 `runs_total` 不列候选、CLI JSON/文本/help·hint 语义/错误/--fields、`--plan` 跨段/nonuniform/时间缺口与 `source_overlaps`、sheet 无候选不写/空条目等）。代码合并 main `3338049`（M15 `ba48df0`：严格连续全命中段、断裂不桥接）与 `6db4e34`（M16 `c3abf74`：移除固定 10 帧窗口，任意长度连续 run + evidence_score 排序/去重/截断）；此时全量收集 **400** 项（M12 时点 `test_repeats` 25 / 全量 392）。

#### 11.2 M13：全局输出预算 / 落盘回执 / `cutlens result show|list`

- **预算开关**：默认 **6000 字符**（stdout 字符数）；`CUTLENS_OUTPUT_BUDGET` 覆盖（非整数/负数回退默认；`0` 关闭预算）；任意命令任意位置支持 `--max-output N`（也接受 `--max-output=N`；0=关闭）与 `--no-output-budget`（不带值开关：后跟 `true/false/1/0/yes/no/on/off` 等布尔词或写成 `=值` 会报用法错退出 2；其他裸值不会被当作值消费，可能落到命令/位置参数）；CLI 覆盖 env。未超预算（或预算 ≤0）：stdout **逐字节不变**，退出码不变，stderr 不受影响；`-h/--help/--version` 与 `view` 不捕获（不进入预算/落盘）。
- **超限落盘**：完整输出按 UTF-8 原样写入文件，目录优先级 `CUTLENS_OUTPUT_DIR`（非空）→ 显式 `-w/--workspace` 的 `<ws>/outputs` → 无 `-w` 时 `~/.cache/cutlens/outputs`。文件名 `<YYYYMMDD-HHMMSS-mmm>_<安全命令名>_<sha1(内容)前10>.json|txt`（JSON 落 `.json`，文本 `.txt`）；同内容重复命中同路径幂等复用，不同内容极罕见同名冲突加 `-2`… 后缀；写入用独占创建（`xb`），不覆盖其它文件。
- **JSON 回执**：stdout 变成单行 JSON，`schema_version`/`ok` 在最前（保留原 payload 值，错误输出也保留 `ok:false` 与退出码），随后可选顶层 `full_output`、可内联的小标量摘要（字符串 ≤120 字符/小数组/小对象），`output_budget{limit_chars, actual_chars, spilled, full_output?, command, root_type, keys/keys_truncated/omitted_keys/omitted_keys_more（对象）或 length/item_types（数组）, spill_error?/truncated?}`，以及 `hint`（提示用 `result show` 读取；按预算逐级瘦身，最小保留 `schema_version/ok/output_budget`）。`--fields` 在进入预算前已投影，回执仍体现字段裁剪（`FIELDS_INVALID` 等行为不变）。
- **文本回执**：`[输出超预算] 原输出 N 字符 > 预算 M；完整内容已保存：<path>` + `--- 开头 ---` + head + `--- 省略 K 字符 ---` + `--- 结尾 ---` + tail + 下一步提示（`result show ... --head/--tail/--lines/--grep`）；预算极小时退化为仅路径提示行或安全截断。
- **落盘失败安全降级**：创建/写入失败不拖垮命令，stderr 黄字警告，stdout 降级为内联截断/摘要回执（`spilled:false`，JSON 带 `spill_error`/`truncated:true`），退出码保持原命令结果。
- **`result show PATH`**：读取已落盘 JSON/文本（按扩展名判断，非 `.json/.txt` 按首字符嗅探 JSON）。默认**只给摘要**，不倾倒全文：
  - JSON 默认：结构摘要（`root_type/key_count/keys[{key,type,length?,value?}]` 前 50 键，数组给 `length/item_types`，标量给 120 字符预览）；`--json` 给 `{schema_version,ok,path,format,size_bytes,chars,...summary,hint}`。
  - JSON 选择器：`--path DOTTED` 取子树（如 `segments`、`segments.0.start_t`、`$` 根；对象键不存在/数组下标越界/非法报 `RESULT_ARGS`）；`--limit N/--offset M` 对选中数组切片（先 `--path` 再切片；对非数组用报 `RESULT_ARGS`）；`--fields F` 复用 agentout 投影（逗号分隔+点路径、list 逐元素、保留对象中存在的 `schema_version/ok`；字段缺失/非对象报 `RESULT_ARGS`）。组合顺序：`--path` → 数组切片 → `--fields`；选择器结果直接输出所选 JSON（不再套摘要外壳）。JSON 文件不支持 `--head/--tail/--lines/--grep`（报 `RESULT_ARGS`）。
  - 文本默认：开头摘要（路径/行数/字节/字符/前 3 行截断预览 + hint）；`--json` 给 `{schema_version,ok,path,format:"text",size_bytes,chars,line_count,preview,hint}`。模式（四选一，混用报 `RESULT_ARGS`）：`--head N`、`--tail N`、`--lines A-B`（1 起始，`A ≤ B`，也接受单数字）、`--grep TEXT`（子串命中；默认显示前 20 条，`--limit N/--offset M` 分页命中，`--offset` 越界给空页提示）；文本 `--limit/--offset` 只能配合 `--grep`；`--json` 时各模式返回带 `mode/.../content` 或 `matches[{line,text}]/match_count/truncated` 的结构化 JSON。文本不支持 `--fields/--path`（报 `RESULT_ARGS`）。
  - **自身也受预算约束**：`result show` 的输出（如大数组/多行文本）再次超预算会再次落盘并回执（可用 `--max-output` 链式收敛）。
  - 路径不存在 `RESULT_NOT_FOUND`（退出 1）；非 UTF-8、坏 JSON、读文件失败 `RESULT_INVALID`（退出 1）；参数/语法/范围错 `RESULT_ARGS`（退出 2）；`--json` 给单行结构化错误，文本走 stderr。
- **`result list [-w ws] [--json]`**：列出已落盘输出（新→旧）——无 `-w` 列 `~/.cache/cutlens/outputs`；给 `-w` 列 `<ws>/outputs` 与 `<ws>/.cutlens/outputs`（去重）；`CUTLENS_OUTPUT_DIR` 优先只列该目录。识别落盘文件名时间/命令/格式（未知文件回退 mtime/文件名）；`--json`：`{schema_version,ok,dirs,count,outputs[{time,timestamp,command,format,size_bytes,size,name,path}]}`；文本每行时间/大小/命令/路径。
- **兼容边界**：旧测试断言未改（未超预算输出逐字节不变；新增测试 24 项 `tests/test_output_budget.py`）；超限时 stdout 已不是原 JSON 而是回执（调用方需读 `output_budget.full_output` 再用 `result show`）；`result` 自身受预算；仅 UTF-8 文本/JSON；只识别落盘文件名约定或 `.json/.txt`，其它二进制不支持；`result list` 只列目录顶层文件；帮助/版本/`view` 永远不落盘。
- **验证**：合并 main `114cb43`（实现 `5ff8d4c`）；收集总数 368 → **392**（`test_repeats` 25、`test_output_budget` 24）；本轮纯文档同步未跑全量长测，定向 `tests/test_repeats.py tests/test_output_budget.py` 49 项通过（`PYTHONUTF8=1 PYTHONPATH=src`，11.57s），`--collect-only -q` 复核 392。

### 12) 第 15 批（M18–M22）：planar_replace + preview / qc 内部剪点·预检·-w / matte 图片 / speech VAD / repeats 跨段 / Kimi Code 适配

本轮纯文档同步（仅改 README/MEMORY/SKILL/references，未改 src/tests）。代码已合并 main：M18 合并 `8097dba`（实现 `3c30881` + 评审修复 `f242aa8`）、M19 合并 `9b5405b`（实现 `037ace9`）、M20 合并 `3a8b3f0`（实现 `4a606eb`）、M21 合并 `077ca2b`（实现 `7dfcccd` + 修复 `4da6648`）、M22 合并 `6f0f1c5`（实现 `a4dbca0` + 提示文案修复 `5426ac9`）；M27 补丁合并 `3a3ffb5`（实现 `3257700`/`abbc4b2`：扁平 8 数 quad 兼容 + 自动色键新默认，见 12.1 末尾）。

#### 12.1 M18：内建 `planar_replace` 段内透视贴图 + `preview` 特效预览

- **模块**：新增 `src/cutlens/planar.py`（几何/资源校验/透视贴图回调/预扫）、`src/cutlens/planar_track.py`（纯 numpy+PIL 自动色键跟踪）、`src/cutlens/fxpreview.py`（预览内核）；`effects.py` 注册 `planar_replace` 为段内效果（`SEGMENT_TYPES = mask_focus + planar_replace`，`check_effect_available` 校验图片/track）；`fxrender.py` 增预扫/自动跟踪接入；`cli.py` 新增 `preview` 子命令。仍不引入 OpenCV/新依赖。
- **`planar_replace` 参数**（`params`，未知键/取值越界报中文 `EffectError`；lint R9 与 dry-run 先用 `check_effect_available` 只读校验资源，不逐帧执行）：

  | 参数 | 默认/范围 | 说明 |
  |---|---|---|
  | `image`（必填） | 相对计划目录的图片路径 | 海报/封面（PNG/JPG 等 PIL 可读；RGBA 透明度保留） |
  | `track` | 省略=自动色键跟踪 | track JSON 相对计划目录路径 |
  | `frame_offset` | `0`（整数） | 查表键 = 效果局部帧号 + `frame_offset`（`round(t*fps-0.5)`，效果局部帧 0 基） |
  | `expand` | `1.0`，`(0,100]` | 围绕四边形质心缩放四角 |
  | `feather` | `1.0`，`≥0` | 内边缘羽化；`≥1` 像素，`<1` 为最小边长比例；0=硬边 |
  | `background` | `null`（透明） | `#RRGGBB`/颜色名，或 `[top_hex, bottom_hex]` 上下渐变 |
  | `fit` | `contain` | `contain`/`cover`/`stretch` |
  | `padding` | `0.02`，`0..0.45` | contain/stretch 安全区内边距（画布比例） |
  | `image_offset` | `[0,0]`，各 `-1..1` | 海报在画布内平移（画布宽/高比例） |
  | `key_color` | `green`（`#008000`） | 自动色键颜色（色相 120°） |
  | `hue_range` | `45`，`(0,180]` | 色相容差（度）；默认覆盖 75°..165° |
  | `min_saturation` / `min_value` | `0.25` / `0.25`，`0..1` | HSV 饱和度/明度下限 |
  | `min_area_fraction` | `0.001`，`0..1` | 最大连通域面积须 ≥ `max(4px, min_area_fraction × 帧面积)`，否则该帧视为未检出（按缺失帧插值/透传）；0=只保留旧 4px 门槛 |
  | `smooth_window` | `5`，`1..999` 整数 | 自动跟踪时序平滑窗 |

- **track JSON**：`{"quads":{"<帧号>":[[x,y]×4]}}` 或扁平写法 `{"quads":{"<帧号>":[x1,y1,x2,y2,x3,y3,x4,y4]}}`（两种等价，list/tuple/numpy 数组皆可；帧号整数字符串，可带符号；坐标为源帧同尺度像素）。quad 必须是**凸四边形**（不能凹陷/自交/三点共线/面积≈0，透视单应可逆；长度/类型/非有限值/凹/自交/共线都拒；`validate_track_data`/`_validate_quad_value`/`_check_quad_geometry` 校验），两种写法统一归一化为 **TL→TR→BR→BL**（屏幕正绕向、起点 x+y 最小，与自动跟踪输出一致）；非法在 lint R9、dry-run 与渲染 hook 均报中文错误（格式/长度错误同时提示「4 个 [x,y] 角点」与「8 个数字的扁平数组 [x1,y1,x2,y2,x3,y3,x4,y4]」）；缺失帧原样透传；track JSON 顶层/`quads`/键/坐标非法各有中文错误；`ctx.planar_quads` 预扫表同样兼容两种写法并归一化。
- **自动色键跟踪**（省略 `track`）：`planar_track.py` 对效果帧范围按渲染 fps 解码低分辨率（长边 ≤240px）连续帧 → HSV 掩膜（`key_color` 色相 ±`hue_range`、饱和度 ≥`min_saturation`、明度 ≥`min_value`）→ 最大 4-连通域（行游程并查集；面积须 ≥ `max(4 像素, min_area_fraction × 帧面积)`，否则该帧视为未检出）→ 边界点凸包（Andrew 单调链）→ 最小面积删点降为 4 角 → 按帧尺度映射回原分辨率 → 缺失帧按有效帧线性插值 + `smooth_window` 均值平滑；全缺失则全透传。默认 `DETECT_DEFAULTS`：`key_color=#008000`、`hue_range=45`（覆盖 75°..165°，含真实绿板 `#6b8155`/`#6f8456` 的 87°..90°）、`min_saturation=0.25`、`min_value=0.25`、`min_area_fraction=0.001`、`smooth_window=5`；最大连通域面积占帧比例低于 `min_area_fraction`（默认 0.1%）的噪点帧按缺失处理（由相邻帧插值补齐，全缺失则透传），不再把零星色块当目标。`render` 与 `preview` 都先经 `prepare_track_quads` 预扫效果帧范围（同一套插值/平滑，preview 与成片一致）；`ctx.planar_quads` 有预扫表时按表查（缺失透传），否则单帧检测。
- **合成**：以四边形平均边长 `len_u × len_v`（上限 4096px）建海报画布（`fit`+`padding`+`image_offset`+背景/渐变，RGBA 预乘）→ 海报四角到目标 quad 求 3×3 透视单应 → 对 quad 包围盒内像素反向映射 + 双线性采样 + alpha 合成（只改 quad 内，quad 外不动）；`expand` 作用在 quad 上；`feather` 按归一化边距 smoothstep 衰减。`planar_replace` 只能作段内 effect，遵守旧限制（effects×matte 同段互斥、matte 段不参与重叠、透明导出不支持 effects、可与相邻重叠共存）。
- **`preview` 命令**：`preview PLAN.json -w ws --segment N [--frames "48,300"] [--count 6] [--sheet PATH] [--json] [--fields F]`。只解码所选源帧、按正式渲染同一画布/帧率/回调 ctx 执行该段 `effects`（内建 `mask_focus`/`planar_replace` + `custom`；custom 会实际执行、planar_replace 自动跟踪同源预扫），写出带标签拼图（每格 `#i f=<源帧号> t=<源秒>s`；默认 `<计划目录>/<plan>_seg<N>_preview.jpg`，`--sheet` 支持 `.jpg/.jpeg/.png/.webp`）；**不编码任何视频、不写片段/cuts.json、不留 plan 快照**。画布/帧率取计划主源（`segments[0].video` 或 `plan.video`）：宽 `min(1280, 主源宽)`（偶数）、高按比例、`render_fps=min(主源fps, 30)`；`--frames` 是**所选段源视频 0 基帧号**（逗号/空白分隔、去重保序，须在段源帧范围 `[ceil(start_t*src_fps), ceil(end_t*src_fps))` 内），省略按 `--count`（默认 6，≥1）均匀采样。`--json`：`{schema_version:1,ok:true,segment,frames:[{src_frame,src_t,sheet_cell}],effects:[{index,type,start_t,end_t,params}],sheet,elapsed_s}`。错误：`PREVIEW_BAD_SEGMENT/PREVIEW_BAD_FRAMES/PREVIEW_NO_VIDEO`(退出2) 与 `PREVIEW_PLAN_NOT_FOUND/PREVIEW_PLAN_INVALID/PREVIEW_NO_EFFECTS/PREVIEW_NO_VIDEO/PREVIEW_VIDEO_FAILED/PREVIEW_FX_FAILED/PREVIEW_SHEET_FAILED/PREVIEW_FAILED`(退出1)；`--json` 结构化、`--fields` 可用。
- **评审修复（`f242aa8`）**：预览画布/帧率改跟计划主源（混合源也一致，所选段源 fps 只用于 `--frames` 换算）、凸四边形归一化（TL→TR→BR→BL，旋转/反向输入渲染一致；凹/共线/不可逆拒绝）、预览自动色键先预扫（与 render 的插值/平滑一致）。
- **验证**：`tests/test_planar_replace.py` **47 项**（默认/全参数与非法值、凸四边形归一化/旋转反向/凹/共线/非可逆拒绝、资源校验与 lint R9/dry-run 校验、透视单应/贴图朝向、expand/feather(px 与比例)/background/fit/padding/image_offset、RGBA 透明与半透明、缺失帧透传与 frame_offset、颜色掩膜/自动检测、移动倾斜四边形跟踪、缺失插值/全缺失、渲染集成 track+auto、预扫键、预览 canvas/fps 与渲染一致等）；`tests/test_fx_preview.py` **11 项**（help、custom 回调 ctx、mask_focus、planar track+auto、默认采样/count、错误结构化、不写视频/不留快照/默认拼图、video_id 解析、混合源主画布帧率、主源缺失报错、自动跟踪预扫与渲染一致）；`tests/test_effects.py` 38→**39**（+planar_replace 注册）。
- **边界（如实）**：自动跟踪是传统色键+凸包，**不是 ML/光流**——只适合纯色底/纯色框目标（默认绿幕色），光照变化/遮挡/反光/背景同色物会漂或丢（只取最大连通域）；四边形为凸包近似，被非凸遮挡或强烈透视时贴图会溢出/边缘不准；`smooth_window` 让快速运动略滞后（设 1 关）；纯 numpy 逐像素反向映射，4K/长段较慢，无 GPU 加速；`preview` 一次一段、拼图格宽 360px、会执行 custom 插件代码（只对可信计划用）、每帧单独解码源帧。
- **M27 补丁（扁平 quad 兼容 + 自动色键新默认；合并 main `3a3ffb5`，实现 `3257700`/`abbc4b2`）**：① `planar.py` `_validate_quad_value` 同时接受 4 个 `[x,y]` 角点与扁平 8 数字 `[x1,y1,x2,y2,x3,y3,x4,y4]`（list/tuple/numpy，含 (4,2)/(8,) 数组），统一走 `_check_quad_geometry`/`canonical_quad` 凸性校验并归一化 TL→TR→BR→BL；长度/类型/非有限等格式/类型错误的中文 `EffectError` 同时提示两种写法（`_QUAD_FORMAT_HINT`/`_QUAD_FORMAT_ERROR`），凹陷/自交/三点共线/退化只报中文凸四边形/退化错误（提示按 TL→TR→BR→BL 环绕，不含双格式提示）；`validate_track_data` 缺 `quads` 提示与 hook `ctx.planar_quads` 归一化同步；② `planar_track.py` 默认改 `key_color=#008000`、`hue_range=45`、`min_saturation=0.25`、`min_value=0.25`、新增 `min_area_fraction=0.001`（`0..1`，最大连通域面积须 ≥ `max(4px, fraction×帧面积)`，否则该帧按未检出→插值/透传）、`smooth_window=5`；真实绿板色 `#6b8155`/`#6f8456` 默认即被检出；③ `effects.py`/`planar.py`/`fxpreview.py`/`cli.py` `preview` 帮助同步新参数与两种写法；④ 来源：真实素材实验（R01 复刻）34 步/6.5 分钟/10 次读图/0 行自定义代码（原 125 步/45 分钟/52 次读图/55 步自写插件）发现 F1（旧扁平 8 数 track 被拒）与 F2（默认色键漏检真实绿板色且无小块告警），均由本补丁修复。

#### 12.2 M19：qc 内部源剪点 / dry-run `qc_preflight` / `qc -w` / flow-check 近静音措辞

- **render cuts.json `internal_cuts[]`**：`render` 从工作区源片快切点（`scenes.get_scene_cuts` 缓存/按需检测）按段源区间收集**严格落在段内**（不含段首尾边界，容差 0.001s）的快切点，按段源/成片线性映射（含重叠头尾窗）成 `{segment(1起), out_t, source_t}`，按 `out_t` 排序写入 `<out>.cuts.json` 顶层 `internal_cuts[]`（透明单段直出也带内部剪点）；`get_scene_cuts` 有缓存读缓存、无缓存则按需检测并写回 `scene_cuts`/`scene_cut_runs`；工作区/索引/镜头数据不可用、源文件缺失或检测失败/无快切点时为空数组，不阻断渲染。
- **`render --dry-run --json` 的 `qc_preflight`**：`{internal_cuts[], soft_seams[], warnings[]}`。`soft_seams` 只查相邻 `seg→seg` 硬接缝（中间隔 overlap/transition/black 的跳过）：取 A 源区间末帧（`src_end − 1/源fps − 0.001`，按毫秒向下取整）与 B 源首帧（按毫秒向上取整），用 `qc.probe_gray_frame` 解 64×36 灰度算平均绝对差（阈值 `qc.DEFAULT_CUT_MIN_DIFF=0.08`）；每项 `{out_t, after_segment, before_segment, left_source_t, right_source_t, diff, threshold, soft, hint?}`；`soft=true` 附 hint（成片可能检不出硬切、qc 报 `EXPECTED_CUT_MISSING` 像软跳切 → 换差异更大的入出点或加转场/重叠）；探测失败返回空 `soft_seams` 并在 `warnings[]` 记录原因，不阻断。`dry-run` 文本多「qc 预检：内部源剪点 N 个 · 硬接缝 M 处 · 疑似软接缝 K 处」及前 8 个内部剪点/所有接缝明细。
- **`qc` 接受 `-w/--workspace`**：与其它命令统一（`qc` 只读成片本身，`-w` 被接受但不读写工作区）；旧版「qc 不收 -w」不再成立。`qc` 其它行为不变（默认零图、`--range`、`--only-hard-cuts`、`--sheet-out` 等）。
- **`qc --expected-edl` 内部剪点核对**：`load_edl` 解析 cuts.json 的 `internal_cuts`（对象须含 `out_t`，也接受数字；对象缺 `out_t`/非数字/负数/非有限/非数组报 `QC_EDL_INVALID`，保留 `segment/source_t` 元数据）。`analyze_qc` 将内部剪点与**有效硬切尖峰**按 `cut_tol` 匹配：命中 → `cuts.check.internal_matched[{expected,actual,delta_ms}]` 且计入顶层 `cuts.internal_matched`（计数）；未命中 → `cuts.check.internal_ignored[秒]` 与顶层 `cuts.internal_ignored`（只记录参考，**不算 `EXPECTED_CUT_MISSING` 也不算 `UNEXPECTED_CUT`**；命中内部剪点会占用该尖峰避免被误报为多剪点）。`--range` 同时过滤内部剪点；有内部剪点但无期望硬切时仍建 `check`（`expected=0`）；文本在内部剪点命中/忽略存在时追加「内部剪点 命中 x/忽略 y」。
- **flow-check A1 近静音措辞**：接缝两侧 RMS 都 < -50dBFS（`A1_SILENCE_RMS`）时跳过不报；仅一侧近静音时给 A1 warn：`direction`（`静音→有声`/`有声→静音`）、`silent_side`（left/right）、`left_rms/right_rms`，message `剪点 X.XXs 处{direction}（一侧近静音，听感会「跳」）`（不再用对数比算成超大 dB 跳变）；两侧都有声才按 `jump_db`（默认 6dB）报「响度跳变」。
- **验证**：`tests/test_qc_preflight.py` **9 项**（qc 接受 `-w`、render cuts.json `internal_cuts` 与 dry-run 同源、EDL 内部剪点不算 UNEXPECTED_CUT、内部剪点缺失不报错、EDL 内部剪点解析/校验、dry-run `qc_preflight` 内部剪点+软接缝、跳过 overlap/transition 接缝、探测失败跳过软接缝并 warning、flow-check 近静音措辞）。
- **边界（如实）**：内部剪点来自工作区源片快切点（`scenes.get_scene_cuts`：有 `scene_cuts` 缓存读缓存，没有就按需跑一次 `detect_scene_cuts` 并写回缓存，同一源后续复用；已入库源首次渲染/dry-run 可能多一次场景检测耗时）；仅当视频未入库、工作区/索引数据不可用、源文件缺失或检测失败/无快切点时才为空数组（不阻断渲染/预检）；`lenient` 内部剪点只作内部切点参考、不要求全部命中；`soft_seams` 只在 dry-run 且只比较边界单帧 64×36 灰度（不是完整 qc 扫描或逐帧比较）；源帧探测失败时整套软接缝预检跳过并告警。

#### 12.3 M20：matte 图片输入（直接 RGBA PNG）

- **入口**：`cutlens matte photo.jpg -w ws [-t "person"] [-x "hat"] [--feather 2] [--outline 3] [--outline-color "#ffcc00"] [-o cutout.png] [--model auto] [--device auto|dml|cpu] [--force] [--json] [--fields F] [--quiet]`；支持 `jpg/jpeg/png/webp/bmp`，按后缀识别为图片（无需 prep/视频索引；EXIF 方向自动摆正）。
- **管线/输出**：与视频相同的定位→精修（不传 `-t` ISNet 自动主体；传 `-t`/`-x` CLIPSeg 文本定位 + ISNet 精修/排除）作用在单张图；输出 **RGBA PNG**（原图 RGB + alpha；`--feather` 高斯羽化 sigma 像素、`--outline` 像素膨胀 + 描边色直接作用在 cutout 的 alpha/RGB）。大图内部推理按长边 ≤1280 等比缩小（`image_matte_geometry`），alpha 再 LANCZOS 放大回**原图分辨率**输出。`-o/--out/--image-out` 只接受 `.png`（否则 `OUTPUT_INVALID`；目录/写入失败同码）；省略 `-o` 写 `ws/mattes/<id>/cutout.png` 并在 JSON `image_out` 返回。
- **缓存**：`ws/mattes/<id>/{alpha.png,cutout.png,preview.jpg,manifest.json}`；`matte_id = sha1("v{CACHE_VERSION}|image|image_id|size:mtime_ns|目标规格|模型sha|原图WxH")[:12]`（单目标/自动用归一 key；多目标/排除用 `targets:...|exclude:...`）。改 `--feather/--outline` 命中缓存后只重渲染 cutout（manifest 记 `cutout_effects`），不重推理；`--force` 重算。
- **参数/格式校验**：图片不支持视频专用参数——`--start/--end`、`--ranges`、`--hide`、`--preview-video`、`--mask-out`、非默认 `--background/--transparent` 报 `PARAM_INVALID`（CLI 与 `generate_image_matte` 都拦）。不支持的图片后缀（`gif/tif/tiff/heic/heif/avif/svg/ico/jfif/tga/pcx`）报 `IMAGE_FORMAT_UNSUPPORTED`；文件不存在 `SOURCE_NOT_FOUND`；损坏 `IMAGE_DECODE_FAILED`；指定目标未检出 `TARGET_NOT_FOUND`（带 `candidates?`）；自动主体覆盖 <0.1% `EMPTY_MATTE`；`--model` 非 auto/isnet `MODEL_INVALID`（退出 2）。
- **JSON 字段**：`source_kind:"image"`、`matte_id/image_id/target/targets/exclude/target_mode/prompt/prompts/prompts_exclude/model/text_model/provider/ort_version/width/height/frames:1/coverage{mean,min,max}/match_count/refine{isnet_frames,clipseg_fallback_frames,alpha_low,alpha_high}/warnings[]/needs_review/elapsed_s/generation_elapsed_s/matte_dir/mask_path(alpha.png)/image_out/preview_path/manifest_path`；`preview_path` 为单行三列预览（原图｜alpha｜棋盘格合成）；失败单行 `{schema_version:1,ok:false,error:{code,message,hint,candidates?}}` 退出 1。`bill/scorecard` 的 matte 台账把图片按 `frames:1`、0 token 计入（`matte_usage` 扫全部 manifest）。
- **验证**：`tests/test_matte_image.py` **14 项**（API 自动抠像+缓存+force、CLI jpg→png RGBA 且无需 prep、多格式接受、大图内部 ≤1280/输出原图尺寸、EXIF 方向、target/exclude/自动路径、feather/outline 缓存重渲染、`render_image_cutout` 单测、matte_id 确定性/规格敏感、CLI 错误（不支持格式/视频参数/非 png 输出）、API 错误与空蒙版）。视频 matte 路径未动（`test_matte.py` 17 项原样通过）。
- **边界（如实）**：单张静态图、无视频的多帧时域平滑/EMA；`--target` 仍依赖 CLIPSeg 语义，小/遮挡/低对比可能粗糙或找不到（看 `preview_path`/`warnings`）；每目标只保留最匹配的一个连通区（`TARGET_AMBIGUOUS` + `match_count`）；输出仅 `.png`；gif 动图/HEIC/TIFF 等不支持；大图按 ≤1280 推理会损失细微边缘。

#### 12.4 M21：本地语音活动检测 `cutlens speech`（纯 DSP，0 token）

- **入口**：`speech VIDEO [-w ws] [--window 0.02] [--min-speech 0.2] [--min-silence 0.3] [--threshold-db -28] [--sr 16000] [--json] [--fields F]`；VIDEO 可为视频/音频文件路径或已入库 video_id。新增 `src/cutlens/speech.py` + CLI `speech`。
- **算法**：ffmpeg 解码单声道 PCM（默认 16kHz，`--sr` 1000..192000）→ 按 `--window`（秒，默认 0.02，须 `window×sr≥2`）分帧算短时 RMS dB → 设定阈值 `--threshold-db`（默认 -28，(-120,0]）；`ref` = p98 参考电平，`adaptive_shift_db = max(0, -20 − ref)`（参考低于 -20dBFS 时才下调，有效阈值 = `--threshold-db − adaptive_shift_db`）；下调用 `max` 加下界（不是区间夹取）：`shift>0` 时先 `effective = max(effective, ref − 12dB)`，若 `p10 + 3dB < ref − 3dB` 再 `effective = max(effective, p10 + 3dB)`（底噪护栏）；**静音门**：最响帧 ≤ -50dBFS 判 `SILENT_AUDIO`（无语音段）；**稀疏响亮语音**：p98 ≤ -50 但存在更响帧时参考抬到 `max(p98, 最响帧−20dB)`、`params.sparse_audio=true`、有效阈值不低于 -50（修复评审 P2：`4da6648`）→ 连续超阈帧成段 → 先合并严格短于 `--min-silence` 的语音间隙，再丢弃严格短于 `--min-speech` 的语音段 → 生成覆盖全时长的 `speech_segments`/`silence_segments`。
- **输出（`--json`）**：`{schema_version:1,ok:true,video_id,video,duration,speech_segments[{start_t,end_t,duration}],silence_segments[...],speech_count,silence_count,total_speech_s,total_silence_s,params{window,min_speech,min_silence,threshold_db,effective_threshold_db,adaptive_shift_db,sr,frame_count,reference_percentile,reference_db,noise_floor_db,peak_frame_db,normal_ref_db,adaptive_margin_db,noise_margin_db,silence_floor_db,sparse_peak_margin_db,silent_audio,sparse_audio},audio{available,rms_dbfs,peak_dbfs},warnings[]}`；段为源视频秒。`warnings`：`SILENT_AUDIO`/`CLIPPED_AUDIO`（削波样本 ≥0.1%）/`NO_SPEECH`。文本摘要：段数/总时长/RMS/峰值/阈值与参考，语音段/静音段各列前 40 条（`--json` 取全量）。
- **错误**：`SPEECH_ARGS` 退出 2（`--sr` 超界、`--window`≤0 或 `window×sr<2`、负 min-speech/min-silence、`--threshold-db` 不在 (-120,0]）；`SPEECH_NOT_FOUND`（路径/video_id 找不到）、`SPEECH_NO_AUDIO`（无音轨/无可解码样本）、`SPEECH_FAILED`（ffmpeg/ffprobe 缺失或解码/探测失败）退出 1；`--json` 结构化、无 traceback。
- **验证**：`tests/test_speech.py` **21 项**（合成音频 bursts 起止边界与总时长、`--window`/`--sr` 选项、`--min-silence`/`--min-speech` 过滤、`--threshold-db` 选级、偏轻录音自适应、静音/近静音 `SILENT_AUDIO`、稀疏响亮语音不被误判（房间底噪/数字静音/纯 numpy 三种回归）、削波 `CLIPPED_AUDIO`、numpy 边界与参数校验、文本摘要精简、CLI JSON/文本、选项、`--fields` 与错误、video_id 解析、静音 CLI、无音轨/失败、找不到、坏参数退出 2）。
- **边界（如实）**：纯能量法只区分「有声/无声」，**不能区分人声与音乐/噪声**、不转文字、不给词级时间戳（要文字用 `transcribe`/`notes`）；没有神经网络 VAD；阈值对强音乐/持续噪声会全判有声（可调 `--min-silence`/`--threshold-db` 或人工看图/听）；两趟信号处理只读音频、不改任何工作区状态。

#### 12.5 M22：repeats 计划跨段标记与 `--only-cross-segment`

- **跨段字段**：plan 候选新增 `left_segment`/`right_segment`（左右起始帧所在计划段，1 起）与 `within_segment`/`cross_segment`（互斥互补；`_plan_candidate_segments`：左右起始段不同，或左右任一命中帧区间触及多段 → `cross_segment=true`，否则 `within_segment=true`）。单视频候选恒 `within_segment=false, cross_segment=false, left_segment=null, right_segment=null`。
- **`stats`**：新 `total_candidates`/`cross_segment_candidates`/`same_segment_candidates`（plan：已接纳唯一候选计数；单视频 `total_candidates=len(candidates)`、跨段/同段为 0）。
- **`--only-cross-segment`**：仅 `--plan` 的纯开关（在 `_SWITCH_FLAGS` 守卫内，带布尔词/`=值` 报用法错退出 2；单视频使用报 `REPEATS_ARGS` 退出 2）。开启时只输出 `cross_segment=true` 候选；同段候选仍参与聚类去重并计入 `total_candidates/same_segment_candidates`，但不占 `--max-candidates` 名额（`candidates` 只含跨段）；`source_overlaps` 仍单独报告；过滤后为空时 hint 明确「同段候选 N 个已过滤（total=…，去掉开关可查看）；source_overlaps 仍单独列出」（`5426ac9` 澄清文案）。文本计数摘要显示「总 N · 跨段 X · 同段 Y」。
- **验证**：`tests/test_repeats.py` 33→**37 项**（+4：plan 候选同段/跨段标记与统计、`--only-cross-segment` 过滤且同段不占名额与过滤为空 hint、单视频跨段字段恒 false/null 与 `--only-cross-segment` 报错、`--only-cross-segment` 纯开关/组合校验等）。
- **边界（如实）**：跨段只是按计划段位置打标（不是语义判定），不自动删；`--only-cross-segment` 只影响候选输出与名额，`source_overlaps` 仍照常全列；同段候选计数包含被聚类去重后的唯一候选。

#### 12.6 Kimi Code 适配（真实会话实测）

- **读图工具是 `Read`（不是 `read_image`）**：Kimi Code 读拼图/单帧后不会自动产生 `read.image` 事件；读完图**立刻批量** `cutlens read-log <路径1> <路径2> ... -w ws [--json]` 记账（本地 0 token），否则 `scorecard`/`bill` 的 `reads` 显示「未记录 read.image」（0 不代表没读图）。SKILL.md 硬规矩 2、工作流与 pitfalls 已写明。
- **Windows UTF-8 管道**：`cutlens ... --json | python ...` 直接管道在 Windows 默认 GBK 代码页下会编码失败/乱码——设 `PYTHONUTF8=1`（或 `python -X utf8`），或先把 stdout 重定向到文件再以 `encoding="utf-8"` 读取（PowerShell 里也避免默认 UTF-16 的 `>` 重定向坑）。
- **子进程入口**：Python 子进程用 `[sys.executable, "-m", "cutlens", ...]`（在仓库根或设 `PYTHONPATH=src`），不要依赖全局 bash 包装命令；也不用 `uv run cutlens`（Windows 上 `cutlens view` 占用 `.venv\Scripts\cutlens.exe` 时会报 os error 32）。
- **`qc` 接受 `-w ws`**：与其它命令统一（qc 只读成片，`-w` 被接受但不读写工作区）；旧「qc 不收 -w」的避让写法可去掉。
- **文档/技能同步**：SKILL.md、references/commands.md、pitfalls.md、matte-subtitles.md 均写入上述说明与第 15 批新命令/参数/字段/错误；`references/commands.md` 增 preview、speech、matte 图片、planar_replace 参数表、qc internal_cuts/preflight/`-w` 与 Kimi Code/Windows 注意节。

#### 12.7 验证与边界（第 15 批）

- **测试**：`PYTHONUTF8=1 PYTHONPATH=src <main cutlens/.venv python> -m pytest -q` → **507 passed in 174.96s**（批次 14 基线 400，第 15 批 +107：test_planar_replace 47、test_fx_preview 11、test_qc_preflight 9、test_matte_image 14、test_speech 21、test_repeats 33→37 +4、test_effects 38→39 +1；`test_matte.py` 17、`test_qc.py` 9 等旧测试原样通过）。**M27 补丁后**：`test_planar_replace.py` 47→**56**、`test_fx_preview.py` 11→**13**（+11），收集总数 507→**518**，worktree 全量 `pytest -q` → **518 passed in 173.65s**。`ruff check src tests` 全过；`ty check --python <main cutlens/.venv/Scripts/python.exe>` 全过。本轮为纯文档同步，未改 src/tests；未更新分享包（由主会话统一处理）。
- **沿用边界**：`matte` 仍不与重叠/effects 同用、透明单段导出不支持重叠/effects；自定义插件无沙箱/超时/资源隔离（只运行可信计划）；无 GPU 加速；`auto` 不自动留 plan 快照；`plan diff` film 时间为计划级估算；`qc --expected-edl` 无 `parts` 时不做窗口过滤；`flow-check` 无 cuts.json 退回旧接缝逻辑。**第 15 批新增边界**：`planar_replace` 自动跟踪为色键+凸包（非 ML，光照/遮挡/同色会漂）、仅段内 effect；`preview` 单段单次、执行 custom 插件、不写 cuts/快照、拼图格宽 360px；内部剪点读取工作区源片快切点（有 `scene_cuts` 缓存读缓存，无缓存按需检测一次并写回；未入库/源缺失/检测失败为空）、只作内部参考不算错；`soft_seams` 仅 dry-run 单帧粗差 0.08（探测失败跳过并 warning）；`matte` 图片输入为静态单帧、内部推理 ≤1280、输出仅 `.png`；`speech` 纯能量法分不清人声/音乐/噪声、不转文字；`repeats --only-cross-segment` 仅 `--plan` 且跨段仅为位置标记。

## 字幕（subtitles，烧录进成片）

把字幕按**成片时间轴**烧进画面：支持普通 MP4 成片，也支持 matte 透明单段直出（`.mov` ProRes 4444 / `.webm` VP9 alpha）。不配置字幕时渲染路径与以前完全一致（不多编码一次）。

### 三种输入（可混用，合并后按 start/end 排序）

```bash
# ① SRT 文件（UTF-8/UTF-8 BOM/UTF-16/GB18030 自动识别；容错 BOM、CRLF、缺序号、缺空行、HTML 标签与 <br>）
uv run cutlens render plan.json -o final.mp4 -w ws --subtitle subs.srt   # 可重复：--subtitle a.srt --subtitle b.srt

# ② plan 顶层 subtitles（SRT 相对路径按 plan 所在目录解析；CLI --subtitle 相对当前目录）
#   "subtitles": "subs.srt"
#   "subtitles": {"file": "subs.srt", "style": {"size": 40}}
#   "subtitles": [{"start": 0.4, "end": 2.2, "text": "第一句"}, ...]

# ③ CLI 单句直给（成片秒；--subtitle-text/--subtitle-start/--subtitle-end 三个列表个数必须一致，可重复成多句）
uv run cutlens render plan.json -o final.mp4 -w ws \
  --subtitle-text "第一句字幕" --subtitle-start 0.4 --subtitle-end 2.2 \
  --subtitle-box --subtitle-color "#ffe14d"
```

SRT 是唯一外挂字幕格式；`.ass/.ssa` 会报 `SUBTITLE_FORMAT_UNSUPPORTED`（ASS 样式用 `subtitles.style` 表达）。cue 文本里的 `{\...}` override 与 HTML 标签会被清理，`<br>` 变换行，`&amp;` 等实体还原。

### 时间语义

- 所有 cue 的 `start/end` 都是**成片输出秒**（切段、转场、黑尾、BGM 之后），不是源视频时间；一条 cue 可跨切段点连续显示（字幕层叠在最终成片上，不按段切碎）。
- `start ≥ 成片时长`：跳过并警告 `SUBTITLE_OUT_OF_RANGE`；`end > 成片时长`：截断到片长并警告 `SUBTITLE_CLAMPED`（不静默丢）；有效时长 `<0.02s`：跳过并警告 `SUBTITLE_TOO_SHORT`。
- `--dry-run` 按最终画布/成片时长走同一套排版与告警，不写出片/片段；成功后仅在 `<ws>/plans/` 留 plan 快照（见第 8 节）；`cuts.json` 的 `subtitles` 记录 `schema_version/count/rendered/range{start,end}/files/style/cues/warnings`；`render --json` 的 `subtitles` 输出 `count/rendered/range/files/style/warnings`；文本预检也有「字幕：…」与告警行。

### 样式字段（`subtitles.style`；CLI `--subtitle-*` 覆盖同名项）

| 字段 | 默认 | 说明 |
|---|---|---|
| `font` | `null`（自动） | 字体名或字体文件路径；默认依次找 Microsoft YaHei/微软雅黑、SimHei 等中文字体。未知/缺失字体会**回退默认字体并告警** `SUBTITLE_FONT_FALLBACK`；当前字体缺字时自动换覆盖更全的候选并告警，仍缺的字符报 `SUBTITLE_GLYPH_MISSING`（不静默出方块） |
| `size` | `null`（自动） | 字号 px。自动：横屏 `4.5% × 画高`、竖屏 `5% × 画高`（最小 8px）；可显式写如 `40` |
| `color` | `#ffffff` | 文字颜色（`#RRGGBB` 或颜色名） |
| `outline`（别名 `stroke`） | `null`（自动 `max(1, round(size×0.06))`） | 描边宽度 px；`0` 关闭 |
| `outline_color` | `#000000` | 描边颜色 |
| `shadow` / `shadow_color` / `shadow_opacity` | `0` / `#000000` / `0.6` | 阴影像素偏移、颜色、不透明度（0–1） |
| `position` | `bottom` | `bottom`/`top`/`center`（中文别名：底部/顶部/居中） |
| `margin_v` / `margin_h` | `null`（自动） | 上下/左右边距 px；自动：上下横屏 `8% × 画高`、竖屏 `15% × 画高`；左右 `5% × 画宽` |
| `line_height` | `1.25` | 行高倍数 |
| `box` / `box_color` / `box_opacity` | `false` / `#000000` / `0.55` | 半透明圆角背景条（CLI `--subtitle-box` 是纯开关，只开不关） |
| `bold` | `false` | 已知字体族/默认字体切粗体文件（如 msyhbd）；自定义字体文件不合成粗体 |

### 自动排版与告警（dry-run / 渲染共用）

- 按像素宽度与**每行字数上限**（横屏 15 字、竖屏 11 字；CJK 计 1、ASCII 计 0.5）自动换行；英文按词、中文按字，优先在标点后断行并尽量等分行长（避免末行只剩 1–2 个字，减少把词拆到两行）。显式 `\n` 保留。
- 告警都带第几条与可执行建议，均为 warning、不阻止出片：`SUBTITLE_TOO_FAST`（>9 字/秒）、`SUBTITLE_TOO_MANY_LINES`（>2 行）、`SUBTITLE_OVERLAP`（cue 时间重叠，同屏可能叠字）、`SUBTITLE_OVERFLOW`（超高或换行后单行仍超宽）、`SUBTITLE_FONT_FALLBACK`、`SUBTITLE_GLYPH_MISSING`。
- `lint` 的 R8 校验字幕字段语法/取值、文件可读（给 plan 路径时），重叠 cue 记 warn；`--strict` 下 warn 才影响退出码。

### 错误码

`SUBTITLE_NOT_FOUND`（文件不存在）、`SUBTITLE_PARSE_FAILED`（SRT 格式/时间码错误，带行号）、`SUBTITLE_FORMAT_UNSUPPORTED`（非 `.srt`）、`SUBTITLE_ENCODING_INVALID`、`SUBTITLE_EMPTY`、`SUBTITLE_TOO_MANY`（>5000 条）、`SUBTITLE_INVALID`（cue/字段无效）、`SUBTITLE_STYLE_INVALID`、`SUBTITLE_FONT_NOT_FOUND`（本机没有任何可用默认字体）、`SUBTITLE_BURN_FAILED`。坏输入在编码前失败，不会写出或破坏成片。

### 渲染与兼容

- 字幕层由 Pillow 按最终画布渲染为透明 RGBA PNG（字体、描边、阴影、背景条、换行精确可控），再由 ffmpeg `overlay` 叠到成片。**普通成片**在现有拼接/音频均衡/BGM 之后做唯一一次视频重编码（`libx264 veryfast crf18 yuv420p`，音频 `copy`；BGM 以 `-c:v copy` 混音，所以视频不会叠加多次损失）。**透明/matte 单段直出**把同一套字幕层并入原有透明编码链，alpha 保留，ProRes 4444 / VP9 alpha 都可用。
- 不选 libass 的原因（本机实测）：ffmpeg 的 libass 在透明/alpha 视频上不渲染字幕（输出全透明），而 PIL RGBA overlay 在普通与透明成片上共用一套样式且都有效，同时天然避开 Windows 路径在 filter 里的转义问题。
- 当前限制：只做烧录（不输出外挂/软字幕轨）；外挂格式仅 `.srt`，不支持 ASS 透传、逐字动效、花字、斜体/渐变描边；字体依赖本机文件；未提供从场记/ASR 自动生成 SRT 的命令（需自行准备 SRT/内联 cues/CLI 文案）。

## 抠蒙版（matte，任意物体）

给 AI Agent 用的语义接口（**没有框选/坐标/画笔**）。典型场景：视频里把水果/花/相框单独抠出来，其余消失或换成别的背景。视频走蒙版缓存（下）；**第 15 批支持图片输入**：`photo.jpg` 直接抠成 RGBA PNG（无需 prep）。

```powershell
# 自动主体（不传 target；只下载 ISNet 约 88MB；GPU 走 DirectML）
uv run cutlens matte <视频> -w .\ws --json

# 指定任意物体：直接写自然语言目标（CLIPSeg 定位 + ISNet 精修；建议英文短语）
uv run cutlens matte <视频> -w .\ws --target "white flowers on the desk" --json
#   → 读预览拼图 preview.jpg（原图 | alpha 蒙版 | 棋盘格合成，最多 6 行：首/末/最小覆盖/最大覆盖 + 均布帧，烧 t 与 cov）
#   → 需要成片：同命令加 -o out.mp4（默认只留目标、其余黑底；--background "#00aa55" / bg.png / bg.mp4 / transparent）

# 多目标保留（并集）+ 排除（减掉）；两者可同时用；也可只 --exclude 搭配自动主体
uv run cutlens matte <视频> -w .\ws -t "white flowers on the desk" -t "picture frame" -x "picture frame" -o out.mp4

# 合成效果：羽化 / 描边 / 视频背景循环铺底 / 只在某些段抠像 / 某些段隐藏目标（秒，相对段起点）
uv run cutlens matte <视频> -w .\ws -t "white flowers on the desk" --feather 4 --outline 3 --outline-color "#ffcc00" --background bg.mp4 -o fx.mp4
uv run cutlens matte <视频> -w .\ws -t "white flowers on the desk" --ranges "0.5-2.5" --hide "1.2-1.6" --background bars.mp4 -o fx.mp4

# 透明通道：-o .mov（ProRes 4444 alpha）或 -o .webm（VP9 alpha）；.mp4 会明确报错（无透明通道）
uv run cutlens matte <视频> -w .\ws -t "white flowers on the desk" --background transparent -o cutout.mov

# 图片输入（第 15 批）：jpg/jpeg/png/webp/bmp 直接出 RGBA PNG（原图 RGB + alpha）；无需 prep/视频
uv run cutlens matte .\photo.jpg -w .\ws -t "person" -x "hat" --feather 2 --outline 3 -o .\cutout.png
#   省略 -o 存 <ws>/mattes/<id>/cutout.png（JSON 的 image_out）；输出只接受 .png（否则 OUTPUT_INVALID）
#   图片不支持视频专用参数（--start/--end/--ranges/--hide/--preview-video/--mask-out/--background/--transparent → PARAM_INVALID）

# 动态预览视频（棋盘格底合成，能看逐帧闪烁/抖动）：写 <ws>/mattes/<id>/preview.mp4，JSON 返回 preview_video_path
uv run cutlens matte <视频> -w .\ws -t "white flowers on the desk" --preview-video --json

# 按需范围：只抠源视频某一段（生成/缓存只覆盖该段，省时间；之后 -o 同范围直接命中）
uv run cutlens matte <视频> -w .\ws --start 2 --end 4 --preview-video --json
uv run cutlens matte <视频> -w .\ws --start 2 --end 4 -b "#224466" -o clip.mp4
```

- **AI 用法定死**：不传 `--target` 是自动主体（`target_mode: "auto"`）；传了 `--target` 就必须定位到（CLIPSeg 峰值/最终覆盖率不足直接返回 `error.code: "TARGET_NOT_FOUND"` + `hint` + 可选 `candidates`，**绝不静默退回自动主体**）。多目标时个别目标找不到仍继续，但给 `TARGET_PARTIAL_MISSING` 警告（`needs_review=true`），`targets` 保留请求列表；`--exclude` 的目标找不到给 `EXCLUDE_NOT_FOUND` 警告并忽略该排除项。只用英文提示词训练（中文常见词如 水果/白花/相框 会自动映射；生僻中文可能定位不到，建议直接写英文）。
- **多目标/排除**：`--target/-t`、`--exclude/-x` 均可重复；保留目标是各目标 alpha 的并集（max），排除目标是各排除 alpha 的并集后从保留结果里减去（clip 到 0）。自动主体也能搭配 `--exclude`（自动 alpha − 排除 alpha）。排除不要求单独模型，同样走 CLIPSeg 定位 + ISNet 精修。`--target` 只写一次时保持旧的单目标缓存 key，历史缓存直接命中。
- **合成效果（渲染期，不进蒙版缓存 key）**：`--feather N` 对 alpha 做高斯羽化（sigma N 像素，0–100）；`--outline W`（宽 1–100px，向上取整像素）沿主体外沿画描边，`--outline-color` 默认 `#ffffff`；`--ranges "0-2,4-6"` 只在窗口内应用抠像，窗口外恢复原片（alpha 强制 255）；`--hide "1-2"` 在窗口内把 alpha 置 0（目标隐藏、显示背景）；两者同时命中时 `hide` 优先。时段单位秒、**相对该段起点**，端点含边界；plan 里可写 `"ranges": [[0,2],[4,6]]` 或字符串。`feather/outline/ranges/hide/background` 都只影响渲染，不重算蒙版（同一个缓存可反复换效果出片）。`--ranges/--hide` 需要 `-o`（仅生成蒙版时只提示不生效）。
- **背景**：`--background` 支持颜色名/`#RRGGBB`、图片（缩放裁切铺满画布）、视频（缩放裁切铺满、`-stream_loop -1` 循环铺底；背景视频原声忽略、保留源音频）、`transparent`（也可用 `--transparent` 开关）。透明导出只支持 `.mov`（ProRes 4444，`yuva444p10le`，音频 AAC）或 `.webm`（VP9 alpha，`-auto-alt-ref 0`，音频 Opus）；输出其他后缀在生成前就报 `OUTPUT_INVALID`（plan 渲染报错 `.mov/.webm` 限制）。透明段仅支持**单段直出**：不能有转场、`fade_out`、`black_tail`、BGM，多段计划会被拒绝。
- **JSON 结果**：一行 `schema_version/ok/matte_id/cached/target/targets/exclude/target_mode/prompt/prompts/prompts_exclude/model/provider/width/height/fps/frames/source_range{start,end}/match_count/coverage{mean,min,max}/warnings[]/needs_review/elapsed_s/generation_elapsed_s/mask_path/preview_path/preview_video_path/matte_dir/manifest_path`；`target` 仅在单目标时有值（兼容旧字段），多目标看 `targets` 列表；`match_count` 是关键帧中同目标候选连通域的峰值数量（越大越可能有多主体，配合 `TARGET_AMBIGUOUS`）。`warnings` 始终是数组且用稳定代码（`LOW_COVERAGE`/`HIGH_COVERAGE`/`TARGET_EMPTY_FRAMES`/`TEMPORAL_FLICKER`/`TARGET_AMBIGUOUS`/`TARGET_PARTIAL_MISSING`/`EXCLUDE_NOT_FOUND`），非空时 `needs_review=true`（旧缓存清单缺该字段时按 `warnings` 非空推导）；`elapsed_s` 新生成时为本次耗时（含首次模型下载/准备）、缓存命中为 0（`generation_elapsed_s` 保留生成耗时）；静态预览拼图最多 6 行；`preview_video_path` 仅在有条目时为路径，否则 `null`。`coverage` 定义为 `alpha > 0.5` 的像素占比。失败也输出单行 `{schema_version, ok:false, error:{code,message,hint,candidates?}}` 且退出码 1；参数/后缀问题码为 `PARAM_INVALID` / `OUTPUT_INVALID` / `BACKGROUND_INVALID`。
- **缓存**：`<ws>/mattes/<matte_id>/{alpha.mp4,manifest.json,preview.jpg[,preview.mp4]}`。`matte_id = sha1(缓存版本|video_id|源文件 size+mtime_ns|目标规格|模型+sha256|尺寸@fps[|范围])[:12]`：单目标/自动无范围保持旧公式；多目标/排除规格为 `targets:[...]|exclude:[...]`（顺序无关、大小写/空白归一）；`--start/--end` 非整段时追加 `range:start-end`。换背景/羽化/描边/时段/渲染不重算；源文件被替换或换目标/排除/范围/`--force` 才重算。manifest 记 `targets/exclude/source_range/match_count/prompts/prompts_exclude` 等。`--preview-video` 在缓存命中时只补生成 `preview.mp4` 并登记进 manifest，不重算蒙版；失败抛 `PREVIEW_VIDEO_FAILED`（不破坏已保存蒙版）。
- **plan 集成**：段字段支持字符串目标（`"matte": "white flowers on the desk"`，等价单目标），或对象 `"matte": {"target"/"targets", "exclude", "background", "model", "feather", "outline": {"width", "color"}, "ranges", "hide"}`（`lint` R7 校验语法；未知字段/非法值报错）。`render`/`--dry-run` **只读缓存**：按目标规格+范围找能覆盖该段的缓存（整段缓存或按需范围缓存，优先跨度更小的按需缓存）；缺蒙版时提前失败并列出该视频已缓存项的 `matte_id/实际目标/排除` 与重跑命令（重跑命令带 `--target/--exclude`，不含 `--start/--end`）。`--dry-run --json` 的 `segments[i].matte` 给 `cached/matte_id/mask_path/source_range/mask_offset/background_kind/feather/outline/ranges/hide`；输出/透明限制也会写进 `errors`。per-part 编码：源 + alpha 蒙版 `alphamerge` 后与背景/描边层 `overlay`，接缝/音频均衡照常；透明背景走单独单段直出分支（ProRes/VP9 alpha + 源音频）。
- **耗时台账**：本地抠像 **0 AI token**，但会进 `bill` / `scorecard` 的本地耗时账：新增 `matte` 段（`matte_runs/matte_seconds/matte_frames/matte_models/matte_devices/matte_model/matte_device/tokens: 0/note`），`scorecard.timing` 同时平铺这几个字段。`matte_seconds` 扫 `<ws>/mattes/*/manifest.json` 累加生成耗时 `elapsed_s`（含首次模型下载/准备；缓存命中与渲染复用不计；旧清单若无 `elapsed_s` 记 0）。`bill` 文本里显示「本地抠像 N 次 · X s · F 帧（模型/设备；0 token，耗时计入本地耗时账，不入 token 账）」。
- **模型与设备**：ISNet（imgly/isnet-general-onnx，MIT；ISNet/DIS Apache-2.0）通用物体／CLIPSeg（CIDAS/clipseg-rd64-refined，Apache-2.0）文本定位。Windows `onnxruntime-directml`（GPU，实测 ISNet 约 0.03s/帧推理；CLIPSeg 固定 CPU 约 0.4s/关键帧 @2fps 定位）；无 GPU 时自动回退 CPU（ISNet 约 1.2s/帧，慢但可用）。`--device auto|dml|cpu` 可强制；`--model auto` 目前只有 ISNet 通用物体一个后端（不接人像专用模型）。`--preview-video` 输出无音频 H.264（宽≤480，≤15fps，棋盘格底 + 当前目标规格的 alpha）。**图片输入（第 15 批）**：jpg/jpeg/png/webp/bmp（按后缀识别，不读索引/不 prep）；同一 CLIPSeg 定位（传 `-t`/`-x` 时）+ ISNet 精修/自动主体管线作用在单张图（EXIF 自动摆正），直接输出 **RGBA PNG**（原图 RGB + alpha；`--feather`/`--outline`/`--outline-color` 直接作用在 cutout）；大图内部推理按长边 ≤1280 等比缩小、alpha 放大回**原图分辨率**输出；输出只接受 `.png`（`-o/--out/--image-out`，省略则写 `ws/mattes/<id>/cutout.png` 并在 JSON `image_out` 返回）；缓存 `ws/mattes/<id>/{alpha.png,cutout.png,preview.jpg,manifest.json}`，`matte_id` 按源文件指纹+目标规格+模型sha+原图尺寸；换 `--feather/--outline` 命中缓存只重渲染 cutout 不重推理；视频专用参数对图片报 `PARAM_INVALID`（`--start/--end`、`--ranges`、`--hide`、`--preview-video`、`--mask-out`、非默认 `--background/--transparent`）；错误 `IMAGE_FORMAT_UNSUPPORTED`（gif/tiff/heic/avif/svg 等）、`SOURCE_NOT_FOUND`、`IMAGE_DECODE_FAILED`、`TARGET_NOT_FOUND`（带 `candidates?`）、`EMPTY_MATTE`（自动主体覆盖 <0.1%）、`OUTPUT_INVALID`、`MODEL_INVALID`（退出 2）；图片 JSON 含 `source_kind:"image"`、`image_out`、`mask_path`（alpha.png）、`preview_path`、`width/height/frames:1`、`coverage`、`warnings`、`needs_review`。
- **已知边界**：`--target` 依赖 CLIPSeg 语义，小物体/遮挡/低对比可能只得到粗糙蒙版（`refine.clipseg_fallback_frames` 记录回退帧数），需用预览拼图/动态预览核验；目标只出现部分时间会有 `TARGET_EMPTY_FRAMES`；每个目标只保留其最匹配的一个连通区域，多候选会提示 `TARGET_AMBIGUOUS` 与 `match_count`（不会自动保留同类的多个实例）；`--feather` 是高斯 sigma（非精确半径）、`--outline` 宽度按整数像素膨胀（小数四舍五入）；按需范围缓存只有覆盖整个计划段时才会被 `render` 使用（容差 0.02s），否则报未缓存；WebM alpha 用 ffmpeg 原生解码器默认读不出 alpha，需 `-c:v libvpx-vp9`（部分播放器/浏览器支持 alpha，需自行验证目标播放器）；视频背景循环铺底时背景原声不会混入。  

## 过程界面（view）

不是素材播放器，是 **AI 剪辑过程驾驶舱**：

- **过程流**：每一步实时滚动（探测 → 抽帧 → 向量化 → 镜头段 → 渲染成片），带时间戳与步骤标签；
- **素材库**：已导入的转场/特效/贴纸，带预览。

终端里跑 `analyze` / `render` 的同时浏览器开 `view`，就能看到 AI 干活全程（SSE 实时推送）。

## 素材库说明

- 支持视频（mp4/mov/webm…）、图片（jpg/png/webp…）、音频（mp3/wav…）；
- **剪映等工具的素材**：把其素材目录整个交给 `asset import -r` 批量收编即可——里面的视频/图片素材（转场视频、贴纸、特效纹理）可直接用；
- 剪映的专有**特效模板/转场包格式**无法直接解析，请先在剪映里导出/渲染成视频或图片再导入；
- 素材入库时自动生成预览帧并参与向量检索（音频不参与视觉检索）。

## 向量后端

| 后端 | 能力 | 依赖 |
|------|------|------|
| `hash`（默认） | 相似/去重/镜头切换/以图搜 | 无，离线 |
| `clip` | 以上 + **文本查询**（"火焰转场"） | `uv sync --extra clip`（torch+transformers） |

同一工作区里的帧/素材按入库后端检索；文本查询需 clip。

## 工作区结构

```
cutlens-ws/
├─ cutlens.sqlite   # 视频/帧/事件/素材元数据
├─ frames/<vid>/    # 抽帧 jpg（也是过程界面缩略图）
├─ vectors/         # 帧向量 .npy + assets/ 素材向量
├─ sheets/          # 拼图故事板 jpg + 章级故事板清单 .json（缓存复用；一张 ≈ 一帧读图成本）；repeats --sheet 候选联系表 repeats_*.jpg（≤5 候选；无候选不写）
├─ mattes/<id>/     # 任意物体抠像蒙版缓存：alpha.mp4（灰度 alpha）+ manifest.json + preview.jpg（最多 6 行三列核验拼图）+ 可选 preview.mp4（动态预览）；第 15 批图片输入存 alpha.png + cutout.png（RGBA PNG）+ preview.jpg + manifest.json
├─ plans/           # plan 快照（第 11 批）：latest.json 指针 + snapshots/<sha256>.json（内容寻址，同内容幂等）
├─ outputs/         # 第 13 批：超全局输出预算的完整输出落盘（显式 -w 时；无 -w 落 ~/.cache/cutlens/outputs，CUTLENS_OUTPUT_DIR 可覆盖）
└─ assets/          # 导入的素材文件 + 预览
```

## 开发

```powershell
uv run ruff check --fix src tests && uv run ruff format src tests
uv run ty check
uv run pytest
```
