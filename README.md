# cutlens — 给 AI Agent 当手的剪辑 CLI

## 唯一目标（2026-12-24 用户定调）

> 做一个能够让 AI Agent 好用的 CLI。作为 AI 的手来剪视频，并且在保质量、保速度的情况下，还要比正常把一堆视频导给 AI 的方案所消耗的 token 更低。

三条同时成立才算达标（验收口径 v0，待实测后锁定）：

- **token 更低**：同素材、同意图，`R = cutlens 实际消耗 ÷ 直接喂视频基线`，基线 `B(S) = Σ源时长(秒) × 1fps × 800 token/帧`（同素材口径，不再用固定 30 分钟线）。硬底线 `R_meas < 1`；目标 `≤ 0.25`；同工作区复剪新增 token `≤ 0.02 × B`。同时报估算上界 `R_est` 与实测 `R_meas`，成绩只认实测。
- **质量不降**：成片过 `lint` R1~R6 + `flow-check` 无红线 + 剪点落拍 + 时长符合意图（±10%）；并与同素材「直接喂视频」成片做盲评非劣（≥3 对素材 × ≥3 位评委，4 维 5 分制）。
- **速度不降**：全程墙钟 `T_total`（分析+理解+导演轮次+渲染+返工+等待）≤ 同素材直接喂视频的 `T_base`；机器段 `analyze+render ≤ 0.15 × 素材时长`；同工作区复剪出片 `≤ 60s`。

现状（诚实声明）：`bill` 已按同素材基线 + 视觉/文本/ASR 分项重算（内容账估算上界，不是实测账单）；`scorecard` 可只读重建耗时与场记覆盖。仍缺：质量盲评、速度基线 `T_base`（同素材直接喂视频）、实测 token 台账 `R_meas`——验收成绩只认 `R_meas`。

**一句话说清**：你说一句话（"剪成 30 秒高燃"），AI（MiMo 在对话里当导演）用 cutlens 当手读懂素材、写剪辑计划、渲染成片；每一步在过程界面里看得见。

## 核心理念

- **AI = 对话里的 MiMo，cutlens = 它的手**：抽帧/向量/找素材/渲染是工具，剪辑决策由大模型（MiMo）做，没有独立的 LLM 进程。
- **给 AI Agent 用**：核心命令都有 `--json`（带 `schema_version`，stdout 只吐数据）；`prep` 多源一条龙入库；`render --dry-run` 先预检不写文件；`lint` 退出码 0 通过 / 3 不通过；每次工具调用都是一次往返，往返越少、输出越瘦，真账越省。
- **像素只读一次，决策只读镜头表**——帧向量化入索引后，先用向量/变化曲线告诉 AI「哪些画面变了、哪些重复或没怎么变」，AI 只读该读的帧与 `shots` 的结构化文本（时间码/镜头段/重复候选/素材清单），不逐帧全读（成本设计核心）。
- **过程透明**：AI 的每一步（探测→抽帧→向量化→切段→插转场→成片）都写入事件流，浏览器实时看。
- **素材给 AI 用**：剪映等来源的转场/特效/贴纸入素材库，AI 剪辑时按计划插入成片。

## 安装

需要 [ffmpeg](https://ffmpeg.org/) 在 PATH 中（`ffmpeg -version` 可验证）。

```powershell
cd <cutlens 仓库目录>
uv sync
```

Agent 技能（让 AI 助手按 cutlens 流程工作）：仓库内置 `skills\cutlens\`（`SKILL.md` + `locales\`）。安装时把整个 `skills\cutlens\` 复制到用户技能目录 `~\.config\mimocode\skills\cutlens\`（或项目内 `.mimocode\skills\cutlens\`），新会话即可识别。`SKILL.md` 是给 Agent 的操作说明（读图纪律、工作流与命令表），`README.md` 是给人的安装与参考文档。

**抠蒙版扩展（`matte` 命令）**：需要 ONNX Runtime + tokenizers，按需安装：

```powershell
uv sync --extra matte   # Windows 装 onnxruntime-directml（GPU），其他平台装 onnxruntime（CPU）
```

首次使用会自动下载并 sha256 校验模型到 `~/.cache/cutlens/models/`（可用 `CUTLENS_MODEL_DIR` 换目录、`CUTLENS_MODEL_ENDPOINT` 换镜像）；模型权重不进仓库/wheel。只跑自动主体（不传 `--target`）只需 ISNet（约 88MB）；传 `--target` 还会下载 CLIPSeg（约 545MB，CPU 推理）。

## 快速开始（AI 剪辑闭环）

> 示例里 `<你的视频.mp4>` 是占位符，换成你自己的文件；**每步的 `-w` 必须是同一个工作区**，
> 漏写会落到默认 `cutlens-ws`，看起来像素材丢了。2 小时素材 1fps ≈ 7200 帧、约 300MB 盘，
> 分析约几分钟，中途可以放心断电重跑（幂等）。

```powershell
# 0) 一键流程（推荐先跑这个：分析→节拍→草稿计划（落盘 ws\plan.json）→lint，加 --render 直接出片）
uv run cutlens auto <你的视频.mp4> -w .\ws --render .\auto.mp4

# ——以下为手动分步（进阶）——

# 1) 素材入向量索引（本地免费，只管结构）
uv run cutlens analyze <你的视频.mp4> -w .\ws --fps 1

# 2) 镜头表 + 章级故事板 —— 结构 + 素材清单 + 每章一张拼图（默认生成并缓存）
uv run cutlens shots <你的视频.mp4> -w .\ws --summary
#    --summary 给：章级拼图+清单路径、每镜拼图格区间（#a–#b）/单帧文件名、快切点（前10）；
#    默认先逐章 read_image 读拼图，小字/表情/刀口核验再按单帧名回单帧（帧目录见头部）
#    稳定段/照片流：--stable 加 holds（低动量≥3s；口播/字幕变化用音频起伏门控断开），
#    只加 holds/stable 字段、不改镜头切分与编号；摘要标「估算省读 N 张（估算）」
uv run cutlens shots <你的视频.mp4> -w .\ws --stable --no-storyboard --summary
#    任意区间联系表：--fps/--range 走新联系表（默认 4×4=16 格、格宽≥240px、烧源时间码、长段自动降采样）
uv run cutlens sheet <你的视频.mp4> -w .\ws --range 54-243 --fps 1

# 3) 第一遍（唯一一次）语义理解：AI 读章级拼图（必要时回单帧）+ ASR 转写语音，写场记固化
uv run cutlens audio <你的视频.mp4> -w .\ws           # 按镜头段导出音频供转写
uv run cutlens notes import <你的视频.mp4> .\notes.json -w .\ws
#    之后反复剪辑只翻场记（画面+语音），永不重读视频（省钱核心）

# 4) AI（MiMo）读带场记的镜头表，写剪辑计划 plan.json

# 5) 渲染成片（切段 + 插入转场素材 + 合成）
uv run cutlens render .\plan.json -o .\final.mp4 -w .\ws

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
uv run cutlens sheet <video_id> -w .\ws --chapters     # 单独补/重生成章级故事板（--force 忽略缓存；旧单张用法 --cells 4/8/16）
uv run cutlens render .\plan.json -o .\final.mp4 -w .\ws --dry-run --json  # 预检+吸附预演（原剪点/位移/越界放弃），不写文件
uv run cutlens render .\plan.json -o .\final.mp4 -w .\ws --json            # 真出片（进度/预估走 stderr，stdout 纯 JSON；--quiet 可关进度）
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
  "segments": [
    { "start_t": 0.0, "end_t": 2.0, "reason": "开场", "transition_after": "素材id（可省略）" }
  ],
  "subtitles": { "file": "subs.srt", "style": { "size": 40, "color": "#ffffff", "position": "bottom" } }
}
```

字幕字段是顶层可选的 `subtitles`（兼容单数 `subtitle`），可为 SRT 路径、cue 数组或 `{file, cues, style}` 对象；默认不烧字幕，cue 时间一律是成片输出秒。详见下方「字幕」章。

## 命令

| 命令 | 作用 |
|------|------|
| `auto VIDEO [-r 配方] [--render out] [--json]` | **一键流程**：分析→节拍→草稿计划（写到 `<工作区>/plan.json`）→lint→(出片) |
| `analyze VIDEO [--fps 1] [--embedder hash\|clip] [--json]` | 抽帧、向量化、入索引（结构，免费） |
| `prep VIDEO... [--fps 1] [--audio/--no-audio] [--storyboard/--no-storyboard] [--json]` | **多源一条龙入库**：analyze→节拍→镜头表→章级故事板→音频导出（已入库自动跳过；单源失败不拖垮整批；`--json` 含每源 `storyboards` 路径；预估含快切检测+故事板并显示 `--no-storyboard` 省时） |
| `shots VIDEO [--summary] [--json] [--no-storyboard] [--scene-threshold 0.2] [--stable] [--quiet]` | **镜头表**：默认生成并缓存**章级故事板**（每章一张 4–12 格、单格≥300px、烧时间码；按格数选网格、空位「章尾 END」卡、快切 burst 合并、清晰度选帧、跨段近似去重）；`--summary` 给章级拼图+清单路径、每镜**覆盖格区间** `拼图格#a–#b（N格）` 与单帧文件名、头部快切点（前 10，完整见 `--json scene_cuts_t`；候选刀位参考、不进自动吸附）；带「⚠与Xs重复·可跳过读图」的镜头不用读；`--stable` 只加 `holds`/`stable`（见「成本优化」章），不改镜头切分与编号 |
| `notes import VIDEO notes.json` | **场记固化**（chapter 章摘要 + shot 画面/语音），反复剪辑只查这里 |
| `notes clear VIDEO` | 清场记（重新理解时用） |
| `beats VIDEO [--all] [--json] [--full]` | **节拍表**：音频能量/节拍点/静默段（本地 DSP 零 token；`--all` 全量；`--json` 精简机读，不带包络；`--full` 才连同包络数组） |
| `music inspect SOURCE [--all] [--json]` | **配乐分析**（T26，本地 DSP 零 token）：`SOURCE` 为音频/视频文件路径或已入库素材 id；出 `bpm/bpm_conf(high\|medium\|low\|none)/bpm_conf_score/grid_t(秒/拍)/bar_t/first_beat_t/beat_source(grid\|energy_peaks)/grid_trusted/beats_t/energy_sections[{start,end,level,mean_dbfs}]/loudness{rms_dbfs,peak_dbfs,crest_db}/warnings`。低置信（`LOW_BPM_CONFIDENCE`/`TEMPO_DRIFT`）时 `beats_t` 自动回退能量拍，不把估算当真值；文本只列前 16 个拍点（`--all` 全列）；失败 `--json` 输出 `{schema_version:1,ok:false,error:{code,message,hint}}` 且退出码 1（`SOURCE_NOT_FOUND/NO_AUDIO_STREAM/DECODE_FAILED`） |
| `sheet VIDEO [--cells 4\|8\|16] [--start --end] [--chapters] [--force] [--json] [--quiet]` | **拼图故事板**：多帧拼一张图（烧时间码）；`--chapters` 按章批量出自适应故事板（每章一张、带 `.json` 清单缓存）；`--json` 给路径/清单。**联系表模式**：给 `--fps F` 或 `--range START-END`（分隔符 `- : ~`，可省略首/尾）即启用——默认 4×4=16 格、`--cells 1..36`、格宽≥240px（横 480×270 / 竖 270×480）、烧源时间码、默认范围整段、`requested_fps*span+1 > cells` 时自动均匀降采样（`auto_downsampled:true`、`effective_fps` 保留 `requested_fps`）；写同名 `.json` 清单并返回 `sheet/manifest/range/cells/cols/rows/frame_t/saved_reads(估算)`；非法 fps(须 0<F≤120)/cells/range 报可行动错误；不能与 `--chapters`、`--start/--end` 混用 |
| `read-log PATH... [--kind sheet\|frame\|other] [--json]` | **读图计量**：批量记录 read_image 读过的拼图/单帧（本地 0 token），供 `scorecard` 报真实读图数（拼图/单帧分开） |
| `matte VIDEO [--target "物体描述"\|-t]... [--exclude "要抠掉"\|-x]... [-o out] [--background #RRGGBB\|图片\|视频\|transparent] [--transparent] [--feather N] [--outline W] [--outline-color C] [--ranges "0-2,4-6"] [--hide "1-2"] [--start S] [--end E] [--preview-video] [--mask-out FILE] [--model auto] [--device auto\|dml\|cpu] [--force] [--json] [--quiet]` | **任意物体抠蒙版（AI matte）**：省略 `--target` 自动抠画面主体；`--target` 可重复（多目标取并集）；`--exclude` 可重复（从结果里减掉要抠掉的目标，也可与自动主体搭配）；指定目标定位不到报 `TARGET_NOT_FOUND` 不静默退回自动；多目标中个别找不到给 `TARGET_PARTIAL_MISSING` 警告继续，排除目标找不到给 `EXCLUDE_NOT_FOUND` 警告并忽略。产物缓存 `mattes/<matte_id>/`（灰度 alpha 视频 + manifest + 三列预览拼图最多 6 行：原图/蒙版/棋盘格合成；`--preview-video` 另出棋盘格底动态预览 `preview.mp4`）；`--json` 含 `matte_id/targets/exclude/prompt(s)/coverage/match_count/needs_review/elapsed_s/source_range/preview_video_path/mask_path/preview_path/provider/warnings`，失败是单行 JSON `{ok:false,error:{code,message,hint,candidates?}}`。`-o` 是「一段 plan(matte) → render」的糖：只留目标、其余换 `--background`（默认黑；颜色/图片/视频循环铺底/transparent 透明通道，透明仅 `.mov`/`.webm`）；`--feather` 羽化、`--outline` 描边、`--ranges` 只在某些段抠像（窗外恢复原片）、`--hide` 某些段隐藏目标（显示背景）；`--start/--end` 按需只抠源视频区间（缓存也按需）；`--mask-out` 另存蒙版视频 |
| `render PLAN.json [-o out] [--snap-beats] [--music BGM] [--fps auto] [--fps-compensate\|--no-fps-compensate] [--subtitle FILE]... [--subtitle-text T --subtitle-start S --subtitle-end E]... [--subtitle-font F] [--subtitle-size N] [--subtitle-color C] [--subtitle-outline-color C] [--subtitle-outline N] [--subtitle-shadow N] [--subtitle-position P] [--subtitle-margin-v N] [--subtitle-margin-h N] [--subtitle-box] [--dry-run] [--no-audio-normalize] [--json] [--quiet]` | **成片**：切段+插转场+合成（每段 PTS 归零+末帧兜底，接缝无帧间隙/黑帧跳动）；`--dry-run` 只预检与估算（核源片/越界/转场素材/配乐/字幕+吸附预演，不写任何文件）；`--fps auto` 默认跟主素材（≤30，避免重复帧顿挫）；**帧补偿**：`--fps auto` 默认开（显式 `--fps N` 默认关以保旧行为，可用 `--fps-compensate/--no-fps-compensate` 覆盖）——按成片帧率给每段/转场/黑尾分配整数帧并 `-frames:v N -t N/fps` 精确编码，剪点按累积帧格对齐（每刀请求→实剪偏差 ≤半帧、不随段数累积）；`cuts.json` 升 **schema v3**（见「成本优化」章）；`--music` 混入 BGM（叠加原声/音量/淡入淡出/可替换原声）；有 `--music` 时 `--snap-beats` 改吸配乐节拍（`music inspect` 拍格量化到成片帧格后再吸，低置信回退能量拍）；**默认温和响度均衡**（跨段接缝响度对齐 + 接缝 50ms 音频短淡，只作用原声轨、不压 BGM；`--no-audio-normalize` 关闭）；段可带 `matte`（字符串目标或 `{target?, targets?, exclude?, background?, model?, feather?, outline?, ranges?, hide?}`）→ 渲染前**只读缓存**（整段或覆盖该段的按需范围缓存），缺蒙版/背景非法直接失败并列出已缓存目标与重跑命令（不隐式下载/推理）；透明背景段仅支持单段直出（无转场/fade_out/black_tail/BGM，输出 `.mov`/`.webm`）；**字幕**：`--subtitle` 可重复（.srt，相对当前目录）或 `--subtitle-text/--subtitle-start/--subtitle-end` 单句直给（成片秒），样式 `--subtitle-*` 覆盖 plan.subtitles.style；普通成片与透明/matte 单段直出都支持，详见「字幕」章 |
| `flow-check RENDERED [--plan P] [--recipe 配方] [--json]` | **流畅度体检**：音频跳变/节奏问题，答案先行；报告头显示评分配方，长对白/慢节奏被高燃阈值误判时提示 `--recipe warm-story` 重评（只改评分不改片） |
| `bill [--json]` | **消耗账单 v2**：同素材基线 `R_est`；视觉成本**双口径**：按张估（800/张，偏乐观）与按像素估（拼图像素/单帧像素×800）；文本/ASR 分项（内容账估算上界，非实测，两口径均未标定） |
| `scorecard [--json]` | **只读记分卡**：`R_est` / `R_pixel_est` / `R_meas` 状态、读图计量（`read-log` 记账的拼图/单帧张数与可用数）、analyze·render 耗时、镜头场记与章摘要覆盖 |
| `recipe list/show NAME` | 审美配方卡（高燃/温情/vlog，可覆盖的起点参数） |
| `lint PLAN.json [-r 配方] [--json] [--strict]` | 镜头规范校验（R1 钩子/R2 节奏/R3 密度/R4 转场/R5 渐隐黑/R6 理由/R7 `matte` 字段语法/R8 `subtitles` 语法（给 plan 路径时也读 SRT；重叠 cue 记 warn））；退出码 0 通过 / 3 有 error（`--strict` 下 warn 也算）/ 1 读入失败 |
| `score PLAN.json [-r 配方] [--json]` | 变体对比代理分（人做终审） |
| `polish PLAN.json [-o out] [--json]` | **剪点体检（挪刀看看）**：每刀挪一挪的对比，-o 落刀抛光（零 token） |
| `case save/list` | 案例库：剪成过的计划+「为什么」，按需借参考 |
| `taste` | 口味画像：历次偏好积累（越用越懂你） |
| `search VIDEO [QUERY] [--image P]` | 找帧（clip 后端才能文本搜） |
| `asset import/list/search/rm` | 素材库管理（转场/特效/贴纸） |
| `status [--json]` / `view` | 工作区概览（含下一步提示）/ 过程界面 |

### 给 AI Agent 的约定（机读 / 往返 / 退出码）

- **机读**：支持 `--json` 的命令在 stdout 只输出**一行 JSON**（顶层带 `schema_version`），提示与错误走 stderr；`--dry-run` 也支持 `--json`。
- **退出码**：0 成功；1 应用失败（含 `--dry-run` 预检不过）；2 用法错误（Typer）；3 `lint` 不通过（有 error，或 `--strict` 下有 warn）。
- **推荐最省路径**：`prep a.mp4 b.mp4 … -w ws --json`（一次入库多源，已含章级故事板；预估含快切+故事板并标 `--no-storyboard` 省时）→ `shots <vid> -w ws --summary`（先读每章一张拼图；镜行给拼图格区间+单帧名，小字/表情/刀口核验再回单帧；带「重复·可跳过读图」的不用读）→ 按需看完整 `shots`/`--json` → `notes import` 固化 → 写 plan（快切点仅候选参考）→ `render plan.json --dry-run --json` 预检 → `render --json` → `flow-check --json` / `bill` / `scorecard`。验收试剪读完图后 `read-log <路径...> -w ws` 一条命令记读图数（本地 0 token）。
- **抽帧时间码**：抽取用 `fps=round=up` 对齐真实像素时间（新工作区 meta 打标）；旧工作区读取时按帧间隔自动补半周期，不重抽也能对齐（`shots`/故事板时间码不再偏 0.5s）。
- **读帧闸门**（向量/动量曲线的用途）：本地先算出「哪里变了、哪些重复或变化很少」——`shots` 的动量（趋势/动作峰/静点）与 `⚠重复·可跳过读图` 标注就是给 AI 的读帧预算表，不逐帧全读；但「变化少 ≠ 不重要」，静止特写仍可按需读图，不删信息。
- **token 口径**：`bill`/`scorecard` 报的是**估算上界**（同素材基线、内容账）；真正验收看实测台账 `R_meas`（当前未接入平台 usage，`scorecard` 会显示未接入）。
- **成本优先顺序（第 8 批起）**：① 有 BGM 先 `music inspect <音频> --json`（BPM/置信/拍格/能量段；低置信看 `warnings` 并接受能量拍回退）→ ② 卡点渲染直接用内置帧补偿：`render … --fps auto [--snap-beats]`，之后只读 `cuts.json` 的 `cuts[]/cut_stats/frame_check` 核剪点，**不要再自写帧补偿脚本或二次重渲**（`--fps auto` 默认补偿；显式 `--fps N` 默认关，可加 `--fps-compensate`）→ ③ 长静帧/照片流先 `shots <vid> --stable --no-storyboard --summary`（一个 hold 只读一张代表帧，`saved_reads` 是估算）→ ④ 长段（如被并成一镜的几十秒到几分钟）先 `sheet <vid> --range START-END --fps F`（默认 16 格/4×4、长段自动降采样；一次读图看全段）→ ⑤ 严格区分估算与实测：`saved_reads`/`cuts_fixed`/`bill` 是估算，`frame_check`/`delta_ms`/`beat_err_ms` 是实测；不要把估算写成实测。

BGM 混入示例：`uv run cutlens render plan.json -o final.mp4 -w .\ws --music bgm.mp3 --music-volume 0.5 --music-fade-in 1 --music-fade-out 1.5 --music-start 0`。
默认**叠加原声**：`--music-volume` 只调 BGM 轨（成片原声不动），淡出锚定成片结尾；加 `--music-replace` 则只用 BGM 替换原声（`--music-volume` 仍生效）；BGM 不够长时尾部静音补齐、不循环；`--music` 也接受 `asset import -k music` 的素材 id。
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
- 未做/边界：未重跑独库全流程 AI 重剪，因此「轮次/读图/token 降 30%」是依据审计权重的估算而非实测对照；`music inspect` 对 5 首真实电影感 BGM 得到 2 首 medium（104.0/113.3 BPM）、3 首 low 回退能量拍并告警（不冒充高置信）；`--stable` 对鼓点/强音乐也会因音频起伏断链（保守）；`--fields/--slim` 通用裁剪未做，本轮以 `--summary`/`--json` 紧凑字段与联系表替代。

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
- `--dry-run` 按最终画布/成片时长走同一套排版与告警，不写任何文件；`cuts.json` 的 `subtitles` 记录 `schema_version/count/rendered/range{start,end}/files/style/cues/warnings`；`render --json` 的 `subtitles` 输出 `count/rendered/range/files/style/warnings`；文本预检也有「字幕：…」与告警行。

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

给 AI Agent 用的语义接口（**没有框选/坐标/画笔**）。典型场景：视频里把水果/花/相框单独抠出来，其余消失或换成别的背景。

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
- **模型与设备**：ISNet（imgly/isnet-general-onnx，MIT；ISNet/DIS Apache-2.0）通用物体／CLIPSeg（CIDAS/clipseg-rd64-refined，Apache-2.0）文本定位。Windows `onnxruntime-directml`（GPU，实测 ISNet 约 0.03s/帧推理；CLIPSeg 固定 CPU 约 0.4s/关键帧 @2fps 定位）；无 GPU 时自动回退 CPU（ISNet 约 1.2s/帧，慢但可用）。`--device auto|dml|cpu` 可强制；`--model auto` 目前只有 ISNet 通用物体一个后端（不接人像专用模型）。`--preview-video` 输出无音频 H.264（宽≤480，≤15fps，棋盘格底 + 当前目标规格的 alpha）。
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
├─ sheets/          # 拼图故事板 jpg + 章级故事板清单 .json（缓存复用；一张 ≈ 一帧读图成本）
├─ mattes/<id>/     # 任意物体抠像蒙版缓存：alpha.mp4（灰度 alpha）+ manifest.json + preview.jpg（最多 6 行三列核验拼图）+ 可选 preview.mp4（动态预览）
└─ assets/          # 导入的素材文件 + 预览
```

## 开发

```powershell
uv run ruff check --fix src tests && uv run ruff format src tests
uv run ty check
uv run pytest
```
