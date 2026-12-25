---
name: cutlens
description: 'Use cutlens as the agent-friendly video-editing CLI — the AI Agent is the director and cutlens is its hands: index footage into a vector frame/asset library, use vectors and change curves to skip duplicate or little-changed frames and tell the AI which frames actually changed, export a cheap shot table for decisions, freeze first-pass understanding into notes, write an edit plan (segments + transitions from imported assets), render the final MP4, and show the whole process in a local UI. Goal: lower token cost than feeding videos straight to the AI, without giving up quality or speed. Trigger when the user wants to edit or cut footage into a final video (剪视频/剪成XX/自动剪辑/出成片), find moments in footage (找镜头), import transitions or effects or sticker assets (素材/转场/特效导入), transcribe speech into notes (语音转写/场记), or watch the AI editing process (过程界面/剪辑过程). The AI director is this conversation (MiMo): decisions are made here from the shot table; cutlens has no LLM of its own.'
---

# cutlens — 给 AI Agent 当手的剪辑 CLI（MiMo 当导演）

> **唯一目标**：做一个能够让 AI Agent 好用的 CLI。作为 AI 的手来剪视频，并且在保质量、保速度的情况下，还要比正常把一堆视频导给 AI 的方案所消耗的 token 更低。
> 省 token 的顺序：本地先算（向量/变化曲线筛掉重复和少变化的画面，AI 只读该读的帧）→ 少往返（能一条命令做的别拆多步）→ 输出瘦身（长报告别整段贴）。

用户给素材和一句话意图（如"剪成 30 秒高燃"），**你（MiMo）就是决策的大模型**：读镜头表 →
写剪辑计划 → 调 cutlens 渲染成片。cutlens 没有独立 LLM 进程，决策就在本对话里完成。

## 运行方式

在 cutlens 仓库根目录（含 `pyproject.toml` 的目录）执行：

```powershell
uv run cutlens <命令> -w <工作区>
```

需要 PATH 里有 ffmpeg。同一素材的多条命令用同一个 `-w` 工作区。视频用路径或 video_id 指认。

## 你（AI 导演）的工作流

1. **入库**：单条 `uv run cutlens analyze 视频.mp4 -w ws --fps 1`；多源/多文件用 **`uv run cutlens prep a.mp4 b.mp4 c.mp4 -w ws --json`**（一条命令做完 analyze+节拍+镜头表+音频导出，13 源从 52 次往返压成 1 次；已入库的自动跳过分析）→ 记下 video_id（本地免费）。
2. **第一遍读懂（唯一一次语义理解，画面 + 语音）**：
   - 画面（**默认先拼图后单帧**，省额度）：先 `uv run cutlens shots video_id -w ws --summary`。速览直接给：**章级故事板路径 + 清单 json**（`拼图（N 格）：...jpg ｜ 清单：...json`，每章一张 4–12 格、单格 ≥300px、格内烧时间码）+ 一行一镜的**拼图格区间**（`拼图格#3–#8（6格）` 表示该镜覆盖这些格；单格时只写 `#k`）+ 每镜**单帧文件名**（在头部帧目录下，核细节用）+ 头部**快切点**（ffmpeg scene 候选刀位参考，**不是自动刀位**，闪白/黑场也会计）与图例。
     ① 先逐章 `read_image` 读拼图（一章一张，看连贯性/顺序/场景变化，不逐张读单帧）——这就是「把要读的图压成一个大章」；`⚠` 重复候选镜头连拼图格一起跳过。
     ② 只有小字/字幕/表情/眨眼/贺卡文字/分屏细节/刀口核验才回**单帧**：用镜行「单帧：frame_xxxxxx.jpg」拼头部帧目录（或 `--json` 的 `rep_frame_path`）；清单 json 有每格时间码。
     `shots` 默认生成并缓存故事板（`ws/sheets/<vid>_ch<章>_<格数>.jpg` + 同名 `.json`；选帧已做快切 burst 合并、清晰度避让、跨段近似去重，空位补「章尾 END」卡；`--no-storyboard` 可关，`--scene-threshold 0.2` 调灵敏度，`--force` 经 `sheet --chapters` 重生成）。`--json` 含 `scene_cuts_t`/每镜 `subcuts_t`/每镜 `sheet_cells`+`sheet_cell`/顶层 `storyboards`（不重复塞路径）。报错/无板时 summary 镜行回退给单帧完整路径。需要全文场记/语音/动量时再看完整 `shots`。这是「向量/动量先告诉你哪里变了、哪里重复」的读帧闸门：不逐帧全读，但「变化少 ≠ 不重要」，要用到的静止特写照样读。验收试剪可批量 `cutlens read-log <读过的拼图/单帧路径...> -w ws` 记账，`scorecard` 统计真实读图数。
      长静帧/照片流加 `--stable`：返回 `holds`/`stable`（相邻帧动量 ≤0.03 持续 ≥3s；口播/字幕变化用音频起伏门控断开；**不改镜头切分与编号**），一个 hold 只读一张代表帧，`saved_reads` 是**估算**的省读张数（摘要/--json 都标估算）。被并成一镜的长区间（几十秒到几分钟）别逐秒抽帧/自制联系表：`cutlens sheet <vid> -w ws --range START-END --fps F`（或只给 `--fps` 默认整段）走联系表模式——默认 4×4=16 格、格宽 ≥240px（横 480×270/竖 270×480）、烧源时间码、长段自动降采样（`auto_downsampled/effective_fps/requested_fps`）、写同名 `.json` 清单；一张图看全段，`saved_reads` 是估算；不能与 `--chapters` 或 `--start/--end` 混用，非法 range/fps/cells 会报中文错误并退出 1。旧 `--cells 4/8/16` 不带 `--fps/--range` 仍是原单张用法。
   - 语音：`uv run cutlens audio video_id -w ws` 按镜头段导出 16kHz wav → 用 **asr_transcribe**
     逐个转写（每段 ≤88s，长段已自动切块，转写后按 shot 拼回）；
   - 固化：把每段的**画面理解 + 语音转写**写成场记（镜头级 + 章级两层）：
   ```json
   {"notes": [
     {"chapter": 1, "start_t": 0.0, "end_t": 60.0, "text": "第一章：女孩递围巾，猫耳嘴硬到脸红"},
     {"shot": 1, "start_t": 0.0, "end_t": 3.0, "text": "女孩递围巾，中景，暖色", "audio": "给你，拿好了"},
     …
   ]}
   ```
   章级条目写 `chapter`（≥1）+ `start_t`/`end_t` + `text`（本章摘要，镜头表显示在章标题下）；镜头级写 `shot`（或 start_t/end_t）+ `text` + 可选 `audio`。
   `uv run cutlens notes import video_id notes.json -w ws` 固化入库。
   **此后反复剪辑只查场记（画面+语音），永不重读视频/音频**——这是省成本的核心（用户明确要求）。
3. **写计划** plan.json（依据 = 带场记的镜头表）：
   ```json
   {
     "video": "video_id",
     "intent": "用户的一句话意图",
     "segments": [
       {"start_t": 0.0, "end_t": 2.0, "reason": "为什么留这段", "transition_after": "素材id或省略"}
     ]
   }
   ```
   决策原则：按用户意图选段（看场记判断内容）；删重复候选段；转场从素材库挑；
   每段写清 reason。改方案就改 plan 重 render，**不用重新理解视频**。
4. **刀位微调（可选）**：`uv run cutlens polish plan.json -o plan2.json -w ws` →「剪点体检」
   报告每刀挪一挪的对比，可落刀成抛光计划（本地零 token；结果是建议，结构段仍以人裁为准）。
5. **出成片**：先预检再渲染（省掉失败重来的往返）：
   - `uv run cutlens render plan.json -o final.mp4 -w ws --dry-run --json` → 看 `ok/errors/warnings/expected_duration/fps`（不写任何文件）；
   - `uv run cutlens render plan.json -o final.mp4 -w ws [--json]` → 报告路径与时长。
   需要 BGM：加 `--music bgm.mp3`（默认**叠加原声**：`--music-volume 0.5` 只调 BGM 轨、`--music-fade-in 1`、`--music-fade-out 1.5` 锚定成片结尾、`--music-start 0` 从音乐第几秒取；`--music-replace` 只用 BGM 替换原声；也可传 `asset import -k music` 的素材 id）。
   帧率默认 `--fps auto`（跟主素材、≥23.976/24 不会被硬拉 30 重复帧顿挫），可显式 `--fps 24/30/N`；有 `--music` 时 `--snap-beats` **改吸配乐节拍**（自动扣 `--music-start` 偏移；先用 `music inspect` 拍格量化到成片帧格再吸，`low` 置信回退能量拍）；节拍全量用 `cutlens beats VIDEO --all`（默认只显示前 80 个）；机读用 `--json`（默认精简不含包络；要包络加 `--full`）；`--snap-beats`/`--snap-motion`/`--music-replace`/`--fps-compensate`/`--no-fps-compensate` 是纯开关不带值。
   **配乐先分析**：`cutlens music inspect bgm.mp3 --json`（本地 DSP 0 token；参数可为音频/视频路径或素材 id）给 `bpm/bpm_conf(high|medium|low|none)/bpm_conf_score/grid_t(秒/拍)/bar_t/first_beat_t/beat_source(grid|energy_peaks)/grid_trusted/beats_t/energy_sections[{start,end,level,mean_dbfs}]/loudness{rms_dbfs,peak_dbfs,crest_db}/warnings`。`bpm_conf=low` 时 `beats_t` 自动回退能量拍并带 `LOW_BPM_CONFIDENCE`（相位漂移大带 `TEMPO_DRIFT`）——不要把低置信 BPM 当真值；文本默认只列前 16 拍（`--all` 全列）。
   **帧补偿内置，别自写脚本重渲**：`--fps auto` 默认开启帧补偿（显式 `--fps N` 默认关以保旧行为，可用 `--fps-compensate/--no-fps-compensate` 覆盖）：按成片帧率给每段/转场/黑尾分配整数帧，编码用 `-frames:v N -t N/fps` 锁帧，剪点按累积帧格对齐（每刀请求→实剪偏差 ≤半帧且不随段数累积，单段时长误差 ≤1 帧）。渲染后只读 `<out>.cuts.json`（schema **v3**，只增不改）：`seams_out`（实际剪点）/`seams_planned`、`cuts[]`（`index/after_part/after_type/segment/requested_t/actual_t/delta_ms/nearest_beat_t/beat_err_ms/comp_fixed`）、`cut_stats`、`cuts_fixed`（补偿相对逐段独立取整改变的刀数）、`parts[].frames/requested_dur/actual_dur/delta_ms`、`frame_check`（ffprobe 逐 part 实测帧数）/`frame_mismatches`、`music_grid`。**`--dry-run --json` 的 `parts/seams_out/seams_planned/cuts/cuts_fixed/cut_stats/music_grid/beats_film/snaps` 与渲染后 cuts.json 逐项相等**，所以可用 dry-run 先看剪点偏差、免抽帧自测；`render --json` 摘要另给 `cuts_file/fps_compensate/cuts_fixed/cut_stats/music_bpm/music_conf`，文本/`format_dry_run` 打一行「剪点：N 刀 · 请求→实剪最大偏差 …ms · 帧补偿开/关（校正 M 处）· 配乐拍点误差最大 …ms」。
   **加字幕（可选，按成片时间轴）**：`--subtitle subs.srt`（`.srt`，可重复，相对当前目录）或 plan 顶层 `"subtitles": "subs.srt"` / `{"file":"subs.srt","cues":[...],"style":{...}}` / `[{"start":0.4,"end":2.2,"text":"一句"}]`（相对 plan 目录），或 CLI 单句 `--subtitle-text "文案" --subtitle-start 0.4 --subtitle-end 2.2`（三个列表个数须一致，可重复）；样式 `--subtitle-font/--subtitle-size/--subtitle-color/--subtitle-outline-color/--subtitle-outline/--subtitle-shadow/--subtitle-position bottom|top|center/--subtitle-margin-v/--subtitle-margin-h/--subtitle-box`（`--subtitle-box` 纯开关只开不关）。cue 的 start/end 一律是**成片秒**（切段/转场/黑尾/BGM 之后，可跨切点连续显示），不是源时间（给的是源时间就错位）。默认白字黑描边、自动字号（横 4.5%/竖 5%×画高）与安全边距（底横 8%/竖 15%、左右 5%）、自动换行（横≤15 字/竖≤11 字，优先标点断行并均衡行长）。`--dry-run` 预检字幕告警（`SUBTITLE_TOO_FAST`>9 字/秒、`SUBTITLE_TOO_MANY_LINES`>2 行、`SUBTITLE_OVERLAP`、`SUBTITLE_OVERFLOW`、`SUBTITLE_FONT_FALLBACK`、`SUBTITLE_GLYPH_MISSING`、`SUBTITLE_OUT_OF_RANGE`/`SUBTITLE_CLAMPED`/`SUBTITLE_TOO_SHORT`），按告警改文案/时间/样式再出片；普通成片与 matte 透明单段直出都支持，出片后抽帧核验中文/描边/位置/不遮关键画面。
5b. **任意物体抠蒙版（可选：只留某个物体、其余消失/换背景）**：
   - 先 `uv run cutlens matte <视频/video_id> -w ws [--target "white flowers on the desk"] --json`（省略 `--target` 抠自动主体；**不要框选/给坐标**，直接写自然语言，英文更准，常见中文词自动转）。默认只下载 ISNet（约 88MB）；传 target 还会用 CLIPSeg 定位（约 545MB，CPU）+ ISNet 精修。可多个 `--target/-t`（并集保留）+ `--exclude/-x`（从结果减去，也可搭配自动主体）。
   - 必须先 `read_image` 看返回的 `preview_path`（原图 | alpha 蒙版 | 棋盘格合成，最多 6 行：首/末/min/max 覆盖 + 均布帧）：确认选对物体、边缘/孔洞/是否漏帧；`warnings` 看 `LOW_COVERAGE`/`TARGET_EMPTY_FRAMES`/`TARGET_AMBIGUOUS`/`TARGET_PARTIAL_MISSING`/`EXCLUDE_NOT_FOUND` 等，`needs_review=true` 要复核，`match_count` 看多候选数量；要看逐帧闪烁用 `--preview-video`（生成 `preview.mp4`，JSON 返回 `preview_video_path`）。指定 target 定位失败会返回 `TARGET_NOT_FOUND`（不静默退回自动主体）→ 换更具体的英文描述再试，别硬编坐标。
   - 出片：`cutlens matte <视频> -w ws --target "..." [-o out.mp4]`。默认其余变黑；`--background` 支持颜色/图片/视频路径（循环铺底）/`transparent`。合成期效果（不重算蒙版）：`--feather 4`（羽化 sigma px）、`--outline 3 --outline-color "#ffcc00"`（描边）、`--ranges "0.5-2.5"`（窗外恢复原片）、`--hide "1.2-1.6"`（窗口内隐藏目标显示背景；相对段起点秒，hide 优先）。透明通道只支持 `-o .mov`（ProRes 4444 alpha）或 `-o .webm`（VP9 alpha），且只能单段直出（无转场/fade_out/black_tail/BGM）；`.mp4` 会明确报 `OUTPUT_INVALID`。按需范围：`--start 2 --end 4` 只抠源视频该段（缓存按范围，`-o` 同范围复用）。`--mask-out mask.mp4` 另存蒙版。
   - 或写进 plan 段：`"matte": "水果"` / `"matte": {"targets": ["花","相框"], "exclude": ["相框"], "background": "#000000", "feather": 4, "outline": {"width": 3, "color": "#ffcc00"}, "ranges": [[0.5,2.5]], "hide": [[1.2,1.6]]}`。`render` **只读缓存**：按目标规格+能覆盖该段的整段/按需范围缓存查找，缺蒙版会提前报错并给 `cutlens matte …` 重跑命令（`--dry-run` 也检查），不会在 render 里下载/推理。产物缓存 `ws/mattes/<matte_id>/{alpha.mp4,manifest.json,preview.jpg[,preview.mp4]}`，换背景/羽化/描边/时段/复剪都不重算。
6. **过程可见**：`uv run cutlens view -w ws`（默认 http://127.0.0.1:8765），把 URL 给用户。

注意：向量/hash 只负责"像不像"的结构（分段/去重/切镜），**意思永远来自场记**；
不要把相似度当内容理解用。

## 其他命令

| 命令 | 用途 |
|------|------|
| `prep VIDEO... [--json] [--no-storyboard]` | **多源一条龙入库**：analyze→节拍→镜头表→章级故事板→音频导出（已入库自动跳过；单源失败不拖垮整批；`--json` 含每源 `storyboards` 路径） |
| `shots VIDEO [--summary] [--json] [--no-storyboard] [--scene-threshold 0.2] [--stable] [--quiet]` | 镜头表/瘦身速览/紧凑 JSON（默认生成并缓存章级拼图；含 `scene_cuts_t`/每镜 `subcuts_t`/每镜 `sheet_cells` 区间/`rep_frame_path`/`dup_of_t`；`--summary` 头部快切点截前 10、章行给拼图+清单路径、镜行给拼图格区间+单帧名）；`--stable` 只加 `holds`（`index/start_t/end_t/duration/frames/rep_frame_t/rep_frame/rep_frame_path/mean_diff/max_diff/kind(still|slow)/saved_reads`）与 `stable{params,hold_count,hold_seconds,frames,saved_reads,saved_reads_estimated:true}`，不改默认切分/编号，默认输出无这些键 |
| `sheet VIDEO [--chapters] [--cells 4\|8\|16] [--force] [--json] [--quiet]` · 联系表模式 `sheet VIDEO [--range START-END] [--fps F] [--cells 1..36] [-o out] [--json]` | 拼图故事板：多帧拼一张（烧时间码）；`--chapters` 按章批量出自适应故事板（4–12 格、按格数选网格、空位 END 卡、burst 合并+清晰度选帧+近似去重）；**给 `--fps` 或 `--range` 即联系表模式**：默认 4×4=16 格、格宽 ≥240px、烧源时间码、超 cells 自动降采样（`auto_downsampled/effective_fps/requested_fps`）、同名 `.json` 清单；`--json` 返回 `sheet/manifest/range/cells/cols/rows/cell/frames[{cell,t,frame_t,source}]/saved_reads(估算)/saved_reads_estimated` |
| `music inspect SOURCE [--all] [--json]` | 配乐分析（本地 DSP 0 token；路径或素材 id）：BPM/置信(`high\|medium\|low\|none`)/拍格/首拍/能量段/响度/拍点；`low` 回退能量拍并带 `LOW_BPM_CONFIDENCE`，漂移大带 `TEMPO_DRIFT`；失败 `--json` 单行 `{ok:false,error:{code,message,hint}}` 且退出码 1 |
| `matte VIDEO [--target "物体" / -t]... [--exclude "要抠掉" / -x]... [-o out] [--background 颜色\|图片\|视频\|transparent] [--transparent] [--feather N] [--outline W] [--outline-color C] [--ranges "0-2,4-6"] [--hide "1-2"] [--start S] [--end E] [--preview-video] [--mask-out FILE] [--model auto] [--device auto\|dml\|cpu] [--force] [--json] [--quiet]` | **任意物体抠蒙版**：省略 target=自动主体；自然语言 target（建议英文，可重复取并集）+ exclude（可重复，减去）；CLIPSeg 关键帧定位 + ISNet 精修，失败帧回退 CLIPSeg；缓存灰度 alpha 蒙版视频+manifest+最多 6 行三列预览拼图（原图/alpha/棋盘格）；`--preview-video` 另出棋盘格底动态预览；`-o` 合成只留目标、其余变背景（默认黑；颜色/图片/视频循环/透明 `.mov`/`.webm`）；`--feather/--outline/--ranges/--hide` 渲染期生效；`--start/--end` 按需范围；`--json` 一行结果（`matte_id/targets/exclude/coverage/warnings/needs_review/match_count/source_range/preview_video_path/mask_path/preview_path`），失败单行 `{ok:false,error:{code,message,hint,candidates?}}`；先装 `uv sync --extra matte` |
| `read-log PATH... [--kind sheet\|frame\|other] [--json]` | **读图计量**：批量记录 read_image 读过的拼图/单帧（本地 0 token；供 `scorecard` 数真实读图数） |
| `beats VIDEO [--all] [--json] [--full]` | 节拍表；`--json` 精简（不带包络）、`--full` 才带包络 |
| `render PLAN.json [--dry-run] [--json] [--fps auto\|N] [--fps-compensate\|--no-fps-compensate] [--music BGM] [--snap-beats] [--music-replace] [--subtitle FILE]... [--subtitle-text T --subtitle-start S --subtitle-end E]... [--subtitle-font/size/color/outline-color/outline/shadow/position/margin-v/margin-h/box]` | 成片 / 预检（不写文件）/ 机读结果；段可带 `matte`（支持 targets/exclude/background/feather/outline/ranges/hide；只读缓存，缺蒙版提前报错并给重跑命令；透明背景仅单段直出 `.mov`/`.webm`）；字幕按成片秒烧录（SRT/内联/CLI 单句，样式可调；普通与透明成片都支持；`--json`/`cuts.json` 的 `subtitles` 含 `count/rendered/range/files/style/warnings`）；帧补偿见工作流 5（cuts v3、dry-run 同源、`--json` 摘要含 `cuts_file/cuts_fixed/cut_stats/music_bpm/music_conf`） |
| `lint PLAN.json [--json] [--strict]` | 镜头规范校验（含 R7 `matte` 字段语法、R8 `subtitles` 语法与重叠 cue warn）；退出码 0 通过 / 3 不通过 / 1 读入失败 |
| `scorecard [--json]` | 只读记分卡：R_est/R_pixel_est、读图计量（read-log 记账的拼图/单帧数）、analyze·render 耗时、抠像耗时台账（`timing.matte_*` / `matte` 段）、场记/章摘要覆盖 |
| `bill [--json]` | 消耗账单 v2：同素材基线 + 视觉双口径（按张估/按像素估）+ 文本/ASR 分项（估算上界，非实测）；含本地抠像耗时台账（`matte` 段，0 token） |
| `flow-check RENDERED [--plan P] [--json]` / `polish PLAN.json [-o out] [--json]` / `score PLAN.json [--json]` / `status [--json]` | 机读结果（`schema_version`）；flow-check 按 `--recipe`（默认 high-energy）判定，报告头显示评分配方，长对白/慢节奏被高燃阈值误判时会提示 `--recipe warm-story` 重评 |
| `notes import VIDEO notes.json` | **场记固化**：第一遍理解写入（镜头级 `shot` + 章级 `chapter` 摘要 + `audio` 语音字段） |
| `notes clear VIDEO` | 清场记（重新理解时用） |
| `audio VIDEO` | 按镜头段导出音频（16kHz wav，ASR 用；无音轨则提示） |
| `search VIDEO [QUERY] [--image P]` | 找帧（clip 后端才能文本搜） |
| `polish PLAN.json [-o out]` | **剪点体检（挪刀看看）**：每刀挪一挪的对比+建议；`-o` 落刀成抛光计划（零 token，结果是建议，人可否决） |
| `asset import PATH [-k transition\|effect\|overlay\|sticker\|music] [-t tags] [-r]` | 素材入库（剪映目录整体 -r 收编） |
| `asset list / asset search [QUERY] [--image P] / asset rm ID` | 素材管理 |
| `status` | 工作区概览（含下一步提示） |

## 约定与坑

- **机读约定**：`--json` 的 stdout **只有一行 JSON**（带 `schema_version`），提示/错误走 stderr；退出码 0 成功 / 1 失败 / 2 用法错误 / 3 `lint` 不通过（`--strict` 下 warn 也算）。长表先 `--summary`，别把整表/全量包络反复贴进上下文。

- **embedder**：默认 `hash` 离线（去重/聚类/以图搜够用）；文本搜画面/素材需 `clip` 后端
  （`uv sync --extra clip`）并用 `--embedder clip` 重新入库。
- **抽帧时间码**：ffmpeg fps 滤镜用 `round=up`（新工作区在 meta 打标）；旧工作区读取时按帧间隔补半周期（不重抽也对齐真实像素）。
- **账口径**：`bill`/`scorecard` 的视觉成本同时给「按张估」与「按像素估（拼图像素/单帧像素×800）」两口径，均未标定；真实视觉计费与实测台账 R_meas 仍需 usage 实测。验收试剪用 `read-log` 记实际读图数（拼图 vs 单帧）。
- **快切点**：仅作候选刀位参考，不进自动吸附。
- **抠蒙版（matte）**：没有框选/坐标/画笔；目标是自然语言（CLIPSeg 只按英文训练，中文常见词自动转，生僻词直接写英文）。`matte` 默认输出缓存+预览，不改变原视频；`-o` 只是「一段 plan(matte) → render」的糖。`matte --json` 失败也 stdout 一行 JSON（`error.code` 如 `TARGET_NOT_FOUND`/`SOURCE_NOT_FOUND`/`MODEL_DOWNLOAD_FAILED`/`PARAM_INVALID`/`OUTPUT_INVALID`/`BACKGROUND_INVALID`/`PREVIEW_VIDEO_FAILED`），退出码 1；定位不到 target 绝不静默改用自动主体（多目标个别找不到是 `TARGET_PARTIAL_MISSING` 警告）。`warnings` 非空时 `needs_review=true`；`match_count` 多候选数量。`--feather/--outline/--ranges/--hide/--background` 是渲染期效果，不重算蒙版；透明导出只 `.mov`（ProRes 4444 alpha）或 `.webm`（VP9 alpha，ffmpeg 解码要 `-c:v libvpx-vp9` 才读出 alpha），只支持单段；WebM/MOV 输出无 alpha 的 `.mp4` 会报错。`bill`/`scorecard` 不把本地抠像算成 token（本地 0 token），但 `matte` 段/`scorecard.timing.matte_*` 记耗时/帧数/模型/设备（`matte_seconds` 扫缓存清单 `elapsed_s` 求和，缓存命中与渲染复用不计；老清单没说 elapsed 记 0）。模型缓存 `~/.cache/cutlens/models/`（`CUTLENS_MODEL_DIR`/`CUTLENS_MODEL_ENDPOINT` 可改；权重不入仓库）。
- **字幕（subtitles）**：只烧录进画面，不产出外挂/软字幕轨；外挂仅 `.srt`（UTF-8/UTF-16/GB18030 自动识别），`.ass` 报 `SUBTITLE_FORMAT_UNSUPPORTED`（样式用 `subtitles.style`）；字段：`font/size/color/outline(stroke)/outline_color/shadow/shadow_color/shadow_opacity/position/margin_v/margin_h/line_height/box/box_color/box_opacity/bold`（`italic` 不支持）。`font` 默认找本机中文字体；未知/缺失字体会回退默认并给 `SUBTITLE_FONT_FALLBACK`，缺字自动换更全字体、仍缺给 `SUBTITLE_GLYPH_MISSING`（所以**不要忽略这些告警直接交片**，换字体或改文案）。`--json` 的 `subtitles.range` 是渲染时间范围，`cuts.json.subtitles.cues` 有逐条起止/行数/文本。错码：`SUBTITLE_NOT_FOUND/PARSE_FAILED/FORMAT_UNSUPPORTED/ENCODING_INVALID/EMPTY/TOO_MANY/INVALID/STYLE_INVALID/FONT_NOT_FOUND/BURN_FAILED`；字幕配置坏在编码前失败，不会写坏成片。不配置字幕时渲染行为与旧版一致。未支持：ASS 透传、逐字动效/花字、从场记/ASR 自动生成 SRT。
- **成本优化新工具（第 8 批）**：① **先本地后读图**：BGM 先 `music inspect`（省 webfetch/手算 BPM）；② **卡点别自写帧补偿**：`render --fps auto` 自带累积帧格补偿，渲染后读 `cuts.json` v3 的 `cuts[]/cut_stats/frame_check` 即可验收（`--dry-run --json` 同源可先看偏差与拍点误差）；`cuts_fixed` 是补偿相对逐段独立取整改变的刀数，`parts[].frames` 是计划帧数、`frame_check[].actual` 是 ffprobe 实测帧数（差 >1 帧会发 `render.frame_mismatch` 警告）；透明单段直出不锁帧（`fps_compensate=false`）。③ **hold 阈值宁严勿宽**：`--stable` 的 `max_diff=0.03/min_sec=3.0`；音轨 50ms 窗 RMS > -42dBFS 且 1s 内 dB 标准差 ≥2.5dB 视为语音样起伏 → 断链（固定机位口播不并；无音轨时 `audio_checked=false`）；参数在 `stable.params` 可追溯。④ **联系表**：`sheet --fps/--range` 默认 16 格（`cells` 1–36）、长段自动降采样并保留 `requested_fps`、末格贴片尾时 `frame_t` 记实际抓帧时刻（≤duration）；`--range` 与 `--start/--end`、`--chapters` 互斥。⑤ **估算≠实测**：`saved_reads`（hold/联系表）、`cuts_fixed`、`bill/scorecard` 是估算（文档/字段标估算）；`frame_check`、`delta_ms`、`beat_err_ms`、输出 duration/fps 是实测；汇报时别混。⑥ 真实素材对照（独库 243s）：`shots --stable` 12 hold/估算省读 39 张、`--summary` 2,138 字符（完整 6,245）；`sheet --range 54-243` 自动降为 16 格 0.079fps、3.9s；真实 1080p 渲染 5 part 实测帧数全等于计划、4 刀最大偏差 15.3ms、配乐吸附末刀误差 -2.5ms；5 首真实 BGM 中 2 首 medium、3 首 low 自动回退能量拍。
- **剪映等专有特效模板**不解析，让用户先导出成视频/图片再 `asset import`。
- ffmpeg 9 移除了 `-vsync`（用 `-fps_mode`）；内部已绕开，改代码别写回。
- PowerShell 探测本地服务用 `curl.exe --noproxy "*"`。
- 汇报成片时给：输出路径、时长、每段剪辑理由（从计划里取），让用户能对上。

## 汇报格式

决策汇报用时间码 + 理由，例如：`0~2s 保留（开场），2~3s 删除（与开头重复），4~5s 保留，
中间插入闪光转场` → `成片 final.mp4 4.0s`。
