# 可商用 / CC0 配乐与音效来源（按需核对许可）

> **重要**：本仓库不内置任何音频文件。下列站点提供 CC0 / 公版或明确开放许可的配乐与音效，但**每个具体条目的许可由上传者/作者设定，必须在下载时逐条核对**（页面上的 License / 许可协议、作者、是否允许商用、是否要求署名、是否禁止改编）。许可不是永久不变：下载时保存一份许可页面/截图与作者署名信息，随素材留档。
>
> **不要直接扒版权曲**：不要从流媒体/短视频/影视/游戏里抽音频当 BGM 或音效，也不要把「来源站是开放平台」误当成「站内所有内容都 CC0」。遇到 CC BY-NC（禁止商用）、CC BY-ND（禁止改编）、Unknown 或来源不明的内容，商用成片一律弃用。
>
> **注意双层版权**：一首曲子可能同时有「词曲版权」与「录音版权」，CC0/CC 标注通常只覆盖上传者有权许可的那一层；对白、采样、翻唱、影视原声类素材不要想当然当作可商用。

## 推荐来源（优先 CC0 / 公版）

| 来源 | 可筛选/可用的开放许可 | 核对要点 |
|---|---|---|
| **Openverse**（openverse.org，音频搜索；API `api.openverse.org`） | 许可筛选支持 **CC0**、Public Domain Mark；聚合多站点音频 | 聚合站只负责索引，点进原始来源页复核作者、许可版本与下载文件是否一致；CC BY 要署名、CC BY-SA 注意相同方式共享、NC/ND 商用避开 |
| **Wikimedia Commons**（commons.wikimedia.org 音频） | 大量 **Public Domain / CC0** 音频，也有 CC BY / CC BY-SA | 每个文件页的「Licensing」段落为准；公版也要看作者逝世/首次发表年份等说明；CC BY-SA 的成片分发可能触发相同方式共享，商用更推荐 CC0/PD |
| **Free Music Archive**（freemusicarchive.org） | 可按许可筛选，含 **CC0** 与 CC BY 等 | 站内很多曲目是 CC BY-NC-ND（禁商用/禁改编），必须逐曲过滤；下载页确认许可版本与署名格式 |
| **Freesound**（freesound.org） | 搜索过滤器可选 **Creative Commons 0** | 必须启用 CC0 过滤（默认混有 CC BY、CC BY-NC 等）；音效常含多人采样链，读 sound 页说明与署名；CC BY 需按要求署名 |
| **Internet Archive**（archive.org） | 公版录音、公共领域/开放许可 netlabels、CC 授权音频 | 条目级 `License`/`Rights` 字段不一，逐条看说明；老录音需确认录音本身已进入公版；避免把转载的版权曲当公版 |
| **ccMixter**（ccmixter.org） | CC0 / CC BY 等混音与伴奏 | 逐条看许可；CC BY-NC 商用避开，CC BY-SA 注意共享条款；核对采样来源清单 |
| **Musopen**（musopen.org） | 公版古典乐录音/乐谱（部分需注册或单独许可） | 公版仅指原作；具体录音是否 PD/CC0 看下载页标注；免费账号与授权范围可能不同 |
| **Pixabay Music / Sound Effects**（pixabay.com） | **Pixabay Content License**：免费可商用（**非 CC0**，有自己的条款） | 受 Pixabay 条款约束：不得单独转售/再分发音频本身、不得用于竞争性素材库等；下载页确认当前条款；成片可使用，但不要把原文件当素材包再发布 |

## 需特别留意（不是 CC0，或限制较多）

| 来源 | 许可现状 | 说明 |
|---|---|---|
| **Incompetech**（Kevin MacLeod） | CC BY 4.0 为主 | 可商用但**必须署名**（按页面要求格式）；不属 CC0 |
| **BBC Sound Effects**（bbcsfx.ac.uk） | BBC RemArc 许可 | 仅个人/教育/研究等**非商用**用途，商用不要用；商用请换 CC0/明确可商用来源 |
| **YouTube Audio Library / 各家创作者音乐库** | 按平台条款，含署名/货币化限制 | 不同平台条款与账号资格不同，下载前读清；不要想当然当 CC0 |
| **拼多多/网盘/素材站转载包** | 来源不明 | 多半没有可追溯许可，商用高风险，不要用 |

## 下载与核对清单

1. **记录来源**：页面 URL、平台名、上传者/作者、曲名/音效名、下载日期。
2. **记录许可**：许可全名与版本（如 `CC0 1.0`、`Public Domain Mark 1.0`、`CC BY 4.0`、`Pixabay Content License`），保存许可页或截图。
3. **检查是否允许**：商用、修改/剪切/混音、是否需要署名（CC BY 必须按作者要求署名；成片简介/片尾/说明文档写清）、是否要求相同方式共享（SA）、是否禁止衍生（ND）、是否仅非商用（NC）。
4. **确认文件一致**：下载文件的标题/作者/时长与许可页对应，不用第三方转载的「无署名版本」。
5. **成片留存**：在项目里留一份 `sources.json`/`LICENSES.txt`（文件路径、来源 URL、作者、许可、署名文本），方便交付与复核；交付商用片时把需要的署名一起交出去。

## 下载后如何接入 cutlens

```powershell
# 1) 配乐先本地分析（BPM/置信/拍格/能量段/响度，0 token）
uv run cutlens music inspect .\music\bgm.mp3 --json

# 2) 直接当文件用（--music 接受音频/视频路径）
uv run cutlens render plan.json -o final.mp4 -w .\ws --music .\music\bgm.mp3 --music-volume auto --snap-beats

# 3) 或者导入素材库（-k music），之后用素材 id 引用
uv run cutlens asset import .\music\bgm.mp3 -k music -t "bgm,cc0" -w .\ws
uv run cutlens music inspect <asset_id> --json
uv run cutlens render plan.json -o final.mp4 -w .\ws --music <asset_id> --music-volume auto --music-duck-db 6
```

- `--music-volume auto`：实测 LUFS——叠加模式 BGM 比原声低 8 LU，`--music-replace` 对齐 -16 LUFS；默认同时开启 `--music-duck`（原声作侧链压低 BGM，默认 8 dB）。显式写数值音量（默认 `0.5`）保持旧行为且默认不开 duck，需要时加 `--music-duck`。
- 若只想用 BGM 替换原声：`--music-replace`（此时 duck 自动跳过并在 cuts.json 记录 `duck_skipped_reason`）。
- 音效/短音频同样可用 `asset import -k music` 归类或直接放在素材目录用 `asset import` 管理；`music inspect` 对纯音/鼓点/静音会给出对应 `warnings`，先看告警再决定是否 `--snap-beats`。
- 配乐先 `lint`/`render --dry-run --json` 预演（`--dry-run` 会按源段估算原声与 BGM LUFS、是否 duck，不写出片）；成片以实际 render 的 `cuts.json.music` 为准。
- 许可核对是使用者的责任：cutlens 只负责混音与卡点，不判断音频版权。
