# 可商用 / CC0 配乐与音效来源（按需核对许可）

> **重要**：本仓库不内置音频。下列站点提供 CC0/公版或开放许可的配乐/音效，但**每个条目的许可由上传者设定，下载时必须逐条核对**（License、作者、可否商用、是否要署名、是否禁止改编）。下载时保存许可页/截图与署名信息留档（许可可能变更）。
>
> **不要扒版权曲**：不从流媒体/短视频/影视/游戏抽音频；来源站开放≠站内全 CC0。CC BY-NC（禁止商用）、CC BY-ND（禁止改编）、Unknown 的素材，商用一律弃用。
>
> **双层版权**：词曲版权与录音版权可能分离，CC0/CC 标注常只覆盖上传者有权许可的一层；对白、采样、翻唱、影视原声别想当然当可商用。

## 推荐来源（优先 CC0 / 公版）

| 来源 | 许可/要点 |
|---|---|
| **Openverse**（openverse.org） | 可筛 CC0/Public Domain Mark，聚合多站；进原始来源页复核作者/许可/文件一致；CC BY 要署名，SA 注意相同方式共享，NC/ND 避开 |
| **Wikimedia Commons** | 大量 PD/CC0，也有 CC BY/SA；以文件页 Licensing 为准；商用优先 CC0/PD |
| **Free Music Archive** | 可筛许可，含 CC0/CC BY；多曲为 CC BY-NC-ND，须逐曲过滤 |
| **Freesound** | 必须启用 CC0 过滤（默认混 CC BY/NC）；读 sound 页说明与署名要求 |
| **Internet Archive** | 条目级 License/Rights 不一，逐条看；老录音确认录音本身已进公版；防转载版权曲 |
| **ccMixter** | CC0/CC BY 等混音伴奏；避开 NC，注意 SA，核对采样来源清单 |
| **Musopen** | 公版古典乐录音/乐谱（部分需注册或单独许可）；以下载页标注为准 |
| **Pixabay Music / Sound Effects** | Pixabay Content License（非 CC0）：免费可商用，但不得单独转售/再分发原文件等；以当前条款为准 |

## 需特别留意（非 CC0，或限制较多）

| 来源 | 许可现状/说明 |
|---|---|
| **Incompetech**（Kevin MacLeod） | CC BY 4.0 为主：可商用但**必须按要求署名** |
| **BBC Sound Effects** | BBC RemArc：仅非商用（个人/教育/研究），商用换源 |
| **YouTube Audio Library 等** | 平台条款含署名/货币化限制，读清再用 |
| **网盘/素材站转载包** | 来源不明、无追溯许可，商用高风险，不要用 |

## 下载与核对清单

1. **记录来源**：URL、平台、上传者/作者、曲名/音效名、下载日期。
2. **记录许可**：许可全名与版本（`CC0 1.0`、`Public Domain Mark 1.0`、`CC BY 4.0`、`Pixabay Content License`），保存许可页或截图。
3. **检查是否允许**：商用、修改/剪切/混音、是否署名（CC BY 按作者要求署名，成片简介/片尾/文档写清）、是否要求相同方式共享（SA）、是否禁止衍生（ND）、是否仅非商用（NC）。
4. **确认文件一致**：标题/作者/时长与许可页对应，不用第三方转载的“无署名版”。
5. **成片留存**：项目里留 `sources.json`/`LICENSES.txt`（路径、URL、作者、许可、署名文本），交付商用片时把署名一起交出。

## 下载后接入 cutlens

```bash
# 1) 配乐先本地分析（BPM/拍格/响度，0 token）
uv run --no-sync python -m cutlens music inspect .\music\bgm.mp3 --json

# 2) 直接当文件用（--music 接受音频/视频路径）
uv run --no-sync python -m cutlens render plan.json -o final.mp4 -w .\ws --music .\music\bgm.mp3 --music-volume auto --snap-beats

# 3) 或导入素材库（-k music），之后用 asset_id 引用
uv run --no-sync python -m cutlens asset import .\music\bgm.mp3 -k music -t "bgm,cc0" -w .\ws
uv run --no-sync python -m cutlens render plan.json -o final.mp4 -w .\ws --music <asset_id> --music-volume auto --music-duck-db 6
```

- `--music-volume auto`：ebur128 实测——叠加对齐「原声−8 LU」，`--music-replace` 对齐 -16 LUFS（原声无音轨/静音按 -16 LUFS 记 `auto_fallback`）；默认同时开 `--music-duck`（默认 8 dB）。显式数值（默认 `0.5`）默认不开 duck，需要时加 `--music-duck`。
- `--music-duck/--no-music-duck`：按原声短时 RMS 包络生成 BGM 增益自动化（非侧链压缩），有声段目标 `--music-duck-db`（0..30 默认 8，0=不压），**实测压低≈标称**（cuts.json 记 `duck_effective_db`）；`--music-replace` 时 duck 跳过并记 `duck_skipped_reason`。
- `--target-lufs N`（默认关，-60..0）：混音/替换都适用，真峰值 ≤-1.0 dBTP；受真峰值限幅可能达不到目标（`hit_target`/`residual_lu`/`warning`），实测写入 cuts.json `audio` 块。
- `--music-replace`：只用 BGM 替换原声，音量参数仍生效。
- 音效/短音频同样可 `asset import -k music` 或直接引用；`music inspect` 对纯音/鼓点/静音给 `warnings`，`bpm_conf=low` 回退能量拍别当真值。
- 先 `lint`/`render --dry-run --json` 预演（dry-run 估算 LUFS/duck，不写出片）；推荐一次成片 `render plan.json -o out.mp4 -w ws --preflight --verify --json --brief`；以实际 `cuts.json.music`/`audio` 块为准。
- 许可核对是使用者责任：cutlens 只负责混音与卡点，不判断版权。
