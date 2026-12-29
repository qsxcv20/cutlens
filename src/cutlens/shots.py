"""镜头表：把向量索引摊成便宜的结构化文本，供 AI（MiMo）决策。

这是成本设计的核心接口——像素只读一次，决策阶段只读这张表。
分层：章节（章摘要）→ 镜头段（场记行）→ 按需补帧。
相似度全部走 O(n·(W+s)) 流式计算，2 小时素材不爆内存。
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from cutlens.assets import list_assets
from cutlens.index import FrameIndex
from cutlens.motion import continuity, envelope_from_vectors, shot_motion
from cutlens.notes import get_chapter_notes, get_notes
from cutlens.progress import Progress
from cutlens.scenes import DEFAULT_SCENE_THRESHOLD, get_scene_cuts
from cutlens.sheet import make_chapter_storyboards
from cutlens.workspace import Workspace

# 稳定段（hold）阈值：宁严勿宽——真实场景里固定机位口播/字幕变化靠音频门控和动量上限挡住
STABLE_MAX_DIFF = 0.03  # 相邻帧动量 1-cos 上限（照片流慢推 ≤0.03 也并）
STABLE_MIN_SEC = 3.0  # 最短持续时长
STABLE_STILL_MAX = 0.005  # 段均值动量 ≤ 它标 still，否则标 slow
SPEECH_ACTIVE_DBFS = -42.0  # 音频窗口 RMS 高于它才可能是人声活动
SPEECH_MOD_STD_DB = 2.5  # 1s 内 50ms 窗 dB 标准差 ≥ 它 → 语音样起伏（口播/字幕一变即断）
AUDIO_WIN_SEC = 0.05


def _audio_unstable_times(
    src: str,
    *,
    speech_dbfs: float = SPEECH_ACTIVE_DBFS,
    mod_std_db: float = SPEECH_MOD_STD_DB,
    win_sec: float = AUDIO_WIN_SEC,
) -> tuple[bool, list[float]]:
    """返回 (是否有可解码音轨, 语音样起伏的时刻列表)。

    说话/口播在 50ms 窗 RMS 上有明显音节起伏（1s 内 dB 标准差大）；稳定环境声/BGM 的
    起伏小。把这类时刻作为「内容变化点」断掉 hold，避免把固定机位口播误并成静帧。
    """
    try:
        from cutlens.beats import SR, _load_pcm
    except ImportError:  # pragma: no cover - 模块导入失败按无音频处理
        return False, []
    try:
        pcm = _load_pcm(src)
    except RuntimeError:
        return False, []
    if pcm.size == 0:
        return True, []
    win = max(1, int(SR * win_sec))
    n = pcm.size // win
    if n < 1:
        return True, []
    rms = np.sqrt(
        np.mean(pcm[: n * win].reshape(n, win).astype(np.float64) ** 2, axis=1)
    )
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    k = max(2, round(1.0 / win_sec))  # 约 1s 平滑窗
    unstable: list[float] = []
    for i in range(n):
        lo = max(0, i - k // 2)
        hi = min(n, lo + k)
        lo = max(0, hi - k)
        if float(db[i]) > speech_dbfs and float(db[lo:hi].std()) >= mod_std_db:
            unstable.append(round((i + 0.5) * win_sec, 3))
    return True, unstable


def detect_stable_holds(
    frames: list[Any],
    vectors: np.ndarray,
    *,
    max_diff: float = STABLE_MAX_DIFF,
    min_sec: float = STABLE_MIN_SEC,
    unstable_audio_t: list[float] | None = None,
) -> list[dict[str, Any]]:
    """从帧向量序列检低动量持续 ≥min_sec 的稳定段（hold）。

    纯观测：动量 = 1 - cos(相邻帧向量)；链接稳定需动量 ≤max_diff 且区间内无语音样
    音频起伏（unstable_audio_t）。不修改镜头切分/shot index，只返回覆盖在镜头上的 hold。
    """
    n = len(frames)
    if n < 2:
        return []
    times = [float(f.t) for f in frames]
    m = envelope_from_vectors(vectors)
    unstable = np.asarray(sorted(unstable_audio_t or []), dtype=np.float64)
    stable = np.zeros(n, dtype=bool)
    stable[0] = True
    for i in range(1, n):
        if float(m[i]) > max_diff:
            continue
        if unstable.size:
            j0 = int(np.searchsorted(unstable, times[i - 1], side="left"))
            if j0 < unstable.size and float(unstable[j0]) < times[i]:
                continue
        stable[i] = True
    holds: list[dict[str, Any]] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and stable[j + 1]:
            j += 1
        if j > i and times[j] - times[i] >= min_sec - 1e-9:
            seg_m = m[i + 1 : j + 1]
            mean_diff = float(seg_m.mean())
            max_seg = float(seg_m.max())
            frames_n = j - i + 1
            holds.append(
                {
                    "index": len(holds) + 1,
                    "start_t": round(times[i], 3),
                    "end_t": round(times[j], 3),
                    "duration": round(times[j] - times[i], 3),
                    "frames": frames_n,
                    "rep_frame_t": round(times[i], 3),
                    "rep_frame": str(frames[i].path.name),
                    "rep_frame_path": str(frames[i].path),
                    "mean_diff": round(mean_diff, 5),
                    "max_diff": round(max_seg, 5),
                    "kind": "still" if mean_diff <= STABLE_STILL_MAX else "slow",
                    "saved_reads": max(0, frames_n - 1),
                }
            )
        i = j + 1
    return holds


def build_shot_table(
    ws: Workspace,
    video_id: str,
    *,
    cluster_threshold: float = 0.90,
    boundary_threshold: float = 0.5,
    dedup_threshold: float = 0.985,
    dedup_window: int = 64,
    chapter_max_sec: float = 180.0,
    build_storyboards: bool = False,
    scene_threshold: float = DEFAULT_SCENE_THRESHOLD,
    storyboard_cells: int | None = None,
    force_storyboards: bool = False,
    progress: Progress | None = None,
    stable: bool = False,
    stable_max_diff: float = STABLE_MAX_DIFF,
    stable_min_sec: float = STABLE_MIN_SEC,
) -> dict[str, Any]:
    index = FrameIndex(ws)
    video = index.get_video(video_id)
    if video is None:
        raise KeyError(f"视频未入索引：{video_id}（先运行 cutlens analyze）")
    frames_dir = ws.frames_path(video_id).resolve()
    frames = index.frames(video_id)
    vectors = index.load_vectors(video_id)
    n = len(frames)
    if n == 0:
        return {
            "schema_version": 1,
            "video_id": video_id,
            "name": str(video["name"]),
            "duration": float(video["duration"]),
            "frame_count": 0,
            "embedder": str(video["embedder"]),
            "frames_dir": str(frames_dir),
            "shots": [],
            "chapters": [],
            "scene_boundaries_t": [],
            "duplicate_candidates": [],
            "assets": [],
            "scene_cuts_t": [],
            "storyboards": [],
            "storyboard_errors": [],
            **(
                {
                    "holds": [],
                    "stable": {
                        "params": {
                            "max_diff": stable_max_diff,
                            "min_sec": stable_min_sec,
                            "still_max": STABLE_STILL_MAX,
                            "audio_checked": False,
                            "speech_active_dbfs": SPEECH_ACTIVE_DBFS,
                            "speech_mod_std_db": SPEECH_MOD_STD_DB,
                            "audio_win_sec": AUDIO_WIN_SEC,
                        },
                        "hold_count": 0,
                        "hold_seconds": 0.0,
                        "frames": 0,
                        "saved_reads": 0,
                        "saved_reads_estimated": True,
                    },
                }
                if stable
                else {}
            ),
        }

    scene_cuts_t: list[float] = []
    if progress is not None:
        progress.update("快切检测（scene）…", force=True)
    try:
        scene_cuts_t = get_scene_cuts(ws, video_id, threshold=scene_threshold)
    except (OSError, ValueError, RuntimeError):
        scene_cuts_t = []

    # ---- O(n) 镜头聚类（与段首相似度）+ 相邻相似度 ----
    consec = np.ones(n, dtype=np.float32)
    shots: list[dict[str, Any]] = []
    shot_start_idx: list[int] = []
    shot_reps: list[np.ndarray] = []
    start = 0
    for i in range(1, n + 1):
        consec[i - 1] = float(vectors[i - 1] @ vectors[i - 2]) if i >= 2 else 1.0
        new_shot = i == n or float(vectors[i] @ vectors[start]) < cluster_threshold
        if new_shot:
            idx = len(shots) + 1
            shots.append(
                {
                    "index": idx,
                    "start_t": frames[start].t,
                    "end_t": frames[i - 1].t,
                    "frames": i - start,
                    "rep_frame": frames[start].path.name,
                    "note": "",
                    "audio": "",
                    "chapter": 0,
                }
            )
            shot_start_idx.append(start)
            shot_reps.append(vectors[start].copy())
            start = i

    # 出点修正：end_t = 下一段起点（末镜=片长）——停在末采样点会系统性偏短（剪辑师#3）
    for k in range(len(shots) - 1):
        shots[k]["end_t"] = shots[k + 1]["start_t"]
    if shots:
        shots[-1]["end_t"] = float(video["duration"])
        # 旧库迁移时首帧真实时刻可能是半周期（0.5s）：区间仍从 0 起覆盖全片
        shots[0]["start_t"] = 0.0

    for s in shots:
        s["subcuts_t"] = [
            round(float(c), 3)
            for c in scene_cuts_t
            if s["start_t"] + 0.05 < c < s["end_t"] - 0.05
        ]

    boundaries = [frames[i].t for i in range(1, n) if consec[i] < boundary_threshold]
    boundary_set = set(np.round(boundaries, 3))

    # ---- 动量层（"函数"的工程形态）：已观测信号包络，只出离散字段 ----
    times = [f.t for f in frames]
    for k, s in enumerate(shots):
        a = shot_start_idx[k]
        b = (shot_start_idx[k + 1] - 1) if k + 1 < len(shot_start_idx) else n - 1
        s["motion"] = shot_motion(vectors, times, a, b)
        s["splice"] = (
            continuity(vectors, b, shot_start_idx[k + 1])
            if k + 1 < len(shot_start_idx)
            else None
        )

    # ---- O(n·(W+s)) 重复候选：局部窗口 + 更早镜头的代表帧 ----
    dup_mark: dict[int, int] = {}
    for i in range(n):
        best_j, best_s = -1, dedup_threshold
        lo = max(0, i - dedup_window - 1)
        for j in range(lo, i - 1):
            s = float(vectors[i] @ vectors[j])
            if s > best_s:
                best_s, best_j = s, j
        for si, sidx in enumerate(shot_start_idx):
            if sidx >= i - 1:
                break
            s = float(vectors[i] @ shot_reps[si])
            if s > best_s:
                best_s, best_j = s, sidx
        if best_j >= 0:
            dup_mark[i] = best_j

    duplicates: list[dict[str, Any]] = []
    i = 0
    while i < n:
        if i in dup_mark:
            j = i
            src = dup_mark[i]
            while j + 1 in dup_mark and dup_mark[j + 1] == src:
                j += 1
            duplicates.append(
                {
                    "start_t": frames[i].t,
                    "end_t": frames[j].t,
                    "source_t": frames[src].t,
                    "score": float(vectors[i] @ vectors[src]),
                }
            )
            i = j + 1
        else:
            i += 1

    # ---- 章节：镜头切换点开新章；超长章强制再分 ----
    chapters: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []

    def _flush() -> None:
        if not cur:
            return
        ci = len(chapters) + 1
        for s in cur:
            s["chapter"] = ci
        chapters.append(
            {
                "index": ci,
                "start_t": cur[0]["start_t"],
                "end_t": cur[-1]["end_t"],
                "shot_from": cur[0]["index"],
                "shot_to": cur[-1]["index"],
                "summary": "",
            }
        )

    for s in shots:
        opens = (round(s["start_t"], 3) in boundary_set and bool(cur)) or (
            bool(cur) and (s["end_t"] - cur[0]["start_t"]) > chapter_max_sec
        )
        if opens:
            _flush()
            cur = []
        cur.append(s)
    _flush()

    # 读帧闸门：镜头起点落在重复段里 → 标出「与哪一秒重复·可跳过读图」
    dup_spans = [(d["start_t"], d["end_t"], d["source_t"]) for d in duplicates]
    for s in shots:
        s["rep_frame_path"] = str(frames_dir / str(s["rep_frame"]))
        s["rep_frame_t"] = round(float(s["start_t"]), 3)
        s["dup_of_t"] = None
        for a, b, src_t in dup_spans:
            if a - 1e-6 <= s["start_t"] <= b + 1e-6:
                s["dup_of_t"] = round(float(src_t), 3)
                break

    summaries = {c.chapter_index: c.text for c in get_chapter_notes(ws, video_id)}
    for c in chapters:
        c["summary"] = summaries.get(c["index"], "")

    notes_by_shot = {nt.shot_index: nt for nt in get_notes(ws, video_id)}
    for k, s in enumerate(shots):
        s["rep_frame_t"] = round(float(frames[shot_start_idx[k]].t), 3)
        nt = notes_by_shot.get(s["index"])
        if nt:
            s["note"] = nt.text
            s["audio"] = nt.audio

    assets = [
        {"id": a.id, "kind": a.kind, "name": a.name, "tags": a.tags}
        for a in list_assets(ws)
    ]

    storyboards: list[dict[str, Any]] = []
    storyboard_errors: list[dict[str, Any]] = []
    if build_storyboards and chapters:
        made = make_chapter_storyboards(
            ws,
            video_id,
            chapters,
            scene_cuts_t,
            cells=storyboard_cells,
            force=force_storyboards,
            on_progress=(
                (lambda msg: progress.update(msg, force=True))
                if progress is not None
                else None
            ),
        )
        storyboards = list(made["storyboards"])
        storyboard_errors = list(made["storyboard_errors"])
        by_chapter = {int(b["chapter"]): b for b in storyboards}
        for c in chapters:
            b = by_chapter.get(int(c["index"]))
            if b is None:
                continue
            c["sheet_path"] = str(b["path"])
            c["sheet_manifest"] = str(b["manifest"])
            c["sheet_cells"] = int(b["cells"])
        for s in shots:
            b = by_chapter.get(int(s.get("chapter") or 0))
            if b is None:
                continue
            bframes = b.get("frames") or []
            if not bframes:
                continue
            start_t = float(s["start_t"])
            end_t = float(s["end_t"])
            # 只认镜 [start, end) 内真实采样的格；镜内无格时不回退到邻近/镜外格
            inside = [
                fr
                for fr in bframes
                if start_t - 1e-6 <= float(fr["t"]) < end_t - 1e-6
            ]
            cells_sorted = sorted(int(fr["cell"]) for fr in inside)
            if cells_sorted:
                best = min(
                    inside,
                    key=lambda fr: abs(float(fr["t"]) - start_t),
                )
                s["sheet_cells"] = cells_sorted
                s["sheet_cell"] = cells_sorted[0]
                s["sheet_cell_t"] = round(float(best["t"]), 3)
            else:
                s["sheet_cells"] = []
                s["sheet_cell"] = None

    result: dict[str, Any] = {
        "schema_version": 1,
        "video_id": video_id,
        "name": str(video["name"]),
        "duration": float(video["duration"]),
        "frame_count": n,
        "embedder": str(video["embedder"]),
        "frames_dir": str(frames_dir),
        "shots": shots,
        "chapters": chapters,
        "scene_boundaries_t": boundaries,
        "scene_cuts_t": scene_cuts_t,
        "duplicate_candidates": duplicates,
        "assets": assets,
        "storyboards": storyboards,
        "storyboard_errors": storyboard_errors,
    }
    if stable:
        audio_checked, unstable_t = _audio_unstable_times(str(video["path"]))
        holds = detect_stable_holds(
            frames,
            vectors,
            max_diff=stable_max_diff,
            min_sec=stable_min_sec,
            unstable_audio_t=unstable_t,
        )
        result["holds"] = holds
        result["stable"] = {
            "params": {
                "max_diff": stable_max_diff,
                "min_sec": stable_min_sec,
                "still_max": STABLE_STILL_MAX,
                "audio_checked": audio_checked,
                "speech_active_dbfs": SPEECH_ACTIVE_DBFS,
                "speech_mod_std_db": SPEECH_MOD_STD_DB,
                "audio_win_sec": AUDIO_WIN_SEC,
            },
            "hold_count": len(holds),
            "hold_seconds": round(sum(h["duration"] for h in holds), 3),
            "frames": sum(h["frames"] for h in holds),
            "saved_reads": sum(h["saved_reads"] for h in holds),
            "saved_reads_estimated": True,
        }
    return result


def _cuts_brief(cuts: list[float], limit: int = 60) -> str:
    if not cuts:
        return "（无）"
    shown = "、".join(f"{float(t):.2f}s" for t in cuts[:limit])
    if len(cuts) > limit:
        shown += f"…（共 {len(cuts)} 个）"
    return shown


def _cells_text(cells: object) -> str:
    vals = [int(c) for c in cells] if isinstance(cells, (list, tuple)) else []
    if not vals:
        return ""
    if len(vals) == 1:
        return f"#{vals[0]}"
    if vals == list(range(vals[0], vals[-1] + 1)):
        return f"#{vals[0]}–#{vals[-1]}（{len(vals)}格）"
    return "#" + "、#".join(str(v) for v in vals) + f"（{len(vals)}格）"


def format_shot_table_md(table: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# 镜头表 {table['name']}（video_id={table['video_id']}）",
        f"时长 {table['duration']:.1f}s · {table['frame_count']} 帧 · embedder={table['embedder']}",
        f"帧目录：{table.get('frames_dir', '')}",
        f"快切点（场景检测，刀位参考）：{_cuts_brief(table.get('scene_cuts_t') or [])}",
        "",
        "## 章节（先读这里定位，再下钻镜头）",
    ]
    for c in table.get("chapters", []):
        dur = c["end_t"] - c["start_t"]
        summary = c.get("summary") or ""
        lines.append(
            f"- 章{c['index']}  {c['start_t']:7.2f}s ~ {c['end_t']:7.2f}s（{dur:.1f}s，镜头 #{c['shot_from']}~#{c['shot_to']}）"
        )
        if summary:
            lines.append(f"    摘要：{summary}")
        else:
            lines.append("    摘要：（待写）")
        if c.get("sheet_path"):
            lines.append(
                f"    故事板（{c.get('sheet_cells', '?')} 格，格内烧时间码）：{c['sheet_path']}"
            )
            if c.get("sheet_manifest"):
                lines.append(f"    清单：{c['sheet_manifest']}")
    lines.append("")
    lines.append("## 镜头段")
    folded: list[dict[str, Any]] = []
    for s in table["shots"]:
        dur = s["end_t"] - s["start_t"]
        if folded and dur < 0.3:
            prev = folded[-1]
            prev["end_t"] = s["end_t"]
            prev["frames"] += s["frames"]
            frag = []
            if s.get("note"):
                frag.append(s["note"])
            if s.get("audio"):
                frag.append(f"语音：{s['audio']}")
            if frag:
                prev["note"] = (prev.get("note") or "") + "／碎片：" + "；".join(frag)
            # 占位行原位挂在前镜名下——行序与 # 号必须对应（产品返工#4）
            prev.setdefault("_fold_marks", []).append(
                f"- #{s['index']}〔碎片并入 #{prev['index']}〕"
            )
            continue
        folded.append(dict(s))
    for s in folded:
        dur = s["end_t"] - s["start_t"]
        note = s.get("note") or ""
        audio = s.get("audio") or ""
        mo = s.get("motion") or {}
        dyn = f"  动量{mo.get('trend', '→')}"
        if mo.get("peaks_t"):
            dyn += f" 峰{mo['peaks_t'][0]:.2f}s"
        if mo.get("zeros_t"):
            dyn += f" 静点{mo['zeros_t'][0]:.2f}s"
        sp = s.get("splice")
        if sp is not None and sp < 0.5:
            dyn += f"  ⚠接缝{sp:.2f}"
        if s.get("dup_of_t") is not None:
            dyn += f"  ⚠与{s['dup_of_t']:.2f}s重复·可跳过读图"
        rep_t = float(s.get("rep_frame_t", s.get("start_t", 0.0)) or 0.0)
        cell_txt = _cells_text(s.get("sheet_cells"))
        sheet_tag = f"  拼图格{cell_txt}" if cell_txt else ""
        lines.append(
            f"- #{s['index']}〔章{s.get('chapter', '?')}〕 {s['start_t']:7.2f}s ~ {s['end_t']:7.2f}s（{dur:.1f}s，{s['frames']} 帧，代表帧 {s['rep_frame']} @ {rep_t:.1f}s）{dyn}{sheet_tag}"
        )
        if note:
            lines.append(f"    场记：{note}")
        else:
            lines.append(
                "    场记：（缺——第一遍读代表帧后用 cutlens notes import 写入）"
            )
        if audio:
            lines.append(f"    语音：{audio}")
        lines.extend(s.get("_fold_marks", []))
    st = table.get("stable")
    holds = table.get("holds") or []
    if isinstance(st, dict):
        lines.append("")
        lines.append(
            f"## 稳定段 hold（{st['hold_count']} 段 · {st['hold_seconds']:.1f}s · "
            f"估算省读 {st['saved_reads']} 张；max_diff={st['params']['max_diff']} "
            f"min_sec={st['params']['min_sec']}）"
        )
        for h in holds[:20]:
            lines.append(
                f"- hold#{h['index']} {h['start_t']:.2f}~{h['end_t']:.2f}s"
                f"（{h['duration']:.1f}s，{h['frames']} 帧，{h['kind']}，"
                f"mean={h['mean_diff']:.4f}）代表帧：{h['rep_frame']} @ {h['rep_frame_t']:.2f}s"
            )
        if len(holds) > 20:
            lines.append(f"（仅列前 20 段，共 {len(holds)} 段）")
    lines.append("")
    lines.append("## 镜头切换点")
    lines.append(
        "、".join(f"{t:.2f}s" for t in table["scene_boundaries_t"])
        if table["scene_boundaries_t"]
        else "（无）"
    )
    lines.append("")
    lines.append("## 重复候选（建议删）")
    if table["duplicate_candidates"]:
        for d in table["duplicate_candidates"]:
            lines.append(
                f"- {d['start_t']:.2f}s ~ {d['end_t']:.2f}s 与 {d['source_t']:.2f}s 重复（相似度 {d['score']:.3f}）"
            )
    else:
        lines.append("（无）")
    lines.append("")
    lines.append("## 可用素材")
    if table["assets"]:
        for a in table["assets"]:
            tags = ",".join(a["tags"]) if a["tags"] else "-"
            lines.append(f"- [{a['kind']}] {a['name']}（{a['id']}，tags={tags}）")
    else:
        lines.append("（空，可用 cutlens asset import 导入转场/特效）")
    return "\n".join(lines)


def format_shot_table_summary(table: dict[str, Any]) -> str:
    """瘦身速览：章摘要 + 一行一镜（场记只留 16 字首句，语音只留 ♪ 标记）。

    默认先读章级拼图（每章一张、4–12 格、烧时间码）；镜行给覆盖的拼图格区间与
    单帧文件名（在头部帧目录下），要全文场记/语音/动量就换完整镜头表。
    """
    cuts = list(table.get("scene_cuts_t") or [])
    cut_line = _cuts_brief(cuts, limit=10)
    if len(cuts) > 10:
        cut_line += "；完整列表见 --json 的 scene_cuts_t"
    lines = [
        f"# 镜头速览 {table['name']}（video_id={table['video_id']}）",
        (
            f"时长 {table['duration']:.1f}s · {table['frame_count']} 帧 · "
            f"{len(table['shots'])} 镜 · 快切点 {len(cuts)} 个 · "
            f"帧目录：{table.get('frames_dir', '')}"
        ),
        f"快切点（场景检测，候选刀位参考，非自动刀位）：{cut_line}",
        (
            "图例：♪语音 · ⚠重复可不读图 · 拼图格#k=章内第k格（#a–#b=多格）"
            " · 清单=拼图同名.json · 帧=头部帧目录下单帧 · "
            "故事板默认生成/缓存（--no-storyboard 可关）"
        ),
        "",
        "## 章节（先读每章拼图：格内烧时间码；小字/表情/刀口核验再回单帧）",
    ]
    for c in table.get("chapters", []):
        dur = c["end_t"] - c["start_t"]
        summary = c.get("summary") or "（待写）"
        lines.append(
            f"- 章{c['index']} {c['start_t']:.2f}~{c['end_t']:.2f}s（{dur:.1f}s，"
            f"镜头 #{c['shot_from']}~#{c['shot_to']}）摘要：{summary}"
        )
        if c.get("sheet_path"):
            lines.append(
                f"  拼图（{c.get('sheet_cells', '?')} 格）：{c['sheet_path']}"
            )
    st = table.get("stable")
    holds = table.get("holds") or []
    if isinstance(st, dict):
        lines += ["", "## 稳定段 hold（低动量持续，可只读代表帧；不改镜头编号）"]
        lines.append(
            f"共 {st['hold_count']} 段（{st['hold_seconds']:.1f}s，覆盖 {st['frames']} 帧）"
            f"→ 各并 1 张；估算省读 {st['saved_reads']} 张（估算值；"
            f"参数 max_diff={st['params']['max_diff']} min_sec={st['params']['min_sec']}）"
        )
        shown_h = holds[:12]
        for h in shown_h:
            lines.append(
                f"- hold#{h['index']} {h['start_t']:.2f}~{h['end_t']:.2f}s"
                f"（{h['duration']:.1f}s，{h['frames']} 帧，{h['kind']}，"
                f"均值 {h['mean_diff']:.4f}）代表帧 t={h['rep_frame_t']:.2f}s：{h['rep_frame']}"
            )
        if len(holds) > len(shown_h):
            lines.append(
                f"（仅列前 {len(shown_h)} 段，共 {len(holds)} 段；完整见 --json 的 holds）"
            )
        if st["params"].get("audio_checked") is False:
            lines.append("（无可用音轨：未做口播/人声门控）")
    lines += ["", "## 镜头速览（一行一镜）"]

    def _clip(text: str, limit: int) -> str:
        clean = " ".join(text.split())
        return clean if len(clean) <= limit else clean[:limit] + "…"

    for s in table["shots"]:
        dur = s["end_t"] - s["start_t"]
        row = (
            f"- #{s['index']}〔章{s.get('chapter', '?')}〕 "
            f"{s['start_t']:.2f}~{s['end_t']:.2f}s（{dur:.1f}s）"
        )
        note = str(s.get("note") or "").strip()
        audio = str(s.get("audio") or "").strip()
        if note:
            row += f" {_clip(note, 16)}"
            if audio:
                row += " ｜♪"
        elif audio:
            row += f" ♪{_clip(audio, 16)}"
        cell_txt = _cells_text(s.get("sheet_cells"))
        if cell_txt:
            row += f" ｜拼图格{cell_txt}"
            rep_name = str(s.get("rep_frame") or "").strip()
            if rep_name:
                row += f"｜帧：{rep_name}"
        else:
            rep = str(s.get("rep_frame_path") or "").strip()
            if rep:
                row += f" ｜帧：{rep}"
        if s.get("dup_of_t") is not None:
            row += f" ｜⚠与{s['dup_of_t']:.2f}s重复·可跳过读图"
        lines.append(row)
    lines += ["", "## 重复候选（读图可跳过）"]
    dup_count = len(table["duplicate_candidates"])
    flagged = [
        int(s["index"])
        for s in table["shots"]
        if s.get("dup_of_t") is not None
    ]
    if dup_count:
        flagged_txt = (
            "；镜行已标 ⚠：" + "、".join(f"#{i}" for i in flagged[:20])
            + (f"…共{len(flagged)}镜" if len(flagged) > 20 else "")
            if flagged
            else "；当前没有镜起点落在重复段内（逐条见完整 shots）"
        )
        lines.append(
            f"（{dup_count} 段重复候选{flagged_txt}；带「⚠重复·可跳过读图」的镜头不用读）"
        )
    else:
        lines.append("（无）")
    return "\n".join(lines)


# ── --brief 紧凑版：4 视频也压在默认输出预算内（1500 字符/视频左右）──────

SHOTS_BRIEF_SHOT_FIELDS = [
    "start_t",
    "end_t",
    "trend",
    "motion_rms",
    "note",
    "dup_of_t",
    "sheet_cells",
]
_SHOTS_BRIEF_LEVELS: tuple[tuple[int, int, int, int, int, bool], ...] = (
    # (max_shots, max_cuts, max_chapters, note_clip, summary_clip, keep_meta)
    (40, 30, 12, 16, 48, True),
    (24, 20, 8, 16, 32, True),
    (16, 12, 6, 12, 24, True),
    (12, 8, 4, 0, 0, True),
    (8, 4, 3, 0, 0, True),
    (4, 2, 2, 0, 0, False),
    (2, 0, 1, 0, 0, False),
    (0, 0, 0, 0, 0, False),
)


def _brief_clip(text: Any, limit: int) -> str:
    value = "" if text is None else " ".join(str(text).split())
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + "…"


def _brief_cells(cells: Any) -> str | None:
    vals = [int(c) for c in cells] if isinstance(cells, (list, tuple)) else []
    if not vals:
        return None
    if len(vals) > 1 and vals == list(range(vals[0], vals[-1] + 1)):
        return f"{vals[0]}-{vals[-1]}"
    return ",".join(str(v) for v in vals)


def _brief_shot(shot: dict[str, Any], *, note_clip: int) -> list[Any]:
    motion = shot.get("motion") or {}
    trend = str(motion.get("trend") or "→")
    rms_raw = motion.get("rms")
    rms = round(float(rms_raw), 3) if isinstance(rms_raw, (int, float)) else None
    note_txt = ""
    if note_clip > 0:
        note = _brief_clip(shot.get("note"), note_clip)
        audio = _brief_clip(shot.get("audio"), note_clip)
        if note:
            note_txt = note + ("♪" if audio else "")
        elif audio:
            note_txt = "♪" + audio
    dup = shot.get("dup_of_t")
    return [
        round(float(shot.get("start_t") or 0.0), 2),
        round(float(shot.get("end_t") or 0.0), 2),
        trend,
        rms,
        note_txt or None,
        round(float(dup), 2) if isinstance(dup, (int, float)) else None,
        _brief_cells(shot.get("sheet_cells")),
    ]


def build_shots_brief(table: dict[str, Any], *, level: int = 0) -> dict[str, Any]:
    """单视频精简镜头表：video_id/时长/镜头数/每镜起止+动量/快切点/章拼图路径。"""
    max_shots, max_cuts, max_chapters, note_clip, summary_clip, keep_meta = (
        _SHOTS_BRIEF_LEVELS[min(max(0, level), len(_SHOTS_BRIEF_LEVELS) - 1)]
    )
    shots = list(table.get("shots") or [])
    out: dict[str, Any] = {"video_id": table.get("video_id")}
    if keep_meta and table.get("name"):
        out["name"] = _brief_clip(table.get("name"), 60)
    out["duration"] = round(float(table.get("duration") or 0.0), 2)
    if keep_meta and table.get("frame_count") is not None:
        out["frame_count"] = int(table["frame_count"])
    out["shot_count"] = len(shots)
    shown = shots[:max_shots]
    out["shot_fields"] = list(SHOTS_BRIEF_SHOT_FIELDS)
    out["shots"] = [_brief_shot(shot, note_clip=note_clip) for shot in shown]
    if len(shown) < len(shots):
        out["shots_omitted"] = len(shots) - len(shown)
    cuts = list(table.get("scene_cuts_t") or [])
    out["scene_cuts_count"] = len(cuts)
    out["scene_cuts_t"] = [round(float(c), 2) for c in cuts[:max_cuts]]
    if len(cuts) > max_cuts:
        out["scene_cuts_omitted"] = len(cuts) - max_cuts
    chapters = list(table.get("chapters") or [])
    brief_chapters: list[dict[str, Any]] = []
    for chapter in chapters[:max_chapters]:
        entry: dict[str, Any] = {
            "index": chapter.get("index"),
            "start_t": round(float(chapter.get("start_t") or 0.0), 2),
            "end_t": round(float(chapter.get("end_t") or 0.0), 2),
            "shot_from": chapter.get("shot_from"),
            "shot_to": chapter.get("shot_to"),
        }
        if chapter.get("sheet_path"):
            entry["sheet_path"] = str(chapter["sheet_path"])
            if chapter.get("sheet_cells") is not None:
                entry["sheet_cells"] = int(chapter["sheet_cells"])
        if summary_clip > 0 and chapter.get("summary"):
            entry["summary"] = _brief_clip(chapter["summary"], summary_clip)
        brief_chapters.append(entry)
    out["chapters"] = brief_chapters
    if len(chapters) > len(brief_chapters):
        out["chapters_omitted"] = len(chapters) - len(brief_chapters)
    stable = table.get("stable")
    if isinstance(stable, dict):
        out["hold_count"] = int(stable.get("hold_count") or 0)
    return out


def _shots_brief_target(max_chars: int | None) -> int:
    target = max_chars if isinstance(max_chars, int) and max_chars > 0 else 6000
    return max(200, target - 2)


def _compact_json_len(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def build_shots_brief_payload(
    table: dict[str, Any], *, max_chars: int | None = None
) -> dict[str, Any]:
    """单视频 --json --brief：逐级收缩直到符合预算（默认 6000 字符）。"""
    target = _shots_brief_target(max_chars)
    last: dict[str, Any] = {}
    for level in range(len(_SHOTS_BRIEF_LEVELS)):
        payload = {
            "schema_version": 1,
            "ok": True,
            **build_shots_brief(table, level=level),
        }
        last = payload
        if _compact_json_len(payload) + 1 <= target:
            return payload
    return last


def build_shots_batch_brief_payload(
    results: list[dict[str, Any]], *, max_chars: int | None = None
) -> dict[str, Any]:
    """批量 --json --brief：保留批量信封，results 每项换成精简镜头表。"""
    target = _shots_brief_target(max_chars)
    succeeded = sum(1 for item in results if item.get("ok"))
    failed = len(results) - succeeded
    last: dict[str, Any] = {}
    for level in range(len(_SHOTS_BRIEF_LEVELS)):
        items: list[dict[str, Any]] = []
        for item in results:
            if item.get("ok") and isinstance(item.get("table"), dict):
                brief = build_shots_brief(item["table"], level=level)
                video_id = brief.pop("video_id")
                items.append({"video_id": video_id, "ok": True, **brief})
            else:
                entry: dict[str, Any] = {"video": item.get("video"), "ok": False}
                if item.get("error") is not None:
                    entry["error"] = item["error"]
                items.append(entry)
        payload: dict[str, Any] = {
            "schema_version": 1,
            "ok": failed == 0,
            "count": len(results),
            "succeeded": succeeded,
            "failed": failed,
            "results": items,
        }
        last = payload
        if _compact_json_len(payload) + 1 <= target:
            return payload
    return last


def _shots_brief_text_lines(table: dict[str, Any], *, level: int = 0) -> list[str]:
    brief = build_shots_brief(table, level=level)
    video_id = brief.get("video_id")
    title = brief.get("name") or video_id
    lines = [f"# 简表 {title}（video_id={video_id}）"]
    meta = (
        f"时长 {brief['duration']:.2f}s · {brief['shot_count']} 镜 · "
        f"快切 {brief['scene_cuts_count']} 个"
    )
    if "hold_count" in brief:
        meta += f" · 稳定段 {brief['hold_count']}"
    lines.append(meta)
    for chapter in brief.get("chapters") or []:
        row = (
            f"章{chapter.get('index')} "
            f"{float(chapter.get('start_t') or 0):.2f}~"
            f"{float(chapter.get('end_t') or 0):.2f}s "
            f"镜#{chapter.get('shot_from')}~#{chapter.get('shot_to')}"
        )
        if chapter.get("sheet_path"):
            cells = (
                f"({chapter.get('sheet_cells')}格)"
                if chapter.get("sheet_cells")
                else ""
            )
            row += f" 拼图{cells}: {chapter['sheet_path']}"
        if chapter.get("summary"):
            row += f" 摘要：{chapter['summary']}"
        lines.append(row)
    if brief.get("chapters_omitted"):
        lines.append(f"（另有 {brief['chapters_omitted']} 章未列出）")
    for index, shot in enumerate(brief.get("shots") or [], start=1):
        start, end, trend, rms, note, dup, cells = shot
        row = f"  #{index} {float(start):.2f}~{float(end):.2f}s {trend}"
        if rms is not None:
            row += f" rms={rms}"
        if cells:
            row += f" 格{cells}"
        if note:
            row += f" {note}"
        if dup is not None:
            row += f" ⚠与{float(dup):.2f}s重复"
        lines.append(row)
    if brief.get("shots_omitted"):
        lines.append(
            f"  …（其余 {brief['shots_omitted']} 镜未列出，用 --json --brief 或完整镜头表）"
        )
    if brief.get("scene_cuts_count"):
        cuts = brief.get("scene_cuts_t") or []
        cut_txt = "、".join(f"{float(t):.2f}s" for t in cuts) if cuts else "（略）"
        if brief.get("scene_cuts_omitted"):
            cut_txt += f"…共 {brief['scene_cuts_count']} 个"
        lines.append(f"快切点：{cut_txt}")
    return lines


def format_shots_brief_text(table: dict[str, Any], *, level: int = 0) -> str:
    return "\n".join(_shots_brief_text_lines(table, level=level))


def format_shots_brief_text_fit(
    table: dict[str, Any], *, max_chars: int | None = None
) -> str:
    target = _shots_brief_target(max_chars)
    last = ""
    for level in range(len(_SHOTS_BRIEF_LEVELS)):
        last = format_shots_brief_text(table, level=level)
        if len(last) + 1 <= target:
            return last
    return last


def format_shots_batch_brief_text(
    results: list[dict[str, Any]], *, level: int = 0
) -> str:
    blocks: list[str] = []
    for item in results:
        if item.get("ok") and isinstance(item.get("table"), dict):
            block = "\n".join(_shots_brief_text_lines(item["table"], level=level))
            blocks.append(f"===== {item.get('video_id')} =====\n{block}")
        else:
            error = item.get("error")
            message = (
                error.get("message")
                if isinstance(error, dict)
                else str(error or "未知错误")
            )
            blocks.append(
                f"===== {item.get('video')}（失败）=====\n导出失败：{message}"
            )
    return "\n\n".join(blocks)


def format_shots_batch_brief_text_fit(
    results: list[dict[str, Any]], *, max_chars: int | None = None
) -> str:
    target = _shots_brief_target(max_chars)
    last = ""
    for level in range(len(_SHOTS_BRIEF_LEVELS)):
        last = format_shots_batch_brief_text(results, level=level)
        if len(last) + 1 <= target:
            return last
    return last


def shot_table_json(table: dict[str, Any], *, pretty: bool = False) -> str:
    """机读输出：默认紧凑单行（省上下文）；pretty=True 才缩进。"""
    if pretty:
        return json.dumps(table, ensure_ascii=False, indent=2)
    return json.dumps(table, ensure_ascii=False, separators=(",", ":"))
