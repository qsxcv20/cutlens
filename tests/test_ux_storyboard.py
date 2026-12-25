"""批次 4：读图优化——快切检测 / 章级故事板 / shots 摘要拿路径 / 缓存与账单。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from cutlens.analyze import analyze_video
from cutlens.budget import format_bill, workspace_bill
from cutlens.cli import app
from cutlens.scenes import get_scene_cuts
from cutlens.shots import build_shot_table, format_shot_table_summary
from cutlens.workspace import Workspace

runner = CliRunner()


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr[-600:]


def _invoke(args: Sequence[object]):
    return runner.invoke(app, [str(a) for a in args])


@pytest.fixture(scope="module")
def color_video(tmp_path_factory) -> Path:
    """黑 2.4s + 白 2.4s + 黑 1.2s @24fps，带音轨（快切点在 2.4s / 4.8s）。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    out = tmp_path_factory.mktemp("media") / "bw_cuts.mp4"
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:d=2.4:r=24",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=320x180:d=2.4:r=24",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:d=1.2:r=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=6.0:sample_rate=44100",
            "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "3:a",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-shortest",
            str(out),
        ]
    )
    return out


def _setup_ws(tmp_path: Path, video: Path) -> tuple[Workspace, str]:
    ws = Workspace(tmp_path / "ws").ensure()
    vid = analyze_video(ws, video, fps=1.0, embedder_name="hash")
    return ws, vid


def _near(cuts: list[float], target: float, tol: float = 0.25) -> bool:
    return any(abs(c - target) <= tol for c in cuts)


def test_scene_cuts_detected_and_cached(tmp_path, color_video):
    ws, vid = _setup_ws(tmp_path, color_video)
    cuts = get_scene_cuts(ws, vid, threshold=0.2)
    assert _near(cuts, 2.4) and _near(cuts, 4.8), cuts
    # 缓存命中：记录数不变、源 mtime 不变
    conn = ws.connect()
    try:
        runs = conn.execute("SELECT COUNT(*) FROM scene_cut_runs").fetchone()[0]
        stored = conn.execute("SELECT COUNT(*) FROM scene_cuts").fetchone()[0]
    finally:
        conn.close()
    assert runs == 1 and stored == len(cuts)
    again = get_scene_cuts(ws, vid, threshold=0.2)
    assert again == cuts
    # 阈值变更触发重算（缓存按阈值区分）
    other = get_scene_cuts(ws, vid, threshold=0.8)
    assert isinstance(other, list) and len(other) <= len(cuts)


def test_scene_cuts_missing_source_is_safe(tmp_path, color_video):
    ws = Workspace(tmp_path / "ws").ensure()
    copy = tmp_path / "gone.mp4"
    shutil.copyfile(color_video, copy)
    vid = analyze_video(ws, copy, fps=1.0, embedder_name="hash")
    copy.unlink()
    assert get_scene_cuts(ws, vid) == []
    assert get_scene_cuts(ws, "deadbeef0000") == []
    table = build_shot_table(ws, vid, build_storyboards=True)
    assert table["scene_cuts_t"] == []
    assert isinstance(table["storyboards"], list)
    assert isinstance(table["storyboard_errors"], list)


def test_storyboard_generated_with_fast_cuts_and_reused(tmp_path, color_video):
    ws, vid = _setup_ws(tmp_path, color_video)
    # boundary_threshold=0：不按相似度切章，3 镜合在一章里（贴近真实长素材单章多镜）
    table = build_shot_table(
        ws, vid, boundary_threshold=0.0, build_storyboards=True
    )
    cuts = table["scene_cuts_t"]
    assert _near(cuts, 2.4) and _near(cuts, 4.8), cuts
    assert len(table["shots"]) == 3
    assert any(_near(s["subcuts_t"], 2.4) for s in table["shots"])
    assert any(_near(s["subcuts_t"], 4.8) for s in table["shots"])

    boards = table["storyboards"]
    assert len(boards) == len(table["chapters"]) == 1
    ch = table["chapters"][0]
    board_path = Path(ch["sheet_path"])
    man_path = Path(ch["sheet_manifest"])
    assert board_path.is_file() and man_path.is_file()
    assert ch["sheet_cells"] == 6 and len(boards[0]["frames"]) == 6
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    assert manifest["cells"] == 6 and manifest["cols"] == 3 and manifest["rows"] == 2
    assert manifest["cell_w"] >= 300
    assert manifest["width"] == manifest["cols"] * manifest["cell_w"]
    assert manifest["pose"] == "landscape"
    assert len(manifest["frames"]) == 6
    assert manifest["frames"][0]["label"].startswith("#1  t=")
    for fr in manifest["frames"]:
        assert 0.0 <= fr["t"] <= 6.01

    # 每镜挂到章内覆盖的格区间（落在该镜 [start, end) 内）
    for s in table["shots"]:
        assert "sheet_path" not in s, "镜行不再重复绝对路径（章行统一给）"
        assert 1 <= s["sheet_cell"] <= 6
        inside = [
            fr["cell"]
            for fr in manifest["frames"]
            if s["start_t"] - 1e-6 <= fr["t"] < s["end_t"] - 1e-6
        ]
        assert s["sheet_cells"] == sorted(inside)
        assert s["sheet_cell"] in inside

    # 账单：章级故事板计入拼图折扣（1 张拼图抵 6 格，3 镜只花 1 张图成本）
    bill = workspace_bill(ws)
    assert bill["sheets"] == 1
    assert bill["vision_tokens_est"] < len(table["shots"]) * 800

    # 二次生成命中缓存（文件 mtime 不变，cached=True）
    mt_jpg = board_path.stat().st_mtime_ns
    mt_json = man_path.stat().st_mtime_ns
    again = build_shot_table(
        ws, vid, boundary_threshold=0.0, build_storyboards=True
    )
    assert again["storyboards"][0]["cached"] is True
    assert board_path.stat().st_mtime_ns == mt_jpg
    assert man_path.stat().st_mtime_ns == mt_json


def test_shots_cli_json_and_summary_paths(tmp_path, color_video):
    ws, vid = _setup_ws(tmp_path, color_video)
    res = _invoke(["shots", vid, "-w", ws.root, "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1
    assert _near(data["scene_cuts_t"], 2.4) and _near(data["scene_cuts_t"], 4.8)
    assert len(data["storyboards"]) == len(data["chapters"]) >= 1
    assert any(_near(s["subcuts_t"], 2.4) or _near(s["subcuts_t"], 4.8) for s in data["shots"])
    for s in data["shots"]:
        assert isinstance(s["sheet_cells"], list)
        if s["sheet_cells"]:
            assert isinstance(s["sheet_cell"], int)
            assert s["sheet_cell"] == s["sheet_cells"][0]
        else:
            assert s["sheet_cell"] is None
            assert Path(s["rep_frame_path"]).is_file()
        assert "subcuts_t" in s
    for c in data["chapters"]:
        assert Path(c["sheet_path"]).is_file()
        assert Path(c["sheet_manifest"]).is_file()
        assert "sheet_frames" not in c, "帧清单在 storyboards 顶层，不重复塞进章节"

    full = _invoke(["shots", vid, "-w", ws.root])
    assert full.exit_code == 0, full.output
    assert "故事板（" in full.stdout and "快切点（场景检测" in full.stdout

    summary = _invoke(["shots", vid, "-w", ws.root, "--summary"])
    assert summary.exit_code == 0, summary.output
    text = summary.stdout
    assert "镜头速览" in text
    m = re.search(r"拼图（(\d+) 格）：(\S+\.jpg)", text)
    assert m and Path(m.group(2)).is_file()
    assert int(m.group(1)) >= 2
    assert "拼图格#" in text and "快切点（场景检测" in text
    assert len(text) < len(full.stdout)


def test_shots_no_storyboard_falls_back_to_frame_paths(tmp_path, color_video):
    ws, vid = _setup_ws(tmp_path, color_video)
    res = _invoke(["shots", vid, "-w", ws.root, "--summary", "--no-storyboard"])
    assert res.exit_code == 0, res.output
    text = res.stdout
    assert "\n  拼图（" not in text and "｜拼图格#" not in text
    paths = re.findall(r"｜帧：(\S+\.jpg)", text)
    assert paths and all(Path(p).is_file() for p in paths)
    assert not list((ws.root / "sheets").glob("*.jpg"))


def test_sheet_chapters_cli_and_budget(tmp_path, color_video):
    ws, vid = _setup_ws(tmp_path, color_video)
    res = _invoke(["sheet", vid, "-w", ws.root, "--chapters", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["schema_version"] == 1 and data["errors"] == []
    boards = data["storyboards"]
    assert len(boards) == len(build_shot_table(ws, vid)["chapters"]) >= 1
    for b in boards:
        assert Path(b["path"]).is_file()
        assert Path(b["manifest"]).is_file()
        assert 2 <= b["cells"] <= 12 and b["cell_w"] >= 300

    mtimes = {b["path"]: Path(b["path"]).stat().st_mtime_ns for b in boards}
    res2 = _invoke(["sheet", vid, "-w", ws.root, "--chapters", "--json"])
    assert res2.exit_code == 0, res2.output
    data2 = json.loads(res2.stdout)
    assert all(b["cached"] is True for b in data2["storyboards"])
    for b in data2["storyboards"]:
        assert Path(b["path"]).stat().st_mtime_ns == mtimes[b["path"]]

    # 单张旧用法仍可用；账单把拼图都算上
    single = _invoke(["sheet", vid, "-w", ws.root, "--cells", "4", "--json"])
    assert single.exit_code == 0, single.output
    sdata = json.loads(single.stdout)
    assert sdata["cells"] == 4 and Path(sdata["sheet"]).is_file()
    bill = workspace_bill(ws)
    jpgs = list((ws.root / "sheets").glob("*.jpg"))
    assert bill["sheets"] == len(jpgs) == len(boards) + 1

def test_burst_merge_grid_and_end_card(tmp_path, color_video):
    from cutlens.sheet import (
        _storyboard_grid,
        default_storyboard_cells,
        make_storyboard,
        merge_scene_bursts,
        plan_storyboard_times,
    )

    assert merge_scene_bursts([9.375, 9.458, 9.542, 10.417]) == [9.542, 10.417]
    cuts = [1.708, 3.25, 4.958, 8.5, 9.375, 9.458, 9.542, 10.417, 11.167, 13.125]
    assert default_storyboard_cells(0.0, 15.042, cuts) == 9
    times = plan_storyboard_times(0.0, 15.042, cuts)
    assert len(times) == 9
    assert not any(9.36 < t < 9.56 for t in times), f"微切 burst 不应占格：{times}"
    assert _storyboard_grid(6, "portrait") == (3, 2)
    assert _storyboard_grid(8, "portrait") == (4, 2)
    assert _storyboard_grid(9, "portrait") == (3, 3)
    assert _storyboard_grid(10, "portrait") == (5, 2)
    assert _storyboard_grid(12, "portrait") == (4, 3)
    assert _storyboard_grid(11, "portrait") == (4, 3)
    assert _storyboard_grid(7, "portrait") == (4, 2)

    ws, vid = _setup_ws(tmp_path, color_video)
    made = make_storyboard(
        ws,
        vid,
        chapter=1,
        start_t=0.0,
        end_t=6.0,
        scene_cuts=[2.417, 4.833],
        cells=7,
    )
    assert made["cells"] == 7
    cols, rows = made["cols"], made["rows"]
    assert cols * rows - 7 == 1
    with Image.open(made["path"]) as im:
        lum = im.convert("L")
        cw, ch, lh = made["cell_w"], made["cell_h"], made["label_h"]
        x0, y0 = (cols - 1) * cw, (rows - 1) * (ch + lh)
        hole = lum.crop((x0, y0, x0 + cw, y0 + ch))
        import numpy as np

        mean_lum = float(np.asarray(hole, dtype=np.float32).mean())
    assert mean_lum > 15.0, f"空位应为有标注的 END 卡而不是纯黑：{mean_lum}"


def test_summary_cuts_truncated_cell_range_and_manifest(tmp_path, color_video):
    ws, vid = _setup_ws(tmp_path, color_video)
    table = build_shot_table(ws, vid, boundary_threshold=0.0, build_storyboards=True)
    multi = [s for s in table["shots"] if len(s.get("sheet_cells") or []) > 1]
    assert multi, "长镜头应覆盖多格（sheet_cells 列表而非只给首格）"
    text = format_shot_table_summary(table)
    assert "（2格）" in text or "（3格）" in text
    assert "｜帧：frame_" in text and "清单=拼图同名.json" in text

    table2 = dict(table)
    table2["scene_cuts_t"] = [round(i * 0.3, 2) for i in range(300)]
    txt2 = format_shot_table_summary(table2)
    cut_lines = [line for line in txt2.splitlines() if line.startswith("快切点（")]
    assert len(cut_lines) == 1
    assert len(cut_lines[0]) < 240, cut_lines[0]
    assert "共 300 个" in cut_lines[0] and "完整列表见 --json" in cut_lines[0]


def test_budget_dual_basis_and_read_meter(tmp_path, color_video):
    ws, vid = _setup_ws(tmp_path, color_video)
    res = _invoke(["shots", vid, "-w", ws.root, "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    sheet_path = data["chapters"][0]["sheet_path"]
    frame_path = data["shots"][0]["rep_frame_path"]

    bill = workspace_bill(ws)
    assert bill["sheets"] >= 1 and bill["sheets_pixels"] > 0
    assert bill["vision_tokens_pixel_est"] > 0
    assert bill["total_tokens_pixel_est"] == (
        bill["vision_tokens_pixel_est"]
        + bill["text_tokens_est"]
        + bill["asr_tokens_est"]
    )
    assert bill["ratio_same_footage_pixel_est"] == round(
        bill["total_tokens_pixel_est"] / bill["same_footage_baseline_tokens"], 4
    )
    text_bill = format_bill(bill)
    assert "按张估" in text_bill and "按像素估" in text_bill
    assert "R_pixel_est" in text_bill and "按张估" in text_bill

    card = json.loads(_invoke(["scorecard", "-w", ws.root, "--json"]).stdout)
    assert card["reads"]["measured"] is False
    assert card["reads"]["available_sheets"] >= 1
    assert card["reads"]["available_single_frames"] >= 1
    assert card["tokens"]["vision_pixel_est"] == bill["vision_tokens_pixel_est"]
    assert card["tokens"]["R_pixel_est"] == bill["ratio_same_footage_pixel_est"]
    assert any("read-log" in h for h in card["hints"])
    txt = _invoke(["scorecard", "-w", ws.root])
    assert "读图计量：未记录 read.image" in txt.stdout

    rl = _invoke(["read-log", sheet_path, frame_path, "-w", ws.root, "--json"])
    assert rl.exit_code == 0, rl.output
    rdata = json.loads(rl.stdout)
    assert rdata["recorded"] == 2 and rdata["sheets"] == 1 and rdata["frames"] == 1

    card2 = json.loads(_invoke(["scorecard", "-w", ws.root, "--json"]).stdout)
    reads = card2["reads"]
    assert reads["measured"] is True and reads["images_read"] == 2
    assert reads["sheet_reads"] == 1 and reads["frame_reads"] == 1
    assert reads["distinct_images"] == 2
    txt2 = _invoke(["scorecard", "-w", ws.root])
    assert "读图计量：已读 2 张" in txt2.stdout
    assert "自报账·非实测" in txt2.stdout


def test_shot_without_cell_inside_does_not_claim_outside_cell(tmp_path, color_video):
    ws, vid = _setup_ws(tmp_path, color_video)
    table = build_shot_table(
        ws,
        vid,
        boundary_threshold=0.0,
        build_storyboards=True,
        storyboard_cells=2,
    )
    empty = [s for s in table["shots"] if not s["sheet_cells"]]
    assert empty, "镜内没有采样格时 sheet_cells 应为空（不得回退到邻近/镜外格）"
    text = format_shot_table_summary(table)
    lines = {line.split("〔")[0]: line for line in text.splitlines() if line.startswith("- #")}
    for s in empty:
        assert s["sheet_cell"] is None
        assert "sheet_cell_t" not in s
        row = lines[f"- #{s['index']}"]
        assert "拼图格" not in row
        assert f"｜帧：{s['rep_frame_path']}" in row
    claimed = [c for s in table["shots"] for c in s["sheet_cells"]]
    assert len(claimed) == len(set(claimed)), "同一格不能被两镜同时认领"


def test_progress_estimates_and_shots_progress(tmp_path, color_video):
    from cutlens.progress import (
        estimate_pipeline_line,
        estimate_shots_line,
        estimate_storyboards_line,
    )

    a = estimate_pipeline_line(1500, 90.0, 1.0)
    assert "快切检测" in a and "章级故事板" in a and "--no-storyboard" in a
    assert "预计约" in a and "省" in a
    b = estimate_pipeline_line(1500, 90.0, 1.0, with_storyboards=False)
    assert "已关 --no-storyboard" in b
    s = estimate_shots_line(90.0)
    assert "--no-storyboard 可关" in s and "约省" in s
    s2 = estimate_shots_line(90.0, with_storyboards=False)
    assert "已关章级故事板" in s2
    sb = estimate_storyboards_line(90.0, chapters=4)
    assert "4 章" in sb

    ws, vid = _setup_ws(tmp_path, color_video)
    res = _invoke(["shots", vid, "-w", ws.root, "--summary"])
    assert res.exit_code == 0, res.output
    assert "镜头速览" in res.stdout
    assert "生成故事板 1/" in res.stderr
    assert "镜头表就绪" in res.stderr and "--no-storyboard" in res.stderr
    quiet = _invoke(["shots", vid, "-w", ws.root, "--summary", "--quiet"])
    assert quiet.exit_code == 0, quiet.output
    assert "生成故事板" not in quiet.stderr and "预计约" not in quiet.stderr

    ws2 = Workspace(tmp_path / "ws2").ensure()
    vid2 = analyze_video(ws2, color_video, fps=1.0, embedder_name="hash")
    off = _invoke(["shots", vid2, "-w", ws2.root, "--summary", "--no-storyboard"])
    assert off.exit_code == 0, off.output
    assert "已关章级故事板" in off.stderr and "省" in off.stderr
    assert "镜头速览" in off.stdout
