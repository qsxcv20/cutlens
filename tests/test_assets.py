"""素材库：导入、检索、删除。"""

from __future__ import annotations

import shutil
import subprocess

import pytest
from PIL import Image

from cutlens.assets import import_assets, list_assets, remove_asset, search_assets
from cutlens.workspace import Workspace


def _make_images(tmp_path):
    d = tmp_path / "src_assets"
    d.mkdir()
    Image.new("RGB", (32, 32), (255, 0, 0)).save(d / "red_transition.png")
    Image.new("RGB", (32, 32), (0, 0, 255)).save(d / "blue_effect.png")
    return d


def test_import_list_search_remove(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_images(tmp_path)

    imported = import_assets(ws, src, kind="transition", tags=["测试"], recursive=True)
    assert len(imported) == 2

    assets = list_assets(ws)
    assert {a.name for a in assets} == {"red_transition", "blue_effect"}
    assert all(a.kind == "transition" for a in assets)

    red = next(a for a in assets if a.name == "red_transition")
    hits = search_assets(ws, image=red.preview_path, top_k=2)
    assert hits[0].asset.id == red.id
    assert hits[0].score > 0.99

    with pytest.raises(RuntimeError):
        search_assets(ws, query="红色转场")

    assert remove_asset(ws, red.id) is True
    assert remove_asset(ws, red.id) is False
    assert len(list_assets(ws)) == 1


def test_import_video_preview(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    ws = Workspace(tmp_path / "ws").ensure()
    src = tmp_path / "trans"
    src.mkdir()
    video = src / "wipe.mp4"
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=64x64:d=1:r=10",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    imported = import_assets(ws, src, kind="transition", recursive=True)
    assert len(imported) == 1
    a = imported[0]
    assert a.preview_path is not None and a.preview_path.is_file()
    assert a.dim > 0

    hits = search_assets(ws, image=a.preview_path, top_k=1)
    assert hits[0].asset.id == a.id


def test_bad_kind(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    src = _make_images(tmp_path)
    with pytest.raises(ValueError):
        import_assets(ws, src, kind="unknown")
