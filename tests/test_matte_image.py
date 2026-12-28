"""单张图片抠像（matte 图片输入）：CLIPSeg 定位 + ISNet 精修 → RGBA PNG（不下载模型/不联网）。"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from cutlens import matte as matte_mod
from cutlens.cli import app
from cutlens.matte import (
    MatteError,
    build_image_matte_id,
    generate_matte,
    image_matte_geometry,
    list_mattes,
    render_image_cutout,
    resolve_image_matte,
)
from cutlens.workspace import Workspace


def _make_photo(path: Path, *, w: int = 320, h: int = 240) -> Path:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, : w // 2] = (200, 30, 30)
    arr[:, w // 2 :] = (30, 40, 200)
    Image.fromarray(arr, "RGB").save(path)
    return path


def _install_fake_backend(
    monkeypatch,
    tmp_path: Path,
    *,
    infer=None,
    clipseg_prob=None,
) -> dict:
    calls: dict = {"models": [], "infer": 0}

    def fake_ensure(name, *, on_status=None):
        calls["models"].append(name)
        return {
            "model": tmp_path / f"{name}.onnx",
            "tokenizer": tmp_path / f"{name}_tokenizer.json",
        }

    monkeypatch.setattr(matte_mod, "ensure_model", fake_ensure)
    monkeypatch.setattr(
        matte_mod,
        "_create_isnet_session",
        lambda p, device="auto": (None, "FakeProvider", "test"),
    )
    monkeypatch.setattr(
        matte_mod,
        "_create_clipseg_session",
        lambda p: (None, "CPUExecutionProvider", "test"),
    )
    monkeypatch.setattr(matte_mod, "_make_tokenizer", lambda p: object())

    def left_default(sess, img):
        w, h = img.size
        a = np.zeros((h, w), dtype=np.float32)
        a[:, : w // 2] = 0.9
        return a

    core = infer or left_default

    def counting(sess, img):
        calls["infer"] += 1
        return core(sess, img)

    monkeypatch.setattr(matte_mod, "_isnet_predict", counting)
    if clipseg_prob is not None:
        monkeypatch.setattr(matte_mod, "_clipseg_prob", clipseg_prob)
    return calls


def _videos_count(ws_root: Path) -> int:
    conn = sqlite3.connect(ws_root / "cutlens.sqlite")
    try:
        return int(conn.execute("select count(*) from videos").fetchone()[0])
    finally:
        conn.close()


def _read_rgba(path) -> np.ndarray:
    with Image.open(path) as im:
        assert im.mode == "RGBA", im.mode
        return np.asarray(im).copy()


def _read_rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def _image_info(path) -> tuple[str, tuple[int, int]]:
    with Image.open(path) as im:
        return im.mode, im.size


def test_image_auto_matte_api_cutout_cache_and_force(tmp_path, monkeypatch):
    photo = _make_photo(tmp_path / "person.jpg")
    ref_arr = _read_rgb(photo)
    calls = _install_fake_backend(monkeypatch, tmp_path)
    ws = Workspace(tmp_path / "ws").ensure()

    res = generate_matte(ws, ref=str(photo))
    assert res["ok"] is True and res["cached"] is False
    assert res["source_kind"] == "image"
    assert res["width"] == 320 and res["height"] == 240
    assert res["target_mode"] == "auto" and res["target"] is None
    assert res["frames"] == 1
    assert 0.45 <= res["coverage"]["mean"] <= 0.55
    assert (
        res["coverage"]["mean"] == res["coverage"]["min"] == res["coverage"]["max"]
    )
    assert res["needs_review"] is False and res["warnings"] == []
    assert calls["models"] == ["isnet"] and calls["infer"] == 1

    image_out = Path(res["image_out"])
    assert image_out.is_file() and image_out.name == "cutout.png"
    assert image_out.parent == ws.root / "mattes" / res["matte_id"]
    assert Path(res["mask_path"]).is_file()
    assert Path(res["preview_path"]).is_file()
    assert Path(res["manifest_path"]).is_file()

    assert _image_info(image_out) == ("RGBA", (320, 240))
    arr = _read_rgba(image_out)
    assert arr[120, 40, 3] > 240 and arr[120, 280, 3] < 15
    # 原图 RGB 保持（透明区也保留原 RGB，仅 alpha=0）
    assert np.array_equal(arr[..., :3], ref_arr)

    assert _image_info(res["preview_path"]) == ("RGB", (1120, 62 + 240 + 26 + 12))
    assert _image_info(res["mask_path"]) == ("L", (320, 240))

    # 图片输入不需要 prep / 不入库视频
    assert _videos_count(ws.root) == 0
    assert len(list_mattes(ws)) == 1

    # 缓存命中：不重复加载模型/推理
    res2 = generate_matte(ws, ref=str(photo))
    assert res2["cached"] is True and res2["matte_id"] == res["matte_id"]
    assert res2["elapsed_s"] == 0.0
    assert res2["generation_elapsed_s"] == res["elapsed_s"]
    assert calls["infer"] == 1 and len(calls["models"]) == 1
    hit = resolve_image_matte(ws, source=photo.resolve(), width=320, height=240)
    assert hit is not None and hit["cached"] is True
    assert hit["matte_id"] == res["matte_id"]

    # --force 重算
    res3 = generate_matte(ws, ref=str(photo), force=True)
    assert res3["cached"] is False and res3["matte_id"] == res["matte_id"]
    assert calls["infer"] == 2


def test_image_cli_jpg_out_png_rgba_and_no_prep(tmp_path, monkeypatch):
    photo = _make_photo(tmp_path / "photo.jpg")
    ref_arr = _read_rgb(photo)
    calls = _install_fake_backend(monkeypatch, tmp_path)
    ws = tmp_path / "ws_cli"
    out = tmp_path / "out" / "person.png"
    runner = CliRunner()

    r = runner.invoke(
        app, ["matte", str(photo), "-w", str(ws), "-o", str(out), "--json"]
    )
    assert r.exit_code == 0, r.output
    payload = json.loads(r.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True and payload["source_kind"] == "image"
    assert payload["cached"] is False
    assert Path(payload["image_out"]) == out.resolve()
    assert payload["width"] == 320 and payload["height"] == 240
    assert payload["coverage"]["mean"] == pytest.approx(0.5, abs=0.03)
    assert isinstance(payload["warnings"], list) and payload["needs_review"] is False
    assert Path(payload["preview_path"]).is_file()
    assert Path(payload["mask_path"]).is_file()
    assert _image_info(out) == ("RGBA", (320, 240))
    arr = _read_rgba(out)
    assert arr[100, 30, 3] > 240 and arr[100, 260, 3] < 15
    assert np.array_equal(arr[..., :3], ref_arr)
    assert _videos_count(ws) == 0
    assert calls["infer"] == 1

    # 不带 -o：默认抠像存工作区 mattes 缓存并返回 image_out；再次调用命中缓存
    r2 = runner.invoke(app, ["matte", str(photo), "-w", str(ws), "--json"])
    assert r2.exit_code == 0, r2.output
    p2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert p2["cached"] is True and p2["matte_id"] == payload["matte_id"]
    default_out = Path(p2["image_out"])
    assert default_out.is_file()
    assert default_out.parent == ws / "mattes" / p2["matte_id"]
    assert default_out.name == "cutout.png"

    # --image-out 别名写到指定 .png
    alias_out = tmp_path / "alias_cut.png"
    r3 = runner.invoke(
        app, ["matte", str(photo), "-w", str(ws), "--image-out", str(alias_out), "--json"]
    )
    assert r3.exit_code == 0, r3.output
    p3 = json.loads(r3.stdout.strip().splitlines()[-1])
    assert p3["cached"] is True and Path(p3["image_out"]) == alias_out.resolve()
    assert _image_info(alias_out) == ("RGBA", (320, 240))
    assert calls["infer"] == 1

    # 文本输出（非 --json）
    r4 = runner.invoke(app, ["matte", str(photo), "-w", str(ws)])
    assert r4.exit_code == 0, r4.output
    assert "图片抠像" in r4.output
    assert "抠像 PNG" in r4.output and str(default_out) in r4.output


@pytest.mark.parametrize("suffix", [".png", ".webp", ".bmp", ".jpeg"])
def test_image_input_formats_accepted(tmp_path, monkeypatch, suffix):
    arr = np.zeros((120, 160, 3), dtype=np.uint8)
    arr[:, :80] = (180, 60, 20)
    arr[:, 80:] = (20, 60, 180)
    src = tmp_path / f"pic{suffix}"
    if suffix == ".png":
        rgba = np.dstack([arr, np.full((120, 160), 255, dtype=np.uint8)])
        Image.fromarray(rgba, "RGBA").save(src, format="PNG")
    else:
        Image.fromarray(arr, "RGB").save(src)
    _install_fake_backend(monkeypatch, tmp_path)
    ws = Workspace(tmp_path / f"ws_{suffix[1:]}").ensure()
    out = tmp_path / f"cut_{suffix[1:]}.png"

    res = generate_matte(ws, ref=str(src), image_out=out)
    assert res["source_kind"] == "image"
    assert res["width"] == 160 and res["height"] == 120
    assert Path(res["image_out"]) == out.resolve()
    assert _image_info(out) == ("RGBA", (160, 120))
    cut_arr = _read_rgba(out)
    assert cut_arr[60, 20, 3] > 240 and cut_arr[60, 140, 3] < 15
    ref_arr = _read_rgb(src)
    assert np.array_equal(cut_arr[..., :3], ref_arr)


def test_image_large_photo_capped_internally_full_res_output(tmp_path, monkeypatch):
    assert image_matte_geometry(320, 240) == (320, 240)
    assert image_matte_geometry(1600, 900) == (1280, 720)
    assert image_matte_geometry(3000, 4000) == (960, 1280)

    arr = np.zeros((900, 1600, 3), dtype=np.uint8)
    arr[:, :800] = (200, 30, 30)
    arr[:, 800:] = (30, 40, 200)
    photo = tmp_path / "big.jpg"
    Image.fromarray(arr, "RGB").save(photo, quality=95)
    seen: list[tuple[int, int]] = []

    def infer(sess, img):
        seen.append(img.size)
        w, h = img.size
        a = np.zeros((h, w), dtype=np.float32)
        a[:, : w // 2] = 0.9
        return a

    _install_fake_backend(monkeypatch, tmp_path, infer=infer)
    ws = Workspace(tmp_path / "ws_big").ensure()
    out = tmp_path / "big_cut.png"
    res = generate_matte(ws, ref=str(photo), image_out=out)
    assert seen == [(1280, 720)]
    assert res["width"] == 1600 and res["height"] == 900
    assert 0.45 <= res["coverage"]["mean"] <= 0.55
    assert _image_info(out) == ("RGBA", (1600, 900))
    cut = _read_rgba(out)
    assert cut[450, 200, 3] > 240 and cut[450, 1400, 3] < 15


def test_image_exif_orientation_applied(tmp_path, monkeypatch):
    arr = np.zeros((120, 160, 3), dtype=np.uint8)
    arr[:, :80] = (180, 60, 20)
    arr[:, 80:] = (20, 60, 180)
    src = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # 顺时针旋转 90°
    Image.fromarray(arr, "RGB").save(src, exif=exif)
    _install_fake_backend(monkeypatch, tmp_path)
    ws = Workspace(tmp_path / "ws_exif").ensure()

    res = generate_matte(ws, ref=str(src))
    assert (res["width"], res["height"]) == (120, 160)
    assert _image_info(res["image_out"]) == ("RGBA", (120, 160))
    from PIL import ImageOps

    with Image.open(src) as im:
        expected = np.asarray(ImageOps.exif_transpose(im).convert("RGB")).copy()
    assert np.array_equal(_read_rgba(res["image_out"])[..., :3], expected)


def _clipseg_by_prompt():
    def fake_clipseg(sess, tokenizer, img, prompt):
        prob = np.zeros((352, 352), dtype=np.float32)
        if prompt in {"apple", "hat"}:
            prob[:, :176] = 0.9
        elif prompt == "banana":
            prob[:, 176:] = 0.9
        return prob

    return fake_clipseg


def test_image_target_exclude_auto_path(tmp_path, monkeypatch):
    photo = _make_photo(tmp_path / "photo.jpg")
    calls = _install_fake_backend(
        monkeypatch,
        tmp_path,
        infer=lambda sess, img: np.ones((img.size[1], img.size[0]), dtype=np.float32),
        clipseg_prob=_clipseg_by_prompt(),
    )
    ws = Workspace(tmp_path / "ws_target").ensure()

    res = generate_matte(ws, ref=str(photo), target="苹果")
    assert res["target"] == "苹果" and res["targets"] == ["苹果"]
    assert res["target_mode"] == "specified"
    assert res["prompt"] == "apple"
    assert res["refine"]["isnet_frames"] == 1
    assert res["refine"]["clipseg_fallback_frames"] == 0
    assert 0.4 <= res["coverage"]["mean"] <= 0.6
    arr = _read_rgba(res["image_out"])
    assert arr[100, 40, 3] > 240 and arr[100, 280, 3] < 15
    res_auto = generate_matte(ws, ref=str(photo))
    assert res_auto["matte_id"] != res["matte_id"]

    # 多目标并集 → 高覆盖警告 / needs_review
    res_union = generate_matte(ws, ref=str(photo), targets=["苹果", "香蕉"])
    assert res_union["target"] is None
    assert res_union["targets"] == ["苹果", "香蕉"]
    assert res_union["coverage"]["mean"] > 0.9
    codes_u = {w["code"] for w in res_union["warnings"]}
    assert "HIGH_COVERAGE" in codes_u and res_union["needs_review"] is True
    arr_u = _read_rgba(res_union["image_out"])
    assert arr_u[100, 40, 3] > 240 and arr_u[100, 280, 3] > 240

    # exclude 从保留结果里减去
    res_ex = generate_matte(
        ws, ref=str(photo), targets=["苹果", "香蕉"], exclude=["苹果"]
    )
    assert res_ex["exclude"] == ["苹果"]
    assert res_ex["targets"] == ["苹果", "香蕉"]
    arr_e = _read_rgba(res_ex["image_out"])
    assert arr_e[100, 40, 3] < 15 and arr_e[100, 280, 3] > 240

    # 自动主体 + 排除
    res_auto_ex = generate_matte(ws, ref=str(photo), exclude=["苹果"])
    assert res_auto_ex["target_mode"] == "auto"
    assert res_auto_ex["targets"] == [] and res_auto_ex["exclude"] == ["苹果"]
    arr_ae = _read_rgba(res_auto_ex["image_out"])
    assert arr_ae[100, 40, 3] < 15 and arr_ae[100, 280, 3] > 240

    # 部分目标缺失：仍出图并给 TARGET_PARTIAL_MISSING 警告
    res_partial = generate_matte(
        ws, ref=str(photo), targets=["苹果", "a purple elephant"]
    )
    codes_p = {w["code"] for w in res_partial["warnings"]}
    assert "TARGET_PARTIAL_MISSING" in codes_p
    assert res_partial["needs_review"] is True
    arr_p = _read_rgba(res_partial["image_out"])
    assert arr_p[100, 40, 3] > 240 and arr_p[100, 280, 3] < 15

    # 排除目标未定位到：忽略并给 EXCLUDE_NOT_FOUND 警告
    res_ex_miss = generate_matte(
        ws, ref=str(photo), targets=["苹果"], exclude=["a purple elephant"]
    )
    assert "EXCLUDE_NOT_FOUND" in {w["code"] for w in res_ex_miss["warnings"]}
    arr_em = _read_rgba(res_ex_miss["image_out"])
    assert arr_em[100, 40, 3] > 240 and arr_em[100, 280, 3] < 15

    # 目标定位不到 → TARGET_NOT_FOUND，不静默退回自动主体、不新增缓存
    before = len(list_mattes(ws))
    with pytest.raises(MatteError) as ei:
        generate_matte(ws, ref=str(photo), target="a purple elephant")
    assert ei.value.code == "TARGET_NOT_FOUND"
    assert len(list_mattes(ws)) == before
    assert calls["infer"] > 0


def test_image_feather_outline_and_cache_rerender(tmp_path, monkeypatch):
    photo = _make_photo(tmp_path / "photo.png")
    ref_arr = _read_rgb(photo)
    calls = _install_fake_backend(monkeypatch, tmp_path)
    ws = Workspace(tmp_path / "ws_fx").ensure()

    plain = generate_matte(ws, ref=str(photo))
    arr0 = _read_rgba(plain["image_out"])
    assert arr0[120, 159, 3] > 240 and arr0[120, 160, 3] < 15

    # 羽化：缓存命中（不重新推理），边界出现软过渡
    soft = generate_matte(ws, ref=str(photo), feather=6)
    assert soft["cached"] is True and soft["matte_id"] == plain["matte_id"]
    assert calls["infer"] == 1
    arr_f = _read_rgba(soft["image_out"])
    assert 20 < int(arr_f[120, 160, 3]) < 235
    assert arr_f[120, 40, 3] > 245 and arr_f[120, 280, 3] < 10
    assert np.array_equal(arr_f[..., :3], ref_arr)

    # 描边：主体外沿 4px 黄环，环外透明
    ring = generate_matte(
        ws, ref=str(photo), outline={"width": 4, "color": "#ffff00"}
    )
    assert ring["cached"] is True
    arr_o = _read_rgba(ring["image_out"])
    assert tuple(arr_o[120, 162].tolist()) == (255, 255, 0, 255)
    assert arr_o[120, 163, 3] > 240
    assert arr_o[120, 165, 3] < 15
    assert arr_o[120, 40, 3] > 240
    assert tuple(arr_o[120, 40, :3].tolist()) == tuple(ref_arr[120, 40].tolist())

    # 指定 -o 输出路径也带上新效果；outline 默认白色
    out = tmp_path / "fx.png"
    res_out = generate_matte(ws, ref=str(photo), outline=4, image_out=out)
    assert res_out["cached"] is True
    assert Path(res_out["image_out"]) == out.resolve()
    arr_out = _read_rgba(out)
    assert tuple(arr_out[120, 162].tolist()) == (255, 255, 255, 255)
    assert calls["infer"] == 1


def test_render_image_cutout_rgba_and_outline_unit():
    rgb = Image.new("RGB", (8, 4), (10, 20, 30))
    alpha = np.zeros((4, 8), dtype=np.uint8)
    alpha[:, :4] = 255
    out = render_image_cutout(rgb, alpha)
    arr = np.asarray(out)
    assert out.mode == "RGBA" and out.size == (8, 4)
    assert arr[0, 0, 3] == 255 and arr[0, 7, 3] == 0
    assert tuple(arr[0, 0, :3]) == (10, 20, 30)

    outlined = np.asarray(
        render_image_cutout(rgb, alpha, outline={"width": 1, "color": "#ff0000"})
    )
    assert outlined[0, 4, 3] == 255 and tuple(outlined[0, 4, :3]) == (255, 0, 0)
    assert outlined[0, 5, 3] == 0

    feathered = np.asarray(render_image_cutout(rgb, alpha, feather=2))
    assert feathered[0, 3, 3] > feathered[0, 4, 3] > feathered[0, 5, 3] > 0
    assert feathered[0, 4, 3] < 255


def test_image_matte_id_deterministic_and_spec_sensitive(tmp_path):
    photo = _make_photo(tmp_path / "id.png")
    src = photo.resolve()
    base = build_image_matte_id(image_id="abc", source=src, width=320, height=240)
    assert base == build_image_matte_id(
        image_id="abc", source=src, width=320, height=240, target=None
    )
    t1 = build_image_matte_id(
        image_id="abc", source=src, width=320, height=240, target="white flowers"
    )
    t2 = build_image_matte_id(
        image_id="abc", source=src, width=320, height=240, target="WHITE   flowers"
    )
    assert t1 == t2 and t1 != base
    multi = build_image_matte_id(
        image_id="abc",
        source=src,
        width=320,
        height=240,
        targets=["cat", "dog"],
        exclude=["collar"],
    )
    multi2 = build_image_matte_id(
        image_id="abc",
        source=src,
        width=320,
        height=240,
        targets=["Dog", "cat"],
        exclude=["Collar"],
    )
    assert multi == multi2 and multi != base
    assert build_image_matte_id(
        image_id="abc", source=src, width=160, height=120
    ) != base
    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert (
        build_image_matte_id(image_id="abc", source=src, width=320, height=240)
        != base
    )


def test_image_cli_errors_unsupported_format_video_params_and_output(
    tmp_path, monkeypatch
):
    photo = _make_photo(tmp_path / "photo.jpg")
    gif = tmp_path / "anim.gif"
    Image.new("RGB", (16, 16), (1, 2, 3)).save(gif, format="GIF")
    bad_jpg = tmp_path / "bad.jpg"
    bad_jpg.write_bytes(b"not an image")
    calls = _install_fake_backend(monkeypatch, tmp_path)
    ws = tmp_path / "ws_err"
    runner = CliRunner()

    r_gif = runner.invoke(app, ["matte", str(gif), "-w", str(ws), "--json"])
    assert r_gif.exit_code == 1
    pg = json.loads(r_gif.stdout.strip().splitlines()[-1])
    assert pg["error"]["code"] == "IMAGE_FORMAT_UNSUPPORTED"
    assert "不支持" in pg["error"]["message"]
    assert "jpg/jpeg/png/webp/bmp" in pg["error"]["message"]
    assert pg["error"]["hint"]

    r_missing = runner.invoke(
        app, ["matte", str(tmp_path / "nope.jpg"), "-w", str(ws), "--json"]
    )
    assert r_missing.exit_code == 1
    pm = json.loads(r_missing.stdout.strip().splitlines()[-1])
    assert pm["error"]["code"] == "SOURCE_NOT_FOUND"
    assert "图片文件不存在" in pm["error"]["message"]

    r_bad = runner.invoke(app, ["matte", str(bad_jpg), "-w", str(ws), "--json"])
    assert r_bad.exit_code == 1
    pb = json.loads(r_bad.stdout.strip().splitlines()[-1])
    assert pb["error"]["code"] == "IMAGE_DECODE_FAILED"
    assert "图片无法读取" in pb["error"]["message"]

    cases = [
        (["--start", "0.5"], "--start/--end"),
        (["--end", "1"], "--start/--end"),
        (["--ranges", "0-1"], "--ranges"),
        (["--hide", "0-0.5"], "--hide"),
        (["--preview-video"], "--preview-video"),
        (["--mask-out", str(tmp_path / "m.mp4")], "--mask-out"),
        (["--background", "#00ff00"], "--background/--transparent"),
        (["--transparent"], "--background/--transparent"),
    ]
    for extra, token in cases:
        r = runner.invoke(app, ["matte", str(photo), "-w", str(ws), *extra, "--json"])
        assert r.exit_code == 1, (extra, r.output)
        p = json.loads(r.stdout.strip().splitlines()[-1])
        assert p["error"]["code"] == "PARAM_INVALID", (extra, p)
        assert "图片输入不支持视频专用参数" in p["error"]["message"]
        assert token in p["error"]["message"]

    r_out = runner.invoke(
        app,
        [
            "matte",
            str(photo),
            "-w",
            str(ws),
            "-o",
            str(tmp_path / "x.jpg"),
            "--json",
        ],
    )
    assert r_out.exit_code == 1
    po = json.loads(r_out.stdout.strip().splitlines()[-1])
    assert po["error"]["code"] == "OUTPUT_INVALID"
    assert ".png" in po["error"]["message"]
    assert not (tmp_path / "x.jpg").exists()

    dir_png = tmp_path / "dir.png"
    dir_png.mkdir()
    r_dir = runner.invoke(
        app, ["matte", str(photo), "-w", str(ws), "-o", str(dir_png), "--json"]
    )
    assert r_dir.exit_code == 1
    pd = json.loads(r_dir.stdout.strip().splitlines()[-1])
    assert pd["error"]["code"] == "OUTPUT_INVALID"
    assert "目录" in pd["error"]["message"]

    r_model = runner.invoke(
        app, ["matte", str(photo), "-w", str(ws), "--model", "u2net", "--json"]
    )
    assert r_model.exit_code == 2
    pmod = json.loads(r_model.stdout.strip().splitlines()[-1])
    assert pmod["error"]["code"] == "MODEL_INVALID"

    # 错误路径不触发模型下载/推理，也不产生缓存
    assert calls["infer"] == 0 and calls["models"] == []
    assert not (ws / "mattes").exists()


def test_image_api_errors_and_empty_matte(tmp_path, monkeypatch):
    _install_fake_backend(monkeypatch, tmp_path)
    ws = Workspace(tmp_path / "ws_api_err").ensure()
    gif = tmp_path / "x.gif"
    Image.new("RGB", (8, 8)).save(gif, format="GIF")
    with pytest.raises(MatteError) as ei:
        generate_matte(ws, ref=str(gif))
    assert ei.value.code == "IMAGE_FORMAT_UNSUPPORTED"

    photo = _make_photo(tmp_path / "p.jpg")

    def _expect_param_invalid(fn):
        with pytest.raises(MatteError) as ei2:
            fn()
        assert ei2.value.code == "PARAM_INVALID"

    _expect_param_invalid(lambda: generate_matte(ws, ref=str(photo), start=0.5))
    _expect_param_invalid(lambda: generate_matte(ws, ref=str(photo), end=1.0))
    _expect_param_invalid(
        lambda: generate_matte(ws, ref=str(photo), preview_video=True)
    )
    _expect_param_invalid(lambda: generate_matte(ws, ref=str(photo), feather=-1))
    _expect_param_invalid(lambda: generate_matte(ws, ref=str(photo), outline=0))
    _expect_param_invalid(
        lambda: generate_matte(
            ws, ref=str(photo), outline={"width": 2, "color": "notacolor"}
        )
    )
    with pytest.raises(MatteError) as ei3:
        generate_matte(ws, ref=str(photo), image_out=tmp_path / "o.jpg")
    assert ei3.value.code == "OUTPUT_INVALID"
    with pytest.raises(MatteError) as ei4:
        generate_matte(
            ws,
            ref=str(photo),
            model="u2net",
        )
    assert ei4.value.code == "MODEL_INVALID"

    ws_empty = Workspace(tmp_path / "ws_empty").ensure()
    _install_fake_backend(
        monkeypatch,
        tmp_path,
        infer=lambda s, img: np.zeros((img.size[1], img.size[0]), dtype=np.float32),
    )
    with pytest.raises(MatteError) as ei5:
        generate_matte(ws_empty, ref=str(photo))
    assert ei5.value.code == "EMPTY_MATTE"
    assert len(list_mattes(ws_empty)) == 0
