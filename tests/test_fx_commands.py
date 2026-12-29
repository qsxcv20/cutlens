"""fx 预设简写 / fx CLI / explain fxkit 集成测试。

覆盖：effects 预设简写规范化与冲突/未知预设错误、ctx.params 透传给预设函数、
显式 module/callable 行为不变、lint 接受预设简写计划；cutlens fx list（文本/JSON/
--fields）与 fx new（骨架/预设封装/--force/结构化错误/生成模块可调用）；explain fxkit。
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cutlens import agentout, explain, fxkit, fxpresets
from cutlens.cli import app
from cutlens.effects import (
    EffectError,
    EffectSpec,
    check_effect_available,
    normalize_effect_spec,
    normalize_segment_effects,
    resolve_segment_hook,
)

runner = CliRunner()
W, H = 160, 90
ALL_PRESETS = list(fxpresets.PRESETS)


def _frame(w: int = W, h: int = H) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((h, w, 3), dtype=np.float32)
    out[..., 0] = xx * 255.0 / max(1, w - 1)
    out[..., 1] = yy * 255.0 / max(1, h - 1)
    out[..., 2] = (((xx // 5 + yy // 4) % 2) * 190.0) + 30.0 * ((xx + yy) % 3) / 2.0
    rng = np.random.default_rng(42)
    speck = rng.integers(-25, 26, size=(h, w, 1))
    return np.rint(np.clip(out + speck, 0.0, 255.0)).astype(np.uint8)


def _ctx(
    params=None,
    *,
    duration: float = 1.0,
    t: float = 0.5,
    u: float = 0.5,
    w: int = W,
    h: int = H,
    fps: float = 25.0,
    plan_dir=None,
) -> dict:
    return {
        "width": w,
        "height": h,
        "fps": fps,
        "frame_count": 25,
        "effect_frame_count": 25,
        "effect_frame_index": 0,
        "frame_index": 0,
        "duration": duration,
        "t": t,
        "u": u,
        "params": {} if params is None else params,
        "plan_dir": None if plan_dir is None else str(plan_dir),
    }


# ---------------------------------------------------------------------------
# effects.py：预设简写
# ---------------------------------------------------------------------------


def test_preset_shorthand_normalizes_to_fxpresets():
    spec = normalize_effect_spec(
        {"type": "custom", "params": {"preset": "ripple", "amplitude_px": 12.0}},
        kind="segment",
    )
    assert spec.type == "custom"
    assert spec.params["module"] == "cutlens.fxpresets"
    assert spec.params["callable"] == "ripple"
    assert spec.params["amplitude_px"] == 12.0
    assert "preset" not in spec.params
    check_effect_available(spec, None, kind="segment", what="段 1")

    # 连字符/大小写归一
    dashed = normalize_effect_spec(
        {"type": "custom", "params": {"preset": "RGB-Split"}}, kind="segment"
    )
    assert dashed.params["callable"] == "rgb_split"
    assert dashed.params["module"] == "cutlens.fxpresets"

    # 顶层简写与 effect 块写法同样生效（经 normalize_segment_effects）
    segs = normalize_segment_effects(
        [
            {
                "type": "custom",
                "start_t": 0.0,
                "end_t": 1.0,
                "preset": "flash",
                "strength": 0.8,
            },
            {
                "start_t": 1.0,
                "effect": {"type": "custom", "preset": "vignette", "strength": 0.4},
            },
        ],
        index=0,
    )
    assert segs[0].effect.params["module"] == "cutlens.fxpresets"
    assert segs[0].effect.params["callable"] == "flash"
    assert segs[0].effect.params["strength"] == 0.8
    assert "preset" not in segs[0].effect.params
    assert segs[1].effect.params["callable"] == "vignette"
    assert segs[1].effect.params["strength"] == 0.4


def test_explicit_module_callable_behavior_unchanged():
    spec = normalize_effect_spec(
        {
            "type": "custom",
            "params": {
                "module": "cutlens.fxpresets",
                "callable": "flash",
                "strength": 0.8,
            },
        },
        kind="segment",
    )
    assert spec.params == {
        "module": "cutlens.fxpresets",
        "callable": "flash",
        "strength": 0.8,
    }
    hook = resolve_segment_hook(spec, None)
    out = hook(_frame(), 0.5, 0.5, _ctx(params=spec.params))
    assert out.shape == (H, W, 3) and out.dtype == np.uint8

    # 显式 module 省略 callable 仍默认 apply
    defaulted = normalize_effect_spec(
        {"type": "custom", "params": {"module": "myfx.py", "k": 3}}, kind="segment"
    )
    assert defaulted.params == {"module": "myfx.py", "k": 3, "callable": "apply"}


@pytest.mark.parametrize(
    ("params", "needle"),
    [
        ({"preset": "ripple", "module": "myfx.py"}, "module"),
        ({"preset": "ripple", "module": "cutlens.fxpresets"}, "module"),
        ({"preset": "ripple", "module": 123}, "module"),
        ({"preset": "ripple", "callable": "apply"}, "callable"),
        ({"preset": "ripple", "callable": "ripple"}, "callable"),
    ],
)
def test_preset_module_or_callable_conflict_errors(params, needle):
    with pytest.raises(EffectError) as ei:
        normalize_effect_spec({"type": "custom", "params": params}, kind="segment")
    msg = str(ei.value)
    assert "preset" in msg and needle in msg
    assert "同时写" in msg


def test_preset_shorthand_segment_only_for_transitions():
    with pytest.raises(EffectError) as ei:
        normalize_effect_spec(
            {"type": "custom", "params": {"preset": "ripple"}}, kind="transition"
        )
    assert "段内" in str(ei.value)


def test_unknown_preset_error_lists_available_names():
    with pytest.raises(EffectError) as ei:
        normalize_effect_spec(
            {"type": "custom", "params": {"preset": "sparkle"}}, kind="segment"
        )
    msg = str(ei.value)
    assert "sparkle" in msg and "未知特效预设" in msg
    for name in ALL_PRESETS:
        assert name in msg, name

    with pytest.raises(EffectError) as ei2:
        normalize_effect_spec(
            {"type": "custom", "params": {"preset": "  "}}, kind="segment"
        )
    msg2 = str(ei2.value)
    for name in ALL_PRESETS:
        assert name in msg2, name
    assert "非空预设名" in msg2


def test_preset_ctx_params_pass_through_to_preset_fn():
    raw = {
        "preset": "ripple",
        "amplitude_px": 24.0,
        "center": [0.2, 0.5],
        "peak_t": 0.0,
    }
    spec = normalize_effect_spec(
        {"type": "custom", "params": raw}, kind="segment"
    )
    hook = resolve_segment_hook(spec, None)
    frame = _frame()
    ctx = _ctx(params=spec.params, duration=1.0)
    out = hook(frame, 0.0, 0.0, ctx)
    assert ctx["params"] is spec.params
    assert ctx["params"]["amplitude_px"] == 24.0
    assert ctx["params"]["center"] == [0.2, 0.5]
    # peak_t=0 让 t=0 即达峰值（默认 peak_t=None 时 t=0 包络为 0 原样返回）
    assert not np.array_equal(out, frame)
    assert np.array_equal(
        out, fxpresets.ripple(frame, 0.0, 0.0, {**ctx, "params": dict(spec.params)})
    )

    # 不同用户参数（center / amplitude）改变输出
    left = normalize_effect_spec(
        {"type": "custom", "params": {"preset": "ripple", "peak_t": 0.0, "center": [0.2, 0.5]}},
        kind="segment",
    )
    right = normalize_effect_spec(
        {"type": "custom", "params": {"preset": "ripple", "peak_t": 0.0, "center": [0.8, 0.5]}},
        kind="segment",
    )
    out_l = resolve_segment_hook(left, None)(frame, 0.0, 0.0, _ctx(params=left.params))
    out_r = resolve_segment_hook(right, None)(frame, 0.0, 0.0, _ctx(params=right.params))
    assert not np.array_equal(out_l, out_r)

    # 默认参数下 t=0 原样返回（ctx.params 正常传入但不误改默认行为）
    plain = normalize_effect_spec(
        {"type": "custom", "params": {"preset": "ripple"}}, kind="segment"
    )
    plain_hook = resolve_segment_hook(plain, None)
    plain_ctx = _ctx(params=plain.params, duration=1.0)
    assert np.array_equal(plain_hook(frame, 0.0, 0.0, plain_ctx), frame)
    assert not np.array_equal(plain_hook(frame, 0.5, 0.5, plain_ctx), frame)


def test_raw_effectspec_with_preset_works_through_check_and_hook():
    raw = EffectSpec(
        "custom", {"preset": "ripple", "amplitude_px": 12.0, "peak_t": 0.0}
    )
    check_effect_available(raw, None, kind="segment", what="段 1")
    hook = resolve_segment_hook(raw, None, what="段 1")
    frame = _frame()
    out = hook(frame, 0.0, 0.0, _ctx(params=raw.params, duration=1.0))
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert not np.array_equal(out, frame)

    with pytest.raises(EffectError) as ei:
        check_effect_available(
            EffectSpec("custom", {"preset": "sparkle"}),
            None,
            kind="segment",
            what="段 1",
        )
    assert "段 1" in str(ei.value)
    for name in ALL_PRESETS:
        assert name in str(ei.value), name

    # raw EffectSpec 也可直接经 hook：段内正常解析
    raw_hook = resolve_segment_hook(EffectSpec("custom", {"preset": "ripple"}), None)
    assert callable(raw_hook)
    # 但 preset 简写仅限段内：转场 kind 明确拒绝
    with pytest.raises(EffectError) as ei2:
        check_effect_available(
            EffectSpec("custom", {"preset": "ripple"}), None, kind="transition"
        )
    assert "段内" in str(ei2.value)


# ---------------------------------------------------------------------------
# fx list
# ---------------------------------------------------------------------------


def test_fx_list_json_schema_and_content():
    res = runner.invoke(app, ["fx", "list", "--json"])
    assert res.exit_code == 0, res.output
    assert len(res.stdout.splitlines()) == 1
    assert len(res.stdout) < 6000
    data = json.loads(res.stdout)
    assert set(data) == {"schema_version", "ok", "presets", "helpers"}
    assert data["schema_version"] == 1 and data["ok"] is True
    assert [p["name"] for p in data["presets"]] == ALL_PRESETS
    assert len(data["presets"]) == 10
    assert "chain" in ALL_PRESETS
    for p in data["presets"]:
        assert set(p) == {"name", "summary", "params"}
        spec = fxpresets.PRESETS[p["name"]]
        assert p["summary"] == spec["summary"]
        assert p["params"] == {
            key: {"default": meta["default"], "doc": meta["doc"]}
            for key, meta in spec["params"].items()
        }
    ripple = next(p for p in data["presets"] if p["name"] == "ripple")
    assert ripple["params"]["amplitude_px"]["default"] == 9.0
    assert ripple["params"]["center"]["default"] == [0.5, 0.5]
    chain = next(p for p in data["presets"] if p["name"] == "chain")
    assert set(chain["params"]) == {"steps"}
    assert chain["params"]["steps"]["default"] == []
    doc = chain["params"]["steps"]["doc"]
    assert "preset" in doc and "params" in doc and "chain" in doc
    ripple_keys = set(ripple["params"])
    assert {
        "center",
        "amplitude_px",
        "wavelength_px",
        "speed_hz",
        "chroma_px",
        "shimmer",
        "falloff",
        "peak_t",
    } <= ripple_keys

    helpers = data["helpers"]
    assert [h["name"] for h in helpers] == list(fxkit.HELP)
    for h in helpers:
        assert set(h) == {"name", "doc"}
        assert h["doc"] == fxkit.HELP[h["name"]]
    assert {"name": "envelope", "doc": fxkit.HELP["envelope"]} in helpers
    assert len(helpers) == 18


def test_fx_list_json_fields_projection():
    res = runner.invoke(
        app, ["fx", "list", "--json", "--fields", "presets.name,helpers.name"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["schema_version"] == 1
    assert [p["name"] for p in data["presets"]] == ALL_PRESETS
    assert all(set(p) == {"name"} for p in data["presets"])
    assert [h["name"] for h in data["helpers"]] == list(fxkit.HELP)
    assert all(set(h) == {"name"} for h in data["helpers"])


def test_fx_list_text_compact_and_complete():
    res = runner.invoke(app, ["fx", "list"])
    assert res.exit_code == 0, res.output
    out = res.stdout
    assert len(out) < 6000
    assert len(out.splitlines()) < 60
    for name, spec in fxpresets.PRESETS.items():
        assert name in out, name
        assert spec["summary"] in out
        for key in spec["params"]:
            assert key in out, (name, key)
    assert "amplitude_px=9.0" in out
    assert "center=[0.5,0.5]" in out
    for helper in fxkit.HELP:
        assert helper in out
    assert "fx list" in out and "fx new" in out and "preview" in out
    assert "chain" in out and "steps" in out and "特效预设 10 个" in out


# ---------------------------------------------------------------------------
# fx new
# ---------------------------------------------------------------------------


def _parse_snippet_from_text(output: str) -> dict:
    for line in output.splitlines():
        line = line.strip()
        if line.startswith('{"type":"custom"'):
            return json.loads(line)
    raise AssertionError(f"输出里找不到计划片段：{output!r}")


def test_fx_new_skeleton_writes_working_plugin_and_snippet(tmp_path):
    out_path = tmp_path / "myfx.py"
    res = runner.invoke(app, ["fx", "new", str(out_path)])
    assert res.exit_code == 0, res.output
    assert out_path.is_file()
    src = out_path.read_text(encoding="utf-8")
    assert "import cutlens.fxkit as fxkit" in src
    assert "fxkit.envelope" in src and "fxkit.shift" in src
    assert "fxkit.vignette_mask" in src
    assert "def apply(frame, t, u, ctx):" in src
    assert "import numpy as np" in src
    assert str(out_path.resolve()) in res.stdout
    snippet = '{"type":"custom","start_t":0,"end_t":1.5,"params":{"module":"myfx.py","callable":"apply"}}'
    assert snippet in res.stdout
    assert _parse_snippet_from_text(res.stdout) == {
        "type": "custom",
        "start_t": 0,
        "end_t": 1.5,
        "params": {"module": "myfx.py", "callable": "apply"},
    }
    assert "preview" in res.stdout

    spec = normalize_effect_spec(
        {"type": "custom", "params": {"module": "myfx.py", "callable": "apply"}},
        kind="segment",
    )
    check_effect_available(spec, tmp_path, kind="segment", what="段 1")
    hook = resolve_segment_hook(spec, tmp_path)
    frame = _frame()
    ctx = _ctx(params={"strength": 0.6, "shift_px": 12.0}, plan_dir=tmp_path)
    out = hook(frame, 0.5, 0.5, ctx)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert not np.array_equal(out, frame)
    assert np.array_equal(hook(frame, 0.5, 0.5, ctx), out)
    # envelope 在 t=0 为 0：骨架原样返回
    assert np.array_equal(hook(frame, 0.0, 0.0, ctx), frame)


def test_fx_new_preset_wrapper_matches_preset_and_accepts_overrides(tmp_path):
    out_path = tmp_path / "ripple_fx.py"
    res = runner.invoke(
        app,
        [
            "fx",
            "new",
            str(out_path),
            "--preset",
            "ripple",
            "--callable",
            "glow",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["schema_version"] == 1
    assert data["path"] == str(out_path.resolve())
    assert data["module"] == "ripple_fx.py"
    assert data["callable"] == "glow"
    assert data["preset"] == "ripple"
    assert data["plan"] == {
        "type": "custom",
        "start_t": 0,
        "end_t": 1.5,
        "params": {"module": "ripple_fx.py", "callable": "glow"},
    }
    assert data["snippet"] == (
        '{"type":"custom","start_t":0,"end_t":1.5,'
        '"params":{"module":"ripple_fx.py","callable":"glow"}}'
    )
    src = out_path.read_text(encoding="utf-8")
    assert "import cutlens.fxkit as fxkit" in src
    assert "cutlens.fxpresets" in src and "fxpresets.ripple" in src
    assert "def glow(frame, t, u, ctx):" in src
    assert "DEFAULTS" in src and "'amplitude_px': 9.0" in src

    frame = _frame()
    # 默认参数下与直接调用 fxpresets.ripple 一致
    spec_plain = normalize_effect_spec(
        {"type": "custom", "params": {"module": "ripple_fx.py", "callable": "glow"}},
        kind="segment",
    )
    hook_plain = resolve_segment_hook(spec_plain, tmp_path)
    ctx_plain = _ctx(params=spec_plain.params, plan_dir=tmp_path)
    out_plain = hook_plain(frame, 0.5, 0.5, ctx_plain)
    ref_plain = fxpresets.ripple(frame, 0.5, 0.5, {**ctx_plain, "params": {}})
    assert np.array_equal(out_plain, ref_plain)

    # 计划 params 覆盖 DEFAULTS（amplitude_px / peak_t）并传给预设
    spec_override = normalize_effect_spec(
        {
            "type": "custom",
            "params": {
                "module": "ripple_fx.py",
                "callable": "glow",
                "amplitude_px": 18.0,
                "peak_t": 0.0,
            },
        },
        kind="segment",
    )
    hook = resolve_segment_hook(spec_override, tmp_path)
    ctx = _ctx(params=spec_override.params, plan_dir=tmp_path)
    out = hook(frame, 0.0, 0.0, ctx)
    ref = fxpresets.ripple(
        frame, 0.0, 0.0, {**ctx, "params": dict(spec_override.params)}
    )
    assert np.array_equal(out, ref)
    assert not np.array_equal(out, frame)


@pytest.mark.parametrize("name", ALL_PRESETS)
def test_fx_new_preset_wrappers_all_execute(tmp_path, name):
    path = tmp_path / f"{name}_fx.py"
    res = runner.invoke(app, ["fx", "new", str(path), "--preset", name, "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["preset"] == name
    src = path.read_text(encoding="utf-8")
    assert f"fxpresets.{name}" in src
    params = {"module": path.name, "callable": "apply"}
    if name == "chain":
        # chain 必填 steps：在计划 params 里给出合法步骤
        params["steps"] = [
            {"preset": "zoom_pulse", "params": {"count": 2}},
            {"preset": "grain", "params": {"strength": 0.1}},
        ]
    spec = normalize_effect_spec(
        {"type": "custom", "params": params},
        kind="segment",
    )
    hook = resolve_segment_hook(spec, tmp_path)
    frame = _frame(96, 64)
    ctx = _ctx(params=spec.params, w=96, h=64, plan_dir=tmp_path)
    out = hook(frame, 0.5, 0.5, ctx)
    assert out.shape == frame.shape and out.dtype == np.uint8
    ref = fxpresets.PRESETS[name]["fn"](
        frame, 0.5, 0.5, {**ctx, "params": dict(spec.params)}
    )
    assert np.array_equal(out, ref)
    if name == "chain":
        assert not np.array_equal(out, frame)


def test_fx_new_preset_chain_wrapper_runs_with_steps_override(tmp_path):
    out_path = tmp_path / "chain_fx.py"
    res = runner.invoke(
        app, ["fx", "new", str(out_path), "--preset", "chain", "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["preset"] == "chain"
    src = out_path.read_text(encoding="utf-8")
    assert "fxpresets.chain" in src and "'steps'" in src
    params = {
        "module": "chain_fx.py",
        "callable": "apply",
        "steps": [
            {"preset": "zoom_pulse", "params": {"count": 2}},
            {"preset": "grain", "params": {"strength": 0.1}},
        ],
    }
    spec = normalize_effect_spec(
        {"type": "custom", "params": params}, kind="segment"
    )
    hook = resolve_segment_hook(spec, tmp_path)
    frame = _frame(96, 64)
    ctx = _ctx(params=spec.params, w=96, h=64, plan_dir=tmp_path)
    out = hook(frame, 0.5, 0.5, ctx)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert not np.array_equal(out, frame)
    ref = fxpresets.chain(frame, 0.5, 0.5, {**ctx, "params": dict(spec.params)})
    assert np.array_equal(out, ref)


def test_fx_new_preset_alias_and_no_suffix(tmp_path):
    res = runner.invoke(
        app, ["fx", "new", str(tmp_path / "bare"), "--preset", "RGB-SPLIT", "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    path = tmp_path / "bare.py"
    assert data["path"] == str(path.resolve())
    assert data["module"] == "bare.py"
    assert data["preset"] == "rgb_split"
    assert path.is_file()
    assert "fxpresets.rgb_split" in path.read_text(encoding="utf-8")


def test_fx_new_refuses_overwrite_without_force(tmp_path):
    out_path = tmp_path / "exists.py"
    original = "# 原有内容\n"
    out_path.write_text(original, encoding="utf-8")

    res = runner.invoke(app, ["fx", "new", str(out_path)])
    assert res.exit_code == 2
    assert res.stdout == ""
    assert "FX_FILE_EXISTS" in res.stderr and "--force" in res.stderr
    assert out_path.read_text(encoding="utf-8") == original

    res_json = runner.invoke(app, ["fx", "new", str(out_path), "--json"])
    assert res_json.exit_code == 2
    assert len(res_json.stdout.splitlines()) == 1
    data = json.loads(res_json.stdout)
    assert data["ok"] is False and data["schema_version"] == 1
    err = data["error"]
    assert err["code"] == "FX_FILE_EXISTS"
    assert "exists.py" in err["message"]
    assert "--force" in err["hint"]
    assert out_path.read_text(encoding="utf-8") == original

    forced = runner.invoke(app, ["fx", "new", str(out_path), "--force"])
    assert forced.exit_code == 0, forced.output
    src = out_path.read_text(encoding="utf-8")
    assert "import cutlens.fxkit as fxkit" in src
    assert "def apply(frame, t, u, ctx):" in src


def test_fx_new_unknown_preset_structured_error(tmp_path):
    json_path = tmp_path / "bad.py"
    res = runner.invoke(
        app,
        ["fx", "new", str(json_path), "--preset", "sparkle", "--json"],
    )
    assert res.exit_code == 2
    assert not json_path.exists()
    data = json.loads(res.stdout)
    assert data["ok"] is False
    err = data["error"]
    assert err["code"] == "FX_PRESET_UNKNOWN"
    assert "sparkle" in err["message"]
    for name in ALL_PRESETS:
        assert name in err["message"], name
    assert "fx list" in err["hint"]

    text_path = tmp_path / "bad_text.py"
    res_text = runner.invoke(
        app, ["fx", "new", str(text_path), "--preset", "sparkle"]
    )
    assert res_text.exit_code == 2
    assert res_text.stdout == ""
    assert "FX_PRESET_UNKNOWN" in res_text.stderr and "sparkle" in res_text.stderr
    for name in ALL_PRESETS:
        assert name in res_text.stderr, name
    assert not text_path.exists()


@pytest.mark.parametrize(
    ("callable_name", "needle"),
    [
        ("not-valid", "合法函数名"),
        ("class", "合法函数名"),
        ("fxpresets", "合法函数名"),
        ("", "合法函数名"),
        ("_hidden", "合法函数名"),
    ],
)
def test_fx_new_invalid_callable_rejected(tmp_path, callable_name, needle):
    out_path = tmp_path / "bad_callable.py"
    res = runner.invoke(
        app,
        ["fx", "new", str(out_path), "--callable", callable_name, "--json"],
    )
    assert res.exit_code == 2
    assert not out_path.exists()
    data = json.loads(res.stdout)
    assert data["ok"] is False
    assert data["error"]["code"] == "FX_BAD_CALLABLE"
    assert needle in data["error"]["message"]


def test_fx_new_invalid_output_suffix_rejected(tmp_path):
    out_path = tmp_path / "plugin.txt"
    res = runner.invoke(app, ["fx", "new", str(out_path), "--json"])
    assert res.exit_code == 2
    assert not out_path.exists()
    data = json.loads(res.stdout)
    assert data["error"]["code"] == "FX_OUTPUT_INVALID"


# ---------------------------------------------------------------------------
# lint 接受预设简写计划
# ---------------------------------------------------------------------------


def test_lint_accepts_preset_shorthand_plan(tmp_path):
    plan_path = tmp_path / "plan.json"
    plan = {
        "video": "v.mp4",
        "intent": "预设简写",
        "style": "full_clip",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 3.0,
                "reason": "预设简写效果",
                "effects": [
                    {
                        "type": "custom",
                        "start_t": 0.0,
                        "end_t": 1.5,
                        "params": {"preset": "ripple", "amplitude_px": 12},
                    },
                    {
                        "type": "custom",
                        "start_t": 1.5,
                        "end_t": 2.5,
                        "params": {"preset": "flash", "strength": 0.5},
                    },
                ],
            }
        ],
    }
    plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    res = runner.invoke(app, ["lint", str(plan_path), "--style", "full_clip", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["errors"] == 0, data.get("findings")

    # 未知预设：lint 报 R9 并列可用预设名
    plan_bad = {
        **plan,
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 3.0,
                "reason": "未知预设",
                "effects": [
                    {
                        "type": "custom",
                        "start_t": 0.0,
                        "end_t": 1.5,
                        "params": {"preset": "sparkle"},
                    }
                ],
            }
        ],
    }
    bad_path = tmp_path / "bad_plan.json"
    bad_path.write_text(json.dumps(plan_bad, ensure_ascii=False), encoding="utf-8")
    bad = runner.invoke(app, ["lint", str(bad_path), "--style", "full_clip", "--json"])
    assert bad.exit_code == 3, bad.output
    bad_data = json.loads(bad.stdout)
    assert bad_data["ok"] is False
    messages = " ".join(str(f.get("message", "")) for f in bad_data["findings"])
    assert "sparkle" in messages and "未知特效预设" in messages
    for name in ALL_PRESETS:
        assert name in messages, name


# ---------------------------------------------------------------------------
# 预设参数校验：lint / preview
# ---------------------------------------------------------------------------


def _write_preset_plan(
    tmp_path: Path, name: str, video: str, params_list: list[dict]
) -> Path:
    plan = {
        "video": video,
        "intent": "预设参数校验",
        "style": "full_clip",
        "segments": [
            {
                "start_t": 0.0,
                "end_t": 2.0,
                "reason": "预设参数校验",
                "effects": [
                    {
                        "type": "custom",
                        "start_t": 0.0,
                        "end_t": 1.0,
                        "params": params,
                    }
                    for params in params_list
                ],
            }
        ],
    }
    plan_path = tmp_path / name
    plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    return plan_path


def _lint_messages(plan_path: Path) -> tuple[int, str]:
    res = runner.invoke(
        app, ["lint", str(plan_path), "--style", "full_clip", "--json"]
    )
    data = json.loads(res.stdout)
    messages = " ".join(str(f.get("message", "")) for f in data.get("findings", []))
    return res.exit_code, messages


@pytest.mark.parametrize(
    ("params", "needles"),
    [
        (
            {"preset": "ripple", "amplitude": 12},
            ("未知参数 amplitude", "可用", "amplitude_px", "wavelength_px"),
        ),
        ({"preset": "ripple", "amplitude_px": -5}, ("amplitude_px", ">= 0", "-5")),
        ({"preset": "ripple", "center": [0.5]}, ("[x, y]",)),
        ({"preset": "flash", "strength": 2}, ("strength", "[0, 1]")),
        (
            {"preset": "rgb_split", "direction": "diagonal"},
            ("diagonal", "radial/horizontal/vertical"),
        ),
        ({"preset": "grain", "colorful": 1}, ("布尔值", "int")),
    ],
)
def test_lint_rejects_preset_bad_params(tmp_path, params, needles):
    plan_path = _write_preset_plan(tmp_path, "bad.json", "v.mp4", [params])
    code, messages = _lint_messages(plan_path)
    assert code == 3
    for needle in needles:
        assert needle in messages, (needle, messages)


def test_lint_explicit_fxpresets_module_param_validation(tmp_path):
    bad = _write_preset_plan(
        tmp_path,
        "bad_explicit.json",
        "v.mp4",
        [{"module": "cutlens.fxpresets", "callable": "ripple", "amplitude": 8}],
    )
    code, messages = _lint_messages(bad)
    assert code == 3
    assert "未知参数 amplitude" in messages and "amplitude_px" in messages
    for key in fxpresets.PRESETS["ripple"]["params"]:
        assert key in messages, key

    good = _write_preset_plan(
        tmp_path,
        "good_explicit.json",
        "v.mp4",
        [
            {
                "module": "cutlens.fxpresets",
                "callable": "ripple",
                "center": [0.2, 0.5],
                "amplitude_px": 12,
                "peak_t": 0.0,
            }
        ],
    )
    code2, messages2 = _lint_messages(good)
    assert code2 == 0, messages2


def _make_preview_clip(tmp_path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("本机没有 ffmpeg")
    w, h, n, fps = 160, 90, 12, 10.0
    frames = []
    for i in range(n):
        arr = np.empty((h, w, 3), dtype=np.uint8)
        arr[:] = (min(255, i * 20), 60, 120)
        frames.append(arr)
    raw = b"".join(np.ascontiguousarray(f).tobytes() for f in frames)
    path = tmp_path / "clip.mp4"
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:g}",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "8",
            str(path),
        ],
        input=raw,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")[:400]
    return path


def test_preview_rejects_preset_typo_param_and_accepts_valid_plan(tmp_path):
    clip = _make_preview_clip(tmp_path)
    bad = _write_preset_plan(
        tmp_path,
        "bad_preview.json",
        str(clip),
        [{"preset": "ripple", "amplitude": 12}],
    )
    res = runner.invoke(
        app, ["preview", str(bad), "--segment", "1", "--frames", "0", "--json"]
    )
    assert res.exit_code == 1, res.output
    payload = json.loads([ln for ln in res.stdout.splitlines() if ln.strip()][-1])
    assert payload["ok"] is False
    err = payload["error"]
    assert err["code"] == "PREVIEW_FX_FAILED"
    assert "未知参数 amplitude" in err["message"]
    assert "amplitude_px" in err["message"]
    assert "wavelength_px" in err["message"]
    assert "段 1 effects[1]" in err["message"]

    good = _write_preset_plan(
        tmp_path,
        "good_preview.json",
        str(clip),
        [
            {
                "preset": "ripple",
                "center": [0.2, 0.5],
                "amplitude_px": 12.0,
                "peak_t": 0.0,
            }
        ],
    )
    sheet = tmp_path / "good.jpg"
    ok = runner.invoke(
        app,
        [
            "preview",
            str(good),
            "--segment",
            "1",
            "--frames",
            "0",
            "--sheet",
            str(sheet),
            "--json",
        ],
    )
    assert ok.exit_code == 0, ok.output
    good_data = json.loads([ln for ln in ok.stdout.splitlines() if ln.strip()][-1])
    assert good_data["ok"] is True
    assert good_data["sheet"] == str(sheet.resolve())


# ---------------------------------------------------------------------------
# explain fxkit
# ---------------------------------------------------------------------------


def test_explain_fxkit_topic_covers_shorthand_presets_and_workflow():
    res = runner.invoke(app, ["explain", "fxkit"])
    assert res.exit_code == 0, res.output
    text = res.stdout
    assert len(text) <= 1200
    assert '"preset":"ripple"' in text
    assert "cutlens.fxpresets" in text
    assert '"preset":"chain"' in text
    assert "steps" in text and "chain 示例" in text
    assert "可用参数" in text and "未知预设" in text and "可选名" in text
    for name in ALL_PRESETS:
        assert name in text, name
    for needle in (
        "amplitude_px",
        "strength",
        "fxkit",
        "envelope",
        "vignette_mask",
        "blend_screen",
        "fx list",
        "fx new",
        "preview",
        "--preset",
    ):
        assert needle in text, needle
    assert len(explain.TOPICS["fxkit"]["summary"]) <= 40
    assert explain.TOPICS["fxkit"]["summary"] == "自定义特效预设简写与 fxkit 起步"

    as_json = runner.invoke(app, ["explain", "fxkit", "--json"])
    assert as_json.exit_code == 0, as_json.output
    data = json.loads(as_json.stdout)
    assert data == {"ok": True, "topic": "fxkit", "text": explain.TOPICS["fxkit"]["text"]}


# ---------------------------------------------------------------------------
# chain 组合链：lint / preview / 显式 module+callable
# ---------------------------------------------------------------------------

CHAIN_PLAN_PARAMS = {
    "preset": "chain",
    "steps": [
        {"preset": "zoom_pulse", "params": {"amount": 0.06, "count": 2}},
        {"preset": "soft_glow", "params": {"strength": 0.4}},
        {"preset": "grain", "params": {"strength": 0.08}},
    ],
}


def test_lint_accepts_chain_shorthand_and_explicit_module(tmp_path):
    chain_plan = _write_preset_plan(
        tmp_path, "chain.json", "v.mp4", [CHAIN_PLAN_PARAMS]
    )
    code, messages = _lint_messages(chain_plan)
    assert code == 0, messages

    explicit = _write_preset_plan(
        tmp_path,
        "chain_explicit.json",
        "v.mp4",
        [
            {
                "module": "cutlens.fxpresets",
                "callable": "chain",
                "steps": CHAIN_PLAN_PARAMS["steps"],
            }
        ],
    )
    code2, messages2 = _lint_messages(explicit)
    assert code2 == 0, messages2


@pytest.mark.parametrize(
    ("steps", "needles"),
    [
        ([], ("steps", "不能为空")),
        (
            [{"preset": "chain", "params": {"steps": [{"preset": "grain"}]}}],
            ("禁止嵌套", "chain"),
        ),
        ([{"preset": "sparkle"}], ("sparkle", "未知预设", "ripple")),
        (
            [{"preset": "ripple", "params": {"amplitude": 12}}],
            (
                "未知参数 amplitude",
                "可用",
                "amplitude_px",
                "wavelength_px",
                "steps[0]",
            ),
        ),
        (
            [{"preset": "ripple", "name": "x"}],
            ("未知键 name", "preset", "params"),
        ),
        ([{"preset": "flash", "params": {"strength": 2}}], ("strength", "[0, 1]")),
    ],
)
def test_lint_rejects_bad_chain_steps(tmp_path, steps, needles):
    plan_path = _write_preset_plan(
        tmp_path,
        "bad_chain.json",
        "v.mp4",
        [{"preset": "chain", "steps": steps}],
    )
    code, messages = _lint_messages(plan_path)
    assert code == 3
    for needle in needles:
        assert needle in messages, (needle, messages)


def test_lint_rejects_chain_missing_steps_and_bad_explicit(tmp_path):
    plan_path = _write_preset_plan(
        tmp_path, "no_chain_steps.json", "v.mp4", [{"preset": "chain"}]
    )
    code, messages = _lint_messages(plan_path)
    assert code == 3
    assert "steps" in messages and ("必填" in messages or "不能为空" in messages)

    explicit_bad = _write_preset_plan(
        tmp_path,
        "explicit_chain_bad.json",
        "v.mp4",
        [
            {
                "module": "cutlens.fxpresets",
                "callable": "chain",
                "steps": [{"preset": "ripple", "params": {"amplitude": 8}}],
            }
        ],
    )
    code2, messages2 = _lint_messages(explicit_bad)
    assert code2 == 3
    assert "未知参数 amplitude" in messages2 and "amplitude_px" in messages2
    assert "wavelength_px" in messages2


def test_lint_brief_keeps_full_preset_validation_messages(tmp_path):
    typo = _write_preset_plan(
        tmp_path,
        "brief_typo.json",
        "v.mp4",
        [{"preset": "ripple", "amplitude": 12}],
    )
    res = runner.invoke(
        app, ["lint", str(typo), "--style", "full_clip", "--json", "--brief"]
    )
    assert res.exit_code == 3, res.output
    assert len(res.stdout.splitlines()) == 1
    data = json.loads(res.stdout)
    assert set(data) == {"ok", "errors", "warnings", "suppressed"}
    assert data["ok"] is False and data["warnings"] == []
    msg = data["errors"][0]["message"]
    assert set(data["errors"][0]) == {"code", "message"}
    assert data["errors"][0]["code"] == "R9"
    assert len(msg) > agentout.BRIEF_MESSAGE_MAX
    assert len(msg) <= agentout.BRIEF_LINT_MESSAGE_MAX
    assert msg == (
        "段 1 effects[1]：预设 ripple：未知参数 amplitude"
        "（可用：center, amplitude_px, wavelength_px, speed_hz,"
        " chroma_px, shimmer, falloff, peak_t）"
    )

    full = runner.invoke(app, ["lint", str(typo), "--style", "full_clip", "--json"])
    assert full.exit_code == 3
    assert len(res.stdout) <= len(full.stdout)
    brief_text = runner.invoke(
        app, ["lint", str(typo), "--style", "full_clip", "--brief"]
    )
    assert brief_text.exit_code == 3
    lines = brief_text.stdout.strip().splitlines()
    assert lines == ["lint ok=false errors=1 warnings=0 suppressed=0"]

    nested = _write_preset_plan(
        tmp_path,
        "brief_chain_nested.json",
        "v.mp4",
        [
            {
                "preset": "chain",
                "steps": [{"preset": "chain", "params": {"steps": [{"preset": "grain"}]}}],
            }
        ],
    )
    nested_res = runner.invoke(
        app, ["lint", str(nested), "--style", "full_clip", "--json", "--brief"]
    )
    assert nested_res.exit_code == 3, nested_res.output
    nested_msg = json.loads(nested_res.stdout)["errors"][0]["message"]
    assert len(nested_msg) <= agentout.BRIEF_LINT_MESSAGE_MAX
    assert nested_msg == (
        "段 1 effects[1]：预设 chain 参数 steps[0] 禁止嵌套 chain："
        "步骤 preset 不能再是 chain（请展开子步骤，可选 "
        "ripple/shake/zoom_pulse/flash/vignette/grain/rgb_split/glitch/soft_glow）"
    )
    assert nested_msg.endswith("soft_glow）")

    unknown_sub = _write_preset_plan(
        tmp_path,
        "brief_chain_unknown.json",
        "v.mp4",
        [{"preset": "chain", "steps": [{"preset": "sparkle"}]}],
    )
    unknown_res = runner.invoke(
        app, ["lint", str(unknown_sub), "--style", "full_clip", "--json", "--brief"]
    )
    assert unknown_res.exit_code == 3, unknown_res.output
    unknown_msg = json.loads(unknown_res.stdout)["errors"][0]["message"]
    assert unknown_msg == (
        "段 1 effects[1]：预设 chain 参数 steps[0] 未知预设 'sparkle'"
        "（可选 ripple/shake/zoom_pulse/flash/vignette/grain/rgb_split/glitch/soft_glow）"
    )

    too_long = _write_preset_plan(
        tmp_path,
        "brief_too_long.json",
        "v.mp4",
        [{"preset": "ripple", "amplitude_px": "x" * 250}],
    )
    long_res = runner.invoke(
        app, ["lint", str(too_long), "--style", "full_clip", "--json", "--brief"]
    )
    assert long_res.exit_code == 3, long_res.output
    long_msg = json.loads(long_res.stdout)["errors"][0]["message"]
    assert len(long_msg) == agentout.BRIEF_LINT_MESSAGE_MAX
    assert long_msg.endswith("…")
    long_full = runner.invoke(
        app, ["lint", str(too_long), "--style", "full_clip", "--json"]
    )
    assert len(json.loads(long_full.stdout)["findings"][0]["message"]) > len(long_msg)


def test_preview_accepts_chain_and_rejects_bad_chain_step(tmp_path):
    clip = _make_preview_clip(tmp_path)
    bad = _write_preset_plan(
        tmp_path,
        "bad_chain_preview.json",
        str(clip),
        [
            {
                "preset": "chain",
                "steps": [
                    {"preset": "zoom_pulse", "params": {"count": 2}},
                    {"preset": "ripple", "params": {"amplitude": 12}},
                ],
            }
        ],
    )
    res = runner.invoke(
        app, ["preview", str(bad), "--segment", "1", "--frames", "0", "--json"]
    )
    assert res.exit_code == 1, res.output
    payload = json.loads([ln for ln in res.stdout.splitlines() if ln.strip()][-1])
    assert payload["ok"] is False
    err = payload["error"]
    assert err["code"] == "PREVIEW_FX_FAILED"
    assert "未知参数 amplitude" in err["message"]
    assert "amplitude_px" in err["message"]
    assert "wavelength_px" in err["message"]
    assert "steps[1]" in err["message"]
    assert "段 1 effects[1]" in err["message"]

    good = _write_preset_plan(
        tmp_path, "good_chain_preview.json", str(clip), [CHAIN_PLAN_PARAMS]
    )
    sheet = tmp_path / "chain.jpg"
    ok = runner.invoke(
        app,
        [
            "preview",
            str(good),
            "--segment",
            "1",
            "--frames",
            "0",
            "--sheet",
            str(sheet),
            "--json",
        ],
    )
    assert ok.exit_code == 0, ok.output
    data = json.loads([ln for ln in ok.stdout.splitlines() if ln.strip()][-1])
    assert data["ok"] is True
    assert data["sheet"] == str(sheet.resolve())
