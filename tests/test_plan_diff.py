"""plan diff 快照：稳定指纹、增量 delta、快照幂等/latest、CLI 与 render 自动留痕。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cutlens.cli import app
from cutlens.plansnap import (
    GLOBAL_KEYS,
    PlansnapError,
    diff_plan,
    format_diff_text,
    list_snapshots,
    normalize_plan,
    plan_fingerprint,
    resolve_snapshot,
    save_snapshot,
    segment_fingerprints,
    snapshot_path,
)
from cutlens.workspace import Workspace

runner = CliRunner()


def _plan() -> dict:
    return {
        "video": "vid-a",
        "intent": "测试",
        "segments": [
            {"start_t": 0.0, "end_t": 2.0, "reason": "开场"},
            {"start_t": 2.0, "end_t": 4.0, "reason": "中段"},
            {"start_t": 4.0, "end_t": 6.0, "reason": "结尾"},
        ],
    }


def _invoke(args: list[object]):
    return runner.invoke(app, [str(a) for a in args])


def _json_stdout(res, exit_code: int = 0) -> dict:
    assert res.exit_code == exit_code, res.output
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"应只输出一行 JSON：{res.stdout!r}"
    return json.loads(lines[0])


def _write(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


# ── 规范化与指纹 ──────────────────────────────────────────────────


def test_fingerprint_ignores_key_order_whitespace_and_unknown_fields(tmp_path):
    pretty = tmp_path / "pretty.json"
    pretty.write_text(
        """{
  "intent": "测试",
  "video": "vid-a",
  "unknown_top": {"x": 1},
  "segments": [
    {"reason": "开场", "end_t": 2, "start_t": 0, "note": "忽略我"},
    {"end_t": 4.0, "start_t": 2.0, "reason": " 中段 "},
    {"start_t": 4, "end_t": 6.0, "reason": "结尾", "effects": null}
  ]
}""",
        encoding="utf-8",
    )
    compact = _write(tmp_path / "compact.json", _plan())
    from cutlens.plansnap import load_plan_document

    plan_a = load_plan_document(pretty)
    plan_b = load_plan_document(compact)
    assert normalize_plan(plan_a) == normalize_plan(plan_b)
    assert segment_fingerprints(plan_a) == segment_fingerprints(plan_b)
    assert plan_fingerprint(plan_a) == plan_fingerprint(plan_b)
    delta = diff_plan(plan_a, plan_b)
    assert delta["changed"] is False
    assert delta["summary"] == "3 段：0 段变更、3 段未变（可跳过重读）"
    assert delta["film"]["affected_range"] is None


@pytest.mark.parametrize(
    ("field", "new_value"),
    [
        ("start_t", 2.5),
        ("end_t", 4.5),
        ("reason", "中段改"),
        ("video", "vid-b"),
        ("transition_after", "fade_black"),
        ("effects", [{"type": "fade", "duration": 0.3}]),
        ("matte", {"target": "cat"}),
    ],
)
def test_segment_fingerprint_changes_on_semantic_edit(field: str, new_value: object):
    base = _plan()
    edited = _plan()
    edited["segments"][1][field] = new_value
    base_fps = segment_fingerprints(base)
    edited_fps = segment_fingerprints(edited)
    assert edited_fps[1] != base_fps[1]
    assert edited_fps[0] == base_fps[0]
    assert edited_fps[2] == base_fps[2]


def test_normalize_defaults_alias_and_idempotence():
    a = {"video": "v", "segments": [{"start_t": 2, "end_t": 4}]}
    b = {
        "video": "v",
        "unknown": {"ignored": True},
        "segments": [
            {
                "start_t": 2.0,
                "end_t": 4.0,
                "reason": "",
                "transition_after": None,
                "effects": [],
                "matte": None,
                "extra": "ignored",
            }
        ],
    }
    assert normalize_plan(a) == normalize_plan(b)
    assert plan_fingerprint(a) == plan_fingerprint(b)
    once = normalize_plan(a)
    assert normalize_plan(once) == once

    with_sub = _plan()
    with_sub["subtitles"] = {
        "file": "subs.srt",
        "cues": [{"start": 0, "end": 1.0, "text": "hi"}],
        "style": {"size": 32},
    }
    alias = dict(with_sub)
    alias["subtitle"] = alias.pop("subtitles")
    assert plan_fingerprint(with_sub) == plan_fingerprint(alias)


def test_unknown_field_or_whitespace_edit_is_not_a_change():
    old = _plan()
    new = _plan()
    new["comment"] = "改了个无关字段"
    new["segments"][0]["note"] = "另一个无关字段"
    new["segments"][1]["reason"] = " 中段 "
    delta = diff_plan(old, new)
    assert delta["changed"] is False
    assert delta["counts"]["modified"] == 0


# ── diff 正确性 ───────────────────────────────────────────────────


def test_diff_modified_summary_and_film_impact():
    old = _plan()
    new = _plan()
    new["segments"][1]["end_t"] = 5.0
    new["segments"][1]["reason"] = "中段改"
    delta = diff_plan(old, new)
    assert delta["changed"] is True
    assert delta["counts"] == {
        "old_segments": 3,
        "segments": 3,
        "added": 0,
        "removed": 0,
        "modified": 1,
        "unchanged": 2,
        "global": 0,
    }
    assert delta["summary"] == "3 段：1 段修改、2 段未变（可跳过重读）"
    assert delta["unchanged_indexes"] == [1, 3]
    assert delta["unchanged_count"] == 2
    old_fps = segment_fingerprints(old)
    new_fps = segment_fingerprints(new)
    mod = delta["modified"][0]
    assert mod["index"] == 2 and mod["old_index"] == 2
    assert mod["old_rev"] == old_fps[1][:12]
    assert mod["rev"] == new_fps[1][:12]
    assert [(c["field"], c["old"], c["new"]) for c in mod["changes"]] == [
        ("end_t", 4.0, 5.0),
        ("reason", "中段", "中段改"),
    ]
    assert mod["duration"] == {"old": 2.0, "new": 3.0, "delta": 1.0}
    assert mod["film"] == {
        "old_start": 2.0,
        "old_end": 4.0,
        "new_start": 2.0,
        "new_end": 5.0,
    }
    film = delta["film"]
    assert film["old_duration"] == 6.0
    assert film["new_duration"] == 7.0
    assert film["delta"] == 1.0
    assert film["affected_range"] == {"start": 2.0, "end": 7.0}


def test_diff_added_and_removed_without_false_modifications():
    old = _plan()
    inserted = _plan()
    inserted["segments"] = [
        old["segments"][0],
        {"start_t": 0.0, "end_t": 1.0, "reason": "插段"},
        old["segments"][1],
        old["segments"][2],
    ]
    delta = diff_plan(old, inserted)
    assert delta["counts"]["added"] == 1
    assert delta["counts"]["removed"] == 0
    assert delta["counts"]["modified"] == 0
    assert delta["unchanged_indexes"] == [1, 3, 4]
    assert delta["summary"] == "4 段：1 段新增、3 段未变（可跳过重读）"
    added = delta["added"][0]
    assert added["index"] == 2 and added["reason"] == "插段"
    assert added["rev"] == segment_fingerprints(inserted)[1][:12]
    assert (added["duration"], added["film_start"], added["film_end"]) == (1.0, 2.0, 3.0)
    assert delta["film"]["old_duration"] == 6.0
    assert delta["film"]["new_duration"] == 7.0
    assert delta["film"]["affected_range"] == {"start": 2.0, "end": 7.0}

    removed_plan = _plan()
    removed_plan["segments"] = [old["segments"][0], old["segments"][2]]
    delta2 = diff_plan(old, removed_plan)
    assert delta2["counts"]["removed"] == 1
    assert delta2["counts"]["added"] == 0
    assert delta2["counts"]["modified"] == 0
    assert delta2["unchanged_indexes"] == [1, 2]
    assert delta2["summary"] == "2 段：1 段删除、2 段未变（可跳过重读）"
    removed = delta2["removed"][0]
    assert removed["old_index"] == 2 and removed["reason"] == "中段"
    assert removed["rev"] == segment_fingerprints(old)[1][:12]
    assert (removed["duration"], removed["film_start"], removed["film_end"]) == (
        2.0,
        2.0,
        4.0,
    )
    assert delta2["film"]["old_duration"] == 6.0
    assert delta2["film"]["new_duration"] == 4.0
    assert delta2["film"]["delta"] == -2.0
    assert delta2["film"]["affected_range"] == {"start": 2.0, "end": 6.0}


def test_diff_replace_and_global_fields_with_fade_out():
    old = _plan()
    new = _plan()
    new["segments"][1] = {
        "start_t": 2.0,
        "end_t": 4.0,
        "reason": "完全换掉",
        "effects": [{"type": "fade", "start_t": 0, "duration": 0.5}],
    }
    delta = diff_plan(old, new)
    assert delta["counts"]["modified"] == 1
    assert delta["counts"]["added"] == 0 and delta["counts"]["removed"] == 0
    mod = delta["modified"][0]
    assert [c["field"] for c in mod["changes"]] == ["reason", "effects"]
    assert mod["duration"]["delta"] == 0.0
    assert delta["film"]["affected_range"] == {"start": 2.0, "end": 4.0}

    fade = _plan()
    fade["fade_out"] = 1.0
    delta2 = diff_plan(old, fade)
    assert delta2["counts"]["modified"] == 0
    assert delta2["counts"]["unchanged"] == 3
    assert [c["field"] for c in delta2["global"]] == ["fade_out", "black_tail"]
    assert delta2["summary"] == (
        "3 段：0 段变更、3 段未变（可跳过重读）；全局 2 项变更"
    )
    assert delta2["film"]["old_duration"] == 6.0
    assert delta2["film"]["new_duration"] == 6.5
    assert delta2["film"]["affected_range"] == {"start": 5.0, "end": 6.5}

    changed_all = _plan()
    changed_all["video"] = "vid-z"
    changed_all["intent"] = "新意图"
    changed_all["style"] = "noir"
    changed_all["fade_in"] = 0.5
    changed_all["black_head"] = 0.5
    changed_all["fade_out"] = 1.0
    changed_all["black_tail"] = 0.5
    changed_all["subtitles"] = {"cues": [{"start": 0, "end": 1, "text": "字幕"}]}
    delta3 = diff_plan(old, changed_all)
    assert [c["field"] for c in delta3["global"]] == list(GLOBAL_KEYS)
    assert delta3["counts"]["unchanged"] == 3
    assert delta3["film"]["old_duration"] == 6.0
    assert delta3["film"]["new_duration"] == 7.0
    assert delta3["film"]["affected_range"] == {"start": 0.0, "end": 7.0}
    assert delta3["summary"].endswith("；全局 8 项变更")


def test_diff_with_overlap_transition_estimates_film_timeline():
    old = {
        "video": "v",
        "segments": [
            {"start_t": 0.0, "end_t": 4.0, "reason": "a"},
            {
                "start_t": 4.0,
                "end_t": 8.0,
                "reason": "b",
                "transition_after": {"overlap": 1.0, "effect": "fade"},
            },
            {"start_t": 8.0, "end_t": 12.0, "reason": "c"},
        ],
    }
    new = json.loads(json.dumps(old))
    new["segments"][2]["reason"] = "c2"
    delta = diff_plan(old, new)
    # 重叠 1s：4 + (4-1) + 1 + (4-1) = 11s；重叠区间属于第二段之后（成片 7~8s）
    assert delta["film"]["old_duration"] == 11.0
    assert delta["modified"][0]["index"] == 3
    assert delta["modified"][0]["film"]["new_start"] == 8.0
    assert delta["modified"][0]["film"]["new_end"] == 11.0


def test_diff_with_overlap_duration_alias_estimates_film_timeline():
    old = {
        "video": "v",
        "segments": [
            {"start_t": 0.0, "end_t": 4.0, "reason": "a"},
            {
                "start_t": 4.0,
                "end_t": 8.0,
                "reason": "b",
                "transition_after": {"duration": 1.0, "effect": "dissolve"},
            },
            {"start_t": 8.0, "end_t": 12.0, "reason": "c"},
        ],
    }
    new = json.loads(json.dumps(old))
    new["segments"][2]["reason"] = "c 改"
    delta = diff_plan(old, new)
    # duration 是 overlap 的等价别名：4 + (4-1) + 1 + (4-1) = 11s
    assert delta["film"]["old_duration"] == 11.0
    assert delta["film"]["new_duration"] == 11.0
    assert delta["modified"][0]["index"] == 3
    assert delta["modified"][0]["film"]["new_start"] == 8.0
    assert delta["modified"][0]["film"]["new_end"] == 11.0
    assert delta["film"]["affected_range"] == {"start": 8.0, "end": 11.0}


# ── 快照存储 ──────────────────────────────────────────────────────


def test_snapshot_idempotent_latest_and_prefix_resolution(tmp_path):
    root = tmp_path / "ws"
    plan = _plan()
    s1 = save_snapshot(
        root, plan, source="manual", source_plan=tmp_path / "plan.json"
    )
    assert s1["created"] is True
    assert s1["snapshot"] == plan_fingerprint(plan)
    assert len(s1["snapshot"]) == 64
    assert s1["rev"] == s1["snapshot"][:12]
    assert s1["segment_count"] == 3
    snap_file = snapshot_path(root, s1["snapshot"])
    assert snap_file.is_file()
    original_bytes = snap_file.read_bytes()

    equiv = _plan()
    equiv["extra"] = "ignored"
    equiv["segments"][0]["start_t"] = 0
    equiv["segments"][1]["reason"] = " 中段 "
    s2 = save_snapshot(root, equiv, source="render")
    assert s2["snapshot"] == s1["snapshot"]
    assert s2["created"] is False
    assert s2["created_at"] == s1["created_at"]
    assert s2["source"] == "manual"
    assert snap_file.read_bytes() == original_bytes
    assert len(list((root / "plans" / "snapshots").glob("*.json"))) == 1
    latest = json.loads(
        (root / "plans" / "latest.json").read_text(encoding="utf-8")
    )
    assert latest["snapshot"] == s1["snapshot"]

    resolved = resolve_snapshot(root, "last")
    assert resolved["snapshot"] == s1["snapshot"]
    assert resolved["plan"] == normalize_plan(plan)

    plan2 = _plan()
    plan2["segments"][1]["end_t"] = 5.0
    s3 = save_snapshot(root, plan2, source="render --dry-run")
    assert s3["snapshot"] != s1["snapshot"]
    assert s3["created"] is True
    assert resolve_snapshot(root, "last")["snapshot"] == s3["snapshot"]
    assert resolve_snapshot(root, s1["snapshot"][:10])["snapshot"] == s1["snapshot"]
    assert resolve_snapshot(root, s3["snapshot"])["snapshot"] == s3["snapshot"]

    listing = list_snapshots(root)
    assert listing["count"] == 2
    assert listing["latest"] == s3["snapshot"]
    by_id = {item["snapshot"]: item for item in listing["snapshots"]}
    assert by_id[s1["snapshot"]]["latest"] is False
    assert by_id[s3["snapshot"]]["latest"] is True
    assert by_id[s1["snapshot"]]["rev"] == s1["rev"]
    assert by_id[s1["snapshot"]]["source"] == "manual"


def test_snapshot_errors_missing_unknown_corrupt_tampered_and_ambiguous(tmp_path):
    root = tmp_path / "ws"
    with pytest.raises(PlansnapError) as ei:
        resolve_snapshot(root, "last")
    assert ei.value.code == "SNAPSHOT_MISSING"
    assert ei.value.hint

    snap = save_snapshot(root, _plan())
    with pytest.raises(PlansnapError) as ei2:
        resolve_snapshot(root, "deadbeef")
    assert ei2.value.code == "SNAPSHOT_NOT_FOUND"
    assert ei2.value.hint

    corrupt_root = tmp_path / "corrupt"
    snap2 = save_snapshot(corrupt_root, _plan())
    snapshot_path(corrupt_root, snap2["snapshot"]).write_text(
        "{bad json", encoding="utf-8"
    )
    with pytest.raises(PlansnapError) as ei3:
        resolve_snapshot(corrupt_root, "last")
    assert ei3.value.code == "SNAPSHOT_INVALID"
    assert ei3.value.hint

    tamper_root = tmp_path / "tamper"
    snap3 = save_snapshot(tamper_root, _plan())
    sp = snapshot_path(tamper_root, snap3["snapshot"])
    data = json.loads(sp.read_text(encoding="utf-8"))
    data["plan"]["segments"][0]["reason"] = "被篡改"
    sp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(PlansnapError) as ei4:
        resolve_snapshot(tamper_root, snap3["snapshot"])
    assert ei4.value.code == "SNAPSHOT_INVALID"

    latest_bad_root = tmp_path / "latest_bad"
    save_snapshot(latest_bad_root, _plan())
    (latest_bad_root / "plans" / "latest.json").write_text(
        "{not json", encoding="utf-8"
    )
    with pytest.raises(PlansnapError) as ei5:
        resolve_snapshot(latest_bad_root, "last")
    assert ei5.value.code == "SNAPSHOT_INVALID"

    amb_root = tmp_path / "ambiguous"
    seen: dict[str, dict] = {}
    pair: tuple[dict, dict] | None = None
    for i in range(300):
        candidate = _plan()
        candidate["segments"][0]["reason"] = f"r{i}"
        prefix = plan_fingerprint(candidate)[0]
        if prefix in seen:
            pair = (seen[prefix], candidate)
            break
        seen[prefix] = candidate
    assert pair is not None
    sa = save_snapshot(amb_root, pair[0])
    sb = save_snapshot(amb_root, pair[1])
    common = ""
    for x, y in zip(sa["snapshot"], sb["snapshot"], strict=True):
        if x != y:
            break
        common += x
    assert common
    with pytest.raises(PlansnapError) as ei6:
        resolve_snapshot(amb_root, common)
    assert ei6.value.code == "SNAPSHOT_AMBIGUOUS"
    assert snap["snapshot"] == plan_fingerprint(_plan())


def test_snapshot_resave_heals_corrupt_or_tampered(tmp_path):
    corrupt_root = tmp_path / "corrupt_heal"
    s1 = save_snapshot(corrupt_root, _plan())
    sp1 = snapshot_path(corrupt_root, s1["snapshot"])
    sp1.write_text("{broken json", encoding="utf-8")
    with pytest.raises(PlansnapError) as ei:
        resolve_snapshot(corrupt_root, "last")
    assert ei.value.code == "SNAPSHOT_INVALID"
    healed = save_snapshot(corrupt_root, _plan(), source="manual")
    assert healed["snapshot"] == s1["snapshot"]
    assert healed["created"] is True
    assert resolve_snapshot(corrupt_root, "last")["plan"] == normalize_plan(_plan())

    tamper_root = tmp_path / "tamper_heal"
    s2 = save_snapshot(tamper_root, _plan())
    sp2 = snapshot_path(tamper_root, s2["snapshot"])
    data = json.loads(sp2.read_text(encoding="utf-8"))
    data["plan"]["segments"][0]["reason"] = "被篡改"
    sp2.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(PlansnapError) as ei2:
        resolve_snapshot(tamper_root, "last")
    assert ei2.value.code == "SNAPSHOT_INVALID"
    healed2 = save_snapshot(tamper_root, _plan(), source="manual")
    assert healed2["snapshot"] == s2["snapshot"]
    assert healed2["created"] is True
    assert resolve_snapshot(tamper_root, "last")["plan"] == normalize_plan(_plan())

    id_root = tmp_path / "id_heal"
    s3 = save_snapshot(id_root, _plan())
    sp3 = snapshot_path(id_root, s3["snapshot"])
    data3 = json.loads(sp3.read_text(encoding="utf-8"))
    data3["snapshot"] = "0" * 64
    sp3.write_text(json.dumps(data3, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(PlansnapError) as ei3:
        resolve_snapshot(id_root, "last")
    assert ei3.value.code == "SNAPSHOT_INVALID"
    healed3 = save_snapshot(id_root, _plan(), source="manual")
    assert healed3["snapshot"] == s3["snapshot"]
    assert healed3["created"] is True
    assert resolve_snapshot(id_root, "last")["snapshot"] == s3["snapshot"]


# ── CLI：plan snapshot / snapshots / diff ─────────────────────────


def test_cli_snapshot_snapshots_and_diff_json(tmp_path):
    ws = tmp_path / "ws"
    pf = tmp_path / "plan.json"
    old = _plan()
    _write(pf, old)

    snap = _json_stdout(_invoke(["plan", "snapshot", pf, "-w", ws, "--json"]))
    assert snap["schema_version"] == 1 and snap["ok"] is True
    assert snap["created"] is True
    assert snap["snapshot"] == plan_fingerprint(old)
    assert snap["rev"] == snap["snapshot"][:12]
    assert snap["segment_count"] == 3
    assert snap["snapshots_dir"] == str((ws / "plans" / "snapshots").resolve())

    again = _json_stdout(_invoke(["plan", "snapshot", pf, "-w", ws, "--json"]))
    assert again["created"] is False and again["snapshot"] == snap["snapshot"]

    listing = _json_stdout(_invoke(["plan", "snapshots", "-w", ws, "--json"]))
    assert listing["schema_version"] == 1 and listing["ok"] is True
    assert listing["count"] == 1 and listing["latest"] == snap["snapshot"]
    item = listing["snapshots"][0]
    assert item["latest"] is True
    assert item["rev"] == snap["rev"]
    assert item["segment_count"] == 3
    assert item["source"] == "manual"
    assert item["source_plan"] == str(pf.resolve())

    new = _plan()
    new["segments"][1]["end_t"] = 5.0
    _write(pf, new)
    delta = _json_stdout(
        _invoke(["plan", "diff", pf, "-w", ws, "--against", "last", "--json"])
    )
    assert delta["schema_version"] == 1 and delta["ok"] is True
    assert delta["against"]["snapshot"] == snap["snapshot"]
    assert delta["against"]["rev"] == snap["rev"]
    assert delta["new"]["fingerprint"] == plan_fingerprint(new)
    assert delta["new"]["rev"] == plan_fingerprint(new)[:12]
    assert delta["new"]["segment_count"] == 3
    assert delta["changed"] is True
    assert delta["summary"] == "3 段：1 段修改、2 段未变（可跳过重读）"
    assert delta["counts"]["modified"] == 1
    assert delta["unchanged_count"] == 2
    assert delta["unchanged_indexes"] == [1, 3]
    assert delta["modified"][0]["index"] == 2
    assert delta["modified"][0]["changes"][0]["field"] == "end_t"
    assert delta["film"]["delta"] == 1.0
    assert delta["film"]["affected_range"] == {"start": 2.0, "end": 7.0}

    by_prefix = _json_stdout(
        _invoke(["plan", "diff", pf, "-w", ws, "--against", snap["rev"][:10], "--json"])
    )
    assert by_prefix["against"]["snapshot"] == snap["snapshot"]
    assert by_prefix["summary"] == delta["summary"]

    proj = _json_stdout(
        _invoke(
            [
                "plan",
                "diff",
                pf,
                "-w",
                ws,
                "--json",
                "--fields",
                "summary,counts.modified,unchanged_indexes,modified.changes.field",
            ]
        )
    )
    assert list(proj) == [
        "schema_version",
        "ok",
        "summary",
        "counts",
        "unchanged_indexes",
        "modified",
    ]
    assert proj["summary"] == delta["summary"]
    assert proj["counts"]["modified"] == 1
    assert proj["unchanged_indexes"] == [1, 3]
    assert proj["modified"][0]["changes"][0]["field"] == "end_t"


def test_cli_diff_text_summary_and_empty_snapshots(tmp_path):
    ws = tmp_path / "ws"
    pf = tmp_path / "plan.json"
    old = _plan()
    _write(pf, old)
    _json_stdout(_invoke(["plan", "snapshot", pf, "-w", ws, "--json"]))

    new = _plan()
    new["segments"][1]["end_t"] = 5.0
    new["segments"][1]["reason"] = "中段改"
    _write(pf, new)
    res = _invoke(["plan", "diff", pf, "-w", ws])
    assert res.exit_code == 0, res.output
    lines = res.stdout.splitlines()
    assert lines[0] == "3 段：1 段修改、2 段未变（可跳过重读）"
    assert "~ 段 2" in res.stdout
    assert "end_t 4→5" in res.stdout
    assert "reason \"中段\"→\"中段改\"" in res.stdout
    assert "受影响成片时间 2.00~7.00s" in res.stdout
    assert "未变段（可跳过重读）：1,3" in res.stdout
    assert format_diff_text(diff_plan(old, new)) == res.stdout.rstrip("\n")

    summ = _invoke(["plan", "diff", pf, "-w", ws, "--summary"])
    assert summ.exit_code == 0
    assert summ.stdout.strip() == lines[0]
    assert len(summ.stdout.strip().splitlines()) == 1

    _write(pf, old)
    same = _invoke(["plan", "diff", pf, "-w", ws, "--summary"])
    assert same.stdout.strip() == "3 段：0 段变更、3 段未变（可跳过重读）"

    snap_txt = _invoke(["plan", "snapshot", pf, "-w", ws])
    assert snap_txt.exit_code == 0 and "快照已存在" in snap_txt.stdout
    list_txt = _invoke(["plan", "snapshots", "-w", ws])
    assert list_txt.exit_code == 0
    assert "plan 快照：1 个" in list_txt.stdout
    assert "* " in list_txt.stdout

    empty_ws = tmp_path / "empty_ws"
    empty_json = _json_stdout(_invoke(["plan", "snapshots", "-w", empty_ws, "--json"]))
    assert empty_json["ok"] is True and empty_json["count"] == 0
    assert empty_json["latest"] is None
    empty_txt = _invoke(["plan", "snapshots", "-w", empty_ws])
    assert empty_txt.exit_code == 0 and "尚无快照" in empty_txt.stdout


def test_cli_structured_errors_and_exit_codes(tmp_path):
    ws = tmp_path / "ws"
    pf = _write(tmp_path / "plan.json", _plan())

    no_snap = _invoke(["plan", "diff", pf, "-w", ws, "--json"])
    data = _json_stdout(no_snap, exit_code=1)
    assert data["schema_version"] == 1 and data["ok"] is False
    assert data["error"]["code"] == "SNAPSHOT_MISSING"
    assert data["error"]["message"] and data["error"]["hint"]
    txt = _invoke(["plan", "diff", pf, "-w", ws])
    assert txt.exit_code == 1 and "错误" in txt.output and "快照" in txt.output

    snap = _json_stdout(_invoke(["plan", "snapshot", pf, "-w", ws, "--json"]))

    unknown = _invoke(["plan", "diff", pf, "-w", ws, "--against", "deadbeef", "--json"])
    data = _json_stdout(unknown, exit_code=1)
    assert data["error"]["code"] == "SNAPSHOT_NOT_FOUND"
    assert data["error"]["hint"]

    missing = tmp_path / "nope.json"
    for args in (
        ["plan", "diff", missing, "-w", ws, "--json"],
        ["plan", "snapshot", missing, "-w", ws, "--json"],
    ):
        res = _invoke(args)
        data = _json_stdout(res, exit_code=1)
        assert data["error"]["code"] == "PLAN_NOT_FOUND"
        assert data["error"]["hint"]

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad", encoding="utf-8")
    res = _invoke(["plan", "diff", bad_json, "-w", ws, "--json"])
    data = _json_stdout(res, exit_code=1)
    assert data["error"]["code"] == "PLAN_INVALID"
    assert "第 1 行" in data["error"]["message"]
    assert data["error"]["hint"]

    bad_seg = _write(
        tmp_path / "bad_seg.json", {"segments": [{"start_t": 2, "end_t": 1}]}
    )
    res = _invoke(["plan", "diff", bad_seg, "-w", ws, "--json"])
    data = _json_stdout(res, exit_code=1)
    assert data["error"]["code"] == "PLAN_INVALID"
    res2 = _invoke(["plan", "snapshot", bad_seg, "-w", ws])
    assert res2.exit_code == 1 and "end_t 必须大于 start_t" in res2.output

    snapshot_path(ws, snap["snapshot"]).write_text("{oops", encoding="utf-8")
    res = _invoke(["plan", "diff", pf, "-w", ws, "--json"])
    data = _json_stdout(res, exit_code=1)
    assert data["error"]["code"] == "SNAPSHOT_INVALID"
    assert data["error"]["hint"]
    res_txt = _invoke(["plan", "diff", pf, "-w", ws])
    assert res_txt.exit_code == 1 and "错误" in res_txt.output


def test_cli_snapshot_write_failure_is_structured(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    pf = _write(tmp_path / "plan.json", _plan())

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("cutlens.plansnap.save_snapshot", boom)
    res = _invoke(["plan", "snapshot", pf, "-w", ws, "--json"])
    data = _json_stdout(res, exit_code=1)
    assert data["schema_version"] == 1 and data["ok"] is False
    assert data["error"]["code"] == "SNAPSHOT_WRITE_FAILED"
    assert "disk full" in data["error"]["message"]
    assert data["error"]["hint"]

    res_txt = _invoke(["plan", "snapshot", pf, "-w", ws])
    assert res_txt.exit_code == 1
    assert "快照写入失败" in res_txt.output
    assert "写权限" in res_txt.output


# ── render 自动留痕 ──────────────────────────────────────────────


def _seed_video(ws_dir: Path, video_id: str = "vid000000001") -> None:
    ws = Workspace(ws_dir).ensure()
    conn = ws.connect()
    try:
        conn.execute(
            "INSERT INTO videos (id, path, name, duration, width, height, fps, "
            "embedder, dim, frame_count, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                video_id,
                str(ws_dir / "fake.mp4"),
                "fake.mp4",
                10.0,
                640,
                360,
                25.0,
                "hash",
                8,
                10,
                "2026-01-01T00:00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()


def test_render_dry_run_auto_snapshot_cli(tmp_path):
    ws_dir = tmp_path / "ws"
    _seed_video(ws_dir)
    plan = {
        "video": "vid000000001",
        "segments": [
            {"start_t": 0.0, "end_t": 2.0, "reason": "a"},
            {"start_t": 2.0, "end_t": 4.0, "reason": "b"},
        ],
    }
    pf = _write(tmp_path / "plan.json", plan)
    out = tmp_path / "dry_out.mp4"

    res = _invoke(["render", pf, "-o", out, "-w", ws_dir, "--dry-run", "--json"])
    data = _json_stdout(res)
    assert data["ok"] is True and data["dry_run"] is True
    assert not out.exists()
    ps = data["plan_snapshot"]
    assert ps["created"] is True
    assert ps["snapshot"] == plan_fingerprint(plan)
    assert ps["rev"] == plan_fingerprint(plan)[:12]
    assert ps["segment_count"] == 2
    assert resolve_snapshot(ws_dir, "last")["snapshot"] == plan_fingerprint(plan)

    res2 = _invoke(["render", pf, "-o", out, "-w", ws_dir, "--dry-run", "--json"])
    data2 = _json_stdout(res2)
    assert data2["plan_snapshot"]["created"] is False
    assert data2["plan_snapshot"]["snapshot"] == ps["snapshot"]
    assert list_snapshots(ws_dir)["count"] == 1

    res3 = _invoke(["render", pf, "-o", out, "-w", ws_dir, "--dry-run"])
    assert res3.exit_code == 0, res3.output
    assert "render 预检" in res3.stdout
    assert f"plan 快照：{ps['rev']}" in res3.stdout

    bad_pf = _write(
        tmp_path / "bad_plan.json",
        {
            "video": "deadbeef0000",
            "segments": [{"start_t": 0.0, "end_t": 1.0, "reason": "x"}],
        },
    )
    bad = _invoke(
        ["render", bad_pf, "-o", out, "-w", ws_dir, "--dry-run", "--json"]
    )
    bad_data = _json_stdout(bad, exit_code=1)
    assert bad_data["ok"] is False
    assert "plan_snapshot" not in bad_data
    assert list_snapshots(ws_dir)["count"] == 1


def test_render_final_auto_snapshot_cli(tmp_path, monkeypatch):
    ws_dir = tmp_path / "ws"
    Workspace(ws_dir).ensure()
    plan = _plan()
    pf = _write(tmp_path / "plan.json", plan)
    out = tmp_path / "out.mp4"

    def fake_render(ws, plan_doc, out_path, **kwargs):
        out_path.write_bytes(b"fake")
        return out_path

    class FakeInfo:
        duration = 2.0
        fps = 25.0

    monkeypatch.setattr("cutlens.render.render_plan", fake_render)
    monkeypatch.setattr("cutlens.video.probe_video", lambda p: FakeInfo())

    res = _invoke(["render", pf, "-o", out, "-w", ws_dir, "--json"])
    data = _json_stdout(res)
    assert data["ok"] is True
    assert data["plan_snapshot"]["created"] is True
    assert data["plan_snapshot"]["snapshot"] == plan_fingerprint(plan)
    assert resolve_snapshot(ws_dir, "last")["snapshot"] == plan_fingerprint(plan)

    res2 = _invoke(["render", pf, "-o", out, "-w", ws_dir, "--json"])
    data2 = _json_stdout(res2)
    assert data2["plan_snapshot"]["created"] is False
    assert list_snapshots(ws_dir)["count"] == 1

    res3 = _invoke(["render", pf, "-o", tmp_path / "out2.mp4", "-w", ws_dir])
    assert res3.exit_code == 0, res3.output
    assert "成片：" in res3.stdout
    assert "plan 快照：" in res3.stdout
    assert resolve_snapshot(ws_dir, "last")["snapshot"] == plan_fingerprint(plan)
