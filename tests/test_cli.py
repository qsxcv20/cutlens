"""CLI 帮助文案（新方向）与 cut 下架后的命令表。"""

from __future__ import annotations

from typer.testing import CliRunner

from cutlens.cli import app

runner = CliRunner()


def test_help_aligned_with_new_direction():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    out = result.output
    assert "AI 剪辑工具箱" in out
    assert "可裁决" not in out
    assert "待裁决" not in out
    assert "裁决台" not in out


def test_cut_command_removed():
    result = runner.invoke(app, ["cut", "--help"])
    assert result.exit_code != 0


def test_notes_import_help_shows_chapter_format():
    result = runner.invoke(app, ["notes", "import", "--help"])
    assert result.exit_code == 0
    assert "chapter" in result.output


def test_render_preflight_and_verify_are_pure_switches():
    for args in (
        ["render", "p.json", "--preflight", "true"],
        ["render", "p.json", "--verify", "1"],
        ["render", "p.json", "--verify=true"],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 2, (args, result.output)
        assert "纯开关" in result.output and "不带值" in result.output


def test_render_preflight_verify_help_documents_exit_codes():
    result = runner.invoke(app, ["render", "--help"])
    assert result.exit_code == 0
    out = result.output
    assert "--preflight" in out and "--verify" in out
    assert "退出码" in out and "3" in out
    assert "audio_check" in out
