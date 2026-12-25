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
