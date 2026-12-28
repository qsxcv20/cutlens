"""稳定入口：python -m cutlens（不触碰可能被 view 占用的 console-script exe）。"""

from __future__ import annotations

import shutil
import subprocess
import sys

from typer.testing import CliRunner

from cutlens import __version__
from cutlens.__main__ import app as main_app


def test_module_entry_help_and_version():
    proc = subprocess.run(
        [sys.executable, "-m", "cutlens", "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    assert f"cutlens {__version__}" in proc.stdout

    proc_help = subprocess.run(
        [sys.executable, "-m", "cutlens", "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_help.returncode == 0, proc_help.stderr[-500:]
    assert "notes" in proc_help.stdout and "shots" in proc_help.stdout


def test_module_entry_without_console_script(monkeypatch):
    # console-script 被别的进程锁住时，python -m 路径不查找/替换 exe；这里只验证模块导入可运行
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    res = CliRunner().invoke(main_app, ["notes", "--help"])
    assert res.exit_code == 0, res.output
    assert "show" in res.output and "list" in res.output
    assert shutil.which("cutlens") is None
