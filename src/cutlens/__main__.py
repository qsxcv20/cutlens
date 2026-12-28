"""python -m cutlens：不依赖 cutlens.exe 的稳定入口（Windows 下 view 占用 exe 时仍可用）。"""

from cutlens.cli import app

if __name__ == "__main__":
    app()
