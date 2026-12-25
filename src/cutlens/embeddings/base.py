"""Embedder 协议：所有向量后端的统一接口。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed_images(self, paths: Sequence[Path]) -> np.ndarray:
        """返回 (n, dim) 的 L2 归一化向量。"""
        ...

    def embed_text(self, text: str) -> np.ndarray | None:
        """文本查询向量；不支持文本的后端返回 None。"""
        ...
