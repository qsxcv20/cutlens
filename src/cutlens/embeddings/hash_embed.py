"""离线哈希向量：16×16 RGB 下采样，支持相似/去重/镜头切换，不支持文本查询。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class HashEmbedder:
    name = "hash"
    dim = 16 * 16 * 3

    def embed_images(self, paths: Sequence[Path]) -> np.ndarray:
        if not paths:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows = np.empty((len(paths), self.dim), dtype=np.float32)
        for i, p in enumerate(paths):
            with Image.open(p) as im:
                small = im.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
                rows[i] = np.asarray(small, dtype=np.float32).reshape(-1) / 255.0
        return _l2_normalize(rows).astype(np.float32)

    def embed_text(self, text: str) -> np.ndarray | None:
        return None
