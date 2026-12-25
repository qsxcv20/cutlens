"""hash 向量后端：形状、归一化、相似度语义。"""

from __future__ import annotations

import numpy as np
from PIL import Image

from cutlens.embeddings import get_embedder
from cutlens.embeddings.hash_embed import HashEmbedder


def test_hash_embed_shape_and_norm(tmp_path):
    Image.new("RGB", (32, 32), (255, 0, 0)).save(tmp_path / "r.png")
    Image.new("RGB", (32, 32), (0, 0, 255)).save(tmp_path / "b.png")
    emb = HashEmbedder()
    vecs = emb.embed_images([tmp_path / "r.png", tmp_path / "b.png"])
    assert vecs.shape == (2, emb.dim)
    assert abs(float(np.linalg.norm(vecs[0])) - 1.0) < 1e-5
    # 纯红 vs 纯蓝 ≈ 正交
    assert abs(float(vecs[0] @ vecs[1])) < 1e-5
    assert emb.embed_text("hello") is None


def test_get_embedder_hash():
    emb = get_embedder("hash")
    assert emb.name == "hash"
