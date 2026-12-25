"""帧向量化：像素 → 向量。默认离线 hash，语义检索可换 CLIP。"""

from __future__ import annotations

from cutlens.embeddings.base import Embedder
from cutlens.embeddings.hash_embed import HashEmbedder


def get_embedder(name: str) -> Embedder:
    if name == "hash":
        return HashEmbedder()
    if name == "clip":
        from cutlens.embeddings.clip_embed import ClipEmbedder

        return ClipEmbedder()
    raise ValueError(f"未知 embedder：{name}（可选 hash / clip）")


__all__ = ["Embedder", "HashEmbedder", "get_embedder"]
