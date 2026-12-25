"""CLIP 语义向量（可选后端，需 `pip install cutlens[clip]`）。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

MODEL_NAME = "openai/clip-vit-base-patch32"


class ClipEmbedder:
    name = "clip"

    def __init__(self, model_name: str = MODEL_NAME):
        try:
            import torch  # ty: ignore[import-not-found] # noqa: F401
            from transformers import (  # ty: ignore[import-not-found]
                CLIPModel,
                CLIPProcessor,
            )
        except ImportError as e:
            raise RuntimeError(
                "CLIP 后端需要安装可选依赖：uv sync --extra clip（torch + transformers）"
            ) from e
        self._model_name = model_name
        self._model: Any = CLIPModel.from_pretrained(model_name)
        self._processor: Any = CLIPProcessor.from_pretrained(model_name)
        self._model.eval()
        self.dim = int(self._model.config.projection_dim)

    def _encode(self, images: Sequence[Path] | None, text: str | None) -> np.ndarray:
        import torch  # ty: ignore[import-not-found]

        if text is not None:
            inputs = self._processor(text=[text], return_tensors="pt", padding=True)
            with torch.no_grad():
                feats = self._model.get_text_features(**inputs)
        else:
            from PIL import Image

            pil = []
            for p in images or []:
                with Image.open(p) as im:
                    pil.append(im.convert("RGB"))
            inputs = self._processor(images=pil, return_tensors="pt")
            with torch.no_grad():
                feats = self._model.get_image_features(**inputs)
        arr = feats.cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (arr / norms).astype(np.float32)

    def embed_images(self, paths: Sequence[Path]) -> np.ndarray:
        if not paths:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.empty((len(paths), self.dim), dtype=np.float32)
        batch = 32
        for start in range(0, len(paths), batch):
            chunk = list(paths[start : start + batch])
            out[start : start + len(chunk)] = self._encode(images=chunk, text=None)
        return out

    def embed_text(self, text: str) -> np.ndarray | None:
        return self._encode(images=None, text=text)[0]
