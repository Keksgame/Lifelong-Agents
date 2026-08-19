"""Замороженный MiniLM: строка → вектор. Веса модели не обучаются."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    """Длина вектора = 1, тогда скалярное произведение = косинусная похожесть."""
    denom = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(denom, 1e-8, None)


class MiniLMEncoder:
    """Обёртка над SentenceTransformer с кэшем: одинаковый текст не кодируем дважды."""

    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        dim = getattr(self.model, "get_embedding_dimension", None)
        if callable(dim):
            self.dim = int(dim())
        else:
            self.dim = int(self.model.get_sentence_embedding_dimension())
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, text: str) -> np.ndarray:
        """Один текст → вектор. Сначала смотрим кэш."""
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        vec = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        self._cache[text] = vec
        return vec

    def encode_many(self, texts: list[str]) -> None:
        """Пакетно заполнить кэш (сетка заранее кодирует все шаблоны карточек)."""
        missing = [t for t in texts if t not in self._cache]
        if not missing:
            return
        vecs = self.model.encode(
            missing,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64,
        ).astype(np.float32)
        for text, vec in zip(missing, vecs):
            self._cache[text] = _l2_normalize(vec)

    def cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))


@lru_cache(maxsize=1)
def default_encoder() -> MiniLMEncoder:
    """Один экземпляр модели на процесс, если кто-то вызовет без сетки."""
    return MiniLMEncoder()
