from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self._dim = 384
        local_only = str(os.getenv("EMBED_LOCAL_ONLY", "")).lower() in {"1", "true", "yes"}
        cache_dir = os.getenv("EMBED_CACHE_DIR")
        local_path = os.getenv("EMBED_MODEL_LOCAL_PATH")
        candidate = local_path or model_name

        try:
            if local_path and Path(local_path).exists():
                self._model = SentenceTransformer(
                    local_path,
                    cache_folder=cache_dir,
                    local_files_only=True,
                )
            else:
                self._model = SentenceTransformer(
                    candidate,
                    cache_folder=cache_dir,
                    local_files_only=local_only,
                )
            self._dim = self._model.get_sentence_embedding_dimension()
        except Exception as e:
            # Offline/network-restricted fallback: deterministic local embeddings.
            logger.warning(
                "Failed to load sentence-transformer '%s' (%s); using local hash embedder fallback.",
                candidate,
                e,
            )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return float32 matrix (n, dim), L2-normalized for inner-product cosine."""
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        if self._model is not None:
            emb = self._model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > 32,
                normalize_embeddings=True,
            )
            return np.asarray(emb, dtype=np.float32)
        return self._hash_embed(texts)

    def _hash_embed(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = (text or "").lower().split()
            if not tokens:
                continue
            for tok in tokens:
                digest = hashlib.md5(tok.encode("utf-8")).hexdigest()
                j = int(digest[:8], 16) % self._dim
                sign = 1.0 if (int(digest[8:10], 16) % 2 == 0) else -1.0
                mat[i, j] += sign
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat = mat / norms
        return mat.astype(np.float32, copy=False)
