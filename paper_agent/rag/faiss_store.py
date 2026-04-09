from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


class FaissStore:
    def __init__(self, index: faiss.Index, row_ids: list[str]) -> None:
        self.index = index
        self.row_ids = row_ids

    @classmethod
    def build(cls, embeddings: np.ndarray) -> FaissStore:
        if embeddings.size == 0:
            raise ValueError("Cannot build FAISS index with zero vectors")
        dim = embeddings.shape[1]
        x = np.ascontiguousarray(embeddings.astype(np.float32))
        faiss.normalize_L2(x)
        index = faiss.IndexFlatIP(dim)
        index.add(x)
        row_ids = []  # filled by caller via save meta; for build we need ids from outside
        store = cls(index, row_ids)
        store._dim = dim
        return store

    def attach_row_ids(self, chunk_ids: list[str]) -> None:
        if len(chunk_ids) != self.index.ntotal:
            raise ValueError(f"chunk_ids length {len(chunk_ids)} != index ntotal {self.index.ntotal}")
        self.row_ids = list(chunk_ids)

    def save(self, index_path: str, meta_path: str, chunk_ids: list[str]) -> None:
        self.attach_row_ids(chunk_ids)
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, index_path)
        meta = {
            "chunk_ids": self.row_ids,
            "dim": int(self.index.d),
            "ntotal": int(self.index.ntotal),
        }
        Path(meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_path: str, meta_path: str) -> FaissStore:
        index = faiss.read_index(index_path)
        raw = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        chunk_ids = list(raw["chunk_ids"])
        store = cls(index, chunk_ids)
        return store

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        """Return (row_id, score) with higher score = more similar (inner product on normalized vecs)."""
        if self.index.ntotal == 0:
            return []
        q = np.ascontiguousarray(query_embedding.astype(np.float32).reshape(1, -1))
        faiss.normalize_L2(q)
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q, k)
        out: list[tuple[int, float]] = []
        for j, idx in enumerate(indices[0]):
            if idx < 0:
                continue
            out.append((int(idx), float(scores[0][j])))
        return out
