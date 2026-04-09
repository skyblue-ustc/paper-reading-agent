from __future__ import annotations

import json
from pathlib import Path

from paper_agent.rag.embedder import Embedder
from paper_agent.rag.faiss_store import FaissStore
from paper_agent.types import RetrievalResult


def load_chunk_lookup(chunks_jsonl: str) -> dict[str, dict]:
    lookup: dict[str, dict] = {}
    path = Path(chunks_jsonl)
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            lookup[obj["chunk_id"]] = obj
    return lookup


class Retriever:
    def __init__(self, store: FaissStore, chunk_lookup: dict[str, dict], embedder: Embedder) -> None:
        self.store = store
        self.chunk_lookup = chunk_lookup
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        qv = self.embedder.embed_texts([query])
        if qv.shape[0] == 0:
            return []
        hits = self.store.search(qv[0], top_k)
        results: list[RetrievalResult] = []
        for row_id, score in hits:
            if row_id < 0 or row_id >= len(self.store.row_ids):
                continue
            cid = self.store.row_ids[row_id]
            ch = self.chunk_lookup.get(cid)
            if not ch:
                continue
            compact = {
                "chunk_id": ch["chunk_id"],
                "paper_id": ch["paper_id"],
                "page_start": ch["page_start"],
                "text": ch["text"],
            }
            results.append(RetrievalResult(chunk=compact, score=score))
        return results
