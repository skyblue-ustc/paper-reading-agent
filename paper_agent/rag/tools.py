from __future__ import annotations

from typing import Any

from paper_agent.rag.retriever import Retriever


def tool_retrieve(retriever: Retriever, query: str, top_k: int) -> list[dict]:
    """Compact retrieval results for traces and prompts."""
    hits = retriever.retrieve(query, top_k)
    out: list[dict] = []
    for h in hits:
        out.append(
            {
                "chunk_id": h.chunk["chunk_id"],
                "paper_id": h.chunk["paper_id"],
                "page_start": h.chunk["page_start"],
                "score": h.score,
                "text_preview": (h.chunk.get("text") or "")[:400],
            }
        )
    return out


def tool_quote(chunk_lookup: dict[str, dict], chunk_id: str) -> dict[str, Any]:
    ch = chunk_lookup.get(chunk_id)
    if not ch:
        return {"error": "chunk_not_found", "chunk_id": chunk_id}
    return {
        "chunk_id": ch["chunk_id"],
        "paper_id": ch["paper_id"],
        "paper_title": ch.get("paper_title"),
        "source_path": ch.get("source_path"),
        "page_start": ch["page_start"],
        "page_end": ch.get("page_end"),
        "text": ch.get("text", ""),
    }
