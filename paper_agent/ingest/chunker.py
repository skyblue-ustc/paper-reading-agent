from __future__ import annotations

from paper_agent.types import Chunk


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 800,
    overlap: int = 150,
    *,
    paper_id: str,
    paper_title: str,
    source_path: str,
) -> list[Chunk]:
    """Char-based sliding windows per page; empty pages skipped."""
    chunks: list[Chunk] = []
    local_idx = 0
    for page in pages:
        page_num = int(page["page_num"])
        text = page.get("text") or ""
        if not text.strip():
            continue
        i = 0
        n = len(text)
        while i < n:
            end = min(i + chunk_size, n)
            piece = text[i:end]
            cid = f"{paper_id}_c{local_idx:06d}"
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    paper_id=paper_id,
                    paper_title=paper_title,
                    source_path=source_path,
                    page_start=page_num,
                    page_end=page_num,
                    text=piece,
                    section=None,
                )
            )
            local_idx += 1
            if end >= n:
                break
            i += max(1, chunk_size - overlap)
    return chunks
