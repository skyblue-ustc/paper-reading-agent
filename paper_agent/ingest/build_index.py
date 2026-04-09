from __future__ import annotations

import json
import logging
from pathlib import Path

from paper_agent.ingest.chunker import chunk_pages
from paper_agent.ingest.pdf_loader import extract_pages, pdf_title
from paper_agent.rag.embedder import Embedder
from paper_agent.rag.faiss_store import FaissStore
from paper_agent.types import Chunk

logger = logging.getLogger(__name__)


def _sorted_pdfs(pdf_dir: Path) -> list[Path]:
    return sorted(pdf_dir.glob("*.pdf"), key=lambda p: p.name.lower())


def build_from_pdf_dir(
    pdf_dir: str,
    out_dir: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    embed_model: str,
) -> tuple[int, int]:
    """
    Scan PDFs, write data/chunks.jsonl, build FAISS + index_meta.json.
    Returns (num_pdfs, num_chunks).
    """
    root = Path(pdf_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pdfs = _sorted_pdfs(root)
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    all_chunks: list[Chunk] = []
    for idx, pdf_path in enumerate(pdfs):
        paper_id = f"p{idx:04d}"
        try:
            rel = str(pdf_path.resolve().relative_to(root.resolve()))
        except ValueError:
            rel = pdf_path.name
        title = pdf_title(str(pdf_path)) or pdf_path.stem
        pages = extract_pages(str(pdf_path))
        part = chunk_pages(
            pages,
            chunk_size=chunk_size,
            overlap=chunk_overlap,
            paper_id=paper_id,
            paper_title=title,
            source_path=rel,
        )
        all_chunks.extend(part)
        logger.info("Processed %s -> %d chunks", pdf_path.name, len(part))

    if not all_chunks:
        raise RuntimeError("No text extracted from PDFs (all pages empty?)")

    chunks_path = out / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c.to_json_dict(), ensure_ascii=False) + "\n")

    texts = [c.text for c in all_chunks]
    embedder = Embedder(embed_model)
    embeddings = embedder.embed_texts(texts)
    store = FaissStore.build(embeddings)
    chunk_ids = [c.chunk_id for c in all_chunks]
    store.save(str(out / "index.faiss"), str(out / "index_meta.json"), chunk_ids)

    return len(pdfs), len(all_chunks)
