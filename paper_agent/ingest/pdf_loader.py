from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


def extract_pages(pdf_path: str) -> list[dict]:
    """Extract text per page. Returns [{"page_num": int, "text": str}, ...]."""
    path = Path(pdf_path)
    reader = PdfReader(str(path))
    out: list[dict] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        out.append({"page_num": i, "text": text})
    return out


def pdf_title(pdf_path: str) -> str | None:
    path = Path(pdf_path)
    try:
        reader = PdfReader(str(path))
        meta = reader.metadata
        if meta and meta.title:
            t = str(meta.title).strip()
            return t or None
    except Exception:
        pass
    return path.stem.replace("_", " ")
