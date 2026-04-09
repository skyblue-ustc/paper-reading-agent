from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    paper_title: str
    source_path: str
    page_start: int
    page_end: int
    text: str
    section: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResult:
    chunk: dict[str, Any]
    score: float

    def to_json_dict(self) -> dict[str, Any]:
        return {"chunk": self.chunk, "score": self.score}
