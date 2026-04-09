from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from paper_agent.config import get_settings
from paper_agent.eval.dataset import load_eval_jsonl
from paper_agent.eval.metrics import avg_latency_ms, citation_rate, citation_valid_rate
from paper_agent.rag.agent import PaperAgent
from paper_agent.rag.embedder import Embedder
from paper_agent.rag.faiss_store import FaissStore
from paper_agent.rag.llm import LLMClient
from paper_agent.rag.retriever import load_chunk_lookup, Retriever
from paper_agent.rag.validators import validate_answer_json


def load_rag_stack(data_dir: str) -> PaperAgent:
    d = Path(data_dir)
    settings = get_settings()
    embedder = Embedder(settings.embed_model)
    store = FaissStore.load(str(d / "index.faiss"), str(d / "index_meta.json"))
    lookup = load_chunk_lookup(str(d / "chunks.jsonl"))
    retriever = Retriever(store, lookup, embedder)
    llm = LLMClient(settings)
    return PaperAgent(retriever, llm, settings)


def run_eval(data_dir: str, eval_file: str, out_file: str, top_k: int = 8) -> dict[str, Any]:
    agent = load_rag_stack(data_dir)
    items = load_eval_jsonl(eval_file)
    results: list[dict[str, Any]] = []

    for row in items:
        qid = row.get("id", "")
        question = row.get("question", "")
        must_cite = bool(row.get("must_cite", True))
        ans, trace = agent.answer(question, top_k=top_k, must_cite=must_cite, max_retries=1)
        cites = ans.get("citations") if isinstance(ans, dict) else None
        has_citation = isinstance(cites, list) and len(cites) > 0
        ok, _ = validate_answer_json(ans, agent.retriever.chunk_lookup, must_cite=must_cite)
        results.append(
            {
                "id": qid,
                "must_cite": must_cite,
                "has_citation": has_citation,
                "citation_valid": ok,
                "latency_ms": trace.get("latency_ms", 0),
            }
        )

    report = {
        "num_items": len(results),
        "citation_rate": citation_rate(results),
        "citation_valid_rate": citation_valid_rate(results),
        "avg_latency_ms": avg_latency_ms(results),
        "per_item": results,
    }
    Path(out_file).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
