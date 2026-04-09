from __future__ import annotations

import json
import sys
from pathlib import Path

import typer
from rich.console import Console

from paper_agent.config import get_settings
from paper_agent.ingest.build_index import build_from_pdf_dir
from paper_agent.eval.run_eval import run_eval
from paper_agent.logging_utils import setup_logging
from paper_agent.rag.agent import PaperAgent
from paper_agent.rag.embedder import Embedder
from paper_agent.rag.faiss_store import FaissStore
from paper_agent.rag.llm import LLMClient
from paper_agent.rag.retriever import load_chunk_lookup, Retriever
from paper_agent.rag.tools import tool_quote

app = typer.Typer(help="Paper Reading Agent — ingest, ask, quote, eval")
console = Console()


@app.command()
def ingest(
    pdf_dir: str = typer.Option(..., "--pdf_dir", help="Directory containing PDF files"),
    out_dir: str = typer.Option(..., "--out_dir", help="Output directory for chunks and index"),
    chunk_size: int = typer.Option(800, "--chunk_size"),
    chunk_overlap: int = typer.Option(150, "--chunk_overlap"),
) -> None:
    """Ingest PDFs, write chunks.jsonl, build FAISS index."""
    setup_logging()
    settings = get_settings()
    n_pdf, n_chunks = build_from_pdf_dir(
        pdf_dir,
        out_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embed_model=settings.embed_model,
    )
    console.print(f"[green]Done[/green]: {n_pdf} PDFs, {n_chunks} chunks -> {out_dir}")


@app.command()
def ask(
    data_dir: str = typer.Option(..., "--data_dir", help="Directory with chunks.jsonl and index"),
    question: str = typer.Option(..., "--question"),
    top_k: int = typer.Option(8, "--top_k"),
    trace_dir: str = typer.Option(..., "--trace_dir", help="Directory for trace JSON files"),
) -> None:
    """Run RAG agent; print answer JSON and write trace file."""
    setup_logging()
    settings = get_settings()
    d = Path(data_dir)
    embedder = Embedder(settings.embed_model)
    store = FaissStore.load(str(d / "index.faiss"), str(d / "index_meta.json"))
    lookup = load_chunk_lookup(str(d / "chunks.jsonl"))
    retriever = Retriever(store, lookup, embedder)
    llm = LLMClient(settings)
    agent = PaperAgent(retriever, llm, settings)

    answer_obj, trace_obj = agent.answer(question, top_k=top_k, must_cite=True, max_retries=1)
    console.print_json(data=answer_obj)

    tdir = Path(trace_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    trace_path = tdir / f"{trace_obj['id']}.json"
    trace_path.write_text(json.dumps(trace_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[dim]Trace written to {trace_path}[/dim]")


@app.command()
def quote(
    data_dir: str = typer.Option(..., "--data_dir"),
    chunk_id: str = typer.Option(..., "--chunk_id"),
) -> None:
    """Print full chunk text and metadata."""
    d = Path(data_dir)
    lookup = load_chunk_lookup(str(d / "chunks.jsonl"))
    out = tool_quote(lookup, chunk_id)
    console.print_json(data=out)


@app.command("eval")
def eval_cmd(
    data_dir: str = typer.Option(..., "--data_dir"),
    eval_file: str = typer.Option(..., "--eval_file"),
    out_file: str = typer.Option(..., "--out_file"),
    top_k: int = typer.Option(8, "--top_k"),
) -> None:
    """Run offline eval; write eval_report.json."""
    setup_logging()
    report = run_eval(data_dir, eval_file, out_file, top_k=top_k)
    console.print_json(data={k: report[k] for k in ("num_items", "citation_rate", "citation_valid_rate", "avg_latency_ms")})
    console.print(f"[dim]Full report: {out_file}[/dim]")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
