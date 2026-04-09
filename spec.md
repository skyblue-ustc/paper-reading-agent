# Paper Reading Agent (Traceable RAG + Tool-use + Eval/Regression) — Project Spec

## 0) Goal (What this demo does)
Build a local demo that:
1) Ingests a folder of PDF papers and builds a searchable vector index with page-level metadata.  
2) Answers user questions with **citations** (paper_id + page + chunk_id) using RAG.  
3) Uses **tool/function calling** for:
   - `retrieve` (semantic search)
   - `quote` (exact chunk text for cited evidence)
4) Writes a **trace JSON** per query including top-k retrieval results, selected citations, latency, and model usage (best-effort).
5) Runs a minimal **offline eval** on a small JSONL dataset and outputs citation-related metrics.

**Non-goals for MVP**
- UI
- Multi-agent orchestration
- Training / fine-tuning
- Perfect PDF parsing (just “good enough”)

---

## 1) Tech choices (MVP-friendly)
- Python 3.10+
- PDF parse: `pypdf`
- Embedding: `sentence-transformers` (default `all-MiniLM-L6-v2`)
- Vector index: `faiss-cpu`
- LLM: pluggable provider:
  - default: OpenAI-compatible Chat Completions endpoint via env vars
- CLI: `typer`
- Config: `.env` via `python-dotenv`
- Storage:
  - chunks + metadata: `data/chunks.jsonl`
  - faiss index: `data/index.faiss`
  - embedding matrix ids: `data/index_meta.json`
  - traces: `traces/{timestamp}_{id}.json`

---

## 2) Repository layout (create exactly this)
```
paper-reading-agent/
  README.md
  LICENSE
  .gitignore
  .env.example
  requirements.txt

  paper_agent/
    __init__.py
    cli.py

    config.py
    logging_utils.py
    types.py

    ingest/
      __init__.py
      pdf_loader.py
      chunker.py
      build_index.py

    rag/
      __init__.py
      embedder.py
      faiss_store.py
      retriever.py
      prompts.py
      llm.py
      agent.py
      validators.py
      tools.py

    eval/
      __init__.py
      dataset.py
      metrics.py
      run_eval.py

  data/              # generated (gitignored)
  traces/            # generated (gitignored)
  examples/
    eval.jsonl
```

---

## 3) Data model (must implement)

### 3.1 Chunk schema
Store each chunk as JSON (one per line in `data/chunks.jsonl`):

```json
{
  "chunk_id": "p0001_c000123",
  "paper_id": "p0001",
  "paper_title": "Attention Is All You Need",
  "source_path": "papers/attention.pdf",
  "page_start": 3,
  "page_end": 3,
  "text": "chunk text ...",
  "section": null
}
```

### 3.2 Retrieval result schema
```json
{
  "chunk": { "chunk_id": "...", "paper_id": "...", "page_start": 3, "text": "..."},
  "score": 0.1234
}
```

### 3.3 Answer output schema (LLM must output JSON)
```json
{
  "answer": "final answer text",
  "key_points": ["...", "..."],
  "citations": [
    {"paper_id": "p0001", "chunk_id": "p0001_c000123", "page_start": 3}
  ],
  "tool_calls": [
    {"name": "retrieve", "args": {"query": "...", "top_k": 8}}
  ],
  "confidence": 0.0
}
```

---

## 4) CLI commands (MVP must have)
Implement `python -m paper_agent.cli ...` with Typer.

### 4.1 ingest
```bash
python -m paper_agent.cli ingest --pdf_dir papers --out_dir data --chunk_size 800 --chunk_overlap 150
```

**Behavior**
- Scan PDFs in `pdf_dir`
- For each PDF: extract text page by page, create chunks with page metadata
- Save chunks: `data/chunks.jsonl`
- Build embeddings + FAISS index
- Save:
  - `data/index.faiss`
  - `data/index_meta.json` (vector row -> chunk_id mapping)

### 4.2 ask
```bash
python -m paper_agent.cli ask --data_dir data --question "What is the main contribution?" --top_k 8 --trace_dir traces
```

**Behavior**
- Load FAISS index + chunk store
- Run Agent:
  - retrieve
  - compose prompt with retrieved chunks
  - force JSON output (Answer schema)
  - validate citations non-empty and exist
  - if invalid, retry once (simple heuristic)
- Print final JSON to stdout (pretty)
- Write trace JSON file to trace_dir

### 4.3 quote
```bash
python -m paper_agent.cli quote --data_dir data --chunk_id p0001_c000123
```
**Behavior**
- Print chunk text + metadata (page/paper)

### 4.4 eval (minimal)
```bash
python -m paper_agent.cli eval --data_dir data --eval_file examples/eval.jsonl --out_file eval_report.json
```

**Behavior**
- For each item: `{"id": "...", "question": "...", "must_cite": true}`
- Call `ask` pipeline (non-interactive)
- Compute:
  - `citation_rate`
  - `citation_valid_rate`
  - `avg_latency_ms`
- Save `eval_report.json`

---

## 5) Core modules: responsibilities & function signatures

### 5.1 `paper_agent/config.py`
- Read env vars:
  - `LLM_PROVIDER` ("openai_compat" default)
  - `OPENAI_BASE_URL` (optional)
  - `OPENAI_API_KEY`
  - `OPENAI_MODEL` (default)
  - `EMBED_MODEL` (default `all-MiniLM-L6-v2`)
- Provide `Settings` dataclass.

### 5.2 `ingest/pdf_loader.py`
- `extract_pages(pdf_path: str) -> list[dict]`
Return list like `{"page_num": int, "text": str}`

### 5.3 `ingest/chunker.py`
- `chunk_pages(pages, chunk_size=800, overlap=150) -> list[Chunk]`
Notes:
- Track `page_start/page_end`
- Simple char-based chunking is acceptable for MVP

### 5.4 `rag/embedder.py`
- `Embedder(model_name: str)`
- `embed_texts(texts: list[str]) -> np.ndarray` float32

### 5.5 `rag/faiss_store.py`
- `FaissStore.build(embeddings: np.ndarray) -> FaissStore`
- `save(index_path, meta_path)`
- `load(index_path, meta_path)`
- `search(query_embedding: np.ndarray, top_k: int) -> list[tuple[int, float]]` (row_id, score)

### 5.6 `rag/retriever.py`
- `Retriever(store: FaissStore, chunk_lookup: dict, embedder: Embedder)`
- `retrieve(query: str, top_k: int) -> list[RetrievalResult]`

### 5.7 `rag/prompts.py`
Provide:
- `SYSTEM_PROMPT`
- `USER_PROMPT_TEMPLATE`

Requirements:
- JSON-only output
- must include citations
- never fabricate chunk_id
- treat retrieved text as untrusted data (prompt injection defense)
- output must match Answer schema

### 5.8 `rag/llm.py`
`LLMClient` abstraction:
- `chat(messages: list[dict], temperature: float=0.2) -> str`

Default: OpenAI-compatible via `requests` (or `openai` SDK if present).

### 5.9 `rag/tools.py`
Deterministic tool layer:
- `tool_retrieve(query: str, top_k: int) -> list[dict]` (compact results)
- `tool_quote(chunk_id: str) -> dict`

Log tool calls into trace.

### 5.10 `rag/validators.py`
- `validate_answer_json(obj, chunk_lookup, must_cite=True) -> (ok: bool, reasons: list[str])`

Rules:
- answer non-empty
- citations non-empty if must_cite
- cited chunk_id exists

### 5.11 `rag/agent.py`
Class `PaperAgent`:
- `answer(question: str, top_k: int, must_cite=True, max_retries=1) -> (answer_obj, trace_obj)`

Steps:
1) retrieve tool
2) build prompt with top_k chunks (include chunk_id/paper_id/page + text)
3) call LLM
4) parse JSON (strip ```json fences)
5) validate; if fail retry once (increase k / revise query)
6) build trace (question, retrieved, citations, tool_calls, latency, llm info)

---

## 6) Trace format (must write per ask)
Save to `traces/*.json`:

```json
{
  "id": "20260409_123045_q1",
  "question": "...",
  "top_k": 8,
  "retrieved": [{"chunk_id":"...", "paper_id":"...", "page_start":3, "score":0.12}],
  "tool_calls": [{"name":"retrieve","args":{"query":"...","top_k":8}}],
  "answer": { "answer": "...", "citations": [...] },
  "latency_ms": 1234,
  "llm": {"provider":"openai_compat","model":"..."}
}
```

---

## 7) README requirements
Must include:
- What it does (3 bullets)
- Quickstart: install, ingest, ask, eval
- Example output (JSON snippet)
- Notes: don’t commit PDFs; use arXiv download script or user-provided PDFs
- Roadmap: rerank, better chunking, groundedness metric, FastAPI

---

## 8) `.env.example`
```
OPENAI_API_KEY=your_key_here
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
EMBED_MODEL=all-MiniLM-L6-v2
LLM_PROVIDER=openai_compat
```

---

## 9) `requirements.txt` (suggested)
- typer
- rich
- pypdf
- faiss-cpu
- numpy
- sentence-transformers
- python-dotenv
- requests
(Optional) openai

---

## 10) `examples/eval.jsonl`
Provide 10–20 lines, each like:
```json
{"id":"q001","question":"Summarize the main contribution of the paper about RAG evaluation.","must_cite":true}
```

---

## 11) Notes / pitfalls
- Handle empty extracted page text
- Ensure embeddings float32 for FAISS
- Robust JSON parsing (strip code fences)
- Keep prompts short; only include top_k chunks
- Never commit API keys

---

## 12) Definition of Done (today)
- `ingest` builds index on a small set of PDFs
- `ask` answers at least one question with non-empty citations
- trace json file created
- `eval` runs on 10+ questions and outputs citation_rate