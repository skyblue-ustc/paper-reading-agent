# Paper Reading Agent

A **traceable RAG agent** for academic PDFs: ingest papers, answer questions with citations, log tool-use traces, and run offline evaluation.

## Highlights

- End-to-end CLI workflow: `ingest` / `ask` / `quote` / `eval`
- Citation-grounded answers with strict JSON schema validation
- Tool-use style pipeline (`retrieve`, `quote`) with per-query trace logs
- FAISS vector retrieval + configurable OpenAI-compatible LLM backend

## Architecture

```mermaid
flowchart LR
  A[PDF Folder] --> B[Ingest: parse + chunk]
  B --> C[Embeddings]
  C --> D[FAISS Index + chunk metadata]
  E[User Question] --> F[Retriever]
  D --> F
  F --> G[Prompt Builder]
  G --> H[LLM]
  H --> I[Answer JSON + Citations]
  F --> J[Tool Calls Trace]
  H --> J
  I --> J
```

## Repository Structure

```
paper_agent/
  ingest/      # PDF extraction, chunking, indexing
  rag/         # embedder, faiss store, retriever, tools, agent
  eval/        # eval dataset + metrics
  cli.py       # Typer CLI entry
```

## Quickstart

### 1) Create environment (recommended: Conda/Mamba, not base)

```bash
cd /path/to/rag_agent
mamba env create -f environment.yml
# or: conda env create -f environment.yml
conda activate paper-reading-agent
```

### 2) Configure `.env`

```bash
cp .env.example .env
```

For DeepSeek (OpenAI-compatible):

```env
OPENAI_API_KEY=your_deepseek_key
OPENAI_BASE_URL=https://api.deepseek.com/v1
OPENAI_MODEL=deepseek-chat
LLM_PROVIDER=openai_compat

EMBED_MODEL=all-MiniLM-L6-v2
EMBED_LOCAL_ONLY=1
EMBED_MODEL_LOCAL_PATH=
EMBED_CACHE_DIR=
HF_ENDPOINT=https://hf-mirror.com
```

### 3) Run pipeline

```bash
python -m paper_agent.cli ingest --pdf_dir papers --out_dir data --chunk_size 800 --chunk_overlap 150
python -m paper_agent.cli ask --data_dir data --question "What is the main contribution?" --top_k 8 --trace_dir traces
python -m paper_agent.cli quote --data_dir data --chunk_id p0000_c000001
python -m paper_agent.cli eval --data_dir data --eval_file examples/eval.jsonl --out_file eval_report.json
```

## Example `ask` Output

```json
{
  "answer": "...",
  "key_points": ["...", "..."],
  "citations": [
    {"paper_id": "p0000", "chunk_id": "p0000_c000024", "page_start": 6}
  ],
  "tool_calls": [
    {"name": "retrieve", "args": {"query": "...", "top_k": 8}}
  ],
  "confidence": 0.9
}
```

Each query also writes a trace JSON under `traces/`.

## Current Status (MVP)

- `ingest` ✅ built `chunks.jsonl`, `index.faiss`, `index_meta.json`
- `ask` ✅ returns citation-grounded JSON + trace file
- `eval` ✅ outputs `citation_rate`, `citation_valid_rate`, `avg_latency_ms`

Recent local run (small demo set, 15 questions):

- `citation_rate = 1.0`
- `citation_valid_rate = 1.0`
- `avg_latency_ms ≈ 7902`

## Known Limitations

- If embedding model download is blocked, the system can fall back to a local hash embedder (`EMBED_LOCAL_ONLY=1`), which is good for pipeline verification but lower retrieval quality.
- PDF parsing/chunking is MVP-level (char-based chunking).

## Roadmap

- Better chunking (layout/section aware)
- Reranking (cross-encoder)
- Groundedness/faithfulness metrics
- FastAPI service wrapper

## Security Notes

- Never commit `.env` or API keys
- `data/`, `traces/`, PDFs, and `eval_report.json` are gitignored

## License

MIT. See `LICENSE`.
