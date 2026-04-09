from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from paper_agent.config import Settings
from paper_agent.rag.llm import LLMClient
from paper_agent.rag.prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE, format_context_blocks
from paper_agent.rag.retriever import Retriever
from paper_agent.rag.tools import tool_retrieve
from paper_agent.rag.validators import validate_answer_json

logger = logging.getLogger(__name__)


def parse_llm_json(text: str) -> dict[str, Any]:
    """Strip optional ```json fences and parse JSON object."""
    t = text.strip()
    if t.startswith("```"):
        lines = t.split("\n")
        if lines[0].strip().startswith("```"):
            lines = lines[1:]
        while lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return json.loads(t)


class PaperAgent:
    def __init__(self, retriever: Retriever, llm: LLMClient, settings: Settings) -> None:
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    def answer(
        self,
        question: str,
        top_k: int,
        must_cite: bool = True,
        max_retries: int = 1,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        chunk_lookup = self.retriever.chunk_lookup
        trace_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]

        t0 = time.perf_counter()
        tool_calls_log: list[dict[str, Any]] = []
        all_retrieved_compact: list[dict[str, Any]] = []
        last_validation_reasons: list[str] = []
        answer_obj: dict[str, Any] | None = None

        attempt_k = top_k
        n_chunks = len(chunk_lookup)
        for attempt in range(max_retries + 1):
            compact = tool_retrieve(self.retriever, question, attempt_k)
            all_retrieved_compact = [
                {
                    "chunk_id": x["chunk_id"],
                    "paper_id": x["paper_id"],
                    "page_start": x["page_start"],
                    "score": x["score"],
                }
                for x in compact
            ]
            tool_calls_log.append({"name": "retrieve", "args": {"query": question, "top_k": attempt_k}})

            ctx_chunks = []
            for x in compact:
                full = chunk_lookup.get(x["chunk_id"])
                if full:
                    ctx_chunks.append(full)

            context = format_context_blocks(ctx_chunks) if ctx_chunks else "(no chunks retrieved)"
            user_msg = USER_PROMPT_TEMPLATE.format(question=question, context=context)
            if attempt > 0:
                user_msg += (
                    "\n\nYour previous output failed validation: "
                    + ", ".join(last_validation_reasons)
                    + ". Fix the JSON; citations must use exact chunk_id values from CONTEXT headers above."
                )

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]

            raw = self.llm.chat(messages, temperature=0.2 if attempt == 0 else 0.0)
            parsed: dict[str, Any] | None = None
            try:
                parsed = parse_llm_json(raw)
            except json.JSONDecodeError as e:
                logger.warning("JSON parse failed: %s", e)
                last_validation_reasons = [f"json_parse_error:{e!s}"]

            if parsed is not None:
                answer_obj = parsed
                ok, reasons = validate_answer_json(answer_obj, chunk_lookup, must_cite=must_cite)
                if ok:
                    break
                last_validation_reasons = reasons
                logger.info("Validation failed (attempt %s): %s", attempt, reasons)

            attempt_k = min(attempt_k * 2, n_chunks) if n_chunks else attempt_k * 2

        latency_ms = (time.perf_counter() - t0) * 1000.0

        if answer_obj is None:
            answer_obj = {
                "answer": "Model output could not be parsed as JSON.",
                "key_points": [],
                "citations": [],
                "tool_calls": tool_calls_log,
                "confidence": 0.0,
            }

        trace_obj: dict[str, Any] = {
            "id": trace_id,
            "question": question,
            "top_k": top_k,
            "retrieved": all_retrieved_compact,
            "tool_calls": tool_calls_log,
            "answer": answer_obj,
            "latency_ms": round(latency_ms, 2),
            "llm": {"provider": self.settings.llm_provider, "model": self.settings.openai_model},
        }
        return answer_obj, trace_obj
