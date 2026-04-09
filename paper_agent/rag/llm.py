from __future__ import annotations

import logging
from typing import Any

import requests

from paper_agent.config import Settings

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        base = settings.openai_base_url or "https://api.openai.com/v1"
        self.base_url = base.rstrip("/")
        self.api_key = settings.openai_api_key
        self.model = settings.openai_model

    def chat(self, messages: list[dict[str, Any]], temperature: float = 0.2) -> str:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; cannot call LLM.")
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        r = requests.post(url, headers=headers, json=body, timeout=120)
        r.raise_for_status()
        data = r.json()
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as e:
            logger.warning("Unexpected LLM response: %s", data)
            raise RuntimeError("Invalid chat/completions response") from e
