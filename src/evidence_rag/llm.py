from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"


@dataclass(frozen=True)
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False


class LLM(Protocol):
    def complete(self, system: str, user: str, model: str) -> LLMResult: ...


class GroqLLM:
    def __init__(self, api_key: str | None = None, max_tokens: int = 1024) -> None:
        self._api_key = api_key or os.environ.get("GROQ_API_KEY")
        self._max_tokens = max_tokens

    def complete(self, system: str, user: str, model: str) -> LLMResult:
        if not self._api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        payload: dict = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_completion_tokens": self._max_tokens,
        }
        if model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        for attempt in range(4):
            resp = httpx.post(GROQ_URL, json=payload, headers=headers, timeout=60.0)
            if resp.status_code == 429 and attempt < 3:
                wait = float(resp.headers.get("retry-after", 5 * 2**attempt))
                time.sleep(min(wait, 60.0))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            text = (data["choices"][0]["message"].get("content") or "").strip()
            if not text:
                raise RuntimeError("Empty answer (reasoning may have used all max_tokens)")
            usage = data.get("usage", {})
            return LLMResult(
                text=text,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
            )
        raise RuntimeError("Groq request failed")


class CachedLLM:
    """Disk cache keyed by (model, system, user). Delete the folder to reset it."""

    def __init__(self, inner: LLM, cache_dir: Path = Path(".cache/llm")) -> None:
        self._inner = inner
        self._dir = cache_dir

    def complete(self, system: str, user: str, model: str) -> LLMResult:
        raw = json.dumps([model, system, user], ensure_ascii=False)
        path = self._dir / f"{hashlib.sha256(raw.encode()).hexdigest()}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return LLMResult(**data, cached=True)
        result = self._inner.complete(system, user, model)
        self._dir.mkdir(parents=True, exist_ok=True)
        stored = {
            "text": result.text,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        }
        path.write_text(json.dumps(stored), encoding="utf-8")
        return result
