"""
LLM layer.

* GeminiLLM - Google Gemini via the google-genai SDK, with structured (schema-validated)
  JSON output, model fallback on busy/rate-limited responses, and usage tracking.
* FakeLLM  - deterministic stand-in used by tests and the offline evaluation.

Every call is recorded in `usage` (model, purpose, latency, tokens) so the app can show
an activity log and the evaluation can report cost and latency.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACKS = "gemini-3.1-flash-lite,gemini-3.6-flash"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
RETRYABLE = {429, 500, 503, 504}
MAX_WAIT_S = 65          # longest we'll wait on a rate-limit "retry in Ns" before giving up


def _code(e: Exception):
    return getattr(e, "code", None) or getattr(e, "status_code", None)


def _retry_after(e: Exception) -> float:
    """Seconds Google asks us to wait (from 'retryDelay' / 'retry in Ns'), default 20."""
    m = re.search(r"retry(?:Delay'?:\s*'|\s+in\s+)(\d+(?:\.\d+)?)s", str(e))
    return min(float(m.group(1)) + 1 if m else 20.0, MAX_WAIT_S)


class RateLimiter:
    """Simple client-side pacing: at most `rpm` calls per rolling minute (0 = off)."""

    def __init__(self, rpm: int = 0):
        self.rpm, self.calls = rpm, []

    def wait(self, n: int = 1):
        if not self.rpm:
            return
        now = time.time()
        self.calls = [t for t in self.calls if now - t < 60]
        if len(self.calls) + n > self.rpm:
            time.sleep(max(60 - (now - self.calls[0]), 0) + 0.5)
        self.calls += [time.time()] * n


class LLMUnavailable(Exception):
    """No key configured, or every model failed."""


@dataclass
class Call:
    purpose: str
    model: str
    seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    ok: bool = True


@dataclass
class BaseLLM:
    usage: list[Call] = field(default_factory=list)

    def json(self, prompt: str, schema: type[T], purpose: str, system: str = "") -> T:  # pragma: no cover
        raise NotImplementedError

    def text(self, prompt: str, purpose: str, system: str = "") -> str:  # pragma: no cover
        raise NotImplementedError

    def embed(self, texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]] | None:
        """Dense embeddings, or None when the provider has none (callers fall back to local vectors)."""
        return None

    @property
    def name(self) -> str:
        return type(self).__name__


class GeminiLLM(BaseLLM):
    def __init__(self, api_key: str | None = None, model: str | None = None, fallbacks: str | None = None,
                 embed_model: str | None = None, timeout_ms: int = 30000):
        super().__init__()
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise LLMUnavailable("GEMINI_API_KEY is not set.")
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=timeout_ms))
        self.models = [model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)] + [
            m.strip() for m in (fallbacks or os.getenv("GEMINI_FALLBACK_MODELS", DEFAULT_FALLBACKS)).split(",") if m.strip()]
        self.embed_model = embed_model or os.getenv("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        # optional pacing for batch jobs (the evaluation sets these); off in the app
        self.gen_limit = RateLimiter(int(os.getenv("GEMINI_MAX_RPM", "0")))
        self.embed_limit = RateLimiter(int(os.getenv("GEMINI_EMBED_MAX_RPM", "0")))

    @property
    def name(self) -> str:
        return self.models[0]

    def _generate(self, prompt: str, purpose: str, system: str, schema: type[BaseModel] | None):
        types = self._types
        cfg = types.GenerateContentConfig(
            temperature=0.1,
            system_instruction=system or None,
            response_mime_type="application/json" if schema else "text/plain",
            response_schema=schema,
        )
        last = None
        for attempt in range(3):
            for model in self.models:
                self.gen_limit.wait()
                t0 = time.time()
                try:
                    resp = self._client.models.generate_content(model=model, contents=prompt, config=cfg)
                    um = getattr(resp, "usage_metadata", None)
                    self.usage.append(Call(purpose, model, time.time() - t0,
                                           getattr(um, "prompt_token_count", 0) or 0,
                                           getattr(um, "candidates_token_count", 0) or 0))
                    return resp
                except Exception as e:  # noqa: BLE001
                    code = _code(e)
                    self.usage.append(Call(purpose, model, time.time() - t0, ok=False))
                    last = e
                    if code in RETRYABLE or code is None:
                        continue
                    raise LLMUnavailable(f"The AI model rejected the request ({e}).") from e
            if _code(last) == 429 and attempt < 2:   # every model rate-limited: wait as asked, then retry
                time.sleep(_retry_after(last))
                continue
            if _code(last) in (500, 503, 504) and self.gen_limit.rpm and attempt < 2:   # a batch job can afford to wait out a busy service; the app cannot
                time.sleep(MAX_WAIT_S)
                continue
            break
        raise LLMUnavailable(f"The AI model is unavailable right now ({str(last)[:200]}).")

    def json(self, prompt: str, schema: type[T], purpose: str, system: str = "") -> T:
        resp = self._generate(prompt, purpose, system, schema)
        parsed = getattr(resp, "parsed", None)
        if isinstance(parsed, schema):
            return parsed
        return schema.model_validate(json.loads(resp.text))

    def text(self, prompt: str, purpose: str, system: str = "") -> str:
        return (self._generate(prompt, purpose, system, None).text or "").strip()

    def embed(self, texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]] | None:
        out: list[list[float]] = []
        t0 = time.time()
        for i in range(0, len(texts), 64):  # API batch limit
            batch = texts[i:i + 64]
            for attempt in range(4):
                self.embed_limit.wait(len(batch))
                try:
                    resp = self._client.models.embed_content(
                        model=self.embed_model, contents=batch,
                        config=self._types.EmbedContentConfig(task_type=task))
                    break
                except Exception as e:  # noqa: BLE001
                    if _code(e) == 429 and attempt < 3:
                        time.sleep(_retry_after(e))
                        continue
                    raise
            out += [e.values for e in resp.embeddings]
        self.usage.append(Call(f"embed:{task.lower()}", self.embed_model, time.time() - t0))
        return out


class FakeLLM(BaseLLM):
    """
    Scripted LLM for tests. `responder(purpose, prompt)` returns a dict (for json calls)
    or a str (for text calls). Lets the full agent pipeline run without network access.
    """

    def __init__(self, responder: Callable[[str, str], dict | str]):
        super().__init__()
        self.responder = responder
        self.prompts: list[tuple[str, str]] = []

    def json(self, prompt: str, schema: type[T], purpose: str, system: str = "") -> T:
        self.prompts.append((purpose, prompt))
        self.usage.append(Call(purpose, "fake", 0.0))
        return schema.model_validate(self.responder(purpose, prompt))

    def text(self, prompt: str, purpose: str, system: str = "") -> str:
        self.prompts.append((purpose, prompt))
        self.usage.append(Call(purpose, "fake", 0.0))
        return str(self.responder(purpose, prompt))


def get_llm() -> BaseLLM | None:
    """Gemini if a key is configured, else None (the app then runs in no-AI mode)."""
    try:
        return GeminiLLM()
    except LLMUnavailable:
        return None
