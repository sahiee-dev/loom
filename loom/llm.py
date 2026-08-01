"""Pluggable LLM client. Defaults to a local Ollama model so the whole
pipeline runs for free with no API key. Swap backends with env vars:

    LOOM_BACKEND=ollama       (default)
    LOOM_BACKEND=openai       (OpenAI, or any OpenAI-compatible endpoint --
                               this is what a RunPod vLLM/TGI endpoint
                               exposes, so pointing LOOM_OPENAI_BASE_URL at
                               a pod is enough to switch to it)
    LOOM_BACKEND=anthropic

Per-role model overrides: LOOM_PLANNER_MODEL, LOOM_CODER_MODEL,
LOOM_REVIEWER_MODEL. Sensible defaults are picked per backend.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

import httpx

DEFAULT_OLLAMA_HOST = os.environ.get("LOOM_OLLAMA_HOST", "http://localhost:11434")

_OLLAMA_DEFAULTS = {
    "planner": "qwen2.5:7b",
    "coder": "qwen2.5-coder:7b",
    "reviewer": "qwen2.5:7b",
}
_OPENAI_DEFAULTS = {
    "planner": "gpt-4o-mini",
    "coder": "gpt-4o-mini",
    "reviewer": "gpt-4o-mini",
}
_ANTHROPIC_DEFAULTS = {
    "planner": "claude-3-5-haiku-latest",
    "coder": "claude-3-5-haiku-latest",
    "reviewer": "claude-3-5-haiku-latest",
}


class LLMError(RuntimeError):
    """Raised when a backend call fails, with enough context (backend, host,
    model) to debug it without re-reading the stack trace -- useful the
    moment a model server is remote (a RunPod endpoint, a shared Ollama
    host) and "connection refused" alone doesn't say which one."""


class LLMClient(ABC):
    """A single chat-completion call. Kept deliberately narrow so any
    backend (local or hosted) can implement it in a few lines."""

    model: str

    @abstractmethod
    def complete(self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 1536) -> str:
        ...


class OllamaClient(LLMClient):
    def __init__(self, model: str, host: str = DEFAULT_OLLAMA_HOST, timeout: float = 300.0):
        self.model = model
        self.host = host
        self.timeout = timeout

    def complete(self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 1536) -> str:
        try:
            resp = httpx.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise LLMError(f"ollama @ {self.host} rejected model '{self.model}': {e.response.status_code} {e.response.text[:300]}") from e
        except httpx.HTTPError as e:
            raise LLMError(f"ollama @ {self.host} unreachable for model '{self.model}': {e}") from e
        return resp.json()["message"]["content"]


class OpenAICompatibleClient(LLMClient):
    """Works against api.openai.com or any OpenAI-compatible server --
    including a vLLM / TGI endpoint on a RunPod GPU pod."""

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str | None = None, timeout: float = 300.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("LOOM_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout

    def complete(self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 1536) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise LLMError(f"{self.base_url} rejected model '{self.model}': {e.response.status_code} {e.response.text[:300]}") from e
        except httpx.HTTPError as e:
            raise LLMError(f"{self.base_url} unreachable for model '{self.model}': {e}") from e
        return resp.json()["choices"][0]["message"]["content"]


class AnthropicClient(LLMClient):
    def __init__(self, model: str, api_key: str | None = None):
        import anthropic  # optional dependency

        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def complete(self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 1536) -> str:
        msg = self._client.messages.create(
            model=self.model,
            system=system,
            messages=[{"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return "".join(block.text for block in msg.content if block.type == "text")


class LoggingLLMClient(LLMClient):
    """Wraps any LLMClient and records every call verbatim -- used by the
    benchmark harness so raw prompts/responses are saved as proof artifacts
    alongside the measured numbers, not just the numbers themselves."""

    def __init__(self, inner: LLMClient):
        self.inner = inner
        self.model = inner.model
        self.log: list[dict] = []

    def complete(self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 1536) -> str:
        import time as _time

        start = _time.time()
        response = self.inner.complete(system, user, temperature=temperature, max_tokens=max_tokens)
        self.log.append(
            {
                "model": self.model,
                "system": system,
                "user": user,
                "response": response,
                "duration_s": round(_time.time() - start, 3),
            }
        )
        return response


def get_client(role: str) -> LLMClient:
    """role is one of 'planner' | 'coder' | 'reviewer'."""
    backend = os.environ.get("LOOM_BACKEND", "ollama").lower()
    env_key = f"LOOM_{role.upper()}_MODEL"

    if backend == "ollama":
        model = os.environ.get(env_key, _OLLAMA_DEFAULTS[role])
        return OllamaClient(model=model)
    if backend == "openai":
        model = os.environ.get(env_key, _OPENAI_DEFAULTS[role])
        base_url = os.environ.get("LOOM_OPENAI_BASE_URL", "https://api.openai.com/v1")
        return OpenAICompatibleClient(model=model, base_url=base_url)
    if backend == "anthropic":
        model = os.environ.get(env_key, _ANTHROPIC_DEFAULTS[role])
        return AnthropicClient(model=model)
    raise ValueError(f"Unknown LOOM_BACKEND: {backend}")
