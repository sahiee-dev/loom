"""Deterministic fake LLM client for tests -- no network, no real model."""

from __future__ import annotations

from loom.llm import LLMClient


class FakeLLMClient(LLMClient):
    """Returns responses from a fixed list in order, one per call. If the
    list runs out, repeats the last response."""

    def __init__(self, responses: list[str], model: str = "fake-model"):
        self.model = model
        self.responses = responses
        self.calls: list[dict] = []

    def complete(self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 1536) -> str:
        idx = min(len(self.calls), len(self.responses) - 1)
        self.calls.append({"system": system, "user": user})
        return self.responses[idx]
