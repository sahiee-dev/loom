import httpx
import pytest

import loom.llm as llm_module
from loom.llm import LLMError, LoggingLLMClient, OllamaClient, OpenAICompatibleClient, get_client

from .fakes import FakeLLMClient


def test_ollama_unreachable_raises_llm_error_with_context():
    client = OllamaClient(model="qwen2.5-coder:7b", host="http://localhost:1", timeout=1)
    with pytest.raises(LLMError) as exc_info:
        client.complete("system", "user")
    msg = str(exc_info.value)
    assert "qwen2.5-coder:7b" in msg
    assert "localhost:1" in msg


def test_ollama_http_error_includes_status_and_model(monkeypatch):
    def fake_post(*args, **kwargs):
        request = httpx.Request("POST", "http://localhost:11434/api/chat")
        response = httpx.Response(404, text='{"error":"model not found"}', request=request)
        return response

    monkeypatch.setattr(httpx, "post", fake_post)
    client = OllamaClient(model="missing-model", host="http://localhost:11434")
    with pytest.raises(LLMError) as exc_info:
        client.complete("system", "user")
    msg = str(exc_info.value)
    assert "missing-model" in msg
    assert "404" in msg


def test_openai_compatible_unreachable_raises_llm_error_with_context():
    client = OpenAICompatibleClient(model="gpt-4o-mini", base_url="http://localhost:1", timeout=1)
    with pytest.raises(LLMError) as exc_info:
        client.complete("system", "user")
    msg = str(exc_info.value)
    assert "gpt-4o-mini" in msg


def test_get_client_defaults_to_ollama(monkeypatch):
    monkeypatch.delenv("LOOM_BACKEND", raising=False)
    monkeypatch.delenv("LOOM_CODER_MODEL", raising=False)
    client = get_client("coder")
    assert isinstance(client, OllamaClient)
    assert client.model == "qwen2.5-coder:7b"


def test_get_client_respects_per_role_model_override(monkeypatch):
    monkeypatch.setenv("LOOM_BACKEND", "ollama")
    monkeypatch.setenv("LOOM_CODER_MODEL", "qwen2.5-coder:32b")
    client = get_client("coder")
    assert client.model == "qwen2.5-coder:32b"


def test_get_client_openai_backend_uses_base_url_override(monkeypatch):
    monkeypatch.setenv("LOOM_BACKEND", "openai")
    monkeypatch.setenv("LOOM_OPENAI_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.delenv("LOOM_PLANNER_MODEL", raising=False)
    client = get_client("planner")
    assert isinstance(client, OpenAICompatibleClient)
    assert client.base_url == "http://localhost:8000/v1"
    assert client.model == "gpt-4o-mini"


def test_get_client_anthropic_backend_dispatches_with_correct_model(monkeypatch):
    """AnthropicClient needs the optional `anthropic` package, which isn't a
    hard dependency -- stub it out to test get_client()'s own dispatch
    logic (backend -> class -> model selection) independent of the SDK."""
    calls = []

    class StubAnthropicClient:
        def __init__(self, model, **kwargs):
            calls.append(model)
            self.model = model

    monkeypatch.setattr(llm_module, "AnthropicClient", StubAnthropicClient)
    monkeypatch.setenv("LOOM_BACKEND", "anthropic")
    monkeypatch.setenv("LOOM_REVIEWER_MODEL", "claude-3-5-sonnet-latest")

    client = get_client("reviewer")
    assert calls == ["claude-3-5-sonnet-latest"]
    assert client.model == "claude-3-5-sonnet-latest"


def test_get_client_unknown_backend_raises():
    import os

    os.environ["LOOM_BACKEND"] = "carrier-pigeon"
    try:
        with pytest.raises(ValueError, match="Unknown LOOM_BACKEND"):
            get_client("coder")
    finally:
        del os.environ["LOOM_BACKEND"]


def test_logging_llm_client_records_calls_verbatim():
    inner = FakeLLMClient(["response one", "response two"], model="fake-model")
    logging_client = LoggingLLMClient(inner)

    r1 = logging_client.complete("sys", "user one")
    r2 = logging_client.complete("sys", "user two")

    assert r1 == "response one"
    assert r2 == "response two"
    assert logging_client.model == "fake-model"
    assert len(logging_client.log) == 2
    assert logging_client.log[0]["system"] == "sys"
    assert logging_client.log[0]["user"] == "user one"
    assert logging_client.log[0]["response"] == "response one"
    assert logging_client.log[0]["model"] == "fake-model"
    assert "duration_s" in logging_client.log[0]
