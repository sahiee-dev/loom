import httpx
import pytest

from loom.llm import LLMError, OllamaClient, OpenAICompatibleClient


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
