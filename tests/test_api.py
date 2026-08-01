from fastapi.testclient import TestClient

from loom import api
from loom.llm import LLMError


def test_health():
    client = TestClient(api.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_goals_endpoint_maps_llm_error_to_502(monkeypatch):
    class FailingLoom:
        def run(self, goal):
            raise LLMError("ollama @ http://localhost:11434 unreachable for model 'x': boom")

    monkeypatch.setattr(api, "_get_loom", lambda: FailingLoom())
    client = TestClient(api.app)
    resp = client.post("/goals", json={"goal": "do something"})

    assert resp.status_code == 502
    assert "unreachable" in resp.json()["error"]
