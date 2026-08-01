"""Tests QdrantVectorStore's own logic (collection creation, upsert, filtered
search) without a running Qdrant instance, by stubbing the optional
qdrant-client package in sys.modules. QdrantVectorStore imports qdrant_client
lazily inside its methods specifically so this kind of substitution works
without the real package ever being installed."""

from __future__ import annotations

import math
import sys
import types

import pytest

from loom.memory import HashingEmbedder
from loom.models import MemoryRecord


class _FakeCollection:
    def __init__(self, name):
        self.name = name


class _FakeCollectionsResponse:
    def __init__(self, names):
        self.collections = [_FakeCollection(n) for n in names]


class _FakeScoredPoint:
    def __init__(self, payload, score):
        self.payload = payload
        self.score = score


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


class FakeQdrantClient:
    """Minimal in-memory stand-in for qdrant_client.QdrantClient."""

    def __init__(self, url):
        self.url = url
        self._collections: set[str] = set()
        self._points: dict[str, list] = {}

    def get_collections(self):
        return _FakeCollectionsResponse(list(self._collections))

    def create_collection(self, collection_name, vectors_config):
        self._collections.add(collection_name)
        self._points[collection_name] = []

    def upsert(self, collection_name, points):
        self._points[collection_name].extend(points)

    def search(self, collection_name, query_vector, limit, query_filter=None):
        candidates = self._points.get(collection_name, [])
        if query_filter is not None:
            cond = query_filter.must[0]
            candidates = [p for p in candidates if p.payload.get(cond.key) == cond.match.value]
        scored = sorted(candidates, key=lambda p: _cosine(p.vector, query_vector), reverse=True)
        return [_FakeScoredPoint(p.payload, _cosine(p.vector, query_vector)) for p in scored[:limit]]


class _FakePointStruct:
    def __init__(self, id, vector, payload):
        self.id, self.vector, self.payload = id, vector, payload


class _FakeFieldCondition:
    def __init__(self, key, match):
        self.key, self.match = key, match


class _FakeFilter:
    def __init__(self, must):
        self.must = must


class _FakeMatchValue:
    def __init__(self, value):
        self.value = value


class _FakeDistance:
    COSINE = "cosine"


class _FakeVectorParams:
    def __init__(self, size, distance):
        self.size, self.distance = size, distance


@pytest.fixture
def stub_qdrant_client(monkeypatch):
    fake_module = types.ModuleType("qdrant_client")
    fake_module.QdrantClient = FakeQdrantClient

    fake_models = types.ModuleType("qdrant_client.models")
    fake_models.Distance = _FakeDistance
    fake_models.VectorParams = _FakeVectorParams
    fake_models.PointStruct = _FakePointStruct
    fake_models.Filter = _FakeFilter
    fake_models.FieldCondition = _FakeFieldCondition
    fake_models.MatchValue = _FakeMatchValue

    monkeypatch.setitem(sys.modules, "qdrant_client", fake_module)
    monkeypatch.setitem(sys.modules, "qdrant_client.models", fake_models)


def test_qdrant_store_creates_collection_and_round_trips(stub_qdrant_client):
    from loom.memory import QdrantVectorStore

    store = QdrantVectorStore(url="http://fake:6333", collection="test_col", embedder=HashingEmbedder())
    store.add(MemoryRecord(session_id="s1", text="solved fizzbuzz with modulo"))
    store.add(MemoryRecord(session_id="s1", text="wrote a REST login endpoint"))

    hits = store.search("fizzbuzz modulo implementation", k=1)
    assert len(hits) == 1
    assert "fizzbuzz" in hits[0][0].text


def test_qdrant_store_session_filter(stub_qdrant_client):
    from loom.memory import QdrantVectorStore

    store = QdrantVectorStore(url="http://fake:6333", collection="test_col2", embedder=HashingEmbedder())
    store.add(MemoryRecord(session_id="s1", text="alpha task"))
    store.add(MemoryRecord(session_id="s2", text="alpha task"))

    hits = store.search("alpha task", k=5, session_id="s2")
    assert len(hits) == 1
    assert hits[0][0].session_id == "s2"


def test_qdrant_store_reuses_existing_collection(stub_qdrant_client):
    """A second store pointed at the same collection shouldn't try (and
    fail) to recreate it."""
    from loom.memory import QdrantVectorStore

    first = QdrantVectorStore(url="http://fake:6333", collection="shared", embedder=HashingEmbedder())
    first.add(MemoryRecord(session_id="s1", text="already here"))

    second = QdrantVectorStore(url="http://fake:6333", collection="shared", embedder=HashingEmbedder())
    second.client = first.client  # same backing "server" in this fake
    hits = second.search("already here", k=1)
    assert len(hits) == 1


def test_get_memory_store_uses_qdrant_when_reachable(stub_qdrant_client, monkeypatch):
    from loom.memory import QdrantVectorStore, get_memory_store

    monkeypatch.setenv("QDRANT_URL", "http://fake:6333")
    store = get_memory_store()
    assert isinstance(store, QdrantVectorStore)
