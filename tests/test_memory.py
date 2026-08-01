from loom.memory import HashingEmbedder, LocalVectorStore, get_memory_store
from loom.models import MemoryRecord


def _store(tmp_path):
    return LocalVectorStore(path=tmp_path / "store.jsonl", embedder=HashingEmbedder())


def test_hashing_embedder_is_deterministic_and_unit_norm():
    emb = HashingEmbedder()
    v1 = emb.embed("the quick brown fox")
    v2 = emb.embed("the quick brown fox")
    assert v1 == v2
    norm = sum(x * x for x in v1) ** 0.5
    assert abs(norm - 1.0) < 1e-5


def test_search_ranks_overlapping_text_higher(tmp_path):
    store = _store(tmp_path)
    store.add(MemoryRecord(session_id="s1", text="parsed an iso date string into year month day"))
    store.add(MemoryRecord(session_id="s1", text="multiplied two matrices using transpose"))
    hits = store.search("parsing dates and iso format strings", k=2)
    assert hits[0][0].text.startswith("parsed an iso date")
    assert hits[0][1] > hits[1][1]


def test_search_session_filter(tmp_path):
    store = _store(tmp_path)
    store.add(MemoryRecord(session_id="s1", text="alpha task about email validation"))
    store.add(MemoryRecord(session_id="s2", text="alpha task about email validation"))
    hits = store.search("email validation", k=5, session_id="s2")
    assert len(hits) == 1
    assert hits[0][0].session_id == "s2"


def test_persistence_reloads_records(tmp_path):
    path = tmp_path / "store.jsonl"
    store = LocalVectorStore(path=path, embedder=HashingEmbedder())
    store.add(MemoryRecord(session_id="s1", text="hello world"))

    reloaded = LocalVectorStore(path=path, embedder=HashingEmbedder())
    assert len(reloaded._records) == 1
    assert reloaded._records[0].text == "hello world"


def test_get_memory_store_without_qdrant_url_returns_local(monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    assert isinstance(get_memory_store(), LocalVectorStore)


def test_get_memory_store_falls_back_and_warns_when_qdrant_unreachable(monkeypatch, caplog, tmp_path):
    """Setting QDRANT_URL implies the caller wants persistent shared memory
    (e.g. the docker-compose stack) -- a silent downgrade to the ephemeral
    local store on connection failure would hide a real misconfiguration."""
    monkeypatch.setenv("QDRANT_URL", "http://localhost:1")
    monkeypatch.chdir(tmp_path)
    with caplog.at_level("WARNING"):
        store = get_memory_store()
    assert isinstance(store, LocalVectorStore)
    assert any("QDRANT_URL" in rec.message and "falling back" in rec.message for rec in caplog.records)
