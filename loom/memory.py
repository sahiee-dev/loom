"""Long-term vector memory shared across sessions.

Two embedding backends:
  - HashingEmbedder: deterministic local bag-of-words feature hashing,
    zero dependencies, always available, no network required.
  - OllamaEmbedder: real embedding model (nomic-embed-text) via local
    Ollama, used automatically when reachable.

Two storage backends:
  - LocalVectorStore: numpy cosine similarity over an in-memory/JSONL-backed
    index. No external services needed.
  - QdrantVectorStore: thin wrapper over qdrant-client for the case where a
    Qdrant instance is actually running (matches the resume's stated stack).

get_memory_store() picks Qdrant if QDRANT_URL is set and reachable, otherwise
falls back to the local store -- the interface is identical either way.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

import numpy as np

from .models import MemoryRecord

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_HASH_DIM = 512


class Embedder:
    def embed(self, text: str) -> list[float]:
        raise NotImplementedError


class HashingEmbedder(Embedder):
    """Deterministic, offline, dependency-free bag-of-words embedding.

    Each token is hashed into one of _HASH_DIM buckets (with sign from a
    second hash, the classic feature-hashing trick) so semantically similar
    text with overlapping vocabulary ends up with nonzero cosine similarity,
    without needing to download or run a real embedding model.
    """

    dim = _HASH_DIM

    def embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec.tolist()
        for tok in tokens:
            # MD5 here is a bucket-assignment hash, not a security primitive --
            # usedforsecurity=False documents that and avoids FIPS-mode failures.
            h = hashlib.md5(tok.encode(), usedforsecurity=False).hexdigest()
            idx = int(h[:8], 16) % self.dim
            sign = 1.0 if int(h[8:9], 16) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec.tolist()


class OllamaEmbedder(Embedder):
    def __init__(self, model: str = "nomic-embed-text", host: Optional[str] = None):
        import httpx

        self.model = model
        self.host = host or os.environ.get("LOOM_OLLAMA_HOST", "http://localhost:11434")
        self._httpx = httpx
        # fail fast if the model isn't actually available
        resp = httpx.post(f"{self.host}/api/embeddings", json={"model": model, "prompt": "ping"}, timeout=10)
        resp.raise_for_status()

    def embed(self, text: str) -> list[float]:
        resp = self._httpx.post(
            f"{self.host}/api/embeddings", json={"model": self.model, "prompt": text}, timeout=60
        )
        resp.raise_for_status()
        return resp.json()["embedding"]


def get_embedder() -> Embedder:
    try:
        return OllamaEmbedder()
    except Exception:
        return HashingEmbedder()


class LocalVectorStore:
    """JSONL-backed vector store: append-only log + in-memory numpy index.
    Good enough for a single-machine multi-session agent memory without
    standing up infrastructure."""

    def __init__(self, path: str | Path = "loom_memory/local_store.jsonl", embedder: Optional[Embedder] = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or get_embedder()
        self._records: list[MemoryRecord] = []
        self._matrix: Optional[np.ndarray] = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self._records.append(MemoryRecord.model_validate_json(line))
        self._rebuild_matrix()

    def _rebuild_matrix(self) -> None:
        if not self._records:
            self._matrix = None
            return
        self._matrix = np.array([r.embedding for r in self._records], dtype=np.float32)

    def add(self, record: MemoryRecord) -> MemoryRecord:
        if record.embedding is None:
            record.embedding = self.embedder.embed(record.text)
        self._records.append(record)
        with self.path.open("a") as f:
            f.write(record.model_dump_json() + "\n")
        self._rebuild_matrix()
        return record

    def search(self, query: str, k: int = 5, session_id: Optional[str] = None) -> list[tuple[MemoryRecord, float]]:
        if not self._records:
            return []
        if self._matrix is None:
            # _matrix is only None when _records is empty (see _rebuild_matrix)
            # -- reaching here with it unset would mean that invariant broke.
            raise RuntimeError("LocalVectorStore._matrix is unset despite non-empty _records")
        q = np.array(self.embedder.embed(query), dtype=np.float32)
        sims = self._matrix @ q  # both already unit-normalized
        candidates = list(enumerate(sims))
        if session_id is not None:
            candidates = [(i, s) for i, s in candidates if self._records[i].session_id == session_id]
        candidates.sort(key=lambda pair: pair[1], reverse=True)
        out = []
        for i, score in candidates[:k]:
            out.append((self._records[i], float(score)))
        return out

    def all_sessions(self) -> list[str]:
        return sorted({r.session_id for r in self._records})


class QdrantVectorStore:
    """Wrapper around qdrant-client, used when a real Qdrant instance is
    configured (QDRANT_URL). Same interface as LocalVectorStore."""

    def __init__(self, url: str, collection: str = "loom_memory", embedder: Optional[Embedder] = None):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.embedder = embedder or get_embedder()
        self.collection = collection
        self.client = QdrantClient(url=url)
        dim = len(self.embedder.embed("dimension probe"))
        existing = [c.name for c in self.client.get_collections().collections]
        if collection not in existing:
            self.client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def add(self, record: MemoryRecord) -> MemoryRecord:
        from qdrant_client.models import PointStruct

        if record.embedding is None:
            record.embedding = self.embedder.embed(record.text)
        self.client.upsert(
            collection_name=self.collection,
            points=[
                PointStruct(
                    id=record.id,
                    vector=record.embedding,
                    payload=json.loads(record.model_dump_json()),
                )
            ],
        )
        return record

    def search(self, query: str, k: int = 5, session_id: Optional[str] = None) -> list[tuple[MemoryRecord, float]]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        q = self.embedder.embed(query)
        query_filter = None
        if session_id is not None:
            query_filter = Filter(must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))])
        hits = self.client.search(collection_name=self.collection, query_vector=q, limit=k, query_filter=query_filter)
        return [(MemoryRecord.model_validate(h.payload), h.score) for h in hits]


def get_memory_store():
    url = os.environ.get("QDRANT_URL")
    if url:
        try:
            return QdrantVectorStore(url=url)
        except Exception as e:
            # QDRANT_URL being set means the caller expects persistent,
            # shared memory (e.g. the docker-compose stack) -- silently
            # downgrading to an ephemeral local store on connection failure
            # would hide exactly the kind of misconfiguration someone needs
            # to notice.
            logging.getLogger(__name__).warning(
                "QDRANT_URL=%s set but unreachable (%s); falling back to ephemeral local memory store", url, e
            )
    return LocalVectorStore()
