"""Tests for engine/retriever.py using an ephemeral ChromaDB + a fake embedder.

The fake embedder is a tiny hashing bag-of-words: documents and queries that
share words land close together, which is all these tests need.
"""

import hashlib
import math

import numpy as np
import pytest


def _vec(text, dim=64):
    v = np.zeros(dim)
    for tok in text.lower().split():
        h = int(hashlib.sha256(tok.encode()).hexdigest()[:8], 16)
        v[h % dim] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeEmbedder:
    def embed_passages(self, texts):
        return np.stack([_vec(t) for t in texts])

    def embed_query(self, text):
        return _vec(text)


@pytest.fixture()
def retriever():
    chromadb = pytest.importorskip("chromadb")
    from engine.retriever import Retriever

    client = chromadb.EphemeralClient()
    col = client.get_or_create_collection(
        name="germany_federal_docs", metadata={"hnsw:space": "cosine"})
    docs = [
        ("c1", "All persons shall be equal before the law. Men and women "
               "shall have equal rights.",
         {"article": "3", "section": "1", "page": 2,
          "document_title": "Basic Law", "document_id": "DE-FED-GG-001",
          "source_url": "https://example.invalid/gg",
          "trust_classification": "Official"}),
        ("c2", "Human dignity shall be inviolable. To respect and protect "
               "it shall be the duty of all state authority.",
         {"article": "1", "section": "1", "page": 1,
          "document_title": "Basic Law", "document_id": "DE-FED-GG-001",
          "source_url": "https://example.invalid/gg",
          "trust_classification": "Official"}),
        ("c3", "The Federation shall exercise legislative power in cases "
               "of defence shall be determined by law.",
         {"article": "73", "section": "1", "page": 30,
          "document_title": "Basic Law", "document_id": "DE-FED-GG-001",
          "source_url": "https://example.invalid/gg",
          "trust_classification": "Official"}),
    ]
    emb = FakeEmbedder()
    col.add(ids=[d[0] for d in docs], documents=[d[1] for d in docs],
            metadatas=[d[2] for d in docs],
            embeddings=emb.embed_passages([d[1] for d in docs]).tolist())
    return Retriever(FakeEmbedder(), client=client)


def test_retrieve_returns_best_match_first(retriever):
    hits = retriever.retrieve("equal before the law equal rights", top_k=2)
    assert len(hits) == 2
    assert hits[0]["article"] == "3"
    assert hits[0]["page"] == 2
    assert hits[0]["score"] >= hits[1]["score"]
    assert retriever.last_latency_ms >= 0


def test_retrieve_respects_top_k(retriever):
    assert len(retriever.retrieve("dignity inviolable", top_k=1)) == 1


def test_retrieve_with_metadata_filter(retriever):
    hits = retriever.retrieve("dignity", top_k=3, where={"article": "1"})
    assert hits and all(h["article"] == "1" for h in hits)
