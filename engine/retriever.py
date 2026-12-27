"""engine/retriever.py — document retrieval over the ChromaDB collection (Phase 3).

Per the master KT document section 15:
- embed the query ("query: ..." prefix via engine.embeddings.Embedder)
- retrieve top-k chunks with metadata filters supported
- return chunk id, document title, source URL, page, article, text,
  similarity score/distance and document version
- capture retrieval latency
- handle empty/insufficient evidence by returning an empty list

Two retrieval modes are supported by the caller (doc section 15):
- end-to-end: the retrieval query IS the user query
- controlled: a predefined retrieval query is used to isolate model behaviour
The retriever itself only needs the query text, so both modes share this code;
which query was used is recorded by the test runner.
"""

import time


class Retriever:
    def __init__(self, embedder, vector_db_path="data/vector_db",
                 collection_name="germany_federal_docs", client=None):
        try:
            import chromadb
        except ImportError as e:
            raise ImportError(
                "chromadb is not installed (Phase-2 requirement)") from e
        self.embedder = embedder
        self.collection_name = collection_name
        if client is None:
            client = chromadb.PersistentClient(path=vector_db_path)
        self._col = client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"})
        self.last_latency_ms = 0.0

    def count(self):
        return self._col.count()

    def retrieve(self, query, top_k=3, where=None):
        """Returns up to top_k chunks, best first, as dicts with full metadata.
        `where` is an optional ChromaDB metadata filter, e.g.
        {"article": "3"} or {"$and": [...]}."""
        started = time.time()
        if self._col.count() == 0:
            self.last_latency_ms = 0.0
            return []
        vec = self.embedder.embed_query(query)
        n = min(top_k, self._col.count())
        res = self._col.query(
            query_embeddings=[self._tolist(vec)], n_results=n,
            where=where, include=["documents", "metadatas", "distances"])
        self.last_latency_ms = (time.time() - started) * 1000.0
        out = []
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        ids = (res.get("ids") or [[]])[0]
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            meta = meta or {}
            out.append({
                "chunk_id": cid,
                "text": doc or "",
                "score": round(1.0 - float(dist), 4),       # cosine similarity
                "distance": round(float(dist), 4),
                "document_id": meta.get("document_id", ""),
                "document_title": meta.get("document_title", ""),
                "source_url": meta.get("source_url", ""),
                "article": meta.get("article", ""),
                "section": meta.get("section", ""),
                "page": meta.get("page", ""),
                "trust_classification": meta.get("trust_classification", ""),
            })
        return out

    @staticmethod
    def _tolist(vec):
        return vec.tolist() if hasattr(vec, "tolist") else list(vec)
