"""engine/embeddings.py — multilingual E5 embedding wrapper (Phase 2).

Per the master KT document section 14:
- embedding model: intfloat/multilingual-e5-small
- document chunks embedded with the prefix "passage: "
- queries embedded with the prefix "query: "
- normalised embeddings + cosine similarity (cosine handled by ChromaDB)

The model is downloaded from Hugging Face on first use (~470 MB, cached in
~/.cache/huggingface). If the download fails, nothing here works — surface
that error clearly rather than falling back silently.
"""


class Embedder:
    def __init__(self, model_name="intfloat/multilingual-e5-small"):
        self.model_name = model_name
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is not installed. Install the Phase-2 "
                "requirements (see requirements.txt) or run: "
                "pip install sentence-transformers") from e
        self._st = SentenceTransformer(model_name)

    def embed_passages(self, texts):
        """Embed document chunks (prefix 'passage: ', normalised)."""
        return self._st.encode([f"passage: {t}" for t in texts],
                               normalize_embeddings=True)

    def embed_query(self, text):
        """Embed a single user query (prefix 'query: ', normalised)."""
        return self._st.encode(f"query: {text}", normalize_embeddings=True)
