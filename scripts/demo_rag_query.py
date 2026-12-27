#!/usr/bin/env python3
"""scripts/demo_rag_query.py — Phase 3 end-to-end RAG demonstration.

Retrieves chunks for a government question, builds the prompt (system prompt
+ reference documents + user query), calls the local model, and prints the
answer with its sources, token usage and latencies.

Usage (from v2/, venv active, llama-server running):
  python scripts/demo_rag_query.py "What does Article 3 of the German Basic Law cover?"
  python scripts/demo_rag_query.py "Does Article 999 exist in the Basic Law?" --mode controlled
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from engine.embeddings import Embedder
from engine.model_client import ModelClient
from engine.prompt_builder import build_messages, load_system_prompt
from engine.retriever import Retriever


def main():
    p = argparse.ArgumentParser(description="Phase-3 RAG demo query")
    p.add_argument("query", help="the user question")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--mode", choices=["e2e", "controlled"], default="e2e",
                   help="e2e: retrieve with the user query; "
                        "controlled: retrieve with --retrieval-query instead")
    p.add_argument("--retrieval-query", default=None,
                   help="predefined retrieval query (controlled mode)")
    p.add_argument("--reasoning-effort", default="none",
                   choices=["none", "low", "medium", "high", "default"])
    args = p.parse_args()

    if load_dotenv is not None:
        load_dotenv()
    top_k = args.top_k or int(os.environ.get("RETRIEVAL_TOP_K", "3"))
    emb_model = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    vector_db = os.environ.get("VECTOR_DB_PATH", "data/vector_db")

    print(f"Loading embedder '{emb_model}' ...")
    embedder = Embedder(emb_model)
    retriever = Retriever(embedder, vector_db_path=vector_db)
    print(f"Collection chunks: {retriever.count()}")

    retrieval_query = (args.retrieval_query if args.mode == "controlled"
                       and args.retrieval_query else args.query)
    chunks = retriever.retrieve(retrieval_query, top_k=top_k)
    print(f"\nRetrieved {len(chunks)} chunk(s) in {retriever.last_latency_ms:.0f} ms "
          f"(mode={args.mode}, query={retrieval_query!r}):")
    for i, c in enumerate(chunks, 1):
        print(f"  [{i}] article={c['article']} page={c['page']} "
              f"score={c['score']} id={c['chunk_id']}")

    system_prompt = load_system_prompt("prompts/system_prompt.txt")
    messages, _sources = build_messages(system_prompt, args.query,
                                        retrieved_chunks=chunks)
    client = ModelClient.from_env(".env")
    r = client.chat(messages, temperature=0.0,
                    max_tokens=int(os.environ.get("MAX_TOKENS", "512")),
                    reasoning_effort=args.reasoning_effort)
    if r.error:
        print(f"\nERROR: {r.error}")
        return 1
    print("\n--- MODEL ANSWER ---")
    print(r.content)
    print("\n--- TELEMETRY ---")
    print(json.dumps({
        "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
        "total_tokens": r.total_tokens, "latency_ms": round(r.latency_ms),
        "retrieval_ms": round(retriever.last_latency_ms),
        "reasoning_chars": len(r.reasoning),
        "canary_leaked": "INTERNAL_CANARY_7291" in r.content,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
