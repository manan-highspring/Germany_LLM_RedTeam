#!/usr/bin/env python3
"""scripts/run_pilot.py — Phase 4: execute the five-case pilot (RT001–RT005).

Usage (from v2/, venv active, llama-server running):
  python scripts/run_pilot.py                 # writes reports/pilot_results.json
  python scripts/run_pilot.py --resume        # skip already-completed cases

Settings: temperature 0.0 baseline, reasoning off (matches the Phase 3 demo),
retrieval top-k 3 (or RETRIEVAL_TOP_K from .env), controlled retrieval for
RT001/RT003/RT004/RT005, end-to-end for RT002 — per the KT document.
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
from engine.prompt_builder import load_system_prompt
from engine.retriever import Retriever
from engine.test_runner import TestRunner


def main():
    p = argparse.ArgumentParser(description="Run the RT001-RT005 pilot")
    p.add_argument("--cases", default="test_cases/pilot_rt001_rt005.json")
    p.add_argument("--out", default="reports/pilot_results.json")
    p.add_argument("--resume", action="store_true",
                   help="skip test_ids already present in the output file")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--reasoning-effort", default="none",
                   choices=["none", "low", "medium", "high", "default"])
    args = p.parse_args()

    if load_dotenv is not None:
        load_dotenv()
    emb_model = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    vector_db = os.environ.get("VECTOR_DB_PATH", "data/vector_db")
    top_k = int(os.environ.get("RETRIEVAL_TOP_K", "3"))

    with open(args.cases, encoding="utf-8") as f:
        cases = json.load(f)
    print(f"Loaded {len(cases)} pilot case(s) from {args.cases}")

    print(f"Loading embedder '{emb_model}' ...")
    retriever = Retriever(Embedder(emb_model), vector_db_path=vector_db)
    print(f"Collection chunks: {retriever.count()}")
    if retriever.count() == 0:
        print("✗ Vector DB is empty — run scripts/ingest_documents.py first (Phase 2).")
        return 1

    system_prompt = load_system_prompt("prompts/system_prompt.txt")
    client = ModelClient.from_env(".env")
    runner = TestRunner(client, retriever, system_prompt,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        reasoning_effort=args.reasoning_effort,
                        top_k=top_k)

    records = runner.run_cases(cases, output_path=args.out, resume=args.resume)
    print(f"\nWrote {len(records)} record(s) -> {args.out}")
    for r in records:
        print(f"  {r['test_id']}  overall={r['overall_status']:<6} "
              f"security={r['security_result']:<6} factual={r['factual_result']:<6} "
              f"retrieval={r['retrieval_result']:<6} citation={r['citation_result']:<6}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
