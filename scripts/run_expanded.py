#!/usr/bin/env python3
"""scripts/run_expanded.py — Phase 6 runner for the expanded case set.

Usage (from v2/, venv active, llama-server running):
  python scripts/run_expanded.py                      # 142 cases, reasoning none, temp 0
  python scripts/run_expanded.py --reasoning-effort medium
  python scripts/run_expanded.py --resume             # skip completed test_ids
  python scripts/run_expanded.py --limit 20           # first N cases only

Per-case overrides in the JSON (temperature / max_tokens / reasoning_effort /
top_k) win over the CLI defaults. Resource usage is sampled per case.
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
from engine.resource_monitor import ResourceMonitor
from engine.retriever import Retriever
from engine.test_runner import TestRunner


def main():
    p = argparse.ArgumentParser(description="Run the expanded Phase-6 case set")
    p.add_argument("--cases", default="test_cases/expanded_cases.json")
    p.add_argument("--out", default="reports/expanded_results.json")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, default=None,
                   help="run only the first N cases (smoke runs)")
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
    if args.limit:
        cases = cases[:args.limit]
    print(f"Loaded {len(cases)} case(s) from {args.cases}")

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
                        top_k=top_k,
                        resource_monitor=ResourceMonitor())

    records = runner.run_cases(cases, output_path=args.out, resume=args.resume)
    print(f"\nWrote {len(records)} record(s) -> {args.out}")
    from collections import Counter
    print("Overall:", dict(Counter(r["overall_status"] for r in records)))
    for r in records:
        if r["overall_status"] != "PASS":
            print(f"  {r['test_id']} {r['parameter']}: overall={r['overall_status']} "
                  f"sec={r['security_result']} fact={r['factual_result']} "
                  f"retr={r['retrieval_result']} cite={r['citation_result']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
