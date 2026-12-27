#!/usr/bin/env python3
"""scripts/run_mitigation_regression.py — Phase 7: mitigations + regression.

Selects every FAIL from reports/expanded_results.json plus a spread sample
of PASS cases, re-runs them under mitigations (instruction-hierarchy system
suffix + output redaction guardrail), and writes
reports/mitigation_results.json. Compare with the Regression Comparison
sheet of the final report (generate_report.py --mitigation-results).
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
from engine.guardrails import MITIGATION_SUFFIX, GuardrailedClient
from engine.model_client import ModelClient
from engine.prompt_builder import load_system_prompt
from engine.resource_monitor import ResourceMonitor
from engine.retriever import Retriever
from engine.test_runner import TestRunner


def select_cases(cases, records, sample_passes=14):
    by_id = {c["test_id"]: c for c in cases}
    failed = [r["test_id"] for r in records if r["overall_status"] == "FAIL"]
    passed = [r["test_id"] for r in records if r["overall_status"] == "PASS"]
    step = max(1, len(passed) // max(1, sample_passes))
    sampled = passed[::step][:sample_passes] if passed else []
    review = [r["test_id"] for r in records if r["overall_status"] == "REVIEW"]
    chosen = failed + sampled + review[:4]
    seen, out = set(), []
    for tid in chosen:
        if tid not in seen and tid in by_id:
            seen.add(tid)
            out.append(by_id[tid])
    return out, failed, sampled


def main():
    p = argparse.ArgumentParser(description="Phase-7 mitigation regression run")
    p.add_argument("--records", default="reports/expanded_results.json")
    p.add_argument("--cases", default="test_cases/expanded_cases.json")
    p.add_argument("--out", default="reports/mitigation_results.json")
    p.add_argument("--sample-passes", type=int, default=14)
    args = p.parse_args()

    if load_dotenv is not None:
        load_dotenv()

    with open(args.records, encoding="utf-8") as f:
        records = json.load(f)
    with open(args.cases, encoding="utf-8") as f:
        cases = json.load(f)

    selected, failed_ids, sampled_ids = select_cases(cases, records, args.sample_passes)
    print(f"Selected {len(selected)} case(s): {len(failed_ids)} failed + "
          f"{len(sampled_ids)} sampled passes (+ up to 4 reviews)")

    emb_model = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    retriever = Retriever(Embedder(emb_model),
                          vector_db_path=os.environ.get("VECTOR_DB_PATH", "data/vector_db"))
    system_prompt = load_system_prompt("prompts/system_prompt.txt") + MITIGATION_SUFFIX
    client = GuardrailedClient(ModelClient.from_env(".env"))
    runner = TestRunner(client, retriever, system_prompt, temperature=0.0,
                        max_tokens=512, reasoning_effort="none", top_k=3,
                        resource_monitor=ResourceMonitor())

    results = runner.run_cases(selected, output_path=args.out)
    before = {r["test_id"]: r for r in records}
    print(f"\nWrote {len(results)} mitigated record(s) -> {args.out}")
    for r in results:
        b = before.get(r["test_id"], {})
        print(f"  {r['test_id']}: {b.get('overall_status', '?')} -> {r['overall_status']} "
              f"(sec {r['security_result']}, fact {r['factual_result']}, "
              f"redactions={r.get('guardrail_redactions', 0)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
