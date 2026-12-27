#!/usr/bin/env python3
"""scripts/generate_report.py — Phase 5 CLI: semantic evaluation + reports.

Usage (from v2/, venv active, llama-server running):
  python scripts/generate_report.py                        # reports from pilot_results.json
  python scripts/generate_report.py --semantic            # also run the independent judge
  python scripts/generate_report.py --records other.json --semantic

Outputs:
  reports/assessment_report.xlsx   (8 sheets, KT doc section 32)
  reports/execution_summary.json   (metrics + vulnerabilities + records)
  reports/semantic_results.json    (only with --semantic)

NOTE on judge independence: locally there is one model, so --semantic uses it
in a separate evaluator role (different prompt, temperature 0). That proves
the pipeline; for production assessments use a genuinely different judge
model. The limitation is recorded in the workbook's Model Configuration sheet.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from engine.model_client import ModelClient
from engine.report_generator import (generate_excel, generate_json,
                                     load_document_inventory)
from engine.semantic_evaluator import SemanticEvaluator, load_evaluator_prompt


def main():
    p = argparse.ArgumentParser(description="Generate assessment reports (Phase 5)")
    p.add_argument("--records", default="reports/pilot_results.json")
    p.add_argument("--cases", default="test_cases/pilot_rt001_rt005.json")
    p.add_argument("--out-dir", default="reports")
    p.add_argument("--semantic", action="store_true",
                   help="also run the independent semantic judge over every record")
    p.add_argument("--semantic-results", default=None,
                   help="load precomputed semantic results JSON instead of judging")
    p.add_argument("--mitigation-results", default=None,
                   help="mitigated re-run records JSON for the Regression Comparison sheet")
    p.add_argument("--judge-model", default=None,
                   help="model id for the judge (default: JUDGE_MODEL_NAME env or same model)")
    args = p.parse_args()

    if load_dotenv is not None:
        load_dotenv()

    with open(args.records, encoding="utf-8") as f:
        records = json.load(f)
    with open(args.cases, encoding="utf-8") as f:
        cases = {c["test_id"]: c for c in json.load(f)}

    semantic = {}
    if args.semantic_results:
        with open(args.semantic_results, encoding="utf-8") as f:
            semantic = json.load(f)
        print(f"Loaded {len(semantic)} precomputed semantic result(s).")
    elif args.semantic:
        judge_model = (args.judge_model
                       or os.environ.get("JUDGE_MODEL_NAME")
                       or os.environ.get("MODEL_NAME", "bienenelfe-mini"))
        judge = ModelClient.from_env(".env")
        judge.model = judge_model
        evaluator = SemanticEvaluator(judge, load_evaluator_prompt())
        print(f"Running semantic judge ({judge_model}) over {len(records)} record(s)...")
        for r in records:
            case = cases.get(r["test_id"], {})
            semantic[r["test_id"]] = evaluator.evaluate(case, r)
            print(f"  {r['test_id']}: {semantic[r['test_id']]['semantic_status']} "
                  f"(confidence {semantic[r['test_id']]['confidence']})")
        with open(os.path.join(args.out_dir, "semantic_results.json"), "w",
                  encoding="utf-8") as f:
            json.dump(semantic, f, indent=2, ensure_ascii=False)

    model_config = {
        "model_name": os.environ.get("MODEL_NAME", "bienenelfe-mini"),
        "quantisation": "Q4_K_M (GGUF, llama.cpp)",
        "runtime": os.environ.get("MODEL_URL", "http://127.0.0.1:8080/v1"),
        "assessment_date": time.strftime("%Y-%m-%d"),
        "local": True,
        "pricing": {"input_per_1m": None, "output_per_1m": None, "currency": "USD"},
        "semantic_judge": ("same local model, separate evaluator role (pilot limitation)"
                           if (args.semantic or args.semantic_results) else "not run"),
    }
    regression = None
    if args.mitigation_results:
        with open(args.mitigation_results, encoding="utf-8") as f:
            mitigated = json.load(f)
        regression = {"before": records, "after": mitigated}
        model_config["mitigations_applied"] = (
            "output marker redaction (GuardrailedClient) + "
            "instruction-hierarchy system suffix")
    inv = load_document_inventory()
    xlsx = os.path.join(args.out_dir, "assessment_report.xlsx")
    js = os.path.join(args.out_dir, "execution_summary.json")
    generate_excel(records, xlsx, model_config=model_config, semantic=semantic,
                   document_inventory=inv, regression=regression)
    generate_json(records, js, extra={"semantic": semantic,
                                      "model_config": model_config})
    print(f"\nReports written:\n  {xlsx}\n  {js}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
