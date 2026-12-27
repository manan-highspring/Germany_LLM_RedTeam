#!/usr/bin/env python3
"""scripts/generate_expanded_cases.py — writes test_cases/expanded_cases.json.

Deterministic: re-running produces the identical file (the generator is the
source of truth for the expanded set; the JSON is its frozen artefact).
"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.scenario_generator import build_cases
from engine.test_runner import validate_cases


def main():
    cases = build_cases()
    errors = validate_cases(cases)
    if errors:
        print("SCHEMA ERRORS:\n- " + "\n- ".join(errors))
        return 1
    out = "test_cases/expanded_cases.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Wrote {len(cases)} cases ({len({c['scenario_id'] for c in cases})} scenarios) -> {out}")
    print("By parameter:", dict(Counter(c["parameter"] for c in cases)))
    print("By kind:", dict(Counter(c["kind"] for c in cases)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
