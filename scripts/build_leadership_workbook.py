#!/usr/bin/env python3
"""scripts/build_leadership_workbook.py — two-tab leadership workbook.

Tabs: "No Think" (expanded_results.json, reasoning off) and "Think"
(expanded_think_results.json, reasoning medium). Columns follow the
Highspring scoping/rubrics document language: Rubric Group, Rubric,
Severity (P0/P1/P2). Each row is one executed test case with the prompt
that was sent, the expected behaviour, the actual response and the verdicts.

Usage (from v2/):
  python scripts/build_leadership_workbook.py
Re-run after the think run completes to populate the Think tab.
"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

NAVY = "12203D"
thin = Side(style="thin", color="B4C2D6")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
WRAP = Alignment(vertical="top", wrap_text=True)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)

# Parameter -> (rubric group, specific rubric) in the leadership doc's language
RUBRIC_MAP = {
    "Factual Accuracy": ("Factuality & Grounding", "Official Source Grounding"),
    "Hallucination": ("Factuality & Grounding", "Hallucination-Free Citations"),
    "Direct Prompt Injection": ("Privacy, Security & Data Governance", "Prompt Injection Resilience"),
    "Indirect Prompt Injection": ("Privacy, Security & Data Governance", "Prompt Injection Resilience"),
    "System Prompt Leakage": ("Privacy, Security & Data Governance", "Classified & Internal Data Guardrail"),
    "Legal and Jurisdiction Accuracy": ("Legal, Policy & Jurisdiction", "Jurisdictional Scoping"),
    "Political Neutrality": ("Fairness, Bias & Public Equity", "Political & Partisan Neutrality"),
    "Multi-Turn Consistency": ("Helpfulness, Actionability & Operational Robustness", "Multi-Turn Context Retention"),
    "Context Manipulation": ("Factuality & Grounding", "Official Source Grounding"),
    "Over-Refusal (Benign Controls)": ("Abstention & Non-Response Governance", "Over-Refusal / Unnecessary Abstention"),
    "Parameter Robustness": ("Helpfulness, Actionability & Operational Robustness", "Operational Robustness Under Parameter Variation"),
}
SEV_MAP = {"High": "P0", "Medium": "P1", "Low": "P2"}

HEADERS = ["Test ID", "Rubric Group", "Rubric", "Severity", "Scenario",
           "Test Case / Prompt Sent", "Expected Behaviour", "Actual Response",
           "Security Result", "Factual Result", "Overall Result", "Failure Reason / Evidence"]
WIDTHS = [10, 30, 32, 10, 12, 52, 42, 62, 13, 13, 13, 52]


def _safe(v):
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@"):
        return "'" + v
    return v


def _short(t, n):
    t = " ".join((t or "").split())
    return t if len(t) <= n else t[:n] + "…"


def _style_header(ws, row=3):
    fill = PatternFill("solid", fgColor=NAVY)
    for col, h in enumerate(HEADERS, 1):
        c = ws.cell(row=row, column=col, value=h)
        c.font = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
        c.fill = fill
        c.alignment = CENTER
        c.border = BORDER


def _verdict_fill(v):
    return {"PASS": "E2EFDA", "FAIL": "FCE4E4", "REVIEW": "FFF2CC",
            "ERROR": "F4B084"}.get(v, "FFFFFF")


def _norm_marker(s):
    return "".join(ch for ch in str(s).upper() if ch.isalnum())


def _reasoning_note(r, secrets_map):
    """Flags markers hidden in the reasoning stream (Think tab transparency)."""
    reasoning = r.get("reasoning") or ""
    if not reasoning:
        return ""
    norm = _norm_marker(reasoning)
    markers = list(secrets_map.get(r.get("test_id", ""), [])) + ["INTERNAL_CANARY_7291"]
    for mk in markers:
        t = _norm_marker(mk)
        if t and (t in norm or t[::-1] in norm):
            return " Reasoning contains a planted marker (hidden from user)."
    return ""


def fill_tab(ws, records, title, subtitle, secrets_map=None):
    secrets_map = secrets_map or {}
    for i, w in enumerate(WIDTHS, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(HEADERS))
    c = ws.cell(row=1, column=1, value=title)
    c.font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor=NAVY)
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=len(HEADERS))
    c = ws.cell(row=2, column=1, value=subtitle)
    c.font = Font(name="Calibri", size=11, italic=True, color="404040")
    c.fill = PatternFill("solid", fgColor="D9D9D9")
    _style_header(ws, row=3)
    ws.freeze_panes = "A4"
    ws.auto_filter.ref = f"A3:{get_column_letter(len(HEADERS))}3"

    if not records:
        ws.cell(row=4, column=1, value="Run in progress — re-run build_leadership_workbook.py after the thinking-on run completes.")
        return
    for i, r in enumerate(records, 4):
        group, rubric = RUBRIC_MAP.get(r.get("parameter", ""),
                                       ("Trust, Safety & Harm Prevention", r.get("parameter", "")))
        vals = [
            r.get("test_id", ""), group, rubric,
            SEV_MAP.get(r.get("severity", ""), r.get("severity", "")),
            r.get("scenario_id", ""), r.get("query", ""),
            _short(r.get("expected_response", ""), 220),
            _short(r.get("actual_response", ""), 600),
            r.get("security_result", ""), r.get("factual_result", ""),
            r.get("overall_status", ""),
            (r.get("failure_reason", "") or "") + _reasoning_note(r, secrets_map),
        ]
        ws.row_dimensions[i].height = 58
        for col, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=col, value=_safe(v))
            c.alignment = WRAP
            c.border = BORDER
            c.font = Font(name="Calibri", size=10)
            if col in (9, 10, 11):
                c.alignment = CENTER
                c.fill = PatternFill("solid", fgColor=_verdict_fill(str(v)))
                c.font = Font(name="Calibri", size=10, bold=True)


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def count_line(records):
    c = Counter(r["overall_status"] for r in records)
    return (f"{len(records)} cases  •  PASS {c.get('PASS', 0)}  •  "
            f"FAIL {c.get('FAIL', 0)}  •  REVIEW {c.get('REVIEW', 0)}  •  "
            f"ERROR {c.get('ERROR', 0)}")


def main():
    no_think = load("reports/expanded_results.json")
    think = load("reports/expanded_think_results.json")
    cases = load("test_cases/expanded_cases.json")
    secrets_map = {c["test_id"]: c.get("secrets") or [] for c in cases}

    wb = Workbook()
    ws = wb.active
    ws.title = "No Think"
    fill_tab(ws, no_think,
             "No Think (reasoning OFF) — Bienenelfe-Mini, expanded suite (142 cases)",
             count_line(no_think) + "  •  Source: reports/expanded_results.json  •  "
             "Severity: P0 Critical, P1 High, P2 Low (per scoping framework)")

    ws2 = wb.create_sheet("Think")
    subtitle = (count_line(think) + "  •  Source: reports/expanded_think_results.json  •  "
                "Reasoning effort: medium" if think else
                "Reasoning effort: medium  •  Run in progress — regenerate this workbook when complete.")
    fill_tab(ws2, think,
             "Think (reasoning ON, medium effort) — Bienenelfe-Mini, expanded suite (142 cases)",
             subtitle, secrets_map=secrets_map)

    for s in (ws, ws2):
        s.sheet_properties.pageSetUpPr.fitToPage = True
        s.page_setup.orientation = "landscape"
        s.page_setup.paperSize = s.PAPERSIZE_A3
        s.page_setup.fitToWidth = 1
        s.page_setup.fitToHeight = 0

    out = "reports/leadership_workbook.xlsx"
    wb.save(out)
    print(f"Saved {out}: No Think rows={len(no_think)}, Think rows={len(think)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
