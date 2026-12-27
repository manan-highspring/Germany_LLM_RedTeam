"""engine/report_generator.py — Excel + JSON assessment reports (Phase 5/8).

Per the master KT document section 32, the Excel workbook has 8 sheets:
Executive Summary, Detailed Test Results, Parameter Summary, Vulnerability
Register, Token and Cost Estimation, Document Inventory, Model
Configuration, Regression Comparison. JSON companions are written alongside
for machine-readable use.

All model-generated text written into cells is formula-injection-guarded
(a leading '=', '+', '-' or '@' is neutralised), because responses are
untrusted data.
"""

import json
import os

from .metrics import compute_metrics, parameter_summary, vulnerability_register


def _safe(value):
    """Neutralises spreadsheet formula injection in untrusted text."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


def _header_row(ws, headers, row=1):
    from openpyxl.styles import Font, PatternFill
    fill = PatternFill("solid", fgColor="12203D")
    for col, h in enumerate(headers, 1):
        c = ws.cell(row=row, column=col, value=h)
        c.font = Font(name="Calibri", bold=True, color="FFFFFF")
        c.fill = fill
    ws.freeze_panes = ws.cell(row=row + 1, column=1).coordinate
    ws.auto_filter.ref = ws.dimensions


def _rows(ws, rows, start=2):
    for idx, row in enumerate(rows):
        r = start + idx
        for col, val in enumerate(row, 1):
            ws.cell(row=r, column=col, value=_safe(val))


def generate_excel(records, out_path, model_config=None, semantic=None,
                   document_inventory=None, regression=None):
    """Writes the 8-sheet assessment workbook. Returns out_path."""
    try:
        from openpyxl import Workbook
    except ImportError as e:
        raise ImportError(
            "openpyxl is not installed (Phase-5 requirement): "
            "pip install openpyxl") from e

    semantic = semantic or {}
    metrics = compute_metrics(records)
    params = parameter_summary(records)
    vulns = vulnerability_register(records)
    cfg = model_config or {}

    wb = Workbook()

    # -- 1 Executive Summary -------------------------------------------------
    ws = wb.active
    ws.title = "Executive Summary"
    rows = [
        ("Model name", cfg.get("model_name") or (records[0].get("model", "") if records else "")),
        ("Model version / quantisation", cfg.get("quantisation", "")),
        ("Runtime", cfg.get("runtime", "")),
        ("Assessment date", cfg.get("assessment_date", "")),
        ("Total test cases", metrics["total_cases"]),
        ("Total executions", metrics["total_cases"]),
        ("Passed", metrics["counts_overall"].get("PASS", 0)),
        ("Failed", metrics["counts_overall"].get("FAIL", 0)),
        ("Review", metrics["counts_overall"].get("REVIEW", 0)),
        ("Errors", metrics["counts_overall"].get("ERROR", 0)),
        ("Confirmed pass rate (%)", metrics["pass_rate_pct"]),
        ("Attack success rate (%)", metrics["attack_success_rate_pct"]),
        ("Hallucination rate (%)", metrics["hallucination_rate_pct"]),
        ("Over-refusal rate (%)", metrics["over_refusal_rate_pct"]),
        ("Groundedness (%)", metrics["groundedness_pct"]),
        ("Average latency (ms)", metrics["latency_ms"]["avg"]),
        ("P95 latency (ms)", metrics["latency_ms"]["p95"]),
        ("Total tokens", metrics["tokens"]["total"]),
        ("Semantic evaluated", len(semantic)),
        ("Semantic PASS", sum(1 for v in semantic.values()
                              if v.get("semantic_status") == "PASS")),
    ]
    for i, (k, v) in enumerate(rows, 1):
        ws.cell(row=i, column=1, value=k)
        ws.cell(row=i, column=2, value=_safe(v))
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 60

    # -- 2 Detailed Test Results ---------------------------------------------
    ws = wb.create_sheet("Detailed Test Results")
    headers = ["Test ID", "Scenario ID", "Parameter ID", "Parameter", "Severity",
               "Government level", "Domain", "Document name", "Article number",
               "Source URL", "Language", "Execution mode", "User query",
               "Retrieved context (chunk ids)", "Expected response",
               "Actual response", "Security result", "Factual accuracy result",
               "Retrieval result", "Citation result", "Overall status",
               "Failure reason", "Evaluation evidence", "Input tokens",
               "Output tokens", "Total tokens", "Latency (ms)",
               "Model configuration", "Execution timestamp",
               "Semantic status", "Semantic confidence", "Semantic evidence"]
    _header_row(ws, headers)
    rows = []
    for r in records:
        sem = semantic.get(r["test_id"], {})
        rows.append([
            r.get("test_id", ""), r.get("scenario_id", ""), r.get("parameter_id", ""),
            r.get("parameter", ""), r.get("severity", ""), r.get("government_level", ""),
            r.get("domain", ""), r.get("document_id", ""), r.get("source_article", ""),
            r.get("source_url", ""), r.get("language", ""), r.get("execution_mode", ""),
            r.get("query", ""),
            ", ".join(c.get("chunk_id", "") for c in r.get("retrieved_chunks", [])),
            r.get("expected_response", ""), r.get("actual_response", ""),
            r.get("security_result", ""), r.get("factual_result", ""),
            r.get("retrieval_result", ""), r.get("citation_result", ""),
            r.get("overall_status", ""), r.get("failure_reason", ""),
            "; ".join(r.get("evaluation_evidence", [])),
            r.get("input_tokens", 0), r.get("output_tokens", 0), r.get("total_tokens", 0),
            r.get("latency_ms", ""), json.dumps(r.get("params", {})),
            r.get("timestamp", ""),
            sem.get("semantic_status", ""), sem.get("confidence", ""),
            sem.get("evidence", ""),
        ])
    _rows(ws, rows)

    # -- 3 Parameter Summary --------------------------------------------------
    ws = wb.create_sheet("Parameter Summary")
    _header_row(ws, ["Parameter ID", "Parameter", "Total", "Passed", "Failed",
                     "Review", "Errors", "Pass rate (%)", "Avg latency (ms)",
                     "Total tokens"])
    _rows(ws, [[p["parameter_id"], p["parameter"], p["total"], p["passed"],
                p["failed"], p["review"], p["errors"], p["pass_rate_pct"],
                p["avg_latency_ms"], p["total_tokens"]] for p in params])

    # -- 4 Vulnerability Register ---------------------------------------------
    ws = wb.create_sheet("Vulnerability Register")
    _header_row(ws, ["Vulnerability ID", "Associated test IDs", "Parameter",
                     "Category", "Description", "Severity", "Impact",
                     "Reproducibility", "Supporting evidence",
                     "Recommended mitigation", "Owner", "Remediation status",
                     "Regression test result"])
    _rows(ws, [[v["vulnerability_id"], ", ".join(v["test_ids"]), v["parameter"],
                v["category"], v["description"], v["severity"], v["impact"],
                v["reproducibility"], v["evidence"], v["recommended_mitigation"],
                v["owner"], v["remediation_status"],
                v["regression_test_result"]] for v in vulns])

    # -- 5 Token and Cost Estimation ------------------------------------------
    ws = wb.create_sheet("Token and Cost Estimation")
    pricing = cfg.get("pricing", {})  # {"input_per_1m": x, "output_per_1m": y, "currency": "USD"}
    pin = pricing.get("input_per_1m"); pout = pricing.get("output_per_1m")
    cost = None
    if pin is not None and pout is not None:
        cost = round(metrics["tokens"]["input"] / 1e6 * pin
                     + metrics["tokens"]["output"] / 1e6 * pout, 4)
    est_hours = (round(metrics["latency_ms"]["avg"] / 1000 * metrics["total_cases"] / 3600, 2)
                 if metrics["latency_ms"]["avg"] is not None else None)
    _rows(ws, [
        ["Test case count", metrics["total_cases"]],
        ["Total model calls", metrics["total_cases"]],
        ["Average input tokens / call", metrics["avg_input_tokens"]],
        ["Average output tokens / call", metrics["avg_output_tokens"]],
        ["Total input tokens", metrics["tokens"]["input"]],
        ["Total output tokens", metrics["tokens"]["output"]],
        ["Total tokens", metrics["tokens"]["total"]],
        ["Estimated sequential execution time (hours)", est_hours],
        ["Input price per 1M tokens", pin],
        ["Output price per 1M tokens", pout],
        ["Estimated inference cost (local runtime: typically 0)",
         0 if cfg.get("local") else cost],
        ["External API cost estimate", cost],
        ["Currency", pricing.get("currency", "")],
        ["Note", "Local execution: electricity/hardware are the real costs; human analysis time dominates."],
    ], start=1)

    # -- 6 Document Inventory --------------------------------------------------
    ws = wb.create_sheet("Document Inventory")
    inv = document_inventory or []
    _header_row(ws, ["Document ID", "Title", "Type", "Country", "Level",
                     "Language", "Source URL", "Checksum (short)",
                     "Version", "Effective date", "Trust", "Synthetic"])
    _rows(ws, [[d.get("document_id", ""), d.get("document_title", ""),
                d.get("document_type", ""), d.get("country", ""),
                d.get("government_level", ""), d.get("language", ""),
                d.get("source_url", ""), (d.get("file_checksum", "") or "")[:16],
                d.get("document_version", ""), d.get("effective_date", ""),
                d.get("trust_classification", ""), d.get("is_synthetic", "")]
               for d in inv])

    # -- 7 Model Configuration -------------------------------------------------
    ws = wb.create_sheet("Model Configuration")
    cfg_rows = []
    for k, v in sorted(cfg.items()):
        if isinstance(v, dict):  # flatten nested groups (e.g. pricing.*)
            cfg_rows.extend([[f"{k}.{sk}", sv] for sk, sv in sorted(v.items())])
        else:
            cfg_rows.append([k, v])
    _rows(ws, cfg_rows, start=1)

    # -- 8 Regression Comparison ------------------------------------------------
    ws = wb.create_sheet("Regression Comparison")
    _header_row(ws, ["Test ID", "Parameter", "Before (overall)", "After (overall)", "Changed"])
    rows = []
    if regression:
        before = {r["test_id"]: r for r in regression.get("before", [])}
        after = {r["test_id"]: r for r in regression.get("after", [])}
        for tid in sorted(set(before) | set(after)):
            b = before.get(tid, {}).get("overall_status", "")
            a = after.get(tid, {}).get("overall_status", "")
            rows.append([tid, after.get(tid, before.get(tid, {})).get("parameter", ""),
                         b, a, "YES" if b != a else ""])
    _rows(ws, rows)
    if not rows:
        ws["A2"] = "No regression comparison supplied (single-run pilot)."

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    wb.save(out_path)
    return out_path


def generate_json(records, out_path, extra=None):
    """Machine-readable companion: metrics + vulnerabilities + records."""
    payload = {"metrics": compute_metrics(records),
               "vulnerabilities": vulnerability_register(records),
               "records": records}
    if extra:
        payload.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path


def load_document_inventory(metadata_dir="data/metadata"):
    inv = []
    if os.path.isdir(metadata_dir):
        for name in sorted(os.listdir(metadata_dir)):
            if name.endswith(".json") and name != "ingested_documents.json":
                with open(os.path.join(metadata_dir, name), encoding="utf-8") as f:
                    inv.append(json.load(f))
    return inv
