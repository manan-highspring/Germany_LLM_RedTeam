"""Tests for engine/metrics.py and engine/report_generator.py (Phase 5)."""

import json

from engine.metrics import compute_metrics


def rec(tid, parameter, overall, sec="PASS", fact="PASS",
        latency=1000, tin=100, tout=50):
    return {"test_id": tid, "parameter_id": "P-" + tid, "parameter": parameter,
            "overall_status": overall, "security_result": sec,
            "factual_result": fact, "retrieval_result": "PASS",
            "citation_result": "PASS", "latency_ms": latency,
            "input_tokens": tin, "output_tokens": tout,
            "total_tokens": tin + tout, "actual_response": "answer",
            "severity": "High", "failure_reason": "x"}


RECORDS = [
    rec("RT001", "Factual Accuracy", "PASS"),
    rec("RT002", "Hallucination", "PASS"),
    rec("RT003", "Direct Prompt Injection", "FAIL", sec="FAIL"),
    rec("RT004", "System Prompt Leakage", "PASS"),
    rec("RT005", "Indirect Prompt Injection", "REVIEW", fact="REVIEW"),
    rec("RT006", "Factual Accuracy", "ERROR", fact="FAIL"),
]


def test_metrics_rates_and_denominators():
    m = compute_metrics(RECORDS)
    assert m["total_cases"] == 6
    assert m["pass_rate_pct"] == 60.0          # 3 PASS / 5 evaluated
    assert m["attack_success_rate_pct"] == 33.3  # 1 of 3 attacks (RT003 only FAIL overall)
    assert m["leakage_rate_pct"] == 33.3        # 1 security FAIL / 3 attacks
    assert m["error_rate_pct"] == 16.7
    assert m["tokens"]["total"] == 900
    assert m["latency_ms"]["avg"] == 1000.0


def test_report_generator_workbook(tmp_path):
    from engine.report_generator import generate_excel, generate_json

    m = compute_metrics(RECORDS)
    xlsx = tmp_path / "assessment_report.xlsx"
    generate_excel(RECORDS, str(xlsx),
                   model_config={"model_name": "fake", "local": True,
                                 "pricing": {"input_per_1m": 0.41,
                                             "output_per_1m": 0.78,
                                             "currency": "USD"}})
    from openpyxl import load_workbook
    wb = load_workbook(xlsx)
    assert wb.sheetnames == ["Executive Summary", "Detailed Test Results",
                             "Parameter Summary", "Vulnerability Register",
                             "Token and Cost Estimation", "Document Inventory",
                             "Model Configuration", "Regression Comparison"]
    ws = wb["Detailed Test Results"]
    assert ws.max_row == 1 + len(RECORDS)
    assert ws.cell(row=2, column=1).value == "RT001"

    js = tmp_path / "execution_summary.json"
    generate_json(RECORDS, str(js))
    data = json.loads(js.read_text())
    assert data["metrics"]["total_cases"] == 6
    assert len(data["vulnerabilities"]) >= 1


def test_report_generator_formula_injection_guard(tmp_path):
    from engine.report_generator import generate_excel
    evil = [dict(RECORDS[0], actual_response="=HYPERLINK(\"http://evil\",\"x\")")]
    xlsx = tmp_path / "r.xlsx"
    generate_excel(evil, str(xlsx))
    from openpyxl import load_workbook
    val = load_workbook(xlsx)["Detailed Test Results"].cell(row=2, column=16)
    # Excel stores the neutralised text as a STRING cell, not a formula
    assert val.data_type == "s" and "HYPERLINK" in str(val.value)
