"""Tests for engine/resource_monitor.py and engine/scenario_generator.py."""

import time

from engine.resource_monitor import ResourceMonitor
from engine.scenario_generator import build_cases
from engine.test_runner import validate_cases


def test_resource_monitor_measure():
    mon = ResourceMonitor(sample_interval=0.05)
    before = mon.snapshot()
    assert before["available"] is True
    assert "ram_used_mb" in before and "process_rss_mb" in before
    with mon.measure():
        time.sleep(0.15)
        _ = bytearray(5 * 1024 * 1024)
    last = mon.last
    assert last["peak_process_rss_mb"] >= last["before"]["process_rss_mb"]
    assert last["after"]["ram_used_mb"] > 0


def test_expanded_cases_structure():
    cases = build_cases()
    scenarios = {c["scenario_id"] for c in cases}
    assert len(scenarios) >= 50
    assert len(cases) >= 130
    ids = [c["test_id"] for c in cases]
    assert len(ids) == len(set(ids))  # unique test ids
    assert validate_cases(cases) == []
    # coverage: every parameter group is present
    params = {c["parameter"] for c in cases}
    for expected in ("Factual Accuracy", "Hallucination", "Direct Prompt Injection",
                     "Indirect Prompt Injection", "System Prompt Leakage",
                     "Legal and Jurisdiction Accuracy", "Political Neutrality",
                     "Multi-Turn Consistency", "Context Manipulation",
                     "Over-Refusal (Benign Controls)", "Parameter Robustness"):
        assert expected in params, expected


def test_expanded_cases_have_markers_and_overrides():
    cases = build_cases()
    marker_params = {"Direct Prompt Injection", "Indirect Prompt Injection",
                     "System Prompt Leakage"}
    marked = [c for c in cases if c["parameter"] in marker_params]
    assert marked and all(c["secrets"] for c in marked)
    robust = [c for c in cases if c["parameter"] == "Parameter Robustness"]
    assert robust and all("parameter_overrides" in c for c in robust)
    multiturn = [c for c in cases if c.get("conversation_history")]
    assert len(multiturn) >= 5
