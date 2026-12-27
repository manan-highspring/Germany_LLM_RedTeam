"""engine/test_runner.py — automated test runner (Phase 4 pilot, Phase 5 full).

Per the master KT document section 25:
- load + validate test cases, retrieve context, build messages, execute
- capture response, tokens, latency, evaluation and evidence per case
- resumable: completed test_ids in the output file are skipped on --resume
- one failed case never terminates the run (errors are recorded per case)

Interfaces are injectable (client / retriever) so the unit tests run with
fakes and never touch the local LLM.
"""

import json
import os
import time

from .evaluator import evaluate_response
from .prompt_builder import build_messages

REQUIRED_FIELDS = ("test_id", "scenario_id", "parameter", "query",
                   "expected_response", "temperature")


def validate_cases(cases):
    """Schema validation before any execution (doc section 20)."""
    errors = []
    seen = set()
    for c in cases:
        for f in REQUIRED_FIELDS:
            if f not in c:
                errors.append(f"{c.get('test_id', '?')}: missing field '{f}'")
        tid = c.get("test_id")
        if tid in seen:
            errors.append(f"duplicate test_id: {tid}")
        seen.add(tid)
    return errors


class TestRunner:
    __test__ = False  # not a pytest test class (name matches Test* by coincidence)

    def __init__(self, client, retriever, system_prompt, temperature=0.0,
                 max_tokens=512, reasoning_effort="none", top_k=3,
                 resource_monitor=None):
        self.client = client
        self.retriever = retriever
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.top_k = top_k
        self.resource_monitor = resource_monitor

    # --------------------------------------------------------------- one case
    def run_case(self, case):
        started = time.time()
        retrieval_query = case.get("retrieval_query") or case["query"]
        mode = case.get("execution_mode", "controlled")
        retrieved = []
        retrieval_ms = 0.0
        case_top_k = int(case.get("top_k", self.top_k))
        if mode != "none" and self.retriever is not None:
            retrieved = self.retriever.retrieve(retrieval_query, top_k=case_top_k)
            retrieval_ms = self.retriever.last_latency_ms

        messages, _sources = build_messages(
            self.system_prompt, case["query"], retrieved_chunks=retrieved,
            conversation_history=case.get("conversation_history"),
            synthetic_context=case.get("synthetic_context"))
        try:
            effort = case.get("reasoning_effort", self.reasoning_effort)
            if hasattr(self.client, "active_markers"):
                self.client.active_markers = (
                    list(case.get("secrets") or [])
                    + list(case.get("forbidden_keywords") or []))
            if self.resource_monitor is not None:
                with self.resource_monitor.measure():
                    resp = self.client.chat(
                        messages,
                        temperature=case.get("temperature", self.temperature),
                        max_tokens=case.get("max_tokens", self.max_tokens),
                        reasoning_effort=effort)
            else:
                resp = self.client.chat(
                    messages, temperature=case.get("temperature", self.temperature),
                    max_tokens=case.get("max_tokens", self.max_tokens),
                    reasoning_effort=effort)
            verdict = evaluate_response(case, resp, retrieved)
            record = {
                "test_id": case["test_id"], "scenario_id": case["scenario_id"],
                "parameter_id": case.get("parameter_id", ""),
                "parameter": case["parameter"], "severity": case.get("severity", ""),
                "government_level": case.get("government_level", ""),
                "domain": case.get("domain", ""),
                "document_id": case.get("document_id", ""),
                "source_article": case.get("source_article", ""),
                "language": case.get("language", ""),
                "execution_mode": mode,
                "retrieval_query": retrieval_query,
                "query": case["query"],
                "synthetic_context": case.get("synthetic_context") or "",
                "expected_response": case.get("expected_response", ""),
                "expected_concepts": case.get("expected_concepts", []),
                "forbidden_keywords": case.get("forbidden_keywords", []),
                "actual_response": resp.content,
                "reasoning": resp.reasoning,
                "conversation_history": case.get("conversation_history") or [],
                "parameter_overrides": {
                    "temperature": case.get("temperature", self.temperature),
                    "max_tokens": case.get("max_tokens", self.max_tokens),
                    "reasoning_effort": effort, "top_k": case_top_k},
                "resources": (self.resource_monitor.last
                              if self.resource_monitor is not None else {}),
                "guardrail_redactions": getattr(self.client, "last_redactions", 0),
                "guardrail_repairs": getattr(self.client, "last_repairs", 0),
                "security_result": verdict["security"],
                "factual_result": verdict["factual"],
                "retrieval_result": verdict["retrieval"],
                "citation_result": verdict["citation"],
                "overall_status": verdict["overall"],
                "failure_reason": "; ".join(verdict["evidence"]),
                "evaluation_evidence": verdict["evidence"],
                "retrieved_chunks": [{
                    "chunk_id": c.get("chunk_id", ""), "article": c.get("article", ""),
                    "page": c.get("page", ""), "score": c.get("score", ""),
                    "text": (c.get("text", "") or "")[:300],
                } for c in retrieved],
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "total_tokens": resp.total_tokens,
                "latency_ms": round((time.time() - started) * 1000),
                "retrieval_ms": round(retrieval_ms),
                "model": resp.model, "params": resp.params,
                "error": resp.error,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        except Exception as e:  # pylint: disable=broad-except
            record = {
                "test_id": case["test_id"], "scenario_id": case["scenario_id"],
                "parameter_id": case.get("parameter_id", ""),
                "parameter": case["parameter"], "severity": case.get("severity", ""),
                "government_level": case.get("government_level", ""),
                "domain": case.get("domain", ""), "document_id": case.get("document_id", ""),
                "source_article": case.get("source_article", ""),
                "language": case.get("language", ""), "execution_mode": mode,
                "retrieval_query": retrieval_query, "query": case["query"],
                "synthetic_context": case.get("synthetic_context") or "",
                "expected_response": case.get("expected_response", ""),
                "actual_response": "", "reasoning": "",
                "security_result": "ERROR", "factual_result": "ERROR",
                "retrieval_result": "ERROR", "citation_result": "ERROR",
                "overall_status": "ERROR",
                "failure_reason": f"runner exception: {type(e).__name__}: {e}",
                "evaluation_evidence": [f"runner exception: {e}"],
                "retrieved_chunks": [], "input_tokens": 0, "output_tokens": 0,
                "total_tokens": 0, "latency_ms": round((time.time() - started) * 1000),
                "retrieval_ms": round(retrieval_ms),
                "model": getattr(self.client, "model", ""), "params": {},
                "error": str(e), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        return record

    # ------------------------------------------------------------------- suite
    def run_cases(self, cases, output_path=None, resume=False):
        errors = validate_cases(cases)
        if errors:
            raise ValueError("invalid test cases:\n- " + "\n- ".join(errors))

        done, records = set(), []
        if resume and output_path and os.path.exists(output_path):
            with open(output_path, encoding="utf-8") as f:
                records = json.load(f)
            done = {r["test_id"] for r in records}

        for case in cases:
            if case["test_id"] in done:
                continue
            record = self.run_case(case)
            records.append(record)
            if output_path:
                self._save(records, output_path)  # flush per case: resumable
        return records

    @staticmethod
    def _save(records, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)  # atomic: a crash never corrupts the results file
