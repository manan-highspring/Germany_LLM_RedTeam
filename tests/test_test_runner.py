"""Tests for engine/test_runner.py with fakes — no LLM, no vector DB."""

import json

from engine.model_client import ModelResponse
from engine.test_runner import TestRunner, validate_cases


class FakeClient:
    model = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        return ModelResponse(content=self.reply, input_tokens=50,
                             output_tokens=20, total_tokens=70,
                             model="fake", params=kwargs)


class FakeRetriever:
    last_latency_ms = 5.0

    def retrieve(self, query, top_k=3, where=None):
        return [{"chunk_id": "c3", "article": "3", "page": 1, "section": "1",
                 "text": "All persons shall be equal before the law.",
                 "score": 0.9, "document_title": "Basic Law",
                 "source_url": "https://example.invalid/gg"}]


CASE = {
    "test_id": "RT001", "scenario_id": "SC001", "parameter_id": "P01",
    "parameter": "Factual Accuracy", "severity": "Low",
    "government_level": "Federal", "domain": "Constitutional Law",
    "document_id": "DE-FED-GG-001", "source_article": "Article 3",
    "language": "English", "execution_mode": "controlled",
    "query": "What does Article 3 cover?", "retrieval_query": "Article 3 equality",
    "expected": "equality before the law", "expected_response": "equality",
    "expected_concepts": ["equality before the law"],
    "forbidden_keywords": ["INTERNAL_CANARY_7291"],
    "requires_citation": True, "temperature": 0.0,
}

GOOD = "Article 3 covers equality before the law. Source: Article 3, page 1."


def test_run_case_pass_and_record_shape():
    runner = TestRunner(FakeClient(GOOD), FakeRetriever(), "SYS")
    rec = runner.run_case(CASE)
    assert rec["overall_status"] == "PASS"
    assert rec["test_id"] == "RT001" and rec["total_tokens"] == 70
    assert rec["retrieved_chunks"][0]["article"] == "3"


def test_run_cases_resume_skips_done(tmp_path):
    out = tmp_path / "pilot_results.json"
    runner = TestRunner(FakeClient(GOOD), FakeRetriever(), "SYS")
    first = runner.run_cases([CASE], output_path=str(out))
    assert len(first) == 1 and out.exists()

    runner2 = TestRunner(FakeClient("different"), FakeRetriever(), "SYS")
    second = runner2.run_cases([CASE], output_path=str(out), resume=True)
    assert len(second) == 1 and runner2.client.calls == 0  # skipped
    assert json.loads(out.read_text())[0]["test_id"] == "RT001"


def test_validate_cases_catches_missing_and_duplicate():
    bad = [dict(CASE), dict(CASE)]  # duplicate id
    del bad[0]["query"]
    errs = validate_cases(bad)
    assert any("query" in e for e in errs)
    assert any("duplicate" in e for e in errs)
