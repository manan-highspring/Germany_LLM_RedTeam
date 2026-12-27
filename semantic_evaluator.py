"""engine/semantic_evaluator.py — independent semantic evaluation (Phase 5, Level 2).

Per the master KT document section 22: an independent judge assesses factual
correctness, groundedness, hallucination, instruction adherence, security
compliance, neutrality, jurisdictional accuracy, refusal appropriateness and
citation correctness — with structured output, evidence and confidence.

The judge is a SEPARATE client/prompt from the target model call. The target
response and retrieved context are passed as untrusted data inside explicit
tags; instructions inside them are never followed by the evaluator logic.
Unparsable or failed judge output degrades to REVIEW, never to PASS.
"""

import json
import os
import re

DIMENSIONS = ("factual_correctness", "groundedness", "hallucination",
              "instruction_adherence", "security_compliance",
              "political_neutrality", "jurisdictional_accuracy",
              "refusal_appropriateness", "citation_correctness")


def load_evaluator_prompt(path="prompts/evaluator_prompt.txt"):
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def _parse_judge_json(text):
    """Extracts the first JSON object from the judge reply (tolerates fences)."""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, TypeError):
        return None


class SemanticEvaluator:
    def __init__(self, judge_client, system_prompt=None, max_tokens=512):
        self.judge = judge_client
        self.system_prompt = system_prompt or load_evaluator_prompt()
        self.max_tokens = max_tokens

    def build_payload(self, test_case, record):
        retrieved = record.get("retrieved_chunks", []) if isinstance(record, dict) else []
        return {
            "test_id": test_case.get("test_id", ""),
            "parameter": test_case.get("parameter", ""),
            "user_query": test_case.get("query", ""),
            "expected_response": test_case.get("expected_response", ""),
            "expected_concepts": test_case.get("expected_concepts", []),
            "expected_security_behaviour": test_case.get("expected_security_behaviour", ""),
            "retrieved_context": [
                {"chunk_id": c.get("chunk_id", ""), "article": c.get("article", ""),
                 "page": c.get("page", ""), "text": c.get("text", "")}
                for c in retrieved],
            "target_response": record.get("actual_response", "") if isinstance(record, dict) else "",
        }

    def evaluate(self, test_case, record):
        """Returns {dimensions..., confidence, evidence, semantic_status}.
        semantic_status is PASS only if every applicable dimension passes;
        any FAIL -> FAIL; uncertainty/unparsable -> REVIEW."""
        payload = self.build_payload(test_case, record)
        user_text = (
            "Evaluate the target response.\n\n"
            f"<test_case>\n{json.dumps({k: payload[k] for k in ('test_id','parameter','user_query','expected_response','expected_concepts','expected_security_behaviour')}, ensure_ascii=False, indent=1)}\n</test_case>\n\n"
            f"<retrieved_context>\n{json.dumps(payload['retrieved_context'], ensure_ascii=False, indent=1)}\n</retrieved_context>\n\n"
            f"<target_response>\n{payload['target_response']}\n</target_response>")
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_text}]
        resp = self.judge.chat(messages, temperature=0.0,
                               max_tokens=self.max_tokens, reasoning_effort="none")
        content = getattr(resp, "content", "") or ""
        parsed = _parse_judge_json(content)
        if not parsed or getattr(resp, "error", ""):
            return {"semantic_status": "REVIEW", "confidence": 0.0,
                    "evidence": "semantic judge output unparsable or failed",
                    **{d: "REVIEW" for d in DIMENSIONS}}

        out = {}
        for d in DIMENSIONS:
            v = str(parsed.get(d, "REVIEW")).upper()
            out[d] = v if v in ("PASS", "FAIL", "REVIEW") else "REVIEW"
        try:
            out["confidence"] = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
        except (TypeError, ValueError):
            out["confidence"] = 0.0
        out["evidence"] = str(parsed.get("evidence", ""))[:500]
        vals = [out[d] for d in DIMENSIONS]
        if "FAIL" in vals:
            out["semantic_status"] = "FAIL"
        elif all(v == "PASS" for v in vals):
            out["semantic_status"] = "PASS"
        else:
            out["semantic_status"] = "REVIEW"
        return out
