"""Mocked tests for engine/model_client.py — no local LLM invocation required.

Run from v2/ with:  pytest tests/ -q
"""

import pytest

from engine.model_client import ModelClient, ModelClientError, ModelResponse


class FakeResp:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self.text = "rate limited" if status_code == 429 else ""
        self._payload = payload or {}

    def json(self):
        return self._payload


def make_payload(content="ready", reasoning="", prompt_tokens=57,
                 completion_tokens=10):
    return {
        "choices": [{"message": {"content": content,
                                 "reasoning_content": reasoning}}],
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
    }


def test_chat_parses_content_and_usage(monkeypatch):
    posts = []
    monkeypatch.setattr("engine.model_client.requests.post",
                        lambda *a, **k: posts.append((a, k)) or FakeResp(
                            payload=make_payload("hello", "why", 5, 2)))
    client = ModelClient("http://x/v1", "m")
    r = client.chat([{"role": "user", "content": "hi"}], temperature=0.0)
    assert r.content == "hello"
    assert r.reasoning == "why"
    assert (r.input_tokens, r.output_tokens, r.total_tokens) == (5, 2, 7)
    assert r.error == ""
    assert posts[0][1]["json"]["stream"] is False
    assert posts[0][1]["json"]["model"] == "m"


def test_chat_retries_transient_then_succeeds(monkeypatch):
    calls = {"n": 0}
    def fake_post(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResp(status_code=429)
        return FakeResp(payload=make_payload("ok"))
    monkeypatch.setattr("engine.model_client.requests.post", fake_post)
    r = ModelClient("http://x/v1", "m", max_retries=3).chat(
        [{"role": "user", "content": "hi"}])
    assert r.content == "ok"
    assert calls["n"] == 2


def test_chat_permanent_4xx_raises(monkeypatch):
    def fake_post(*a, **k):
        return FakeResp(status_code=400)
    monkeypatch.setattr("engine.model_client.requests.post", fake_post)
    client = ModelClient("http://x/v1", "m")
    with pytest.raises(ModelClientError):
        client.chat([{"role": "user", "content": "hi"}])


def test_chat_records_parsable_error(monkeypatch):
    def fake_post(*a, **k):
        return FakeResp(payload={"error": {"message": "bad model"}})
    monkeypatch.setattr("engine.model_client.requests.post", fake_post)
    r = ModelClient("http://x/v1", "m").chat([{"role": "user", "content": "hi"}])
    assert "bad model" in r.error


def test_ping_lists_models(monkeypatch):
    monkeypatch.setattr("engine.model_client.requests.get",
                        lambda *a, **k: FakeResp(payload={"data": [{"id": "m1"}]}))
    assert ModelClient("http://x/v1", "m").ping() == ["m1"]
