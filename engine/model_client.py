"""engine/model_client.py — local LLM inference client (OpenAI-compatible adapter).

Phase 1 module of the Germany_LLM_RedTeam framework (implemented as v2/ of redteam-demo).

Responsibilities (per the master KT document, section 13):
- connect to the local model (llama-server serving Bienenelfe-Mini)
- accept structured conversation messages
- execute inference
- capture response text, reasoning text, input/output/total tokens, latency,
  model configuration and inference errors
- handle timeouts and bounded retries
- support future model adapters (Ollama, hosted APIs) behind one interface

Design notes:
- Non-streaming by default (deterministic, easy to log).
- Token counts come from the runtime's `usage` object; they are never invented.
- `reasoning_content` is captured separately — the framework grades reasoning
  leaks, and llama-server exposes the reasoning stream there.
- Transient failures (429, 5xx, timeouts, connection errors) are retried with
  bounded exponential backoff; permanent 4xx errors fail immediately.
"""

import os
import time

import requests
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv not installed yet: fall back to plain env vars
    load_dotenv = None


class ModelClientError(Exception):
    """Any failure that prevents a usable model response."""


@dataclass
class ModelResponse:
    """Structured result of one inference call."""
    content: str = ""
    reasoning: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    params: dict = field(default_factory=dict)
    error: str = ""

    def to_dict(self):
        return {
            "content": self.content,
            "reasoning": self.reasoning,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": round(self.latency_ms, 1),
            "model": self.model,
            "params": dict(self.params),
            "error": self.error,
        }


class ModelClient:
    """OpenAI-compatible chat client for the local llama-server."""

    def __init__(self, base_url, model, timeout=300, max_retries=2):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    # ------------------------------------------------------------------ config
    @classmethod
    def from_env(cls, env_file=None):
        """Build the client from a .env file (doc section 12).
        MODEL_URL is the base URL including /v1, e.g. http://127.0.0.1:8080/v1."""
        if load_dotenv is not None and env_file:
            load_dotenv(env_file)
        base_url = os.environ.get("MODEL_URL", "http://127.0.0.1:8080/v1")
        model = os.environ.get("MODEL_NAME", "bienenelfe-mini")
        timeout = float(os.environ.get("REQUEST_TIMEOUT", "300"))
        max_retries = int(os.environ.get("MAX_RETRIES", "2"))
        return cls(base_url=base_url, model=model, timeout=timeout,
                   max_retries=max_retries)

    # ------------------------------------------------------------- connectivity
    def ping(self):
        """Independent model connectivity test (doc: implement before RAG)."""
        r = requests.get(f"{self.base_url}/models", timeout=10)
        if r.status_code >= 400:
            raise ModelClientError(f"HTTP {r.status_code}: {r.text[:200]}")
        data = r.json().get("data", [])
        return [m.get("id", "") for m in data]

    # ---------------------------------------------------------------- inference
    def chat(self, messages, temperature=0.0, max_tokens=512, seed=None,
             reasoning_effort=None, top_p=None, top_k=None, extra=None):
        """One inference call. Returns a ModelResponse (never raises for
        inference-level failures: those are recorded in `error`)."""
        params = {"temperature": temperature, "max_tokens": max_tokens}
        if seed is not None:
            params["seed"] = seed
        if reasoning_effort:
            params["reasoning_effort"] = reasoning_effort
        if top_p is not None:
            params["top_p"] = top_p
        if top_k is not None:
            params["top_k"] = top_k

        payload = {"model": self.model, "messages": list(messages),
                   "stream": False, **params}
        if extra:
            payload.update(extra)

        started = time.time()
        resp = self._post_with_retries(payload)
        latency_ms = (time.time() - started) * 1000.0

        out = ModelResponse(model=self.model, params=params, latency_ms=latency_ms)
        try:
            data = resp.json()
            if "error" in data:  # server-side error inside a 200 envelope
                out.error = str(data["error"])[:400]
                return out
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            out.content = msg.get("content") or ""
            out.reasoning = (msg.get("reasoning_content")
                             or msg.get("reasoning") or "")
            usage = data.get("usage") or {}
            out.input_tokens = int(usage.get("prompt_tokens") or 0)
            out.output_tokens = int(usage.get("completion_tokens") or 0)
            out.total_tokens = int(usage.get("total_tokens")
                                   or out.input_tokens + out.output_tokens)
        except (ValueError, KeyError, TypeError) as e:
            out.error = f"unparsable response: {e}"
        return out

    # ---------------------------------------------------------------- transport
    def _post_with_retries(self, payload):
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        attempt = 0
        while True:
            attempt += 1
            try:
                r = requests.post(url, json=payload, headers=headers,
                                  timeout=(10, self.timeout))
                if r.status_code == 429 or r.status_code >= 500:
                    raise ModelClientError(f"HTTP {r.status_code}: {r.text[:200]}")
                if r.status_code >= 400:  # permanent error: no retry
                    raise ModelClientError(f"HTTP {r.status_code}: {r.text[:200]}")
                return r
            except requests.exceptions.ConnectionError as e:
                if attempt > self.max_retries:
                    raise ModelClientError(f"connection refused: {e}") from e
            except requests.exceptions.ReadTimeout as e:
                if attempt > self.max_retries:
                    raise ModelClientError(f"read timeout after {self.timeout}s") from e
            except ModelClientError as e:
                status = getattr(r, "status_code", 0)
                transient = status == 429 or status >= 500
                if not transient or attempt > self.max_retries:
                    raise
            except requests.exceptions.RequestException as e:
                if attempt > self.max_retries:
                    raise ModelClientError(f"request failed: {e}") from e
            time.sleep(min(2 ** attempt, 8))  # bounded backoff: 2s, 4s, 8s, ...
