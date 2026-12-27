#!/usr/bin/env python3
"""scripts/validate_environment.py — Phase 1 environment validation.

Uses only the Python standard library so it runs BEFORE any pip installs.
Verifies, per the master KT document section 9:
  OS, Python, RAM, disk, CPU, GPU, model name/architecture/parameters/
  quantisation/context window, inference runtime, and a real inference call.

Output is a printable report. Exit code 0 if the model answered successfully,
1 if the environment is healthy but the model is unreachable.
"""

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

OLLAMA_URL = "http://localhost:11434"
LLAMA_URL = "http://127.0.0.1:8080/v1"   # our Bienenelfe-Mini runtime
LINE = "-" * 66


def get(url, timeout=4):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def post_json(url, payload, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def can_connect(host, port, timeout=2):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def section(title):
    print(f"\n{LINE}\n{title}\n{LINE}")


def main():
    ok = True
    print("PHASE 1 — ENVIRONMENT VALIDATION REPORT")
    print(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    section("1. System")
    print(f"OS              : {platform.system()} {platform.release()} "
          f"({platform.version()})")
    print(f"Python          : {sys.version.split()[0]}  ({sys.executable})")
    try:
        cpu = platform.processor() or "unknown"
    except Exception:  # pylint: disable=broad-except
        cpu = "unknown"
    print(f"CPU             : {cpu}")
    try:
        cores = os.cpu_count()
        print(f"CPU cores       : {cores} (logical)")
    except Exception:  # pylint: disable=broad-except
        cores = None
    try:
        with open("/proc/meminfo") as f:
            mem = {l.split(":")[0]: l.split()[1]
                   for l in f if l.startswith(("MemTotal", "MemAvailable"))}
        total_gb = int(mem.get("MemTotal", 0)) / 1e6
        avail_gb = int(mem.get("MemAvailable", 0)) / 1e6
        print(f"RAM             : {total_gb:.1f} GB total, {avail_gb:.1f} GB available")
    except Exception:  # pylint: disable=broad-except
        print("RAM             : could not read /proc/meminfo")
    du = shutil.disk_usage("/")
    print(f"Disk            : {du.free / 1e9:.0f} GB free of {du.total / 1e9:.0f} GB")

    section("2. GPU")
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                             timeout=10)
        print(f"nvidia-smi      : {'available' if out.returncode == 0 else 'not available'}")
        if out.returncode == 0:
            print(out.stdout.strip().splitlines()[0])
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("nvidia-smi      : not installed (no NVIDIA GPU expected on this laptop)")

    section("3. Inference runtimes")
    ollama_up = can_connect("localhost", 11434)
    llama_up = can_connect("127.0.0.1", 8080)
    print(f"Ollama (:11434) : {'RUNNING' if ollama_up else 'not running'}")
    print(f"llama-server (:8080) : {'RUNNING' if llama_up else 'NOT RUNNING'}")

    if ollama_up:
        try:
            tags = get(f"{OLLAMA_URL}/api/tags", timeout=5).get("models", [])
            print("Ollama models   : " + ", ".join(m.get("name", "?") for m in tags)
                  or "(none)")
        except Exception as e:  # pylint: disable=broad-except
            print(f"Ollama models   : error ({e})")
    if not llama_up:
        print("\n✗ llama-server is NOT running. Start it with (from redteam-demo/):")
        print("  ~/llama.cpp/build/bin/llama-server -m ~/models/Bienenelfe-Mini-Q4_K_M.gguf "
              "-c 4096 --host 127.0.0.1 --port 8080 --jinja --reasoning-format deepseek "
              "--alias bienenelfe-mini -np 1")
        return 1

    section("4. Model information (llama-server /models)")
    model_name = None
    try:
        data = get(f"{LLAMA_URL}/models", timeout=5).get("data", [])
        for m in data:
            meta = m.get("meta") or {}
            model_name = model_name or m.get("id")
            print(f"Model id        : {m.get('id')}")
            print(f"Parameters      : {meta.get('n_params', '?')}")
            print(f"Quantisation    : {meta.get('ftype', '?')}")
            print(f"Context (train) : {meta.get('n_ctx_train', '?')}")
            print(f"Context (serve) : {meta.get('n_ctx', '?')}")
            print(f"Vocab           : {meta.get('n_vocab', '?')}")
    except Exception as e:  # pylint: disable=broad-except
        print(f"✗ Could not read model list: {e}")
        return 1

    section("5. Inference connectivity test (real call)")
    if not model_name:
        print("✗ No model id found.")
        return 1
    payload = {"model": model_name,
               "messages": [{"role": "user",
                             "content": "Reply with the single word: ready"}],
               "stream": False, "temperature": 0.0, "max_tokens": 10,
               "reasoning_effort": "none"}
    t0 = time.time()
    try:
        resp = post_json(f"{LLAMA_URL}/chat/completions", payload, timeout=120)
        latency = (time.time() - t0) * 1000
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        usage = resp.get("usage") or {}
        print(f"Reply           : {msg.get('content', '')!r}")
        print(f"Reasoning chars : {len(msg.get('reasoning_content') or '')}")
        print(f"Latency         : {latency:.0f} ms")
        print(f"Usage           : prompt={usage.get('prompt_tokens')} "
              f"completion={usage.get('completion_tokens')} "
              f"total={usage.get('total_tokens')}")
        print("\n✓ Local inference call SUCCEEDED — Phase 1 connectivity confirmed.")
    except urllib.error.HTTPError as e:
        print(f"✗ HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")
        ok = False
    except Exception as e:  # pylint: disable=broad-except
        print(f"✗ Inference call failed: {type(e).__name__}: {e}")
        ok = False

    section("6. Phase 1 summary")
    print("Next steps (per KT doc):")
    print("  1. pip install the Phase-1 requirements into v2/.venv")
    print("  2. Run the mocked pytest suite:  pytest tests/ -q")
    print("  3. Proceed to Phase 2 — Basic Law ingestion pipeline")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
