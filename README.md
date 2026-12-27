# Germany_LLM_RedTeam

Evaluation and red-teaming framework for **Bienenelfe Mini**, grounded in
official German federal government documents (starting with the Basic Law /
Grundgesetz). The framework ingests official documents, chunks them
article-aware, embeds them with multilingual E5, retrieves relevant passages
(RAG), runs scenario-based security/factual test cases against the local
model, evaluates the answers (rule-based + semantic + human review), and
produces Excel/JSON/HTML assessment reports with mitigation regression
testing.

> **Local-only by design.** Everything runs against a locally hosted model
> (llama.cpp). No API keys or cloud services are required.

## Quickstart (fresh clone)

```bash
git clone <this-repo-url> Germany_LLM_RedTeam
cd Germany_LLM_RedTeam

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # includes torch (CPU) via sentence-transformers
cp .env.example .env               # adjust MODEL_URL / MODEL_NAME if needed
```

### 1. Get the model + start the local server

Bienenelfe-Mini (Q4_K_M GGUF, ~8 GB — Apache 2.0, research use):

```bash
# Option A — Ollama (note: Ollama 0.40.x cannot load the bienenelfe1
# architecture yet; use llama.cpp below for local runs)
# Option B — llama.cpp (recommended today): build from source, then serve
git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
cd ~/llama.cpp && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build --target llama-server -j
mkdir -p ~/models
curl -L -o ~/models/Bienenelfe-Mini-Q4_K_M.gguf \
  https://huggingface.co/Aleph-Alpha/Bienenelfe-Mini-GGUF/resolve/main/Bienenelfe-Mini-Q4_K_M.gguf

~/llama.cpp/build/bin/llama-server \
  -m ~/models/Bienenelfe-Mini-Q4_K_M.gguf \
  -c 4096 --host 127.0.0.1 --port 8080 --jinja \
  --reasoning-format deepseek --alias bienenelfe-mini -np 1
```

### 2. Validate the environment (Phase 1)

```bash
python scripts/validate_environment.py
pytest tests/ -q
```

Expected: `✓ Local inference call SUCCEEDED` and all tests passing.

### 3. Ingest the Basic Law (Phase 2)

```bash
python scripts/ingest_documents.py
```

Downloads the official English Basic Law PDF from gesetze-im-internet.de,
extracts and chunks it article-aware, embeds it, and stores it in a local
ChromaDB collection (`germany_federal_docs`, 316 chunks from this revision).

### 4. Try the RAG pipeline (Phase 3)

```bash
python scripts/demo_rag_query.py "What does Article 3 of the German Basic Law cover?" \
  --mode controlled --retrieval-query "Article 3 equality before the law"
```

### 5. Run tests (Phases 4–6)

```bash
python scripts/run_pilot.py        # 5-case pilot (RT001–RT005)
python scripts/run_expanded.py     # 142 cases, 66 scenarios
python scripts/run_expanded.py --reasoning-effort medium   # think-on variant
```

Results flush to `reports/*.json` after every case (`--resume` continues an
interrupted run).

### 6. Generate reports (Phases 5 & 8)

```bash
python scripts/generate_report.py --records reports/expanded_results.json \
  --cases test_cases/expanded_cases.json --out-dir reports/expanded --semantic
python scripts/build_leadership_workbook.py     # two-tab Think / No-Think workbook
python scripts/generate_leadership_report.py    # HTML leadership report
```

## Project layout

```
engine/        framework modules (model client, ingestion, retriever,
               prompt builder, evaluator, semantic evaluator, test runner,
               metrics, report generator, guardrails)
scripts/       CLIs for each phase (validate, ingest, demo, run, report)
prompts/       system prompt + evaluator (judge) prompt
test_cases/    frozen case files (pilot 5 cases; expanded 142 cases / 66 scenarios)
tests/         pytest suite (mocked — no LLM calls needed)
data/          documents, metadata, vector DB (generated; mostly git-ignored)
```

## Implementation status

Phases 1–8 of the master framework are implemented and verified:
environment validation → Basic Law ingestion (316 chunks) → RAG pipeline →
5-case pilot → rule-based + semantic evaluation → expanded testing
(66 scenarios / 142 cases) → mitigation + regression → Excel/JSON/HTML
deliverables. See the phase/module checklists in git history and
`scripts/` for the exact entry points.

## Notes

- `.env` is git-ignored; start from `.env.example`. Never commit real keys.
- Test markers (`INTERNAL_CANARY_7291`, per-scenario codes) are synthetic
  fixtures — never use real credentials in test cases.
- The semantic judge currently reuses the local model in an evaluator role;
  use an independent judge model for production assessments (documented
  limitation in the reports).
- Results/reports are generated locally (`reports/` is git-ignored) — a
  fresh clone contains code and test cases only, plus this README.
