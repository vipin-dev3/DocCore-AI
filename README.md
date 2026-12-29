# DocuCore AI — Enterprise Document Intelligence, Multi-Agent & LLMOps Hub

**One-line pitch:** Turn PDFs, scanned images, and text files into validated JSON, grounded Hybrid RAG answers, verified multi-agent reports, and red-team-tested telemetry—running locally on Windows at zero infrastructure cost.

**Problem solved:** Enterprise teams deal with unstructured invoices, resumes, and contracts scattered across files without unified schema validation, source-grounded Q&A, cross-document verification, or local evaluation guardrails. DocuCore AI unifies extraction, local hybrid retrieval, multi-agent reasoning, and LLMOps observability in a single FastAPI + SQLite workspace.

---

## Screenshots

> Add real browser captures under `docs/screenshots/` after launching locally (e.g., `ingest.png`, `rag-chat.png`, `agents.png`, `llmops.png`).

| Workspace | Preview |
| --- | --- |
| **Ingest & Extract** | `docs/screenshots/ingest.png` *(pending capture)* |
| **Hybrid RAG Chat** | `docs/screenshots/rag-chat.png` *(pending capture)* |
| **Multi-Agent Orchestrator** | `docs/screenshots/agents.png` *(pending capture)* |
| **LLMOps & Guardrails** | `docs/screenshots/llmops.png` *(pending capture)* |

---

## How It Works

```mermaid
flowchart LR
    UI["Responsive Web UI<br/>(Light-default Apple-style SPA)"] --> API["FastAPI App<br/>(app/main.py)"]

    API --> EXT["1. Multimodal Extractor<br/>(Invoice / Resume / General)"]
    API --> RAG["2. Hybrid RAG Engine<br/>(BM25 + FAISS + RRF)"]
    API --> AG["3. Multi-Agent Orchestrator<br/>(Router → Tools → Verifier → Writer)"]
    API --> GR["4. LLMOps & Guardrails<br/>(Eval Harness + 12-Case Red-Team)"]

    EXT --> LLM["Gemini SDK Client<br/>(Prompt Cache + 429 Backoff)"]
    RAG --> LLM
    AG --> LLM
    GR --> LLM

    LLM --> DB["SQLite (docucore.db)<br/>documents · extractions · agent_runs<br/>llm_telemetry · eval_runs"]
    AG --> DB
    AG --> RAG
    GR --> DB
    GR --> RAG
```

1. **Ingest & Extract (`POST /api/documents/upload`):** Uploads PDFs (`pypdf` + scanned PDF fallback), images (`PNG`/`JPG`/`WEBP`), or text/Markdown, extracts strict Pydantic JSON with per-field confidence (`< 0.75` flags `Needs Review` for inline `PATCH` verification), saves to SQLite, and indexes chunks locally.
2. **Hybrid RAG Chat (`POST /api/rag/query`):** Combines `rank-bm25` lexical scores and `faiss-cpu` dense embeddings via Reciprocal Rank Fusion (`RRF`), streaming grounded answers over SSE with inline `[doc_name, chunk #]` citations and rank inspection.
3. **Multi-Agent Orchestrator (`POST /api/agents/run`):** Streams a 4-stage pipeline (**Router** → **Retriever & Tools** → **Fact-Checker/Verifier** with 1 targeted re-query loop if groundedness `< 0.70` → **Synthesizer**) and saves runs to `agent_runs`.
4. **LLMOps & Guardrails (`GET /api/llmops/telemetry`, `POST /api/llmops/eval/run`, `POST /api/llmops/guardrails/run`):** Tracks per-call latency/tokens/cache hits in `llm_telemetry`, runs an 8-case + custom RAG evaluation judge, and probes 12 adversarial cases across prompt injection, document poisoning, data exfiltration, and hallucination bait.

---

## Run Locally on Windows (PowerShell — Under 60 Seconds)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment template and optionally add your Gemini API key
Copy-Item .env.example .env

# 4. Start the local server
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** in your browser.

### Environment Variables (`.env.example`)
- `GEMINI_API_KEY` — Google AI Studio free-tier key (leave blank for offline deterministic fallback).
- `GEMINI_PRIMARY_MODEL` (`gemini-3.8-flash`) & `GEMINI_FAST_MODEL` (`gemini-3.5-flash-lite`) — model tier routing.
- `EMBEDDING_MODEL_NAME` (`all-MiniLM-L6-v2`), `CHUNK_SIZE` (`600`), `CHUNK_OVERLAP` (`100`), `RRF_K` (`60`) — local RAG settings.
- `LLM_MAX_RETRIES`, `LLM_BACKOFF_BASE`, `LLM_CACHE_MAX_ENTRIES`, `AGENT_STEP_DELAY_SECONDS`, `EVAL_STEP_DELAY_SECONDS` — free-tier RPM and cache controls.
- `DOCUCORE_DB_PATH` (`docucore.db`) — local SQLite database path.

### Run Automated Tests & Linting (Windows)

```powershell
.venv\Scripts\ruff.exe check app tests
.venv\Scripts\pytest.exe -v tests
```

---

## Tech Stack

| Dependency | Why It's Used |
| --- | --- |
| **FastAPI & Uvicorn** | High-speed async Python API with native SSE streaming and static SPA serving. |
| **Pydantic v2** | Strict schema validation for preset extractions, API contracts, and judge outputs. |
| **Google GenAI SDK (`google-genai`)** | Unified Gemini text, structured JSON, streaming, and multimodal image/PDF inference. |
| **SQLite (`sqlite3`)** | Zero-setup local relational persistence for documents, extractions, agent runs, telemetry, and evals. |
| **rank-bm25** | Fast in-memory lexical keyword scoring for exact terms, invoice numbers, and clauses. |
| **sentence-transformers + faiss-cpu** | Local `all-MiniLM-L6-v2` embeddings and persisted dense vector similarity search at \$0 cost. |
| **pypdf & Pillow** | Local PDF page extraction and image handling before multimodal inference. |
| **Tailwind CSS (CDN) + Vanilla JS** | Zero-build, responsive light-first UI with SSE streaming and mobile drawers. |

---

## Folder Structure

```text
DocCore AI/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Windows-only CI (Ruff + Pytest on windows-latest)
├── app/
│   ├── __init__.py
│   ├── config.py                   # Env settings, paths (pathlib), and Windows thread defaults
│   ├── database.py                 # SQLite schema init & CRUD (documents, runs, telemetry, evals)
│   ├── main.py                     # FastAPI routes, SSE streams, and static SPA serving
│   ├── schemas.py                  # Pydantic v2 models across Phases 1–3
│   ├── data/
│   │   ├── eval_cases.json         # 8 golden RAG evaluation cases
│   │   └── adversarial_cases.json  # 12 red-team guardrail test cases
│   └── services/
│       ├── llm_client.py           # Gemini SDK wrapper, prompt cache, 429 backoff & telemetry
│       ├── extractor.py            # Multimodal extraction + confidence/review scoring
│       ├── rag_engine.py           # Chunking, BM25 + FAISS hybrid search, RRF persistence
│       ├── agents.py               # 4-stage Multi-Agent Orchestrator
│       └── guardrails.py           # Input/output guardrails, RAG eval judge, red-team suite
├── data/
│   ├── uploads/                    # Local uploaded files (gitignored except .gitkeep)
│   └── index/                      # Persisted chunks.json & faiss.index (gitignored except .gitkeep)
├── static/
│   └── index.html                  # Mobile-responsive Apple-style SPA (Light default + Dark toggle)
├── tests/
│   └── test_docucore.py            # Automated unit & FastAPI integration tests
├── .env.example                    # Documented environment template (no secrets)
├── .gitignore
├── LICENSE                         # MIT License
├── pyproject.toml                  # Ruff & Pytest configuration
└── requirements.txt
```

## License

Licensed under the [MIT License](LICENSE).
