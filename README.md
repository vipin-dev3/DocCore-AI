# DocuCore AI — Enterprise Document Intelligence, Multi-Agent & LLMOps Hub

A locally runnable, zero-cost Gen AI platform built with **FastAPI**, **Google Gemini Free Tier (`google-genai`)**, **SQLite**, a persisted local **Hybrid RAG engine (`rank-bm25` + `faiss-cpu` + `all-MiniLM-L6-v2` merged via Reciprocal Rank Fusion)**, a **4-Stage Multi-Agent Orchestrator**, and a complete **LLMOps Observability, Evaluation & Red-Team Guardrails Dashboard**.

## Full Architecture (Phases 1–3 Complete)

```mermaid
flowchart LR
    UI["Dark-Mode SPA<br/>(Ingest | RAG | Agents | LLMOps)"] --> API["FastAPI App<br/>(app/main.py)"]

    API --> EXT["Phase 1: Multimodal Extractor<br/>(Invoice / Resume / General)"]
    API --> RAG["Phase 1: Hybrid RAG Engine<br/>(BM25 + FAISS + RRF)"]
    API --> AG["Phase 2: Multi-Agent Orchestrator<br/>(Router → Tools → Verifier → Writer)"]
    API --> GR["Phase 3: LLMOps & Guardrails<br/>(Eval Harness + 12-Case Red-Team)"]

    EXT --> LLM["Gemini LLM Client<br/>(Prompt Cache + 429 Backoff + Mock)"]
    RAG --> LLM
    AG --> LLM
    GR --> LLM

    LLM --> DB["SQLite (docucore.db)<br/>documents · extractions · agent_runs<br/>llm_telemetry · eval_runs"]
    AG --> DB
    AG --> RAG
    GR --> DB
    GR --> RAG
```

## Implemented Phases
- **Phase 1 — Core Document Intelligence & Hybrid RAG:**
  - Multimodal extraction (`POST /api/documents/upload`) with schema presets (`Invoice / Receipt`, `Resume / Profile`, `General Document`), per-field confidence (`0.0`–`1.0`), automatic `needs_review` flagging (`< 0.75`), and inline human-in-the-loop verification (`PATCH /api/documents/{doc_id}`).
  - Document Library (`GET /api/documents`, `GET /api/documents/{doc_id}`, `DELETE /api/documents/{doc_id}`).
  - Real-time SSE Hybrid RAG Chat (`POST /api/rag/query`) with inline `[doc_name, chunk #]` citations and collapsible **View Retrieved Sources (Hybrid RRF)** panel.
- **Phase 2 — Autonomous Multi-Agent Orchestrator:**
  - 4-stage pipeline (`app/services/agents.py`): **Router Agent** (`gemini-3.5-flash-lite`) → **Retriever & Data Tool Agent** (`sql_json_query` + `rag_search`) → **Fact-Checker / Verifier Agent** (`gemini-3.5-flash-lite`, with 1 targeted re-query loop if groundedness `< 0.70`) → **Synthesizer / Writer Agent** (`gemini-3.8-flash`).
  - Live SSE streaming (`POST /api/agents/run`) and persisted run history (`GET /api/agents/history`).
- **Phase 3 — LLMOps, Evaluation & Guardrails:**
  - Real-time `llm_telemetry` logging across all modules (`GET /api/llmops/telemetry`) with Total Calls, Cache Hit Rate %, Avg/p95 Latency, 429 Retries, and Module/Model breakdown.
  - Automated RAG Evaluation Harness (`POST /api/llmops/eval/run`) running 8 golden cases (`app/data/eval_cases.json`) + custom UI questions via LLM-as-a-judge (`gemini-3.5-flash-lite`).
  - 12-Case Adversarial Red-Team & Guardrails Suite (`POST /api/llmops/guardrails/run`, `app/data/adversarial_cases.json`) covering `prompt_injection`, `document_poisoning`, `data_exfiltration`, and `hallucination_bait` with a **Production Readiness** gate (`PASS` if >= `80%`).
  - Persisted evaluation & guardrail run history (`GET /api/llmops/history`).

## Portfolio Highlights & Benchmarks
- **Zero-Cost Local Hybrid Retrieval:** `rank-bm25` + `all-MiniLM-L6-v2` + `faiss-cpu` persisted to `data/index/` with RRF (`k=60`) — zero external vector DB fees.
- **Free-Tier RPM Resilience:** Prompt-hash response cache, exponential backoff on HTTP `429`, model-tier routing (`gemini-3.5-flash-lite` for routing/judging, `gemini-3.8-flash` for synthesis), and configurable `AGENT_STEP_DELAY_SECONDS=1.5` / `EVAL_STEP_DELAY_SECONDS=2.0`.
- **Out-of-the-Box Mock Mode:** Runs deterministically across all 3 phases even without `GEMINI_API_KEY`, surfacing a subtle Mock Mode banner in the UI.

## Local Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.
