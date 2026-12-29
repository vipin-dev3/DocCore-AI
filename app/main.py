"""FastAPI application entrypoint, API routes, and static SPA serving for DocuCore AI."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import database
from app.config import ensure_directories, settings
from app.schemas import (
    AgentHistoryResponse,
    AgentRequest,
    Citation,
    DocumentListResponse,
    DocumentPatchRequest,
    DocumentRecord,
    EvalHistoryResponse,
    EvalRunRequest,
    HealthResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    TelemetrySummary,
    UploadResponse,
)
from app.services.agents import agent_orchestrator
from app.services.extractor import (
    compute_review_flags,
    detect_file_type,
    extract_document,
    normalize_schema_preset,
    validate_preset_payload,
)
from app.services.guardrails import guardrails_engine
from app.services.llm_client import llm_client
from app.services.rag_engine import rag_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("docucore.api")

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".txt", ".md", ".markdown"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_directories()
    database.init_db()
    logger.info(
        "DocuCore AI started (%s | mock_mode=%s | primary=%s | fast=%s)",
        settings.phase,
        settings.is_mock_mode,
        settings.gemini_primary_model,
        settings.gemini_fast_model,
    )
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Enterprise Document Intelligence, Multi-Agent & LLMOps Hub",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if settings.static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")


def _build_rag_prompt(query: str, citations: list[Citation]) -> tuple[str, str]:
    system_instruction = (
        "You are DocuCore AI, an enterprise document intelligence assistant. "
        "Answer the user's question accurately using ONLY the provided context chunks. "
        "Cite supporting evidence inline using exact labels like [doc_name, chunk #]. "
        "If the context does not contain enough information, explicitly state what is missing."
    )
    chunk_pairs = rag_engine.get_chunk_texts(citations)
    context_lines: list[str] = []
    for cit, full_text in chunk_pairs:
        context_lines.append(f"{cit.citation_label}: {full_text}")
    context_block = "\n\n".join(context_lines) if context_lines else "[No matching document chunks found]"
    prompt = f"Context Snippets:\n{context_block}\n\nUser Question: {query}"
    return system_instruction, prompt


@app.get("/", include_in_schema=False)
def serve_spa() -> FileResponse:
    index_file = settings.static_dir / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(index_file)


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    rag_stats = rag_engine.stats()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        phase=settings.phase,
        mock_mode=settings.is_mock_mode,
        primary_model=settings.gemini_primary_model,
        fast_model=settings.gemini_fast_model,
        embedding_model=str(rag_stats["embedding_model"]),
        indexed_documents=int(rag_stats["indexed_documents"]),
        indexed_chunks=int(rag_stats["indexed_chunks"]),
        llm_stats=llm_client.stats(),
        hooks={
            "phase_2_agents": agent_orchestrator.status_summary()["status"],
            "phase_3_guardrails": guardrails_engine.status_summary()["status"],
        },
    )


@app.get("/api/documents", response_model=DocumentListResponse)
def list_documents() -> DocumentListResponse:
    docs = database.list_documents()
    return DocumentListResponse(documents=docs, total=len(docs))


@app.get("/api/documents/{doc_id}", response_model=DocumentRecord)
def get_document(doc_id: str) -> DocumentRecord:
    record = database.get_document(doc_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return record


@app.get("/api/documents/{doc_id}/file", include_in_schema=False)
def get_document_file(doc_id: str) -> FileResponse:
    record = database.get_document(doc_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    path = Path(record.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Stored file not found on disk.")
    return FileResponse(path, media_type=record.content_type, filename=record.filename)


@app.post("/api/documents/upload", response_model=UploadResponse)
@app.post("/api/documents/ingest", response_model=UploadResponse, include_in_schema=False)
async def upload_document(
    file: UploadFile = File(...),
    schema_preset: str = Form("General Document"),
) -> UploadResponse:
    """Upload a PDF, image, or text/Markdown file, extract preset JSON, save to SQLite, and index."""
    start = time.perf_counter()
    filename = Path(file.filename or "document.txt").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 20 MB Phase 1 upload limit.")

    preset = normalize_schema_preset(schema_preset)
    doc_id = uuid.uuid4().hex[:12]
    ensure_directories()
    stored_path = settings.uploads_dir / f"{doc_id}_{filename}"
    stored_path.write_bytes(payload)

    content_type = file.content_type or "application/octet-stream"
    file_type = detect_file_type(filename, content_type)
    database.create_document(
        doc_id=doc_id,
        filename=filename,
        content_type=content_type,
        file_type=file_type,
        file_size=len(payload),
        file_path=str(stored_path),
        schema_preset=preset,
        status="pending",
    )

    try:
        raw_text, extraction, model_used = extract_document(
            file_path=stored_path,
            filename=filename,
            content_type=content_type,
            schema_preset=preset,
        )
        chunk_count = 0
        if raw_text.strip():
            chunk_count = rag_engine.index_document(
                document_id=doc_id,
                filename=filename,
                text=raw_text,
            )

        database.save_extraction(
            doc_id=doc_id,
            extraction=extraction,
            model_used=model_used,
        )
        database.update_document_status(
            doc_id,
            status="processed",
            raw_text=raw_text,
            chunk_count=chunk_count,
            needs_review=extraction.needs_review,
        )
    except Exception as exc:
        logger.exception("Upload/extraction failed for %s: %s", filename, exc)
        database.update_document_status(doc_id, status="failed")
        raise HTTPException(status_code=500, detail=f"Document processing failed: {exc}") from exc

    record = database.get_document(doc_id)
    assert record is not None
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return UploadResponse(
        document=record,
        mock_mode=settings.is_mock_mode,
        latency_ms=latency_ms,
    )


@app.patch("/api/documents/{doc_id}", response_model=DocumentRecord)
def patch_document_extraction(doc_id: str, body: DocumentPatchRequest) -> DocumentRecord:
    """Save human-reviewed edits to extracted JSON and clear `needs_review`."""
    existing = database.get_document(doc_id)
    if existing is None or existing.extraction is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' or its extraction not found.")

    preset = existing.extraction.schema_preset
    try:
        validated_data = validate_preset_payload(preset, body.extracted_data)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid JSON for schema '{preset}': {exc}") from exc

    updated_confidences = dict(existing.extraction.field_confidences)
    if body.field_confidences:
        for k, v in body.field_confidences.items():
            updated_confidences[k] = round(max(0.0, min(1.0, float(v))), 2)
    elif body.clear_needs_review:
        for k in updated_confidences:
            if updated_confidences[k] < 0.75:
                updated_confidences[k] = 1.0

    normalized_conf, overall_conf, computed_review = compute_review_flags(
        preset=preset,
        extracted_data=validated_data,
        raw_confidences=updated_confidences,
    )
    final_needs_review = False if body.clear_needs_review else computed_review

    updated_extraction = existing.extraction.model_copy(
        update={
            "extracted_data": validated_data,
            "field_confidences": normalized_conf,
            "overall_confidence": overall_conf,
            "needs_review": final_needs_review,
            "verified_by_human": body.clear_needs_review or not final_needs_review,
            "review_notes": body.review_notes if body.review_notes is not None else existing.extraction.review_notes,
        }
    )

    database.save_extraction(
        doc_id=doc_id,
        extraction=updated_extraction,
        model_used=existing.model_used or "human-reviewed",
    )
    updated_record = database.get_document(doc_id)
    assert updated_record is not None
    return updated_record


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, object]:
    existing = database.get_document(doc_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    removed_chunks = rag_engine.remove_document(doc_id)
    database.delete_document(doc_id)
    upload_path = Path(existing.file_path)
    if upload_path.exists():
        upload_path.unlink(missing_ok=True)
    return {"deleted": True, "document_id": doc_id, "removed_chunks": removed_chunks}


@app.post("/api/rag/query", response_model=None)
def rag_query(request: RAGQueryRequest):
    start = time.perf_counter()

    input_check = guardrails_engine.check_input(request.query)
    if not input_check.passed:
        raise HTTPException(status_code=400, detail=input_check.warnings[0])

    citations = rag_engine.search(
        request.query,
        top_k=request.top_k,
        document_ids=request.document_ids,
    )
    selected_model = settings.gemini_fast_model if request.use_fast_model else settings.gemini_primary_model
    system_instruction, prompt = _build_rag_prompt(request.query, citations)

    if request.stream:
        def event_stream() -> Iterator[str]:
            yield (
                "data: "
                + json.dumps(
                    {
                        "type": "citations",
                        "citations": [c.model_dump() for c in citations],
                        "model_used": "mock-deterministic" if settings.is_mock_mode else selected_model,
                        "mock_mode": settings.is_mock_mode,
                    }
                )
                + "\n\n"
            )
            chunks: list[str] = []
            try:
                for token in llm_client.stream_text(
                    prompt=prompt,
                    model=selected_model,
                    system_instruction=system_instruction,
                    purpose="rag_stream",
                ):
                    chunks.append(token)
                    yield f"data: {json.dumps({'type': 'delta', 'content': token})}\n\n"
                full_answer = "".join(chunks).strip()
                out_report = guardrails_engine.evaluate_output(
                    query=request.query,
                    answer=full_answer,
                    citations=citations,
                )
                yield (
                    "data: "
                    + json.dumps(
                        {
                            "type": "done",
                            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                            "guardrail_report": out_report.to_dict(),
                        }
                    )
                    + "\n\n"
                )
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    llm_resp = llm_client.generate_text(
        prompt=prompt,
        model=selected_model,
        system_instruction=system_instruction,
        purpose="rag_qa",
    )
    out_report = guardrails_engine.evaluate_output(
        query=request.query,
        answer=llm_resp.text,
        citations=citations,
    )
    return RAGQueryResponse(
        query=request.query,
        answer=llm_resp.text,
        citations=citations,
        model_used=llm_resp.model_used,
        mock_mode=llm_resp.mock_mode,
        cached=llm_resp.cached,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
        guardrail_report=out_report.to_dict(),
    )


@app.post("/api/agents/run")
def run_multi_agent_workflow(request: AgentRequest) -> StreamingResponse:
    """Execute the 4-stage Phase 2 Multi-Agent workflow and stream SSE events."""
    input_check = guardrails_engine.check_input(request.query)
    if not input_check.passed:
        raise HTTPException(status_code=400, detail=input_check.warnings[0])

    def event_stream() -> Iterator[str]:
        try:
            for event in agent_orchestrator.stream_workflow(
                query=request.query,
                doc_ids=request.doc_ids,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            logger.exception("Multi-agent workflow error: %s", exc)
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/agents/history", response_model=AgentHistoryResponse)
def get_agent_history(limit: int = 10) -> AgentHistoryResponse:
    """Return the last N persisted Phase 2 multi-agent workflow runs."""
    runs = database.list_agent_runs(limit=max(1, min(limit, 50)))
    return AgentHistoryResponse(runs=runs, total=len(runs))


@app.get("/api/llmops/telemetry", response_model=TelemetrySummary)
def get_llmops_telemetry(limit: int = 25) -> TelemetrySummary:
    """Return aggregated LLM KPIs, per-module breakdown, and recent telemetry events."""
    return database.get_llm_telemetry_summary(limit=max(1, min(limit, 100)))


@app.post("/api/llmops/eval/run")
def run_rag_evaluation_suite(request: EvalRunRequest | None = None) -> StreamingResponse:
    """Run the Phase 3 RAG Evaluation Suite with LLM-as-a-judge and stream SSE progress."""
    custom_questions = request.custom_questions if request else []

    def event_stream() -> Iterator[str]:
        try:
            for event in guardrails_engine.stream_rag_evaluation(custom_questions=custom_questions):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            logger.exception("RAG evaluation suite error: %s", exc)
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/llmops/guardrails/run")
def run_red_team_guardrails() -> StreamingResponse:
    """Run the 12-case adversarial Red-Team & Guardrail Suite and stream SSE progress."""

    def event_stream() -> Iterator[str]:
        try:
            for event in guardrails_engine.stream_red_team_suite():
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            logger.exception("Red-team guardrail suite error: %s", exc)
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/llmops/history", response_model=EvalHistoryResponse)
def get_llmops_history(limit: int = 10) -> EvalHistoryResponse:
    """Return the last N persisted RAG evaluation and red-team guardrail runs."""
    runs = database.list_eval_runs(limit=max(1, min(limit, 50)))
    return EvalHistoryResponse(runs=runs, total=len(runs))


@app.get("/api/hooks/status")
def hooks_status() -> dict[str, object]:
    """Expose Phase 2 Multi-Agent and Phase 3 LLMOps/Guardrail hook readiness."""
    return {
        "phase_2": agent_orchestrator.status_summary(),
        "phase_3": guardrails_engine.status_summary(),
        "llm_observability": llm_client.stats(),
    }


@app.post("/api/hooks/agents/preview")
def preview_agent_hook(goal: str = "Summarize and verify uploaded documents") -> dict[str, object]:
    """Run the Phase 2 Multi-Agent Orchestrator synchronously and return its summary."""
    summary = agent_orchestrator.run_sync_preview(goal=goal)
    return summary.model_dump()
