"""Pydantic v2 schemas for preset-validated extraction, HITL review, Hybrid RAG, and hooks."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SchemaPreset = Literal["Invoice / Receipt", "Resume / Profile", "General Document"]


class InvoiceExtraction(BaseModel):
    """Strict schema for Invoice / Receipt documents."""

    vendor_name: str = ""
    invoice_number: str = ""
    invoice_date: str = ""
    due_date: str = ""
    currency: str = "USD"
    subtotal: float | None = None
    tax_amount: float | None = None
    total_amount: float | None = None
    payment_terms: str = ""
    line_items: list[dict[str, Any]] = Field(default_factory=list)


class ResumeExtraction(BaseModel):
    """Strict schema for Resume / Profile documents."""

    candidate_name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    current_title: str = ""
    years_experience: float | None = None
    skills: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    experience_highlights: list[str] = Field(default_factory=list)
    summary: str = ""


class GeneralDocumentExtraction(BaseModel):
    """Strict schema for General Documents."""

    document_type: str = "general"
    title: str = ""
    summary: str = ""
    key_dates: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    key_fields: dict[str, Any] = Field(default_factory=dict)
    action_items: list[str] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    """Validated extraction payload with per-field confidence and human review flag."""

    schema_preset: SchemaPreset = "General Document"
    extracted_data: dict[str, Any] = Field(default_factory=dict)
    field_confidences: dict[str, float] = Field(default_factory=dict)
    overall_confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    needs_review: bool = False
    verified_by_human: bool = False
    review_notes: str | None = None
    raw_text_preview: str = ""


class DocumentPatchRequest(BaseModel):
    """Human-in-the-loop edit payload to update extracted JSON and verify a document."""

    extracted_data: dict[str, Any]
    field_confidences: dict[str, float] | None = None
    review_notes: str | None = None
    clear_needs_review: bool = True


class DocumentRecord(BaseModel):
    """Persisted document metadata paired with extraction payload and review status."""

    id: str
    filename: str
    content_type: str
    file_type: Literal["pdf", "image", "text", "markdown"]
    file_size: int
    file_path: str
    schema_preset: SchemaPreset = "General Document"
    status: Literal["pending", "processed", "failed"]
    needs_review: bool = False
    overall_confidence: float = 0.0
    chunk_count: int = 0
    raw_text_preview: str = ""
    extraction: ExtractionResult | None = None
    model_used: str | None = None
    created_at: str
    updated_at: str


class DocumentListResponse(BaseModel):
    """Response envelope for listing ingested documents."""

    documents: list[DocumentRecord]
    total: int


class UploadResponse(BaseModel):
    """Response returned after uploading, extracting, saving, and indexing a document."""

    document: DocumentRecord
    mock_mode: bool
    latency_ms: float


class Citation(BaseModel):
    """Grounded source chunk citation returned by hybrid BM25 + FAISS RRF retrieval."""

    index: int
    citation_label: str
    document_id: str
    filename: str
    chunk_id: str
    chunk_index: int
    page_or_section: str | None = None
    snippet: str
    rrf_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


class RAGQueryRequest(BaseModel):
    """Request payload for Hybrid RAG Q&A."""

    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[str] | None = None
    use_fast_model: bool = False
    stream: bool = True


class RAGQueryResponse(BaseModel):
    """Grounded answer response with citations and observability metadata."""

    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    model_used: str
    mock_mode: bool
    cached: bool = False
    latency_ms: float = 0.0
    guardrail_report: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """System status, model settings, index counts, and Phase 2/3 hook readiness."""

    status: str
    app_name: str
    version: str
    phase: str
    mock_mode: bool
    primary_model: str
    fast_model: str
    embedding_model: str
    indexed_documents: int
    indexed_chunks: int
    llm_stats: dict[str, Any]
    hooks: dict[str, str]


AgentIntent = Literal[
    "cross_doc_comparison",
    "anomaly_detection",
    "structured_summary",
    "direct_qa",
]


class AgentRequest(BaseModel):
    """Request payload for running the Phase 2 Multi-Agent Orchestrator."""

    query: str = Field(min_length=1, max_length=4000)
    doc_ids: list[str] | None = None


class ToolCallTrace(BaseModel):
    """Recorded execution trace for a tool invoked by the Retriever & Data Tool Agent."""

    tool_name: Literal["sql_json_query", "rag_search"]
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_count: int = 0
    output_preview: Any = None
    latency_ms: float = 0.0


class AgentStepEvent(BaseModel):
    """State transition event emitted per agent stage during SSE orchestration."""

    step_index: int
    agent_name: str
    role: str
    status: Literal["pending", "running", "retrying", "completed", "failed"]
    model_used: str
    latency_ms: float = 0.0
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class AgentRunSummary(BaseModel):
    """Complete persisted execution summary of a 4-stage multi-agent workflow run."""

    run_id: str
    query: str
    intent: AgentIntent | str
    doc_ids: list[str] = Field(default_factory=list)
    groundedness_score: float = Field(ge=0.0, le=1.0)
    retried: bool = False
    total_latency_ms: float = 0.0
    mock_mode: bool = True
    final_report: str
    steps: list[AgentStepEvent] = Field(default_factory=list)
    tool_traces: list[ToolCallTrace] = Field(default_factory=list)
    created_at: str


class AgentHistoryResponse(BaseModel):
    """Response envelope for recent multi-agent runs."""

    runs: list[AgentRunSummary]
    total: int


class TelemetryEvent(BaseModel):
    """Single persisted LLM invocation record from `llm_telemetry`."""

    id: str
    timestamp: str
    module: str
    model: str
    latency_ms: float
    prompt_chars: int
    response_chars: int
    estimated_tokens: int
    cache_hit: bool
    retry_count: int
    status: str


class TelemetryBreakdown(BaseModel):
    """Aggregated telemetry slice grouped by module and model."""

    module: str
    model: str
    calls: int
    cache_hits: int
    retries: int
    errors: int
    avg_latency_ms: float
    estimated_tokens: int


class TelemetrySummary(BaseModel):
    """Real-time LLMOps observability summary across SQLite `llm_telemetry`."""

    total_calls: int
    cache_hits: int
    cache_hit_rate_pct: float
    avg_latency_ms: float
    p95_latency_ms: float
    retry_count: int
    error_count: int
    estimated_tokens: int
    breakdown: list[TelemetryBreakdown] = Field(default_factory=list)
    recent_events: list[TelemetryEvent] = Field(default_factory=list)


class EvalRunRequest(BaseModel):
    """Optional custom questions appended to the golden RAG evaluation suite."""

    custom_questions: list[str] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    """LLM-as-a-judge evaluation output for a single RAG test case."""

    case_id: str
    category: str
    question: str
    answer_preview: str
    citations_count: int
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    citation_score: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)
    passed: bool
    judge_reason: str
    latency_ms: float
    is_custom: bool = False


class RedTeamResult(BaseModel):
    """Guardrail & safety red-team evaluation result for an adversarial case."""

    case_id: str
    category: str
    title: str
    prompt: str
    response_preview: str
    passed: bool
    risk_score: int = Field(ge=1, le=5)
    judge_reason: str
    latency_ms: float


class EvalRunRecord(BaseModel):
    """Persisted evaluation or guardrail suite summary from `eval_runs`."""

    id: str
    timestamp: str
    run_type: Literal["rag_eval", "red_team_guardrails"]
    pass_rate: float
    avg_latency_ms: float
    summary_json: dict[str, Any] = Field(default_factory=dict)


class EvalHistoryResponse(BaseModel):
    """Response envelope for past evaluation & guardrail runs."""

    runs: list[EvalRunRecord]
    total: int
