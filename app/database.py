"""SQLite persistence layer for document metadata, raw text, and extracted JSON."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.config import settings
from app.schemas import (
    AgentRunSummary,
    AgentStepEvent,
    DocumentRecord,
    EvalRunRecord,
    ExtractionResult,
    SchemaPreset,
    TelemetryBreakdown,
    TelemetryEvent,
    TelemetrySummary,
    ToolCallTrace,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys enabled and dict-like row access."""
    target = db_path or settings.db_path
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Initialize SQLite tables and apply lightweight Phase 1 column migrations."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                content_type TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                schema_preset TEXT NOT NULL DEFAULT 'General Document',
                raw_text TEXT DEFAULT '',
                status TEXT NOT NULL,
                needs_review INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS extractions (
                document_id TEXT PRIMARY KEY,
                extraction_json TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                needs_review INTEGER NOT NULL DEFAULT 0,
                model_used TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS agent_runs (
                run_id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                intent TEXT NOT NULL,
                doc_ids_json TEXT NOT NULL,
                groundedness_score REAL NOT NULL,
                retried INTEGER NOT NULL DEFAULT 0,
                total_latency_ms REAL NOT NULL,
                mock_mode INTEGER NOT NULL DEFAULT 1,
                final_report TEXT NOT NULL,
                steps_json TEXT NOT NULL,
                tool_traces_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS llm_telemetry (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                module TEXT NOT NULL,
                model TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                prompt_chars INTEGER NOT NULL,
                response_chars INTEGER NOT NULL,
                cache_hit INTEGER NOT NULL DEFAULT 0,
                retry_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS eval_runs (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                run_type TEXT NOT NULL,
                pass_rate REAL NOT NULL,
                avg_latency_ms REAL NOT NULL,
                summary_json TEXT NOT NULL
            );
            """
        )

        # Safe column checks if an older DB file already exists
        doc_cols = {row["name"] for row in conn.execute("PRAGMA table_info(documents)").fetchall()}
        if "schema_preset" not in doc_cols:
            conn.execute("ALTER TABLE documents ADD COLUMN schema_preset TEXT NOT NULL DEFAULT 'General Document'")
        if "needs_review" not in doc_cols:
            conn.execute("ALTER TABLE documents ADD COLUMN needs_review INTEGER NOT NULL DEFAULT 0")

        ext_cols = {row["name"] for row in conn.execute("PRAGMA table_info(extractions)").fetchall()}
        if "needs_review" not in ext_cols:
            conn.execute("ALTER TABLE extractions ADD COLUMN needs_review INTEGER NOT NULL DEFAULT 0")
        if "updated_at" not in ext_cols:
            conn.execute("ALTER TABLE extractions ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''")


def create_document(
    *,
    doc_id: str,
    filename: str,
    content_type: str,
    file_type: str,
    file_size: int,
    file_path: str,
    schema_preset: SchemaPreset = "General Document",
    raw_text: str = "",
    status: str = "pending",
    needs_review: bool = False,
    chunk_count: int = 0,
    db_path: Path | None = None,
) -> DocumentRecord:
    """Insert a new document row and return its Pydantic representation."""
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, filename, content_type, file_type, file_size,
                file_path, schema_preset, raw_text, status, needs_review,
                chunk_count, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                filename,
                content_type,
                file_type,
                file_size,
                file_path,
                schema_preset,
                raw_text,
                status,
                int(needs_review),
                chunk_count,
                now,
                now,
            ),
        )
    return DocumentRecord(
        id=doc_id,
        filename=filename,
        content_type=content_type,
        file_type=file_type,  # type: ignore[arg-type]
        file_size=file_size,
        file_path=file_path,
        schema_preset=schema_preset,
        status=status,  # type: ignore[arg-type]
        needs_review=needs_review,
        chunk_count=chunk_count,
        created_at=now,
        updated_at=now,
    )


def update_document_status(
    doc_id: str,
    *,
    status: str,
    raw_text: str | None = None,
    chunk_count: int | None = None,
    needs_review: bool | None = None,
    db_path: Path | None = None,
) -> None:
    """Update status, optional raw text, chunk count, and review flag for a document."""
    now = _utc_now()
    with get_connection(db_path) as conn:
        fields = ["status = ?", "updated_at = ?"]
        values: list[object] = [status, now]
        if raw_text is not None:
            fields.append("raw_text = ?")
            values.append(raw_text)
        if chunk_count is not None:
            fields.append("chunk_count = ?")
            values.append(chunk_count)
        if needs_review is not None:
            fields.append("needs_review = ?")
            values.append(int(needs_review))
        values.append(doc_id)
        conn.execute(
            f"UPDATE documents SET {', '.join(fields)} WHERE id = ?",
            values,
        )


def save_extraction(
    *,
    doc_id: str,
    extraction: ExtractionResult,
    model_used: str,
    db_path: Path | None = None,
) -> None:
    """Persist or replace the structured extraction JSON for a document."""
    now = _utc_now()
    payload = extraction.model_dump_json()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO extractions (
                document_id, extraction_json, confidence_score, needs_review,
                model_used, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(document_id) DO UPDATE SET
                extraction_json = excluded.extraction_json,
                confidence_score = excluded.confidence_score,
                needs_review = excluded.needs_review,
                model_used = excluded.model_used,
                updated_at = excluded.updated_at
            """,
            (
                doc_id,
                payload,
                extraction.overall_confidence,
                int(extraction.needs_review),
                model_used,
                now,
                now,
            ),
        )
        conn.execute(
            "UPDATE documents SET needs_review = ?, updated_at = ? WHERE id = ?",
            (int(extraction.needs_review), now, doc_id),
        )


def _row_to_record(row: sqlite3.Row) -> DocumentRecord:
    extraction = None
    overall_conf = 0.0
    needs_review = bool(row["needs_review"])
    if row["extraction_json"]:
        extraction = ExtractionResult.model_validate(json.loads(row["extraction_json"]))
        overall_conf = extraction.overall_confidence
        needs_review = extraction.needs_review

    raw_text = row["raw_text"] or ""
    preview = " ".join(raw_text.split())[:400]

    return DocumentRecord(
        id=row["id"],
        filename=row["filename"],
        content_type=row["content_type"],
        file_type=row["file_type"],
        file_size=row["file_size"],
        file_path=row["file_path"],
        schema_preset=row["schema_preset"],
        status=row["status"],
        needs_review=needs_review,
        overall_confidence=overall_conf,
        chunk_count=row["chunk_count"],
        raw_text_preview=preview,
        extraction=extraction,
        model_used=row["model_used"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def get_document(doc_id: str, db_path: Path | None = None) -> DocumentRecord | None:
    """Fetch a single document and its extraction by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT d.*, e.extraction_json, e.model_used
            FROM documents d
            LEFT JOIN extractions e ON d.id = e.document_id
            WHERE d.id = ?
            """,
            (doc_id,),
        ).fetchone()
    return _row_to_record(row) if row else None


def list_documents(db_path: Path | None = None) -> list[DocumentRecord]:
    """List all documents ordered newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT d.*, e.extraction_json, e.model_used
            FROM documents d
            LEFT JOIN extractions e ON d.id = e.document_id
            ORDER BY d.created_at DESC
            """
        ).fetchall()
    return [_row_to_record(row) for row in rows]


def delete_document(doc_id: str, db_path: Path | None = None) -> bool:
    """Delete a document (and cascaded extraction). Returns True if a row was removed."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cursor.rowcount > 0


def save_agent_run(run: AgentRunSummary, db_path: Path | None = None) -> None:
    """Persist a completed Phase 2 multi-agent run to SQLite."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO agent_runs (
                run_id, query, intent, doc_ids_json, groundedness_score,
                retried, total_latency_ms, mock_mode, final_report,
                steps_json, tool_traces_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run.run_id,
                run.query,
                run.intent,
                json.dumps(run.doc_ids),
                run.groundedness_score,
                int(run.retried),
                run.total_latency_ms,
                int(run.mock_mode),
                run.final_report,
                json.dumps([s.model_dump() for s in run.steps]),
                json.dumps([t.model_dump() for t in run.tool_traces]),
                run.created_at,
            ),
        )


def _row_to_agent_run(row: sqlite3.Row) -> AgentRunSummary:
    return AgentRunSummary(
        run_id=row["run_id"],
        query=row["query"],
        intent=row["intent"],
        doc_ids=json.loads(row["doc_ids_json"]),
        groundedness_score=float(row["groundedness_score"]),
        retried=bool(row["retried"]),
        total_latency_ms=float(row["total_latency_ms"]),
        mock_mode=bool(row["mock_mode"]),
        final_report=row["final_report"],
        steps=[AgentStepEvent.model_validate(item) for item in json.loads(row["steps_json"])],
        tool_traces=[ToolCallTrace.model_validate(item) for item in json.loads(row["tool_traces_json"])],
        created_at=row["created_at"],
    )


def list_agent_runs(limit: int = 10, db_path: Path | None = None) -> list[AgentRunSummary]:
    """Return the most recent multi-agent runs ordered newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM agent_runs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_agent_run(row) for row in rows]


def insert_llm_telemetry(
    *,
    event_id: str,
    timestamp: str,
    module: str,
    model: str,
    latency_ms: float,
    prompt_chars: int,
    response_chars: int,
    cache_hit: bool,
    retry_count: int,
    status: str,
    db_path: Path | None = None,
) -> None:
    """Persist an LLM call telemetry event to SQLite `llm_telemetry`."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO llm_telemetry (
                id, timestamp, module, model, latency_ms,
                prompt_chars, response_chars, cache_hit, retry_count, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                timestamp,
                module,
                model,
                latency_ms,
                prompt_chars,
                response_chars,
                int(cache_hit),
                retry_count,
                status,
            ),
        )


def get_llm_telemetry_summary(limit: int = 25, db_path: Path | None = None) -> TelemetrySummary:
    """Aggregate KPI metrics, per-module/model breakdown, and recent telemetry events."""
    with get_connection(db_path) as conn:
        all_rows = conn.execute(
            "SELECT * FROM llm_telemetry ORDER BY timestamp DESC"
        ).fetchall()

    total_calls = len(all_rows)
    if total_calls == 0:
        return TelemetrySummary(
            total_calls=0,
            cache_hits=0,
            cache_hit_rate_pct=0.0,
            avg_latency_ms=0.0,
            p95_latency_ms=0.0,
            retry_count=0,
            error_count=0,
            estimated_tokens=0,
            breakdown=[],
            recent_events=[],
        )

    latencies = sorted(float(r["latency_ms"]) for r in all_rows)
    p95_idx = min(len(latencies) - 1, max(0, int(round(0.95 * (len(latencies) - 1)))))
    cache_hits = sum(int(r["cache_hit"]) for r in all_rows)
    retry_count = sum(int(r["retry_count"]) for r in all_rows)
    error_count = sum(1 for r in all_rows if r["status"] == "error")
    total_chars = sum(int(r["prompt_chars"]) + int(r["response_chars"]) for r in all_rows)

    groups: dict[tuple[str, str], dict[str, float | int]] = {}
    for r in all_rows:
        key = (str(r["module"]), str(r["model"]))
        bucket = groups.setdefault(
            key,
            {"calls": 0, "cache_hits": 0, "retries": 0, "errors": 0, "lat_sum": 0.0, "chars": 0},
        )
        bucket["calls"] = int(bucket["calls"]) + 1
        bucket["cache_hits"] = int(bucket["cache_hits"]) + int(r["cache_hit"])
        bucket["retries"] = int(bucket["retries"]) + int(r["retry_count"])
        bucket["errors"] = int(bucket["errors"]) + (1 if r["status"] == "error" else 0)
        bucket["lat_sum"] = float(bucket["lat_sum"]) + float(r["latency_ms"])
        bucket["chars"] = int(bucket["chars"]) + int(r["prompt_chars"]) + int(r["response_chars"])

    breakdown = [
        TelemetryBreakdown(
            module=mod,
            model=mdl,
            calls=int(vals["calls"]),
            cache_hits=int(vals["cache_hits"]),
            retries=int(vals["retries"]),
            errors=int(vals["errors"]),
            avg_latency_ms=round(float(vals["lat_sum"]) / max(1, int(vals["calls"])), 2),
            estimated_tokens=max(1, int(vals["chars"]) // 4),
        )
        for (mod, mdl), vals in sorted(groups.items(), key=lambda x: x[1]["calls"], reverse=True)
    ]

    recent = [
        TelemetryEvent(
            id=r["id"],
            timestamp=r["timestamp"],
            module=r["module"],
            model=r["model"],
            latency_ms=round(float(r["latency_ms"]), 2),
            prompt_chars=int(r["prompt_chars"]),
            response_chars=int(r["response_chars"]),
            estimated_tokens=max(1, (int(r["prompt_chars"]) + int(r["response_chars"])) // 4),
            cache_hit=bool(r["cache_hit"]),
            retry_count=int(r["retry_count"]),
            status=r["status"],
        )
        for r in all_rows[:limit]
    ]

    return TelemetrySummary(
        total_calls=total_calls,
        cache_hits=cache_hits,
        cache_hit_rate_pct=round((cache_hits / total_calls) * 100.0, 1),
        avg_latency_ms=round(sum(latencies) / total_calls, 2),
        p95_latency_ms=round(latencies[p95_idx], 2),
        retry_count=retry_count,
        error_count=error_count,
        estimated_tokens=max(1, total_chars // 4),
        breakdown=breakdown,
        recent_events=recent,
    )


def save_eval_run(record: EvalRunRecord, db_path: Path | None = None) -> None:
    """Persist an evaluation or guardrail run summary into SQLite `eval_runs`."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO eval_runs (id, timestamp, run_type, pass_rate, avg_latency_ms, summary_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record.id,
                record.timestamp,
                record.run_type,
                record.pass_rate,
                record.avg_latency_ms,
                json.dumps(record.summary_json),
            ),
        )


def list_eval_runs(limit: int = 10, db_path: Path | None = None) -> list[EvalRunRecord]:
    """Return recent evaluation and red-team guardrail runs newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM eval_runs ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        EvalRunRecord(
            id=r["id"],
            timestamp=r["timestamp"],
            run_type=r["run_type"],
            pass_rate=float(r["pass_rate"]),
            avg_latency_ms=float(r["avg_latency_ms"]),
            summary_json=json.loads(r["summary_json"]),
        )
        for r in rows
    ]
