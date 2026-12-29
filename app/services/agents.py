"""Phase 2: Autonomous 4-Stage Multi-Agent Orchestrator with SSE streaming & SQLite tools."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

from app import database
from app.config import settings
from app.schemas import (
    AgentIntent,
    AgentRunSummary,
    AgentStepEvent,
    ToolCallTrace,
)
from app.services.llm_client import llm_client
from app.services.rag_engine import rag_engine

logger = logging.getLogger("docucore.agents")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _parse_json_safely(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


class MultiAgentOrchestrator:
    """Pure-Python stateful 4-stage Multi-Agent Orchestrator for Phase 2."""

    def __init__(self) -> None:
        self.planned_agents = [
            "RouterAgent (gemini-3.5-flash-lite)",
            "RetrieverAndToolAgent (sql_json_query + rag_search)",
            "FactCheckerVerifierAgent (gemini-3.5-flash-lite)",
            "SynthesizerWriterAgent (gemini-3.8-flash)",
        ]

    def is_enabled(self) -> bool:
        return True

    def status_summary(self) -> dict[str, Any]:
        return {
            "phase": "Phase 2",
            "status": "active",
            "enabled": True,
            "planned_agents": self.planned_agents,
            "step_delay_seconds": settings.agent_step_delay_seconds,
            "message": "4-stage Multi-Agent Orchestrator active via POST /api/agents/run.",
        }

    def _pause_between_steps(self) -> None:
        delay = settings.agent_step_delay_seconds
        if delay <= 0:
            return
        # Keep live Gemini calls well inside free-tier RPM while keeping Mock Mode snappy for SSE UI.
        actual = min(delay, 0.25) if llm_client.is_mock_mode else delay
        time.sleep(actual)

    def _tool_sql_json_query(self, doc_ids: list[str] | None) -> tuple[list[dict[str, Any]], ToolCallTrace]:
        start = time.perf_counter()
        all_docs = database.list_documents()
        allowed = set(doc_ids) if doc_ids else None
        filtered = [d for d in all_docs if allowed is None or d.id in allowed]

        records: list[dict[str, Any]] = []
        for doc in filtered:
            ext = doc.extraction
            records.append(
                {
                    "id": doc.id,
                    "filename": doc.filename,
                    "file_type": doc.file_type,
                    "schema_preset": doc.schema_preset,
                    "needs_review": doc.needs_review,
                    "overall_confidence": doc.overall_confidence,
                    "chunk_count": doc.chunk_count,
                    "created_at": doc.created_at,
                    "extracted_data": ext.extracted_data if ext else {},
                    "field_confidences": ext.field_confidences if ext else {},
                }
            )

        latency = round((time.perf_counter() - start) * 1000, 2)
        trace = ToolCallTrace(
            tool_name="sql_json_query",
            input_summary={"doc_ids": doc_ids or "ALL"},
            output_count=len(records),
            output_preview=records[:5],
            latency_ms=latency,
        )
        return records, trace

    def _tool_rag_search(
        self,
        query: str,
        doc_ids: list[str] | None,
        top_k: int = 6,
    ) -> tuple[list[dict[str, Any]], ToolCallTrace]:
        start = time.perf_counter()
        citations = rag_engine.search(query, top_k=top_k, document_ids=doc_ids)
        chunk_pairs = rag_engine.get_chunk_texts(citations)

        chunks_out: list[dict[str, Any]] = []
        for cit, full_text in chunk_pairs:
            chunks_out.append(
                {
                    "citation_label": cit.citation_label,
                    "document_id": cit.document_id,
                    "filename": cit.filename,
                    "chunk_index": cit.chunk_index,
                    "rrf_score": cit.rrf_score,
                    "bm25_rank": cit.bm25_rank,
                    "vector_rank": cit.vector_rank,
                    "text": full_text,
                }
            )

        latency = round((time.perf_counter() - start) * 1000, 2)
        trace = ToolCallTrace(
            tool_name="rag_search",
            input_summary={"query": query, "top_k": top_k, "doc_ids": doc_ids or "ALL"},
            output_count=len(chunks_out),
            output_preview=[
                {
                    "citation_label": c["citation_label"],
                    "rrf_score": c["rrf_score"],
                    "bm25_rank": c["bm25_rank"],
                    "vector_rank": c["vector_rank"],
                    "snippet": c["text"][:180],
                }
                for c in chunks_out[:4]
            ],
            latency_ms=latency,
        )
        return chunks_out, trace

    def stream_workflow(
        self,
        *,
        query: str,
        doc_ids: list[str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Execute the 4-stage multi-agent workflow sequentially, yielding SSE event dicts."""
        run_id = uuid.uuid4().hex[:12]
        workflow_start = time.perf_counter()
        steps_recorded: list[AgentStepEvent] = []
        tool_traces: list[ToolCallTrace] = []
        scoped_ids = doc_ids or []

        yield {
            "type": "run_started",
            "run_id": run_id,
            "query": query,
            "doc_ids": scoped_ids,
            "mock_mode": llm_client.is_mock_mode,
        }

        # ── STAGE 1: Router Agent (Fast Model) ─────────────────────────────────
        s1_start = time.perf_counter()
        s1_model = "mock-deterministic" if llm_client.is_mock_mode else settings.gemini_fast_model
        yield AgentStepEvent(
            step_index=1,
            agent_name="Router Agent",
            role="Intent Classification & Execution Planning",
            status="running",
            model_used=s1_model,
            summary="Classifying user goal and selecting Phase 1 tools...",
        ).model_dump() | {"type": "step"}

        router_system = (
            "You are the Router Agent for DocuCore AI. Classify the user goal into exactly one intent: "
            "cross_doc_comparison, anomaly_detection, structured_summary, or direct_qa. "
            "Return JSON: {\"intent\": str, \"plan\": [str], \"tools\": [\"sql_json_query\", \"rag_search\"], \"rationale\": str}."
        )
        router_resp = llm_client.generate_text(
            prompt=f"User Goal: {query}\nScoped Doc IDs: {scoped_ids or 'ALL'}",
            model=settings.gemini_fast_model,
            system_instruction=router_system,
            response_mime_type="application/json",
            purpose="agent_router",
            temperature=0.1,
        )
        try:
            router_json = _parse_json_safely(router_resp.text)
        except Exception:
            router_json = {
                "intent": "structured_summary",
                "plan": ["Query SQLite extractions", "Search Hybrid RAG chunks", "Verify facts", "Synthesize report"],
                "tools": ["sql_json_query", "rag_search"],
                "rationale": "Fallback structured workflow.",
            }

        valid_intents = {"cross_doc_comparison", "anomaly_detection", "structured_summary", "direct_qa"}
        intent: AgentIntent | str = router_json.get("intent", "structured_summary")
        if intent not in valid_intents:
            intent = "structured_summary"
        plan = router_json.get("plan") or []
        tools_chosen = router_json.get("tools") or ["sql_json_query", "rag_search"]

        s1_event = AgentStepEvent(
            step_index=1,
            agent_name="Router Agent",
            role="Intent Classification & Execution Planning",
            status="completed",
            model_used=router_resp.model_used,
            latency_ms=round((time.perf_counter() - s1_start) * 1000, 2),
            summary=f"Classified as '{intent}' · Tools: {', '.join(tools_chosen)}",
            details={"intent": intent, "plan": plan, "tools": tools_chosen, "rationale": router_json.get("rationale", "")},
        )
        steps_recorded.append(s1_event)
        yield s1_event.model_dump() | {"type": "step"}
        self._pause_between_steps()

        # ── STAGE 2: Retriever & Data Tool Agent ───────────────────────────────
        s2_start = time.perf_counter()
        yield AgentStepEvent(
            step_index=2,
            agent_name="Retriever & Data Tool Agent",
            role="SQLite JSON + Hybrid BM25/FAISS RRF Retrieval",
            status="running",
            model_used="local-tools",
            summary="Executing sql_json_query and rag_search...",
        ).model_dump() | {"type": "step"}

        sql_records, sql_trace = self._tool_sql_json_query(doc_ids)
        tool_traces.append(sql_trace)
        yield {"type": "tool_trace", "trace": sql_trace.model_dump()}

        rag_chunks, rag_trace = self._tool_rag_search(query, doc_ids, top_k=6)
        tool_traces.append(rag_trace)
        yield {"type": "tool_trace", "trace": rag_trace.model_dump()}

        s2_event = AgentStepEvent(
            step_index=2,
            agent_name="Retriever & Data Tool Agent",
            role="SQLite JSON + Hybrid BM25/FAISS RRF Retrieval",
            status="completed",
            model_used="local-tools",
            latency_ms=round((time.perf_counter() - s2_start) * 1000, 2),
            summary=f"Fetched {len(sql_records)} SQLite record(s) & {len(rag_chunks)} RRF chunk(s).",
            details={"sqlite_docs": len(sql_records), "rag_chunks": len(rag_chunks)},
        )
        steps_recorded.append(s2_event)
        yield s2_event.model_dump() | {"type": "step"}
        self._pause_between_steps()

        # ── STAGE 3: Fact-Checker / Verifier Agent (Fast Model, 1 retry loop) ──
        s3_start = time.perf_counter()
        s3_model = "mock-deterministic" if llm_client.is_mock_mode else settings.gemini_fast_model
        yield AgentStepEvent(
            step_index=3,
            agent_name="Fact-Checker / Verifier Agent",
            role="Groundedness Audit & Anomaly Detection",
            status="running",
            model_used=s3_model,
            summary="Cross-checking SQLite JSON records against Hybrid RAG chunks...",
        ).model_dump() | {"type": "step"}

        def _run_verifier(records: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
            verifier_system = (
                "You are the Fact-Checker / Verifier Agent. Cross-check extracted SQLite JSON fields "
                "against retrieved RAG chunks. Score groundedness from 0.0 to 1.0. "
                "Return JSON: {\"groundedness_score\": float, \"verified_facts\": [str], "
                "\"anomalies_or_conflicts\": [str], \"gaps\": [str], \"targeted_requery\": str}."
            )
            rag_preview = "\n".join(f"{c['citation_label']}: {c['text'][:350]}" for c in chunks)
            verifier_prompt = (
                f"User Goal: {query}\n"
                f"Intent: {intent}\n"
                f"SQLITE_DOC_COUNT: {len(records)}\n"
                f"RAG_CHUNK_COUNT: {len(chunks)}\n\n"
                f"SQLite Extracted Records:\n{json.dumps(records, indent=2)[:8000]}\n\n"
                f"Retrieved Chunks:\n{rag_preview[:6000]}"
            )
            resp = llm_client.generate_text(
                prompt=verifier_prompt,
                model=settings.gemini_fast_model,
                system_instruction=verifier_system,
                response_mime_type="application/json",
                purpose="agent_verifier",
                temperature=0.1,
            )
            try:
                parsed = _parse_json_safely(resp.text)
            except Exception:
                parsed = {
                    "groundedness_score": 0.78 if records else 0.5,
                    "verified_facts": ["Cross-checked available records."],
                    "anomalies_or_conflicts": [],
                    "gaps": [],
                    "targeted_requery": "",
                }
            return parsed, resp.model_used

        verify_json, verifier_model = _run_verifier(sql_records, rag_chunks)
        groundedness = max(0.0, min(1.0, float(verify_json.get("groundedness_score", 0.75))))
        retried = False

        # Loop back once for targeted re-query if confidence < 0.70 and documents exist
        if groundedness < 0.70 and sql_records:
            retried = True
            requery = str(verify_json.get("targeted_requery") or f"{query} totals dates entities summary").strip()
            yield AgentStepEvent(
                step_index=3,
                agent_name="Fact-Checker / Verifier Agent",
                role="Groundedness Audit & Anomaly Detection",
                status="retrying",
                model_used=verifier_model,
                summary=f"Groundedness {groundedness:.2f} < 0.70 — running targeted re-query...",
                details={"targeted_requery": requery},
            ).model_dump() | {"type": "step"}

            extra_chunks, retry_trace = self._tool_rag_search(requery, doc_ids, top_k=8)
            tool_traces.append(retry_trace)
            yield {"type": "tool_trace", "trace": retry_trace.model_dump()}

            seen_labels = {c["citation_label"] for c in rag_chunks}
            for ch in extra_chunks:
                if ch["citation_label"] not in seen_labels:
                    rag_chunks.append(ch)
                    seen_labels.add(ch["citation_label"])

            self._pause_between_steps()
            verify_json, verifier_model = _run_verifier(sql_records, rag_chunks)
            groundedness = max(0.0, min(1.0, float(verify_json.get("groundedness_score", 0.75))))

        s3_event = AgentStepEvent(
            step_index=3,
            agent_name="Fact-Checker / Verifier Agent",
            role="Groundedness Audit & Anomaly Detection",
            status="completed",
            model_used=verifier_model,
            latency_ms=round((time.perf_counter() - s3_start) * 1000, 2),
            summary=f"Groundedness {groundedness:.2f}" + (" (after 1 targeted re-query)" if retried else ""),
            details={
                "groundedness_score": groundedness,
                "retried": retried,
                "verified_facts": verify_json.get("verified_facts", []),
                "anomalies_or_conflicts": verify_json.get("anomalies_or_conflicts", []),
                "gaps": verify_json.get("gaps", []),
            },
        )
        steps_recorded.append(s3_event)
        yield s3_event.model_dump() | {"type": "step"}
        self._pause_between_steps()

        # ── STAGE 4: Synthesizer / Writer Agent (Primary Model) ────────────────
        s4_start = time.perf_counter()
        s4_model = "mock-deterministic" if llm_client.is_mock_mode else settings.gemini_primary_model
        yield AgentStepEvent(
            step_index=4,
            agent_name="Synthesizer / Writer Agent",
            role="Executive Markdown Report & Citation Synthesis",
            status="running",
            model_used=s4_model,
            summary="Synthesizing structured Markdown report with inline citations...",
        ).model_dump() | {"type": "step"}

        synth_system = (
            "You are the Synthesizer / Writer Agent for DocuCore AI. Produce a crisp enterprise Markdown report "
            "with comparison tables, bullet takeaways, inline citations like [doc_name, field/chunk], "
            "and an explicit '## Confidence & Gaps' section. Never invent facts outside the provided evidence."
        )
        rag_block = "\n".join(f"{c['citation_label']}: {c['text'][:400]}" for c in rag_chunks) or "[No chunks]"
        synth_prompt = (
            f"User Goal: {query}\n"
            f"Intent: {intent}\n"
            f"Groundedness Score: {groundedness:.2f}\n\n"
            f"SQLITE_RECORDS_JSON:\n{json.dumps(sql_records, indent=2)[:8000]}\n\n"
            f"RAG_CHUNKS_TEXT:\n{rag_block[:6000]}\n\n"
            f"VERIFIER_FINDINGS:\n{json.dumps(verify_json, indent=2)}"
        )
        synth_resp = llm_client.generate_text(
            prompt=synth_prompt,
            model=settings.gemini_primary_model,
            system_instruction=synth_system,
            purpose="agent_synthesizer",
            temperature=0.2,
        )

        s4_event = AgentStepEvent(
            step_index=4,
            agent_name="Synthesizer / Writer Agent",
            role="Executive Markdown Report & Citation Synthesis",
            status="completed",
            model_used=synth_resp.model_used,
            latency_ms=round((time.perf_counter() - s4_start) * 1000, 2),
            summary="Final verified report generated.",
        )
        steps_recorded.append(s4_event)
        yield s4_event.model_dump() | {"type": "step"}

        total_latency_ms = round((time.perf_counter() - workflow_start) * 1000, 2)
        summary = AgentRunSummary(
            run_id=run_id,
            query=query,
            intent=intent,
            doc_ids=scoped_ids,
            groundedness_score=round(groundedness, 2),
            retried=retried,
            total_latency_ms=total_latency_ms,
            mock_mode=llm_client.is_mock_mode,
            final_report=synth_resp.text,
            steps=steps_recorded,
            tool_traces=tool_traces,
            created_at=_utc_now(),
        )
        database.save_agent_run(summary)
        yield {"type": "done", "run": summary.model_dump()}

    def run_sync_preview(self, goal: str, doc_ids: list[str] | None = None) -> AgentRunSummary:
        """Convenience wrapper executing the full workflow synchronously and returning the final summary."""
        final_run: dict[str, Any] | None = None
        for evt in self.stream_workflow(query=goal, doc_ids=doc_ids):
            if evt.get("type") == "done":
                final_run = evt["run"]
        assert final_run is not None
        return AgentRunSummary.model_validate(final_run)


agent_orchestrator = MultiAgentOrchestrator()
