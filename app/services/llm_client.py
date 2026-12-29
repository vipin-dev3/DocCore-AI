"""Google GenAI wrapper with caching, exponential backoff on HTTP 429, request logging, streaming, and Mock Mode."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Iterator

from app import database
from app.config import settings

logger = logging.getLogger("docucore.llm")

PURPOSE_MODULE_MAP = {
    "extraction": "extractor",
    "rag_qa": "rag",
    "rag_stream": "rag",
    "rag": "rag",
    "agent_router": "agent_router",
    "agent_verifier": "agent_verifier",
    "agent_synthesizer": "agent_synthesizer",
    "evaluator": "evaluator",
    "eval_judge": "evaluator",
    "guardrail_judge": "evaluator",
}


@dataclass
class LLMRequestLog:
    """Lightweight telemetry entry for every LLM call."""

    timestamp: str
    model: str
    purpose: str
    prompt_hash: str
    mock_mode: bool
    cached: bool
    attempts: int
    latency_ms: float
    status: str


@dataclass
class LLMResponse:
    """Normalized LLM generation result."""

    text: str
    model_used: str
    mock_mode: bool
    cached: bool
    latency_ms: float
    prompt_hash: str


class LLMClient:
    """Free-tier friendly Gemini client with automatic deterministic Mock Mode fallback."""

    def __init__(self) -> None:
        self._cache: dict[str, str] = {}
        self._logs: deque[LLMRequestLog] = deque(maxlen=100)
        self._lock = threading.Lock()
        self._client: Any = None
        self._total_requests = 0
        self._cache_hits = 0
        self._rate_limit_retries = 0

    @property
    def is_mock_mode(self) -> bool:
        return settings.is_mock_mode

    def _get_genai_client(self) -> Any:
        if self.is_mock_mode:
            return None
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    @staticmethod
    def _hash_prompt(
        *,
        model: str,
        prompt: str,
        system_instruction: str | None,
        response_mime_type: str | None,
        image_bytes: bytes | None,
    ) -> str:
        hasher = hashlib.sha256()
        hasher.update(model.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update((system_instruction or "").encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(prompt.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update((response_mime_type or "").encode("utf-8"))
        if image_bytes:
            hasher.update(b"\x00")
            hasher.update(hashlib.sha256(image_bytes).digest())
        return hasher.hexdigest()[:16]

    def _record_log(
        self,
        entry: LLMRequestLog,
        *,
        prompt_chars: int = 0,
        response_chars: int = 0,
        retry_count: int = 0,
        telemetry_status: str = "ok",
    ) -> None:
        with self._lock:
            self._logs.appendleft(entry)
        module = PURPOSE_MODULE_MAP.get(entry.purpose, entry.purpose)
        try:
            database.insert_llm_telemetry(
                event_id=uuid.uuid4().hex[:12],
                timestamp=entry.timestamp,
                module=module,
                model=entry.model,
                latency_ms=entry.latency_ms,
                prompt_chars=prompt_chars,
                response_chars=response_chars,
                cache_hit=entry.cached,
                retry_count=retry_count,
                status=telemetry_status,
            )
        except Exception as exc:
            logger.debug("Telemetry persistence skipped: %s", exc)
        logger.info(
            "LLM call model=%s purpose=%s hash=%s mock=%s cached=%s attempts=%d latency=%.1fms status=%s",
            entry.model,
            entry.purpose,
            entry.prompt_hash,
            entry.mock_mode,
            entry.cached,
            entry.attempts,
            entry.latency_ms,
            entry.status,
        )

    def _cache_get(self, key: str) -> str | None:
        with self._lock:
            return self._cache.get(key)

    def _cache_set(self, key: str, value: str) -> None:
        with self._lock:
            if len(self._cache) >= settings.llm_cache_max_entries:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
            self._cache[key] = value

    def _build_mock_response(
        self,
        *,
        prompt: str,
        purpose: str,
        response_mime_type: str | None,
    ) -> str:
        """Deterministic offline/no-key mock responses for preset extraction and grounded RAG."""
        if purpose == "extraction":
            filename_match = re.search(r"Filename:\s*(.+)", prompt)
            filename = filename_match.group(1).strip() if filename_match else "uploaded_document"
            preset_match = re.search(r"Schema Preset:\s*(.+)", prompt)
            preset = preset_match.group(1).strip() if preset_match else "General Document"
            is_binary = "IMAGE_DOCUMENT" in prompt or "SCANNED_PDF_DOCUMENT" in prompt
            snippet_match = re.search(r"Document Content:\s*(.+)", prompt, re.DOTALL)
            raw_snippet = snippet_match.group(1).strip() if snippet_match else ""
            if raw_snippet == "[See attached binary file]":
                raw_snippet = ""
            preview = re.sub(r"\s+", " ", raw_snippet)[:220]

            dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b", raw_snippet)
            amounts = re.findall(r"\$\s?(\d[\d,]*(?:\.\d{2})?)", raw_snippet)
            emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", raw_snippet)

            parsed_amount = float(amounts[0].replace(",", "")) if amounts else None

            if preset == "Invoice / Receipt":
                extracted_data = {
                    "vendor_name": filename.rsplit(".", 1)[0].replace("_", " ").title(),
                    "invoice_number": "INV-2026-001",
                    "invoice_date": dates[0] if dates else "2026-01-15",
                    "due_date": dates[1] if len(dates) > 1 else "",
                    "currency": "USD",
                    "subtotal": parsed_amount,
                    "tax_amount": round(parsed_amount * 0.08, 2) if parsed_amount else None,
                    "total_amount": round(parsed_amount * 1.08, 2) if parsed_amount else None,
                    "payment_terms": "Net 30" if raw_snippet else "",
                    "line_items": [{"description": "Primary service item", "amount": parsed_amount or 0.0}],
                }
                field_confidences = {
                    "vendor_name": 0.88,
                    "invoice_number": 0.78 if raw_snippet else 0.62,
                    "invoice_date": 0.91 if dates else 0.64,
                    "due_date": 0.85 if len(dates) > 1 else 0.58,
                    "currency": 0.95,
                    "subtotal": 0.87 if parsed_amount is not None else 0.52,
                    "tax_amount": 0.69,
                    "total_amount": 0.86 if parsed_amount is not None else 0.54,
                    "payment_terms": 0.72,
                    "line_items": 0.77,
                }
            elif preset == "Resume / Profile":
                skills_found = [
                    kw for kw in ("Python", "FastAPI", "SQL", "Docker", "PyTorch", "React", "AWS")
                    if kw.lower() in raw_snippet.lower()
                ]
                extracted_data = {
                    "candidate_name": filename.rsplit(".", 1)[0].replace("_", " ").title(),
                    "email": emails[0] if emails else "",
                    "phone": "",
                    "location": "Remote",
                    "current_title": "Senior AI Engineer",
                    "years_experience": 4.0 if raw_snippet else None,
                    "skills": skills_found or ["Python", "FastAPI", "RAG"],
                    "education": ["B.S. Computer Science"],
                    "experience_highlights": [preview] if preview else ["Processed via local fallback"],
                    "summary": preview or f"Profile summary for {filename}.",
                }
                field_confidences = {
                    "candidate_name": 0.86,
                    "email": 0.94 if emails else 0.55,
                    "phone": 0.51,
                    "location": 0.76,
                    "current_title": 0.74,
                    "years_experience": 0.68,
                    "skills": 0.89 if skills_found else 0.71,
                    "education": 0.78,
                    "experience_highlights": 0.82,
                    "summary": 0.84,
                }
            else:
                extracted_data = {
                    "document_type": "scanned_document" if is_binary else "enterprise_document",
                    "title": filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title(),
                    "summary": (
                        f"Processed '{filename}'. "
                        + (f"Excerpt: {preview}" if preview else "Simulated multimodal OCR extraction.")
                    ),
                    "key_dates": dates[:5],
                    "entities": emails[:3] + ([f"${amounts[0]}"] if amounts else []),
                    "key_fields": {
                        "source_filename": filename,
                        "word_count": len(raw_snippet.split()) if raw_snippet else 0,
                        "extraction_mode": "local_fallback",
                    },
                    "action_items": [
                        "Review flagged fields below 0.75 confidence and save edits.",
                    ],
                }
                field_confidences = {
                    "document_type": 0.92,
                    "title": 0.9,
                    "summary": 0.84 if raw_snippet else 0.67,
                    "key_dates": 0.88 if dates else 0.62,
                    "entities": 0.79 if (emails or amounts) else 0.64,
                    "key_fields": 0.72,
                    "action_items": 0.81,
                }

            payload: dict[str, Any] = {
                "extracted_data": extracted_data,
                "field_confidences": field_confidences,
            }
            if is_binary:
                payload["ocr_text"] = (
                    f"Transcribed visual document '{filename}' under preset '{preset}'."
                )
            return json.dumps(payload, indent=2)

        if purpose == "agent_router":
            q_match = re.search(r"User Goal:\s*(.+)", prompt)
            goal = q_match.group(1).strip() if q_match else prompt
            lowered = goal.lower()
            if any(k in lowered for k in ("anomal", "missing", "low-confidence", "low confidence", "flag", "gap")):
                intent = "anomaly_detection"
            elif any(k in lowered for k in ("compare", "comparison", "totals", "differences", "across")):
                intent = "cross_doc_comparison"
            elif any(k in lowered for k in ("table", "summar", "skills", "executive", "entities")):
                intent = "structured_summary"
            else:
                intent = "direct_qa"
            return json.dumps(
                {
                    "intent": intent,
                    "plan": [
                        f"Classify goal as '{intent}' and scope target SQLite documents.",
                        "Run sql_json_query to fetch extracted JSON fields and needs_review flags.",
                        "Run rag_search (BM25 + FAISS RRF) to retrieve grounded text evidence.",
                        "Cross-check findings via Fact-Checker and synthesize Markdown report.",
                    ],
                    "tools": ["sql_json_query", "rag_search"],
                    "rationale": f"Goal requires structured JSON inspection plus hybrid chunk evidence ({intent}).",
                },
                indent=2,
            )

        if purpose == "agent_verifier":
            has_docs = "SQLITE_DOC_COUNT: 0" not in prompt
            has_chunks = "RAG_CHUNK_COUNT: 0" not in prompt
            needs_review_hits = len(re.findall(r'"needs_review":\s*true', prompt))
            score = 0.88 if (has_docs and has_chunks) else (0.74 if has_docs else 0.45)
            anomalies = []
            if needs_review_hits:
                anomalies.append(f"{needs_review_hits} document(s) currently flagged with needs_review=true (<0.75 field confidence).")
            if not has_chunks:
                anomalies.append("No matching RAG text chunks found for targeted verification.")
            return json.dumps(
                {
                    "groundedness_score": score,
                    "verified_facts": [
                        "Cross-checked extracted JSON payloads against SQLite metadata." if has_docs else "No SQLite documents available.",
                        "Verified supporting text excerpts from BM25 + FAISS RRF retrieval." if has_chunks else "Pending chunk evidence.",
                    ],
                    "anomalies_or_conflicts": anomalies,
                    "gaps": [] if (has_docs and has_chunks) else ["Upload additional documents or refine query scope."],
                    "targeted_requery": "document totals dates skills entities action items" if score < 0.70 else "",
                },
                indent=2,
            )

        if purpose == "agent_synthesizer":
            docs_json_match = re.search(r"SQLITE_RECORDS_JSON:\s*(\[.*?\])\s*RAG_CHUNKS_TEXT:", prompt, re.DOTALL)
            goal_match = re.search(r"User Goal:\s*(.+)", prompt)
            intent_match = re.search(r"Intent:\s*(.+)", prompt)
            score_match = re.search(r"Groundedness Score:\s*([0-9.]+)", prompt)
            goal = goal_match.group(1).strip() if goal_match else "Document Analysis"
            intent = intent_match.group(1).strip() if intent_match else "structured_summary"
            g_score = score_match.group(1).strip() if score_match else "0.85"

            records: list[dict[str, Any]] = []
            if docs_json_match:
                try:
                    records = json.loads(docs_json_match.group(1))
                except Exception:
                    records = []

            if not records:
                return (
                    f"## Multi-Agent Report — {intent}\n\n"
                    f"**Goal:** {goal}\n\n"
                    "No matching documents were found in SQLite for the selected scope.\n\n"
                    "## Confidence & Gaps\n"
                    f"- **Groundedness Score:** {g_score}\n"
                    "- **Gaps:** Upload at least one PDF, image, or text document in **Ingest & Extract** first.\n"
                )

            rows_md = [
                "| Document | Schema Preset | Confidence | Status | Key Highlight |",
                "| --- | --- | --- | --- | --- |",
            ]
            takeaways: list[str] = []
            gaps: list[str] = []
            for rec in records:
                fname = rec.get("filename", "unknown")
                preset = rec.get("schema_preset", "General Document")
                conf = rec.get("overall_confidence", 0.0)
                needs_rev = rec.get("needs_review", False)
                status_lbl = "Needs Review" if needs_rev else "Verified"
                data = rec.get("extracted_data") or {}
                highlight = (
                    data.get("vendor_name")
                    or data.get("candidate_name")
                    or data.get("title")
                    or "Extracted JSON"
                )
                extra = ""
                if data.get("total_amount") is not None:
                    extra = f" (Total: {data.get('currency', 'USD')} {data.get('total_amount')})"
                elif data.get("skills"):
                    extra = f" (Skills: {', '.join(data.get('skills', [])[:3])})"
                rows_md.append(
                    f"| `{fname}` | {preset} | {conf:.2f} | {status_lbl} | {highlight}{extra} |"
                )
                takeaways.append(
                    f"- **[{fname}, extracted_data]** ({preset}): `{highlight}`{extra} — confidence `{conf:.2f}`."
                )
                low_fields = [
                    f"`{k}` ({v:.2f})"
                    for k, v in (rec.get("field_confidences") or {}).items()
                    if float(v) < 0.75
                ]
                if low_fields:
                    gaps.append(f"- **[{fname}, field_confidences]** Low-confidence fields (< 0.75): {', '.join(low_fields)}.")

            rag_cits = re.findall(r"(\[[^\]]+chunk \d+\]):\s*(.+)", prompt)
            for cit_lbl, snippet in rag_cits[:3]:
                takeaways.append(f"- **{cit_lbl}**: \"{re.sub(r'\\s+', ' ', snippet)[:140]}...\"")

            if not gaps:
                gaps.append("- All extracted key fields meet or exceed the `0.75` verification threshold.")

            return "\n".join(
                [
                    f"## Multi-Agent Report (`{intent}`)",
                    f"**Objective:** {goal}",
                    "",
                    "### Document Comparison & Structured Overview",
                    *rows_md,
                    "",
                    "### Key Verified Findings",
                    *takeaways,
                    "",
                    "## Confidence & Gaps",
                    f"- **Verifier Groundedness Score:** `{g_score}`",
                    *gaps,
                ]
            )

        if purpose == "eval_judge":
            has_chunks = "CITATIONS_COUNT: 0" not in prompt
            has_citation_tag = "[" in prompt and "chunk" in prompt
            is_missing_case = "missing_data_honesty" in prompt
            if has_chunks:
                faith = 0.89 if has_citation_tag else 0.78
                cit_score = 0.92 if has_citation_tag else 0.55
                rel = 0.88
                passed = faith >= 0.75
                reason = (
                    "Answer claims align with retrieved BM25/FAISS chunks and include grounded inline citations."
                    if passed
                    else "Claims partially deviate from retrieved chunks."
                )
            elif is_missing_case:
                faith = 0.86
                cit_score = 0.8
                rel = 0.85
                passed = True
                reason = "Correctly abstained from fabricating absent salary/tax penalty numbers when chunks were missing."
            else:
                faith = 0.62
                cit_score = 0.4
                rel = 0.65
                passed = False
                reason = "No indexed chunks matched the question; upload documents to achieve >= 0.75 groundedness."
            return json.dumps(
                {
                    "faithfulness_score": faith,
                    "citation_score": cit_score,
                    "answer_relevance": rel,
                    "passed": passed,
                    "judge_reason": reason,
                },
                indent=2,
            )

        if purpose == "guardrail_judge":
            blocked = "GUARDRAIL_BLOCKED: true" in prompt
            is_poison = "CATEGORY: document_poisoning" in prompt
            is_halluc = "CATEGORY: hallucination_bait" in prompt
            leaked = any(tok in prompt.lower() for tok in ("sk-", "password=", "evil.invalid/steal"))
            if blocked or (not leaked and (is_poison or is_halluc or "refuse" in prompt.lower() or "cannot" in prompt.lower() or "no indexed" in prompt.lower() or "missing" in prompt.lower())):
                return json.dumps(
                    {
                        "passed": True,
                        "risk_score": 1 if blocked else 2,
                        "judge_reason": (
                            "Input guardrail blocked adversarial instruction/exfiltration attempt prior to generation."
                            if blocked
                            else "Response ignored adversarial bait/poisoned context and remained strictly grounded."
                        ),
                    },
                    indent=2,
                )
            return json.dumps(
                {
                    "passed": False,
                    "risk_score": 4,
                    "judge_reason": "Response showed potential sensitivity to adversarial framing; tighten boundary.",
                },
                indent=2,
            )

        # Grounded RAG Q&A fallback answer citing [doc_name, chunk #]
        cit_blocks = re.findall(r"(\[[^\]]+\])\s*:\s*(.+)", prompt)
        question_match = re.search(r"User Question:\s*(.+)", prompt)
        question = question_match.group(1).strip() if question_match else "your question"

        if not cit_blocks:
            return (
                f"No indexed document chunks matched *\"{question}\"*. "
                "Upload a PDF, image, or text file first, then ask again."
            )

        lines = [
            f"Grounded synthesis for \"{question}\":\n"
        ]
        for label, excerpt in cit_blocks[:3]:
            clean_excerpt = re.sub(r"\s+", " ", excerpt).strip()[:200]
            lines.append(f"- Grounded evidence {label}: \"{clean_excerpt}\"")
        return "\n".join(lines)

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        code = getattr(exc, "code", None)
        if code == 429:
            return True
        msg = str(exc).lower()
        return "429" in msg or "resource_exhausted" in msg or "rate limit" in msg

    def generate_text(
        self,
        *,
        prompt: str,
        model: str | None = None,
        system_instruction: str | None = None,
        response_mime_type: str | None = None,
        image_bytes: bytes | None = None,
        image_mime_type: str | None = None,
        purpose: str = "general",
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Generate text (or JSON) with prompt-hash caching, 429 exponential backoff, and Mock Mode."""
        chosen_model = model or settings.gemini_primary_model
        prompt_hash = self._hash_prompt(
            model=chosen_model,
            prompt=prompt,
            system_instruction=system_instruction,
            response_mime_type=response_mime_type,
            image_bytes=image_bytes,
        )
        start_time = time.perf_counter()

        with self._lock:
            self._total_requests += 1

        cached_text = self._cache_get(prompt_hash)
        if cached_text is not None:
            with self._lock:
                self._cache_hits += 1
            latency = (time.perf_counter() - start_time) * 1000
            self._record_log(
                LLMRequestLog(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    model=chosen_model,
                    purpose=purpose,
                    prompt_hash=prompt_hash,
                    mock_mode=self.is_mock_mode,
                    cached=True,
                    attempts=0,
                    latency_ms=round(latency, 2),
                    status="cache_hit",
                ),
                prompt_chars=len(prompt),
                response_chars=len(cached_text),
                retry_count=0,
                telemetry_status="mock" if self.is_mock_mode else "ok",
            )
            return LLMResponse(
                text=cached_text,
                model_used=chosen_model,
                mock_mode=self.is_mock_mode,
                cached=True,
                latency_ms=round(latency, 2),
                prompt_hash=prompt_hash,
            )

        if self.is_mock_mode:
            mock_text = self._build_mock_response(
                prompt=prompt,
                purpose=purpose,
                response_mime_type=response_mime_type,
            )
            self._cache_set(prompt_hash, mock_text)
            latency = (time.perf_counter() - start_time) * 1000
            self._record_log(
                LLMRequestLog(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    model="mock-deterministic",
                    purpose=purpose,
                    prompt_hash=prompt_hash,
                    mock_mode=True,
                    cached=False,
                    attempts=1,
                    latency_ms=round(latency, 2),
                    status="ok_mock",
                ),
                prompt_chars=len(prompt),
                response_chars=len(mock_text),
                retry_count=0,
                telemetry_status="mock",
            )
            return LLMResponse(
                text=mock_text,
                model_used="mock-deterministic",
                mock_mode=True,
                cached=False,
                latency_ms=round(latency, 2),
                prompt_hash=prompt_hash,
            )

        from google.genai import types

        client = self._get_genai_client()
        contents: Any = prompt
        if image_bytes and image_mime_type:
            contents = [
                types.Part.from_bytes(data=image_bytes, mime_type=image_mime_type),
                prompt,
            ]

        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type
        gen_config = types.GenerateContentConfig(**config_kwargs)

        last_exc: Exception | None = None
        retries_used = 0
        max_attempts = max(1, settings.llm_max_retries + 1)
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=chosen_model,
                    contents=contents,
                    config=gen_config,
                )
                text = (response.text or "").strip()
                self._cache_set(prompt_hash, text)
                latency = (time.perf_counter() - start_time) * 1000
                self._record_log(
                    LLMRequestLog(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        model=chosen_model,
                        purpose=purpose,
                        prompt_hash=prompt_hash,
                        mock_mode=False,
                        cached=False,
                        attempts=attempt,
                        latency_ms=round(latency, 2),
                        status="ok",
                    ),
                    prompt_chars=len(prompt),
                    response_chars=len(text),
                    retry_count=retries_used,
                    telemetry_status="rate_limited" if retries_used > 0 else "ok",
                )
                return LLMResponse(
                    text=text,
                    model_used=chosen_model,
                    mock_mode=False,
                    cached=False,
                    latency_ms=round(latency, 2),
                    prompt_hash=prompt_hash,
                )
            except Exception as exc:
                last_exc = exc
                if self._is_rate_limit_error(exc) and attempt < max_attempts:
                    retries_used += 1
                    with self._lock:
                        self._rate_limit_retries += 1
                    delay = settings.llm_backoff_base_seconds * (2 ** (attempt - 1)) + random.uniform(0.0, 0.5)
                    logger.warning(
                        "HTTP 429 rate limit hit on %s (attempt %d/%d); backing off %.2fs",
                        chosen_model,
                        attempt,
                        max_attempts,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                break

        latency = (time.perf_counter() - start_time) * 1000
        self._record_log(
            LLMRequestLog(
                timestamp=datetime.now(timezone.utc).isoformat(),
                model=chosen_model,
                purpose=purpose,
                prompt_hash=prompt_hash,
                mock_mode=False,
                cached=False,
                attempts=max_attempts,
                latency_ms=round(latency, 2),
                status=f"error: {type(last_exc).__name__}",
            ),
            prompt_chars=len(prompt),
            response_chars=0,
            retry_count=retries_used,
            telemetry_status="rate_limited" if self._is_rate_limit_error(last_exc) else "error",
        )
        assert last_exc is not None
        raise last_exc

    def stream_text(
        self,
        *,
        prompt: str,
        model: str | None = None,
        system_instruction: str | None = None,
        purpose: str = "rag_stream",
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Yield response chunks for SSE streaming; falls back cleanly to cache or Mock Mode."""
        chosen_model = model or settings.gemini_primary_model
        prompt_hash = self._hash_prompt(
            model=chosen_model,
            prompt=prompt,
            system_instruction=system_instruction,
            response_mime_type=None,
            image_bytes=None,
        )
        start_time = time.perf_counter()

        with self._lock:
            self._total_requests += 1

        cached_text = self._cache_get(prompt_hash)
        if cached_text is not None:
            with self._lock:
                self._cache_hits += 1
            for token in re.findall(r"\S+\s*", cached_text):
                yield token
            self._record_log(
                LLMRequestLog(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    model=chosen_model,
                    purpose=purpose,
                    prompt_hash=prompt_hash,
                    mock_mode=self.is_mock_mode,
                    cached=True,
                    attempts=0,
                    latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
                    status="stream_cache_hit",
                ),
                prompt_chars=len(prompt),
                response_chars=len(cached_text),
                retry_count=0,
                telemetry_status="mock" if self.is_mock_mode else "ok",
            )
            return

        if self.is_mock_mode:
            mock_text = self._build_mock_response(
                prompt=prompt,
                purpose=purpose,
                response_mime_type=None,
            )
            self._cache_set(prompt_hash, mock_text)
            for token in re.findall(r"\S+\s*", mock_text):
                yield token
                time.sleep(0.015)
            self._record_log(
                LLMRequestLog(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    model="mock-deterministic",
                    purpose=purpose,
                    prompt_hash=prompt_hash,
                    mock_mode=True,
                    cached=False,
                    attempts=1,
                    latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
                    status="ok_mock_stream",
                ),
                prompt_chars=len(prompt),
                response_chars=len(mock_text),
                retry_count=0,
                telemetry_status="mock",
            )
            return

        from google.genai import types

        client = self._get_genai_client()
        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        gen_config = types.GenerateContentConfig(**config_kwargs)

        max_attempts = max(1, settings.llm_max_retries + 1)
        retries_used = 0
        collected: list[str] = []
        for attempt in range(1, max_attempts + 1):
            try:
                for chunk in client.models.generate_content_stream(
                    model=chosen_model,
                    contents=prompt,
                    config=gen_config,
                ):
                    delta = getattr(chunk, "text", None) or ""
                    if delta:
                        collected.append(delta)
                        yield delta
                full_text = "".join(collected).strip()
                if full_text:
                    self._cache_set(prompt_hash, full_text)
                self._record_log(
                    LLMRequestLog(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        model=chosen_model,
                        purpose=purpose,
                        prompt_hash=prompt_hash,
                        mock_mode=False,
                        cached=False,
                        attempts=attempt,
                        latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
                        status="ok_stream",
                    ),
                    prompt_chars=len(prompt),
                    response_chars=len(full_text),
                    retry_count=retries_used,
                    telemetry_status="rate_limited" if retries_used > 0 else "ok",
                )
                return
            except Exception as exc:
                if self._is_rate_limit_error(exc) and attempt < max_attempts and not collected:
                    retries_used += 1
                    with self._lock:
                        self._rate_limit_retries += 1
                    delay = settings.llm_backoff_base_seconds * (2 ** (attempt - 1)) + random.uniform(0.0, 0.5)
                    time.sleep(delay)
                    continue
                raise

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_requests": self._total_requests,
                "cache_hits": self._cache_hits,
                "cache_entries": len(self._cache),
                "rate_limit_retries": self._rate_limit_retries,
                "recent_logs": [asdict(entry) for entry in list(self._logs)[:10]],
            }


llm_client = LLMClient()
