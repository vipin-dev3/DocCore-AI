"""Multimodal Document-to-JSON extraction service with preset validation and confidence flags."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Literal, Type

from pydantic import BaseModel
from pypdf import PdfReader

from app.config import settings
from app.schemas import (
    ExtractionResult,
    GeneralDocumentExtraction,
    InvoiceExtraction,
    ResumeExtraction,
    SchemaPreset,
)
from app.services.llm_client import llm_client

logger = logging.getLogger("docucore.extractor")

REVIEW_CONFIDENCE_THRESHOLD = 0.75

IMAGE_MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

PRESET_MODEL_MAP: dict[SchemaPreset, Type[BaseModel]] = {
    "Invoice / Receipt": InvoiceExtraction,
    "Resume / Profile": ResumeExtraction,
    "General Document": GeneralDocumentExtraction,
}


def normalize_schema_preset(value: str | None) -> SchemaPreset:
    """Normalize user-supplied preset strings into a canonical SchemaPreset."""
    if not value:
        return "General Document"
    lowered = value.strip().lower()
    if "invoice" in lowered or "receipt" in lowered:
        return "Invoice / Receipt"
    if "resume" in lowered or "profile" in lowered or "cv" in lowered:
        return "Resume / Profile"
    return "General Document"


def detect_file_type(filename: str, content_type: str = "") -> Literal["pdf", "image", "text", "markdown"]:
    """Classify uploaded file into pdf, image, markdown, or text."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf" or "pdf" in content_type.lower():
        return "pdf"
    if ext in IMAGE_MIME_MAP or content_type.lower().startswith("image/"):
        return "image"
    if ext in {".md", ".markdown"}:
        return "markdown"
    return "text"


def _parse_pdf_text(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"[Page {idx}]\n{extracted}")
    return "\n\n".join(pages)


def _parse_text_file(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8", errors="replace").strip()


def _parse_json_safely(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def validate_preset_payload(preset: SchemaPreset, raw_data: dict[str, Any]) -> dict[str, Any]:
    """Validate extracted fields strictly against the chosen Pydantic schema preset."""
    model_cls = PRESET_MODEL_MAP[preset]
    validated = model_cls.model_validate(raw_data)
    return validated.model_dump()


def compute_review_flags(
    *,
    preset: SchemaPreset,
    extracted_data: dict[str, Any],
    raw_confidences: dict[str, Any] | None,
) -> tuple[dict[str, float], float, bool]:
    """Normalize per-field confidences (0.0-1.0) and compute `needs_review` (< 0.75)."""
    model_cls = PRESET_MODEL_MAP[preset]
    expected_fields = list(model_cls.model_fields.keys())
    raw_confidences = raw_confidences or {}

    normalized: dict[str, float] = {}
    for field_name in expected_fields:
        if field_name in raw_confidences:
            try:
                score = float(raw_confidences[field_name])
            except (TypeError, ValueError):
                score = 0.65
        else:
            val = extracted_data.get(field_name)
            has_value = bool(val) if not isinstance(val, (int, float)) else True
            score = 0.85 if has_value else 0.55
        normalized[field_name] = round(max(0.0, min(1.0, score)), 2)

    overall = round(sum(normalized.values()) / max(1, len(normalized)), 2)
    needs_review = any(score < REVIEW_CONFIDENCE_THRESHOLD for score in normalized.values())
    return normalized, overall, needs_review


def extract_document(
    *,
    file_path: Path,
    filename: str,
    content_type: str = "",
    schema_preset: str | None = None,
) -> tuple[str, ExtractionResult, str]:
    """Parse raw text or run multimodal vision (images / scanned PDFs) and validate JSON.

    Returns `(raw_text_for_rag, ExtractionResult, model_used)`.
    """
    preset = normalize_schema_preset(schema_preset)
    file_type = detect_file_type(filename, content_type)
    raw_text = ""
    binary_bytes: bytes | None = None
    binary_mime: str | None = None
    is_scanned_pdf = False

    if file_type == "pdf":
        raw_text = _parse_pdf_text(file_path)
        if len(raw_text.strip()) < 40:
            # Scanned PDF fallback -> send PDF bytes directly to Gemini multimodal vision
            is_scanned_pdf = True
            binary_bytes = file_path.read_bytes()
            binary_mime = "application/pdf"
    elif file_type in {"text", "markdown"}:
        raw_text = _parse_text_file(file_path)
    elif file_type == "image":
        binary_bytes = file_path.read_bytes()
        ext = file_path.suffix.lower()
        binary_mime = IMAGE_MIME_MAP.get(ext, content_type or "image/png")

    schema_json_hint = json.dumps(PRESET_MODEL_MAP[preset].model_json_schema(), indent=2)

    extraction_system = (
        "You are DocuCore AI's Enterprise Document Extraction engine. "
        f"Extract structured JSON strictly matching the '{preset}' schema. "
        "Never fabricate missing values; assign lower confidence (< 0.75) to uncertain or missing fields. "
        "Return valid JSON with this exact top-level structure:\n"
        '{\n'
        '  "extracted_data": <object matching the target preset schema>,\n'
        '  "field_confidences": {<each key field name>: <float 0.0 to 1.0>},\n'
        '  "ocr_text": <full transcribed text if image or scanned PDF, else empty string>\n'
        '}'
    )

    if file_type == "image" or is_scanned_pdf:
        kind_tag = "IMAGE_DOCUMENT" if file_type == "image" else "SCANNED_PDF_DOCUMENT"
        prompt = (
            f"Filename: {filename}\n"
            f"Schema Preset: {preset}\n"
            f"Kind: {kind_tag}\n"
            f"Target Schema:\n{schema_json_hint}\n\n"
            "Transcribe all visible text into `ocr_text` and populate `extracted_data` + `field_confidences`.\n"
            "Document Content: [See attached binary file]"
        )
    else:
        excerpt = raw_text[:16000] if raw_text else ""
        prompt = (
            f"Filename: {filename}\n"
            f"Schema Preset: {preset}\n"
            f"Kind: {file_type.upper()}_DOCUMENT\n"
            f"Target Schema:\n{schema_json_hint}\n\n"
            f"Document Content:\n{excerpt}"
        )

    llm_resp = llm_client.generate_text(
        prompt=prompt,
        model=settings.gemini_primary_model,
        system_instruction=extraction_system,
        response_mime_type="application/json",
        image_bytes=binary_bytes,
        image_mime_type=binary_mime,
        purpose="extraction",
        temperature=0.1,
    )

    try:
        parsed = _parse_json_safely(llm_resp.text)
    except Exception as exc:
        logger.warning("Failed parsing extraction JSON, applying fallback: %s", exc)
        parsed = {"extracted_data": {}, "field_confidences": {}}

    raw_extracted = parsed.get("extracted_data")
    if not isinstance(raw_extracted, dict):
        # Support flat model outputs gracefully if LLM omitted wrapper
        raw_extracted = {
            k: v
            for k, v in parsed.items()
            if k not in {"field_confidences", "ocr_text"}
        }

    try:
        validated_data = validate_preset_payload(preset, raw_extracted)
    except Exception as exc:
        logger.warning("Preset Pydantic validation coerced defaults for %s: %s", preset, exc)
        validated_data = PRESET_MODEL_MAP[preset]().model_dump()

    if file_type == "image" or is_scanned_pdf:
        ocr_text = str(parsed.get("ocr_text") or "").strip()
        if ocr_text:
            raw_text = ocr_text
        elif not raw_text.strip():
            raw_text = (
                f"Document: {filename} ({preset})\n"
                f"Extracted Data: {json.dumps(validated_data)}"
            )

    field_confidences, overall_conf, needs_review = compute_review_flags(
        preset=preset,
        extracted_data=validated_data,
        raw_confidences=parsed.get("field_confidences"),
    )

    preview = re.sub(r"\s+", " ", raw_text).strip()[:400]
    result = ExtractionResult(
        schema_preset=preset,
        extracted_data=validated_data,
        field_confidences=field_confidences,
        overall_confidence=overall_conf,
        needs_review=needs_review,
        verified_by_human=not needs_review,
        raw_text_preview=preview,
    )
    return raw_text, result, llm_resp.model_used
