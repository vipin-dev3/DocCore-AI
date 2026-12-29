"""Application configuration loaded from environment variables and defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Centralized configuration for DocuCore AI Phase 1."""

    app_name: str = "DocuCore AI"
    app_version: str = "0.3.0"
    phase: str = "Phase 3 — Enterprise Document Intelligence, Agents & LLMOps"

    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    index_dir: Path = BASE_DIR / "data" / "index"
    static_dir: Path = BASE_DIR / "static"
    db_path: Path = Path(os.getenv("DOCUCORE_DB_PATH", str(BASE_DIR / "docucore.db")))

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_primary_model: str = os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3.8-flash")
    gemini_fast_model: str = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")

    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))

    llm_max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "4"))
    llm_backoff_base_seconds: float = float(os.getenv("LLM_BACKOFF_BASE", "1.5"))
    llm_cache_max_entries: int = int(os.getenv("LLM_CACHE_MAX_ENTRIES", "256"))
    agent_step_delay_seconds: float = float(os.getenv("AGENT_STEP_DELAY_SECONDS", "1.5"))
    eval_step_delay_seconds: float = float(os.getenv("EVAL_STEP_DELAY_SECONDS", "2.0"))

    @property
    def is_mock_mode(self) -> bool:
        """Return True when no live Gemini API key is configured."""
        return not bool(self.gemini_api_key)


settings = Settings()


def ensure_directories() -> None:
    """Ensure local storage and static directories exist."""
    for directory in (
        settings.data_dir,
        settings.uploads_dir,
        settings.index_dir,
        settings.static_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
