"""Hybrid RAG Engine: chunking, BM25 lexical search, FAISS dense vector search, and RRF merging."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.config import settings
from app.schemas import Citation

logger = logging.getLogger("docucore.rag")

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_FALLBACK_DIM = 384


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class IndexedChunk:
    """Single document chunk stored in the local hybrid index."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    page_or_section: str
    text: str


class LocalEmbeddingBackend:
    """Loads `all-MiniLM-L6-v2` via sentence-transformers, with deterministic fallback if offline."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None
        self._backend_type: str = "uninitialized"
        self._dim: int = _FALLBACK_DIM
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._backend_type == "hash_projection":
            return
        with self._lock:
            if self._model is not None or self._backend_type == "hash_projection":
                return
            try:
                import socket

                from sentence_transformers import SentenceTransformer

                try:
                    model = SentenceTransformer(self.model_name, local_files_only=True)
                except Exception:
                    # Fast 1.5s connectivity check so offline/sandboxed runs don't hang in HF retries
                    with socket.create_connection(("huggingface.co", 443), timeout=1.5):
                        pass
                    model = SentenceTransformer(self.model_name)

                dim = (
                    model.get_embedding_dimension()
                    if hasattr(model, "get_embedding_dimension")
                    else model.get_sentence_embedding_dimension()
                )
                self._model = model
                self._dim = int(dim or _FALLBACK_DIM)
                self._backend_type = "sentence_transformers"
                logger.info("Loaded SentenceTransformer model '%s' (dim=%d)", self.model_name, self._dim)
            except Exception as exc:
                logger.warning(
                    "Falling back to deterministic local hash projection embeddings (%s): %s",
                    self.model_name,
                    exc,
                )
                self._backend_type = "hash_projection"
                self._dim = _FALLBACK_DIM

    @property
    def dimension(self) -> int:
        self._ensure_loaded()
        return self._dim

    @property
    def backend_label(self) -> str:
        if self._backend_type == "uninitialized":
            return f"{self.model_name} (lazy)"
        if self._backend_type == "sentence_transformers":
            return self.model_name
        return f"{self.model_name} (offline-hash-fallback)"

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, dim)."""
        self._ensure_loaded()
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        if self._model is not None:
            vectors = self._model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            arr = np.asarray(vectors, dtype=np.float32)
            faiss.normalize_L2(arr)
            return arr

        # Deterministic char/word n-gram projection into 384 dims when HF download is unavailable.
        arr = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _tokenize(text)
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self._dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                arr[row_idx, bucket] += sign
            # Add character trigrams for partial fuzzy matching
            lowered = text.lower()
            for i in range(max(0, len(lowered) - 2)):
                trigram = lowered[i : i + 3]
                digest = hashlib.md5(trigram.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self._dim
                arr[row_idx, bucket] += 0.25
        faiss.normalize_L2(arr)
        return arr


class HybridRAGEngine:
    """Persisted local Hybrid Search combining BM25 + FAISS merged with Reciprocal Rank Fusion."""

    def __init__(
        self,
        index_dir: Path | None = None,
        embedding_model: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        rrf_k: int | None = None,
    ) -> None:
        self.index_dir = index_dir or settings.index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_path = self.index_dir / "chunks.json"
        self.faiss_path = self.index_dir / "faiss.index"
        self.meta_path = self.index_dir / "index_meta.json"

        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.rrf_k = rrf_k or settings.rrf_k

        self.embedder = LocalEmbeddingBackend(embedding_model or settings.embedding_model_name)
        self._lock = threading.Lock()

        self.chunks: list[IndexedChunk] = []
        self.bm25: BM25Okapi | None = None
        self.faiss_index: faiss.IndexFlatIP | None = None

        self._load_persisted_index()

    def chunk_text(
        self,
        *,
        document_id: str,
        filename: str,
        text: str,
    ) -> list[IndexedChunk]:
        """Split extracted document text into overlapping chunks preserving page/section hints."""
        cleaned = text.strip()
        if not cleaned:
            return []

        # Respect explicit page/section markers if produced by PDF parser (`[Page N]`)
        segments = re.split(r"(?=\[Page\s+\d+\])", cleaned)
        chunks: list[IndexedChunk] = []
        chunk_counter = 0

        for segment in segments:
            seg = segment.strip()
            if not seg:
                continue
            page_match = re.match(r"^\[(Page\s+\d+)\]\s*", seg)
            page_label = page_match.group(1) if page_match else "Section 1"
            body = seg[page_match.end() :] if page_match else seg
            body = body.strip()
            if not body:
                continue

            start = 0
            length = len(body)
            while start < length:
                end = min(length, start + self.chunk_size)
                if end < length:
                    # Try breaking cleanly on paragraph or sentence boundary
                    split_pos = max(
                        body.rfind("\n\n", start, end),
                        body.rfind(". ", start, end),
                        body.rfind(" ", start, end),
                    )
                    if split_pos > start + self.chunk_size // 2:
                        end = split_pos + 1

                piece = body[start:end].strip()
                if piece:
                    chunks.append(
                        IndexedChunk(
                            chunk_id=f"{document_id}::c{chunk_counter}",
                            document_id=document_id,
                            filename=filename,
                            chunk_index=chunk_counter,
                            page_or_section=page_label if page_match else f"Chunk {chunk_counter + 1}",
                            text=piece,
                        )
                    )
                    chunk_counter += 1

                if end >= length:
                    break
                start = max(end - self.chunk_overlap, start + 1)

        return chunks

    def _rebuild_memory_indices(self, vectors: np.ndarray | None = None) -> None:
        if not self.chunks:
            self.bm25 = None
            self.faiss_index = None
            return

        corpus_tokens = [_tokenize(c.text) or ["empty"] for c in self.chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

        if vectors is None:
            vectors = self.embedder.encode([c.text for c in self.chunks])
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        if len(vectors) > 0:
            index.add(vectors)
        self.faiss_index = index

    def _persist(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with self.chunks_path.open("w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.chunks], f, indent=2)
        with self.meta_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "embedding_backend": self.embedder.backend_label,
                    "chunk_count": len(self.chunks),
                },
                f,
                indent=2,
            )
        if self.faiss_index is not None:
            faiss.write_index(self.faiss_index, str(self.faiss_path))
        elif self.faiss_path.exists():
            self.faiss_path.unlink()

    def _load_persisted_index(self) -> None:
        if not self.chunks_path.exists():
            return
        try:
            raw = json.loads(self.chunks_path.read_text(encoding="utf-8"))
            self.chunks = [IndexedChunk(**item) for item in raw]
            if not self.chunks:
                return
            corpus_tokens = [_tokenize(c.text) or ["empty"] for c in self.chunks]
            self.bm25 = BM25Okapi(corpus_tokens)

            if self.faiss_path.exists():
                loaded_index = faiss.read_index(str(self.faiss_path))
                if loaded_index.ntotal == len(self.chunks):
                    self.faiss_index = loaded_index
                    return
            self._rebuild_memory_indices()
        except Exception as exc:
            logger.warning("Failed loading persisted RAG index, starting fresh: %s", exc)
            self.chunks = []
            self.bm25 = None
            self.faiss_index = None

    def index_document(self, *, document_id: str, filename: str, text: str) -> int:
        """Chunk and index a document into BM25 + FAISS, persisting locally."""
        new_chunks = self.chunk_text(
            document_id=document_id,
            filename=filename,
            text=text,
        )
        with self._lock:
            # Replace any existing chunks for the same document ID cleanly
            self.chunks = [c for c in self.chunks if c.document_id != document_id]
            self.chunks.extend(new_chunks)
            self._rebuild_memory_indices()
            self._persist()
        return len(new_chunks)

    def remove_document(self, document_id: str) -> int:
        """Remove all chunks belonging to a document and persist updated indices."""
        with self._lock:
            before = len(self.chunks)
            self.chunks = [c for c in self.chunks if c.document_id != document_id]
            removed = before - len(self.chunks)
            if removed > 0:
                self._rebuild_memory_indices()
                self._persist()
            return removed

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[Citation]:
        """Run BM25 + FAISS vector retrieval and fuse rankings with RRF."""
        with self._lock:
            if not self.chunks or self.bm25 is None or self.faiss_index is None:
                return []

            allowed_ids = set(document_ids) if document_ids else None
            candidate_indices = [
                idx
                for idx, chunk in enumerate(self.chunks)
                if allowed_ids is None or chunk.document_id in allowed_ids
            ]
            if not candidate_indices:
                return []

            # 1. BM25 lexical ranking
            query_tokens = _tokenize(query)
            bm25_scores = self.bm25.get_scores(query_tokens) if query_tokens else np.zeros(len(self.chunks))
            bm25_ranked = sorted(
                candidate_indices,
                key=lambda i: float(bm25_scores[i]),
                reverse=True,
            )
            bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1)}

            # 2. FAISS dense vector ranking
            query_vec = self.embedder.encode([query])
            if query_vec.shape[1] != self.faiss_index.d:
                # Re-encode index if embedding backend changed between runs
                self._rebuild_memory_indices()
                self._persist()

            assert self.faiss_index is not None
            search_k = len(self.chunks)
            distances, indices = self.faiss_index.search(query_vec, search_k)
            vector_ranked: list[int] = []
            allowed_set = set(candidate_indices)
            for idx in indices[0]:
                if idx >= 0 and idx in allowed_set:
                    vector_ranked.append(int(idx))
            vector_rank_map = {idx: rank for rank, idx in enumerate(vector_ranked, start=1)}

            # 3. Reciprocal Rank Fusion (RRF)
            rrf_scores: dict[int, float] = {}
            for idx in candidate_indices:
                b_rank = bm25_rank_map.get(idx, len(candidate_indices) + 1)
                v_rank = vector_rank_map.get(idx, len(candidate_indices) + 1)
                rrf_scores[idx] = (1.0 / (self.rrf_k + b_rank)) + (1.0 / (self.rrf_k + v_rank))

            top_indices = sorted(
                candidate_indices,
                key=lambda i: rrf_scores[i],
                reverse=True,
            )[:top_k]

            citations: list[Citation] = []
            for pos, idx in enumerate(top_indices, start=1):
                chunk = self.chunks[idx]
                snippet = chunk.text[:360] + ("..." if len(chunk.text) > 360 else "")
                chunk_num = chunk.chunk_index + 1
                citations.append(
                    Citation(
                        index=pos,
                        citation_label=f"[{chunk.filename}, chunk {chunk_num}]",
                        document_id=chunk.document_id,
                        filename=chunk.filename,
                        chunk_id=chunk.chunk_id,
                        chunk_index=chunk_num,
                        page_or_section=chunk.page_or_section,
                        snippet=snippet,
                        rrf_score=round(rrf_scores[idx], 6),
                        bm25_rank=bm25_rank_map.get(idx),
                        vector_rank=vector_rank_map.get(idx),
                    )
                )
            return citations

    def get_chunk_texts(self, citations: list[Citation]) -> list[tuple[Citation, str]]:
        """Retrieve full chunk text corresponding to ranked citations."""
        chunk_map = {c.chunk_id: c.text for c in self.chunks}
        return [(cit, chunk_map.get(cit.chunk_id, cit.snippet)) for cit in citations]

    def stats(self) -> dict[str, Any]:
        doc_ids = {c.document_id for c in self.chunks}
        return {
            "indexed_documents": len(doc_ids),
            "indexed_chunks": len(self.chunks),
            "embedding_model": self.embedder.backend_label,
            "rrf_k": self.rrf_k,
        }


rag_engine = HybridRAGEngine()
