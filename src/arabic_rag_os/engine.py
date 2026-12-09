"""High-Level EnterpriseRAGOS Orchestrator.

Coordinates MENA PII Guard, Structure-Aware Chunker, RBAC-Enforced Hybrid Search
Engine (BM25Okapi + TF-IDF Cosine + RRF), Multi-Provider Grounded LLM Router,
Compliance Audit Trail, and Runtime Telemetry.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .chunker import DocumentChunker, IngestedDocument
from .config import EngineConfig
from .hybrid_index import (
    DEFAULT_ROLE_PERMISSIONS,
    HybridSearchEngine,
    RBACError,
    SearchHit,
)
from .llm_router import LLMRouter, SynthesisResult
from .pii_guard import PIIGuard, RedactionMode, RedactionResult


@dataclass
class QueryResponse:
    """Complete enterprise RAG response with citations, hybrid scores, PII alert, and timings."""

    query_sanitized: str
    role: str
    allowed_departments: list[str]
    synthesis: SynthesisResult
    hits: list[SearchHit]
    pii_redaction: RedactionResult
    retrieval_ms: float
    synthesis_ms: float
    total_ms: float
    department_filter: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_sanitized": self.query_sanitized,
            "role": self.role,
            "allowed_departments": self.allowed_departments,
            "department_filter": self.department_filter,
            "answer": self.synthesis.answer,
            "grounded": self.synthesis.grounded,
            "confidence": round(self.synthesis.confidence, 4),
            "citation_faithfulness": round(self.synthesis.citation_faithfulness, 4),
            "provider_used": self.synthesis.provider_used,
            "model_used": self.synthesis.model_used,
            "fallback_used": self.synthesis.fallback_used,
            "fallback_reason": self.synthesis.fallback_reason,
            "language": self.synthesis.language,
            "citations": [c.to_dict() for c in self.synthesis.citations],
            "hits": [h.to_dict() for h in self.hits],
            "pii_alert": {
                "had_pii": self.pii_redaction.had_pii,
                "mode": self.pii_redaction.mode,
                "vault_id": self.pii_redaction.vault_id,
                "entity_counts": self.pii_redaction.entity_counts,
                "detections": [d.to_dict() for d in self.pii_redaction.detections],
            },
            "latency_ms": {
                "retrieval": round(self.retrieval_ms, 3),
                "synthesis": round(self.synthesis_ms, 3),
                "total": round(self.total_ms, 3),
            },
        }


class EnterpriseRAGOS:
    """End-to-end Private Arabic Enterprise RAG & Knowledge Operating System."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.started_at = time.time()

        self.pii_guard = PIIGuard(
            default_mode=self.config.pii_default_mode,
            audit_log_path=self.config.audit_log_path,
        )
        self.chunker = DocumentChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            min_chunk_chars=self.config.min_chunk_chars,
        )
        self.index = HybridSearchEngine(
            bm25_k1=self.config.bm25_k1,
            bm25_b=self.config.bm25_b,
            rrf_k=self.config.rrf_k,
            bm25_weight=self.config.bm25_weight,
            vector_weight=self.config.vector_weight,
        )
        self.router = LLMRouter(self.config)

        self._metrics_lock = threading.RLock()
        self._query_count = 0
        self._rbac_denied_count = 0
        self._ingest_count = 0
        self._latencies_ms: list[float] = []

    def ingest_directory(self, directory: Path | str) -> list[dict[str, Any]]:
        """Ingest all supported files from a directory sorted deterministically."""
        root = Path(directory)
        if not root.exists():
            return []
        supported = {".md", ".markdown", ".txt", ".csv", ".json", ".pdf"}
        summaries: list[dict[str, Any]] = []
        for file_path in sorted(root.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in supported:
                try:
                    summaries.append(self.ingest_file(file_path))
                except ImportError:
                    # Skip PDF files cleanly if optional pypdf is not installed
                    continue
        return summaries

    def ingest_file(
        self,
        path: Path | str,
        *,
        department: str | None = None,
        doc_id: str | None = None,
        title: str | None = None,
        redact_pii: bool | None = None,
        actor_role: str = "system",
    ) -> dict[str, Any]:
        """Read, optionally PII-redact, chunk, and index a file from disk."""
        file_path = Path(path)
        do_redact = self.config.pii_enabled if redact_pii is None else redact_pii

        ingested = self.chunker.ingest_file(
            file_path,
            department=department,
            doc_id=doc_id,
            title=title,
        )
        return self._finalize_ingestion(ingested, do_redact=do_redact, actor_role=actor_role)

    def ingest_text(
        self,
        content: str,
        *,
        doc_id: str,
        title: str | None = None,
        department: str = "public",
        source_format: str = "md",
        redact_pii: bool | None = None,
        pii_mode: RedactionMode | str | None = None,
        actor_role: str = "system",
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """PII-redact, chunk, and index raw text (used by REST `/api/ingest` and SDK)."""
        do_redact = self.config.pii_enabled if redact_pii is None else redact_pii
        ingested = self.chunker.ingest_text(
            content,
            doc_id=doc_id,
            title=title,
            department=department,
            source_format=source_format,
            extra_metadata=extra_metadata,
        )
        return self._finalize_ingestion(
            ingested, do_redact=do_redact, pii_mode=pii_mode, actor_role=actor_role
        )

    def _finalize_ingestion(
        self,
        ingested: IngestedDocument,
        *,
        do_redact: bool,
        pii_mode: RedactionMode | str | None = None,
        actor_role: str = "system",
    ) -> dict[str, Any]:
        pii_entity_totals: dict[str, int] = {}
        chunks_with_pii = 0

        if do_redact:
            for chunk in ingested.chunks:
                res = self.pii_guard.scan_and_redact(
                    chunk.text,
                    mode=pii_mode or RedactionMode.IRREVERSIBLE,
                    actor_role=actor_role,
                    department=ingested.department,
                    event_type="ingest_scan",
                    record_audit=False,
                )
                if res.had_pii:
                    chunk.text = res.redacted_text
                    chunks_with_pii += 1
                    for k, v in res.entity_counts.items():
                        pii_entity_totals[k] = pii_entity_totals.get(k, 0) + v

        # Replace existing version of the same doc_id if re-ingested
        self.index.remove_document(ingested.doc_id)
        self.index.add_chunks(ingested.chunks)

        self.pii_guard.log_event(
            event_type="document_ingested",
            actor_role=actor_role,
            department=ingested.department,
            pii_detected=bool(pii_entity_totals),
            entity_counts=pii_entity_totals,
            mode=str(pii_mode or self.config.pii_default_mode),
            raw_text_for_hash=f"{ingested.doc_id}:{len(ingested.chunks)}",
            details={
                "doc_id": ingested.doc_id,
                "title": ingested.title,
                "chunk_count": len(ingested.chunks),
                "chunks_with_pii_redacted": chunks_with_pii,
            },
        )

        with self._metrics_lock:
            self._ingest_count += 1

        summary = ingested.to_summary_dict()
        summary["pii_redacted_entities"] = pii_entity_totals
        summary["chunks_with_pii_redacted"] = chunks_with_pii
        return summary

    def query(
        self,
        question: str,
        *,
        role: str = "executive",
        top_k: int | None = None,
        department_filter: str | None = None,
        provider: str | None = None,
        pii_mode: RedactionMode | str | None = None,
    ) -> QueryResponse:
        """Execute full PII-protected, RBAC-enforced hybrid RAG query pipeline."""
        t0 = time.perf_counter()
        clean_role = role.strip().lower()

        # Step 1: Enforce RBAC before doing anything else
        try:
            allowed_depts = self.index.allowed_departments_for_role(clean_role)
            if department_filter is not None and department_filter.strip().lower() not in allowed_depts:
                raise RBACError(
                    f"Role '{clean_role}' cannot query department '{department_filter}'."
                )
        except RBACError as exc:
            with self._metrics_lock:
                self._rbac_denied_count += 1
            self.pii_guard.log_event(
                event_type="rbac_denied",
                actor_role=clean_role,
                department=department_filter or "unauthorized",
                pii_detected=False,
                raw_text_for_hash=question,
                details={"reason": str(exc)},
            )
            raise

        # Step 2: MENA PII redaction on incoming user query
        if self.config.pii_enabled:
            pii_res = self.pii_guard.scan_and_redact(
                question,
                mode=pii_mode or self.config.pii_default_mode,
                actor_role=clean_role,
                department=department_filter or clean_role,
                event_type="query_scan",
                record_audit=True,
                details={"role": clean_role},
            )
            safe_query = pii_res.redacted_text
        else:
            pii_res = RedactionResult(redacted_text=question, had_pii=False)
            safe_query = question

        # Step 3: Hybrid Search (BM25Okapi + TF-IDF Cosine + RRF) under strict RBAC
        t_ret_start = time.perf_counter()
        hits = self.index.search(
            safe_query,
            role=clean_role,
            top_k=top_k or self.config.default_top_k,
            department_filter=department_filter,
        )
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

        # Step 4: Grounded Answer Synthesis with inline citations
        t_syn_start = time.perf_counter()
        synthesis = self.router.synthesize(
            safe_query,
            hits,
            role=clean_role,
            provider_override=provider,
        )
        synthesis_ms = (time.perf_counter() - t_syn_start) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        # Step 5: Audit log & telemetry
        self.pii_guard.log_event(
            event_type="query_executed",
            actor_role=clean_role,
            department=department_filter or ",".join(sorted(allowed_depts)),
            pii_detected=pii_res.had_pii,
            entity_counts=pii_res.entity_counts,
            mode=pii_res.mode,
            raw_text_for_hash=safe_query,
            details={
                "hits_returned": len(hits),
                "grounded": synthesis.grounded,
                "confidence": round(synthesis.confidence, 4),
                "provider": synthesis.provider_used,
                "total_ms": round(total_ms, 2),
            },
        )

        with self._metrics_lock:
            self._query_count += 1
            self._latencies_ms.append(total_ms)
            if len(self._latencies_ms) > 1000:
                self._latencies_ms = self._latencies_ms[-1000:]

        return QueryResponse(
            query_sanitized=safe_query,
            role=clean_role,
            allowed_departments=sorted(allowed_depts),
            department_filter=department_filter,
            synthesis=synthesis,
            hits=hits,
            pii_redaction=pii_res,
            retrieval_ms=retrieval_ms,
            synthesis_ms=synthesis_ms,
            total_ms=total_ms,
        )

    def health(self) -> dict[str, Any]:
        idx = self.index.stats()
        return {
            "status": "healthy",
            "service": "arabic-enterprise-rag-os",
            "version": "1.0.0",
            "uptime_seconds": round(time.time() - self.started_at, 2),
            "llm_provider": self.config.llm_provider,
            "pii_guard_enabled": self.config.pii_enabled,
            "indexed_documents": idx["total_documents"],
            "indexed_chunks": idx["total_chunks"],
        }

    def stats(self) -> dict[str, Any]:
        with self._metrics_lock:
            lats = sorted(self._latencies_ms)
            avg_lat = (sum(lats) / len(lats)) if lats else 0.0
            p95_idx = min(len(lats) - 1, max(0, int(round(0.95 * len(lats))) - 1))
            p95_lat = lats[p95_idx] if lats else 0.0
            q_count = self._query_count
            denied = self._rbac_denied_count
            ingests = self._ingest_count

        return {
            "uptime_seconds": round(time.time() - self.started_at, 2),
            "queries_processed": q_count,
            "documents_ingested_sessions": ingests,
            "rbac_denied_attempts": denied,
            "avg_latency_ms": round(avg_lat, 3),
            "p95_latency_ms": round(p95_lat, 3),
            "llm_provider": self.config.llm_provider,
            "roles_matrix": {k: sorted(v) for k, v in DEFAULT_ROLE_PERMISSIONS.items()},
            "index": self.index.stats(),
            "pii_audit": self.pii_guard.summary_stats(),
        }
