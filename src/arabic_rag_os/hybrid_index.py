"""Pure-Python Hybrid Search Engine with Strict RBAC Department Isolation.

Combines:
  1. BM25Okapi lexical scoring over Arabic-normalized, stemmed + surface terms
     (with heading term boost).
  2. Sublinear TF-IDF Cosine Semantic Vectorizer over bilingual word unigrams +
     character 3-4 n-grams (resilient to Arabic broken plurals & typos).
  3. Reciprocal Rank Fusion (RRF) combining both rankings cleanly without scale bias.
  4. Pre-retrieval RBAC Department Access Control (`hr`, `legal`, `finance`,
     `engineering`, `executive`, `public`) so unauthorized chunks NEVER enter
     scoring or leave the index.
"""

from __future__ import annotations

import json
import math
import threading
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .arabic_nlp import (
    ArabicNLPConfig,
    expand_query_terms,
    extract_char_ngrams,
    tokenize_for_index,
)
from .chunker import DocumentChunk, VALID_DEPARTMENTS

ALLOWED_DEPARTMENTS: frozenset[str] = VALID_DEPARTMENTS

# Enterprise RBAC Role -> Permitted Document Departments
DEFAULT_ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "hr": frozenset({"hr", "public"}),
    "legal": frozenset({"legal", "public"}),
    "finance": frozenset({"finance", "public"}),
    "engineering": frozenset({"engineering", "public"}),
    "executive": frozenset({"executive", "hr", "legal", "finance", "engineering", "public"}),
}


class RBACError(PermissionError):
    """Raised when a role is unknown or attempts unauthorized department access."""


@dataclass
class SearchHit:
    """Single hybrid-ranked retrieval result with full score breakdown."""

    chunk: DocumentChunk
    rrf_score: float
    bm25_score: float
    vector_score: float
    bm25_rank: int | None
    vector_rank: int | None
    normalized_confidence: float
    matched_terms: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "chunk_index": self.chunk.chunk_index,
            "citation_tag": self.chunk.citation_tag,
            "title": self.chunk.title,
            "department": self.chunk.department,
            "section_heading": self.chunk.section_heading,
            "page_number": self.chunk.page_number,
            "line_start": self.chunk.line_start,
            "line_end": self.chunk.line_end,
            "language": self.chunk.language,
            "text": self.chunk.text,
            "rrf_score": round(self.rrf_score, 6),
            "bm25_score": round(self.bm25_score, 4),
            "vector_score": round(self.vector_score, 4),
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
            "normalized_confidence": round(self.normalized_confidence, 4),
            "matched_terms": self.matched_terms,
        }


@dataclass
class _IndexedChunkState:
    chunk: DocumentChunk
    bm25_tf: Counter[str]
    bm25_len: int
    vec_tf: Counter[str]
    vec_weights: dict[str, float]
    vec_norm: float


class HybridSearchEngine:
    """Thread-safe pure-Python BM25Okapi + TF-IDF Cosine + RRF + RBAC engine."""

    def __init__(
        self,
        *,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
        role_permissions: dict[str, frozenset[str]] | None = None,
        nlp_config: ArabicNLPConfig | None = None,
    ) -> None:
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.role_permissions: dict[str, frozenset[str]] = dict(
            role_permissions or DEFAULT_ROLE_PERMISSIONS
        )
        self.nlp_config = nlp_config or ArabicNLPConfig()

        self._lock = threading.RLock()
        self._chunks: dict[str, _IndexedChunkState] = {}
        self._bm25_df: Counter[str] = Counter()
        self._vec_df: Counter[str] = Counter()
        self._avg_doc_len: float = 0.0
        self._dirty_vectors: bool = False

    def allowed_departments_for_role(self, role: str) -> frozenset[str]:
        """Resolve allowed departments for a role or raise RBACError."""
        normalized_role = role.strip().lower()
        if normalized_role not in self.role_permissions:
            raise RBACError(
                f"Unauthorized or unknown role '{role}'. "
                f"Valid roles: {sorted(self.role_permissions.keys())}"
            )
        return self.role_permissions[normalized_role]

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Insert or replace chunks in the hybrid index."""
        with self._lock:
            for chunk in chunks:
                if chunk.department not in ALLOWED_DEPARTMENTS:
                    raise ValueError(f"Unsupported chunk department: {chunk.department}")
                if chunk.chunk_id in self._chunks:
                    self._remove_chunk_unlocked(chunk.chunk_id)

                # Boost section heading & title terms lightly for policy-grade precision
                heading_terms = tokenize_for_index(
                    f"{chunk.title} {chunk.section_heading}", self.nlp_config
                )
                body_terms = tokenize_for_index(chunk.text, self.nlp_config)
                bm25_terms = body_terms + heading_terms  # 1x extra heading boost
                bm25_tf = Counter(bm25_terms)

                # Semantic TF-IDF features: word unigrams (2x) + char 3-4 n-grams (1x)
                char_grams = extract_char_ngrams(
                    f"{chunk.section_heading} {chunk.text}", min_n=3, max_n=4
                )
                vec_tf: Counter[str] = Counter()
                for term, cnt in bm25_tf.items():
                    vec_tf[f"w:{term}"] += cnt * 2
                for gram in char_grams:
                    vec_tf[f"c:{gram}"] += 1

                self._chunks[chunk.chunk_id] = _IndexedChunkState(
                    chunk=chunk,
                    bm25_tf=bm25_tf,
                    bm25_len=max(1, len(bm25_terms)),
                    vec_tf=vec_tf,
                    vec_weights={},
                    vec_norm=1.0,
                )
                for term in bm25_tf:
                    self._bm25_df[term] += 1
                for feat in vec_tf:
                    self._vec_df[feat] += 1

            self._dirty_vectors = True
            self._rebuild_stats_unlocked()
            return len(chunks)

    def remove_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to a document ID."""
        with self._lock:
            to_delete = [cid for cid, st in self._chunks.items() if st.chunk.doc_id == doc_id]
            for cid in to_delete:
                self._remove_chunk_unlocked(cid)
            if to_delete:
                self._dirty_vectors = True
                self._rebuild_stats_unlocked()
            return len(to_delete)

    def _remove_chunk_unlocked(self, chunk_id: str) -> None:
        state = self._chunks.pop(chunk_id, None)
        if state is None:
            return
        for term in state.bm25_tf:
            self._bm25_df[term] -= 1
            if self._bm25_df[term] <= 0:
                del self._bm25_df[term]
        for feat in state.vec_tf:
            self._vec_df[feat] -= 1
            if self._vec_df[feat] <= 0:
                del self._vec_df[feat]

    def _rebuild_stats_unlocked(self) -> None:
        n_docs = len(self._chunks)
        if n_docs == 0:
            self._avg_doc_len = 0.0
            self._dirty_vectors = False
            return

        self._avg_doc_len = sum(st.bm25_len for st in self._chunks.values()) / n_docs
        if not self._dirty_vectors:
            return

        # Compute sublinear TF-IDF weights & L2 norms for fast cosine queries
        for state in self._chunks.values():
            weights: dict[str, float] = {}
            sq_sum = 0.0
            for feat, tf in state.vec_tf.items():
                df = self._vec_df.get(feat, 1)
                idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
                w = (1.0 + math.log(tf)) * idf
                weights[feat] = w
                sq_sum += w * w
            state.vec_weights = weights
            state.vec_norm = math.sqrt(sq_sum) if sq_sum > 0 else 1.0
        self._dirty_vectors = False

    def search(
        self,
        query: str,
        *,
        role: str,
        top_k: int = 5,
        department_filter: str | None = None,
        min_score: float = 0.0,
    ) -> list[SearchHit]:
        """Run RBAC-enforced BM25 + TF-IDF Cosine + RRF hybrid search."""
        allowed_depts = self.allowed_departments_for_role(role)
        if department_filter is not None:
            req_dept = department_filter.strip().lower()
            if req_dept not in ALLOWED_DEPARTMENTS:
                raise ValueError(f"Unknown department_filter '{department_filter}'")
            if req_dept not in allowed_depts:
                raise RBACError(
                    f"Role '{role}' is not permitted to access department '{req_dept}'."
                )
            effective_depts = frozenset({req_dept})
        else:
            effective_depts = allowed_depts

        with self._lock:
            if not self._chunks:
                return []
            if self._dirty_vectors:
                self._rebuild_stats_unlocked()

            # STRICT RBAC PRE-FILTER: only permitted chunks enter scoring!
            permitted_states = [
                st for st in self._chunks.values() if st.chunk.department in effective_depts
            ]
            if not permitted_states:
                return []

            n_docs = len(self._chunks)
            raw_q_terms = tokenize_for_index(query, self.nlp_config)
            expanded_q_terms = expand_query_terms(raw_q_terms)
            if not expanded_q_terms:
                return []

            # 1. BM25Okapi scoring
            bm25_scores: dict[str, float] = {}
            matched_terms_map: dict[str, list[str]] = {}
            unique_q_terms = list(dict.fromkeys(expanded_q_terms))
            core_q_set = set(raw_q_terms)

            for st in permitted_states:
                score = 0.0
                matched: list[str] = []
                dl = st.bm25_len
                denom_norm = self.bm25_k1 * (
                    1.0 - self.bm25_b + self.bm25_b * (dl / max(self._avg_doc_len, 1.0))
                )
                for term in unique_q_terms:
                    tf = st.bm25_tf.get(term, 0)
                    if tf <= 0:
                        continue
                    df = self._bm25_df.get(term, 0)
                    # BM25+ style positive IDF floor so small corpora stay discriminative
                    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    # Exact query terms weigh 1.0; expanded synonyms weigh 0.45
                    term_weight = 1.0 if term in core_q_set else 0.45
                    score += term_weight * idf * (tf * (self.bm25_k1 + 1.0)) / (tf + denom_norm)
                    if term in core_q_set:
                        matched.append(term)
                if score > 0.0:
                    bm25_scores[st.chunk.chunk_id] = score
                    matched_terms_map[st.chunk.chunk_id] = matched

            # 2. Sublinear TF-IDF Cosine scoring (word + Arabic char n-grams)
            q_vec_tf: Counter[str] = Counter()
            for term in raw_q_terms:
                q_vec_tf[f"w:{term}"] += 2
            for term in expanded_q_terms:
                if term not in core_q_set:
                    q_vec_tf[f"w:{term}"] += 1
            for gram in extract_char_ngrams(query, min_n=3, max_n=4):
                q_vec_tf[f"c:{gram}"] += 1

            q_weights: dict[str, float] = {}
            q_sq = 0.0
            for feat, tf in q_vec_tf.items():
                df = self._vec_df.get(feat, 0)
                if df <= 0:
                    continue
                idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
                w = (1.0 + math.log(tf)) * idf
                q_weights[feat] = w
                q_sq += w * w
            q_norm = math.sqrt(q_sq) if q_sq > 0 else 1.0

            vector_scores: dict[str, float] = {}
            if q_weights:
                for st in permitted_states:
                    dot = 0.0
                    doc_w = st.vec_weights
                    for feat, qw in q_weights.items():
                        dw = doc_w.get(feat)
                        if dw is not None:
                            dot += qw * dw
                    if dot > 0.0:
                        cos = dot / (q_norm * st.vec_norm)
                        if cos >= 0.06 or (st.chunk.chunk_id in bm25_scores and cos >= 0.025):
                            vector_scores[st.chunk.chunk_id] = cos

            # 3. Reciprocal Rank Fusion (RRF)
            bm25_ranked = sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)
            vec_ranked = sorted(vector_scores.items(), key=lambda x: x[1], reverse=True)

            bm25_ranks = {cid: rank for rank, (cid, _) in enumerate(bm25_ranked, start=1)}
            vec_ranks = {cid: rank for rank, (cid, _) in enumerate(vec_ranked, start=1)}

            candidate_ids = set(bm25_ranks.keys()) | set(vec_ranks.keys())
            if not candidate_ids:
                return []

            max_possible_rrf = (self.bm25_weight / (self.rrf_k + 1.0)) + (
                self.vector_weight / (self.rrf_k + 1.0)
            )
            has_word_query_terms = any(not t.replace(".", "").isdigit() for t in core_q_set)

            hits: list[SearchHit] = []
            for cid in candidate_ids:
                b_rank = bm25_ranks.get(cid)
                v_rank = vec_ranks.get(cid)
                rrf = 0.0
                if b_rank is not None:
                    rrf += self.bm25_weight / (self.rrf_k + b_rank)
                if v_rank is not None:
                    rrf += self.vector_weight / (self.rrf_k + v_rank)

                b_score = bm25_scores.get(cid, 0.0)
                v_score = vector_scores.get(cid, 0.0)
                matched = matched_terms_map.get(cid, [])

                # Absolute calibrated evidence strength (immune to relative inflation on weak hits)
                bm25_abs = 1.0 - math.exp(-b_score / 4.5) if b_score > 0.0 else 0.0
                if has_word_query_terms and matched and all(m.replace(".", "").isdigit() for m in matched):
                    # Discount hits that only matched an incidental bare digit (e.g. '2')
                    bm25_abs *= 0.20
                vec_abs = min(1.0, v_score / 0.35) if v_score > 0.0 else 0.0

                rrf_ratio = rrf / max(max_possible_rrf, 1e-9)
                raw_strength = 0.50 * bm25_abs + 0.50 * vec_abs
                if b_score > 0.0 and v_score > 0.0:
                    confidence = min(
                        0.99,
                        (0.65 * raw_strength + 0.35 * rrf_ratio) * min(1.0, 0.35 + raw_strength),
                    )
                else:
                    # Single-channel evidence must be genuinely strong to cross grounding floor
                    confidence = min(0.85, 0.55 * raw_strength * (0.40 + 0.60 * rrf_ratio))

                if confidence < min_score:
                    continue

                hits.append(
                    SearchHit(
                        chunk=self._chunks[cid].chunk,
                        rrf_score=rrf,
                        bm25_score=b_score,
                        vector_score=v_score,
                        bm25_rank=b_rank,
                        vector_rank=v_rank,
                        normalized_confidence=confidence,
                        matched_terms=matched,
                    )
                )

            hits.sort(
                key=lambda h: (h.rrf_score, h.vector_score, h.bm25_score),
                reverse=True,
            )
            return hits[: max(1, top_k)]

    def list_documents(self, role: str | None = None) -> list[dict[str, Any]]:
        """List indexed documents, optionally scoped by RBAC role."""
        allowed = self.allowed_departments_for_role(role) if role else ALLOWED_DEPARTMENTS
        with self._lock:
            docs: dict[str, dict[str, Any]] = {}
            for st in self._chunks.values():
                c = st.chunk
                if c.department not in allowed:
                    continue
                if c.doc_id not in docs:
                    docs[c.doc_id] = {
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "department": c.department,
                        "source_format": c.source_format,
                        "source_path": c.source_path,
                        "language": c.language,
                        "chunk_count": 0,
                        "sections": [],
                    }
                docs[c.doc_id]["chunk_count"] += 1
                if c.section_heading not in docs[c.doc_id]["sections"]:
                    docs[c.doc_id]["sections"].append(c.section_heading)
            return sorted(docs.values(), key=lambda d: (d["department"], d["doc_id"]))

    def stats(self) -> dict[str, Any]:
        """Return index statistics across departments and vocabulary."""
        with self._lock:
            by_dept: dict[str, int] = {}
            docs_by_dept: dict[str, set[str]] = {}
            for st in self._chunks.values():
                dept = st.chunk.department
                by_dept[dept] = by_dept.get(dept, 0) + 1
                docs_by_dept.setdefault(dept, set()).add(st.chunk.doc_id)
            return {
                "total_chunks": len(self._chunks),
                "total_documents": len({st.chunk.doc_id for st in self._chunks.values()}),
                "bm25_vocabulary_size": len(self._bm25_df),
                "vector_feature_size": len(self._vec_df),
                "avg_chunk_tokens": round(self._avg_doc_len, 2),
                "chunks_by_department": by_dept,
                "documents_by_department": {k: len(v) for k, v in docs_by_dept.items()},
            }

    def save(self, path: Path | str) -> Path:
        """Persist indexed chunks cleanly to disk as UTF-8 JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "version": "1.0",
                "config": {
                    "bm25_k1": self.bm25_k1,
                    "bm25_b": self.bm25_b,
                    "rrf_k": self.rrf_k,
                    "bm25_weight": self.bm25_weight,
                    "vector_weight": self.vector_weight,
                },
                "chunks": [st.chunk.to_dict() for st in self._chunks.values()],
            }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> "HybridSearchEngine":
        """Restore a persisted HybridSearchEngine from JSON."""
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        engine = cls(
            bm25_k1=float(cfg.get("bm25_k1", 1.5)),
            bm25_b=float(cfg.get("bm25_b", 0.75)),
            rrf_k=int(cfg.get("rrf_k", 60)),
            bm25_weight=float(cfg.get("bm25_weight", 1.0)),
            vector_weight=float(cfg.get("vector_weight", 1.0)),
        )
        chunks = [DocumentChunk.from_dict(c) for c in data.get("chunks", [])]
        engine.add_chunks(chunks)
        return engine
