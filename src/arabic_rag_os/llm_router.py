"""Pluggable Grounded Answer Synthesizer & Multi-Provider LLM Router.

Supports:
  - `extractive`: Deterministic 100% offline grounded synthesizer with inline `[doc#chunk]` citations
  - `ollama`: Local on-premise Ollama `/api/chat` (e.g., Qwen2.5, Llama3.1, ALLaM, Jais)
  - `openai`: OpenAI / vLLM / LM Studio compatible `/v1/chat/completions`
  - `anthropic`: Anthropic Claude `/v1/messages`

Automatically falls back to `extractive` mode if an external/local LLM endpoint is
unreachable, and verifies citation faithfulness against retrieved chunks.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

from .arabic_nlp import (
    detect_language,
    expand_query_terms,
    normalize_arabic,
    split_sentences,
    tokenize_for_index,
)
from .config import EngineConfig
from .hybrid_index import SearchHit

_CITATION_RE = re.compile(r"\[([a-zA-Z0-9_\-]+#\d+)\]")


@dataclass
class Citation:
    """Verified citation linking an answer claim to a specific document chunk."""

    citation_tag: str
    chunk_id: str
    doc_id: str
    chunk_index: int
    title: str
    department: str
    section_heading: str
    page_number: int
    line_start: int
    line_end: int
    excerpt: str
    rrf_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SynthesisResult:
    """Grounded answer output with citations, confidence, and provider telemetry."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    confidence: float = 0.0
    grounded: bool = False
    provider_used: str = "extractive"
    model_used: str = "deterministic-extractive-v1"
    fallback_used: bool = False
    fallback_reason: str | None = None
    citation_faithfulness: float = 1.0
    language: str = "ar"

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "confidence": round(self.confidence, 4),
            "grounded": self.grounded,
            "provider_used": self.provider_used,
            "model_used": self.model_used,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "citation_faithfulness": round(self.citation_faithfulness, 4),
            "language": self.language,
        }


def _build_system_prompt(query_lang: str) -> str:
    if query_lang == "ar":
        return (
            "أنت مساعد معرفة مؤسسي موثوق يعمل داخل بيئة خاصة (Arabic Enterprise RAG OS). "
            "أجب بدقة باللغة العربية استناداً فقط إلى المقتطفات المرجعية المزوّدة أدناه. "
            "يجب وضع الاستشهاد الدقيق بصيغة [doc_id#chunk_index] بعد كل معلومة أو رقم. "
            "إذا لم تتوفر المعلومة في المقتطفات، صرّح بوضوح أنها غير متوفرة ضمن صلاحيات القسم الحالية ولا تخترع أي معلومات."
        )
    return (
        "You are a private Enterprise Knowledge Assistant (Arabic Enterprise RAG OS). "
        "Answer accurately using ONLY the provided context excerpts. "
        "Attach exact inline citations in the format [doc_id#chunk_index] to every factual claim. "
        "If the context does not contain the answer, explicitly state that no authorized evidence was found "
        "and never fabricate information."
    )


def _format_context_block(hits: list[SearchHit]) -> str:
    blocks: list[str] = []
    for hit in hits:
        c = hit.chunk
        blocks.append(
            f"SOURCE {c.citation_tag} | Title: {c.title} | Dept: {c.department.upper()} | "
            f"Section: {c.section_heading} | Lines: {c.line_start}-{c.line_end}\n{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _hit_to_citation(hit: SearchHit, excerpt: str | None = None) -> Citation:
    c = hit.chunk
    snippet = excerpt or (c.text[:260].strip() + ("..." if len(c.text) > 260 else ""))
    return Citation(
        citation_tag=c.citation_tag,
        chunk_id=c.chunk_id,
        doc_id=c.doc_id,
        chunk_index=c.chunk_index,
        title=c.title,
        department=c.department,
        section_heading=c.section_heading,
        page_number=c.page_number,
        line_start=c.line_start,
        line_end=c.line_end,
        excerpt=snippet,
        rrf_score=round(hit.rrf_score, 6),
    )


def _extract_and_verify_citations(
    answer_text: str, hits: list[SearchHit]
) -> tuple[list[Citation], float]:
    """Verify inline `[doc#chunk]` citations against retrieved hits."""
    hit_by_id = {h.chunk.chunk_id: h for h in hits}
    cited_ids = _CITATION_RE.findall(answer_text)
    if not cited_ids:
        # If an external LLM omitted tags, attach top hit citations and mark lower faithfulness
        return ([_hit_to_citation(h) for h in hits[:2]], 0.5 if hits else 0.0)

    valid_seen: list[str] = []
    invalid_count = 0
    for cid in cited_ids:
        if cid in hit_by_id:
            if cid not in valid_seen:
                valid_seen.append(cid)
        else:
            invalid_count += 1

    faithfulness = len(cited_ids) - invalid_count
    ratio = faithfulness / max(1, len(cited_ids))
    citations = [_hit_to_citation(hit_by_id[cid]) for cid in valid_seen]
    return citations, ratio


class LLMRouter:
    """Grounded multi-provider synthesis router with zero-dependency offline mode."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    def synthesize(
        self,
        query: str,
        hits: list[SearchHit],
        *,
        role: str,
        provider_override: str | None = None,
    ) -> SynthesisResult:
        """Synthesize a grounded, cited answer from RBAC-filtered search hits."""
        query_lang = detect_language(query)
        provider = (provider_override or self.config.llm_provider or "extractive").strip().lower()

        if not hits or hits[0].normalized_confidence < self.config.min_grounding_score:
            return self._build_no_evidence_response(query_lang, role, provider)

        if provider == "extractive":
            return self._synthesize_extractive(query, hits, query_lang)

        try:
            if provider == "ollama":
                return self._synthesize_ollama(query, hits, query_lang)
            if provider == "openai":
                return self._synthesize_openai(query, hits, query_lang)
            if provider == "anthropic":
                return self._synthesize_anthropic(query, hits, query_lang)
            raise ValueError(f"Unsupported LLM provider '{provider}'")
        except Exception as exc:
            # Safe enterprise degradation: fall back to deterministic offline grounded synthesis
            fallback = self._synthesize_extractive(query, hits, query_lang)
            fallback.fallback_used = True
            fallback.fallback_reason = f"{provider} unavailable ({type(exc).__name__}: {exc})"
            return fallback

    def _build_no_evidence_response(
        self, query_lang: str, role: str, provider: str
    ) -> SynthesisResult:
        if query_lang == "ar":
            msg = (
                f"لم يتم العثور على مستندات مطابقة ومصرّح بها للإجابة على هذا السؤال ضمن صلاحيات دور ({role.upper()}). "
                "تأكد من صلاحية القسم (RBAC) أو قم برفع الوثائق ذات الصلة."
            )
        else:
            msg = (
                f"No authorized supporting evidence was found for this query under role ({role.upper()}). "
                "This information may belong to a restricted department under RBAC policy or has not been ingested yet."
            )
        return SynthesisResult(
            answer=msg,
            citations=[],
            confidence=0.0,
            grounded=False,
            provider_used=provider,
            model_used="grounding-guard-v1",
            citation_faithfulness=1.0,
            language=query_lang,
        )

    def _synthesize_extractive(
        self, query: str, hits: list[SearchHit], query_lang: str
    ) -> SynthesisResult:
        """Deterministic offline extractive synthesizer with exact `[doc#chunk]` citations."""
        q_terms = set(tokenize_for_index(query))
        expanded_terms = set(expand_query_terms(list(q_terms)))
        q_norm = normalize_arabic(query).lower()
        q_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", q_norm))

        scored_sentences: list[tuple[float, str, SearchHit]] = []
        seen_norm: set[str] = set()

        for hit_rank, hit in enumerate(hits[:4], start=1):
            sentences = split_sentences(hit.chunk.text)
            if not sentences:
                sentences = [hit.chunk.text.strip()]

            rank_prior = 1.0 / (1.0 + 0.12 * (hit_rank - 1))
            for sent in sentences:
                # Skip bare markdown heading lines when richer body sentences exist
                if sent.startswith("#") and len(sentences) > 1:
                    continue
                clean_sent = re.sub(r"^#+\s*", "", sent).strip()
                norm_sent = normalize_arabic(clean_sent).lower()
                if len(norm_sent) < 12 or norm_sent in seen_norm:
                    continue
                seen_norm.add(norm_sent)

                s_terms = set(tokenize_for_index(clean_sent))
                if not s_terms:
                    continue
                core_overlap = len(q_terms & s_terms)
                exp_overlap = len(expanded_terms & s_terms)
                coverage = core_overlap / max(1, len(q_terms))
                exp_coverage = exp_overlap / max(1, len(expanded_terms))

                # Bonus for numerical/policy facts and exact number alignment with the query
                s_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", norm_sent))
                num_match_bonus = 0.22 if (q_numbers and (q_numbers & s_numbers)) else 0.0
                fact_bonus = 0.10 if s_numbers else 0.0
                # Language alignment bonus so Arabic queries prefer Arabic clauses when bilingual docs exist
                sent_lang = detect_language(clean_sent)
                lang_bonus = 0.0
                if query_lang == "ar" and sent_lang in {"ar", "bilingual"}:
                    lang_bonus = 0.12
                elif query_lang == "en" and sent_lang in {"en", "bilingual"}:
                    lang_bonus = 0.12
                # Direct substring boost
                phrase_bonus = 0.15 if len(q_norm) >= 6 and q_norm[:18] in norm_sent else 0.0

                score = (
                    (
                        0.68 * coverage
                        + 0.18 * exp_coverage
                        + num_match_bonus
                        + fact_bonus
                        + lang_bonus
                        + phrase_bonus
                    )
                    * rank_prior
                    + 0.18 * hit.normalized_confidence
                )
                scored_sentences.append((score, clean_sent, hit))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        selected = scored_sentences[:4]

        if not selected:
            top = hits[0]
            excerpt = top.chunk.text.strip()[:300]
            selected = [(top.normalized_confidence, excerpt, top)]

        # Assemble structured, citation-grounded answer
        lines: list[str] = []
        used_citations: dict[str, Citation] = {}

        if query_lang == "ar":
            lines.append("بناءً على الوثائق المؤسسية المصرّح بها:")
        else:
            lines.append("Based on authorized enterprise documentation:")

        for _, sentence, hit in selected:
            tag = hit.chunk.citation_tag
            lines.append(f"• {sentence} {tag}")
            if hit.chunk.chunk_id not in used_citations:
                used_citations[hit.chunk.chunk_id] = _hit_to_citation(hit, excerpt=sentence)

        answer = "\n".join(lines)
        avg_conf = sum(h.normalized_confidence for _, _, h in selected) / len(selected)
        top_conf = max(hits[0].normalized_confidence, avg_conf)

        return SynthesisResult(
            answer=answer,
            citations=list(used_citations.values()),
            confidence=min(0.99, top_conf),
            grounded=True,
            provider_used="extractive",
            model_used="deterministic-extractive-v1",
            fallback_used=False,
            citation_faithfulness=1.0,
            language=query_lang,
        )

    def _http_post_json(
        self, url: str, payload: dict[str, Any], headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if headers:
            req_headers.update(headers)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.config.llm_timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)

    def _synthesize_ollama(
        self, query: str, hits: list[SearchHit], query_lang: str
    ) -> SynthesisResult:
        url = f"{self.config.ollama_base_url}/api/chat"
        payload = {
            "model": self.config.ollama_model,
            "stream": False,
            "options": {"temperature": self.config.llm_temperature},
            "messages": [
                {"role": "system", "content": _build_system_prompt(query_lang)},
                {
                    "role": "user",
                    "content": f"Context:\n{_format_context_block(hits)}\n\nQuestion:\n{query}",
                },
            ],
        }
        data = self._http_post_json(url, payload)
        text = str(data.get("message", {}).get("content", "")).strip()
        if not text:
            raise RuntimeError("Empty response from Ollama")
        citations, faithfulness = _extract_and_verify_citations(text, hits)
        return SynthesisResult(
            answer=text,
            citations=citations,
            confidence=min(0.99, hits[0].normalized_confidence * (0.7 + 0.3 * faithfulness)),
            grounded=bool(citations),
            provider_used="ollama",
            model_used=self.config.ollama_model,
            citation_faithfulness=faithfulness,
            language=query_lang,
        )

    def _synthesize_openai(
        self, query: str, hits: list[SearchHit], query_lang: str
    ) -> SynthesisResult:
        if not self.config.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        url = f"{self.config.openai_base_url}/chat/completions"
        payload = {
            "model": self.config.openai_model,
            "temperature": self.config.llm_temperature,
            "messages": [
                {"role": "system", "content": _build_system_prompt(query_lang)},
                {
                    "role": "user",
                    "content": f"Context:\n{_format_context_block(hits)}\n\nQuestion:\n{query}",
                },
            ],
        }
        data = self._http_post_json(
            url,
            payload,
            headers={"Authorization": f"Bearer {self.config.openai_api_key}"},
        )
        choices = data.get("choices") or []
        text = str(choices[0]["message"]["content"]).strip() if choices else ""
        if not text:
            raise RuntimeError("Empty response from OpenAI-compatible endpoint")
        citations, faithfulness = _extract_and_verify_citations(text, hits)
        return SynthesisResult(
            answer=text,
            citations=citations,
            confidence=min(0.99, hits[0].normalized_confidence * (0.7 + 0.3 * faithfulness)),
            grounded=bool(citations),
            provider_used="openai",
            model_used=self.config.openai_model,
            citation_faithfulness=faithfulness,
            language=query_lang,
        )

    def _synthesize_anthropic(
        self, query: str, hits: list[SearchHit], query_lang: str
    ) -> SynthesisResult:
        if not self.config.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured")
        url = f"{self.config.anthropic_base_url}/messages"
        payload = {
            "model": self.config.anthropic_model,
            "max_tokens": 1024,
            "temperature": self.config.llm_temperature,
            "system": _build_system_prompt(query_lang),
            "messages": [
                {
                    "role": "user",
                    "content": f"Context:\n{_format_context_block(hits)}\n\nQuestion:\n{query}",
                }
            ],
        }
        data = self._http_post_json(
            url,
            payload,
            headers={
                "x-api-key": self.config.anthropic_api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        if not text:
            raise RuntimeError("Empty response from Anthropic endpoint")
        citations, faithfulness = _extract_and_verify_citations(text, hits)
        return SynthesisResult(
            answer=text,
            citations=citations,
            confidence=min(0.99, hits[0].normalized_confidence * (0.7 + 0.3 * faithfulness)),
            grounded=bool(citations),
            provider_used="anthropic",
            model_used=self.config.anthropic_model,
            citation_faithfulness=faithfulness,
            language=query_lang,
        )
