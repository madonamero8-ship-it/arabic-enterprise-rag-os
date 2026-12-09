"""CLI Entrypoint for Arabic Enterprise RAG OS (`python -m arabic_rag_os`)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import EngineConfig
from .engine import EnterpriseRAGOS
from .server import run_server


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arabic-rag-os",
        description="Private Arabic Enterprise RAG & Knowledge OS (Egypt & GCC)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start HTTP/REST + SSE API & Web Command Center")
    p_serve.add_argument("--host", default=None, help="Bind host (default: 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default: 8080)")
    p_serve.add_argument("--corpus", type=Path, default=None, help="Sample/enterprise docs directory")

    p_query = sub.add_parser("query", help="Run a one-shot RBAC-enforced bilingual RAG query")
    p_query.add_argument("question", help="Arabic or English enterprise question")
    p_query.add_argument("--role", default="executive", help="RBAC role (hr|finance|legal|engineering|executive)")
    p_query.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    p_query.add_argument("--provider", default=None, help="Override LLM provider")
    p_query.add_argument("--corpus", type=Path, default=None, help="Documents directory")
    p_query.add_argument("--json", action="store_true", help="Output full JSON response")

    p_redact = sub.add_parser("redact", help="Scan & redact MENA PII from input text")
    p_redact.add_argument("text", help="Text to scan for EG/SA National ID, IBAN, phone, API keys, emails")
    p_redact.add_argument("--mode", choices=["irreversible", "reversible"], default="irreversible")

    p_bench = sub.add_parser("benchmark", help="Run retrieval precision, latency, and RBAC benchmark")
    p_bench.add_argument("--corpus", type=Path, default=None, help="Documents directory")
    return parser


def _run_benchmark(corpus_dir: Path | None) -> int:
    cfg = EngineConfig.from_env()
    if corpus_dir is not None:
        cfg.corpus_dir = corpus_dir
    engine = EnterpriseRAGOS(cfg)
    t_ing = time.perf_counter()
    docs = engine.ingest_directory(cfg.corpus_dir)
    ingest_ms = (time.perf_counter() - t_ing) * 1000.0

    cases = [
        ("كم عدد أيام الإجازة السنوية للموظف بعد عشر سنوات خدمة؟", "hr", "hr-egypt-labor-law"),
        ("ما هي متطلبات المرحلة الثانية من الفوترة الإلكترونية ZATCA ورمز QR؟", "finance", "finance-gcc-zatca"),
        ("ما هي نسبة العيوب المسموح بها في فحص جودة خطوط الإنتاج AQL؟", "engineering", "eng-manufacturing-sop"),
        ("ما هي قواعد سيادة البيانات وحظر إرسال الأرقام القومية لنماذج الذكاء الاصطناعي العامة؟", "legal", "legal-security-ai-gov"),
        ("What is the customs clearance SLA and penalty for Tier-1 vendors?", "executive", "exec-supply-chain-sla"),
        ("What is the mandatory VAT rate in Saudi Arabia under ZATCA?", "finance", "finance-gcc-zatca"),
    ]

    latencies: list[float] = []
    top1_hits = 0
    top3_hits = 0
    for q, role, expected_doc in cases:
        resp = engine.query(q, role=role, top_k=5)
        latencies.append(resp.total_ms)
        doc_ids = [h.chunk.doc_id for h in resp.hits]
        if doc_ids and doc_ids[0] == expected_doc:
            top1_hits += 1
        if expected_doc in doc_ids[:3]:
            top3_hits += 1

    # Verify strict RBAC isolation: HR querying Finance ZATCA must return zero finance chunks
    rbac_probe = engine.query("ZATCA VAT e-invoicing Phase 2", role="hr", top_k=5)
    rbac_leaks = sum(1 for h in rbac_probe.hits if h.chunk.department == "finance")

    avg_ms = sum(latencies) / max(1, len(latencies))
    sorted_lats = sorted(latencies)
    p95_idx = min(len(sorted_lats) - 1, max(0, int(round(0.95 * len(sorted_lats))) - 1))
    p95_ms = sorted_lats[p95_idx] if sorted_lats else 0.0
    idx_stats = engine.index.stats()

    report = {
        "documents_ingested": len(docs),
        "chunks_indexed": idx_stats["total_chunks"],
        "ingest_ms": round(ingest_ms, 2),
        "queries_evaluated": len(cases),
        "top1_accuracy": round(top1_hits / len(cases), 4),
        "top3_recall": round(top3_hits / len(cases), 4),
        "avg_query_latency_ms": round(avg_ms, 2),
        "p95_query_latency_ms": round(p95_ms, 2),
        "rbac_cross_dept_leaks": rbac_leaks,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        run_server(host=args.host, port=args.port, corpus_dir=args.corpus)
        return 0

    if args.command == "query":
        cfg = EngineConfig.from_env()
        if args.corpus is not None:
            cfg.corpus_dir = args.corpus
        engine = EnterpriseRAGOS(cfg)
        engine.ingest_directory(cfg.corpus_dir)
        resp = engine.query(
            args.question,
            role=args.role,
            top_k=args.top_k,
            provider=args.provider,
        )
        if args.json:
            print(json.dumps(resp.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"[Role: {resp.role.upper()} | Latency: {resp.total_ms:.2f}ms | Confidence: {resp.synthesis.confidence:.2%}]")
            if resp.pii_redaction.had_pii:
                print(f"[PII GUARD ALERT] Redacted entities: {resp.pii_redaction.entity_counts}")
            print()
            print(resp.synthesis.answer)
            if resp.synthesis.citations:
                print("\nCitations:")
                for cit in resp.synthesis.citations:
                    print(f"  - {cit.citation_tag} {cit.title} ({cit.department.upper()}) — {cit.section_heading} [L{cit.line_start}-L{cit.line_end}]")
        return 0

    if args.command == "redact":
        engine = EnterpriseRAGOS()
        res = engine.pii_guard.scan_and_redact(args.text, mode=args.mode, event_type="cli_redact")
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "benchmark":
        return _run_benchmark(args.corpus)

    return 1


if __name__ == "__main__":
    sys.exit(main())
