"""Comprehensive Unit & Integration Test Suite for Arabic Enterprise RAG OS.

Covers:
  - Arabic NLP normalization, diacritics/tatweel, digits, bilingual tokenization & light stemming
  - MENA PII Guard (Egyptian 14-digit National ID, Saudi National ID & Iqama Luhn, MENA IBAN Mod-97,
    phones, emails, API keys, reversible vault roundtrip, JSONL compliance audit trail)
  - Structure-aware chunking (.md frontmatter/headings/lines, .csv, .json, .txt)
  - Hybrid Search (BM25Okapi + TF-IDF Cosine Vector + RRF) & disk persistence
  - Strict RBAC Department Isolation (zero unauthorized cross-department leakage)
  - Grounded Citation Synthesis, Zero-Hallucination Refusal & Offline Fallback
  - Live HTTP/REST + SSE API Server endpoints (/api/health, /api/query, /api/query/stream,
    /api/ingest, /api/audit, /api/stats, /api/documents, /)
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arabic_rag_os import (
    DocumentChunker,
    EngineConfig,
    EnterpriseRAGOS,
    HybridSearchEngine,
    PIIGuard,
    RBACError,
    RedactionMode,
    detect_language,
    light_stem_arabic,
    normalize_arabic,
    tokenize,
)
from arabic_rag_os.pii_guard import (
    is_valid_egyptian_national_id,
    is_valid_iban,
    is_valid_saudi_id_or_iqama,
)
from arabic_rag_os.server import create_server


class TestArabicNLP(unittest.TestCase):
    """Tests for Arabic normalization, tokenization, stopwords, and light stemming."""

    def test_01_arabic_normalization_diacritics_tatweel_and_digits(self) -> None:
        raw = "الإِجَازَاتُ السَّنَـــوِيَّةُ فِى الشَّرِكَةِ لِعَامِ ٢٠٢٦ أَوْ إِضَافِيَّة"
        norm = normalize_arabic(raw)
        self.assertIn("الاجازات", norm)
        self.assertIn("السنويه", norm)
        self.assertIn("في", norm)
        self.assertIn("الشركه", norm)
        self.assertIn("2026", norm)
        self.assertNotIn("ـ", norm)
        self.assertNotIn("َ", norm)
        self.assertNotIn("أ", norm)
        self.assertNotIn("إ", norm)
        self.assertNotIn("ى", norm)
        self.assertNotIn("ة", norm)

    def test_02_bilingual_tokenization_stopwords_and_light_stemmer(self) -> None:
        text = "تلتزم الشركة في المملكة بمتطلبات ZATCA Phase-2 للفواتير الإلكترونية بنسبة 15%"
        tokens = tokenize(text)
        self.assertIn("zatca", tokens)
        self.assertIn("phase-2", tokens)
        self.assertIn("15", tokens)
        self.assertNotIn("في", tokens)  # Arabic stopword filtered

        # Arabic light stemmer collapses inflected forms to shared stem
        s1 = light_stem_arabic("الموظفين")
        s2 = light_stem_arabic("الموظفون")
        s3 = light_stem_arabic("بالموظفات")
        self.assertEqual(s1, "موظف")
        self.assertEqual(s2, "موظف")
        self.assertEqual(s3, "موظف")

        self.assertEqual(detect_language("سياسة الموارد البشرية المصرية"), "ar")
        self.assertEqual(detect_language("Enterprise Vendor SLA Guidelines"), "en")
        self.assertEqual(detect_language("متطلبات ZATCA Phase 2 للفوترة"), "bilingual")


class TestMENAPIIGuard(unittest.TestCase):
    """Tests for Egypt & GCC PII detection, checksum validation, vaulting, and audit trail."""

    def test_03_egyptian_national_id_ascii_and_arabic_digits(self) -> None:
        self.assertTrue(is_valid_egyptian_national_id("29504150101234"))
        self.assertTrue(is_valid_egyptian_national_id("٣٠١١٢٢٥٢١٠٠١٢٣"))
        self.assertFalse(is_valid_egyptian_national_id("99504150101234"))  # bad century
        self.assertFalse(is_valid_egyptian_national_id("29515150101234"))  # month 15 invalid
        self.assertFalse(is_valid_egyptian_national_id("29504159901234"))  # governorate 99 invalid

        guard = PIIGuard()
        sample = "ملف الموظف رقم قومي 29504150101234 ورقم آخر ٣٠١١٢٢٥٢١٠٠١٢٣ في القاهرة"
        res = guard.scan_and_redact(sample)
        self.assertTrue(res.had_pii)
        self.assertEqual(res.entity_counts.get("EG_NATIONAL_ID"), 2)
        self.assertNotIn("29504150101234", res.redacted_text)
        self.assertNotIn("٣٠١١٢٢٥٢١٠٠١٢٣", res.redacted_text)
        self.assertIn("[REDACTED:EG_NATIONAL_ID]", res.redacted_text)

    def test_04_saudi_national_id_and_iqama_luhn_validation(self) -> None:
        self.assertTrue(is_valid_saudi_id_or_iqama("1012345672"))   # valid Luhn citizen ID
        self.assertTrue(is_valid_saudi_id_or_iqama("2012345670"))   # valid Luhn Iqama
        self.assertFalse(is_valid_saudi_id_or_iqama("1012345679"))  # invalid Luhn
        self.assertFalse(is_valid_saudi_id_or_iqama("5012345670"))  # invalid prefix

        guard = PIIGuard()
        sample = "Saudi citizen ID 1012345672 and Resident Iqama 2012345670 (invalid 1012345679)"
        res = guard.scan_and_redact(sample)
        self.assertEqual(res.entity_counts.get("SA_NATIONAL_ID"), 1)
        self.assertEqual(res.entity_counts.get("SA_IQAMA"), 1)
        self.assertNotIn("1012345672", res.redacted_text)
        self.assertNotIn("2012345670", res.redacted_text)
        self.assertIn("1012345679", res.redacted_text)  # invalid checksum not false-positived

    def test_05_mena_iban_phone_email_and_api_keys(self) -> None:
        sa_iban = "SA0380000000608010167519"
        eg_iban = "EG380019000500000000263180002"
        self.assertTrue(is_valid_iban(sa_iban))
        self.assertTrue(is_valid_iban(eg_iban))
        self.assertFalse(is_valid_iban("SA0080000000608010167519"))

        guard = PIIGuard()
        sample = (
            f"تحويل إلى حساب {sa_iban} أو {eg_iban}، تواصل +20 109 803 0332 أو +966 55 123 4567، "
            "البريد ibrahim@enterprise.eg والمفتاح sk-live-EnterpriseSecret9876543210"
        )
        res = guard.scan_and_redact(sample)
        self.assertEqual(res.entity_counts.get("IBAN"), 2)
        self.assertEqual(res.entity_counts.get("PHONE"), 2)
        self.assertEqual(res.entity_counts.get("EMAIL"), 1)
        self.assertEqual(res.entity_counts.get("API_KEY"), 1)
        for secret in (sa_iban, eg_iban, "ibrahim@enterprise.eg", "sk-live-EnterpriseSecret9876543210"):
            self.assertNotIn(secret, res.redacted_text)

    def test_06_reversible_vault_roundtrip_and_jsonl_audit_trail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit_file = Path(tmp) / "audit.jsonl"
            guard = PIIGuard(default_mode=RedactionMode.REVERSIBLE, audit_log_path=audit_file)
            secret_text = "الموظف 29504150101234 بريده ahmed.ali@elaraby.eg وحسابه SA0380000000608010167519"
            res = guard.scan_and_redact(
                secret_text, mode=RedactionMode.REVERSIBLE, actor_role="hr", department="hr"
            )
            self.assertTrue(res.had_pii)
            self.assertIsNotNone(res.vault_id)
            self.assertIn("[[PII:EG_NATIONAL_ID:", res.redacted_text)
            self.assertNotIn("29504150101234", res.redacted_text)

            restored = guard.restore(res.redacted_text, res.vault_id or "", actor_role="hr")
            self.assertEqual(restored, secret_text)

            # Audit log persisted on disk and NEVER contains raw PII
            raw_audit = audit_file.read_text(encoding="utf-8")
            self.assertNotIn("29504150101234", raw_audit)
            self.assertNotIn("SA0380000000608010167519", raw_audit)
            self.assertNotIn("ahmed.ali@elaraby.eg", raw_audit)
            entries = guard.get_audit_log(limit=10)
            self.assertGreaterEqual(len(entries), 2)


class TestChunkerAndHybridRBAC(unittest.TestCase):
    """Tests for structure-aware chunking, BM25+Vector+RRF search, and strict RBAC."""

    def test_07_markdown_frontmatter_sections_and_line_offsets(self) -> None:
        chunker = DocumentChunker(chunk_size=500, chunk_overlap=80)
        doc = chunker.ingest_file(ROOT / "sample_docs" / "03_egypt_labor_law_hr_policy.md")
        self.assertEqual(doc.doc_id, "hr-egypt-labor-law")
        self.assertEqual(doc.department, "hr")
        self.assertGreaterEqual(len(doc.chunks), 4)
        for ch in doc.chunks:
            self.assertEqual(ch.department, "hr")
            self.assertGreaterEqual(ch.line_end, ch.line_start)
            self.assertTrue(ch.section_heading)
            self.assertTrue(ch.citation_tag.startswith("[hr-egypt-labor-law#"))

    def test_08_csv_json_and_txt_ingestion_formats(self) -> None:
        chunker = DocumentChunker(chunk_size=300, chunk_overlap=40, min_chunk_chars=10)
        csv_text = "sku,plant,defect_limit\nAC-150,Benha,0.65%\nREF-340,Quesna,0.50%\n"
        csv_doc = chunker.ingest_text(csv_text, doc_id="qa-csv", department="engineering", source_format="csv")
        self.assertGreaterEqual(len(csv_doc.chunks), 1)
        self.assertIn("Benha", csv_doc.chunks[0].text)

        json_text = json.dumps(
            [{"id": "POL-1", "title": "VAT Rule", "rate": "15% KSA"}, {"id": "POL-2", "title": "ETA", "rate": "14% EG"}]
        )
        json_doc = chunker.ingest_text(json_text, doc_id="fin-json", department="finance", source_format="json")
        self.assertEqual(len(json_doc.chunks), 2)
        self.assertEqual(json_doc.chunks[0].section_heading, "VAT Rule")

        txt_doc = chunker.ingest_text(
            "سياسة الأمن السيبراني الداخلية للمجموعة.\n\nيُمنع مشاركة كلمات المرور.",
            doc_id="sec-txt",
            department="legal",
            source_format="txt",
        )
        self.assertGreaterEqual(len(txt_doc.chunks), 1)

    def test_09_hybrid_search_bm25_vector_rrf_ranking(self) -> None:
        engine = EnterpriseRAGOS(EngineConfig(corpus_dir=ROOT / "sample_docs"))
        engine.ingest_directory(ROOT / "sample_docs")

        hits = engine.index.search(
            "كم عدد أيام الإجازة السنوية بعد عشر سنوات خدمة في قانون العمل؟",
            role="hr",
            top_k=3,
        )
        self.assertGreaterEqual(len(hits), 1)
        top = hits[0]
        self.assertEqual(top.chunk.doc_id, "hr-egypt-labor-law")
        self.assertGreater(top.bm25_score, 0.0)
        self.assertGreater(top.vector_score, 0.0)
        self.assertGreater(top.rrf_score, 0.0)
        self.assertIn("30", top.chunk.text)

    def test_10_strict_rbac_department_isolation_zero_leak(self) -> None:
        engine = EnterpriseRAGOS(EngineConfig(corpus_dir=ROOT / "sample_docs"))
        engine.ingest_directory(ROOT / "sample_docs")

        # HR querying Finance ZATCA must NEVER return finance chunks
        hr_zatca = engine.query("ZATCA Phase 2 VAT 15% UBL 2.1 CSID", role="hr", top_k=5)
        for hit in hr_zatca.hits:
            self.assertIn(hit.chunk.department, {"hr", "public"})
            self.assertNotEqual(hit.chunk.department, "finance")
        self.assertFalse(hr_zatca.synthesis.grounded)

        # Finance querying HR Maternity Leave / Probation must NEVER return hr chunks
        fin_hr = engine.query("إجازة الوضع 90 يوماً وفترة الاختبار HRIS", role="finance", top_k=5)
        for hit in fin_hr.hits:
            self.assertIn(hit.chunk.department, {"finance", "public"})
            self.assertNotEqual(hit.chunk.department, "hr")

        # Engineering querying Executive Supply Chain Delay Penalties must NEVER see executive docs
        eng_exec = engine.query("Tier-1 Delay Penalty NAFEZA ACID FASAH Dual-Sourcing", role="engineering", top_k=5)
        for hit in eng_exec.hits:
            self.assertIn(hit.chunk.department, {"engineering", "public"})
            self.assertNotEqual(hit.chunk.department, "executive")

        # Explicit unauthorized department filter or unknown role raises RBACError
        with self.assertRaises(RBACError):
            engine.query("ZATCA VAT", role="hr", department_filter="finance")
        with self.assertRaises(RBACError):
            engine.query("anything", role="intern_hacker")

    def test_11_executive_cross_department_visibility(self) -> None:
        engine = EnterpriseRAGOS(EngineConfig(corpus_dir=ROOT / "sample_docs"))
        engine.ingest_directory(ROOT / "sample_docs")

        resp = engine.query(
            "What is the sea freight customs clearance SLA and Tier-1 delay penalty?",
            role="executive",
            top_k=5,
        )
        self.assertTrue(resp.synthesis.grounded)
        self.assertEqual(resp.hits[0].chunk.doc_id, "exec-supply-chain-sla")
        self.assertIn("[exec-supply-chain-sla#", resp.synthesis.answer)

        # Executive can also read all 5 corporate documents
        docs = engine.index.list_documents(role="executive")
        self.assertEqual(len(docs), 5)

    def test_12_hybrid_index_save_and_load_persistence(self) -> None:
        chunker = DocumentChunker()
        doc = chunker.ingest_file(ROOT / "sample_docs" / "02_gcc_zatca_finance_compliance.md")
        idx = HybridSearchEngine()
        idx.add_chunks(doc.chunks)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            idx.save(path)
            loaded = HybridSearchEngine.load(path)
            hits = loaded.search("ZATCA Phase 2 QR TLV", role="finance", top_k=3)
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0].chunk.doc_id, "finance-gcc-zatca")


class TestGroundingAndIngestionSecurity(unittest.TestCase):
    """Tests for grounded citations, zero-hallucination refusal, fallback, and PII-safe ingest."""

    def test_13_grounded_citations_and_unreachable_ollama_fallback(self) -> None:
        cfg = EngineConfig(
            corpus_dir=ROOT / "sample_docs",
            llm_provider="ollama",
            ollama_base_url="http://127.0.0.1:19999",  # intentionally unreachable port
            llm_timeout_seconds=1.0,
        )
        engine = EnterpriseRAGOS(cfg)
        engine.ingest_directory(ROOT / "sample_docs")

        resp = engine.query("ما هي نسبة عيوب AQL ونظام Andon في خطوط الإنتاج؟", role="engineering")
        self.assertTrue(resp.synthesis.grounded)
        self.assertTrue(resp.synthesis.fallback_used)
        self.assertEqual(resp.synthesis.provider_used, "extractive")
        self.assertEqual(resp.synthesis.citation_faithfulness, 1.0)
        self.assertGreaterEqual(len(resp.synthesis.citations), 1)
        self.assertIn("[eng-manufacturing-sop#", resp.synthesis.answer)

    def test_14_zero_hallucination_refusal_on_unmatched_query(self) -> None:
        engine = EnterpriseRAGOS(EngineConfig(corpus_dir=ROOT / "sample_docs"))
        engine.ingest_directory(ROOT / "sample_docs")

        resp = engine.query("What is the orbital velocity of Neptune's moon Triton?", role="executive")
        self.assertFalse(resp.synthesis.grounded)
        self.assertEqual(resp.synthesis.citations, [])
        self.assertEqual(resp.synthesis.confidence, 0.0)

    def test_15_ingestion_strips_pii_before_indexing(self) -> None:
        engine = EnterpriseRAGOS(EngineConfig())
        summary = engine.ingest_text(
            "# محضر تعيين سري\nالرقم القومي للموظف 29504150101234 وحسابه البنكي SA0380000000608010167519 ومفتاح sk-live-SecretIngestKey99887766.",
            doc_id="hr-secret-memo",
            title="Secret Memo",
            department="hr",
            redact_pii=True,
        )
        self.assertEqual(summary["pii_redacted_entities"].get("EG_NATIONAL_ID"), 1)
        self.assertEqual(summary["pii_redacted_entities"].get("IBAN"), 1)
        self.assertEqual(summary["pii_redacted_entities"].get("API_KEY"), 1)

        hits = engine.index.search("محضر تعيين سري", role="hr", top_k=3)
        self.assertGreaterEqual(len(hits), 1)
        indexed_text = hits[0].chunk.text
        self.assertNotIn("29504150101234", indexed_text)
        self.assertNotIn("SA0380000000608010167519", indexed_text)
        self.assertNotIn("sk-live-SecretIngestKey99887766", indexed_text)
        self.assertIn("[REDACTED:EG_NATIONAL_ID]", indexed_text)


class TestHTTPServerIntegration(unittest.TestCase):
    """End-to-end HTTP/REST + SSE integration tests against live ThreadingHTTPServer."""

    @classmethod
    def setUpClass(cls) -> None:
        cfg = EngineConfig(corpus_dir=ROOT / "sample_docs", web_dir=ROOT / "web")
        cls.engine = EnterpriseRAGOS(cfg)
        cls.engine.ingest_directory(ROOT / "sample_docs")
        cls.server = create_server(cls.engine, host="127.0.0.1", port=0, web_dir=ROOT / "web")
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def _request_json(
        self, path: str, method: str = "GET", payload: dict | None = None
    ) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_16_health_stats_documents_and_dashboard_html(self) -> None:
        status, health = self._request_json("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "healthy")
        self.assertEqual(health["indexed_documents"], 5)

        status, stats = self._request_json("/api/stats")
        self.assertEqual(status, 200)
        self.assertEqual(stats["index"]["total_documents"], 5)

        status, hr_docs = self._request_json("/api/documents?role=hr")
        self.assertEqual(status, 200)
        self.assertEqual(hr_docs["count"], 1)
        self.assertEqual(hr_docs["documents"][0]["department"], "hr")

        with urllib.request.urlopen(f"{self.base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("Arabic Enterprise RAG OS", html)

    def test_17_api_query_pii_alert_and_rbac_403(self) -> None:
        status, body = self._request_json(
            "/api/query",
            method="POST",
            payload={
                "query": "كم أيام إجازة الموظف صاحب الرقم القومي 29504150101234 بعد عشر سنوات؟",
                "role": "hr",
                "top_k": 4,
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(body["grounded"])
        self.assertTrue(body["pii_alert"]["had_pii"])
        self.assertEqual(body["pii_alert"]["entity_counts"].get("EG_NATIONAL_ID"), 1)
        self.assertNotIn("29504150101234", body["query_sanitized"])
        self.assertIn("[hr-egypt-labor-law#", body["answer"])

        # RBAC 403 check
        status_403, err_body = self._request_json(
            "/api/query",
            method="POST",
            payload={"query": "ZATCA VAT", "role": "hr", "department_filter": "finance"},
        )
        self.assertEqual(status_403, 403)
        self.assertEqual(err_body["error"], "rbac_denied")

    def test_18_api_live_ingest_audit_and_sse_stream(self) -> None:
        status, ing = self._request_json(
            "/api/ingest",
            method="POST",
            payload={
                "doc_id": "hr-hybrid-work-2026",
                "title": "سياسة العمل الهجين 2026",
                "department": "hr",
                "format": "md",
                "role": "hr",
                "content": "# العمل الهجين\nيسمح للموظفين بالعمل عن بُعد يومين أسبوعياً بموافقة المدير المباشر.",
            },
        )
        self.assertEqual(status, 201)
        self.assertEqual(ing["document"]["doc_id"], "hr-hybrid-work-2026")

        # Verify SSE stream retrieves the newly ingested doc
        sse_payload = json.dumps(
            {"query": "كم يوم عمل عن بُعد في سياسة العمل الهجين؟", "role": "hr"}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/query/stream",
            data=sse_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            raw_sse = resp.read().decode("utf-8")
            self.assertIn("event: pii_scan", raw_sse)
            self.assertIn("event: retrieval", raw_sse)
            self.assertIn("event: token", raw_sse)
            self.assertIn("event: done", raw_sse)
            self.assertIn("hr-hybrid-work-2026", raw_sse)

        # Verify Audit log recorded the ingestion & queries
        status, audit = self._request_json("/api/audit?limit=20")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(audit["count"], 3)
        event_types = {e["event_type"] for e in audit["entries"]}
        self.assertIn("document_ingested", event_types)
        self.assertIn("query_executed", event_types)


if __name__ == "__main__":
    unittest.main(verbosity=2)
