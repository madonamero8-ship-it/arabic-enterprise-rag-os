<div align="center">

# 🛡️ Arabic Enterprise RAG OS
### نظام المعرفة المؤسسي العربي الخاص — Private On-Premise Arabic + English Knowledge OS

[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-38bdf8.svg)](pyproject.toml)
[![Zero Mandatory Deps](https://img.shields.io/badge/Core%20Dependencies-Zero%20(Stdlib)-22d3ee.svg)](requirements.txt)
[![Tests](https://img.shields.io/badge/Tests-18%2F18%20Passing-10b981.svg)](tests/test_rag_os.py)
[![Air-Gap Ready](https://img.shields.io/badge/Deployment-On--Premise%20%2F%20Air--Gap-f59e0b.svg)](docker-compose.yml)
[![MENA Compliance](https://img.shields.io/badge/MENA%20Compliance-Egypt%20PDPL%20%7C%20Saudi%20PDPL%20%7C%20ZATCA-818cf8.svg)](#mena-pii-guard--compliance)

**Sovereign, Zero-Dependency, RBAC-Isolated Arabic & Bilingual Enterprise RAG Operating System engineered for Egypt & GCC Enterprises** (Manufacturing, Finance, Legal, HR, Government).

**منظومة بحث ومعرفة مؤسسية خاصة باللغة العربية والإنجليزية للشركات والمصانع والجهات الحكومية في مصر والخليج** — تعمل 100% داخل الشبكة المحلية مع حماية تلقائية للبيانات الشخصية وعزل صارم لصلاحيات الأقسام واستشهادات موثّقة `[doc#chunk]`.

[Quickstart (60s)](#-60-second-quickstart--التشغيل-في-60-ثانية) • [Architecture](#-system-architecture--المعمارية-التقنية) • [Comparison](#-enterprise-comparison-vs-saas-rag-tools) • [Benchmarks](#-verified-benchmark-metrics) • [API Reference](#-rest--sse-api-reference) • [Learn AI Academy](#-author--enterprise-advisory)

</div>

---

## 🌍 Why Arabic Enterprise RAG OS? | لماذا هذا النظام؟

Most SaaS RAG tools fail real Egypt & GCC enterprise security audits for four critical reasons:
1. **Arabic Morphological Blindness**: Naive Latin tokenizers break on Alef variants (`أ إ آ`), Taa Marbuta (`ة / ه`), Yaa (`ى / ي`), Tashkeel diacritics, Tatweel (`ـــ`), Arabic-Indic numerals (`٠١٢٣٤٥٦٧٨٩`), and Arabic prefix/suffix inflections (`الموظفين / الموظفون / بالموظفات`).
2. **MENA PII Leakage**: Sending raw **Egyptian 14-digit National IDs**, **Saudi National IDs / Iqamas**, **MENA IBANs (`EG`/`SA`/`AE`/`KW`/`QA`)**, phone numbers, or API keys to public cloud LLM APIs violates **Egypt PDPL (Law 151/2020)**, **Saudi PDPL**, and **NCA ECC**.
3. **Broken Post-Retrieval Permissions**: Filtering department permissions *after* vector search leaks restricted HR, Finance, Legal, or Executive chunks into context windows and scores.
4. **Heavy Fragile Cloud Stacks**: Requiring 15+ external SaaS services breaks air-gapped factory floors, banks, and sovereign government deployments.

**Arabic Enterprise RAG OS solves all four out-of-the-box** with a zero-mandatory-dependency Python 3.10+ core, strict **Pre-Retrieval RBAC Isolation**, checksum-validated **MENA PII Redaction + Reversible Vault**, **BM25Okapi + TF-IDF Char/Word Cosine + RRF Hybrid Search**, **Pluggable Local/Cloud LLM Routing** (with deterministic 100% offline extractive grounding), and a **Dark Obsidian RTL/LTR Command Center UI**.

---

## 🏗️ System Architecture | المعمارية التقنية

```mermaid
flowchart LR
    U["Enterprise User / API Client<br/>(RTL Arabic & LTR English)"] --> P["MENA PII Guard<br/>EG 14-Digit ID • SA ID/Iqama (Luhn)<br/>IBAN (Mod-97) • Phones • API Keys"]
    D["Enterprise Docs<br/>.md .txt .csv .json .pdf"] --> C["Structure-Aware Chunker<br/>Frontmatter • Headings • Line/Page Offsets"]
    C --> P2["Pre-Index PII Redactor"]
    P2 --> IDX

    P --> RBAC["Strict Pre-Retrieval RBAC Gate<br/>hr • finance • legal • engineering • executive"]
    P --> AUD["Immutable Compliance Audit Trail<br/>(In-Memory + JSONL, Zero Raw PII)"]

    subgraph IDX ["Pure-Python Hybrid Search Engine"]
        direction TB
        NLP["Arabic NLP Pipeline<br/>Normalization • Diacritics • Light Stemmer"]
        BM25["BM25Okapi Lexical Ranker<br/>(Heading Boost + Synonym Expansion)"]
        VEC["Sublinear TF-IDF Cosine Vectorizer<br/>(Word Unigrams + Arabic Char 3-4 Grams)"]
        RRF["Reciprocal Rank Fusion (RRF)<br/>Calibrated Grounding Confidence"]
        NLP --> BM25
        NLP --> VEC
        BM25 --> RRF
        VEC --> RRF
    end

    RBAC --> IDX
    RRF --> LLM["Pluggable Grounded LLM Router<br/>Extractive Offline | Ollama | OpenAI | Anthropic"]
    LLM --> OUT["Verified Grounded Answer<br/>Inline [doc#chunk] Citations + Faithfulness Score"]
    LLM --> AUD
```

---

## ⚡ 60-Second Quickstart | التشغيل في 60 ثانية

### 1. Run Immediately (Zero `pip install` Required!)
```bash
git clone https://github.com/madonamero8-ship-it/arabic-enterprise-rag-os.git
cd arabic-enterprise-rag-os

# Start the REST + SSE API & Dark Obsidian RTL/LTR Web Command Center
PYTHONPATH=src python3 -m arabic_rag_os serve --port 8080
```
Open **[http://localhost:8080](http://localhost:8080)** in your browser!
*(Tip: You can also open [web/index.html](web/index.html) directly in any browser without running Python — it includes a live embedded standalone demo engine!)*

### 2. Query & Redact from CLI
```bash
# Arabic grounded query with RBAC role = hr
PYTHONPATH=src python3 -m arabic_rag_os query \
  "كم عدد أيام الإجازة السنوية للموظف بعد 10 سنوات خدمة؟" --role hr

# Test MENA PII redaction (Egyptian 14-digit ID + Saudi IBAN + API Key)
PYTHONPATH=src python3 -m arabic_rag_os redact \
  "الرقم القومي 29504150101234 وحساب SA0380000000608010167519 ومفتاح sk-live-EnterpriseSecret998877" \
  --mode reversible

# Run the built-in bilingual accuracy, latency & RBAC isolation benchmark
PYTHONPATH=src python3 -m arabic_rag_os benchmark
```

### 3. Production Docker & Optional Local Ollama Deployment
```bash
cp .env.example .env

# Option A: 100% Offline Air-Gapped Deterministic Mode
docker compose up -d --build

# Option B: Full On-Premise Stack with Local Ollama (Qwen2.5 / ALLaM / Llama 3.1)
RAG_LLM_PROVIDER=ollama OLLAMA_MODEL=qwen2.5:7b-instruct \
  docker compose --profile ollama up -d --build
docker exec -it arabic-rag-ollama ollama pull qwen2.5:7b-instruct
```

---

## 🆚 Enterprise Comparison vs SaaS RAG Tools

| Capability | **Arabic Enterprise RAG OS** | Public Cloud SaaS RAG (OpenAI / SaaS Chatbots) | DIY Vector DB + LangChain Stack |
| :--- | :---: | :---: | :---: |
| **100% On-Premise & Air-Gap Ready** | ✅ Zero external runtime deps | ❌ Cloud-only | ⚠️ Requires Docker/K8s + 10+ services |
| **Native Arabic NLP & Light Stemmer** | ✅ Alef/Yaa/Taa, Diacritics, Tatweel, Digits, Stemming | ⚠️ Tokenizer penalty (2–4x token cost) | ❌ English-centric defaults |
| **MENA PII Guard (EG ID, SA Iqama, IBAN)** | ✅ Built-in Luhn & Mod-97 + Reversible Vault | ❌ Raw PII leaves network | ❌ Must build from scratch |
| **Pre-Retrieval RBAC Department Isolation** | ✅ Enforced BEFORE scoring (`0` leaks) | ⚠️ Tenant-level only | ⚠️ Often post-filtered (leak risk) |
| **Hybrid Search (BM25 + Semantic + RRF)** | ✅ Built-in pure Python with score telemetry | ❌ Black-box retrieval | ⚠️ Requires separate BM25 + Vector stores |
| **Zero-Hallucination Offline Fallback** | ✅ Deterministic grounded citations `[doc#chunk]` | ❌ Fails offline / hallucinates | ❌ Breaks when LLM API is down |
| **RTL/LTR Enterprise Command Center UI** | ✅ Live RBAC Demo + Ingestion + Audit Log | ⚠️ Generic LTR chat UI | ❌ No UI included |
| **Egypt PDPL / Saudi PDPL / NCA Ready** | ✅ Immutable hash-only Audit Trail | ❌ Cross-border data transfer | ⚠️ Manual compliance plumbing |

---

## 📊 Verified Benchmark Metrics

Measured locally via `PYTHONPATH=src python3 -m arabic_rag_os benchmark` on the bundled 5-document bilingual MENA enterprise corpus (Python 3.13, pure stdlib, zero GPU required):

| Metric | Measured Result | Notes |
| :--- | :---: | :--- |
| **Enterprise Documents / Chunks** | **5 docs / 34 chunks** | Structure-aware Markdown sections + line/page provenance |
| **Full Corpus Ingestion + Indexing** | **131.01 ms** | Includes MENA PII scan + BM25 + TF-IDF char/word vectors |
| **Top-1 Retrieval Accuracy (AR + EN)** | **100.0%** (`6 / 6`) | Bilingual Arabic & English enterprise policy queries |
| **Top-3 Recall** | **100.0%** (`6 / 6`) | Hybrid BM25Okapi + TF-IDF Cosine + RRF |
| **Average End-to-End Query Latency** | **6.32 ms** | PII Scan + RBAC Pre-Filter + Hybrid Search + Grounded Synthesis |
| **P95 End-to-End Query Latency** | **9.43 ms** | Sub-10ms deterministic latency on CPU |
| **RBAC Cross-Department Leaks** | **0 leaks** | Verified across HR, Finance, Legal, Engineering, Executive |
| **Automated Test Suite** | **18 / 18 PASS** | Unit + RBAC + PII Checksums + Live HTTP/REST + SSE Integration |

---

## 🔐 MENA PII Guard & RBAC Matrix

### Checksum-Validated MENA PII Detectors (`pii_guard.py`)
| Entity Type | Validation & Coverage | Modes |
| :--- | :--- | :--- |
| `EG_NATIONAL_ID` | 14-digit Egyptian National ID (ASCII & Arabic-Indic `٠-٩`), validating century (`2`/`3`), birth month/day, and official CAPMAS governorate codes (`01–35`, `88`). | Irreversible / Reversible Vault |
| `SA_NATIONAL_ID` / `SA_IQAMA` | 10-digit Saudi Citizen ID (`1...`) & Resident Iqama (`2...`) verified via official MOI **Luhn checksum** to eliminate false positives. | Irreversible / Reversible Vault |
| `IBAN` | MENA & Global IBANs (`EG`, `SA`, `AE`, `KW`, `QA`, `BH`, `OM`, `JO`, etc.) verified by country length & **ISO 13616 Mod-97 checksum**. | Irreversible / Reversible Vault |
| `PHONE` | Egypt (`+20`, `010/011/012/015`), KSA (`+966`, `05x`), UAE (`+971`), KW/QA/BH/OM/JO formats. | Irreversible / Reversible Vault |
| `API_KEY` | OpenAI (`sk-...`), Anthropic (`sk-ant-...`), GitHub (`ghp_`, `github_pat_`), AWS (`AKIA...`), Google (`AIza...`), Slack, JWT, Bearer secrets. | Irreversible / Reversible Vault |
| `EMAIL` & `CREDIT_CARD` | RFC emails + Luhn-verified 13–19 digit payment cards. | Irreversible / Reversible Vault |

### Strict Pre-Retrieval RBAC Permission Matrix (`hybrid_index.py`)
| Role | Permitted Departments | Blocked Departments (Pre-Filtered) |
| :--- | :--- | :--- |
| `hr` | `hr`, `public` | `finance`, `legal`, `engineering`, `executive` |
| `finance` | `finance`, `public` | `hr`, `legal`, `engineering`, `executive` |
| `legal` | `legal`, `public` | `hr`, `finance`, `engineering`, `executive` |
| `engineering` | `engineering`, `public` | `hr`, `finance`, `legal`, `executive` |
| `executive` | `executive`, `hr`, `finance`, `legal`, `engineering`, `public` | *(Full C-Suite cross-department visibility)* |

---

## 📚 Bundled Bilingual Enterprise Corpus (`sample_docs/`)

Ready to query immediately out-of-the-box:
1. **`01_manufacturing_sop_elaraby_style.md`** (`engineering`) — ELARABY-style Home Appliances Manufacturing & Quality SOP (ISO 9001:2015, OEE ≥ 85%, FPY ≥ 97.5%, AQL 0.0 / 0.65 / 1.5, Andon 15-min escalation, LOTO safety).
2. **`02_gcc_zatca_finance_compliance.md`** (`finance`) — GCC ZATCA Phase 2 Fatoora Integration (UBL 2.1 XML, CSID, UUID, TLV QR, B2B Clearance, 15% KSA VAT / 14% Egypt ETA VAT, Three-Way Matching, Payment Approval Matrix).
3. **`03_egypt_labor_law_hr_policy.md`** (`hr`) — Egypt Labor Law No. 12/2003 HR Policy (21/30-day Annual Leave, 6-day Casual Leave, 90-day Maternity Leave, Sick Leave tiers, 3-month Probation, Payroll 25th cut-off, NOSI Insurance).
4. **`04_enterprise_security_ai_governance.md`** (`legal`) — IT Security, Egypt & Saudi PDPL Data Residency, NCA ECC, Zero-PII Cloud Prohibition, RBAC Isolation, Approved On-Premise LLMs, 1h/72h Incident SLA.
5. **`05_supply_chain_vendor_sla.md`** (`executive`) — MENA Supply Chain & Tier-1 Vendor SLA (OTIF ≥ 96.5%, Egypt NAFEZA ACID & Saudi FASAH SABER Customs Clearance 48h Air / 5d Sea, 0.5%/wk Delay Penalty, 70/30 Dual-Sourcing).

---

## 🔌 REST + SSE API Reference (`server.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Live Dark Obsidian RTL/LTR Enterprise Knowledge Command Center |
| `GET` | `/api/health` | Liveness, LLM provider status, indexed docs & chunks count |
| `GET` | `/api/stats` | Index vocabulary, department counts, P95 latency, RBAC denials & PII metrics |
| `GET` | `/api/roles` | RBAC role-to-department permission matrix |
| `GET` | `/api/documents?role=hr` | RBAC-scoped list of permitted enterprise documents |
| `GET` | `/api/audit?limit=100` | Immutable compliance audit log (SHA-256 hashed, zero raw PII) |
| `POST` | `/api/query` | PII-protected, RBAC-enforced Hybrid RAG query with inline `[doc#chunk]` citations |
| `POST` | `/api/query/stream` | Server-Sent Events (`text/event-stream`) emitting `pii_scan` → `retrieval` → `token` → `done` |
| `POST` | `/api/ingest` | Live ingestion of `.md`/`.txt`/`.csv`/`.json` with automatic pre-index MENA PII redaction |
| `POST` | `/api/pii/scan` | Standalone MENA PII detection & redaction inspector |
| `POST` | `/api/pii/restore` | Authorized detokenization for reversible PII vaults |

Example `curl`:
```bash
curl -s http://localhost:8080/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "ما هي متطلبات المرحلة الثانية من ZATCA ونسبة ضريبة القيمة المضافة؟",
    "role": "finance",
    "top_k": 4
  }' | python3 -m json.tool
```

---

## 🧪 Running the Automated Test Suite

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
All **18 unit & end-to-end integration tests** cover Arabic normalization, light stemming, EG/SA/IBAN PII validation, reversible vaulting, multi-format chunking, BM25+Vector+RRF ranking, strict RBAC isolation, offline fallback, zero-hallucination refusal, live REST API, and SSE streaming.

---

## 👨‍💻 Author & Enterprise Advisory

Engineered by **Eng. Ibrahim Elghazaly**
- **AI Solutions Lead** @ ELARABY Group
- **Founder** @ **Learn AI Academy** — Enterprise AI Engineering, Arabic RAG & Agentic Systems Training for Egypt & GCC
- 🌐 Website & Programs: **[https://tantajobs.com](https://tantajobs.com)**
- 🤖 AI Agent & Developer Hub: **[https://tantajobs.com/for-agents](https://tantajobs.com/for-agents)**
- 💬 Direct Enterprise Inquiries (WhatsApp): **+20 109 803 0332**

---

## 📄 License

Released under the [MIT License](LICENSE). Built with pride in Egypt for MENA & global enterprise AI engineering teams.
