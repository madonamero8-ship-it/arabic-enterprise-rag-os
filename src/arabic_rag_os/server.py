"""Production Zero-Dependency HTTP/REST + SSE Server for Arabic Enterprise RAG OS.

Built on Python stdlib `ThreadingHTTPServer` so it runs cleanly in air-gapped
enterprise networks without mandatory external web frameworks.

Endpoints:
  GET  /                  Live Enterprise Knowledge Command Center UI
  GET  /api/health        Liveness & index readiness probe
  GET  /api/stats         Index, latency, RBAC, and PII telemetry
  GET  /api/audit         Compliance audit trail (?limit=100&event_type=...)
  GET  /api/documents     RBAC-scoped document catalog (?role=executive)
  GET  /api/roles         RBAC role -> permitted departments matrix
  POST /api/query         Grounded bilingual hybrid RAG query
  POST /api/query/stream  Server-Sent Events (SSE) streaming RAG query
  POST /api/ingest        Live PII-safe document ingestion (.md/.txt/.csv/.json)
  POST /api/pii/scan      Standalone MENA PII redaction inspector
  POST /api/pii/restore   Reversible PII vault detokenizer
"""

from __future__ import annotations

import json
import mimetypes
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .config import EngineConfig
from .engine import EnterpriseRAGOS
from .hybrid_index import DEFAULT_ROLE_PERMISSIONS, RBACError


class RAGHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying the shared EnterpriseRAGOS engine instance."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: EnterpriseRAGOS,
        web_dir: Path,
    ) -> None:
        self.engine = engine
        self.web_dir = web_dir.resolve()
        super().__init__(server_address, RAGRequestHandler)


class RAGRequestHandler(BaseHTTPRequestHandler):
    """REST + SSE + Static UI HTTP handler."""

    server: RAGHTTPServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep stdout clean during tests; structured logs can be enabled via override
        return

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Actor-Role")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0").strip()
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0:
            return {}
        if length > 10 * 1024 * 1024:  # 10 MB enterprise upload guard
            raise ValueError("Request payload exceeds 10MB limit")
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, self.server.engine.health())
            return

        if path == "/api/stats":
            self._send_json(HTTPStatus.OK, self.server.engine.stats())
            return

        if path == "/api/roles":
            self._send_json(
                HTTPStatus.OK,
                {"roles": {k: sorted(v) for k, v in DEFAULT_ROLE_PERMISSIONS.items()}},
            )
            return

        if path == "/api/audit":
            try:
                limit = min(500, max(1, int(qs.get("limit", ["100"])[0])))
            except ValueError:
                limit = 100
            event_type = qs.get("event_type", [None])[0]
            entries = self.server.engine.pii_guard.get_audit_log(
                limit=limit, event_type=event_type
            )
            self._send_json(
                HTTPStatus.OK,
                {
                    "count": len(entries),
                    "entries": entries,
                    "summary": self.server.engine.pii_guard.summary_stats(),
                },
            )
            return

        if path == "/api/documents":
            role = qs.get("role", ["executive"])[0]
            try:
                docs = self.server.engine.index.list_documents(role=role)
                allowed = sorted(self.server.engine.index.allowed_departments_for_role(role))
            except RBACError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "rbac_denied", "detail": str(exc)})
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "role": role,
                    "allowed_departments": allowed,
                    "count": len(docs),
                    "documents": docs,
                },
            )
            return

        if path == "/api/query/stream":
            question = qs.get("q", [""])[0].strip()
            role = qs.get("role", ["executive"])[0].strip()
            dept_filter = qs.get("department", [None])[0]
            try:
                top_k = int(qs.get("top_k", ["5"])[0])
            except ValueError:
                top_k = 5
            self._handle_sse_query(
                {"query": question, "role": role, "top_k": top_k, "department_filter": dept_filter}
            )
            return

        # Static web dashboard serving
        self._serve_static(path)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)})
            return

        if path == "/api/query":
            self._handle_query(body)
            return

        if path == "/api/query/stream":
            self._handle_sse_query(body)
            return

        if path == "/api/ingest":
            self._handle_ingest(body)
            return

        if path == "/api/pii/scan":
            self._handle_pii_scan(body)
            return

        if path == "/api/pii/restore":
            self._handle_pii_restore(body)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path})

    def _handle_query(self, body: dict[str, Any]) -> None:
        question = str(body.get("query", "")).strip()
        if not question:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "validation_error", "detail": "Field 'query' is required."},
            )
            return

        role = str(body.get("role") or self.headers.get("X-Actor-Role") or "executive")
        top_k = int(body.get("top_k", self.server.engine.config.default_top_k))
        dept_filter = body.get("department_filter") or None
        provider = body.get("provider") or None
        pii_mode = body.get("pii_mode") or None

        try:
            resp = self.server.engine.query(
                question,
                role=role,
                top_k=max(1, min(20, top_k)),
                department_filter=dept_filter,
                provider=provider,
                pii_mode=pii_mode,
            )
        except RBACError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "rbac_denied", "detail": str(exc)})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "validation_error", "detail": str(exc)})
            return

        self._send_json(HTTPStatus.OK, resp.to_dict())

    def _handle_sse_query(self, body: dict[str, Any]) -> None:
        question = str(body.get("query", "")).strip()
        if not question:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "validation_error", "detail": "Field 'query' is required."},
            )
            return

        role = str(body.get("role") or self.headers.get("X-Actor-Role") or "executive")
        top_k = int(body.get("top_k", self.server.engine.config.default_top_k))
        dept_filter = body.get("department_filter") or None
        provider = body.get("provider") or None
        pii_mode = body.get("pii_mode") or None

        try:
            resp = self.server.engine.query(
                question,
                role=role,
                top_k=max(1, min(20, top_k)),
                department_filter=dept_filter,
                provider=provider,
                pii_mode=pii_mode,
            )
        except RBACError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "rbac_denied", "detail": str(exc)})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "validation_error", "detail": str(exc)})
            return

        payload = resp.to_dict()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self._send_cors_headers()
        self.end_headers()

        def emit(event: str, data: Any) -> None:
            chunk = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            self.wfile.write(chunk.encode("utf-8"))
            self.wfile.flush()

        emit("pii_scan", payload["pii_alert"])
        emit(
            "retrieval",
            {
                "role": payload["role"],
                "allowed_departments": payload["allowed_departments"],
                "hits": payload["hits"],
                "retrieval_ms": payload["latency_ms"]["retrieval"],
            },
        )
        # Stream answer cleanly in small segments for live UI rendering
        answer = payload["answer"]
        step = 36
        for i in range(0, len(answer), step):
            emit("token", {"delta": answer[i : i + step]})
            time.sleep(0.005)
        emit("done", payload)
        self.close_connection = True

    def _handle_ingest(self, body: dict[str, Any]) -> None:
        content = str(body.get("content", "")).strip()
        doc_id = str(body.get("doc_id", "")).strip()
        if not content or not doc_id:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": "validation_error",
                    "detail": "Fields 'doc_id' and 'content' are required.",
                },
            )
            return

        title = str(body.get("title") or doc_id)
        department = str(body.get("department") or "public").strip().lower()
        fmt = str(body.get("format") or "md").strip().lower()
        redact_pii = bool(body.get("redact_pii", True))
        actor_role = str(body.get("role") or self.headers.get("X-Actor-Role") or "executive")

        # RBAC check on ingestion: non-executive role can only ingest into its own permitted departments
        try:
            allowed = self.server.engine.index.allowed_departments_for_role(actor_role)
            if department not in allowed:
                raise RBACError(
                    f"Role '{actor_role}' is not permitted to ingest into department '{department}'."
                )
        except RBACError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "rbac_denied", "detail": str(exc)})
            return

        try:
            summary = self.server.engine.ingest_text(
                content,
                doc_id=doc_id,
                title=title,
                department=department,
                source_format=fmt,
                redact_pii=redact_pii,
                actor_role=actor_role,
            )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "validation_error", "detail": str(exc)})
            return

        self._send_json(HTTPStatus.CREATED, {"status": "ingested", "document": summary})

    def _handle_pii_scan(self, body: dict[str, Any]) -> None:
        text = str(body.get("text", ""))
        if not text:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "validation_error", "detail": "Field 'text' is required."},
            )
            return
        mode = str(body.get("mode") or "irreversible")
        role = str(body.get("role") or "executive")
        try:
            res = self.server.engine.pii_guard.scan_and_redact(
                text, mode=mode, actor_role=role, department="inspector", event_type="pii_inspector"
            )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "validation_error", "detail": str(exc)})
            return
        self._send_json(HTTPStatus.OK, res.to_dict())

    def _handle_pii_restore(self, body: dict[str, Any]) -> None:
        redacted_text = str(body.get("redacted_text", ""))
        vault_id = str(body.get("vault_id", ""))
        role = str(body.get("role") or "executive")
        if not redacted_text or not vault_id:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "validation_error", "detail": "Fields 'redacted_text' and 'vault_id' are required."},
            )
            return
        try:
            restored = self.server.engine.pii_guard.restore(redacted_text, vault_id, actor_role=role)
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "vault_not_found", "detail": str(exc)})
            return
        self._send_json(HTTPStatus.OK, {"restored_text": restored, "vault_id": vault_id})

    def _serve_static(self, raw_path: str) -> None:
        rel = "index.html" if raw_path in {"", "/"} else raw_path.lstrip("/")
        candidate = (self.server.web_dir / rel).resolve()
        # Prevent directory traversal outside web_dir
        try:
            candidate.relative_to(self.server.web_dir)
        except ValueError:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
            return

        if not candidate.exists() or not candidate.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "path": raw_path})
            return

        mime, _ = mimetypes.guess_type(str(candidate))
        content_type = mime or "application/octet-stream"
        if content_type.startswith("text/") or content_type in {
            "application/javascript",
            "application/json",
        }:
            content_type += "; charset=utf-8"

        data = candidate.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(data)


def create_server(
    engine: EnterpriseRAGOS | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
    web_dir: Path | None = None,
) -> RAGHTTPServer:
    """Create a configured RAGHTTPServer ready to call `.serve_forever()`."""
    cfg = engine.config if engine is not None else EngineConfig.from_env()
    active_engine = engine
    if active_engine is None:
        active_engine = EnterpriseRAGOS(cfg)
        if cfg.auto_ingest_corpus and cfg.corpus_dir.exists():
            active_engine.ingest_directory(cfg.corpus_dir)

    bind_host = host if host is not None else cfg.host
    bind_port = port if port is not None else cfg.port
    target_web = web_dir if web_dir is not None else cfg.web_dir
    return RAGHTTPServer((bind_host, bind_port), active_engine, target_web)


def run_server(
    *,
    host: str | None = None,
    port: int | None = None,
    corpus_dir: Path | None = None,
) -> None:
    """Start the HTTP/REST + Web Command Center server interactively."""
    cfg = EngineConfig.from_env()
    if host is not None:
        cfg.host = host
    if port is not None:
        cfg.port = port
    if corpus_dir is not None:
        cfg.corpus_dir = corpus_dir

    engine = EnterpriseRAGOS(cfg)
    if cfg.auto_ingest_corpus and cfg.corpus_dir.exists():
        ingested = engine.ingest_directory(cfg.corpus_dir)
        print(
            f"[Arabic RAG OS] Ingested {len(ingested)} enterprise documents "
            f"({engine.index.stats()['total_chunks']} chunks) from {cfg.corpus_dir}"
        )

    server = create_server(engine, host=cfg.host, port=cfg.port, web_dir=cfg.web_dir)
    actual_host, actual_port = server.server_address[:2]
    print(f"[Arabic RAG OS] Command Center running at http://{actual_host}:{actual_port}")
    print(f"[Arabic RAG OS] LLM Provider: {cfg.llm_provider} | PII Guard: {cfg.pii_enabled}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Arabic RAG OS] Shutting down cleanly...")
    finally:
        server.server_close()
