"""Typed environment-backed configuration for Arabic Enterprise RAG OS."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass
class EngineConfig:
    """Runtime configuration loaded from environment variables with safe offline defaults."""

    host: str = "0.0.0.0"
    port: int = 8080
    corpus_dir: Path = Path("sample_docs")
    data_dir: Path = Path("data")
    web_dir: Path = Path("web")
    auto_ingest_corpus: bool = True

    # Chunking parameters
    chunk_size: int = 650
    chunk_overlap: int = 120
    min_chunk_chars: int = 60

    # Hybrid Search & RRF parameters
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    bm25_weight: float = 1.0
    vector_weight: float = 1.0
    default_top_k: int = 5

    # PII Guard parameters
    pii_enabled: bool = True
    pii_default_mode: str = "irreversible"  # "irreversible" | "reversible"
    audit_log_path: Path | None = None

    # LLM Router parameters
    llm_provider: str = "extractive"  # "extractive" | "ollama" | "openai" | "anthropic"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet-latest"
    llm_timeout_seconds: float = 30.0
    llm_temperature: float = 0.1
    min_grounding_score: float = 0.18

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> "EngineConfig":
        root = project_root or Path(__file__).resolve().parents[2]
        corpus_env = os.getenv("RAG_CORPUS_DIR")
        data_env = os.getenv("RAG_DATA_DIR")
        web_env = os.getenv("RAG_WEB_DIR")
        audit_env = os.getenv("RAG_AUDIT_LOG_PATH")

        data_dir = Path(data_env) if data_env else root / "data"
        return cls(
            host=os.getenv("RAG_HOST", "0.0.0.0"),
            port=_env_int("RAG_PORT", 8080),
            corpus_dir=Path(corpus_env) if corpus_env else root / "sample_docs",
            data_dir=data_dir,
            web_dir=Path(web_env) if web_env else root / "web",
            auto_ingest_corpus=_env_bool("RAG_AUTO_INGEST", True),
            chunk_size=_env_int("RAG_CHUNK_SIZE", 650),
            chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 120),
            min_chunk_chars=_env_int("RAG_MIN_CHUNK_CHARS", 60),
            bm25_k1=_env_float("RAG_BM25_K1", 1.5),
            bm25_b=_env_float("RAG_BM25_B", 0.75),
            rrf_k=_env_int("RAG_RRF_K", 60),
            bm25_weight=_env_float("RAG_BM25_WEIGHT", 1.0),
            vector_weight=_env_float("RAG_VECTOR_WEIGHT", 1.0),
            default_top_k=_env_int("RAG_TOP_K", 5),
            pii_enabled=_env_bool("RAG_PII_ENABLED", True),
            pii_default_mode=os.getenv("RAG_PII_MODE", "irreversible").strip().lower(),
            audit_log_path=Path(audit_env) if audit_env else None,
            llm_provider=os.getenv("RAG_LLM_PROVIDER", "extractive").strip().lower(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct"),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            anthropic_base_url=os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1").rstrip("/"),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
            llm_timeout_seconds=_env_float("RAG_LLM_TIMEOUT", 30.0),
            llm_temperature=_env_float("RAG_LLM_TEMPERATURE", 0.1),
            min_grounding_score=_env_float("RAG_MIN_GROUNDING_SCORE", 0.18),
        )
