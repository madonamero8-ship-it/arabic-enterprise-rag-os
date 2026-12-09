"""Arabic Enterprise RAG OS — Private, On-Premise Arabic + English Knowledge Engine."""

from .arabic_nlp import (
    ArabicNLPConfig,
    detect_language,
    light_stem_arabic,
    normalize_arabic,
    normalize_digits,
    strip_diacritics,
    tokenize,
    tokenize_for_index,
)
from .chunker import DocumentChunk, DocumentChunker, IngestedDocument
from .config import EngineConfig
from .engine import EnterpriseRAGOS, QueryResponse
from .hybrid_index import (
    ALLOWED_DEPARTMENTS,
    DEFAULT_ROLE_PERMISSIONS,
    HybridSearchEngine,
    RBACError,
    SearchHit,
)
from .llm_router import Citation, LLMRouter, SynthesisResult
from .pii_guard import AuditEntry, PIIDetection, PIIGuard, RedactionMode, RedactionResult

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ALLOWED_DEPARTMENTS",
    "DEFAULT_ROLE_PERMISSIONS",
    "ArabicNLPConfig",
    "AuditEntry",
    "Citation",
    "DocumentChunk",
    "DocumentChunker",
    "EngineConfig",
    "EnterpriseRAGOS",
    "HybridSearchEngine",
    "IngestedDocument",
    "LLMRouter",
    "PIIDetection",
    "PIIGuard",
    "QueryResponse",
    "RBACError",
    "RedactionMode",
    "RedactionResult",
    "SearchHit",
    "SynthesisResult",
    "detect_language",
    "light_stem_arabic",
    "normalize_arabic",
    "normalize_digits",
    "strip_diacritics",
    "tokenize",
    "tokenize_for_index",
]
