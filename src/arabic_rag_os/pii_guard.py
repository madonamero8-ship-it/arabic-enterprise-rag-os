"""MENA Enterprise PII Redaction & Audit Guard.

Detects and redacts sensitive Egypt & GCC Personal Identifiable Information (PII)
and credentials BEFORE text reaches embeddings, search indexes, or external LLMs:
  - Egyptian 14-digit National ID (century/date/governorate validated)
  - Saudi 10-digit National ID (1xxxxxxxxx) & Iqama (2xxxxxxxxx) (Luhn validated)
  - MENA & International IBAN (EG, SA, AE, KW, QA, BH, OM, JO, etc. — ISO 13616 Mod-97 validated)
  - MENA Mobile & Landline Phone Numbers (+20, +966, +971, +965, +974, +973, +968, local 01x/05x)
  - Email Addresses
  - API Keys, Cloud Credentials, JWT & Bearer Secrets
  - Payment Card Numbers (Luhn validated)

Supports IRREVERSIBLE masking and REVERSIBLE scoped vault tokenization + JSONL audit trail.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from .arabic_nlp import normalize_digits


class RedactionMode(str, Enum):
    """PII redaction operating mode."""

    IRREVERSIBLE = "irreversible"
    REVERSIBLE = "reversible"


@dataclass
class PIIDetection:
    """Single detected PII entity span."""

    entity_type: str
    start: int
    end: int
    replacement: str
    confidence: float
    masked_preview: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RedactionResult:
    """Outcome of a PII scan and redaction pass."""

    redacted_text: str
    detections: list[PIIDetection] = field(default_factory=list)
    mode: str = RedactionMode.IRREVERSIBLE.value
    vault_id: str | None = None
    had_pii: bool = False

    @property
    def entity_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for det in self.detections:
            counts[det.entity_type] = counts.get(det.entity_type, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "redacted_text": self.redacted_text,
            "had_pii": self.had_pii,
            "mode": self.mode,
            "vault_id": self.vault_id,
            "entity_counts": self.entity_counts,
            "detections": [d.to_dict() for d in self.detections],
        }


@dataclass
class AuditEntry:
    """Immutable compliance audit log record (never stores raw PII)."""

    audit_id: str
    timestamp: str
    event_type: str
    actor_role: str
    department: str
    pii_detected: bool
    entity_counts: dict[str, int]
    mode: str
    input_sha256: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Valid official Egyptian Central Agency (CAPMAS / Civil Registry) Governorate Codes
_EG_GOVERNORATE_CODES: frozenset[str] = frozenset(
    {
        "01", "02", "03", "04",
        "11", "12", "13", "14", "15", "16", "17", "18", "19",
        "21", "22", "23", "24", "25", "26", "27", "28", "29",
        "31", "32", "33", "34", "35",
        "88",  # Born abroad
    }
)

# Expected IBAN lengths by country code (focus on MENA + major global)
_IBAN_LENGTHS: dict[str, int] = {
    "EG": 29,
    "SA": 24,
    "AE": 23,
    "KW": 30,
    "QA": 29,
    "BH": 22,
    "OM": 23,
    "JO": 30,
    "LB": 28,
    "TN": 24,
    "PS": 29,
    "IQ": 23,
    "GB": 22,
    "DE": 22,
    "FR": 27,
    "CH": 21,
}


def _luhn_check(digits: str) -> bool:
    """Validate digit string using the standard Luhn mod-10 checksum."""
    if not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def is_valid_egyptian_national_id(raw: str) -> bool:
    """Validate 14-digit Egyptian National ID structure (century, birth date, governorate)."""
    digits = normalize_digits(re.sub(r"[\s\-]", "", raw))
    if len(digits) != 14 or not digits.isdigit():
        return False
    century = digits[0]
    if century not in {"2", "3"}:
        return False
    month = int(digits[3:5])
    day = int(digits[5:7])
    gov = digits[7:9]
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return False
    if gov not in _EG_GOVERNORATE_CODES:
        return False
    return True


def is_valid_saudi_id_or_iqama(raw: str) -> bool:
    """Validate 10-digit Saudi National ID (1...) or Iqama (2...) with MOI Luhn checksum."""
    digits = normalize_digits(re.sub(r"[\s\-]", "", raw))
    if len(digits) != 10 or not digits.isdigit():
        return False
    if digits[0] not in {"1", "2"}:
        return False
    return _luhn_check(digits)


def is_valid_iban(raw: str) -> bool:
    """Validate MENA / international IBAN length and ISO 13616 Mod-97 checksum."""
    cleaned = normalize_digits(re.sub(r"[\s\-]", "", raw)).upper()
    if len(cleaned) < 15 or len(cleaned) > 34:
        return False
    country = cleaned[:2]
    if not (country.isalpha() and cleaned[2:4].isdigit()):
        return False
    expected_len = _IBAN_LENGTHS.get(country)
    if expected_len is not None and len(cleaned) != expected_len:
        return False
    rearranged = cleaned[4:] + cleaned[:4]
    numeric_parts: list[str] = []
    for ch in rearranged:
        if ch.isdigit():
            numeric_parts.append(ch)
        elif "A" <= ch <= "Z":
            numeric_parts.append(str(ord(ch) - 55))
        else:
            return False
    return int("".join(numeric_parts)) % 97 == 1


def _mask_preview(raw: str) -> str:
    """Create a safe masked preview for compliance logs (never exposes full PII)."""
    compact = raw.strip()
    if len(compact) <= 6:
        return "***"
    return f"{compact[:2]}***{compact[-2:]}"


# Compiled patterns ordered by specificity / priority
_API_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{24,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{16,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
    re.compile(r"(?i)\b(?:api[_\-]?key|secret[_\-]?key|access[_\-]?token|bearer)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\.]{16,}['\"]?"),
)

_IBAN_RE = re.compile(
    r"\b(?:EG|SA|AE|KW|QA|BH|OM|JO|LB|TN|PS|IQ|GB|DE|FR|CH)[0-9٠-٩]{2}(?:[\s\-]?[A-Za-z0-9٠-٩]){11,30}\b",
    re.IGNORECASE,
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,10}\b")

# Matches 14 ASCII or Arabic-Indic digits (not embedded inside longer digit sequences)
_EG_ID_RE = re.compile(r"(?<![0-9٠-٩])[23٢٣][0-9٠-٩]{13}(?![0-9٠-٩])")

# Matches 10-digit Saudi ID (1...) or Iqama (2...)
_SA_ID_RE = re.compile(r"(?<![0-9٠-٩\+])[12١٢][0-9٠-٩]{9}(?![0-9٠-٩])")

# MENA mobile & international phones (+20, +966, +971, +965, +974, +973, +968, local EG 01x, local SA 05x)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:"
    r"(?:\+|00)(?:20|966|971|965|974|973|968|962)[\s\-]?(?:\(?0?\)?[\s\-]?)?[0-9٠-٩](?:[\s\-]?[0-9٠-٩]){7,10}"
    r"|01[0125][\s\-]?[0-9]{4}[\s\-]?[0-9]{4}"
    r"|٠١[٠١٢٥][\s\-]?[٠-٩]{4}[\s\-]?[٠-٩]{4}"
    r"|05[0-9][\s\-]?[0-9]{3}[\s\-]?[0-9]{4}"
    r"|٠٥[٠-٩][\s\-]?[٠-٩]{3}[\s\-]?[٠-٩]{4}"
    r")(?!\d)"
)

_CREDIT_CARD_RE = re.compile(r"(?<!\d)(?:4[0-9]{3}|5[1-5][0-9]{2}|3[47][0-9]{2}|6(?:011|5[0-9]{2}))(?:[\s\-]?[0-9]{4}){2,3}(?!\d)")


class PIIGuard:
    """Enterprise MENA PII redactor with reversible vault and immutable audit trail."""

    def __init__(
        self,
        default_mode: RedactionMode | str = RedactionMode.IRREVERSIBLE,
        audit_log_path: Path | None = None,
        max_audit_entries: int = 2000,
    ) -> None:
        self.default_mode = (
            default_mode
            if isinstance(default_mode, RedactionMode)
            else RedactionMode(default_mode.lower())
        )
        self.audit_log_path = audit_log_path
        self.max_audit_entries = max_audit_entries
        self._lock = threading.RLock()
        self._vaults: dict[str, dict[str, str]] = {}
        self._audit_log: list[AuditEntry] = []

    def scan_and_redact(
        self,
        text: str,
        *,
        mode: RedactionMode | str | None = None,
        actor_role: str = "system",
        department: str = "unknown",
        event_type: str = "pii_scan",
        vault_id: str | None = None,
        record_audit: bool = True,
        details: dict[str, Any] | None = None,
    ) -> RedactionResult:
        """Scan text for MENA PII and secrets, redact spans, and log audit trail."""
        active_mode = (
            self.default_mode
            if mode is None
            else (mode if isinstance(mode, RedactionMode) else RedactionMode(mode.lower()))
        )

        # Collect candidate spans as (start, end, entity_type, confidence, raw_value)
        candidates: list[tuple[int, int, str, float, str]] = []

        # 1. API keys & tokens (highest priority)
        for pattern in _API_KEY_PATTERNS:
            for match in pattern.finditer(text):
                candidates.append((match.start(), match.end(), "API_KEY", 0.99, match.group(0)))

        # 2. IBAN (ISO 13616 Mod-97 validated)
        for match in _IBAN_RE.finditer(text):
            val = match.group(0)
            if is_valid_iban(val):
                candidates.append((match.start(), match.end(), "IBAN", 0.99, val))

        # 3. Email addresses
        for match in _EMAIL_RE.finditer(text):
            candidates.append((match.start(), match.end(), "EMAIL", 0.98, match.group(0)))

        # 4. Egyptian 14-digit National ID
        for match in _EG_ID_RE.finditer(text):
            val = match.group(0)
            if is_valid_egyptian_national_id(val):
                candidates.append((match.start(), match.end(), "EG_NATIONAL_ID", 0.98, val))

        # 5. Payment Card (Luhn validated)
        for match in _CREDIT_CARD_RE.finditer(text):
            val = match.group(0)
            digits = re.sub(r"[\s\-]", "", val)
            if 13 <= len(digits) <= 19 and _luhn_check(digits):
                candidates.append((match.start(), match.end(), "CREDIT_CARD", 0.96, val))

        # 6. MENA Phone numbers
        for match in _PHONE_RE.finditer(text):
            val = match.group(0)
            digits = normalize_digits(re.sub(r"[^\d٠-٩]", "", val))
            if 10 <= len(digits) <= 14:
                candidates.append((match.start(), match.end(), "PHONE", 0.93, val))

        # 7. Saudi National ID (1...) & Iqama (2...) (Luhn validated)
        for match in _SA_ID_RE.finditer(text):
            val = match.group(0)
            if is_valid_saudi_id_or_iqama(val):
                norm_first = normalize_digits(val)[0]
                etype = "SA_NATIONAL_ID" if norm_first == "1" else "SA_IQAMA"
                candidates.append((match.start(), match.end(), etype, 0.97, val))

        # Deduplicate overlapping spans: prefer earlier start, higher priority/longer span
        priority = {
            "API_KEY": 1,
            "IBAN": 2,
            "EMAIL": 3,
            "EG_NATIONAL_ID": 4,
            "CREDIT_CARD": 5,
            "PHONE": 6,
            "SA_NATIONAL_ID": 7,
            "SA_IQAMA": 7,
        }
        candidates.sort(key=lambda item: (item[0], priority.get(item[2], 99), -(item[1] - item[0])))

        accepted: list[tuple[int, int, str, float, str]] = []
        last_end = -1
        for span in candidates:
            if span[0] >= last_end:
                accepted.append(span)
                last_end = span[1]

        active_vault_id: str | None = None
        vault_map: dict[str, str] | None = None
        if active_mode == RedactionMode.REVERSIBLE and accepted:
            active_vault_id = vault_id or f"vault-{uuid.uuid4().hex[:12]}"
            with self._lock:
                vault_map = self._vaults.setdefault(active_vault_id, {})

        # Build redacted text
        parts: list[str] = []
        detections: list[PIIDetection] = []
        cursor = 0
        seq_counter: dict[str, int] = {}

        for start, end, etype, conf, raw_val in accepted:
            parts.append(text[cursor:start])
            if active_mode == RedactionMode.REVERSIBLE and vault_map is not None:
                # Reuse token if exact same value already stored in this vault
                existing_token = None
                for tok, stored in vault_map.items():
                    if stored == raw_val:
                        existing_token = tok
                        break
                if existing_token is not None:
                    replacement = existing_token
                else:
                    seq_counter[etype] = seq_counter.get(etype, 0) + 1
                    idx = len(vault_map) + 1
                    replacement = f"[[PII:{etype}:{idx:04d}]]"
                    with self._lock:
                        vault_map[replacement] = raw_val
            else:
                replacement = f"[REDACTED:{etype}]"

            parts.append(replacement)
            detections.append(
                PIIDetection(
                    entity_type=etype,
                    start=start,
                    end=end,
                    replacement=replacement,
                    confidence=conf,
                    masked_preview=_mask_preview(raw_val),
                )
            )
            cursor = end

        parts.append(text[cursor:])
        redacted_text = "".join(parts)

        result = RedactionResult(
            redacted_text=redacted_text,
            detections=detections,
            mode=active_mode.value,
            vault_id=active_vault_id,
            had_pii=bool(detections),
        )

        if record_audit and (detections or event_type != "pii_scan"):
            self.log_event(
                event_type=event_type,
                actor_role=actor_role,
                department=department,
                pii_detected=result.had_pii,
                entity_counts=result.entity_counts,
                mode=active_mode.value,
                raw_text_for_hash=text,
                details=details or {},
            )

        return result

    def restore(self, redacted_text: str, vault_id: str, actor_role: str = "system") -> str:
        """Rehydrate reversible PII tokens from a vault_id and record an audit event."""
        with self._lock:
            vault_map = self._vaults.get(vault_id)
            if not vault_map:
                raise KeyError(f"Unknown or expired PII vault_id: {vault_id}")
            restored = redacted_text
            restored_count = 0
            for token, original in vault_map.items():
                if token in restored:
                    restored = restored.replace(token, original)
                    restored_count += 1

        self.log_event(
            event_type="pii_restore",
            actor_role=actor_role,
            department="vault",
            pii_detected=restored_count > 0,
            entity_counts={"RESTORED_TOKENS": restored_count},
            mode=RedactionMode.REVERSIBLE.value,
            raw_text_for_hash=redacted_text,
            details={"vault_id": vault_id},
        )
        return restored

    def log_event(
        self,
        *,
        event_type: str,
        actor_role: str,
        department: str,
        pii_detected: bool = False,
        entity_counts: dict[str, int] | None = None,
        mode: str = "irreversible",
        raw_text_for_hash: str = "",
        details: dict[str, Any] | None = None,
    ) -> AuditEntry:
        """Append a structured compliance event to the in-memory & optional JSONL audit trail."""
        digest = hashlib.sha256(raw_text_for_hash.encode("utf-8", errors="ignore")).hexdigest()[:16]
        entry = AuditEntry(
            audit_id=f"aud-{uuid.uuid4().hex[:12]}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=event_type,
            actor_role=actor_role,
            department=department,
            pii_detected=pii_detected,
            entity_counts=dict(entity_counts or {}),
            mode=mode,
            input_sha256=digest,
            details=dict(details or {}),
        )
        with self._lock:
            self._audit_log.append(entry)
            if len(self._audit_log) > self.max_audit_entries:
                self._audit_log = self._audit_log[-self.max_audit_entries :]
            if self.audit_log_path is not None:
                self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.audit_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        return entry

    def get_audit_log(self, limit: int = 100, event_type: str | None = None) -> list[dict[str, Any]]:
        """Return most recent audit entries (newest first)."""
        with self._lock:
            entries = self._audit_log
            if event_type:
                entries = [e for e in entries if e.event_type == event_type]
            return [e.to_dict() for e in reversed(entries[-limit:])]

    def summary_stats(self) -> dict[str, Any]:
        """Return aggregate PII & audit telemetry."""
        with self._lock:
            total_events = len(self._audit_log)
            pii_events = sum(1 for e in self._audit_log if e.pii_detected)
            by_entity: dict[str, int] = {}
            by_event: dict[str, int] = {}
            for entry in self._audit_log:
                by_event[entry.event_type] = by_event.get(entry.event_type, 0) + 1
                for k, v in entry.entity_counts.items():
                    by_entity[k] = by_entity.get(k, 0) + v
            return {
                "total_audit_events": total_events,
                "pii_redaction_events": pii_events,
                "active_reversible_vaults": len(self._vaults),
                "redacted_entities_by_type": by_entity,
                "events_by_type": by_event,
            }
