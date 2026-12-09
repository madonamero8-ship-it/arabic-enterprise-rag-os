"""Structure-Aware Bilingual Document Chunker & Ingestion Pipeline.

Supports Markdown (.md), Plain Text (.txt), CSV (.csv), JSON (.json),
and optional PDF (.pdf via pypdf when installed). Preserves document IDs,
department RBAC tags, section heading hierarchies, page numbers, and exact
line/character offsets for audit-grade citations.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .arabic_nlp import detect_language

VALID_DEPARTMENTS: frozenset[str] = frozenset(
    {"hr", "legal", "finance", "engineering", "executive", "public"}
)

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass
class DocumentChunk:
    """Single retrievable enterprise document chunk with full provenance."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    title: str
    department: str
    source_path: str
    source_format: str
    section_heading: str
    page_number: int
    line_start: int
    line_end: int
    char_start: int
    char_end: int
    language: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation_tag(self) -> str:
        return f"[{self.doc_id}#{self.chunk_index}]"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["citation_tag"] = self.citation_tag
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentChunk":
        payload = dict(data)
        payload.pop("citation_tag", None)
        return cls(**payload)


@dataclass
class IngestedDocument:
    """Metadata summary and produced chunks for an ingested document."""

    doc_id: str
    title: str
    department: str
    source_path: str
    source_format: str
    language: str
    total_chars: int
    total_lines: int
    chunks: list[DocumentChunk]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "department": self.department,
            "source_path": self.source_path,
            "source_format": self.source_format,
            "language": self.language,
            "total_chars": self.total_chars,
            "total_lines": self.total_lines,
            "chunk_count": len(self.chunks),
            "metadata": self.metadata,
        }


def _slugify_doc_id(raw: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_\-]+", "-", raw.strip().lower()).strip("-")
    if not slug:
        slug = f"doc-{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:8]}"
    return slug[:64]


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str, int]:
    """Parse lightweight YAML-like key: value frontmatter from Markdown files.

    Returns (metadata_dict, body_without_frontmatter, line_offset).
    """
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text, 0
    fm_block = match.group(1)
    body = text[match.end() :]
    line_offset = text[: match.end()].count("\n")
    meta: dict[str, str] = {}
    for line in fm_block.splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            key_clean = key.strip().lower()
            val_clean = val.strip().strip("'\"")
            if key_clean:
                meta[key_clean] = val_clean
    return meta, body, line_offset


def _infer_department(name: str, fallback: str = "public") -> str:
    low = name.lower()
    if any(k in low for k in ("hr", "labor", "payroll", "employee", "onboarding")):
        return "hr"
    if any(k in low for k in ("finance", "zatca", "tax", "invoice", "vat", "accounting")):
        return "finance"
    if any(k in low for k in ("legal", "security", "governance", "compliance", "contract", "privacy")):
        return "legal"
    if any(k in low for k in ("manufactur", "sop", "engineering", "quality", "factory", "plant", "elaraby")):
        return "engineering"
    if any(k in low for k in ("executive", "board", "supply_chain", "supply-chain", "vendor", "sla", "strategy")):
        return "executive"
    return fallback


class DocumentChunker:
    """Structure-aware chunker preserving sections, line numbers, pages, and RBAC tags."""

    def __init__(
        self,
        chunk_size: int = 650,
        chunk_overlap: int = 120,
        min_chunk_chars: int = 40,
    ) -> None:
        if chunk_size < 100:
            raise ValueError("chunk_size must be >= 100")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_chars = min_chunk_chars

    def ingest_file(
        self,
        path: Path | str,
        *,
        department: str | None = None,
        doc_id: str | None = None,
        title: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> IngestedDocument:
        """Read and chunk a local file (.md, .txt, .csv, .json, or .pdf with pypdf)."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Document file not found: {file_path}")
        suffix = file_path.suffix.lower().lstrip(".")
        if suffix not in {"md", "markdown", "txt", "csv", "json", "pdf"}:
            raise ValueError(f"Unsupported file format '.{suffix}' for {file_path.name}")

        if suffix == "pdf":
            return self._ingest_pdf(
                file_path,
                department=department,
                doc_id=doc_id,
                title=title,
                extra_metadata=extra_metadata,
            )

        raw_text = file_path.read_text(encoding="utf-8")
        fmt = "md" if suffix in {"md", "markdown"} else suffix
        return self.ingest_text(
            raw_text,
            doc_id=doc_id or _slugify_doc_id(file_path.stem),
            title=title or file_path.stem.replace("_", " ").replace("-", " ").title(),
            department=department or _infer_department(file_path.name),
            source_format=fmt,
            source_path=str(file_path),
            extra_metadata=extra_metadata,
        )

    def ingest_text(
        self,
        content: str,
        *,
        doc_id: str,
        title: str | None = None,
        department: str = "public",
        source_format: str = "md",
        source_path: str = "<memory>",
        extra_metadata: dict[str, Any] | None = None,
    ) -> IngestedDocument:
        """Ingest in-memory text in .md, .txt, .csv, or .json format."""
        fmt = source_format.lower().lstrip(".")
        if fmt == "markdown":
            fmt = "md"
        if fmt not in {"md", "txt", "csv", "json"}:
            raise ValueError(f"Unsupported source_format '{source_format}'")

        meta: dict[str, Any] = dict(extra_metadata or {})
        body = content
        line_offset = 0

        if fmt == "md":
            fm, body, line_offset = _parse_frontmatter(content)
            if fm:
                meta.update(fm)
                if "doc_id" in fm and (not doc_id or doc_id == _slugify_doc_id(Path(source_path).stem)):
                    doc_id = _slugify_doc_id(fm["doc_id"])
                if "title" in fm and (not title or source_path != "<memory>"):
                    title = fm["title"]
                if "department" in fm and fm["department"].lower() in VALID_DEPARTMENTS:
                    department = fm["department"].lower()

        clean_doc_id = _slugify_doc_id(doc_id)
        dept = department.strip().lower()
        if dept not in VALID_DEPARTMENTS:
            raise ValueError(
                f"Invalid department '{department}'. Allowed: {sorted(VALID_DEPARTMENTS)}"
            )
        clean_title = title or clean_doc_id

        if fmt == "md":
            raw_sections = self._split_markdown_sections(body, line_offset)
        elif fmt == "csv":
            raw_sections = self._split_csv_sections(body)
        elif fmt == "json":
            raw_sections = self._split_json_sections(body)
        else:
            raw_sections = self._split_text_sections(body)

        chunks: list[DocumentChunk] = []
        char_cursor = 0
        chunk_idx = 0

        for heading, sec_text, line_start, line_end, page_num in raw_sections:
            sub_chunks = self._window_section(sec_text, line_start, line_end)
            for sub_text, sub_lstart, sub_lend in sub_chunks:
                cleaned = sub_text.strip()
                if len(cleaned) < self.min_chunk_chars and len(raw_sections) > 1:
                    continue
                if not cleaned:
                    continue
                found_pos = content.find(cleaned[:40], max(0, char_cursor - self.chunk_overlap))
                c_start = found_pos if found_pos >= 0 else char_cursor
                c_end = c_start + len(cleaned)
                char_cursor = max(char_cursor, c_end)

                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{clean_doc_id}#{chunk_idx}",
                        doc_id=clean_doc_id,
                        chunk_index=chunk_idx,
                        title=clean_title,
                        department=dept,
                        source_path=source_path,
                        source_format=fmt,
                        section_heading=heading or clean_title,
                        page_number=page_num,
                        line_start=sub_lstart,
                        line_end=sub_lend,
                        char_start=c_start,
                        char_end=c_end,
                        language=detect_language(cleaned),
                        text=cleaned,
                        metadata=dict(meta),
                    )
                )
                chunk_idx += 1

        # Guarantee at least one chunk if non-empty content was supplied
        if not chunks and body.strip():
            cleaned = body.strip()
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{clean_doc_id}#0",
                    doc_id=clean_doc_id,
                    chunk_index=0,
                    title=clean_title,
                    department=dept,
                    source_path=source_path,
                    source_format=fmt,
                    section_heading=clean_title,
                    page_number=1,
                    line_start=1 + line_offset,
                    line_end=content.count("\n") + 1,
                    char_start=0,
                    char_end=len(cleaned),
                    language=detect_language(cleaned),
                    text=cleaned,
                    metadata=dict(meta),
                )
            )

        return IngestedDocument(
            doc_id=clean_doc_id,
            title=clean_title,
            department=dept,
            source_path=source_path,
            source_format=fmt,
            language=detect_language(body),
            total_chars=len(content),
            total_lines=content.count("\n") + 1,
            chunks=chunks,
            metadata=meta,
        )

    def _ingest_pdf(
        self,
        file_path: Path,
        *,
        department: str | None,
        doc_id: str | None,
        title: str | None,
        extra_metadata: dict[str, Any] | None,
    ) -> IngestedDocument:
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "PDF ingestion requires optional dependency 'pypdf'. "
                "Install it via `pip install pypdf`."
            ) from exc

        reader = PdfReader(str(file_path))
        clean_doc_id = _slugify_doc_id(doc_id or file_path.stem)
        dept = (department or _infer_department(file_path.name)).strip().lower()
        if dept not in VALID_DEPARTMENTS:
            raise ValueError(f"Invalid department '{dept}'")
        clean_title = title or file_path.stem.replace("_", " ").title()
        meta = dict(extra_metadata or {})
        meta["pdf_pages"] = len(reader.pages)

        chunks: list[DocumentChunk] = []
        chunk_idx = 0
        total_chars = 0
        total_lines = 0
        all_text_parts: list[str] = []

        for page_num, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if not page_text:
                continue
            all_text_parts.append(page_text)
            page_lines = page_text.count("\n") + 1
            for sub_text, lstart, lend in self._window_section(page_text, 1, page_lines):
                cleaned = sub_text.strip()
                if not cleaned:
                    continue
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{clean_doc_id}#{chunk_idx}",
                        doc_id=clean_doc_id,
                        chunk_index=chunk_idx,
                        title=clean_title,
                        department=dept,
                        source_path=str(file_path),
                        source_format="pdf",
                        section_heading=f"{clean_title} — Page {page_num}",
                        page_number=page_num,
                        line_start=lstart,
                        line_end=lend,
                        char_start=total_chars,
                        char_end=total_chars + len(cleaned),
                        language=detect_language(cleaned),
                        text=cleaned,
                        metadata=dict(meta),
                    )
                )
                chunk_idx += 1
                total_chars += len(cleaned)
            total_lines += page_lines

        return IngestedDocument(
            doc_id=clean_doc_id,
            title=clean_title,
            department=dept,
            source_path=str(file_path),
            source_format="pdf",
            language=detect_language("\n".join(all_text_parts)),
            total_chars=total_chars,
            total_lines=total_lines,
            chunks=chunks,
            metadata=meta,
        )

    def _split_markdown_sections(
        self, body: str, line_offset: int
    ) -> list[tuple[str, str, int, int, int]]:
        lines = body.splitlines()
        sections: list[tuple[str, str, int, int, int]] = []
        heading_stack: list[tuple[int, str]] = []
        buf: list[str] = []
        sec_start = 1 + line_offset

        def flush(end_line: int) -> None:
            text = "\n".join(buf).strip()
            if text:
                breadcrumb = " > ".join(h for _, h in heading_stack) if heading_stack else "Overview"
                page = max(1, (sec_start // 45) + 1)
                sections.append((breadcrumb, text, sec_start, end_line, page))

        for idx, line in enumerate(lines, start=1 + line_offset):
            m = _MD_HEADING_RE.match(line)
            if m:
                flush(idx - 1)
                buf = []
                level = len(m.group(1))
                heading_title = m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_title))
                sec_start = idx
                buf.append(line)
            else:
                if not buf and not line.strip():
                    sec_start = idx + 1
                    continue
                buf.append(line)

        flush(len(lines) + line_offset)
        return sections

    def _split_text_sections(self, body: str) -> list[tuple[str, str, int, int, int]]:
        lines = body.splitlines()
        sections: list[tuple[str, str, int, int, int]] = []
        buf: list[str] = []
        start_line = 1
        sec_idx = 1

        for idx, line in enumerate(lines, start=1):
            if not line.strip() and buf and sum(len(x) for x in buf) >= self.chunk_size // 2:
                text = "\n".join(buf).strip()
                sections.append((f"Section {sec_idx}", text, start_line, idx - 1, max(1, (start_line // 45) + 1)))
                sec_idx += 1
                buf = []
                start_line = idx + 1
            else:
                if not buf and not line.strip():
                    start_line = idx + 1
                    continue
                buf.append(line)

        if buf:
            text = "\n".join(buf).strip()
            if text:
                sections.append((f"Section {sec_idx}", text, start_line, len(lines), max(1, (start_line // 45) + 1)))
        return sections

    def _split_csv_sections(self, body: str) -> list[tuple[str, str, int, int, int]]:
        reader = csv.DictReader(io.StringIO(body))
        rows = list(reader)
        if not rows:
            return [("CSV Table", body.strip(), 1, body.count("\n") + 1, 1)]

        sections: list[tuple[str, str, int, int, int]] = []
        batch_lines: list[str] = []
        batch_start_row = 2
        char_len = 0

        for row_num, row in enumerate(rows, start=2):
            kv = " | ".join(f"{k.strip()}: {(v or '').strip()}" for k, v in row.items() if k)
            if batch_lines and char_len + len(kv) > self.chunk_size:
                sections.append(
                    (
                        f"CSV Rows {batch_start_row}-{row_num - 1}",
                        "\n".join(batch_lines),
                        batch_start_row,
                        row_num - 1,
                        1,
                    )
                )
                batch_lines = []
                batch_start_row = row_num
                char_len = 0
            batch_lines.append(kv)
            char_len += len(kv) + 1

        if batch_lines:
            sections.append(
                (
                    f"CSV Rows {batch_start_row}-{len(rows) + 1}",
                    "\n".join(batch_lines),
                    batch_start_row,
                    len(rows) + 1,
                    1,
                )
            )
        return sections

    def _split_json_sections(self, body: str) -> list[tuple[str, str, int, int, int]]:
        parsed = json.loads(body)
        total_lines = body.count("\n") + 1
        sections: list[tuple[str, str, int, int, int]] = []

        if isinstance(parsed, list):
            for idx, item in enumerate(parsed):
                label = f"Record #{idx + 1}"
                if isinstance(item, dict):
                    heading = str(item.get("title") or item.get("name") or item.get("id") or label)
                    formatted = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}" for k, v in item.items())
                else:
                    heading = label
                    formatted = str(item)
                sections.append((heading, formatted, 1, total_lines, 1))
        elif isinstance(parsed, dict):
            for key, val in parsed.items():
                if isinstance(val, (dict, list)):
                    formatted = json.dumps(val, ensure_ascii=False, indent=2)
                else:
                    formatted = f"{key}: {val}"
                sections.append((str(key), formatted, 1, total_lines, 1))
        else:
            sections.append(("JSON Document", str(parsed), 1, total_lines, 1))
        return sections

    def _window_section(
        self, text: str, line_start: int, line_end: int
    ) -> list[tuple[str, int, int]]:
        """Split oversized section into overlapping windows along line/paragraph boundaries."""
        if len(text) <= self.chunk_size:
            return [(text, line_start, line_end)]

        lines = text.splitlines()
        if len(lines) == 1:
            # Single very long line -> split by words with overlap
            words = text.split()
            out: list[tuple[str, int, int]] = []
            cur: list[str] = []
            cur_len = 0
            for w in words:
                if cur and cur_len + len(w) + 1 > self.chunk_size:
                    out.append((" ".join(cur), line_start, line_end))
                    # keep tail overlap words
                    tail: list[str] = []
                    t_len = 0
                    for prev_w in reversed(cur):
                        if t_len + len(prev_w) + 1 > self.chunk_overlap:
                            break
                        tail.append(prev_w)
                        t_len += len(prev_w) + 1
                    cur = list(reversed(tail))
                    cur_len = sum(len(x) + 1 for x in cur)
                cur.append(w)
                cur_len += len(w) + 1
            if cur:
                out.append((" ".join(cur), line_start, line_end))
            return out

        windows: list[tuple[str, int, int]] = []
        idx = 0
        n = len(lines)
        while idx < n:
            cur_lines: list[str] = []
            cur_chars = 0
            win_start = idx
            while idx < n:
                candidate = lines[idx]
                if cur_lines and cur_chars + len(candidate) + 1 > self.chunk_size:
                    break
                cur_lines.append(candidate)
                cur_chars += len(candidate) + 1
                idx += 1

            win_end = idx - 1
            windows.append(
                (
                    "\n".join(cur_lines),
                    line_start + win_start,
                    min(line_end, line_start + win_end),
                )
            )
            if idx >= n:
                break

            # Step backward by chunk_overlap characters to preserve cross-boundary context
            overlap_chars = 0
            back_steps = 0
            for rev_line in reversed(cur_lines):
                if overlap_chars + len(rev_line) > self.chunk_overlap:
                    break
                overlap_chars += len(rev_line) + 1
                back_steps += 1
            if back_steps > 0 and idx - back_steps > win_start:
                idx -= back_steps

        return windows
