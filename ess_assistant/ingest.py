"""Load PDF, Markdown and text documents and split them into retrievable chunks."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from .models import Chunk

log = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".md", ".txt"}
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


def iter_documents(data_dir: Path) -> Iterator[tuple[str, str, int | None]]:
    """Yield ``(source, text, page)`` tuples. PDFs yield one tuple per page."""
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or path.name.lower() == "readme.md":
            continue
        source = path.relative_to(data_dir).as_posix()
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            for i, page in enumerate(PdfReader(path).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    yield source, text, i
        else:
            yield source, path.read_text(encoding="utf-8"), None


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown into ``(heading path, body)`` sections. Plain text is one section."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [("", text)]
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("", preamble))
    for i, m in enumerate(matches):
        level, title = len(m.group(1)), m.group(2).strip()
        stack = [(lvl, t) for lvl, t in stack if lvl < level] + [(level, title)]
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        if body:
            sections.append((" > ".join(t for _, t in stack), body))
    return sections


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Greedy splitter that prefers paragraph, then line, then sentence, then word boundaries."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    for sep in ("\n\n", "\n", ". ", " "):
        parts = text.split(sep)
        if len(parts) > 1:
            break
    else:
        return [text[i : i + size] for i in range(0, len(text), size - overlap)]

    chunks: list[str] = []
    current = ""
    for part in parts:
        piece = part if not current else current + sep + part
        if len(piece) <= size:
            current = piece
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail + sep + part) if tail and len(tail + sep + part) <= size else part
        else:
            current = part
        if len(current) > size:
            chunks.extend(split_text(current, size, overlap))
            current = ""
    if current.strip():
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


def chunk_documents(
    docs: Iterable[tuple[str, str, int | None]], size: int = 800, overlap: int = 120
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, text, page in docs:
        for section, body in split_sections(text):
            for piece in split_text(body, size, overlap):
                # Prefix the section path so both BM25 and embeddings see the heading context.
                content = f"{section}\n{piece}" if section else piece
                digest = hashlib.sha1(f"{source}|{page}|{content}".encode()).hexdigest()[:16]
                chunks.append(Chunk(id=digest, text=content, source=source, section=section, page=page))
    log.info("Created %d chunks", len(chunks))
    return chunks


def load_chunks(data_dir: Path, size: int = 800, overlap: int = 120) -> list[Chunk]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    return chunk_documents(iter_documents(data_dir), size, overlap)
