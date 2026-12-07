"""Read PDFs into pages, and split pages into overlapping chunks that never cross a page (so every chunk has one
page number to cite)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Page:
    source: str      # file name, e.g. "handbook.pdf"
    page: int        # 1-based
    text: str


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    text: str


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "")                       # soft hyphens
    text = re.sub(r"-\n(?=[a-z])", "", text)                 # words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def load_pdf(path: str | Path) -> list[Page]:
    path = Path(path)
    reader = PdfReader(str(path))
    pages = []
    for i, p in enumerate(reader.pages, 1):
        text = _clean(p.extract_text() or "")
        if text:
            pages.append(Page(path.name, i, text))
    return pages


def chunk_pages(pages: list[Page], size: int = 500, overlap: int = 100) -> list[Chunk]:
    """Greedy sentence packing up to `size` characters, carrying ~`overlap` characters into the next chunk."""
    chunks = []
    for pg in pages:
        sentences = re.split(r"(?<=[.!?])\s+", pg.text)
        cur = ""
        for s in sentences:
            if cur and len(cur) + 1 + len(s) > size:
                chunks.append(Chunk(pg.source, pg.page, cur))
                tail = cur[-overlap:]
                cur = (tail[tail.find(" ") + 1:] if " " in tail else tail) + " " + s
            else:
                cur = f"{cur} {s}".strip()
            while len(cur) > size * 1.5:                    # a single very long "sentence" (tables, lists)
                chunks.append(Chunk(pg.source, pg.page, cur[:size]))
                cur = cur[size - overlap:]
        if cur:
            chunks.append(Chunk(pg.source, pg.page, cur))
    return chunks
