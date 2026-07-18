"""Structure-aware markdown chunking.

Splits on headings, keeps markdown tables intact as atomic blocks (pricing
facts live in tables; a table split mid-row is unanswerable), and prefixes
every chunk with its heading path so retrieval sees section context without
sliding-window overlap.

Complexity: O(n) in document lines, O(1) extra space per chunk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TARGET_CHARS = 1600  # ~400 tokens
MAX_CHARS = 3200

# MDX/HTML tags (Tooltip, Note, img) carry no pricing facts but dilute
# embeddings badly in wide comparison tables.
_TAG_RE = re.compile(r"<[^>\n]{1,200}>")


@dataclass(frozen=True)
class Chunk:
    doc_url: str
    provider: str
    heading_path: str
    text: str

    @property
    def embed_text(self) -> str:
        return f"{self.heading_path}\n{self.text}" if self.heading_path else self.text


def _blocks(lines: list[str]) -> list[str]:
    """Group lines into atomic blocks: table rows never split, prose splits on blanks."""
    blocks: list[str] = []
    buf: list[str] = []
    in_table = False

    def emit() -> None:
        if buf and any(s.strip() for s in buf):
            blocks.append("\n".join(buf).strip())

    for line in lines:
        is_table_line = line.lstrip().startswith("|")
        if is_table_line != in_table or (not line.strip() and not in_table):
            emit()
            buf = []
            in_table = is_table_line
        buf.append(line)
    emit()
    return blocks


def chunk_markdown(text: str, doc_url: str, provider: str) -> list[Chunk]:
    """Chunk a markdown document into retrieval units."""
    text = _TAG_RE.sub(" ", text).replace("\xa0", " ")
    chunks: list[Chunk] = []
    heading_stack: list[tuple[int, str]] = []
    section_lines: list[str] = []

    def flush() -> None:
        if not section_lines:
            return
        path = " > ".join(h for _, h in heading_stack)
        blocks = _blocks(section_lines)
        buf = ""
        for block in blocks:
            if buf and len(buf) + len(block) > (MAX_CHARS if "|" in block else TARGET_CHARS):
                chunks.append(Chunk(doc_url, provider, path, buf.strip()))
                buf = ""
            buf += block + "\n\n"
        if buf.strip():
            chunks.append(Chunk(doc_url, provider, path, buf.strip()))
        section_lines.clear()

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            title = line.lstrip("#").strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
        else:
            section_lines.append(line)
    flush()
    return [c for c in chunks if len(c.text) > 40]
