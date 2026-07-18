"""Chunking: tables stay atomic, heading paths attach, sizes bounded."""

from faregate.chunking import chunk_markdown

DOC = """# Pricing

## Models

Some intro prose about model pricing that is long enough to survive the
minimum chunk filter in the chunker implementation.

| Model | Input | Output |
|-------|-------|--------|
| alpha | $1.00 | $5.00  |
| beta  | $2.00 | $10.00 |

## Notes

Batch processing gets a 50 percent discount on both input and output tokens
for asynchronous workloads that can wait for results.
"""


def test_table_stays_in_one_chunk() -> None:
    chunks = chunk_markdown(DOC, "https://x.test/p.md", "x")
    table_chunks = [c for c in chunks if "| alpha |" in c.text]
    assert len(table_chunks) == 1
    assert "| beta " in table_chunks[0].text  # both rows together


def test_heading_path_attached() -> None:
    chunks = chunk_markdown(DOC, "https://x.test/p.md", "x")
    notes = next(c for c in chunks if "Batch processing" in c.text)
    assert notes.heading_path == "Pricing > Notes"


def test_long_sections_split() -> None:
    long_doc = "# H\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 80 for i in range(20))
    chunks = chunk_markdown(long_doc, "https://x.test/l.md", "x")
    assert len(chunks) > 1
    assert all(len(c.text) <= 3600 for c in chunks)
