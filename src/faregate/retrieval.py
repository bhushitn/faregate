"""Embedding index and retrieval over the knowledge corpus.

Model: BAAI/bge-small-en-v1.5 (local, CPU-friendly, 384-dim). Exact cosine
search over normalized vectors in numpy — at corpus scale (thousands of
chunks) exact search is milliseconds and has perfect recall by definition
(ADR 0001 D4).

Complexity: index build O(n) embeddings; query O(n * d) dot products.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from typing import TYPE_CHECKING

import numpy as np

from faregate.chunking import Chunk, chunk_markdown
from faregate.corpus import SnapshotStore

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

LEXICAL_WEIGHT = 0.5

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# bge models recommend a query instruction prefix for retrieval.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _model() -> "SentenceTransformer":
    from sentence_transformers import SentenceTransformer

    model: SentenceTransformer = SentenceTransformer(MODEL_NAME)
    return model


def build_index(store: SnapshotStore, out_dir: Path) -> int:
    """Chunk every latest snapshot, embed, and persist the index."""
    chunks: list[Chunk] = []
    for rec in store.latest_records():
        text = store.read(rec).decode("utf-8", errors="replace")
        chunks.extend(chunk_markdown(text, rec.url, rec.provider))

    model = _model()
    vectors = model.encode(
        [c.embed_text for c in chunks], normalize_embeddings=True, show_progress_bar=False
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "vectors.npy", np.asarray(vectors, dtype=np.float32))
    with (out_dir / "chunks.jsonl").open("w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")
    meta = {"model": MODEL_NAME, "knowledge_version": store.knowledge_version(),
            "knowledge_as_of": store.knowledge_as_of(), "n_chunks": len(chunks)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return len(chunks)


class Index:
    """Loaded retrieval index."""

    def __init__(self, index_dir: Path) -> None:
        self.vectors = np.load(index_dir / "vectors.npy")
        self.chunks = [
            Chunk(**json.loads(line))
            for line in (index_dir / "chunks.jsonl").read_text().splitlines()
        ]
        self.meta = json.loads((index_dir / "meta.json").read_text())
        self._model: SentenceTransformer | None = None

    def search(self, query: str, k: int = 3) -> list[tuple[float, Chunk]]:
        """Dense retrieval with a lexical re-rank.

        The retrieval eval showed pure dense scores confuse providers (a
        query about grok context windows retrieves Anthropic's context
        window doc) and drown exact terms like model IDs. Re-ranking the
        dense top candidates with query-term overlap fixes both without a
        new dependency. Weight chosen on the labeled eval set (small; treat
        as a dev set, see docs).
        """
        if self._model is None:
            self._model = _model()
        q = self._model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        dense = self.vectors @ q
        pool = np.argsort(-dense)[: max(50, k)]
        terms = {t for t in re.findall(r"[a-z0-9.\-]{3,}", query.lower())}
        # Terms carrying digits (model IDs, prices, versions) are rare and
        # discriminative; weight them double as a cheap IDF proxy.
        weights = {t: 2.0 if any(ch.isdigit() for ch in t) else 1.0 for t in terms}
        total_w = sum(weights.values()) or 1.0
        rescored: list[tuple[float, Chunk]] = []
        for i in pool:
            chunk = self.chunks[i]
            hay = (chunk.heading_path + "\n" + chunk.text).lower()
            overlap = sum(w for t, w in weights.items() if t in hay) / total_w
            rescored.append((float(dense[i]) + LEXICAL_WEIGHT * overlap, chunk))
        rescored.sort(key=lambda pair: -pair[0])
        return rescored[:k]
