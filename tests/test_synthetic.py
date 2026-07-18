"""Generator determinism and injected ground-truth patterns."""

import json
from pathlib import Path

from faregate.synthetic import generate


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_deterministic(tmp_path: Path) -> None:
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    assert generate(a, n_days=2) == generate(b, n_days=2)
    assert a.read_text() == b.read_text()


def test_injected_patterns_present(tmp_path: Path) -> None:
    path = tmp_path / "logs.jsonl"
    generate(path, n_days=3)
    rows = _rows(path)
    assert any(r["team"] == "support" and r["task"] == "classification"
               and r["model"] == "claude-opus-4-8" for r in rows)  # frontier-on-trivial
    assert any(r["batchable"] and r["api_mode"] == "realtime" for r in rows)
    assert any(r["system_prompt_tokens"] >= 12000 and r["cached_read_tokens"] == 0
               for r in rows)  # missing caching
    assert any(r["status"] == "error" for r in rows)  # retry storms
    chat = [r for r in rows if r["task"] == "chat"]
    assert max(r["prompt_tokens"] for r in chat) > 12000  # context bloat
