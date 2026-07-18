"""Append-only, content-addressed knowledge corpus.

Layout under a store root:
    raw/<domain>/<UTC-timestamp>_<sha12>.<ext>   raw snapshot bytes
    manifest.jsonl                               one line per ingest event

The manifest is append-only. A knowledge version is the sha256 of the
manifest bytes at a point in time, so any recommendation can cite the exact
corpus state that produced it and be replayed against it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from faregate.client import FetchClient


@dataclass(frozen=True)
class SnapshotRecord:
    """One manifest line: a single ingest event for one URL."""

    ingested_at: str
    url: str
    provider: str
    sha256: str
    path: str
    n_bytes: int
    changed: bool


class SnapshotStore:
    """Filesystem snapshot store. See ADR 0001 D3 and D7.

    Dedup on save is O(n) over manifest lines at load, O(1) per save
    thereafter (dict keyed by URL). Space is O(total unique content).
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.jsonl"
        self._latest: dict[str, SnapshotRecord] = {}
        if self.manifest_path.exists():
            for line in self.manifest_path.read_text().splitlines():
                rec = SnapshotRecord(**json.loads(line))
                self._latest[rec.url] = rec

    def save(self, url: str, provider: str, content: bytes, ext: str = "md") -> SnapshotRecord:
        """Store a snapshot and append a manifest event.

        If content is byte-identical to the latest snapshot for this URL, no
        new blob is written; a manifest event with changed=False is appended
        so the check itself is auditable.
        """
        sha = hashlib.sha256(content).hexdigest()
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        prev = self._latest.get(url)
        changed = prev is None or prev.sha256 != sha

        if changed:
            domain = urlparse(url).netloc
            rel = f"raw/{domain}/{now}_{sha[:12]}.{ext}"
            blob = self.root / rel
            blob.parent.mkdir(parents=True, exist_ok=True)
            blob.write_bytes(content)
        else:
            assert prev is not None
            rel = prev.path

        rec = SnapshotRecord(
            ingested_at=now,
            url=url,
            provider=provider,
            sha256=sha,
            path=rel,
            n_bytes=len(content),
            changed=changed,
        )
        with self.manifest_path.open("a") as f:
            f.write(json.dumps(asdict(rec)) + "\n")
        self._latest[url] = rec
        return rec

    def latest(self, url: str) -> SnapshotRecord | None:
        return self._latest.get(url)

    def latest_records(self) -> list[SnapshotRecord]:
        return list(self._latest.values())

    def read(self, rec: SnapshotRecord) -> bytes:
        return (self.root / rec.path).read_bytes()

    def knowledge_version(self) -> str:
        """Hash of the full manifest: the citable corpus state identifier."""
        if not self.manifest_path.exists():
            return "empty"
        return hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()[:12]

    def knowledge_as_of(self) -> str | None:
        """Most recent ingest timestamp, for 'knowledge as of DATE' surfaces."""
        recs = self.latest_records()
        return max(r.ingested_at for r in recs) if recs else None


def _normalized_sha(content: bytes) -> str:
    """Order-insensitive content hash for freshness comparison.

    Some provider pages render table rows in a different order per request,
    which makes a byte hash report staleness on every check. Hashing the
    sorted line set stays sensitive to any changed, added, or removed line
    while ignoring pure reordering.
    """
    lines = sorted(content.decode("utf-8", errors="replace").splitlines())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def check_freshness(store: SnapshotStore, client: FetchClient) -> list[dict[str, object]]:
    """Compare live pages against latest snapshots; flag stale sources."""
    report: list[dict[str, object]] = []
    for rec in store.latest_records():
        try:
            live_sha = _normalized_sha(client.fetch(rec.url))
            stale = live_sha != _normalized_sha(store.read(rec))
        except Exception as err:  # noqa: BLE001 - report, never crash the monitor
            report.append({"url": rec.url, "status": f"unreachable: {err}"})
            continue
        report.append(
            {"url": rec.url, "status": "stale" if stale else "fresh", "last_ingest": rec.ingested_at}
        )
    return report
