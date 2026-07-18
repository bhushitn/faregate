"""Corpus store: append-only manifest, dedup, knowledge versioning."""

from pathlib import Path

from faregate.corpus import SnapshotStore


def test_save_and_latest(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    rec = store.save("https://x.test/a.md", "x", b"hello")
    assert rec.changed
    assert store.latest("https://x.test/a.md") == rec
    assert (tmp_path / rec.path).read_bytes() == b"hello"


def test_dedup_appends_manifest_without_new_blob(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    r1 = store.save("https://x.test/a.md", "x", b"same")
    r2 = store.save("https://x.test/a.md", "x", b"same")
    assert r1.changed and not r2.changed
    assert r1.path == r2.path
    assert len((tmp_path / "manifest.jsonl").read_text().splitlines()) == 2
    blobs = list((tmp_path / "raw").rglob("*.md"))
    assert len(blobs) == 1


def test_knowledge_version_changes_on_ingest(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    v0 = store.knowledge_version()
    store.save("https://x.test/a.md", "x", b"one")
    v1 = store.knowledge_version()
    store.save("https://x.test/a.md", "x", b"two")
    v2 = store.knowledge_version()
    assert len({v0, v1, v2}) == 3


def test_reload_from_disk(tmp_path: Path) -> None:
    SnapshotStore(tmp_path).save("https://x.test/a.md", "x", b"persisted")
    reloaded = SnapshotStore(tmp_path)
    rec = reloaded.latest("https://x.test/a.md")
    assert rec is not None
    assert reloaded.read(rec) == b"persisted"
