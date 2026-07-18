"""Decision surface: lifecycle, audit log, approval-gated export."""

from pathlib import Path

import pytest

from faregate.proposals import ProposalStore, export_litellm

REC = {
    "task": "classification",
    "incumbent": "claude-opus-4-8",
    "recommended": "claude-haiku-4-5",
    "action": "substitute",
    "quality_delta": -0.003,
    "quality_recommended_ci": [0.991, 1.0],
    "monthly_dollar_delta": 48.71,
    "knowledge_version": "testver",
    "knowledge_as_of": "20260718T000000Z",
}


def test_keep_recommendation_rejected() -> None:
    with pytest.raises(ValueError, match="substitution"):
        ProposalStore(Path("/tmp/unused")).create_from_recommendation(REC | {"action": "keep"})


def test_create_is_idempotent(tmp_path: Path) -> None:
    store = ProposalStore(tmp_path)
    a = store.create_from_recommendation(REC)
    b = store.create_from_recommendation(REC)
    assert a["id"] == b["id"]
    assert len(store.list_all()) == 1
    assert store.status(a["id"]) == "draft"


def test_approve_appends_audit_and_flips_status(tmp_path: Path) -> None:
    store = ProposalStore(tmp_path)
    p = store.create_from_recommendation(REC)
    store.record(p["id"], "approve", actor="bhushit", note="lgtm")
    assert store.status(p["id"]) == "approved"
    log = store.audit_log()
    assert len(log) == 1
    assert log[0].actor == "bhushit"
    assert log[0].knowledge_version == "testver"


def test_double_decision_blocked(tmp_path: Path) -> None:
    store = ProposalStore(tmp_path)
    p = store.create_from_recommendation(REC)
    store.record(p["id"], "reject", actor="a")
    with pytest.raises(ValueError, match="already rejected"):
        store.record(p["id"], "approve", actor="b")


def test_audit_log_is_append_only_file(tmp_path: Path) -> None:
    store = ProposalStore(tmp_path)
    p = store.create_from_recommendation(REC)
    store.record(p["id"], "edit", actor="a", note="tweaked tolerance")
    before = (tmp_path / "audit_log.jsonl").read_text()
    store.record(p["id"], "approve", actor="a")
    after = (tmp_path / "audit_log.jsonl").read_text()
    assert after.startswith(before)  # prior lines untouched


def test_export_requires_approvals(tmp_path: Path) -> None:
    store = ProposalStore(tmp_path)
    store.create_from_recommendation(REC)  # draft only
    with pytest.raises(ValueError, match="nothing approved"):
        export_litellm(store, store.approvals())


def test_export_contains_only_approved(tmp_path: Path) -> None:
    store = ProposalStore(tmp_path)
    p1 = store.create_from_recommendation(REC)
    p2 = store.create_from_recommendation(
        REC | {"task": "extraction", "recommended": "grok-4-3", "monthly_dollar_delta": 5.0}
    )
    store.record(p1["id"], "approve", actor="bhushit")
    store.record(p2["id"], "reject", actor="bhushit")
    config = export_litellm(store, store.approvals())
    assert "claude-haiku-4-5" in config
    assert "grok-4-3" not in config
    assert "approved by bhushit" in config
    assert "knowledge version testver" in config
