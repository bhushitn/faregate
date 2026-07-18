"""Decision surface: draft proposals, human approval, audit log, export.

ADR 0001 D6: every recommendation becomes a reviewable draft; state changes
append to an audit log; and the LiteLLM exporter takes APPROVAL RECORDS as
input, not proposals, so an auto-apply path cannot exist by construction.
"""

from __future__ import annotations

import getpass
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_ACTIONS = ("approve", "reject", "edit")
TERMINAL = {"approved", "rejected"}


@dataclass(frozen=True)
class ApprovalRecord:
    proposal_id: str
    action: str
    actor: str
    at: str
    knowledge_version: str
    note: str = ""


class ProposalStore:
    """File-backed proposals plus an append-only audit log.

    Proposals live one JSON file per id; status is derived from the audit
    log (last decisive action wins), so the log is the source of truth.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.proposals_dir = self.root / "proposals"
        self.proposals_dir.mkdir(parents=True, exist_ok=True)
        self.audit_path = self.root / "audit_log.jsonl"

    # -- creation ---------------------------------------------------------
    def create_from_recommendation(self, rec: dict[str, Any]) -> dict[str, Any]:
        """Draft proposal from a frontier recommendation. Idempotent: the id
        hashes the recommendation content plus knowledge version, so the
        same rec never creates duplicate drafts."""
        if rec.get("action") != "substitute":
            raise ValueError("only substitution recommendations become proposals")
        pid = hashlib.sha256(
            json.dumps(rec, sort_keys=True).encode()
        ).hexdigest()[:12]
        path = self.proposals_dir / f"{pid}.json"
        if path.exists():
            return dict(json.loads(path.read_text()))
        proposal = {
            "id": pid,
            "created_at": _now(),
            "kind": "model_substitution",
            "task": rec["task"],
            "from_model": rec["incumbent"],
            "to_model": rec["recommended"],
            "quality_delta": rec["quality_delta"],
            "quality_recommended_ci": rec["quality_recommended_ci"],
            "monthly_dollar_delta": rec["monthly_dollar_delta"],
            "knowledge_version": rec["knowledge_version"],
            "knowledge_as_of": rec["knowledge_as_of"],
            "config_diff": _litellm_diff(rec),
            "note": rec.get("note", ""),
        }
        path.write_text(json.dumps(proposal, indent=2))
        return proposal

    # -- audit / state ----------------------------------------------------
    def record(self, proposal_id: str, action: str, note: str = "",
               actor: str | None = None) -> ApprovalRecord:
        if action not in VALID_ACTIONS:
            raise ValueError(f"action must be one of {VALID_ACTIONS}")
        proposal = self.get(proposal_id)
        if self.status(proposal_id) in TERMINAL and action != "edit":
            raise ValueError(f"proposal {proposal_id} already {self.status(proposal_id)}")
        rec = ApprovalRecord(
            proposal_id=proposal_id,
            action=action,
            actor=actor or getpass.getuser(),
            at=_now(),
            knowledge_version=str(proposal["knowledge_version"]),
            note=note,
        )
        with self.audit_path.open("a") as f:
            f.write(json.dumps(rec.__dict__) + "\n")
        return rec

    def audit_log(self) -> list[ApprovalRecord]:
        if not self.audit_path.exists():
            return []
        return [ApprovalRecord(**json.loads(line))
                for line in self.audit_path.read_text().splitlines() if line.strip()]

    def status(self, proposal_id: str) -> str:
        decisive = [r for r in self.audit_log()
                    if r.proposal_id == proposal_id and r.action in ("approve", "reject")]
        if not decisive:
            return "draft"
        return "approved" if decisive[-1].action == "approve" else "rejected"

    def get(self, proposal_id: str) -> dict[str, Any]:
        path = self.proposals_dir / f"{proposal_id}.json"
        if not path.exists():
            raise KeyError(f"no proposal {proposal_id}")
        return dict(json.loads(path.read_text()))

    def list_all(self) -> list[dict[str, Any]]:
        out = []
        for path in sorted(self.proposals_dir.glob("*.json")):
            p = json.loads(path.read_text())
            p["status"] = self.status(p["id"])
            out.append(p)
        return out

    def approvals(self) -> list[ApprovalRecord]:
        """Latest decisive record per proposal, approvals only."""
        return [r for pid in {r.proposal_id for r in self.audit_log()}
                for r in [self._latest_decisive(pid)]
                if r is not None and r.action == "approve"]

    def _latest_decisive(self, pid: str) -> ApprovalRecord | None:
        decisive = [r for r in self.audit_log()
                    if r.proposal_id == pid and r.action in ("approve", "reject")]
        return decisive[-1] if decisive else None


def export_litellm(store: ProposalStore, approvals: list[ApprovalRecord]) -> str:
    """Render approved substitutions as a LiteLLM-compatible router config.

    Takes approval records, not proposals: an unapproved proposal cannot
    reach this function's output by any code path. Raises when nothing is
    approved, so the export is always an explicit human-triggered act on
    explicit human decisions.
    """
    if not approvals:
        raise ValueError("nothing approved: export requires at least one approval record")
    lines = [
        "# Generated by Faregate from human-approved proposals.",
        "# Every entry cites the approval and the knowledge version it was priced against.",
        "model_list:",
    ]
    for rec in sorted(approvals, key=lambda r: r.proposal_id):
        p = store.get(rec.proposal_id)
        lines += [
            f"  - model_name: {p['task']}",
            "    litellm_params:",
            f"      model: {p['to_model']}",
            f"    # was: {p['from_model']}; approved by {rec.actor} at {rec.at}",
            f"    # quality delta {p['quality_delta']}, monthly delta ${p['monthly_dollar_delta']}",
            f"    # knowledge version {p['knowledge_version']}",
        ]
    return "\n".join(lines) + "\n"


def _litellm_diff(rec: dict[str, Any]) -> str:
    return (
        f"model_list:\n"
        f"   - model_name: {rec['task']}\n"
        f"     litellm_params:\n"
        f"-      model: {rec['incumbent']}\n"
        f"+      model: {rec['recommended']}\n"
    )


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
