"""Faregate CLI: ingest, index, eval, freshness, search.

Demo mode (default paths) runs entirely against the frozen snapshot in
data/demo_corpus with no API keys. Only `ingest` and `freshness` touch the
network.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEMO_CORPUS = Path("data/demo_corpus")
INDEX_DIR = DEMO_CORPUS / "index"
EVAL_PAIRS = Path("eval/retrieval_pairs.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(prog="faregate")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="fetch all sources into the corpus (network)")
    sub.add_parser("index", help="chunk and embed the latest snapshots")
    sub.add_parser("eval", help="run the retrieval evaluation")
    sub.add_parser("freshness", help="check live pages against snapshots (network)")
    sub.add_parser("generate", help="write the deterministic synthetic demo logs")
    sub.add_parser("analyze", help="spend and waste report against the demo logs")
    sub.add_parser("frontier", help="cost-quality frontier and recommendations per task class")
    sub.add_parser("arbitrage", help="Inkling self-hosting crossover sensitivity analysis")
    judge = sub.add_parser("judge", help="run the LLM-judge summarization eval (needs API key)")
    judge.add_argument("--estimate", action="store_true", help="print the cost estimate and exit")
    sub.add_parser("propose", help="turn frontier substitutions into draft proposals")
    sub.add_parser("proposals", help="list proposals with status")
    for action in ("approve", "reject"):
        decision = sub.add_parser(action, help=f"{action} a proposal by id")
        decision.add_argument("proposal_id")
        decision.add_argument("--note", default="")
    sub.add_parser("export-litellm", help="write litellm config from approved proposals only")
    sub.add_parser("dashboard", help="build the static dashboard into docs/dashboard/")
    sub.add_parser("deck", help="build the case-study deck into docs/deck/")
    search = sub.add_parser("search", help="query the index")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=3)
    args = parser.parse_args()

    from faregate.corpus import SnapshotStore, check_freshness

    store = SnapshotStore(DEMO_CORPUS)

    if args.cmd == "ingest":
        from faregate.client import FetchClient
        from faregate.sources import ingest_all

        records = ingest_all(store, FetchClient())
        for r in records:
            print(f"{'CHANGED ' if r.changed else 'same    '}{r.url} ({r.n_bytes} bytes)")
        print(f"knowledge version: {store.knowledge_version()}")

    elif args.cmd == "index":
        from faregate.retrieval import build_index

        n = build_index(store, INDEX_DIR)
        print(f"indexed {n} chunks, knowledge version {store.knowledge_version()}")

    elif args.cmd == "eval":
        from faregate.evaluation import evaluate, load_pairs
        from faregate.retrieval import Index

        index = Index(INDEX_DIR)
        results = evaluate(index, load_pairs(EVAL_PAIRS))
        print(json.dumps(results, indent=2))

    elif args.cmd == "freshness":
        from faregate.client import FetchClient

        for row in check_freshness(store, FetchClient()):
            print(json.dumps(row))

    elif args.cmd == "generate":
        from faregate.synthetic import generate

        n = generate(Path("data/demo_logs.jsonl"))
        print(f"wrote {n} rows to data/demo_logs.jsonl")

    elif args.cmd == "analyze":
        from faregate.analysis import report_json
        from faregate.pricebook import build_pricebook

        print(report_json(Path("data/demo_logs.jsonl"), build_pricebook(store)))

    elif args.cmd == "frontier":
        from faregate.analysis import attach_costs, load_logs
        from faregate.frontier import build_points, pareto, recommend, task_token_profile
        from faregate.pricebook import build_pricebook
        from faregate.taskevals import run_all

        pb = build_pricebook(store)
        df = attach_costs(load_logs(Path("data/demo_logs.jsonl")), pb)
        days = (df["ts"].max() - df["ts"].min()).days or 1
        out = []
        for task in ("classification", "extraction"):
            scores = run_all(task)
            prompt_tok, completion_tok = task_token_profile(df, task)
            points = build_points(pb, scores, prompt_tok, completion_tok)
            sub_task = df[(df["task"] == task) & (df["status"] == "ok")]
            incumbent = str(sub_task.groupby("model")["cost"].sum().idxmax())
            monthly_calls = len(sub_task) / days * 30
            out.append(
                {
                    "task": task,
                    "token_profile": {"prompt": round(prompt_tok), "completion": round(completion_tok)},
                    "candidates": [p.__dict__ for p in sorted(points, key=lambda p: p.cost_per_1k_calls)],
                    "pareto_frontier": [p.model for p in pareto(points)],
                    "recommendation": recommend(points, incumbent, pb, task, monthly_calls),
                }
            )
        print(json.dumps(out, indent=2))

    elif args.cmd == "arbitrage":
        from faregate.analysis import attach_costs, load_logs
        from faregate.arbitrage import ApiAssumptions, sensitivity
        from faregate.pricebook import build_pricebook

        pb = build_pricebook(store)
        df = attach_costs(load_logs(Path("data/demo_logs.jsonl")), pb)
        ok = df[df["status"] == "ok"]
        ratio = float(ok["prompt_tokens"].sum() / ok["completion_tokens"].sum())
        spend_weighted_in = float((ok["cost"] * ok["in_price"]).sum() / ok["cost"].sum())
        spend_weighted_out = float((ok["cost"] * ok["out_price"]).sum() / ok["cost"].sum())
        api = ApiAssumptions(
            input_per_mtok=round(spend_weighted_in, 2),
            output_per_mtok=round(spend_weighted_out, 2),
            input_output_ratio=round(ratio, 1),
        )
        result = sensitivity(api)
        result["knowledge_version"] = pb.knowledge_version
        result["workload_derived"] = {
            "input_output_ratio": round(ratio, 1),
            "spend_weighted_input_per_mtok": api.input_per_mtok,
            "spend_weighted_output_per_mtok": api.output_per_mtok,
        }
        print(json.dumps(result, indent=2))

    elif args.cmd == "judge":
        from faregate.judge import JudgeUnavailableError, estimate_cost, run
        from faregate.pricebook import build_pricebook

        est = estimate_cost(build_pricebook(store))
        print(json.dumps(est.__dict__, indent=2))
        if not args.estimate:
            try:
                print(json.dumps(run(), indent=2))
            except JudgeUnavailableError as err:
                print(f"\n{err}")

    elif args.cmd == "propose":
        from faregate.analysis import attach_costs, load_logs
        from faregate.frontier import build_points, recommend, task_token_profile
        from faregate.pricebook import build_pricebook
        from faregate.proposals import ProposalStore
        from faregate.taskevals import run_all

        pb = build_pricebook(store)
        df = attach_costs(load_logs(Path("data/demo_logs.jsonl")), pb)
        days = (df["ts"].max() - df["ts"].min()).days or 1
        pstore = ProposalStore(Path("data"))
        for task in ("classification", "extraction"):
            prompt_tok, completion_tok = task_token_profile(df, task)
            points = build_points(pb, run_all(task), prompt_tok, completion_tok)
            sub_task = df[(df["task"] == task) & (df["status"] == "ok")]
            incumbent = str(sub_task.groupby("model")["cost"].sum().idxmax())
            rec = recommend(points, incumbent, pb, task, len(sub_task) / days * 30)
            if rec["action"] == "substitute":
                draft = pstore.create_from_recommendation(rec)
                print(f"draft {draft['id']}: {task} {draft['from_model']} -> {draft['to_model']} "
                      f"(${draft['monthly_dollar_delta']}/mo, q {draft['quality_delta']})")
            else:
                print(f"no proposal for {task}: recommendation is keep {incumbent}")

    elif args.cmd == "proposals":
        from faregate.proposals import ProposalStore

        for p in ProposalStore(Path("data")).list_all():
            print(f"{p['id']}  {p['status']:9s} {p['task']}: {p['from_model']} -> {p['to_model']} "
                  f"(${p['monthly_dollar_delta']}/mo)")

    elif args.cmd in ("approve", "reject"):
        from faregate.proposals import ProposalStore

        decision_rec = ProposalStore(Path("data")).record(
            args.proposal_id, args.cmd, note=args.note
        )
        print(f"{decision_rec.action} {decision_rec.proposal_id} "
              f"by {decision_rec.actor} at {decision_rec.at}")

    elif args.cmd == "export-litellm":
        from faregate.proposals import ProposalStore, export_litellm

        pstore = ProposalStore(Path("data"))
        config = export_litellm(pstore, pstore.approvals())
        config_path = Path("data/litellm.faregate.yaml")
        config_path.write_text(config)
        print(config)
        print(f"# written to {config_path}")

    elif args.cmd == "dashboard":
        from faregate.dashboard import build

        site_path = build()
        print(f"dashboard written to {site_path}")

    elif args.cmd == "deck":
        from faregate.deck import build as build_deck

        print(f"deck written to {build_deck()}")

    elif args.cmd == "search":
        from faregate.retrieval import Index

        index = Index(INDEX_DIR)
        print(f"[knowledge as of {index.meta['knowledge_as_of']}, "
              f"version {index.meta['knowledge_version']}]")
        for score, chunk in index.search(args.query, k=args.k):
            print(f"\n--- {score:.3f}  {chunk.doc_url}\n    [{chunk.heading_path}]")
            print(chunk.text[:400])


if __name__ == "__main__":
    main()
