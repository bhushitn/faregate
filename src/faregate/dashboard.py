"""Static dashboard generator: one command, committed code, demo snapshot.

Builds docs/dashboard/index.html plus SVG charts so the site hosts on
GitHub Pages with no server. Visual language: white surface, thin muted
gridlines, a restrained validated palette (deep blue primary, red/orange/
green/cyan comparators), solid primary and dashed comparators, direct
labels over legends where space allows, one idea per chart, no emojis.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from faregate.analysis import analyze, attach_costs, load_logs
from faregate.arbitrage import ApiAssumptions, SelfHostAssumptions, scenario, sensitivity
from faregate.corpus import SnapshotStore
from faregate.frontier import CandidatePoint, build_points, pareto, recommend, task_token_profile
from faregate.pricebook import PriceBook, build_pricebook
from faregate.proposals import ProposalStore
from faregate.taskevals import DEMO_COMPETENCE, run_all

OUT_DIR = Path("docs/dashboard")

BLUE, RED, ORANGE, GREEN, CYAN = "#2563EB", "#DC2626", "#EA580C", "#059669", "#0891B2"
SERIES = [BLUE, RED, ORANGE, GREEN, CYAN]  # fixed categorical order, never cycled
INK, INK2, GRID, SURFACE = "#1C1C1A", "#57534E", "#E7E5E4", "#FCFCFB"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "font.family": "DejaVu Sans",
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "svg.fonttype": "none",
})


IMG_FMT = "svg"  # deck.py flips this to "png" to reuse the chart functions


def _save(fig: Any, name: str) -> str:
    name = name.replace(".svg", f".{IMG_FMT}")
    fig.savefig(OUT_DIR / name, format=IMG_FMT, bbox_inches="tight",
                dpi=200 if IMG_FMT == "png" else "figure")
    plt.close(fig)
    return name


def _despine(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def chart_spend_timeseries(df: pd.DataFrame, store: ProposalStore) -> str:
    daily = df.set_index("ts")["cost"].resample("D").sum()
    fig, ax = plt.subplots(figsize=(8.4, 2.9))
    ax.plot(daily.index, daily.values, color=BLUE, linewidth=2, solid_capstyle="round")
    peak_day = daily.idxmax()
    ax.annotate(f"retry storm peak ${daily.max():,.0f}",
                xy=(peak_day, daily.max()), xytext=(-70, 14), textcoords="offset points",
                fontsize=8, color=INK2,
                arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.6})
    approvals = store.approvals()
    if approvals:
        mark = daily.index[int(len(daily) * 0.85)]
        ax.axvline(mark, color=GREEN, linewidth=1.2, linestyle="--")
        ax.annotate("reroute approved", xy=(mark, daily.max() * 1.02),
                    xytext=(6, 0), textcoords="offset points",
                    fontsize=8, color=GREEN, va="top")
    ax.set_ylim(0, daily.max() * 1.22)
    ax.set_title("Daily spend, all teams (USD)")
    ax.set_ylim(bottom=0)
    _despine(ax)
    return _save(fig, "spend_timeseries.svg")


def chart_findings(findings: list[dict[str, Any]]) -> str:
    names = [f["name"].replace("_", " ") for f in findings][::-1]
    dollars = [f["dollars"] for f in findings][::-1]
    fig, ax = plt.subplots(figsize=(8.4, 2.6))
    bars = ax.barh(names, dollars, color=BLUE, height=0.55)
    for bar, d in zip(bars, dollars):
        ax.text(bar.get_width() + max(dollars) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"${d:,.0f}", va="center", fontsize=8.5, color=INK)
    ax.set_title("Waste findings, ranked by monthly dollar impact (60-day demo trace)")
    ax.set_xlim(0, max(dollars) * 1.12)
    ax.grid(axis="y", visible=False)
    _despine(ax)
    return _save(fig, "findings.svg")


def chart_frontier(points: list[CandidatePoint], task: str, rec: dict[str, Any]) -> str:
    front = pareto(points)
    front_models = {p.model for p in front}
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    fx = sorted(front, key=lambda p: p.cost_per_1k_calls)
    ax.plot([p.cost_per_1k_calls for p in fx], [p.quality for p in fx],
            color=BLUE, linewidth=1.4, linestyle="--", zorder=1)
    for i, p in enumerate(sorted(points, key=lambda p: p.cost_per_1k_calls)):
        on = p.model in front_models
        color = BLUE if on else INK2
        ax.errorbar(p.cost_per_1k_calls, p.quality,
                    yerr=[[p.quality - p.ci_low], [p.ci_high - p.quality]],
                    fmt="o", color=color, markersize=6 if on else 5,
                    elinewidth=1, capsize=2, alpha=1.0 if on else 0.55, zorder=2)
        # Alternate label placement to keep the cheap cluster readable.
        dy = 7 if i % 2 == 0 else -12
        ax.annotate(p.model.replace("claude-", ""),
                    xy=(p.cost_per_1k_calls, p.quality), xytext=(4, dy),
                    textcoords="offset points", fontsize=7.5,
                    color=INK if on else INK2)
    picked = next(p for p in points if p.model == rec["recommended"])
    ax.scatter([picked.cost_per_1k_calls], [picked.quality], s=160, facecolors="none",
               edgecolors=GREEN, linewidths=1.6, zorder=3)
    ax.axhline(rec["quality_bar"], color=ORANGE, linewidth=1, linestyle=":")
    ax.text(ax.get_xlim()[1], rec["quality_bar"], " quality bar", fontsize=7.5,
            color=ORANGE, va="center", ha="left")
    ax.set_title(f"Cost vs quality: {task}")
    ax.set_xlabel("USD per 1,000 calls")
    ax.set_ylabel("quality (CI whiskers)")
    _despine(ax)
    return _save(fig, f"frontier_{task}.svg")


def chart_radar(pb: PriceBook, scores: dict[str, dict[str, float]]) -> str:
    """Four candidates, three axes. Cost efficiency = 1 - normalized blended price."""
    models = ["claude-haiku-4-5", "grok-4-3", "claude-sonnet-5", "claude-opus-4-8"]
    axes_labels = ["classification", "extraction", "cost efficiency"]
    blended = {m: pb.models[m].input_per_mtok + pb.models[m].output_per_mtok for m in models}
    max_b = max(blended.values())
    data = {m: [scores[m]["classification"], scores[m]["extraction"],
                1 - blended[m] / (max_b * 1.1)] for m in models}
    angles = np.linspace(0, 2 * np.pi, len(axes_labels), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(4.6, 3.6), subplot_kw={"projection": "polar"})
    ax.set_facecolor(SURFACE)
    for i, m in enumerate(models):
        vals = data[m] + data[m][:1]
        style = "-" if m == "claude-haiku-4-5" else "--"
        ax.plot(angles, vals, color=SERIES[i], linewidth=1.6, linestyle=style,
                label=m.replace("claude-", ""))
        ax.fill(angles, vals, color=SERIES[i], alpha=0.04)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axes_labels, fontsize=8, color=INK2)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=7, color=INK2)
    ax.grid(color=GRID, linewidth=0.6)
    ax.spines["polar"].set_color(GRID)
    ax.set_title("Candidate profile (demo-mode quality)", pad=16)
    ax.legend(loc="lower right", bbox_to_anchor=(1.25, -0.15), fontsize=7.5,
              frameon=False)
    return _save(fig, "radar.svg")


def chart_arbitrage_unit_cost(api: ApiAssumptions) -> str:
    utils = np.linspace(0.15, 0.95, 40)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    gpu_prices = [2.0, 3.5, 5.0, 8.0]
    for i, gpu in enumerate(gpu_prices):
        from dataclasses import replace

        costs = [scenario(replace(SelfHostAssumptions(), gpu_hourly_usd=gpu,
                                  utilization=float(u)), api).selfhost_per_output_mtok
                 for u in utils]
        primary = gpu == 3.5
        ax.plot(utils, costs, color=SERIES[i], linewidth=2 if primary else 1.3,
                linestyle="-" if primary else "--")
        ax.annotate(f"${gpu:.0f}/GPU-hr" if gpu != 3.5 else "$3.5/GPU-hr (base)",
                    xy=(utils[-1], costs[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=7.5, color=SERIES[i], va="center")
    ax.axhline(api.blended_per_output_mtok, color=INK2, linewidth=1, linestyle=":")
    ax.text(0.15, api.blended_per_output_mtok * 1.05,
            f"current API blend ${api.blended_per_output_mtok:,.0f}/output MTok",
            fontsize=7.5, color=INK2)
    ax.set_title("Self-hosted Inkling unit cost vs utilization")
    ax.set_xlabel("node utilization")
    ax.set_ylabel("USD per output MTok")
    ax.set_yscale("log")
    ax.set_xlim(0.15, 1.12)
    _despine(ax)
    return _save(fig, "arbitrage_unit_cost.svg")


def chart_arbitrage_crossover(api: ApiAssumptions) -> str:
    from dataclasses import replace

    gpus = np.linspace(1.5, 9.0, 40)
    vols = [scenario(replace(SelfHostAssumptions(), gpu_hourly_usd=float(g),
                             utilization=0.9), api) for g in gpus]
    xo = [v.crossover_output_mtok_month if v.crossover_output_mtok_month is not None
          else float("nan") for v in vols]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(gpus, xo, color=BLUE, linewidth=2)
    ax.fill_between(gpus, [x or 0 for x in xo], 0, color=BLUE, alpha=0.06)
    ax.set_title("Break-even volume vs GPU price (one 8-GPU node)")
    ax.set_xlabel("GPU rental price, USD per GPU-hour")
    ax.set_ylabel("output MTok per month")
    ax.annotate("self-hosting wins above the line", xy=(gpus[8], (xo[8] or 0) * 1.6),
                fontsize=8, color=INK2)
    ax.set_ylim(bottom=0)
    _despine(ax)
    return _save(fig, "arbitrage_crossover.svg")


def chart_spend_by_team(df: pd.DataFrame) -> str:
    by_team = df.groupby("team")["cost"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    bars = ax.barh(by_team.index.tolist(), by_team.values, color=BLUE, height=0.55)
    for bar, d in zip(bars, by_team.values):
        ax.text(bar.get_width() + by_team.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"${d:,.0f}", va="center", fontsize=8.5, color=INK)
    ax.set_title("Spend by team (60 days)")
    ax.set_xlim(0, by_team.max() * 1.15)
    ax.grid(axis="y", visible=False)
    _despine(ax)
    return _save(fig, "spend_by_team.svg")


# --------------------------------------------------------------------------


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in r) + "</tr>"
                   for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build(root: Path = Path(".")) -> Path:
    """Build the full dashboard. One command: python -m faregate dashboard."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store = SnapshotStore(root / "data/demo_corpus")
    pb = build_pricebook(store)
    log_path = root / "data/demo_logs.jsonl"
    if not log_path.exists():
        from faregate.synthetic import generate

        generate(log_path)
    df = attach_costs(load_logs(log_path), pb)
    report = analyze(log_path, pb)
    pstore = ProposalStore(root / "data")

    days = (df["ts"].max() - df["ts"].min()).days or 1
    frontier_sections = []
    radar_scores: dict[str, dict[str, float]] = {m: {} for m in DEMO_COMPETENCE}
    for task in ("classification", "extraction"):
        scores = run_all(task)
        for s in scores:
            radar_scores[s.model][task] = s.quality
        prompt_tok, completion_tok = task_token_profile(df, task)
        points = build_points(pb, scores, prompt_tok, completion_tok)
        sub = df[(df["task"] == task) & (df["status"] == "ok")]
        incumbent = str(sub.groupby("model")["cost"].sum().idxmax())
        rec = recommend(points, incumbent, pb, task, len(sub) / days * 30)
        svg = chart_frontier(points, task, rec)
        frontier_sections.append((task, svg, points, rec))

    ok = df[df["status"] == "ok"]
    api = ApiAssumptions(
        input_per_mtok=round(float((ok["cost"] * ok["in_price"]).sum() / ok["cost"].sum()), 2),
        output_per_mtok=round(float((ok["cost"] * ok["out_price"]).sum() / ok["cost"].sum()), 2),
        input_output_ratio=round(float(ok["prompt_tokens"].sum() / ok["completion_tokens"].sum()), 1),
    )
    sens = sensitivity(api)

    charts = {
        "timeseries": chart_spend_timeseries(df, pstore),
        "findings": chart_findings(report["findings"]),
        "radar": chart_radar(pb, radar_scores),
        "unit_cost": chart_arbitrage_unit_cost(api),
        "crossover": chart_arbitrage_crossover(api),
        "by_team": chart_spend_by_team(df),
    }

    proposals = pstore.list_all()
    freshness_rows = [[r.provider, r.url, r.ingested_at, r.sha256[:12]]
                      for r in store.latest_records()]

    total = report["spend"]["total"]
    waste = sum(f["dollars"] for f in report["findings"])
    html = _render(report, charts, frontier_sections, proposals, freshness_rows,
                   pb, total, waste, sens)
    out = OUT_DIR / "index.html"
    out.write_text(html)
    return out


def _render(report: dict[str, Any], charts: dict[str, str],
            frontier_sections: list[Any], proposals: list[dict[str, Any]],
            freshness_rows: list[list[str]], pb: PriceBook, total: float,
            waste: float, sens: dict[str, Any]) -> str:
    findings_rows = [[f["name"].replace("_", " "), f"${f['dollars']:,.2f}", f["calc"]]
                     for f in report["findings"]]
    proposal_rows = [[p["id"], p["status"], p["task"],
                      f"{p['from_model']} -> {p['to_model']}",
                      f"${p['monthly_dollar_delta']}/mo", p["quality_delta"]]
                     for p in proposals] or [["-", "none yet", "run: python -m faregate propose",
                                              "", "", ""]]
    frontier_html = ""
    for task, svg, points, rec in frontier_sections:
        rows = [[p.model, f"${p.cost_per_1k_calls}", f"{p.quality:.3f}",
                 f"[{p.ci_low:.3f}, {p.ci_high:.3f}]"] for p in
                sorted(points, key=lambda p: p.cost_per_1k_calls)]
        verdict = (f"substitute {rec['incumbent']} with {rec['recommended']}: "
                   f"quality delta {rec['quality_delta']}, saves "
                   f"${rec['monthly_dollar_delta']}/month"
                   if rec["action"] == "substitute"
                   else f"keep {rec['incumbent']}: no cheaper candidate clears the quality bar")
        frontier_html += f"""
      <div class="card half">
        <img src="{svg}" alt="cost-quality frontier for {task}">
        <p class="verdict">{escape(verdict)}</p>
        <details><summary>data</summary>{_table(['model', '$/1k calls', 'quality', 'CI'], rows)}</details>
      </div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Faregate: The Price of Thought</title>
<style>
  :root {{ color-scheme: light; }}
  * {{ box-sizing: border-box; margin: 0; }}
  body {{ background: {SURFACE}; color: {INK}; font: 15px/1.55 -apple-system,
         "Segoe UI", Helvetica, Arial, sans-serif; padding: 48px 20px 80px; }}
  main {{ max-width: 1060px; margin: 0 auto; }}
  h1 {{ font-size: 26px; letter-spacing: -0.02em; }}
  h2 {{ font-size: 15px; text-transform: uppercase; letter-spacing: 0.08em;
       color: {INK2}; margin: 48px 0 16px; border-bottom: 1px solid {GRID};
       padding-bottom: 6px; }}
  .sub {{ color: {INK2}; margin-top: 6px; }}
  .stamp {{ font-size: 12.5px; color: {INK2}; margin-top: 4px; }}
  .heroes {{ display: flex; gap: 14px; flex-wrap: wrap; margin-top: 26px; }}
  .hero {{ border: 1px solid {GRID}; border-radius: 8px; padding: 14px 18px;
          min-width: 200px; background: #fff; }}
  .hero .n {{ font-size: 24px; font-weight: 700; letter-spacing: -0.01em; }}
  .hero .l {{ font-size: 12px; color: {INK2}; text-transform: uppercase;
             letter-spacing: 0.06em; margin-top: 2px; }}
  .grid {{ display: flex; gap: 14px; flex-wrap: wrap; }}
  .card {{ border: 1px solid {GRID}; border-radius: 8px; padding: 16px;
          background: #fff; flex: 1 1 100%; }}
  .card.half {{ flex: 1 1 470px; }}
  .card img {{ max-width: 100%; height: auto; display: block; }}
  .verdict {{ font-size: 13px; color: {INK}; background: {SURFACE};
             border-left: 3px solid {GREEN}; padding: 6px 10px; margin-top: 10px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 12.5px;
          margin-top: 10px; overflow-x: auto; display: block; }}
  th, td {{ text-align: left; padding: 5px 10px; border-bottom: 1px solid {GRID};
           white-space: nowrap; }}
  th {{ color: {INK2}; font-weight: 600; }}
  td:last-child {{ white-space: normal; min-width: 260px; }}
  details summary {{ cursor: pointer; font-size: 12.5px; color: {INK2};
                    margin-top: 8px; }}
  .note {{ font-size: 12.5px; color: {INK2}; margin-top: 10px; }}
</style>
</head>
<body>
<main>
  <h1>Faregate: The Price of Thought</h1>
  <p class="sub">Every token pays a fare; know what you are paying for.</p>
  <p class="stamp">Generated against knowledge version <b>{pb.knowledge_version}</b>
  as of {pb.knowledge_as_of}. Demo workload is synthetic (see data/SYNTHETIC.md);
  demo quality scores are illustrative (see src/faregate/taskevals.py).</p>

  <div class="heroes">
    <div class="hero"><div class="n">${total:,.0f}</div><div class="l">60-day spend</div></div>
    <div class="hero"><div class="n">${waste:,.0f}</div><div class="l">waste identified</div></div>
    <div class="hero"><div class="n">{len(pb.models)}</div><div class="l">models priced from corpus</div></div>
    <div class="hero"><div class="n">{len(report['findings'])}</div><div class="l">waste patterns</div></div>
  </div>

  <h2>Spend</h2>
  <div class="grid">
    <div class="card"><img src="{charts['timeseries']}" alt="daily spend time series"></div>
    <div class="card half"><img src="{charts['by_team']}" alt="spend by team"></div>
    <div class="card half"><img src="{charts['radar']}" alt="candidate model profiles"></div>
  </div>

  <h2>Waste findings</h2>
  <div class="grid">
    <div class="card">
      <img src="{charts['findings']}" alt="waste findings ranked by dollars">
      <details><summary>calculations</summary>{_table(['finding', 'dollars', 'calculation'], findings_rows)}</details>
    </div>
  </div>

  <h2>Quality-cost frontier</h2>
  <div class="grid">{frontier_html}</div>
  <p class="note">Recommendation rule: cheapest Pareto candidate whose quality CI
  lower bound clears the incumbent minus a stated tolerance. Nothing is applied
  without a recorded human approval.</p>

  <h2>Open-weight arbitrage: self-hosted Inkling</h2>
  <div class="grid">
    <div class="card half"><img src="{charts['unit_cost']}" alt="self-host unit cost vs utilization"></div>
    <div class="card half"><img src="{charts['crossover']}" alt="break-even volume vs GPU price"></div>
  </div>
  <p class="note">{escape(str(sens['reading']))} All economic inputs are stated
  assumptions; no official Inkling throughput exists, so throughput is a parameter.</p>

  <h2>Approval queue</h2>
  <div class="card">{_table(['id', 'status', 'task', 'change', 'monthly delta', 'quality delta'], proposal_rows)}
  <p class="note">Approve or reject with the CLI; every decision appends to the
  audit log with actor, timestamp, and knowledge version.</p></div>

  <h2>Knowledge freshness</h2>
  <div class="card">{_table(['provider', 'source', 'last ingest (UTC)', 'sha256'], freshness_rows)}
  <p class="note">Run <code>python -m faregate freshness</code> for a live check
  against provider pages (order-insensitive hash).</p></div>
</main>
</body>
</html>
"""
