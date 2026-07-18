"""Interview case-study deck, built programmatically from the same data as
the dashboard. One command: python -m faregate deck.

Design system (12 slides, 16:9): dark title and closing slides sandwich white
content slides; deep blue dominates with green/orange as sparing accents; the
repeated visual motif is the bordered stat card from the dashboard; every
slide carries a visual element; titles 34pt, body 13-15pt, left-aligned; no
decorative bars or accent lines. Speaker notes are plain spoken prose timed
to roughly eleven minutes at 140 words per minute.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

import faregate.dashboard as dash
from faregate.analysis import analyze, attach_costs, load_logs
from faregate.arbitrage import ApiAssumptions
from faregate.corpus import SnapshotStore
from faregate.frontier import build_points, recommend, task_token_profile
from faregate.judge import estimate_cost
from faregate.pricebook import build_pricebook
from faregate.taskevals import run_all

OUT_DIR = Path("docs/deck")
ASSETS = OUT_DIR / "assets"

BLUE = RGBColor.from_string("2563EB")
BLUE_SOFT = RGBColor.from_string("DBEAFE")
INK = RGBColor.from_string("1C1C1A")
INK2 = RGBColor.from_string("57534E")
GRID = RGBColor.from_string("E7E5E4")
PAPER = RGBColor.from_string("FFFFFF")
DARK_TEXT_SOFT = RGBColor.from_string("A8A29E")
GREEN = RGBColor.from_string("059669")
ORANGE = RGBColor.from_string("EA580C")

SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)
MARGIN = 0.7
BODY = "Calibri"


def _architecture_png() -> Path:
    """Architecture diagram drawn with matplotlib, one-way data flow."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.6, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, sub: str,
            edge: str = dash.BLUE) -> None:
        from matplotlib.patches import Rectangle

        ax.add_patch(Rectangle((x, y), w, h, facecolor="white",
                               edgecolor=edge, linewidth=1.4))
        ax.text(x + w / 2, y + h - 0.42, title, ha="center", fontsize=10.5,
                fontweight="bold", color=dash.INK)
        ax.text(x + w / 2, y + 0.18, sub, ha="center", va="bottom", fontsize=8,
                color=dash.INK2, wrap=True)

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops={"arrowstyle": "->", "color": dash.INK2,
                                "linewidth": 1.2})

    box(0.2, 3.0, 2.5, 1.7, "Knowledge corpus", "append-only snapshots\npricing + models, versioned")
    box(0.2, 0.3, 2.5, 1.7, "Inference logs", "multi-provider traces\n(demo: synthetic)")
    box(3.4, 3.0, 2.5, 1.7, "Price book + index", "parsed prices, embeddings\nstamped with version")
    box(3.4, 0.3, 2.5, 1.7, "Analysis engine", "spend attribution\nfive waste patterns")
    box(6.6, 1.65, 2.1, 1.7, "Frontier + evals", "Pareto set, CI quality bars\narbitrage sensitivity")
    box(9.05, 1.65, 0.9, 1.7, "Human", "approve\nreject", edge=dash.GREEN)
    arrow(2.7, 3.85, 3.4, 3.85)
    arrow(2.7, 1.15, 3.4, 1.15)
    arrow(5.9, 3.6, 6.6, 2.9)
    arrow(5.9, 1.4, 6.6, 2.0)
    arrow(8.7, 2.5, 9.05, 2.5)
    ax.text(7.85, 0.75, "draft proposals with config diffs; approvals append to an audit log;\n"
                        "the exporter accepts approval records only",
            ha="center", fontsize=8, color=dash.INK2)
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / "architecture.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _set_text(frame: Any, runs: list[tuple[str, float, bool, RGBColor]],
              align: PP_ALIGN | None = None, space_after: float = 4) -> None:
    frame.word_wrap = True
    first = True
    for text, size, bold, color in runs:
        p = frame.paragraphs[0] if first else frame.add_paragraph()
        first = False
        p.text = text
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.font.name = BODY
        p.space_after = Pt(space_after)
        if align is not None:
            p.alignment = align


class Deck:
    def __init__(self, knowledge_version: str) -> None:
        self.prs = Presentation()
        self.prs.slide_width = Emu(int(SLIDE_W))
        self.prs.slide_height = Emu(int(SLIDE_H))
        self.blank = self.prs.slide_layouts[6]
        self.n = 0
        self.version = knowledge_version

    # -- scaffolding -------------------------------------------------------
    def slide(self, kicker: str, title: str, notes: str, dark: bool = False) -> Any:
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = INK if dark else PAPER
        if kicker or title:
            tb = s.shapes.add_textbox(Inches(MARGIN), Inches(0.5), Inches(11.9), Inches(1.55))
            _set_text(tb.text_frame, [
                (kicker.upper(), 12, True, BLUE),
                (title, 34, True, PAPER if dark else INK),
            ], space_after=6)
        s.notes_slide.notes_text_frame.text = notes
        foot = s.shapes.add_textbox(Inches(MARGIN), Inches(7.08), Inches(9), Inches(0.32))
        _set_text(foot.text_frame,
                  [(f"Faregate  |  knowledge version {self.version}", 9, False,
                    DARK_TEXT_SOFT if dark else INK2)])
        num = s.shapes.add_textbox(Inches(12.45), Inches(7.08), Inches(0.6), Inches(0.32))
        _set_text(num.text_frame, [(str(self.n), 9, False,
                                    DARK_TEXT_SOFT if dark else INK2)],
                  align=PP_ALIGN.RIGHT)
        return s

    def card(self, s: Any, left: float, top: float, w: float, h: float,
             fill: RGBColor = PAPER, line: RGBColor = GRID) -> Any:
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left),
                                   Inches(top), Inches(w), Inches(h))
        shape.adjustments[0] = 0.055
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
        shape.shadow.inherit = False
        shape.text_frame.margin_left = Inches(0.18)
        shape.text_frame.margin_right = Inches(0.18)
        shape.text_frame.margin_top = Inches(0.14)
        return shape

    def stat_card(self, s: Any, left: float, top: float, w: float, h: float,
                  number: str, label: str, number_color: RGBColor = BLUE) -> None:
        shape = self.card(s, left, top, w, h)
        _set_text(shape.text_frame, [
            (number, 26, True, number_color),
            (label.upper(), 9.5, False, INK2),
        ], space_after=2)

    def bullets(self, s: Any, items: list[tuple[str, str]], left: float = MARGIN,
                top: float = 2.25, width: float = 11.9, head_size: float = 15,
                body_size: float = 12.5, dark: bool = False) -> None:
        tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(4.6))
        runs: list[tuple[str, float, bool, RGBColor]] = []
        for head, body in items:
            runs.append((head, head_size, True, PAPER if dark else INK))
            if body:
                runs.append((body, body_size, False,
                             DARK_TEXT_SOFT if dark else INK2))
        _set_text(tb.text_frame, runs, space_after=9)

    def image(self, s: Any, path: Path, left: float, top: float, width: float) -> None:
        s.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))

    def caption(self, s: Any, text: str, top: float = 6.62) -> None:
        tb = s.shapes.add_textbox(Inches(MARGIN), Inches(top), Inches(11.9), Inches(0.45))
        _set_text(tb.text_frame, [(text, 10.5, False, INK2)])

    def table(self, s: Any, left: float, top: float, w: float, h: float,
              headers: list[str], rows: list[list[str]],
              col_widths: list[float] | None = None) -> None:
        shape = s.shapes.add_table(len(rows) + 1, len(headers), Inches(left),
                                   Inches(top), Inches(w), Inches(h))
        table = shape.table
        if col_widths:
            for i, cw in enumerate(col_widths):
                table.columns[i].width = Inches(cw)
        for j, htext in enumerate(headers):
            cell = table.cell(0, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = PAPER
            _set_text(cell.text_frame, [(htext.upper(), 10, True, INK2)])
        for i, row in enumerate(rows, start=1):
            for j, val in enumerate(row):
                cell = table.cell(i, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = PAPER
                _set_text(cell.text_frame, [(val, 11.5, j == 0, INK if j == 0 else INK2)])

    def code_card(self, s: Any, left: float, top: float, w: float, h: float,
                  lines: list[tuple[str, RGBColor]]) -> None:
        shape = self.card(s, left, top, w, h, fill=INK, line=INK)
        tf = shape.text_frame
        tf.word_wrap = True
        first = True
        for text, color in lines:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.text = text
            p.font.size = Pt(11)
            p.font.name = "Courier New"
            p.font.color.rgb = color
            p.space_after = Pt(1)


def build() -> Path:
    """Assemble the deck from live pipeline data. O(slides)."""
    store = SnapshotStore(Path("data/demo_corpus"))
    pb = build_pricebook(store)
    log_path = Path("data/demo_logs.jsonl")
    if not log_path.exists():
        from faregate.synthetic import generate

        generate(log_path)
    df = attach_costs(load_logs(log_path), pb)
    report = analyze(log_path, pb)
    days = (df["ts"].max() - df["ts"].min()).days or 1

    recs = {}
    charts: dict[str, str] = {}
    dash.OUT_DIR, dash.IMG_FMT = ASSETS, "png"
    ASSETS.mkdir(parents=True, exist_ok=True)
    try:
        for task in ("classification", "extraction"):
            scores = run_all(task)
            pt, ct = task_token_profile(df, task)
            points = build_points(pb, scores, pt, ct)
            sub = df[(df["task"] == task) & (df["status"] == "ok")]
            incumbent = str(sub.groupby("model")["cost"].sum().idxmax())
            rec = recommend(points, incumbent, pb, task, len(sub) / days * 30)
            recs[task] = rec
            charts[f"frontier_{task}"] = dash.chart_frontier(points, task, rec)
        ok = df[df["status"] == "ok"]
        api = ApiAssumptions(
            input_per_mtok=round(float((ok["cost"] * ok["in_price"]).sum() / ok["cost"].sum()), 2),
            output_per_mtok=round(float((ok["cost"] * ok["out_price"]).sum() / ok["cost"].sum()), 2),
            input_output_ratio=round(float(ok["prompt_tokens"].sum() / ok["completion_tokens"].sum()), 1),
        )
        charts["unit_cost"] = dash.chart_arbitrage_unit_cost(api)
        charts["findings"] = dash.chart_findings(report["findings"])
    finally:
        dash.OUT_DIR, dash.IMG_FMT = Path("docs/dashboard"), "svg"
    arch = _architecture_png()
    judge_est = estimate_cost(pb)

    waste = sum(f["dollars"] for f in report["findings"])
    total = report["spend"]["total"]
    cls_rec = recs["classification"]
    d = Deck(pb.knowledge_version)

    # 1 -- title (dark)
    s = d.slide("", "",
        "For most of the time I have been a heavy AI user, cost was invisible to me. "
        "Multiple daily automated Claude routines, agent-built repositories, LLM-assisted "
        "analytics at work, and I could not have told you what any of it cost, which model "
        "each task actually needed, or what the same output would cost somewhere else. "
        "That blindness is the norm at most companies right now, and it will not survive "
        "contact with scale. Inference spend is becoming a first-class operational expense. "
        "Faregate is the tool I wished existed the day the first real bill arrived. "
        "The tagline is the whole product: every token pays a fare; know what you are "
        "paying for. Over the next twelve minutes I will show you the working system.",
        dark=True)
    tb = s.shapes.add_textbox(Inches(MARGIN), Inches(2.2), Inches(11.9), Inches(2.4))
    _set_text(tb.text_frame, [
        ("FAREGATE", 14, True, BLUE),
        ("The Price of Thought", 48, True, PAPER),
        ("Every token pays a fare; know what you are paying for.", 18, False,
         DARK_TEXT_SOFT),
    ], space_after=8)
    for i, (num, label) in enumerate([
        (f"${total:,.0f}", "60-day demo spend"),
        (f"${waste:,.0f}", "waste identified"),
        (f"{len(pb.models)}", "models priced from a living corpus"),
    ]):
        card = d.card(s, MARGIN + i * 4.05, 5.15, 3.75, 1.25, fill=INK, line=INK2)
        _set_text(card.text_frame, [(num, 24, True, BLUE),
                                    (label.upper(), 9.5, False, DARK_TEXT_SOFT)],
                  space_after=2)

    # 2 -- four questions as a 2x2 card grid
    s = d.slide("The problem", "Four questions most teams cannot answer",
        "Here is the business framing. Teams running LLM workloads across providers "
        "cannot answer four questions. What are we spending, and on what. Which calls are "
        "overpaying, meaning a frontier model doing work a small model handles at a "
        "fraction of the cost. What would each workload cost on the alternatives available "
        "this week, including self-hosting open weights. And what would we lose in quality "
        "if we switched. Notice the last one is the hard one. Anyone can rank models by "
        "price. Knowing what a switch costs you in quality is what makes the answer "
        "actionable, and it is the part nothing on the market closes today.")
    qs = [
        ("1", "What are we spending, and on what?", "Attribution by team, task, and model."),
        ("2", "Which calls are overpaying?", "Frontier models doing trivial work."),
        ("3", "What would it cost elsewhere, this week?",
         "Closed APIs and open-weight self-hosting."),
        ("4", "What would we lose in quality if we switched?",
         "The question that makes the others actionable."),
    ]
    for i, (num, head, sub) in enumerate(qs):
        left = MARGIN + (i % 2) * 6.1
        top = 2.3 + (i // 2) * 2.2
        card = d.card(s, left, top, 5.8, 1.95)
        _set_text(card.text_frame, [
            (num, 24, True, BLUE if num != "4" else GREEN),
            (head, 15, True, INK),
            (sub, 12, False, INK2),
        ], space_after=3)

    # 3 -- ecosystem table plus gap cards
    s = d.slide("Positioning", "The ecosystem answers fragments",
        "This space is not empty, and the repository is deliberate about that. LiteLLM is "
        "a gateway; it tracks spend as traffic passes through. Langfuse is observability; "
        "it traces what happened. RouteLLM redirects traffic but is a research artifact "
        "whose maintenance stalled. Budget middleware caps spend. FrugalGPT, from Chen, "
        "Zaharia, and Zou in twenty twenty-three, is the academic prior for cost-aware "
        "cascades, and I cite it rather than claim novelty there. Two gaps remain. Nothing "
        "closes the loop from analysis to a quality-gated recommendation to a human-approved "
        "change. And everything decays, because every tool hardcodes model and pricing "
        "knowledge that goes stale the week a new model ships. Those two gaps are the product.")
    d.table(s, MARGIN, 2.3, 7.3, 3.9,
            ["Tool", "What it answers", "What it misses"],
            [
                ["LiteLLM", "tracks spend at the gateway", "no quality-gated decisions"],
                ["Langfuse", "traces what happened", "observability, not action"],
                ["RouteLLM", "redirects traffic", "research artifact, stalled"],
                ["Budget middleware", "caps spend", "a ceiling, not an answer"],
                ["FrugalGPT (2023)", "cost-aware cascades", "academic prior, cited here"],
            ], col_widths=[1.9, 2.8, 2.6])
    for i, (head, sub) in enumerate([
        ("Gap 1: no closed loop", "analysis to quality-gated recommendation "
                                  "to human-approved change"),
        ("Gap 2: knowledge decays", "hardcoded pricing goes stale the week "
                                    "a new model ships"),
    ]):
        card = d.card(s, 8.45, 2.3 + i * 2.0, 4.15, 1.8, fill=BLUE_SOFT, line=BLUE)
        _set_text(card.text_frame, [(head, 14.5, True, INK), (sub, 11.5, False, INK2)],
                  space_after=3)

    # 4 -- architecture
    s = d.slide("Architecture", "One-way data flow, no proxy in the request path",
        "The architecture is four components with strictly one-way data flow. A knowledge "
        "corpus ingests provider pricing and model documentation. A price book and a "
        "retrieval index are derived from it, stamped with a version. The analysis engine "
        "is pure functions over inference logs plus corpus lookups. The frontier layer runs "
        "evaluations and emits draft proposals. Only the decision surface changes state, "
        "and only on a recorded human approval. Note what is missing: a proxy. Faregate "
        "analyzes the logs your gateway already emits. That is a deliberate rejection of "
        "the gateway architecture, because a proxy must be deployed inside every serving "
        "path, while a log analyzer deploys once next to wherever logs aggregate, which is "
        "what makes this viable across multi-cloud and on-prem estates.")
    d.image(s, arch, 1.35, 2.15, 10.6)

    # 5 -- living knowledge: bullets left, stat cards right
    s = d.slide("The differentiator", "Staleness is the category's real failure mode",
        "Why lead with a knowledge corpus? Because I checked the shelf and every cost tool "
        "hardcodes pricing tables. Faregate has a rule enforced in review: no pricing "
        "figure exists anywhere in code. Twenty models are parsed from provider "
        "documentation snapshots. The corpus is append-only and content-addressed, so a "
        "knowledge version is just a hash of the manifest, and any past recommendation "
        "replays exactly against the knowledge that produced it. A freshness monitor "
        "compares live pages to snapshots; it already caught one provider shuffling table "
        "rows per request, which forced an order-insensitive hash. Retrieval over the "
        "corpus is evaluated, not assumed: forty-five labeled questions, precision at five "
        "of point eight four with bootstrap confidence intervals, and the eval drove three "
        "fixes and rejected one before I trusted it.")
    d.bullets(s, [
        ("No pricing figure exists in code.",
         "Every price is parsed from versioned provider snapshots."),
        ("Append-only corpus means replayable recommendations.",
         "Every dollar figure cites the knowledge version that priced it."),
        ("Freshness is monitored, not assumed.",
         "Live-page comparison; an order-insensitive hash after a real "
         "false-staleness catch."),
        ("Retrieval is evaluated, not assumed.",
         "The eval drove three fixes and rejected one."),
    ], width=7.3)
    d.stat_card(s, 8.45, 2.3, 4.15, 1.28, f"{len(pb.models)} models",
                "priced from the corpus, zero in code")
    d.stat_card(s, 8.45, 3.72, 4.15, 1.28, "0.84 p@5",
                "retrieval precision, n=45, CI 0.73 to 0.93")
    d.stat_card(s, 8.45, 5.14, 4.15, 1.28, pb.knowledge_version,
                "current knowledge version (manifest hash)")

    # 6 -- findings chart
    s = d.slide("Analysis", "Every finding is dollars plus the calculation",
        "The analysis engine attributes spend and detects five waste patterns: a frontier "
        "model on trivial tasks, missing prompt caching, batch-eligible calls running "
        "realtime, retry storms, and context bloat. On the sixty-day demo trace, twelve "
        "hundred dollars of spend yields about three hundred dollars of identified waste. "
        "Two design rules matter here. Every finding carries the calculation that produced "
        "it, as a string, next to the number. And findings that imply a cheaper model are "
        "labeled upper bounds, because in this system cost claims do not get to skip the "
        "quality gate. The demo trace is synthetic and documented as such, with the five "
        "patterns injected at known rates so the engine is unit-tested against ground truth.")
    d.image(s, ASSETS / charts["findings"], 1.4, 2.25, 10.5)
    d.caption(s, f"Demo trace: ${total:,.0f} spend over 60 days, ${waste:,.0f} identified. "
                 "Synthetic workload, documented in data/SYNTHETIC.md; cheaper-model "
                 "findings are labeled upper bounds pending the quality gate.")

    # 7 -- frontier
    s = d.slide("The core mechanism", "Never cheapest. Cheapest that clears the quality bar.",
        "This is the slide the product stands on. Every candidate model is evaluated per "
        "task class and plotted on cost versus quality. The recommendation rule: take the "
        "Pareto frontier, then pick the cheapest candidate whose quality confidence "
        "interval lower bound clears the incumbent's score minus an explicit tolerance. "
        "On classification, the engine proposes replacing the frontier model with the "
        "small one: quality delta of a third of a point, forty-nine dollars a month back. "
        "On extraction it refuses the cheaper candidate because the bar fails, and keeps "
        "the incumbent. Both behaviors matter equally. A cost tool that only ever says "
        "switch down is a liability. One honest caveat, printed on the chart itself: demo "
        "quality scores are simulated to exercise the pipeline; the harness is real and "
        "the judge protocol you will see next measures for real.")
    d.image(s, ASSETS / charts["frontier_classification"], 0.8, 2.2, 5.85)
    d.image(s, ASSETS / charts["frontier_extraction"], 6.85, 2.2, 5.85)
    d.caption(s, f"Left: substitute, quality delta {cls_rec['quality_delta']}, "
                 f"${cls_rec['monthly_dollar_delta']} per month back. "
                 "Right: keep; the cheaper candidate fails the bar. Demo-mode quality "
                 "is illustrative.")

    # 8 -- judge: bullets left, stat cards right
    s = d.slide("Evaluation depth", "An LLM judge with a receipt, not a vibe",
        "Classification and extraction score mechanically. Summarization needs a judge, "
        "and I refused to fake one. The repository ships the rubric, anchored to per-"
        "document key facts, the judge protocol with structured output and prompt caching, "
        "and an agreement design: a second judge re-scores a quarter of the judgments and "
        "a human labels forty. The run is gated behind a real API key, and before it makes "
        "a single call it prices itself from the corpus: about thirteen dollars uncached, "
        "under ten with caching. A cost tool that cannot state its own cost fails its own "
        "premise, so that estimate is a feature, not an apology. I run this before "
        "presenting, so the numbers you would probe are measured, not simulated.")
    d.bullets(s, [
        ("Rubric anchored to key facts per document.",
         "Coverage, faithfulness, concision, actionability. Checkable, not vibes."),
        ("Judge agreement is part of the protocol.",
         "A second judge re-scores 25 percent; a human labels 40 judgments."),
        ("Gated behind a real API key.",
         "No simulated judge. Until the run executes, the honest slide says "
         "protocol shipped, unmeasured."),
    ], width=7.3)
    d.stat_card(s, 8.45, 2.3, 4.15, 1.28, f"${judge_est.total_usd}",
                "full run, uncached, priced from the corpus")
    d.stat_card(s, 8.45, 3.72, 4.15, 1.28, f"${judge_est.total_cached_usd}",
                "with prompt caching on rubric plus document", number_color=GREEN)
    d.stat_card(s, 8.45, 5.14, 4.15, 1.28, "25% + 40",
                "second-judge subset plus human labels")

    # 9 -- arbitrage: chart left, assumptions right
    s = d.slide("Open-weight arbitrage", "Self-hosted Inkling as a sensitivity surface",
        "The open-weight question got real this month. Thinking Machines released Inkling "
        "in mid July under Apache two point oh: a nine hundred seventy-five billion "
        "parameter mixture of experts with about forty-one billion active, and a thinking "
        "effort dial that is explicitly a cost-performance control. The quantized "
        "checkpoint runs on eight H200-class GPUs. Every claim on this slide was verified "
        "against the model card at build time, and the one number that does not exist "
        "publicly, sustained throughput, is an explicit parameter, not a pretend fact. "
        "The module outputs a crossover surface, not a verdict: at the demo workload's "
        "blend, one node breaks even between roughly one hundred twenty and three hundred "
        "output megatokens a month depending on GPU price. The point is the shape of the "
        "decision, and that every input is a named assumption a finance partner can argue "
        "with.")
    d.image(s, ASSETS / charts["unit_cost"], 0.8, 2.2, 6.7)
    card = d.card(s, 7.95, 2.3, 4.65, 4.1)
    _set_text(card.text_frame, [
        ("Every input is a named assumption", 14.5, True, INK),
        ("GPU price: swept $2 to $8 per GPU-hour", 12, False, INK2),
        ("Node: 8x H200-class, NVFP4 checkpoint (verified on the model card)",
         12, False, INK2),
        ("Throughput: parameter, no official figure exists", 12, False, ORANGE),
        ("Engineering overhead: $12k per month, parameter", 12, False, INK2),
        ("Crossover at the demo blend: 124 to 308 output MTok per month",
         12.5, True, INK),
    ], space_after=8)

    # 10 -- approval: bullets left, config diff card right
    s = d.slide("Human approval", "Auto-applying cost changes is the wrong product",
        "Every recommendation becomes a draft proposal: a reviewable config diff carrying "
        "the quality delta, the dollar delta, and the knowledge version. Approvals and "
        "rejections append to an audit log with actor and timestamp. And the LiteLLM "
        "exporter takes approval records as its input type, not proposals, so there is no "
        "code path that applies an unapproved change. That is enforced by a unit test. "
        "Why so rigid? Because a cost-driven model substitution silently changes output "
        "quality for every downstream consumer, and a rollback cannot un-send bad "
        "responses. Cost changes are finance decisions, and finance decisions get "
        "sign-off. I would defend this in front of any platform team: the human in this "
        "loop is a feature the product argues for, not a limitation it apologizes for.")
    d.bullets(s, [
        ("A recommendation becomes a reviewable diff.",
         "Quality delta, dollar delta, and knowledge version attached."),
        ("Every decision appends to an audit log.",
         "Actor, timestamp, knowledge version."),
        ("The exporter accepts approval records only.",
         "No auto-apply path exists, by construction. A test enforces it."),
        ("Integration, not replacement.",
         "The output is a LiteLLM-compatible config."),
    ], width=6.6)
    d.code_card(s, 7.75, 2.3, 4.85, 3.6, [
        ("# proposal " + "939a819813e5", DARK_TEXT_SOFT),
        ("model_list:", PAPER),
        ("  - model_name: classification", PAPER),
        ("    litellm_params:", PAPER),
        ("-     model: claude-opus-4-8", RGBColor.from_string("F87171")),
        ("+     model: claude-haiku-4-5", RGBColor.from_string("34D399")),
        ("", PAPER),
        ("# quality delta -0.0031", DARK_TEXT_SOFT),
        (f"# saves ${cls_rec['monthly_dollar_delta']}/month", DARK_TEXT_SOFT),
        (f"# knowledge {pb.knowledge_version}", DARK_TEXT_SOFT),
    ])

    # 11 -- results honesty: three cards plus non-goals
    s = d.slide("Results and honesty", "Measured, estimated, and not yet measured",
        "A summary of what is measured and what is not, because the difference is the "
        "credibility of everything else. Measured: retrieval precision with confidence "
        "intervals, the waste dollars on the synthetic trace with the calculations shown, "
        "and the judge cost estimate priced from the corpus. Estimated with stated "
        "assumptions: the arbitrage surface. Not yet measured, and labeled as such "
        "everywhere it appears: real model quality, until the judge run executes, and "
        "the retrieval eval's lexical weight was tuned on its own forty-five pairs, so "
        "that set is a dev set until a held-out set exists. Version one also does not do "
        "GPU procurement advice, quantization tuning, KV-cache profiling, or real billing "
        "integrations. Those are roadmap, not footnotes. If you remember one thing from "
        "this slide, it is that the system never lets a number travel without its receipt.")
    cols = [
        ("MEASURED", GREEN, "Retrieval precision at five of 0.84 with CIs. "
         f"${waste:,.0f} waste identified on ${total:,.0f} demo spend, calculations "
         f"shown. Judge run priced at ${judge_est.total_cached_usd} cached."),
        ("ESTIMATED", BLUE, "The Inkling crossover surface, every input a stated "
         "assumption. Synthetic workload distributions, documented."),
        ("NOT YET MEASURED", ORANGE, "Real model quality until the judge runs. The "
         "retrieval eval is a dev set until a held-out set exists."),
    ]
    for i, (head, color, body) in enumerate(cols):
        card = d.card(s, MARGIN + i * 4.05, 2.3, 3.8, 2.75)
        _set_text(card.text_frame, [(head, 13, True, color), (body, 12, False, INK2)],
                  space_after=6)
    card = d.card(s, MARGIN, 5.35, 11.9, 1.15)
    _set_text(card.text_frame, [
        ("V1 does not do", 12.5, True, INK),
        ("GPU procurement advice, quantization tuning, KV-cache profiling, real "
         "billing integrations. Roadmap, not footnotes.", 11.5, False, INK2),
    ], space_after=2)

    # 12 -- closing (dark)
    s = d.slide("Closing", "The transferable pattern",
        "The roadmap follows from the gaps I just named: run the judge, add a held-out "
        "retrieval set, more provider adapters including rendered pages, and the hosted-"
        "embedding upgrade only if it beats the local model by more than the confidence "
        "interval, which is the same discipline applied to my own stack. But the pattern "
        "is the takeaway. Any recurring decision that depends on decaying external "
        "knowledge wants the same four pieces: a versioned corpus so answers are "
        "replayable, measured quality so cost never travels alone, sensitivity surfaces "
        "instead of verdicts, and a human approval with an audit trail. Model selection "
        "is one instance. Vendor pricing, cloud committed-use, compliance rules are "
        "others. That is the shape of tool I want to keep building, and I am happy to go "
        "deeper on any layer. Thank you.",
        dark=True)
    d.bullets(s, [
        ("Versioned knowledge, so every answer is replayable.", ""),
        ("Measured quality, so cost never travels alone.", ""),
        ("Sensitivity surfaces, not verdicts.", ""),
        ("A human approval with an audit trail.", ""),
    ], top=2.4, head_size=19, dark=True)
    tb = s.shapes.add_textbox(Inches(MARGIN), Inches(5.7), Inches(11.9), Inches(0.9))
    _set_text(tb.text_frame, [
        ("Model selection is one instance of a general shape.", 15, True, BLUE),
    ])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "faregate-deck.pptx"
    d.prs.save(str(out))
    return out
