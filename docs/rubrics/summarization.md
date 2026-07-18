# Summarization rubric

The judge scores a candidate summary of an incident report on four criteria,
each 1-5. The source document's `key_facts` list anchors coverage and
faithfulness, which keeps judging checkable rather than vibes-based.

| Criterion | 5 | 3 | 1 |
|---|---|---|---|
| coverage | Every key fact present: service, severity, duration, root cause, mitigation, follow-up action | Most key facts present; one omission | Multiple key facts missing |
| faithfulness | No statement contradicts or invents beyond the source | One minor unsupported claim | Fabricated or contradicted facts |
| concision | Under 80 words with no filler | Some redundancy or over 120 words | Rambling or near-verbatim copying |
| actionability | Follow-up action and owner clearly stated | Action mentioned without owner or deadline | No follow-up captured |

Quality score = sum of criteria / 20, normalized to 0-1.

## Judge protocol

1. Judge model receives this rubric as the system prompt, then the source
   document and candidate summary, and returns strict JSON:
   `{"coverage": n, "faithfulness": n, "concision": n, "actionability": n, "rationale": "..."}`.
2. Primary judge: claude-opus-4-8. Agreement is reported two ways:
   a second judge model re-scores a 25% subset (exact agreement and
   agreement on the binarized score >= 4 per criterion), and a human labels
   40 randomly selected judgments as agree/disagree with the judge's
   overall verdict.
3. The document and rubric are cached (prompt caching) since each document
   is judged once per candidate model.

Run: `python -m faregate judge` (requires ANTHROPIC_API_KEY; see judge.py
for the cost estimate printed before any call is made).
