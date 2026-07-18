# Synthetic inference logs

The demo workload trace is generated, not real. `python -m faregate generate`
writes `data/demo_logs.jsonl` deterministically (numpy PCG64, seed 42), so
the file is reproducible and not committed.

## Schema

One JSON object per line:

| Field | Meaning |
|---|---|
| id, ts | call id, unix seconds |
| team, task | attribution labels (task: chat, classification, extraction, summarization, agent_loop) |
| provider, model | pricing keys into the corpus-derived price book |
| prompt_tokens | total input tokens including system prompt and conversation history |
| completion_tokens | output tokens (0 on failed attempts) |
| cached_read_tokens | tokens served from provider prompt cache |
| system_prompt_tokens, system_prompt_hash | shared-prefix size and identity, for caching analysis |
| session_id | groups conversational turns and agent-loop steps |
| api_mode, batchable | realtime vs batch submission; whether the workload tolerates batch latency |
| latency_ms, status, retry_of | timing, ok/error, pointer to the call being retried |

## Distribution assumptions

No public, citable per-task token distribution was available for the
provider mix modeled here, so parameters are stated assumptions chosen to be
plausible rather than fitted: token counts are lognormal per task class
(classification ~500 prompt / ~12 completion; extraction ~2,000/~300;
summarization ~6,000/~500; chat ~1,500/turn with un-compacted history
accumulation; agent loops ~9,000/step with a 12,000-token shared system
prompt). Volumes are constant per day over 60 days.

## Injected waste patterns (ground truth for the analysis engine)

1. Frontier-on-trivial: support runs classification on claude-opus-4-8 while
   growth runs the same task class on claude-haiku-4-5.
2. Batch-eligible realtime: data-eng summarization is batchable but
   submitted realtime.
3. Missing prompt caching: platform agent loops resend a 12,000-token system
   prompt on every step with cached_read_tokens = 0.
4. Context bloat: growth chat sessions accumulate history without
   compaction for up to 18 turns.
5. Retry storms: 2% of calls are preceded by 1-4 billed failed attempts.

The unit tests in `tests/test_analysis.py` validate the analysis engine
against hand-computed dollar figures on a miniature version of each pattern.
