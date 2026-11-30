# Architecture

```
                 ┌──────────── training (Explorer, 1 GPU) ────────────┐
 data/train ───▶ │ pass-rate filter ─▶ TRL GRPO + LoRA ─▶ checkpoints │──┐ adapters
                 │   (vLLM colocated for rollouts, task reward =      │  │
                 │    clpg.scoring)                                   │  │
                 └─────────────────────────────────────────────────────┘  │
                                       │ metrics.jsonl, rollouts.jsonl    ▼
                                       ▼                         vLLM (OpenAI API)
 React playground ◀──── FastAPI API ◀──── Postgres ◀──── workers ───────┘
   runs, compare,        /api/runs         runs (queue)    async fan-out, retries,
   lineage, training,    /api/compare      results         scoring process pool
   upload                /api/traces       traces, training
```

## One scorer, one prompt

`clpg.prompts.render` turns a sample into the exact prompt string (chat template + tools);
`clpg.scoring.registry.score_sample` turns a completion into a score and a root cause. The
trainer's reward, the offline evaluator and the service all call these two functions, so a
reward the model learned against is the metric it is evaluated on. Prompts go to TRL as plain
text and to vLLM's `/v1/completions`, so nothing re-templates them along the way.

## Postgres as store and queue

Runs are rows. A worker claims one with

```sql
UPDATE runs SET status='running', lease_owner=:me, lease_expires_at=now()+:lease ...
WHERE id = (SELECT id FROM runs WHERE status='queued' OR (status='running' AND lease_expires_at < now())
            ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1)
```

and extends the lease every third of its length, conditional on still owning it. Effects:

- a worker that dies loses its lease and another worker resumes the run;
- a worker paused past its lease (GC, network) finds out at its next heartbeat and stops;
- results have primary key `(run_id, sample_id)` and are written with `ON CONFLICT DO
  NOTHING`, so a resumed run only does the samples that have no row, and an overlap between
  two owners cannot duplicate anything;
- shutdown (SIGTERM) hands the run back immediately instead of waiting for the lease.

The unit of work is a run, so one run is processed by one worker at a time; a single worker
already keeps a backend saturated (see the concurrency sweep in the README), and more
workers process more runs in parallel. No Redis or Celery: one less system to operate, and
enqueueing a run is the same transaction that creates it.

## Async execution with backpressure

Per run, a semaphore bounds requests in flight (default 128). Generation calls retry on
408/409/425/429/5xx and transport errors with exponential backoff and full jitter, honoring
`Retry-After`. Scoring runs in a process pool (math-verify can be slow) with a timeout per
sample. One writer task batches result rows and bumps the run's counters in the same
transaction, and the summary is computed from the stored rows at the end, so it cannot
disagree with what the UI shows. Backend failures after retries are stored as errors and
excluded from accuracy; a run with more than 5% errors is marked failed.

## Traces

Uploads are JSONL (optionally gzipped) in three shapes: our format (`sample_id` + chat
messages), logged OpenAI chat exchanges, or the offline evaluator's records. Lines are
validated one by one; valid ones become a replay run that goes through the same worker and
scorer, so uploaded traces show up in compare and lineage like any evaluation.

## Typed contract

FastAPI's OpenAPI schema is exported to `web/openapi.json` and the TypeScript client types are
generated from it; CI fails if either is stale, so a response shape cannot change without the
UI's types changing with it.
