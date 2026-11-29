# Plan: Continual Learning and Model Evaluation Playground

A closed loop for post-training a small tool-calling agent: run evals, ingest agent traces,
triage failures, train the next model version with GRPO + LoRA, check that it did not forget
earlier skills, and compare versions sample by sample in a React playground.

Every number in the README is generated from `results/` by `scripts/gen_readme.py` and CI
fails if they drift (`--check`).

## Targets (resume bullets) and how each one is measured

| Bullet | Target | Measurement |
|---|---|---|
| Playground compares outputs across 5K eval samples | >= 5K samples | Held-out suite below is ~5.9K samples; compare view renders all rows (virtualized), Playwright test asserts it |
| GRPO + LoRA with task rewards raises held-out accuracy | 62% -> 81% | Primary metric fixed before training (see Phase 1), 3 seeds, paired bootstrap CI vs the base model |
| FastAPI async eval service | 1K responses in 60 s | End-to-end job (generate on vLLM + score + persist) wall clock on one GPU; scoring-only throughput; service overhead with a mock backend in CI |
| Training curves, reward distributions, failure patterns | -65% manual analysis | Failures auto-triaged into root-cause categories by the scorers; audited precision on a random sample; share of failures that still need reading by hand |

If a target is not reached the README says so and the bullet is rewritten to the measured
number. No number is typed by hand.

## Key decisions

1. **Task: function calling (tool use).** Rewards are verifiable (AST match against ground
   truth, no LLM judge, no reward model), rollouts are agent traces by construction, and
   there is an external held-out benchmark (BFCL) with an official checker to validate ours.
2. **Data and splits.**
   - Train: `argilla/apigen-function-calling` (CC-BY-4.0, xLAM APIGen data + irrelevance
     samples). Split by tool: union-find over co-occurring function names, so no test tool is
     ever seen in training (`fc_unseen` measures generalization to new APIs, not memorization).
   - Held-out suites (~5.9K): `fc_unseen` (2,000), `bfcl_ast` (BFCL v3 Python AST, non-live +
     live, 2,351), `bfcl_irrelevance` (240), `gsm8k` (test, 1,319; continual round 2).
   - Validation (checkpoint selection only, never test): 500 `fc_unseen`-style + 500 GSM8K.
3. **Model.** Pick among small instruct models with native tool templates (Qwen2.5-1.5B /
   0.5B-Instruct, Qwen3-1.7B, a Qwen3.5 small model) by baseline on validation, preferring a
   2024 release for lower BFCL contamination risk. Chosen and frozen in Phase 1 with the
   primary metric, before any training run.
4. **One prompt path for training and eval.** Prompts are rendered by `clpg.prompts` with the
   tokenizer's chat template (tools included) and sent as raw text: to TRL during training and
   to `/v1/completions` during eval. Completions are parsed by the same parser the reward uses,
   so train/eval skew is impossible by construction (unit-tested).
5. **Our checker, validated.** `clpg.scoring.toolcall` reimplements BFCL AST rules (types,
   optional params, string normalization, order-insensitive parallel calls) and also emits a
   structured failure reason. Parity with the official `bfcl-eval` checker is measured.
6. **GRPO recipe.** TRL `GRPOTrainer` + PEFT LoRA, vLLM colocated for rollouts on one H200.
   Zero-variance prompt groups carry no gradient, so prompts are pre-filtered by the base
   model's pass rate (k=8). Loss type, reward shaping (binary vs partial credit) and replay
   share are the ablations; nothing else is swept.
7. **Continual learning is measured, not assumed.** Round 1 = tool calling, round 2 = GSM8K
   math from the round-1 adapter. Forgetting matrix over all suites after each round, with and
   without a replay share of round-1 prompts. Promotion gate: no suite may regress past its
   CI.
8. **Eval service on Postgres only.** Postgres is the store and the job queue
   (`SELECT ... FOR UPDATE SKIP LOCKED` with leases). Transactional enqueue, crash recovery by
   lease expiry, per-sample idempotency (`run_id, sample_id` unique), so a killed worker
   resumes without redoing finished samples. No Redis, no Celery.
9. **Async execution with explicit backpressure.** Workers fan out to any OpenAI-compatible
   backend under a semaphore, with timeouts, retries with jitter and cancellation. CPU-bound
   scoring (sympy in math-verify can hang) runs in a process pool with per-sample timeouts.
   Results are written in batches. Progress streams over SSE.
10. **Typed contract between Python and TypeScript.** The web client's types are generated from
    FastAPI's OpenAPI schema; CI fails on drift.
11. **Compute.** Training and GPU evals on Explorer (one H200 or A100 per job, jobs pinned to a
    commit). Service, tests and web build on the box in containers. The box GPU is not used.

## Phases

- **P0 Scaffold.** Repo, dev container, CI (ruff, mypy, pytest with a Postgres service,
  web lint/typecheck/test/build, OpenAPI drift, README `--check`), helper scripts, public repo.
- **P1 Data, scorers, baselines.** Dataset builders and splits, tool-call parser and checker
  with BFCL parity, math verifier, failure taxonomy. Baselines of candidate models on
  validation on Explorer; freeze model and primary metric (recorded in `docs/decisions.md`).
- **P2 Eval service.** FastAPI + Postgres queue + workers, trace ingestion (our schema and
  OpenAI chat format), runs/compare/training APIs, SSE, Prometheus metrics. Measured: 1K
  end-to-end on vLLM, scoring-only throughput, kill-a-worker recovery.
- **P3 GRPO round 1.** Pass-rate filter, training with metric streaming into the service,
  checkpoint selection on validation, 3 seeds, held-out eval through the service.
- **P4 Continual round 2.** GSM8K round from the round-1 adapter, forgetting matrix, replay
  ablation, promotion gate.
- **P5 Playground.** Upload, runs, compare (5K+ rows), trace viewer, training curves, reward
  distributions, failure patterns. Vitest + Playwright.
- **P6 Triage and write-up.** Failure triage audit, README generated from results, final
  bullets.

P5 is built while P3/P4 GPU jobs run.

## Definition of done

- [ ] All four bullets backed by records in `results/` (or rewritten to the measured value)
- [ ] CI green: lint, types, tests (with Postgres), web build, e2e, OpenAPI drift, README check
- [ ] `docker compose up` brings up db + api + worker + web locally from a clean clone
- [ ] `docs/RESULTS_LOG.md` lists every run, including the ones that did not work
