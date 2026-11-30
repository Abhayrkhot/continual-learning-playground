# Continual Learning and Model Evaluation Playground

Post-train a small tool-calling agent with GRPO + LoRA and verifiable task rewards, evaluate
every model version through an async FastAPI service backed by Postgres, check that new rounds
do not erase earlier skills, and compare versions sample by sample in a React playground.

Every number below is generated from `results/` by `scripts/gen_readme.py`; CI fails if the
README and the results disagree. Design decisions and their reasons are in
[docs/decisions.md](docs/decisions.md) (written before the runs they govern) and
[PLAN.md](PLAN.md).

## Results

### Held-out accuracy, base vs GRPO

The primary metric was fixed before training: tool-calling accuracy on held-out samples,
micro-averaged over APIGen calls to tools never seen in training and BFCL v3 AST.

<!-- gen:headline -->
| Suite | Base | GRPO + LoRA (mean of seeds) | Change (paired 95% CI) |
|---|---|---|---|
| **primary** | 64.2% | - | - |
| `fc_unseen` | 69.5% | - | - |
| `bfcl_ast` | 59.6% | - | - |
| `bfcl_irrelevance` | 88.8% | - | - |
| `gsm8k_test` | 64.7% | - | - |

_GRPO runs pending._
<!-- /gen:headline -->

### Training runs (round 1)

Checkpoints every 25 steps, selected on `fc_val`; held-out suites are evaluated once, for the
selected checkpoint only.

<!-- gen:training -->
_Not measured yet._
<!-- /gen:training -->

### Evaluation service on a real model

One H200, vLLM OpenAI server, one worker, the same 1,000-sample mixed subset (tool calls and
GSM8K) at each concurrency limit; wall time from the worker's start to its last stored result.

<!-- gen:service -->
_Not measured yet._
<!-- /gen:service -->

Greedy decoding is not bit-reproducible across batch shapes on GPUs, which bounds how closely
any two evaluation paths can agree:

<!-- gen:determinism -->
_Not measured yet._
<!-- /gen:determinism -->

### Model selection (validation only)

<!-- gen:selection -->
| Candidate | fc_val | native format | gsm8k_val |
|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | 75.4% | 98.8% | 68.2% |
| `Qwen/Qwen2.5-1.5B-Instruct` | 82.4% | 99.4% | 87.2% |
| `Qwen/Qwen3-0.6B` | 69.6% | 92.4% | 71.0% |
| `Qwen/Qwen3-1.7B` | 74.8% | 92.0% | 87.8% |

Rule (fixed before any run, [docs/decisions.md](docs/decisions.md)): the strongest candidate below 70% on `fc_val` that uses the native tool-call format at least 80% of the time. Only Qwen3-0.6B qualifies.
<!-- /gen:selection -->

## Data

<!-- gen:data -->
| Held-out suite | Samples | What it measures |
|---|---|---|
| `fc_unseen` | 2,000 | APIGen, 198 tools never seen in training |
| `bfcl_ast` | 2,351 | BFCL v3 Python AST (simple, multiple, parallel, live) |
| `bfcl_irrelevance` | 240 | BFCL v3: no offered tool fits, the right answer is no call |
| `gsm8k_test` | 1,319 | GSM8K test (continual round 2, forgetting check) |

5,910 held-out samples in all. Validation (checkpoint selection only): `fc_val` 500 (another 75 unseen tools, disjoint from the test tools) and `gsm8k_val` 500. Training pools: 73,643 tool-calling and 6,973 math prompts. Tools called in an eval split that appear anywhere in training: 0. 10,299 APIGen rows were dropped because their own answer fails their own schema.
<!-- /gen:data -->

Eval splits are sampled round-robin over called-tool sets, so a few popular APIs cannot
dominate the metric (before that change, one tool was 18% of validation calls).

## Scoring

Tool calls are parsed from raw completions (tagged Hermes format, with a lenient JSON
fallback) and checked against BFCL-style "possible answers": exact function names, required
and unexpected parameters, exact types (`bool` is not `int`; `int` is fine for `float`),
normalized strings, order-insensitive parallel calls. Every failure gets a root cause
(`no_call`, `wrong_function`, `hallucinated_function`, `missing_required_arg`, `unexpected_arg`,
`wrong_arg_type`, `wrong_arg_value`, `wrong_count`, `parse_error`, `truncated`, ...), which is
what the playground groups and filters by.

<!-- gen:parity -->
Our checker and the official `bfcl-eval` 2026.3.23 checker agree on **100.00%** of 21,678 synthetic outputs (reference answers plus mutations that should pass or fail: reformatted strings, ints for floats, dropped, retyped and extra arguments, renamed functions, missing and duplicated calls).
<!-- /gen:parity -->

The same parser and checker produce the GRPO reward, the offline evaluator's scores and the
service's scores, and prompts are rendered by one function for training and evaluation.

## Components

| Path | What |
|---|---|
| `src/clpg/data` | Dataset builders, tool-held-out split, schema normalization (xLAM, BFCL, OpenAI) |
| `src/clpg/scoring` | Tool-call parser, BFCL-rules checker with failure reasons, math scorer |
| `src/clpg/training` | GRPO + LoRA on TRL with colocated vLLM rollouts, pass-rate filter |
| `src/clpg/inference` | Offline vLLM evaluator (LoRA hot-swap), OpenAI-compatible async backends |
| `src/clpg/service` | FastAPI API, Postgres queue and store, async workers, trace ingestion |
| `web/` | React + TypeScript playground (types generated from the OpenAPI schema) |
| `slurm/`, `scripts/` | Explorer cluster jobs, benchmarks, this README's generator |

## Running it

```bash
docker compose -f deploy/compose.yaml up --build     # Postgres, API + UI on :8000, 2 workers
clpg data build                                      # after scripts/fetch_raw.sh
clpg service load data/suites/*.jsonl data/val/*.jsonl
```

Queue an evaluation against any OpenAI-compatible server from the UI or with
`POST /api/runs`; upload agent traces (JSONL) on the Upload page to score them with the same
checker. Tests: `uv run pytest` (needs Postgres, `scripts/pg.sh up`), `npm test` and
`scripts/e2e.sh` (Playwright) in `web/`.
