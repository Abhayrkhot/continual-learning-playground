# Results log

Every run in order, including the ones that failed or were superseded. Job ids are Explorer
Slurm jobs; git ids are the commit each job ran (`GIT_SHA` next to the code on scratch).

## Infrastructure

- **venv on the vLLM image** (jobs 12225922, 12226767). The first attempt failed: pip resolved
  `torch==2.14.0` from the image's freeze but the image ships `nvidia-nccl-cu13` 2.31.2 while
  torch's metadata pins 2.30.7, so pip would have downgraded NCCL inside the venv. trl, peft,
  datasets and math-verify are now installed with `--no-deps` and verified by import.
- **Data rebuild on the cluster** matches the box build byte for byte (sha256 of every split),
  checked by `scripts/ensure_data.sh` at the start of every GPU job.
- **GPU selection.** Job 12226937 landed on a V100 (CUDA 13 dropped sm_70) and job 12226962 on an
  A100 with driver 545 (too old for CUDA 13 forward compatibility). `slurm/gpu.sbatch` now fails
  fast on compute capability < 7.5 or driver < 570, and jobs request H200s explicitly.

## Data

- **Eval split stratification** (amendment in docs/decisions.md). The first validation
  baselines (job 12226822, git 0705dbe) used a uniform sample, dominated by popular APIs
  (one tool = 18% of `fc_val` calls). Superseded; numbers kept under
  `/scratch/$USER/clpg/results/runs/superseded`.

## Scoring

- BFCL parity, git b6702ae then 0705dbe: 99.99% on 21,678 synthetic outputs, the two
  disagreements were BFCL quirks (a ground truth whose function name differs from its own
  function doc; `""` silently matching `[]` in BFCL's list checker). Both mirrored on BFCL
  suites: 100%.
- **BFCL parity on real model outputs** (git after b1e62b2): base and both round-1 seeds on
  `bfcl_ast`, 7,032 decodable outputs. First pass 99.8%: every disagreement was an int inside a
  float array (`[12, 15]` for `array<float>`), which bfcl-eval rejects although it accepts an
  int for a top-level float. Mirrored on BFCL suites (scorer version 2), a synthetic mutation
  added for it: 100% on both synthetic (21,686) and real outputs. Stored runs re-scored with
  `clpg eval rescore` (4 to 5 outcomes per run, all `bfcl_ast`): base primary 64.17% to 64.08%,
  round 1 seeds 74.30% / 74.58% to 74.19% / 74.47%. Validation suites are not BFCL, so
  checkpoint selections are unaffected.

## Baselines

- Validation, stratified split (job 12227012, git c050725): table in README. Qwen3-0.6B selected.
- Held-out, Qwen3-0.6B (job 12247165, git 38e795a): primary 64.17%, fc_unseen 69.50%,
  bfcl_ast 59.63%, bfcl_irrelevance 88.75%, gsm8k_test 64.67%.

## Training

- **Pass rates** (jobs 12247165 and 12247882): of 24,000 candidate prompts, 55% are solved 8/8
  and 21% 0/8 by the base model; 23.6% are informative. At 48,000 prompts: 11,394 informative.
- **Smoke run** (job 12247166, 4 steps, no filter): about 17 s per step on an H200 after warm-up;
  84% of prompt groups had identical rewards in step 1, which is why the pass-rate filter exists.
- **Checkpoint sweep test** (job 12247875): vLLM loads TRL's LoRA checkpoints; fc_val 70.6% after
  4 steps (base 69.6%, noise).
- **Round 1** (`r1-toolcall`, git 648014c, H200 gpu-short chains; seed 0 jobs 12253834-5, seed 1
  12253837-9). 400 steps in about 1.9 h each (11,394 prompts, 1.12 epochs). Selected on `fc_val`:
  step 250 (83.4%) and step 350 (83.6%), base 69.6%. Held-out, seed 0 / seed 1: primary 74.30% /
  74.58% (base 64.17%), `fc_unseen` 81.15% / 80.85%, `bfcl_ast` 68.48% / 69.25%, `gsm8k_test`
  62.70% / 62.93% (base 64.67%), and **`bfcl_irrelevance` 0.0% / 2.5% (base 88.75%)**: the model
  calls a tool whatever it is offered. The pass-rate filter kept 157 of 2,264 abstention prompts
  (the base model declines 2,068 of them 8/8), so training saw 1.4% abstention prompts against
  4.8% in the raw data, and `fc_val` has none. Seed 2 cancelled after 34 min (job 12253840).
  Fix: recipe `r1b` (docs/decisions.md, 2026-11-30 amendment).
- **Round 1 re-scored on `irr_val`** (job 12256391, git b1e62b2; `--tag -guarded`, round 1's own
  selection untouched). Base 88.8% on `irr_val`, against 88.75% on held-out BFCL irrelevance, so
  the new split tracks the held-out one. Every round-1 checkpoint scores 0.0%, already at step
  25 (when `fc_val` had only moved from 69.6% to 72.4%). The guarded rule rejects all 16 and
  keeps the base model: round 1 would not have been promoted.

## Service

- **Bench v1** (job 12247906, git 569e994, base model, H200): 1,000 responses in 6.2 s at
  concurrency 128 (157.6 s sequential); full pool 5,910 in 74.6 s at concurrency 512; replay
  scoring 1,655 responses/s; rescoring the offline outputs through the service agreed on 100%.
  Two open problems: concurrency 512 was 2.3x slower than 128, and the service's generations
  agreed with the offline evaluator's on 92.4% of outcomes (accuracy 63.8% vs 65.3%). Bench v2
  measures preemptions, prompt token equality and offline-vs-offline repeatability.

- **Bench v2** (job 12253794, git 616d3b7). Offline engine run twice on identical input: 99.93%
  same outcome, 99.36% identical text (100% on every tool-calling suite). Service vs offline:
  91.0% same outcome, 54.9% identical text, and only 54.1% of prompts had the same token count.
  Service vs itself at two concurrency levels: about 98% same outcome, about 82% identical text.
  **Root cause: Postgres `jsonb` sorts object keys**, so tool schemas came back from the
  `samples` table reordered and the chat template rendered a different prompt for every
  tool-calling sample (77.7% of the pool). Fixed by storing samples and traces as `json`
  (migration 0002); the schema now goes through Alembic, and a test asserts key order survives.
  Throughput peaked at 128 in flight (1,000 responses in 5.7 s, 175/s); 256 and 512 were about
  2.5x slower with no vLLM preemptions, cause not yet identified. Bench v3 reruns after the fix.

- **Bench v3** (job 12254297, git 41a1754; kept as results/prelim/service_bench_v3.json). The
  JSON fix worked: prompts token-identical to the offline path on 100% of samples, service vs
  offline 97.9% same outcome (tool-calling suites 99.3-99.6%; offline vs itself 99.97%). The
  throughput problem got clearer: 137/s at 64 in flight, then about 70/s at 128, 256 and 512,
  with zero preemptions and no waiting requests. vLLM captures CUDA graphs up to batch 512, so
  that was not it, and its 10 s log lines showed 0 to 9 running requests during the 128 to 512
  sweeps: the server was idle, the stall was on the client side.
- **Service overhead without a GPU** (`scripts/service_overhead_bench.sh`: the same bench
  against `scripts/fake_openai.py`, which answers with the offline run's completions after
  20 ms + 5 ms per token). Same shape on the box: 76/s at 64 in flight, 61/s at 128, 55/s at
  512, p50 latency 250 ms to 1.2 s while the fake server's latency is fixed. Prompt rendering
  is 0.08 ms per sample, so not the event loop. A client-only test settled it: against a server
  with a fixed 250 ms latency, httpx 0.29's async pool gives 224 req/s at 64 in flight and 62 to
  68 req/s at 128 to 512; aiohttp 3.14 gives 246, 496, 964 and 1,804 req/s (ideal 256 to 2,048).
  The model backends now use aiohttp (as vLLM's own benchmark client does) and the tokenizer is
  loaded once per process instead of once per run. Fake-server bench after the change: 98/s at
  64, 133/s at 128, 162/s at 256, 174/s at 512 (bounded by the slowest single request, a
  1,024-token answer); the full 5,910 pool in 28.2 s instead of 92.7 s. A test now fails if 256
  concurrent requests to a 200 ms server take more than 1.5 s.
