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
