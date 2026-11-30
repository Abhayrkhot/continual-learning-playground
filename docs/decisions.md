# Pre-registered decisions

Written before any baseline or training run. Changes after that point are appended with the
date and the reason, never edited in place.

## 2026-11-29: model selection and primary metric

**Primary metric.** Tool-calling accuracy on held-out samples, micro-averaged over
`fc_unseen` (2,000 APIGen samples whose tools never appear in training) and `bfcl_ast`
(BFCL v3 Python AST, 2,351 samples): 4,351 samples. Greedy decoding, the prompt from
`clpg.prompts.render`, scored by `clpg.scoring` (BFCL rules, BFCL variable semantics on BFCL
samples; 100% agreement with bfcl-eval 2026.3.23 on 21,678 synthetic outputs).

**Secondary metrics.** Each suite separately; BFCL irrelevance (240); GSM8K test (1,319) as
the forgetting check; BFCL category-averaged accuracy (leaderboard style) for reference.

**Model selection (validation only).** Candidates: Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct,
Qwen3-0.6B and Qwen3-1.7B (non-thinking). Each is evaluated on `fc_val` (500) and `gsm8k_val`
(500), never on held-out suites. The base model is the candidate with the highest `fc_val`
accuracy among those that

1. score below 70% on `fc_val` (at least 30 points of headroom for RL to show up), and
2. emit the native tagged tool-call format on at least 80% of `fc_val` (so training is about
   choosing the right call, not learning the output format).

Ties within 1 point go to the older release (less chance of BFCL contamination), then the
smaller model (cheaper rollouts). If no candidate qualifies, the rule is revisited here, in
writing, before looking at any held-out number.

**Training protocol.** Checkpoints are selected on `fc_val` only. The reported number for a
recipe is the mean over 3 seeds with a paired bootstrap CI against the base model; each final
checkpoint is evaluated on the held-out suites once.

## 2026-11-29 amendment: eval splits stratified by tool set

**What changed.** `fc_unseen` and `fc_val` are now sampled round-robin over called-tool sets
instead of uniformly over rows. Selection rule and primary metric are unchanged.

**Why.** The first validation baselines (job 12226822, git 0705dbe) showed the uniform
sample was dominated by popular APIs: in `fc_val` one tool (`calculate_investment_return`) was
18% of all expected calls and the top 8 tools were 50% (32% in `fc_unseen`). That tool's schema
does not say whether a rate is a percent or a decimal, so its "errors" were mostly a convention
the prompt cannot reveal. After stratification the top 8 tools are 22% of `fc_val` calls and
14% of `fc_unseen` calls (75 and 198 distinct tools).

**When.** Before any held-out suite was evaluated by any model, and before any training run.
Model selection is redone on the new `fc_val`.

## 2026-11-30: base model selected

Validation baselines on the stratified split (job 12227012, git c050725, H200, greedy):

| Model | fc_val | native format | gsm8k_val |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 75.4% | 98.8% | 68.2% |
| Qwen2.5-1.5B-Instruct | 82.4% | 99.4% | 87.2% |
| Qwen3-0.6B (non-thinking) | 69.6% | 92.4% | 71.0% |
| Qwen3-1.7B (non-thinking) | 74.8% | 92.0% | 87.8% |

Only Qwen3-0.6B is below 70% on `fc_val`, and it emits the native format on 92.4% of samples,
so by the rule above it is the base model. No tie-break was needed. Held-out suites are
evaluated for this model only from here on.

## 2026-11-30: continual round 2 protocol (before any round-1 result)

- **Start point.** The round-1 adapter of seed 0, as selected on `fc_val`.
- **Arms.** `r2-math` trains on GSM8K only; `r2-math-replay` mixes 80% GSM8K with 20%
  round-1 tool-calling prompts (same pass-rate filter). Both 200 steps, same optimizer
  settings as round 1, checkpoints selected on `gsm8k_val` (the round's own task).
- **Report.** A forgetting matrix: every held-out suite for base, round 1, and each round-2 arm,
  with paired 95% CIs against round 1 on the tool-calling suites (forgetting) and against base
  on GSM8K (learning).
- **Promotion gate** (what the playground would enforce before shipping a new version): no
  suite may drop below its round-1 accuracy by more than its paired CI half-width.
