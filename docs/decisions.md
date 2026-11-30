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

## 2026-11-30 amendment: abstention in training and in checkpoint selection (after round 1)

**What happened.** Round 1 (`r1-toolcall`, git 648014c) improved the primary metric on both
finished seeds (seed 0: 64.17% to 74.30%; seed 1: 74.58%) and broke abstention: on BFCL
irrelevance the selected checkpoints were correct on 0.0% and 2.5% of the 240 prompts (base
88.75%), nearly every failure an `unexpected_call`. Two causes, both in the protocol:

1. The pass-rate filter keeps prompts the base model solves 1-7 times out of 8. The base model
   declines 91% of abstention prompts 8/8, so the filter kept 157 of 2,264 (1.4% of training
   prompts, against 4.8% in the raw data). GRPO then learned "always call a tool".
2. Validation had no abstention suite (`fc_val` is all calls), so selection could not see it.

**What changed** (recipe `r1b-toolcall`, configs/grpo/r1b_toolcall.toml; nothing else differs
from round 1):

- **`irr_val`** (500, new validation split): queries whose answering tools are validation
  tools, with those tools removed so only the row's own distractors remain (never test tools);
  the correct output is no call. 473 distinct removed-tool sets. Every pre-existing split is
  byte-identical (checked against the committed manifest).
- **`abstain_fraction = 0.1`**: 10% of training prompts are abstention prompts from `fc_train`
  drawn without the pass-rate filter. They give zero gradient while the policy declines
  correctly and start contributing as soon as it over-calls. 10% is a judgment call (about 3 per
  32-prompt step), not tuned on anything.
- **Selection rule.** The starting policy is evaluated as step 0. A checkpoint is eligible only
  if its `irr_val` accuracy is at least the start's minus the half-width of the start's 95%
  Wilson interval; among eligible points (the start always is) the highest `fc_val` wins, ties
  to the earlier step. If the start wins, the held-out run is the base model, reported as such.

**What is reported.** Round 1 stays in the results as run (two seeds; seed 2 was cancelled
after 34 minutes once the failure was clear, to spend the GPU time on `r1b`). The headline
recipe is `r1b` over 3 seeds with the same held-out evaluation, primary metric and bootstrap
CIs. Held-out suites were evaluated for round 1 before this amendment, so `r1b` is a second
look at the held-out data; the fix is motivated by a failure mode, not by the primary metric,
and the primary metric is not what the change targets.

**Round 2 follows.** It starts from the `r1b` seed-0 adapter instead of round 1's. The replay
arm replays the `r1b` mix (abstention included), and both arms keep selecting on `gsm8k_val`
but with `fc_val` and `irr_val` as guards: a continual update is only promotable if it keeps
what the previous round learned. The naive arm's final checkpoint is also evaluated on the
held-out suites unselected, so its forgetting is measured even if the guards reject it.
