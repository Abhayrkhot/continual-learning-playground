"""Scorers shared by the reward, the offline evaluator and the evaluation service.

``SCORER_VERSION`` goes into every run summary. Bump it whenever a scoring rule changes, then
re-score stored runs (`clpg eval rescore`) so every reported number uses the same rules;
`scripts/gen_readme.py` refuses to mix versions.

* 1: through 2026-11-30.
* 2: BFCL suites type-check list items strictly, as bfcl-eval does (ints fail inside a float
  array); found by the parity run on real model outputs.
"""

SCORER_VERSION = 2
