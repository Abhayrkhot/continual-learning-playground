"""Per-sample agreement between two offline run directories (samples.jsonl.gz).

python scripts/compare_runs.py RUN_A RUN_B [--merge-into bench.json --key offline_repeat]
"""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


def load(d: str) -> dict:
    with gzip.open(Path(d) / "samples.jsonl.gz", "rt") as f:
        return {r["id"]: r for r in map(json.loads, f)}


ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--merge-into")
ap.add_argument("--key", default="compare")
args = ap.parse_args()
a, b = load(args.a), load(args.b)
ids = sorted(set(a) & set(b))
by = defaultdict(lambda: [0, 0, 0])
for i in ids:
    s = by[a[i]["suite"]]
    s[0] += 1
    s[1] += a[i]["correct"] == b[i]["correct"]
    s[2] += a[i]["completion"] == b[i]["completion"]
res = {
    "n": len(ids),
    "outcome_agreement": sum(v[1] for v in by.values()) / len(ids),
    "identical_completions": sum(v[2] for v in by.values()) / len(ids),
    "by_suite": {
        k: {"n": v[0], "outcome_agreement": v[1] / v[0], "identical_completions": v[2] / v[0]}
        for k, v in sorted(by.items())
    },
    "accuracy_a": sum(r["correct"] for r in a.values()) / len(a),
    "accuracy_b": sum(r["correct"] for r in b.values()) / len(b),
}
print(json.dumps(res, indent=2))
if args.merge_into:
    p = Path(args.merge_into)
    d = json.loads(p.read_text())
    d.setdefault("determinism", {})[args.key] = res
    p.write_text(json.dumps(d, indent=2) + "\n")
