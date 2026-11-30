"""Build a blind audit sheet for automatic failure triage, and score a filled-in sheet.

    python scripts/triage_sheet.py make RUN_DIR --data-dir data --n 150 --out docs/triage/sheet.jsonl
    python scripts/triage_sheet.py score docs/triage/sheet.jsonl docs/triage/labels.jsonl

`make` draws a stratified random sample of failed tool-calling samples (proportional to root
cause, at least 4 per cause) and writes two files: the sheet the auditor sees (prompt, the
called function's schema, the reference and the model output, and no automatic label) and a
key with the automatic labels. `score` compares the auditor's labels with the key.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TOOL_SUITES = {"fc_unseen", "bfcl_ast", "bfcl_irrelevance"}


def load_samples(data_dir: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for f in ["fc_unseen", "bfcl_ast", "bfcl_irrelevance"]:
        for line in (data_dir / "suites" / f"{f}.jsonl").open():
            s = json.loads(line)
            out[s["id"]] = s
    return out


def make(args: argparse.Namespace) -> None:
    with gzip.open(Path(args.run_dir) / "samples.jsonl.gz", "rt") as f:
        recs = [r for r in map(json.loads, f) if not r["correct"] and r["suite"] in TOOL_SUITES]
    samples = load_samples(Path(args.data_dir))
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_kind[r["failure"]["kind"]].append(r)
    rng = random.Random(args.seed)
    total = len(recs)
    picked: list[dict[str, Any]] = []
    for _kind, items in sorted(by_kind.items()):
        rng.shuffle(items)
        k = max(min(4, len(items)), round(args.n * len(items) / total))
        picked += items[:k]
    rng.shuffle(picked)
    sheet, key = [], []
    for i, r in enumerate(picked):
        s = samples[r["id"]]
        called = [next(iter(c)) for c in s["reference"]["calls"]]
        tools = [t for t in s.get("tools") or [] if t["name"] in called] or (s.get("tools") or [])[
            :3
        ]
        sheet.append(
            {
                "item": i,
                "messages": s["messages"],
                "tools": tools,
                "n_tools_offered": len(s.get("tools") or []),
                "reference": s["reference"],
                "model_output": r["completion"][:3000],
                "finish_reason": r.get("finish_reason"),
            }
        )
        key.append({"item": i, "id": r["id"], "suite": r["suite"], "auto": r["failure"]})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x) + "\n" for x in sheet))
    out.with_name(out.stem + ".key.jsonl").write_text("".join(json.dumps(x) + "\n" for x in key))
    print(
        f"{len(sheet)} items from {total} failures; causes {dict(Counter(k['auto']['kind'] for k in key))}"
    )


def score(args: argparse.Namespace) -> None:
    key = {k["item"]: k for k in map(json.loads, Path(args.key).read_text().splitlines())}
    labels = [
        json.loads(line) for line in Path(args.labels).read_text().splitlines() if line.strip()
    ]
    agree = 0
    ref_errors = 0
    confusion: Counter[tuple[str, str]] = Counter()
    per_kind: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for lab in labels:
        auto = key[lab["item"]]["auto"]["kind"]
        human = lab["root_cause"]
        ok = human == auto
        agree += ok
        ref_errors += bool(lab.get("reference_wrong"))
        per_kind[auto][0] += 1
        per_kind[auto][1] += ok
        if not ok:
            confusion[(auto, human)] += 1
    n = len(labels)
    res = {
        "n": n,
        "agreement": agree / n,
        "reference_wrong": ref_errors / n,
        "by_auto_cause": {
            k: {"n": v[0], "agreement": v[1] / v[0]} for k, v in sorted(per_kind.items())
        },
        "disagreements": [
            {"auto": a, "auditor": h, "n": c} for (a, h), c in confusion.most_common()
        ],
    }
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("run_dir")
    m.add_argument("--data-dir", default="data")
    m.add_argument("--n", type=int, default=150)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("key")
    s.add_argument("labels")
    s.add_argument("--out")
    args = ap.parse_args()
    make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    main()
