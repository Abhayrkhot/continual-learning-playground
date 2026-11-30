"""Regenerate the measured sections of README.md from results/ (CI runs it with --check).

Each section sits between ``<!-- gen:NAME -->`` and ``<!-- /gen:NAME -->`` markers. A section
whose results are not in results/ yet says so instead of showing a number.

    python scripts/gen_readme.py          # rewrite README.md
    python scripts/gen_readme.py --check  # exit 1 if README.md is stale
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
HELDOUT_SUITES = ["fc_unseen", "bfcl_ast", "bfcl_irrelevance", "gsm8k_test"]
PENDING = "_Not measured yet._"


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def pct(x: float | None, d: int = 1) -> str:
    return "-" if x is None else f"{x * 100:.{d}f}%"


def pts(x: float, d: int = 1) -> str:
    return f"{'+' if x >= 0 else ''}{x * 100:.{d}f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def runs(prefix: str) -> list[Path]:
    return sorted(p for p in (RES / "runs").glob(f"{prefix}*") if (p / "summary.json").exists())


def records(run: Path) -> dict[str, bool]:
    with gzip.open(run / "samples.jsonl.gz", "rt") as f:
        return {r["id"]: bool(r["correct"]) for r in map(json.loads, f)}


# --- sections ------------------------------------------------------------------------------


def sec_data() -> str:
    m = load(RES / "data_manifest.json")
    f = {k.split("/")[-1].removesuffix(".jsonl"): v["n"] for k, v in m["files"].items()}
    ts = m["tool_split"]
    rows = [
        [
            "`fc_unseen`",
            f"{f['fc_unseen']:,}",
            f"APIGen, {ts['fc_unseen_called_tools']} tools never seen in training",
        ],
        [
            "`bfcl_ast`",
            f"{f['bfcl_ast']:,}",
            "BFCL v3 Python AST (simple, multiple, parallel, live)",
        ],
        [
            "`bfcl_irrelevance`",
            f"{f['bfcl_irrelevance']:,}",
            "BFCL v3: no offered tool fits, the right answer is no call",
        ],
        [
            "`gsm8k_test`",
            f"{f['gsm8k_test']:,}",
            "GSM8K test (continual round 2, forgetting check)",
        ],
    ]
    total = sum(f[k] for k in HELDOUT_SUITES)
    dropped = sum(v for k, v in m["dropped"]["apigen"].items() if "answer_rejected" in k)
    return (
        table(["Held-out suite", "Samples", "What it measures"], rows)
        + f"\n\n{total:,} held-out samples in all. Validation (checkpoint selection only): "
        f"`fc_val` {f['fc_val']} (another {ts['fc_val_called_tools']} unseen tools, disjoint from "
        f"the test tools) and `gsm8k_val` {f['gsm8k_val']}. Training pools: {f['fc_train']:,} "
        f"tool-calling and {f['gsm8k_train']:,} math prompts. Tools called in an eval split that "
        f"appear anywhere in training: {ts['fc_unseen_called_in_train']}. "
        f"{dropped:,} APIGen rows were dropped because their own answer fails their own schema."
    )


def sec_parity() -> str:
    p = load(RES / "bfcl_parity.json")
    src = p["by_source"]
    syn = [v for k, v in src.items() if k.startswith("synthetic:")]
    model = {k.removeprefix("model:"): v for k, v in src.items() if k.startswith("model:")}
    n_syn = sum(v["n"] for v in syn)
    a_syn = sum(v["agree"] for v in syn) / max(n_syn, 1)
    text = (
        f"Our checker and the official `bfcl-eval` {p['bfcl_eval_version']} checker agree on "
        f"**{pct(a_syn, 2)}** of {n_syn:,} synthetic outputs (reference answers plus mutations "
        f"that should pass or fail: reformatted strings, ints for floats, dropped, retyped and "
        f"extra arguments, renamed functions, missing and duplicated calls)"
    )
    if model:
        n_m = sum(v["n"] for v in model.values())
        a_m = sum(v["agree"] for v in model.values()) / max(n_m, 1)
        text += f", and on **{pct(a_m, 2)}** of {n_m:,} real model outputs"
    return text + "."


def sec_selection() -> str:
    rows = []
    for r in runs("val-base-"):
        s = load(r / "summary.json")
        fc, g = s["suites"]["fc_val"], s["suites"]["gsm8k_val"]
        rows.append(
            [
                f"`{s['run']['hf_id']}`",
                pct(fc["accuracy"]),
                pct(fc.get("canonical_format")),
                pct(g["accuracy"]),
            ]
        )
    if not rows:
        return PENDING
    return table(["Candidate", "fc_val", "native format", "gsm8k_val"], rows) + (
        "\n\nRule (fixed before any run, [docs/decisions.md](docs/decisions.md)): the strongest "
        "candidate below 70% on `fc_val` that uses the native tool-call format at least 80% of "
        "the time. Only Qwen3-0.6B qualifies."
    )


def _seed_runs(prefix: str) -> list[Path]:
    return [r for r in runs(prefix) if (r / "samples.jsonl.gz").exists()]


RECIPES = [
    ("heldout-r1-toolcall-s", "Round 1"),
    ("heldout-r1b-toolcall-s", "Round 1b"),
]


def sec_headline() -> str:
    """Base against each recipe: mean over seeds, pooled paired bootstrap CI against base."""
    base = _seed_runs("heldout-base-qwen3-0.6b-")
    if not base:
        return PENDING
    sys.path.insert(0, str(ROOT / "src"))
    from clpg.analysis.stats import paired_bootstrap
    from clpg.scoring import SCORER_VERSION

    every = [base[-1]] + [t for prefix, _ in RECIPES for t in _seed_runs(prefix)]
    stale = [
        r.name for r in every if load(r / "summary.json").get("scorer_version", 1) != SCORER_VERSION
    ]
    if stale:
        raise SystemExit(f"scored with an older scorer, run `clpg eval rescore` first: {stale}")
    base_rec = records(base[-1])
    suite_ids: dict[str, list[str]] = {}
    with gzip.open(base[-1] / "samples.jsonl.gz", "rt") as f:
        for r in map(json.loads, f):
            suite_ids.setdefault(r["suite"], []).append(r["id"])
    keys = [("**primary**", "primary", suite_ids["fc_unseen"] + suite_ids["bfcl_ast"])]
    keys += [(f"`{k}`", k, suite_ids[k]) for k in HELDOUT_SUITES]

    head = ["Suite", "Base"]
    cols: list[list[str]] = [[pct(sum(base_rec[i] for i in ids) / len(ids))] for _, _, ids in keys]
    notes = []
    for prefix, label in RECIPES:
        tuned = _seed_runs(prefix)
        head += [label, f"{label} change (95% CI)"]
        if not tuned:
            for c in cols:
                c += ["_pending_", "-"]
            continue
        sums = [load(t / "summary.json") for t in tuned]
        recs = [records(t) for t in tuned]
        notes.append(f"{label}: {len(tuned)} seed{'s' if len(tuned) > 1 else ''}")
        for c, (_, key, ids) in zip(cols, keys, strict=True):
            accs = [
                s[key]["accuracy"] if key == "primary" else s["suites"][key]["accuracy"]
                for s in sums
            ]
            a = [base_rec[i] for i in ids]
            mean, lo, hi = paired_bootstrap(
                a * len(recs), [rc[i] for rc in recs for i in ids], iters=4000
            )
            spread = f" ± {statistics.stdev(accs) * 100:.1f}" if len(accs) > 1 else ""
            c += [
                f"{statistics.mean(accs) * 100:.1f}%{spread}",
                f"{pts(mean)} ({pts(lo)} to {pts(hi)})",
            ]
    rows = [[name, *c] for (name, _, _), c in zip(keys, cols, strict=True)]
    return table(head, rows) + (
        "\n\nPrimary = `fc_unseen` + `bfcl_ast` (4,351 samples, pre-registered). Change is in "
        "points, a paired bootstrap over (sample, seed) pairs against the same base outputs; "
        "± is the standard deviation across seeds. " + "; ".join(notes) + "."
    )


def _bench() -> dict[str, Any] | None:
    """The current service benchmark; superseded ones move to results/prelim/."""
    files = (
        list((RES / "service_bench").glob("base-*.json"))
        if (RES / "service_bench").exists()
        else []
    )
    if len(files) > 1:
        raise SystemExit(f"more than one current benchmark in results/service_bench: {files}")
    return load(files[0]) if files else None


def sec_service() -> str:
    b = _bench()
    if not b:
        return PENDING
    rows = []
    seq = next((s for s in b["sweep"] if s["concurrency"] == 1), None)
    for s in b["sweep"]:
        speed = f"{seq['wall_seconds'] / s['wall_seconds']:.1f}x" if seq else "-"
        rows.append(
            [
                str(s["concurrency"]),
                f"{s['wall_seconds']:.1f} s",
                f"{s['responses_per_second']:.0f}",
                speed,
                f"{s['latency_ms_p95'] / 1000:.2f} s",
                f"{s.get('vllm_preemptions', 0):.0f}",
            ]
        )
    f, r = b["full"], b.get("replay")
    text = table(
        [
            "In flight",
            "1,000 responses",
            "Responses/s",
            "vs sequential",
            "p95 latency",
            "vLLM preemptions",
        ],
        rows,
    )
    text += (
        f"\n\nFull held-out pool: {f['n']:,} responses in {f['wall_seconds']:.1f} s at concurrency "
        f"{f['concurrency']} ({f['responses_per_second']:.0f}/s), {f['errors']} backend errors."
    )
    if r:
        text += (
            f" Scoring only (uploaded traces, no model): {r['n']:,} in {r['score_wall_seconds']:.1f} s "
            f"({r['responses_per_second']:,.0f}/s); the service and the offline evaluator score the "
            f"same outputs identically ({pct(r['scoring_agreement'])} agreement)."
        )
    return text


def sec_determinism() -> str:
    b = _bench()
    if not b or "offline_repeat" not in b.get("determinism", {}):
        return PENDING
    d = b["determinism"]
    rep, off = d["offline_repeat"], d["offline~full"]
    c1 = next((v for k, v in d["pairs"].items() if k.startswith("c1~")), None)
    rows = [
        [
            "Offline engine, run twice (same batch)",
            pct(rep["outcome_agreement"]),
            pct(rep["identical_completions"]),
        ],
        [
            "Offline engine vs service (different batching)",
            pct(off["outcome_agreement"]),
            pct(off["identical_completions"]),
        ],
    ]
    if c1:
        rows.append(
            [
                "Service at two concurrency levels",
                pct(c1["outcome_agreement"]),
                pct(c1["identical_completions"]),
            ]
        )
    return table(["Same model, same prompts, greedy", "Same outcome", "Identical text"], rows) + (
        f"\n\nPrompts were token-identical between the two paths for {pct(d['prompt_tokens_identical'])} "
        "of samples, so remaining differences come from batch-dependent numerics in greedy decoding."
    )


def sec_training() -> str:
    tdir = RES / "train"
    runs_ = (
        sorted(
            p
            for pat in ("r1-toolcall-s*", "r1b-toolcall-s*")
            for p in tdir.glob(pat)
            if (p / "selection.json").exists()
        )
        if tdir.exists()
        else []
    )
    if not runs_:
        return PENDING
    rows = []
    for r in runs_:
        sel = load(r / "selection.json")
        cfg = load(r / "config.json")
        steps = [json.loads(x)["step"] for x in (r / "metrics.jsonl").read_text().splitlines()]
        best = sel["best"]
        rejected = (sel.get("guard") or {}).get("rejected_steps")
        rows.append(
            [
                r.name,
                str(max(steps)),
                str(best["step"]),
                pct(best.get("fc_val")),
                pct(best.get("irr_val")),
                pct(best.get("gsm8k_val")),
                "-" if rejected is None else str(len(rejected)),
                str(cfg.get("slurm_job", "-")),
            ]
        )
    return table(
        [
            "Run",
            "Steps",
            "Selected step",
            "fc_val",
            "irr_val",
            "gsm8k_val",
            "Guard rejected",
            "Job",
        ],
        rows,
    ) + (
        "\n\nValidation only. Round 1 was selected on `fc_val` alone and had no abstention split; "
        "round 1b adds `irr_val` as a guard ([docs/decisions.md](docs/decisions.md))."
    )


def sec_abstention() -> str:
    """irr_val over training: round 1 (re-scored after the fact) against round 1b."""
    tdir = RES / "train"
    curves = []
    for name, fname in [
        ("r1-toolcall-s0", "selection-guarded.json"),
        ("r1b-toolcall-s0", "selection.json"),
    ]:
        f = tdir / name / fname
        if f.exists():
            curves.append((name, {c["step"]: c for c in load(f)["curve"]}))
    if not curves:
        return PENDING
    steps = sorted({s for _, c in curves for s in c})
    rows = [
        [str(st)]
        + [
            f"{pct(c[st].get('fc_val'))} / {pct(c[st].get('irr_val'))}" if st in c else "-"
            for _, c in curves
        ]
        for st in steps
    ]
    return table(["Step"] + [f"`{n}` fc_val / irr_val" for n, _ in curves], rows) + (
        "\n\nStep 0 is the starting policy. Round 1's checkpoints were re-scored on `irr_val` "
        "after the amendment; that re-scoring did not change round 1's own selection."
    )


SECTIONS = {
    "data": sec_data,
    "parity": sec_parity,
    "selection": sec_selection,
    "headline": sec_headline,
    "service": sec_service,
    "determinism": sec_determinism,
    "training": sec_training,
    "abstention": sec_abstention,
}


def render(text: str) -> str:
    for name, fn in SECTIONS.items():
        pat = re.compile(rf"(<!-- gen:{name} -->\n)(.*?)(<!-- /gen:{name} -->)", re.DOTALL)
        if not pat.search(text):
            continue
        body = fn()
        text = pat.sub(lambda m, body=body: m.group(1) + body + "\n" + m.group(3), text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    readme = ROOT / "README.md"
    old = readme.read_text()
    new = render(old)
    if args.check:
        if new != old:
            print("README.md is stale; run python scripts/gen_readme.py", file=sys.stderr)
            sys.exit(1)
        return
    readme.write_text(new)


if __name__ == "__main__":
    main()
