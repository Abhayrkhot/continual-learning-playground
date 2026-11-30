"""Print one line per suite for offline run directories:  python3 scripts/show_runs.py DIR..."""

import json
import sys
from pathlib import Path

for d in sys.argv[1:]:
    s = json.loads((Path(d) / "summary.json").read_text())
    run = s["run"]
    print(
        f"{Path(d).name}  ({run.get('gpu')}, gen {run['generate_seconds']:.1f}s, git {run['git_sha']})"
    )
    blocks = dict(s["suites"])
    if "primary" in s:
        blocks = {"PRIMARY": s["primary"], **blocks}
    for name, b in blocks.items():
        extra = f" canonical {b['canonical_format']:.3f}" if "canonical_format" in b else ""
        print(
            f"  {name:18s} n={b['n']:5d} acc={b['accuracy']:.4f} "
            f"ci=[{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]{extra}"
        )
