"""Base-model pass rates on candidate training prompts (k samples each at the training
temperature), used to drop prompts whose GRPO advantage would be zero."""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from clpg.data.build import read_jsonl
from clpg.scoring.registry import score_sample


def passrate(
    model: str,
    data_dir: Path,
    train_file: str,
    out: Path,
    n: int,
    k: int = 8,
    temperature: float = 1.0,
    max_tokens: int = 512,
    max_prompt_tokens: int = 3072,
    seed: int = 0,
) -> dict[str, Any]:
    from vllm import SamplingParams

    from clpg.inference.offline import OfflineEvaluator

    pool = read_jsonl(data_dir / train_file)
    random.Random(seed).shuffle(pool)
    ev = OfflineEvaluator(
        model, max_model_len=max_prompt_tokens + max_tokens, enable_lora=False, seed=seed
    )
    cand = pool[: int(n * 1.15)]
    prompts, lens = ev.prompts(cand)
    keep = [
        (s, p) for s, p, ln in zip(cand, prompts, lens, strict=True) if ln <= max_prompt_tokens
    ][:n]
    params = SamplingParams(n=k, temperature=temperature, max_tokens=max_tokens, seed=seed)
    t0 = time.perf_counter()
    outs = ev.llm.generate([p for _, p in keep], params, use_tqdm=False)
    gen_s = time.perf_counter() - t0
    hist: Counter[int] = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for (s, _), o in zip(keep, outs, strict=True):
            passed = sum(score_sample(s, c.text, c.finish_reason).correct for c in o.outputs)
            hist[passed] += 1
            f.write(json.dumps({"id": s.id, "passed": passed, "k": k}) + "\n")
    summary = {
        "model": model,
        "n": len(keep),
        "k": k,
        "temperature": temperature,
        "histogram": {str(i): hist[i] for i in range(k + 1)},
        "informative": sum(hist[i] for i in range(1, k)) / max(len(keep), 1),
        "generate_seconds": gen_s,
        "git_sha": os.environ.get("CLPG_GIT_SHA", "unknown"),
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
