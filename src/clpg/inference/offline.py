"""Offline batch evaluation with vLLM (Explorer GPUs).

Prompts come from `clpg.prompts.render` and completions are scored by
`clpg.scoring.registry.score_sample`: the same code the trainer and the service use. Decoding
is greedy so a run is a deterministic function of (model, adapter, data, code).
"""

from __future__ import annotations

import gzip
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

from clpg.analysis.summary import summarize
from clpg.data.build import read_jsonl
from clpg.models import get_model
from clpg.prompts import render
from clpg.schemas.core import Sample, Task
from clpg.scoring.registry import is_canonical_format, score_sample

SUITE_SETS = {
    "val": ["val/fc_val.jsonl", "val/gsm8k_val.jsonl"],
    "heldout": [
        "suites/fc_unseen.jsonl",
        "suites/bfcl_ast.jsonl",
        "suites/bfcl_irrelevance.jsonl",
        "suites/gsm8k_test.jsonl",
    ],
}


def load_samples(data_dir: Path, suites: list[str], limit: int | None = None) -> list[Sample]:
    files: list[str] = []
    for s in suites:
        files += SUITE_SETS.get(s, [s])
    out: list[Sample] = []
    for f in files:
        samples = read_jsonl(data_dir / f)
        out += samples[:limit] if limit else samples
    return out


def score_record(sample: Sample, text: str, finish_reason: str | None) -> dict[str, Any]:
    res = score_sample(sample, text, finish_reason)
    return {
        "id": sample.id,
        "suite": sample.suite,
        "category": sample.meta.get("category") or sample.meta.get("kind"),
        "completion": text,
        "finish_reason": finish_reason,
        "correct": res.correct,
        "score": res.score,
        "failure": res.failure.model_dump(mode="json", exclude_none=True) if res.failure else None,
        "canonical": is_canonical_format(sample, text),
    }


class OfflineEvaluator:
    """One vLLM engine; evaluates the base model and any number of LoRA adapters (hot-swapped)."""

    def __init__(
        self,
        model: str,
        max_model_len: int = 16384,
        enable_lora: bool = True,
        max_lora_rank: int = 64,
        seed: int = 0,
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM

        self.model = model
        self.spec = get_model(model)
        self.seed = seed
        self.tok = AutoTokenizer.from_pretrained(self.spec.hf_id)
        self.llm = LLM(
            model=self.spec.hf_id,
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=0.85,
            seed=seed,
            enable_prefix_caching=True,
            enable_lora=enable_lora,
            max_lora_rank=max_lora_rank,
        )
        self._lora_ids: dict[str, int] = {}

    def prompts(self, samples: list[Sample]) -> tuple[list[str], list[int]]:
        prompts = [render(s, self.tok, self.spec.chat_template_kwargs) for s in samples]
        lens = [len(self.tok(p, add_special_tokens=False).input_ids) for p in prompts]
        return prompts, lens

    def evaluate(
        self,
        samples: list[Sample],
        run_id: str,
        out_dir: Path,
        adapter: str | None = None,
        max_tokens_tool: int = 768,
        max_tokens_math: int = 1024,
        suites: list[str] | None = None,
    ) -> dict[str, Any]:
        import torch
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        prompts, prompt_lens = self.prompts(samples)
        max_new = [max_tokens_math if s.task is Task.math else max_tokens_tool for s in samples]
        params = [SamplingParams(temperature=0.0, max_tokens=m, seed=self.seed) for m in max_new]
        lora = None
        if adapter:
            lid = self._lora_ids.setdefault(adapter, len(self._lora_ids) + 1)
            lora = LoRARequest(f"a{lid}", lid, adapter)
        t0 = time.perf_counter()
        outputs = self.llm.generate(prompts, params, lora_request=lora, use_tqdm=False)
        gen_s = time.perf_counter() - t0

        records = []
        completion_tokens = 0
        t1 = time.perf_counter()
        for s, o, pl in zip(samples, outputs, prompt_lens, strict=True):
            c = o.outputs[0]
            rec = score_record(s, c.text, c.finish_reason)
            rec["prompt_tokens"] = pl
            rec["completion_tokens"] = len(c.token_ids)
            completion_tokens += len(c.token_ids)
            records.append(rec)
        score_s = time.perf_counter() - t1

        summary = summarize(records)
        summary["run"] = {
            "run_id": run_id,
            "model": self.model,
            "hf_id": self.spec.hf_id,
            "adapter": adapter,
            "suites": suites,
            "decoding": {
                "temperature": 0.0,
                "max_tokens_tool": max_tokens_tool,
                "max_tokens_math": max_tokens_math,
                "seed": self.seed,
            },
            "git_sha": os.environ.get("CLPG_GIT_SHA", "unknown"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "host": platform.node(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "n_samples": len(records),
            "generate_seconds": gen_s,
            "score_seconds": score_s,
            "completion_tokens": completion_tokens,
        }
        out = out_dir / run_id
        out.mkdir(parents=True, exist_ok=True)
        with gzip.open(out / "samples.jsonl.gz", "wt") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def run_offline(
    model: str,
    data_dir: Path,
    suites: list[str],
    out_dir: Path,
    run_id: str,
    adapter: str | None = None,
    limit: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    samples = load_samples(data_dir, suites, limit)
    ev = OfflineEvaluator(model, enable_lora=adapter is not None, seed=seed)
    return ev.evaluate(samples, run_id, out_dir, adapter=adapter, suites=suites)


def checkpoint_dirs(run_dir: Path) -> list[tuple[int, Path]]:
    out = []
    for d in (run_dir / "checkpoints").iterdir():
        if d.name.startswith("checkpoint-") and (d / "adapter_config.json").exists():
            out.append((int(d.name.split("-")[1]), d))
    return sorted(out)


def sweep_checkpoints(
    model: str, run_dir: Path, data_dir: Path, select_suite: str = "fc_val", seed: int = 0
) -> dict[str, Any]:
    """Score every saved adapter on the validation suites and pick the best on `select_suite`
    (ties go to the earlier step). Held-out suites are never touched here."""
    samples = load_samples(data_dir, ["val"])
    ev = OfflineEvaluator(model, seed=seed)
    curve = []
    for step, path in checkpoint_dirs(run_dir):
        summ = ev.evaluate(
            samples, f"step-{step}", run_dir / "val", adapter=str(path), suites=["val"]
        )
        curve.append(
            {
                "step": step,
                "adapter": str(path),
                **{k: v["accuracy"] for k, v in summ["suites"].items()},
            }
        )
    if not curve:
        raise RuntimeError(f"no checkpoints under {run_dir}")
    best = max(curve, key=lambda c: (c.get(select_suite, 0.0), -c["step"]))
    sel = {"select_suite": select_suite, "best": best, "curve": curve}
    (run_dir / "selection.json").write_text(json.dumps(sel, indent=2) + "\n")
    return sel
