"""Command line entry point."""

import json
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)
data_app = typer.Typer(no_args_is_help=True, help="Dataset builders")
app.add_typer(data_app, name="data")
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation")
app.add_typer(eval_app, name="eval")
svc_app = typer.Typer(no_args_is_help=True, help="Evaluation service")
app.add_typer(svc_app, name="service")
train_app = typer.Typer(no_args_is_help=True, help="GRPO post-training")
app.add_typer(train_app, name="train")


@app.command()
def version() -> None:
    """Print the package version."""
    from clpg import __version__

    typer.echo(__version__)


@data_app.command("build")
def data_build(
    raw: Annotated[Path, typer.Option(help="Directory with the raw downloads")] = Path("data/raw"),
    out: Annotated[Path, typer.Option(help="Output directory")] = Path("data"),
) -> None:
    """Build train / val / held-out suites and data/manifest.json."""
    from clpg.data.build import build

    manifest = build(raw, out)
    Path("results").mkdir(exist_ok=True)
    Path("results/data_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    typer.echo(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))
    for rel, info in manifest["files"].items():
        typer.echo(f"{info['n']:>7}  {rel}")


@eval_app.command("offline")
def eval_offline(
    model: Annotated[str, typer.Option(help="Model name from clpg.models")],
    run_id: Annotated[str, typer.Option(help="Output directory name")],
    suites: Annotated[list[str], typer.Option(help="val, heldout, or data-relative files")] = [  # noqa: B006
        "val"
    ],
    data_dir: Annotated[Path, typer.Option()] = Path("data"),
    out: Annotated[Path, typer.Option()] = Path("results/runs"),
    adapter: Annotated[str | None, typer.Option(help="LoRA adapter directory")] = None,
    limit: Annotated[int | None, typer.Option(help="First N samples per file")] = None,
    seed: int = 0,
) -> None:
    """Generate with vLLM (greedy) and score every sample."""
    from clpg.inference.offline import run_offline

    summary = run_offline(
        model, data_dir, suites, out, run_id, adapter=adapter, limit=limit, seed=seed
    )
    for name, block in summary["suites"].items():
        typer.echo(f"{name:20s} n={block['n']:5d} acc={block['accuracy']:.4f}")
    if "primary" in summary:
        typer.echo(
            f"{'PRIMARY':20s} n={summary['primary']['n']:5d} acc={summary['primary']['accuracy']:.4f}"
        )
    r = summary["run"]
    typer.echo(
        f"generate {r['generate_seconds']:.1f}s  score {r['score_seconds']:.1f}s  {r['gpu']}"
    )


@eval_app.command("rescore")
def eval_rescore(
    run_dirs: Annotated[list[Path], typer.Argument(help="Offline run directories")],
    data_dir: Annotated[Path, typer.Option()] = Path("data"),
) -> None:
    """Re-score stored completions with the current scorer (no model), in place."""
    from clpg.inference.offline import rescore_run

    for d in run_dirs:
        s = rescore_run(d, data_dir)
        r = s["run"].get("rescored") or {}
        typer.echo(
            f"{d.name}: scorer v{s['scorer_version']}, {r.get('changed_outcomes', 0)} outcomes "
            f"changed, primary {s.get('primary', {}).get('accuracy', float('nan')):.4f}"
        )


@eval_app.command("checkpoints")
def eval_checkpoints(
    model: Annotated[str, typer.Option()],
    run_dir: Annotated[Path, typer.Option(help="Training output directory")],
    data_dir: Annotated[Path, typer.Option()] = Path("data"),
    select_suite: str = "fc_val",
    guard_suite: Annotated[
        list[str] | None, typer.Option(help="Overrides the run config's guard_suites")
    ] = None,
    tag: Annotated[str, typer.Option(help="Write selection{tag}.json and val{tag}/")] = "",
) -> None:
    """Score the start and every checkpoint on the validation suites and select the best."""
    from clpg.inference.offline import sweep_checkpoints

    sel = sweep_checkpoints(model, run_dir, data_dir, select_suite, guard_suite, tag=tag)
    for c in sel["curve"]:
        typer.echo(json.dumps(c))
    typer.echo(f"guard: {json.dumps(sel['guard'])}")
    typer.echo(f"best: {json.dumps(sel['best'])}")


@train_app.command("passrate")
def train_passrate(
    model: Annotated[str, typer.Option()],
    out: Annotated[Path, typer.Option()],
    n: Annotated[int, typer.Option(help="Prompts to sample")] = 20000,
    k: int = 8,
    train_file: str = "train/fc_train.jsonl",
    data_dir: Annotated[Path, typer.Option()] = Path("data"),
    seed: int = 0,
) -> None:
    """Pass rate of the base model on candidate training prompts (k samples, T=1)."""
    from clpg.training.passrate import passrate

    typer.echo(json.dumps(passrate(model, data_dir, train_file, out, n, k, seed=seed), indent=2))


@train_app.command("grpo")
def train_grpo(
    config: Annotated[Path, typer.Option(help="TOML config")],
    out: Annotated[Path, typer.Option(help="Output directory")],
    data_dir: Annotated[Path, typer.Option()] = Path("data"),
    seed: int | None = None,
    max_steps: int | None = None,
    passrate_file: str | None = None,
    init_adapter: str | None = None,
) -> None:
    """Run GRPO + LoRA."""
    from clpg.training.grpo import TrainConfig, train

    cfg = TrainConfig.from_toml(
        config,
        seed=seed,
        max_steps=max_steps,
        passrate_file=passrate_file,
        init_adapter=init_adapter,
    )
    typer.echo(f"final adapter: {train(cfg, data_dir, out)}")


@svc_app.command("api")
def service_api(
    host: str = "0.0.0.0",
    port: int = 8000,
    web_dist: Annotated[Path | None, typer.Option(help="Serve the built web app")] = None,
    workers: int = 1,
) -> None:
    """Run the HTTP API."""
    import uvicorn

    from clpg.service.app import create_app

    uvicorn.run(
        create_app(web_dist=web_dist),
        host=host,
        port=port,
        log_level="info",
        access_log=False,
        workers=workers if workers > 1 else None,
    )


@svc_app.command("worker")
def service_worker(
    metrics_port: Annotated[int | None, typer.Option(help="Prometheus port")] = None,
) -> None:
    """Run an eval worker until SIGTERM/SIGINT (the current run is handed back on shutdown)."""
    import asyncio
    import logging
    import signal

    from clpg.config import get_settings
    from clpg.service.db import make_engine, migrate
    from clpg.service.worker import Worker

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if metrics_port:
        from prometheus_client import start_http_server

        start_http_server(metrics_port)

    async def main() -> None:
        settings = get_settings()
        engine = make_engine(settings.database_url)
        await migrate(engine)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        worker = Worker(engine, settings)
        try:
            await worker.run_forever(stop)
        finally:
            await worker.close()
            await engine.dispose()

    asyncio.run(main())


@svc_app.command("load")
def service_load(
    files: Annotated[list[Path], typer.Argument(help="Sample JSONL files")],
    url: str = "http://localhost:8000",
) -> None:
    """Upload sample files to a running API."""
    import httpx

    for f in files:
        with f.open("rb") as fh:
            r = httpx.post(f"{url}/api/samples", files={"file": (f.name, fh)}, timeout=300)
        r.raise_for_status()
        typer.echo(f"{f}: {r.json()['by_suite']}")


@svc_app.command("import-run")
def service_import_run(
    run_dirs: Annotated[list[Path], typer.Argument(help="Offline run dirs (samples.jsonl.gz)")],
    url: str = "http://localhost:8000",
) -> None:
    """Upload offline runs as traces; the service re-scores them (scoring only, no model)."""
    import httpx

    for d in run_dirs:
        run = json.loads((d / "summary.json").read_text()).get("run", {})
        label = run.get("hf_id") or run.get("model")
        if run.get("adapter"):
            label = f"{label} + {Path(run['adapter']).parent.parent.name}"
        r = httpx.post(
            f"{url}/api/traces",
            data={"name": d.name, "model_label": label},
            files={"file": ("samples.jsonl.gz", (d / "samples.jsonl.gz").read_bytes())},
            timeout=600,
        )
        r.raise_for_status()
        rep = r.json()
        typer.echo(
            f"{d.name}: run {rep['run_id']}, {rep['accepted']} accepted, {rep['rejected']} rejected"
        )


@svc_app.command("import-training")
def service_import_training(
    run_dir: Annotated[Path, typer.Argument(help="Exported training dir (metrics.jsonl, ...)")],
    url: str = "http://localhost:8000",
    name: str | None = None,
    selection: Annotated[str, typer.Option(help="Sweep file in run_dir")] = "selection.json",
) -> None:
    """Upload a training run's telemetry; the checkpoint sweep becomes the val/* curves."""
    import httpx

    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    sel = run_dir / selection
    if sel.exists():
        for c in json.loads(sel.read_text())["curve"]:
            vals = {
                f"val/{k}": v
                for k, v in c.items()
                if k not in ("step", "adapter") and isinstance(v, (int, float))
            }
            lines.append(json.dumps({"step": c["step"], **vals}))
    cfg = json.loads((run_dir / "config.json").read_text())
    files: dict[str, tuple[str, bytes]] = {"metrics": ("metrics.jsonl", "\n".join(lines).encode())}
    roll = run_dir / "rollouts.jsonl.gz"
    if roll.exists():
        files["rollouts"] = ("rollouts.jsonl.gz", roll.read_bytes())
    data = {
        "name": name or run_dir.name,
        "model_label": cfg.get("model"),
        "config": json.dumps(cfg),
    }
    r = httpx.post(f"{url}/api/training/import", data=data, files=files, timeout=600)
    r.raise_for_status()
    typer.echo(json.dumps(r.json()))


if __name__ == "__main__":
    app()
