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
    from clpg.service.db import create_schema, make_engine
    from clpg.service.worker import Worker

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if metrics_port:
        from prometheus_client import start_http_server

        start_http_server(metrics_port)

    async def main() -> None:
        settings = get_settings()
        engine = make_engine(settings.database_url)
        await create_schema(engine)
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


if __name__ == "__main__":
    app()
