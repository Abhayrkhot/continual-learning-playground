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


if __name__ == "__main__":
    app()
