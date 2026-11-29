"""Command line entry point."""

import json
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)
data_app = typer.Typer(no_args_is_help=True, help="Dataset builders")
app.add_typer(data_app, name="data")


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


if __name__ == "__main__":
    app()
