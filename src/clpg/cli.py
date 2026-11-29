"""Command line entry point."""

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def version() -> None:
    """Print the package version."""
    from clpg import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
