from clpg import __version__
from clpg.config import Settings


def test_version() -> None:
    assert __version__


def test_settings_env(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("CLPG_WORKER_CONCURRENCY", "7")
    assert Settings().worker_concurrency == 7
