"""FastAPI application factory."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Scope

from clpg import __version__
from clpg.config import Settings, get_settings
from clpg.service.api import compare, data, runs
from clpg.service.db import create_schema, make_engine


class SPAStaticFiles(StaticFiles):
    """Serve the built web app; unknown paths fall back to index.html for client-side routes."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as e:
            if e.status_code != 404 or path.startswith("api/"):
                raise
            return await super().get_response("index.html", scope)


REQS = Counter("clpg_http_requests_total", "HTTP requests", ["method", "route", "status"])
LAT = Histogram("clpg_http_request_seconds", "HTTP latency", ["method", "route"])


def create_app(
    settings: Settings | None = None,
    engine: AsyncEngine | None = None,
    web_dist: Path | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        own = engine is None
        app.state.engine = engine or make_engine(settings.database_url)
        await create_schema(app.state.engine)
        yield
        if own:
            await app.state.engine.dispose()

    app = FastAPI(title="Eval Playground API", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def metrics_mw(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        t0 = time.perf_counter()
        resp = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        LAT.labels(request.method, path).observe(time.perf_counter() - t0)
        REQS.labels(request.method, path, str(resp.status_code)).inc()
        return resp

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.include_router(runs.router)
    app.include_router(compare.router)
    app.include_router(data.router)
    if web_dist and web_dist.is_dir():
        app.mount("/", SPAStaticFiles(directory=web_dist, html=True), name="web")
    return app
