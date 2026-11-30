# Production image: API + worker (same image, different command) with the built web app.
FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-fund --no-audit
COPY web/ ./
RUN npx vite build

FROM python:3.12-slim-bookworm AS app
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra tokenizer
COPY src/ src/
RUN uv sync --frozen --no-dev --extra tokenizer
COPY --from=web /web/dist /app/web/dist
RUN useradd --system --uid 10001 clpg && mkdir -p /home/clpg && chown clpg /home/clpg
USER clpg
ENV HOME=/home/clpg HF_HOME=/home/clpg/.cache/huggingface
EXPOSE 8000
CMD ["clpg", "service", "api", "--web-dist", "/app/web/dist"]
