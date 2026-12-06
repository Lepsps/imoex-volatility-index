FROM python:3.12.14-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.12.10 /uv /usr/local/bin/uv
WORKDIR /app

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-python-downloads \
    && groupadd --system imoex \
    && useradd --system --gid imoex --create-home imoex \
    && install -d -o imoex -g imoex /app/runtime /app/certs

COPY --chown=imoex:imoex . /app/
USER imoex
EXPOSE 8501

CMD ["/opt/venv/bin/uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8501"]
