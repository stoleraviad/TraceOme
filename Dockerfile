# syntax=docker/dockerfile:1.7

# TraceOme single-user application image (#44): serves both `traceome serve` (FastAPI + DBOS)
# and `traceome web` (NiceGUI), plus CLI/reaper and single-container `--embedded-api` (Nebius Devlab).
FROM python:3.12-slim-bookworm

ARG NEBIUS_CLI_VERSION=0.12.313
ARG INSTALL_NEBIUS_CLI=1

LABEL org.opencontainers.image.title="traceome-app" \
      org.opencontainers.image.description="TraceOme single-user control plane, NiceGUI workspace, and CLI" \
      io.traceome.nebius-cli.version="${NEBIUS_CLI_VERSION}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/opt/traceome/.venv/bin:/usr/local/bin:${PATH}" \
    TRACEOME_DATA_DIR="/data"

WORKDIR /opt/traceome

# Pinned uv binary (matches containers/parabricks-worker/Dockerfile).
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /uvx /usr/local/bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && if [ "${INSTALL_NEBIUS_CLI}" = "1" ]; then \
        arch="$(dpkg --print-architecture)"; \
        case "${arch}" in \
            amd64) nebius_arch="x86_64" ;; \
            arm64) nebius_arch="arm64" ;; \
            *) echo "Unsupported arch: ${arch}" >&2; exit 1 ;; \
        esac; \
        curl -fsSL "https://storage.eu-north1.nebius.cloud/cli/release/${NEBIUS_CLI_VERSION}/linux/${nebius_arch}/nebius" \
            -o /usr/local/bin/nebius \
        && chmod +x /usr/local/bin/nebius \
        && test "$(/usr/local/bin/nebius version)" = "${NEBIUS_CLI_VERSION}"; \
    fi \
    && useradd --create-home --shell /bin/bash traceome \
    && mkdir -p /opt/traceome /data /home/traceome/.nebius

COPY pyproject.toml uv.lock README.md /opt/traceome/
RUN uv sync --frozen --no-dev --no-install-project --extra observability

COPY src/traceome /opt/traceome/src/traceome
RUN uv sync --frozen --no-dev --extra observability \
    && chown -R traceome:traceome /opt/traceome /data /home/traceome/.nebius

USER traceome

# Build-time smoke test: CLI and bundled pysam biotools entry points work under non-root user.
RUN traceome --version && traceome-bcftools --version >/dev/null

EXPOSE 8000 8080
CMD ["traceome", "serve", "--host", "0.0.0.0", "--port", "8000"]
