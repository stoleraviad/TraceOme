# syntax=docker/dockerfile:1.7

# TraceOme Parabricks CPU/GPU worker `i6c` (Host-Build -> Container-Push policy, docs/development.md §6).
# Digest-pinned NVIDIA Clara Parabricks 4.8.0-1 base (Ubuntu 22.04). E4: uv, bwa, samtools and CPython are
# pinned to exact versions; the same ARG values are baked into the image env so every WorkerReceipt records
# the toolchain (and Stage 2 binds it into prepared_reference_prefix). Per-job identities arrive only via
# the S3 WorkerRequest JSON passed to ENTRYPOINT; credentials only via SecretStash `--env-secret`.
FROM nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1@sha256:3525d2d414e23f02677b17b9e53311a4888bfceb5aada84686c68bebb1e2da54
ARG WORKER_SHA256
ARG PARABRICKS_VERSION=4.8.0-1
ARG BWA_VERSION=0.7.17-6
ARG SAMTOOLS_VERSION=1.13-4
ARG PYTHON_VERSION=3.12.16

LABEL org.opencontainers.image.base.name="nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1@sha256:3525d2d414e23f02677b17b9e53311a4888bfceb5aada84686c68bebb1e2da54" \
      io.traceome.parabricks.version="${PARABRICKS_VERSION}" \
      io.traceome.bwa.version="${BWA_VERSION}" \
      io.traceome.samtools.version="${SAMTOOLS_VERSION}" \
      io.traceome.worker.request-schema="traceome.parabricks-worker-request/3" \
      io.traceome.worker.receipt-schema="traceome.parabricks-worker-receipt/3" \
      io.traceome.worker.failure-schema="traceome.parabricks-worker-failure/1" \
      io.traceome.worker.operations="runtime_smoke,pull_reference,prepare_reference,consume_prepared_reference" \
      io.traceome.worker.sha256="${WORKER_SHA256}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/traceome/python \
    TRACEOME_WORKER_SHA256="${WORKER_SHA256}" \
    TRACEOME_PARABRICKS_VERSION="${PARABRICKS_VERSION}" \
    TRACEOME_BWA_VERSION="${BWA_VERSION}" \
    TRACEOME_SAMTOOLS_VERSION="${SAMTOOLS_VERSION}"

WORKDIR /opt/traceome

# Pinned uv binary from its versioned image (no `curl | sh` installer).
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /uvx /usr/local/bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bwa=${BWA_VERSION} \
        samtools=${SAMTOOLS_VERSION} \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && test "$(dpkg-query -W -f='${Version}' bwa)" = "${BWA_VERSION}" \
    && test "$(dpkg-query -W -f='${Version}' samtools)" = "${SAMTOOLS_VERSION}" \
    && useradd --create-home --shell /bin/bash traceome \
    && mkdir -p /opt/traceome /scratch/traceome \
    && /usr/local/bin/uv venv --python "${PYTHON_VERSION}" --managed-python /opt/traceome/venv

COPY containers/parabricks-worker/requirements.txt /opt/traceome/requirements.txt
RUN /usr/local/bin/uv pip install --python /opt/traceome/venv/bin/python --no-cache \
        -r /opt/traceome/requirements.txt \
    && rm -f /opt/traceome/requirements.txt

COPY pyproject.toml README.md /opt/traceome/
COPY src/traceome /opt/traceome/src/traceome
RUN test -n "${WORKER_SHA256}" \
    && printf '%s  %s\n' "${WORKER_SHA256}" /opt/traceome/src/traceome/workflows/execution/worker.py | sha256sum --check --strict \
    && /usr/local/bin/uv pip install --python /opt/traceome/venv/bin/python --no-cache --no-deps /opt/traceome \
    && chown -R traceome:traceome /opt/traceome /scratch/traceome

USER traceome

RUN command -v bwa >/dev/null \
    && command -v samtools >/dev/null \
    && /opt/traceome/venv/bin/python -c "import sys; assert sys.version_info[:3] == tuple(int(p) for p in '${PYTHON_VERSION}'.split('.')), sys.version; import traceome.interfaces.worker as w; from traceome.adapters.nebius import NebiusConfig, NebiusObjectStore; from traceome.settings import Settings; from traceome.workflows.execution import WORKER_TOOL_VERSIONS as v; assert (v.parabricks, v.bwa, v.samtools) == ('${PARABRICKS_VERSION}', '${BWA_VERSION}', '${SAMTOOLS_VERSION}'), v; assert 'pydantic_ai' not in sys.modules and 'pysam' not in sys.modules, list(sys.modules); print('worker ok:', w.__file__)"

ENTRYPOINT ["/opt/traceome/venv/bin/python", "-m", "traceome.interfaces.worker"]
