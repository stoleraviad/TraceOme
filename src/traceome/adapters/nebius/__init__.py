"""Nebius AI Cloud adapters: S3 ObjectStore (CRC32C), Serverless AI Jobs (CLI 0.12.313)."""

from traceome.adapters.checksums import (
    crc32c_composite_base64,
    crc32c_raw,
    crc32c_update,
)
from traceome.adapters.nebius.cli import CliExecutor, NebiusCli, NebiusConfig
from traceome.adapters.nebius.jobs import (
    SPEC_DIGEST_LABEL,
    NebiusJobRunner,
    build_create_args,
)
from traceome.adapters.nebius.prices import NebiusPriceSource
from traceome.adapters.nebius.secrets import NebiusSecretStash
from traceome.adapters.nebius.storage import (
    NebiusObjectStore,
    create_nebius_s3_client,
)
from traceome.domain.contracts import crc32c_base64
from traceome.domain.ports import compute_job_spec_digest

__all__ = [
    "CliExecutor",
    "NebiusCli",
    "NebiusConfig",
    "NebiusJobRunner",
    "NebiusObjectStore",
    "NebiusPriceSource",
    "NebiusSecretStash",
    "SPEC_DIGEST_LABEL",
    "build_create_args",
    "compute_job_spec_digest",
    "crc32c_base64",
    "crc32c_composite_base64",
    "crc32c_raw",
    "crc32c_update",
    "create_nebius_s3_client",
]
