"""Run a single worker request inside the pinned image."""

import os
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from traceome.adapters.nebius import NebiusConfig, NebiusObjectStore
from traceome.adapters.transfer import fetch_verified_file
from traceome.domain.execution import WorkerToolVersions
from traceome.domain.handoffs import split_s3_uri
from traceome.domain.ports import ObjectStorePort, is_secret_env_key
from traceome.settings import Settings
from traceome.workflows.execution import (
    TOOL_VERSION_ENV,
    WORKER_IMAGE_ENV,
    CommandRunner,
    WorkerDownloadSpec,
    WorkerFailed,
    WorkerRequest,
    execute_worker_request,
)

_MIN_SECRET_CHARS = 4


def run_command(argv: Sequence[str], cwd: Path, log_path: Path) -> int:
    """Run each tool in a separate process group so interruption also stops descendants."""
    with log_path.open("ab") as log:
        proc = subprocess.Popen(
            list(argv), cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            return proc.wait()
        finally:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2)
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def _fetch(spec: WorkerDownloadSpec, destination: Path) -> None:
    fetch_verified_file(
        spec.urls,
        destination,
        expected_byte_count=spec.expected_byte_count,
        expected_md5=spec.expected_md5,
    )


def secret_values_from_env(environ: Mapping[str, str]) -> tuple[str, ...]:
    """Values of credential-like env vars that must never leave the worker in logs/receipts."""
    return tuple(
        sorted(
            {
                value
                for key, value in environ.items()
                if is_secret_env_key(key) and len(value) >= _MIN_SECRET_CHARS
            },
            key=len,
            reverse=True,
        )
    )


def tool_versions_from_env(environ: Mapping[str, str]) -> WorkerToolVersions:
    """Read the image-baked toolchain versions (``unknown`` outside the pinned image)."""
    return WorkerToolVersions(
        **{tool: environ.get(env_key) or "unknown" for tool, env_key in TOOL_VERSION_ENV.items()}
    )


def load_worker_request(locator: str, storage: ObjectStorePort) -> WorkerRequest:
    """Load and validate a ``WorkerRequest`` from either an ``s3://bucket/key`` URI or local file."""
    if locator.startswith("s3://"):
        bucket, key = split_s3_uri(locator)
        raw = storage.read_small(bucket, key)
    else:
        raw = Path(locator).read_bytes()
    return WorkerRequest.model_validate_json(raw)


def main(
    argv: Sequence[str] | None = None,
    *,
    storage: ObjectStorePort | None = None,
    scratch_dir: Path = Path("/scratch/traceome"),
    run_cmd: CommandRunner = run_command,
    environ: Mapping[str, str] | None = None,
) -> int:
    """CLI entrypoint executed inside the Parabricks worker container."""
    args = list(sys.argv[1:] if argv is None else argv)
    env = os.environ if environ is None else environ
    if len(args) != 1:
        sys.stderr.write("usage: worker <s3://bucket/request.json | request.json>\n")
        return 2
    if storage is None:
        storage = NebiusObjectStore(config=NebiusConfig.from_settings(Settings()))

    request = load_worker_request(args[0], storage)
    try:
        execute_worker_request(
            request,
            storage=storage,
            scratch_dir=scratch_dir,
            run_cmd=run_cmd,
            fetch=_fetch,
            worker_sha256=env.get("TRACEOME_WORKER_SHA256") or None,
            image=env.get(WORKER_IMAGE_ENV) or "unknown",
            tool_versions=tool_versions_from_env(env),
            secret_values=secret_values_from_env(env),
        )
    except WorkerFailed as exc:
        sys.stderr.write(f"{exc}\n")
        if exc.receipt.status == "interrupted" and exc.receipt.exit_code:
            return exc.receipt.exit_code
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
