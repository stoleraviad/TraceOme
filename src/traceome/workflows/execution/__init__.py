"""Stage approved inputs, execute or reuse work and prove its outputs."""

from traceome.workflows.execution.models import (
    FASTA_ROLE,
    OUTPUT_CONTRACT,
    REFERENCE_INDEX_SUFFIXES,
    TOOL_VERSION_ENV,
    WORKER_IMAGE_ENV,
    WORKER_TOOL_VERSIONS,
    ExecutionDeps,
    VerifiedWorkerInput,
    WorkerDownloadSpec,
    WorkerObjectSpec,
    WorkerReceipt,
    WorkerRequest,
)
from traceome.workflows.execution.preflight import local_worker_sha256
from traceome.workflows.execution.stage import (
    EXECUTION_FAULT_OPTIONS,
    make_execution_runner,
    run_execution,
)
from traceome.workflows.execution.verification import find_prepared_reference, find_reuse_pointer
from traceome.workflows.execution.worker import CommandRunner, WorkerFailed, execute_worker_request

__all__ = [
    "CommandRunner",
    "EXECUTION_FAULT_OPTIONS",
    "ExecutionDeps",
    "FASTA_ROLE",
    "OUTPUT_CONTRACT",
    "REFERENCE_INDEX_SUFFIXES",
    "TOOL_VERSION_ENV",
    "VerifiedWorkerInput",
    "WORKER_IMAGE_ENV",
    "WORKER_TOOL_VERSIONS",
    "WorkerDownloadSpec",
    "WorkerFailed",
    "WorkerObjectSpec",
    "WorkerReceipt",
    "WorkerRequest",
    "execute_worker_request",
    "find_prepared_reference",
    "find_reuse_pointer",
    "local_worker_sha256",
    "make_execution_runner",
    "run_execution",
]
