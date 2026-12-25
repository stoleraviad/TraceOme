"""Share durable ownership across the executor, direct service calls and the CLI."""

import fcntl
import os
import uuid
from pathlib import Path
from typing import Final

from traceome.domain.contracts import canonical_uuid
from traceome.interfaces.commands import RunServiceError
from traceome.settings import DBOS_LOCK_NAME

ADVANCE_WORKFLOW_PREFIX: Final = "advance:"
UNFINISHED_WORK: Final = (
    "Unfinished work belongs to another version or owner. Restore the original executor to resume."
)


def workflow_run_id(workflow_id: str) -> str | None:
    """Extract the canonical ``run_id`` from an ``advance:<run_id>:<nonce>`` workflow ID."""
    if not workflow_id.startswith(ADVANCE_WORKFLOW_PREFIX):
        return None
    parts = workflow_id.split(":")
    if len(parts) != 3 or not parts[2]:
        return None
    try:
        return canonical_uuid(parts[1], "run_id")
    except ValueError:
        return None


def new_workflow_id(run_id: str) -> str:
    return f"{ADVANCE_WORKFLOW_PREFIX}{canonical_uuid(run_id, 'run_id')}:{uuid.uuid4().hex}"


def _check_binding(database: Path) -> bool:
    """The directory keeps its DBOS identity across process exits and setting changes."""
    try:
        name = database.with_name(DBOS_LOCK_NAME).read_bytes()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise RunServiceError("runtime_unavailable", "Cannot verify the DBOS database.") from exc
    if name and name != os.fsencode(database.name):
        raise RunServiceError(
            "runtime_unavailable",
            "This data directory uses a different DBOS database. Restore TRACEOME_DBOS_DB_FILENAME.",
        )
    if name and not database.is_file():
        raise RunServiceError("runtime_unavailable", "The durable workflow database is missing.")
    return bool(name)


def acquire_database(database: Path) -> int:
    """Keep one server lock for this data directory. Its contents outlive the server."""
    owner = database.with_name(DBOS_LOCK_NAME)
    fd = os.open(owner, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunServiceError(
                "runtime_unavailable", "Another executor already owns the durable workflow database"
            ) from exc
        if not _check_binding(database):
            if not database.exists():
                database.touch(mode=0o600, exist_ok=False)
            os.write(fd, os.fsencode(database.name))
            os.fsync(fd)
        return fd
    except BaseException:
        os.close(fd)
        raise


def require_idle(database: Path, run_id: str) -> None:
    """A process exit releases the directory lock but leaves the durable workflow in charge."""
    if not _check_binding(database) and not database.exists():
        return
    from dbos import DBOS, DBOSClient

    if DBOS.workflow_id and workflow_run_id(DBOS.workflow_id) == run_id:
        return
    try:
        client = DBOSClient(
            system_database_url=f"sqlite:///{database}", retry_connection_errors=False
        )
        try:
            active = client.list_workflows(
                status=["PENDING", "ENQUEUED"],
                workflow_id_prefix=f"{ADVANCE_WORKFLOW_PREFIX}{run_id}:",
                limit=1,
                load_input=False,
                load_output=False,
            )
        finally:
            client.destroy()
    except Exception as exc:
        raise RunServiceError(
            "runtime_unavailable", "Cannot verify durable workflow ownership."
        ) from exc
    if active:
        raise RunServiceError("runtime_unavailable", UNFINISHED_WORK)
