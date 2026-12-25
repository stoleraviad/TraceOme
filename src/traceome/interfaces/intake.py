"""Intake reads a bounded paper once. HTTP callers supply its full upload digest."""

import hashlib
import os
import stat
from pathlib import Path
from typing import Final

from traceome.interfaces.commands import RunServiceError
from traceome.workflows.policies import PAPER_INTAKE_POLICY

PAPER_MEDIA_TYPES: Final[dict[str, str]] = {
    ".pdf": "application/pdf",
    ".xml": "application/xml",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
}


def read_paper(path: str, *, expected: str | None = None) -> tuple[bytes, str]:
    source = Path(path).expanduser()
    media_type = PAPER_MEDIA_TYPES.get(source.suffix.casefold())
    if not media_type:
        raise RunServiceError(
            "paper_refused", f"Unsupported paper type. Use {', '.join(sorted(PAPER_MEDIA_TYPES))}."
        )
    limit = PAPER_INTAKE_POLICY.max_paper_bytes
    flags = os.O_RDONLY | os.O_NONBLOCK
    if expected is not None:
        flags |= os.O_NOFOLLOW
    try:
        with os.fdopen(os.open(source, flags), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise RunServiceError("paper_refused", "Select a regular file.")
            data = stream.read(limit + 1)
    except OSError as exc:
        raise RunServiceError("paper_refused", "Paper unavailable. Select it again.") from exc
    if not data or len(data) > limit:
        raise RunServiceError("paper_refused", "Paper is empty or larger than the paper limit.")
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise RunServiceError("paper_refused", "The uploaded paper changed. Select it again.")
    return data, media_type
