"""Fast console entry points for pysam's bundled bcftools and samtools.

This module intentionally imports nothing from ``traceome`` so each subprocess
invocation avoids Pydantic/application import overhead while still enforcing
OS-level timeouts and avoiding pysam's in-process ``--output`` capture quirk.
"""

from __future__ import annotations

import sys
from typing import NoReturn


def _run(tool: str) -> NoReturn:
    import pysam.version  # type: ignore[import-untyped]
    from pysam.libcutils import _pysam_dispatch  # type: ignore[import-untyped]

    argv = sys.argv[1:]
    if argv == ["--version"]:
        version = getattr(pysam.version, f"__{tool}_version__")
        sys.stdout.write(f"{tool} {version}\nUsing htslib {pysam.version.__htslib_version__}\n")
        raise SystemExit(0)
    if not argv:
        sys.stderr.write(f"usage: traceome-{tool} <command> [arguments]\n")
        raise SystemExit(2)

    writes_file = any(
        arg in {"--output", "-o"}
        or arg.startswith("--output=")
        or (arg.startswith("-o") and len(arg) > 2)
        for arg in argv
    )
    status, stderr, stdout = _pysam_dispatch(
        tool,
        argv[0],
        argv[1:],
        catch_stdout=not writes_file,
    )
    for stream, captured in ((sys.stdout, stdout), (sys.stderr, stderr)):
        if captured:
            stream.buffer.write(
                captured if isinstance(captured, bytes) else captured.encode("utf-8")
            )
    raise SystemExit(status)


def bcftools() -> NoReturn:
    """Console script entry point for ``traceome-bcftools``."""
    _run("bcftools")
