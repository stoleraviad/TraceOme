"""Concrete ``BioToolsPort`` adapter wrapping pysam's bundled C bcftools/samtools/htslib."""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from traceome.adapters.checksums import hash_local_file
from traceome.adapters.policies import BIOTOOLS_POLICY, BioToolsPolicy
from traceome.domain.contracts import ArtifactProof, sha256_bytes
from traceome.domain.faults import ProviderError
from traceome.domain.ports import (
    ObjectReceipt,
    ToolCommandResult,
    ToolName,
    VcfHeaderInfo,
    VcfRegionQuery,
)
from traceome.observability import traced_span

_CONTIG_ID_RE = re.compile(r"^##contig=<[^>]*\bID=([^,>]+)")
_PRESIGNED_PARAM_RE = re.compile(r"(X-Amz-[A-Za-z0-9_-]+=)[^&\s]+", re.IGNORECASE)
_END_SENTINEL_RE = re.compile(rb"(?:^|(?<=\n))(?:\.|[0-9]+)\x1f")
_INHERITED_SAFE_ENV_KEYS = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "CURL_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)
ALLOWED_S3_ENV_KEYS = frozenset(
    {
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_DEFAULT_REGION",
        "AWS_PROFILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_CONFIG_FILE",
        "HTS_S3_HOST",
        "HTS_S3_ADDRESS_STYLE",
        "HTS_S3_READ_PART_SIZE",
        "HTS_S3_V2",
        "CURL_CA_BUNDLE",
    }
)


def parse_vcf_header_text(raw_header: str) -> VcfHeaderInfo:
    """Extract sample names and declared contig IDs from raw VCF/gVCF header text."""
    contigs: list[str] = []
    samples: list[str] = []
    for line in raw_header.splitlines():
        if line.startswith("##contig="):
            match = _CONTIG_ID_RE.match(line)
            if match is not None:
                contigs.append(match.group(1))
        elif line.startswith("#CHROM"):
            columns = line.split("\t")
            if len(columns) > 9:
                samples.extend(col for col in columns[9:] if col)
    return VcfHeaderInfo(
        samples=tuple(samples),
        contigs=tuple(contigs),
        raw_header=raw_header,
    )


def _format_target_uri(vcf_uri: str, index_path: str | None) -> str:
    cleaned = vcf_uri.strip()
    if not cleaned:
        raise ProviderError("rejected", "empty_vcf_uri")
    if cleaned.startswith("-"):
        raise ProviderError("rejected", "vcf_uri_cannot_start_with_dash")
    if index_path is not None:
        idx = index_path.strip()
        if not idx:
            raise ProviderError("rejected", "empty_vcf_index_path")
        if idx.startswith("-"):
            raise ProviderError("rejected", "vcf_index_cannot_start_with_dash")
        if not Path(idx).is_absolute():
            raise ProviderError("rejected", "vcf_index_must_be_absolute")
        return f"{cleaned}##idx##{idx}"
    return cleaned


def _build_subprocess_env(s3_env: Mapping[str, str] | None) -> dict[str, str]:
    """Build a minimal child env so parent app secrets never leak into C tool processes."""
    env: dict[str, str] = {}
    for key in _INHERITED_SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    if s3_env:
        unknown = sorted(set(s3_env) - ALLOWED_S3_ENV_KEYS)
        if unknown:
            raise ProviderError(
                "rejected",
                "disallowed_biotool_env_keys",
                {"keys": ", ".join(unknown)},
            )
        env.update(s3_env)
    return env


def _sanitized_stderr_head(
    stderr: bytes,
    *,
    s3_env: Mapping[str, str] | None = None,
    max_chars: int = BIOTOOLS_POLICY.stderr_max_chars,
) -> str:
    text = stderr.decode("utf-8", errors="replace").strip()
    text = _PRESIGNED_PARAM_RE.sub(r"\1REDACTED", text)
    if s3_env:
        for secret_key in ("AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
            secret_val = s3_env.get(secret_key)
            if secret_val:
                text = text.replace(secret_val, "REDACTED")
    return text[:max_chars]


class PysamBioToolsAdapter:
    """Run bcftools and samtools in isolated processes.

    htslib caches indexes by basename in the working directory. Give each call its own
    directory. Pass credentials through the S3 environment so they stay out of argv.
    """

    def __init__(
        self,
        *,
        bin_directory: Path | None = None,
        policy: BioToolsPolicy = BIOTOOLS_POLICY,
        work_dir: Path | None = None,
    ) -> None:
        self._bin_directory = bin_directory or (Path(sys.prefix) / "bin")
        # External constraint: bcftools/samtools run in a per-call cwd; index paths must be absolute.
        self._work_dir = work_dir.absolute() if work_dir is not None else None
        self._policy = policy
        self._index_dir: Path | None = None

    def _indexes(self) -> Path:
        """The folder verified indexes live in: ``<work_dir>/indexes``, never a call folder."""
        if self._index_dir is None:
            root = (
                self._work_dir
                if self._work_dir is not None
                else Path(tempfile.mkdtemp(prefix="traceome-indexes-"))
            )
            self._index_dir = root / "indexes"
            self._index_dir.mkdir(parents=True, exist_ok=True)
        return self._index_dir

    def _index_path(self, name: str, sha256: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]", "-", Path(name).name).strip("-.") or "index"
        return self._indexes() / f"{sha256[:16]}-{safe}"

    def verify_input(self, proof: ArtifactProof, remote: ObjectReceipt | None = None) -> None:
        expected = proof.identity
        if proof.location.startswith("s3://"):
            if not remote or proof.location != f"s3://{remote.bucket}/{remote.key}":
                raise ProviderError("semantic", "missing_verified_input")
            size, sha, checksums = (
                remote.byte_count,
                remote.sha256,
                (remote.crc32c, remote.full_crc32c),
            )
        else:
            try:
                size, sha, crc_b64 = hash_local_file(
                    proof.location,
                    compute_sha256=bool(expected.sha256),
                    compute_crc32c=bool(expected.crc32c),
                )
            except OSError as exc:
                raise ProviderError("semantic", "missing_verified_input") from exc
            checksums = (crc_b64, None)
        if (
            size != expected.byte_count
            or (expected.sha256 and sha != expected.sha256)
            or (expected.crc32c and expected.crc32c not in checksums)
        ):
            raise ProviderError("semantic", "input_differs_from_execution_proof")

    def place_index(self, name: str, data: bytes) -> str:
        """Write verified index bytes once (ADR 0007); identical bytes reuse the file."""
        digest = sha256_bytes(data)
        path = self._index_path(name, digest)
        if self.cached_index(name, digest) is None:
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(path)
        return str(path)

    def cached_index(self, name: str, sha256: str) -> str | None:
        """Return a placed index whose bytes still hash to ``sha256``."""
        path = self._index_path(name, sha256)
        if path.is_file() and sha256_bytes(path.read_bytes()) == sha256:
            return str(path)
        return None

    @contextlib.contextmanager
    def _call_folder(self, tool: ToolName) -> Iterator[Path]:
        """Keep call files under work_dir when supplied. Otherwise remove them on exit."""
        if self._work_dir is None:
            with tempfile.TemporaryDirectory(prefix=f"traceome-{tool}-") as tmp:
                yield Path(tmp)
            return
        self._work_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        yield Path(tempfile.mkdtemp(prefix=f"{stamp}-{tool}-", dir=self._work_dir))

    def _executable(self, tool: ToolName) -> Path:
        return self._bin_directory / f"traceome-{tool}"

    def run_bcftools(
        self,
        args: Sequence[str],
        *,
        stdin: bytes | None = None,
        timeout_seconds: float | None = None,
        s3_env: Mapping[str, str] | None = None,
    ) -> ToolCommandResult:
        """Run ``traceome-bcftools`` with strict shell-free argv and timeout."""
        with traced_span("traceome.adapters.biotools.bcftools"):
            return self._run_tool(
                "bcftools",
                args,
                stdin=stdin,
                timeout_seconds=(
                    self._policy.default_timeout_seconds
                    if timeout_seconds is None
                    else timeout_seconds
                ),
                s3_env=s3_env,
            )

    def read_vcf_header(
        self,
        vcf_uri: str,
        *,
        index_path: str | None = None,
        timeout_seconds: float | None = None,
        s3_env: Mapping[str, str] | None = None,
    ) -> VcfHeaderInfo:
        """Read header metadata (samples, contigs) via native C ``bcftools view -h``."""
        target = _format_target_uri(vcf_uri, index_path)
        result = self.run_bcftools(
            ("view", "-h", target),
            timeout_seconds=timeout_seconds,
            s3_env=s3_env,
        )
        if result.return_code != 0:
            raise ProviderError(
                "worker_failed",
                "bcftools_header_read_failed",
                {
                    "return_code": result.return_code,
                    "stderr_head": _sanitized_stderr_head(
                        result.stderr,
                        s3_env=s3_env,
                        max_chars=self._policy.stderr_max_chars,
                    ),
                },
            )
        return parse_vcf_header_text(result.stdout.decode("utf-8", errors="replace"))

    def query_vcf_regions(
        self,
        vcf_uri: str,
        regions: Sequence[VcfRegionQuery],
        *,
        format_spec: str = "%CHROM\t%POS\t%REF\t%ALT[\t%GT\t%DP\t%GQ]\n",
        index_path: str | None = None,
        timeout_seconds: float | None = None,
        s3_env: Mapping[str, str] | None = None,
    ) -> ToolCommandResult:
        """Query records overlapping exact intervals, including gVCF blocks.

        Request INFO/END explicitly so htslib loads block ends even when the caller only
        wants sample fields. Undefined tags print as dots. Strip the extra field on return.
        """
        if not regions:
            raise ProviderError("rejected", "empty_vcf_region_query")
        target = _format_target_uri(vcf_uri, index_path)
        unpacked_format = f"%INFO/END\x1f{format_spec}"
        with tempfile.TemporaryDirectory(prefix="traceome-regions-") as tmpdir:
            regions_path = Path(tmpdir) / "regions.tsv"
            lines = [f"{r.contig}\t{r.start}\t{r.end}\n" for r in regions]
            regions_path.write_text("".join(lines), encoding="utf-8")
            result = self.run_bcftools(
                (
                    "query",
                    "--allow-undef-tags",
                    "--regions-file",
                    str(regions_path),
                    "--regions-overlap",
                    "record",
                    "-f",
                    unpacked_format,
                    target,
                ),
                timeout_seconds=timeout_seconds,
                s3_env=s3_env,
            )
        if result.return_code != 0:
            raise ProviderError(
                "worker_failed",
                "bcftools_region_query_failed",
                {
                    "return_code": result.return_code,
                    "stderr_head": _sanitized_stderr_head(result.stderr, s3_env=s3_env),
                },
            )
        cleaned_stdout = _END_SENTINEL_RE.sub(b"", result.stdout)
        return result.validated_copy(update={"stdout": cleaned_stdout})

    def _run_tool(
        self,
        tool: ToolName,
        args: Sequence[str],
        *,
        stdin: bytes | None,
        timeout_seconds: float,
        s3_env: Mapping[str, str] | None,
    ) -> ToolCommandResult:
        if not args:
            raise ProviderError("rejected", f"empty_biotool_args:{tool}")
        if timeout_seconds <= 0:
            raise ProviderError("rejected", "biotool_timeout_must_be_positive")
        exe = self._executable(tool)
        if not exe.is_file():
            raise ProviderError("rejected", f"biotool_executable_missing:{tool}")
        env = _build_subprocess_env(s3_env)
        try:
            with self._call_folder(tool) as cwd:
                completed = subprocess.run(
                    [str(exe), *args],
                    input=stdin,
                    capture_output=True,
                    check=False,
                    shell=False,
                    timeout=timeout_seconds,
                    env=env,
                    cwd=cwd,
                )
        except subprocess.TimeoutExpired:
            raise ProviderError(
                "transient",
                f"biotool_timeout:{tool}",
                {"tool": tool, "timeout_seconds": timeout_seconds},
            ) from None
        except OSError as exc:
            raise ProviderError(
                "rejected",
                f"biotool_os_error:{tool}",
                {"error_type": type(exc).__name__},
            ) from None
        return ToolCommandResult(
            tool=tool,
            return_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
