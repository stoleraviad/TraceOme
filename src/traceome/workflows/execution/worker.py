"""Execute a worker request and record each step, verified output or failure."""

import gzip
import shutil
import signal
import tarfile
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FrameType

from traceome.domain.contracts import ARTIFACT_IO_POLICY, canonical_json
from traceome.domain.execution import SourceDrift, WorkerToolVersions
from traceome.domain.faults import ProviderCode, ProviderError
from traceome.domain.ports import ObjectStorePort
from traceome.workflows.execution.models import (
    FASTA_ROLE,
    LOG_ROLE_PREFIX,
    MAX_FAILURE_TAIL_LINES,
    OUTPUT_CONTRACT,
    PREPARED_REF_ROLE_PREFIX,
    REFERENCE_INDEX_SUFFIXES,
    VerifiedWorkerInput,
    WorkerDownloadSpec,
    WorkerFailureReceipt,
    WorkerObjectSpec,
    WorkerReceipt,
    WorkerRequest,
)

CommandRunner = Callable[[Sequence[str], Path, Path], int]
"""``(argv, cwd, log_path) -> exit_code``; combined stdout+stderr are appended to ``log_path``."""

REDACTED = "[REDACTED]"
_FASTA_SUFFIXES = (".fa", ".fna", ".fasta")
_SIGTERM_EXIT_CODE = 143
ReferenceFetcher = Callable[[WorkerDownloadSpec, Path], None]


class WorkerStepFailed(Exception):
    """One named worker step failed (non-zero exit, exception, or output contract breach)."""

    def __init__(self, step: str, *, exit_code: int | None, detail: str) -> None:
        super().__init__(f"{step} failed (exit_code={exit_code}): {detail}")
        self.step = step
        self.exit_code = exit_code
        self.detail = detail


class WorkerInterrupted(WorkerStepFailed):
    """The worker received SIGTERM (e.g. Nebius 60s spot preemption notice)."""

    def __init__(self, step: str) -> None:
        super().__init__(
            step,
            exit_code=_SIGTERM_EXIT_CODE,
            detail="received SIGTERM (interrupted / spot preemption)",
        )


class SourceDrifted(WorkerStepFailed):
    """The publisher checksum failed on both attempts."""

    def __init__(self, drift: SourceDrift) -> None:
        super().__init__(
            "source_drifted",
            exit_code=None,
            detail=(
                f"{drift.url}: publisher MD5 {drift.expected_md5} but fetched "
                f"{drift.actual_md5} on {drift.attempts} attempts"
            ),
        )
        self.drift = drift


def _fetch_reference_source(
    fetch: ReferenceFetcher, source: WorkerDownloadSpec, destination: Path
) -> None:
    """Retry a publisher checksum mismatch once before recording a source conflict."""
    for attempt in (1, 2):
        try:
            fetch(source, destination)
            return
        except ProviderError as exc:
            if exc.code != ProviderCode.TRANSFER_SOURCE_MD5_DRIFTED or source.expected_md5 is None:
                raise
            if attempt == 2:
                actual = exc.evidence.get("actual")
                raise SourceDrifted(
                    SourceDrift(
                        url=source.urls[0],
                        expected_md5=source.expected_md5.lower(),
                        actual_md5=str(actual) if actual else "unknown",
                    )
                ) from exc


class WorkerFailed(Exception):
    """Raised by ``execute_worker_request`` after the failure receipt has been written."""

    def __init__(self, receipt: WorkerFailureReceipt) -> None:
        super().__init__(f"worker failed at step {receipt.step!r} (exit_code={receipt.exit_code})")
        self.receipt = receipt


def redact(text: str, secrets: Sequence[str]) -> str:
    """Replace every secret occurrence (longest first) with ``[REDACTED]``."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    return text


def _clean_prefix(prefix: str) -> str:
    return prefix.strip("/")


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> list[Path]:
    """Safely extract a tar/tar.gz bundle preventing path traversal and symlink escapes."""
    extracted: list[Path] = []
    root = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tar:
        for member in tar.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"refusing unsafe tar member: {member.name}")
            if not member.isfile():
                continue
            target = (dest_dir / Path(member.name).name).resolve()
            if target.parent != root:
                raise ValueError(f"tar member escapes destination directory: {member.name}")
            src = tar.extractfile(member)
            if src is None:
                continue
            with src, target.open("wb") as out:
                shutil.copyfileobj(src, out, ARTIFACT_IO_POLICY.copy_chunk_bytes)
            extracted.append(target)
    return extracted


def _decompress_gzip_fasta(gz_path: Path) -> Path:
    """Decompress a ``.fna.gz``/``.fa.gz`` file into an uncompressed plain FASTA beside it."""
    plain_name = gz_path.name[:-3] if gz_path.name.endswith(".gz") else f"{gz_path.name}.fa"
    plain_path = gz_path.with_name(plain_name)
    with gzip.open(gz_path, "rb") as src, plain_path.open("wb") as dst:
        shutil.copyfileobj(src, dst, ARTIFACT_IO_POLICY.copy_chunk_bytes)
    gz_path.unlink()
    return plain_path


def _reference_outputs(primary_fasta: Path) -> list[tuple[str, Path]]:
    """Map the FASTA and existing index files to their declared output roles."""
    outputs = [(FASTA_ROLE, primary_fasta)]
    for suffix, role in REFERENCE_INDEX_SUFFIXES.items():
        candidate = primary_fasta.with_name(primary_fasta.name + suffix)
        if candidate.is_file():
            outputs.append((role, candidate))
    return outputs


def _tail_lines(path: Path, limit: int = MAX_FAILURE_TAIL_LINES) -> str:
    if not path.is_file():
        return ""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return "".join(deque(handle, maxlen=limit)).rstrip("\n")


def build_parabricks_commands(
    request: WorkerRequest,
    *,
    ref_fasta: Path,
    fastq_paths: Sequence[Path],
    work_dir: Path,
) -> tuple[tuple[str, ...], ...]:
    """Build deterministic ``pbrun`` argv vectors for ``consume_prepared_reference`` (always gVCF).

    Supports single-end (odd/1 FASTQ) and single- or multi-lane paired-end (even >= 2 FASTQs,
    ordered as consecutive ``(R1, R2)`` lane pairs).
    """
    if not fastq_paths:
        raise ValueError("consume_prepared_reference requires at least one FASTQ input")
    files = OUTPUT_CONTRACT["consume_prepared_reference"].files(request.output_stem)
    out_bam = work_dir / files["bam"]
    out_gvcf = work_dir / files["gvcf"]

    fq2bam_cmd: list[str] = [
        "pbrun",
        "fq2bam",
        "--ref",
        str(ref_fasta),
        "--out-bam",
        str(out_bam),
    ]
    if len(fastq_paths) >= 2 and len(fastq_paths) % 2 == 0:
        for idx in range(0, len(fastq_paths), 2):
            fq2bam_cmd.extend(["--in-fq", str(fastq_paths[idx]), str(fastq_paths[idx + 1])])
    else:
        for fq in fastq_paths:
            fq2bam_cmd.extend(["--in-se-fq", str(fq)])
    if request.duplicate_metrics:
        fq2bam_cmd.extend(["--out-duplicate-metrics", str(work_dir / files["duplicate_metrics"])])
    if request.logfile:
        fq2bam_cmd.extend(["--logfile", str(work_dir / files["fq2bam_log"])])

    hc_cmd: list[str] = [
        "pbrun",
        "haplotypecaller",
        "--ref",
        str(ref_fasta),
        "--in-bam",
        str(out_bam),
        "--out-variants",
        str(out_gvcf),
        "--gvcf",
    ]
    if request.logfile:
        hc_cmd.extend(["--logfile", str(work_dir / files["haplotypecaller_log"])])

    commands: list[tuple[str, ...]] = [
        tuple(fq2bam_cmd),
        tuple(hc_cmd),
        ("pbrun", "indexgvcf", "--input", str(out_gvcf)),
    ]
    if request.bammetrics:
        commands.append(
            (
                "pbrun",
                "bammetrics",
                "--ref",
                str(ref_fasta),
                "--bam",
                str(out_bam),
                "--out-metrics-file",
                str(work_dir / files["bammetrics"]),
            )
        )
    if request.collectmultiplemetrics:
        commands.append(
            (
                "pbrun",
                "collectmultiplemetrics",
                "--ref",
                str(ref_fasta),
                "--bam",
                str(out_bam),
                "--out-qc-metrics-dir",
                str(work_dir / "qc_metrics"),
                "--gen-all-metrics",
            )
        )
    return tuple(commands)


class _WorkerRun:
    """Collect step logs and check uploads against the requested operation."""

    def __init__(
        self,
        request: WorkerRequest,
        *,
        storage: ObjectStorePort,
        scratch_dir: Path,
        run_cmd: CommandRunner,
        fetch: ReferenceFetcher,
        secrets: Sequence[str],
    ) -> None:
        self.request = request
        self.storage = storage
        self.run_cmd = run_cmd
        self.fetch = fetch
        self.secrets = tuple(secrets)
        self.contract = OUTPUT_CONTRACT[request.operation]
        self.log_dir = scratch_dir / "_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = _clean_prefix(request.output_prefix)
        self.log_prefix = _clean_prefix(request.log_prefix)
        self.outputs: list[WorkerObjectSpec] = []
        self.inputs_verified: list[VerifiedWorkerInput] = []
        self.logs: list[WorkerObjectSpec] = []
        self._step_index = 0
        self.current_step: str = "worker"
        self.last_log: Path | None = None

    def _new_log(self, step: str) -> Path:
        self._step_index += 1
        self.current_step = step
        path = self.log_dir / f"{self._step_index:02d}-{step}.log"
        path.write_text("", encoding="utf-8")
        self.last_log = path
        return path

    def _redacted(self, log_path: Path) -> Path:
        redacted = log_path.with_name(log_path.name + ".redacted")
        with (
            log_path.open("r", encoding="utf-8", errors="replace") as src,
            redacted.open("w", encoding="utf-8") as dst,
        ):
            for line in src:
                dst.write(redact(line, self.secrets))
        return redacted

    def upload_log(self, log_path: Path) -> None:
        """Log upload is best effort and cannot replace the step outcome."""
        redacted = self._redacted(log_path)
        try:
            receipt = self.storage.put_file(
                self.request.bucket, f"{self.log_prefix}/{log_path.name}", str(redacted)
            )
        except ProviderError:
            return
        self.logs.append(
            WorkerObjectSpec(
                role=f"{LOG_ROLE_PREFIX}{log_path.stem}",
                bucket=self.request.bucket,
                key=receipt.key,
                byte_count=receipt.byte_count,
                crc32c=receipt.full_crc32c or receipt.crc32c,
            )
        )

    def command(self, step: str, argv: Sequence[str], cwd: Path) -> None:
        log_path = self._new_log(step)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"$ {' '.join(argv)}\n")
        try:
            exit_code = self.run_cmd(argv, cwd, log_path)
        except WorkerInterrupted:
            self.upload_log(log_path)
            raise
        except OSError as exc:
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"cannot execute {argv[0]}: {type(exc).__name__}: {exc}\n")
            exit_code = 127
        self.upload_log(log_path)
        if exit_code != 0:
            raise WorkerStepFailed(step, exit_code=exit_code, detail=f"{argv[0]} exited non-zero")

    @contextmanager
    def python_step(self, step: str) -> Iterator[Path]:
        """Run in-process work as a named step whose log is uploaded on success or failure."""
        log_path = self._new_log(step)
        try:
            yield log_path
        except WorkerStepFailed:
            self.upload_log(log_path)
            raise
        except Exception as exc:
            with log_path.open("a", encoding="utf-8") as log:
                log.write("".join(traceback.format_exception(exc)))
            self.upload_log(log_path)
            raise WorkerStepFailed(step, exit_code=None, detail=type(exc).__name__) from exc
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"ok: {step}\n")
        self.upload_log(log_path)

    def upload_output(self, role: str, local_path: Path, key_name: str) -> None:
        if not self.contract.declares(role):
            raise WorkerStepFailed(
                "output_contract", exit_code=None, detail=f"undeclared output role {role!r}"
            )
        if role.endswith("_log"):
            local_path = self._redacted(local_path)
        receipt = self.storage.put_file(
            self.request.bucket, f"{self.prefix}/{key_name}", str(local_path)
        )
        self.outputs.append(
            WorkerObjectSpec(
                role=role,
                bucket=self.request.bucket,
                key=receipt.key,
                byte_count=receipt.byte_count,
                crc32c=receipt.full_crc32c or receipt.crc32c,
            )
        )

    def check_required_outputs(self) -> None:
        missing = self.request.missing({item.role for item in self.outputs})
        if missing:
            raise WorkerStepFailed(
                "output_contract",
                exit_code=None,
                detail=f"missing required output roles {list(missing)}",
            )


def _pull_reference(run: _WorkerRun, scratch_dir: Path) -> None:
    request = run.request
    if not request.downloads:
        raise WorkerStepFailed("validate_request", exit_code=None, detail="no download specs")
    unpacked_dir = scratch_dir / "unpacked"
    unpacked_dir.mkdir(parents=True, exist_ok=True)
    staged_files: list[Path] = []
    with run.python_step("download_reference") as log_path:
        for item in request.downloads:
            dest = unpacked_dir / item.filename
            _fetch_reference_source(run.fetch, item, dest)
            if dest.name.endswith((".tar", ".tar.gz", ".tgz")):
                staged_files.extend(_safe_extract_tar(dest, unpacked_dir))
                dest.unlink()
            elif dest.name.endswith(".gz"):
                staged_files.append(_decompress_gzip_fasta(dest))
            else:
                staged_files.append(dest)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(
                "".join(f"staged {p.name} ({p.stat().st_size} bytes)\n" for p in staged_files)
            )

    fasta_files = sorted(
        f for f in staged_files if f.name.endswith(_FASTA_SUFFIXES) and f.is_file()
    )
    if not fasta_files:
        raise WorkerStepFailed("select_fasta", exit_code=None, detail="bundle has no FASTA")
    primary = fasta_files[0]
    if not primary.with_name(primary.name + ".bwt").is_file():
        run.command("bwa_index", ("bwa", "index", str(primary)), unpacked_dir)
    if not primary.with_name(primary.name + ".fai").is_file():
        run.command("samtools_faidx", ("samtools", "faidx", str(primary)), unpacked_dir)
    with run.python_step("upload_outputs"):
        for role, path in _reference_outputs(primary):
            run.upload_output(role, path, path.name)


def _prepare_reference(run: _WorkerRun, scratch_dir: Path) -> None:
    request = run.request
    if not request.downloads:
        raise WorkerStepFailed("validate_request", exit_code=None, detail="no FASTA download spec")
    primary = request.downloads[0]
    ref_dir = scratch_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    raw_path = ref_dir / primary.filename
    with run.python_step("download_reference"):
        _fetch_reference_source(run.fetch, primary, raw_path)
        # External constraint: Parabricks and samtools faidx require an uncompressed FASTA.
        fasta_path = _decompress_gzip_fasta(raw_path) if raw_path.name.endswith(".gz") else raw_path
    run.command("bwa_index", ("bwa", "index", str(fasta_path)), ref_dir)
    run.command("samtools_faidx", ("samtools", "faidx", str(fasta_path)), ref_dir)
    with run.python_step("upload_outputs"):
        for role, path in _reference_outputs(fasta_path):
            run.upload_output(role, path, path.name)


def _consume_prepared_reference(run: _WorkerRun, scratch_dir: Path) -> None:
    request = run.request
    ref_dir = scratch_dir / "ref"
    in_dir = scratch_dir / "inputs"
    out_dir = scratch_dir / "outputs"
    for d in (ref_dir, in_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    ref_fasta: Path | None = None
    fastq_paths: list[Path] = []
    with run.python_step("download_inputs") as log_path:
        paths: set[Path] = set()
        for ordinal, item in enumerate(request.inputs):
            is_ref = item.role.startswith(PREPARED_REF_ROLE_PREFIX)
            name = Path(item.key).name
            suffix = ".fastq.gz" if name.lower().endswith((".gz", ".bgz")) else ".fastq"
            local_file = ref_dir / name if is_ref else in_dir / f"{ordinal:04d}{suffix}"
            path = local_file.resolve()
            if (
                not name
                or path in paths
                or path.parent != (ref_dir if is_ref else in_dir).resolve()
                or local_file.is_symlink()
            ):
                raise ProviderError("semantic", "worker_input_path_collision")
            paths.add(path)
            got = run.storage.get_file(
                item.bucket,
                item.key,
                str(local_file),
                expected_byte_count=item.byte_count,
                expected_crc32c=item.crc32c,
                expected_etag=item.etag,
            )
            if got.full_crc32c is None:
                raise ProviderError("semantic", "worker_input_crc32c_missing", {"key": item.key})
            run.inputs_verified.append(
                VerifiedWorkerInput(
                    key=item.key,
                    byte_count=got.byte_count,
                    crc32c_full=got.full_crc32c,
                    etag=got.etag,
                )
            )
            with log_path.open("a", encoding="utf-8") as log:
                log.write(
                    f"{item.role}: {item.location} ({got.byte_count} bytes, "
                    f"crc32c_full={got.full_crc32c}) verified\n"
                )
            if item.role == FASTA_ROLE:
                ref_fasta = local_file
            elif item.role.startswith("fastq"):
                fastq_paths.append(local_file)
        if ref_fasta is None:
            raise ValueError(f"consume_prepared_reference requires a {FASTA_ROLE!r} input")

    for cmd in build_parabricks_commands(
        request,
        ref_fasta=ref_fasta,
        fastq_paths=fastq_paths,
        work_dir=out_dir,
    ):
        run.command(f"{cmd[0]}_{cmd[1]}", cmd, out_dir)

    files = request.requested_files()
    with run.python_step("upload_outputs"):
        for role, candidate_name in files.items():
            cand = out_dir / candidate_name
            if cand.is_file():
                run.upload_output(role, cand, candidate_name)
        qc_dir = out_dir / "qc_metrics"
        if request.collectmultiplemetrics and qc_dir.is_dir():
            for qc_file in sorted(qc_dir.iterdir()):
                if qc_file.is_file():
                    run.upload_output(
                        f"qc_metrics:{qc_file.name}", qc_file, f"qc_metrics/{qc_file.name}"
                    )


def _write_json(storage: ObjectStorePort, bucket: str, key: str, payload: str) -> None:
    storage.put_bytes(bucket, key, payload.encode("utf-8"), content_type="application/json")


def execute_worker_request(
    request: WorkerRequest,
    *,
    storage: ObjectStorePort,
    scratch_dir: Path,
    image: str,
    tool_versions: WorkerToolVersions,
    run_cmd: CommandRunner,
    fetch: ReferenceFetcher,
    worker_sha256: str | None = None,
    secret_values: Sequence[str] = (),
) -> WorkerReceipt:
    """Only files created by this attempt can supply its outputs and receipts."""
    started = time.monotonic()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch_dir, prefix="attempt-", ignore_cleanup_errors=True) as path:
        work = Path(path)
        run = _WorkerRun(
            request,
            storage=storage,
            scratch_dir=work,
            run_cmd=run_cmd,
            fetch=fetch,
            secrets=secret_values,
        )
        prev_sigterm = None
        if threading.current_thread() is threading.main_thread():

            def _handle_sigterm(_signum: int, _frame: FrameType | None) -> None:
                raise WorkerInterrupted(run.current_step)

            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        try:
            if request.operation == "runtime_smoke":
                run.command("runtime_smoke", ("pbrun", "--version"), work)
            elif request.operation == "pull_reference":
                _pull_reference(run, work)
            elif request.operation == "prepare_reference":
                _prepare_reference(run, work)
            else:
                _consume_prepared_reference(run, work)
            run.check_required_outputs()
            receipt = WorkerReceipt(
                operation=request.operation,
                run_id=request.run_id,
                plan_id=request.plan_id,
                reference_genome=request.reference_genome,
                outputs=tuple(run.outputs),
                inputs_verified=tuple(run.inputs_verified),
                request_digest=request.digest,
                logs=tuple(run.logs),
                image=image,
                tool_versions=tool_versions,
                worker_sha256=worker_sha256,
                elapsed_seconds=max(0, int(time.monotonic() - started)),
            )
            receipt.verify_request(request)
            _write_json(
                storage,
                request.bucket,
                request.receipt_key,
                canonical_json(receipt.model_dump(mode="json")),
            )
            return receipt
        except WorkerStepFailed as exc:
            failed: WorkerStepFailed = exc
        # Fault boundary: A crashed worker must still leave a failure receipt.
        except Exception as exc:  # noqa: BLE001
            failed = WorkerStepFailed("worker", exit_code=None, detail=type(exc).__name__)
            log_path = run.log_dir / "99-worker.log"
            log_path.write_text("".join(traceback.format_exception(exc)), encoding="utf-8")
            run.last_log = log_path
            with suppress(ProviderError, OSError):
                run.upload_log(log_path)
        finally:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)

        tail = _tail_lines(run.last_log) if run.last_log is not None else ""
        tail = redact(tail or failed.detail, run.secrets)
        failure = WorkerFailureReceipt(
            status="interrupted" if isinstance(failed, WorkerInterrupted) else "failed",
            operation=request.operation,
            run_id=request.run_id,
            plan_id=request.plan_id,
            reference_genome=request.reference_genome,
            step=failed.step,
            exit_code=failed.exit_code,
            stderr_tail=tail,
            logs=tuple(run.logs),
            image=image,
            tool_versions=tool_versions,
            worker_sha256=worker_sha256,
            elapsed_seconds=max(0, int(time.monotonic() - started)),
            source_drift=failed.drift if isinstance(failed, SourceDrifted) else None,
        )
        payload = canonical_json(failure.model_dump(mode="json"))
        if any(secret and secret in payload for secret in run.secrets):
            payload = redact(payload, run.secrets)
        with suppress(ProviderError):
            _write_json(storage, request.bucket, request.failure_receipt_key, payload)
        raise WorkerFailed(failure) from failed
