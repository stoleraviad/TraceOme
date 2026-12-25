"""Unit tests for Nebius CLI 0.12.313 job runner, S3 composite CRC32C ObjectStore, and Range puller."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from botocore.exceptions import ClientError  # type: ignore[import-untyped]
from pydantic import ValidationError

from traceome.adapters.fakes import InMemoryObjectStore
from traceome.adapters.nebius import (
    SPEC_DIGEST_LABEL,
    NebiusCli,
    NebiusConfig,
    NebiusJobRunner,
    NebiusObjectStore,
    build_create_args,
    compute_job_spec_digest,
    crc32c_base64,
    crc32c_composite_base64,
    crc32c_raw,
)
from traceome.adapters.policies import S3Policy
from traceome.adapters.transfer import fetch_verified_file
from traceome.domain.faults import FailurePolicy, ProviderError
from traceome.domain.ports import JobObservation, JobSpec
from traceome.engine.store import LocalFileStore
from traceome.observability import configure_observability, reset_observability
from traceome.settings import Settings


def _client_error(code: str, status: int) -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
        "s3_op",
    )


@pytest.mark.parametrize("crc", [None, "AAAAAA==", "AAAAAA==-2"])
def test_copy_needs_destination_proof_for_etag_or_composite_source(crc: str | None) -> None:
    class IncompleteCopy:
        def head_object(self, **kwargs: Any) -> dict[str, Any]:
            if kwargs["Bucket"] != "archive":
                raise _client_error("404", 404)
            return {"ETag": '"approved"', "ContentLength": 4, "ChecksumCRC32C": crc}

        def copy_object(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["CopySourceIfMatch"] == '"approved"'
            return {"CopyObjectResult": {"ChecksumCRC32C": "AQAAAA=="} if crc == "AAAAAA==" else {}}

    adapter = NebiusObjectStore(config=NebiusConfig(), s3_client=IncompleteCopy())
    with pytest.raises(ProviderError, match="copy_identity"):
        adapter.copy_object("archive", "reads.fastq", "files", "staged", expected_etag="approved")


class FakeBotoS3Client:
    """In-memory boto3 S3 double enforcing IfNoneMatch='*', composite CRC32C '-N', and lifecycle."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.uploads: dict[str, dict[str, Any]] = {}
        self.lifecycles: dict[str, dict[str, Any]] = {}
        self.calls: list[str] = []
        self.complete_hook: Any = None

    def get_bucket_lifecycle_configuration(self, *, Bucket: str) -> dict[str, Any]:
        self.calls.append("get_bucket_lifecycle_configuration")
        cfg = self.lifecycles.get(Bucket)
        if cfg is None:
            raise _client_error("NoSuchLifecycleConfiguration", 404)
        return cfg

    def put_bucket_lifecycle_configuration(
        self,
        *,
        Bucket: str,
        LifecycleConfiguration: dict[str, Any],
    ) -> dict[str, Any]:
        self.calls.append("put_bucket_lifecycle_configuration")
        self.lifecycles[Bucket] = LifecycleConfiguration
        return {}

    def head_object(
        self, *, Bucket: str, Key: str, ChecksumMode: str = "ENABLED"
    ) -> dict[str, Any]:
        del ChecksumMode
        self.calls.append("head_object")
        obj = self.objects.get((Bucket, Key))
        if obj is None:
            raise _client_error("404", 404)
        return {
            "ContentLength": len(obj["body"]),
            "ETag": f'"{obj["etag"]}"',
            "ChecksumCRC32C": obj["crc32c"],
            "Metadata": obj["metadata"],
            **obj.get("head", {}),
        }

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/octet-stream",
        ChecksumAlgorithm: str | None = None,
        ChecksumCRC32C: str | None = None,
        IfNoneMatch: str | None = None,
        Metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        del ContentType
        self.calls.append("put_object")
        assert ChecksumAlgorithm == "CRC32C"
        expected_crc = crc32c_base64(Body)
        assert ChecksumCRC32C == expected_crc
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _client_error("PreconditionFailed", 412)
        etag = hashlib.md5(Body).hexdigest()
        self.objects[(Bucket, Key)] = {
            "body": Body,
            "crc32c": expected_crc,
            "etag": etag,
            "metadata": dict(Metadata or {}),
        }
        return {"ETag": f'"{etag}"', "ChecksumCRC32C": expected_crc}

    def copy_object(
        self,
        *,
        Bucket: str,
        Key: str,
        CopySource: dict[str, str],
        CopySourceIfMatch: str | None = None,
        ChecksumAlgorithm: str | None = None,
        IfNoneMatch: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append("copy_object")
        assert ChecksumAlgorithm == "CRC32C"
        src = self.objects.get((CopySource["Bucket"], CopySource["Key"]))
        if src and src.get("etag"):
            assert CopySourceIfMatch == f'"{src["etag"]}"'
        if src is None:
            raise _client_error("NoSuchKey", 404)
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _client_error("PreconditionFailed", 412)
        # Authentic S3 CopyObject produces a single-part full-object CRC32C (no '-N')!
        full_crc = crc32c_base64(src["body"])
        self.objects[(Bucket, Key)] = {
            "body": src["body"],
            "crc32c": full_crc,
            "etag": hashlib.md5(src["body"]).hexdigest(),
            "metadata": dict(src["metadata"]),
        }
        return {
            "CopyObjectResult": {
                "ETag": f'"{self.objects[(Bucket, Key)]["etag"]}"',
                "ChecksumCRC32C": full_crc,
            }
        }

    def upload_part_copy(
        self,
        *,
        Bucket: str,
        Key: str,
        UploadId: str,
        PartNumber: int,
        CopySource: dict[str, str],
        CopySourceIfMatch: str | None = None,
        CopySourceRange: str,
    ) -> dict[str, Any]:
        del Bucket, Key
        self.calls.append("upload_part_copy")
        src = self.objects.get((CopySource["Bucket"], CopySource["Key"]))
        if src and src.get("etag"):
            assert CopySourceIfMatch == f'"{src["etag"]}"'
        if src is None:
            raise _client_error("NoSuchKey", 404)
        start_s, end_s = CopySourceRange.removeprefix("bytes=").split("-")
        part_bytes = src["body"][int(start_s) : int(end_s) + 1]
        upload = self.uploads[UploadId]
        upload["parts"][PartNumber] = part_bytes
        part_crc = crc32c_base64(part_bytes)
        return {
            "CopyPartResult": {
                "ETag": f'"copy-part-{PartNumber}"',
                "ChecksumCRC32C": part_crc,
            }
        }

    def get_object(
        self,
        *,
        Bucket: str,
        Key: str,
        ChecksumMode: str | None = None,
        Range: str | None = None,
        IfMatch: str | None = None,
        PartNumber: int | None = None,
    ) -> dict[str, Any]:
        del ChecksumMode
        self.calls.append("get_object")
        obj = self.objects.get((Bucket, Key))
        if obj is None:
            raise _client_error("NoSuchKey", 404)
        if IfMatch is not None:
            assert IfMatch == f'"{obj["etag"]}"'
        body: bytes = obj["body"]
        crc: str | None = obj["crc32c"]
        extra: dict[str, Any] = {}
        if PartNumber is not None:
            parts: list[bytes] = obj.get("parts") or [body]
            if PartNumber < 1 or PartNumber > len(parts):
                raise _client_error("InvalidPartNumber", 400)
            body = parts[PartNumber - 1]
            crc = crc32c_base64(body)
            extra["PartsCount"] = len(parts)
        elif Range is not None:
            assert Range.startswith("bytes=")
            start_s, end_s = Range.removeprefix("bytes=").split("-")
            start_i, end_i = int(start_s), int(end_s)
            if end_i >= len(body):
                raise _client_error("InvalidRange", 416)
            body = body[start_i : end_i + 1]
        return {
            "Body": io.BytesIO(body),
            "ContentLength": len(body),
            "ChecksumCRC32C": crc,
            **extra,
        }

    def create_multipart_upload(
        self,
        *,
        Bucket: str,
        Key: str,
        ChecksumAlgorithm: str,
        Metadata: dict[str, str],
    ) -> dict[str, Any]:
        self.calls.append("create_multipart_upload")
        assert ChecksumAlgorithm == "CRC32C"
        uid = f"upload-{len(self.uploads) + 1}"
        self.uploads[uid] = {"bucket": Bucket, "key": Key, "parts": {}, "metadata": dict(Metadata)}
        return {"UploadId": uid}

    def upload_part(
        self,
        *,
        Bucket: str,
        Key: str,
        UploadId: str,
        PartNumber: int,
        Body: bytes,
        ChecksumAlgorithm: str,
        ChecksumCRC32C: str,
    ) -> dict[str, Any]:
        del Bucket, Key
        self.calls.append("upload_part")
        assert ChecksumAlgorithm == "CRC32C"
        assert ChecksumCRC32C == crc32c_base64(Body)
        self.uploads[UploadId]["parts"][PartNumber] = Body
        etag = hashlib.md5(Body).hexdigest()
        return {"ETag": f'"{etag}"', "ChecksumCRC32C": ChecksumCRC32C}

    def complete_multipart_upload(
        self,
        *,
        Bucket: str,
        Key: str,
        UploadId: str,
        MultipartUpload: dict[str, Any],
        IfNoneMatch: str | None = None,
    ) -> dict[str, Any]:
        del MultipartUpload
        self.calls.append("complete_multipart_upload")
        up = self.uploads[UploadId]
        ordered_parts = [up["parts"][n] for n in sorted(up["parts"])]
        body = b"".join(ordered_parts)
        # Authentic S3 composite CRC32C (<b64>-<N>) so B2 cannot hide behind a fake!
        composite_crc = crc32c_composite_base64([crc32c_raw(p) for p in ordered_parts])
        etag = f"{hashlib.md5(body).hexdigest()}-{len(ordered_parts)}"
        if self.complete_hook is not None:
            hook = self.complete_hook
            self.complete_hook = None
            hook(self, Bucket, Key, body, composite_crc, etag, up["metadata"])
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _client_error("PreconditionFailed", 412)
        self.objects[(Bucket, Key)] = {
            "body": body,
            "parts": ordered_parts,
            "crc32c": composite_crc,
            "etag": etag,
            "metadata": up["metadata"],
        }
        return {"ETag": f'"{etag}"', "ChecksumCRC32C": composite_crc}


def test_crc32c_matches_rfc3720_known_answer_vectors() -> None:
    assert crc32c_base64(b"123456789") == "4waSgw=="
    assert crc32c_base64(b"") == "AAAAAA=="


def test_job_spec_rejects_secret_like_plain_env_keys_and_bad_labels() -> None:
    """Regression test for S16 (token-boundary secret check) and comma/equals label guard."""
    ok = JobSpec(
        name="job-ok",
        image="cr.nebius.cloud/worker@sha256:abc",
        disk_size="250Gi",
        env=(("MONKEY_MODE", "fast"),),
        labels=(("run_id", "run1"),),
    )
    assert ok.env == (("MONKEY_MODE", "fast"),)

    for bad_key in (
        "AWS_ACCESS_KEY_ID",
        "TRACEOME_S3_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "DB_PASS",
        "SERVICE_PASSWD",
        "APP_CREDENTIALS",
        "API_AUTH",
        "MY_APIKEY",
    ):
        with pytest.raises(ValidationError, match="secret_env"):
            JobSpec(
                name="job-secret",
                image="cr.nebius.cloud/worker@sha256:abc",
                disk_size="250Gi",
                env=((bad_key, "plain-leak"),),
            )
    with pytest.raises(ValidationError, match="labels"):
        JobSpec(
            name="job-bad-label",
            image="cr.nebius.cloud/worker@sha256:abc",
            disk_size="250Gi",
            labels=(("run_id", "a,b=c"),),
        )


def test_nebius_job_runner_spec_digest_reuse_mismatch_and_already_exists() -> None:
    """Regression tests for H3 (spec-hash mismatch), S15 (already_exists), and S19 (stderr 503)."""
    recorded_argvs: list[tuple[str, ...]] = []
    created_jobs: list[dict[str, Any]] = []

    def executor(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        del timeout
        args = tuple(argv)
        recorded_argvs.append(args)
        if args[1:3] == ("iam", "whoami"):
            return 0, json.dumps({"service_account": {"id": "sa-123"}}), ""
        if args[1:4] == ("ai", "job", "list"):
            assert "--filter" in args
            return 0, json.dumps({"items": created_jobs}), ""
        if args[1:4] == ("ai", "job", "create"):
            assert "--gpu" in args and "--platform" not in args and "--preset" not in args
            labels_val = args[args.index("--labels") + 1]
            label_dict = dict(pair.split("=", 1) for pair in labels_val.split(","))
            job = {
                "metadata": {
                    "id": "job-42",
                    "name": "traceome-run1-h100",
                    "labels": label_dict,
                },
                "status": {"state": "RUNNING"},
            }
            created_jobs.append(job)
            return 0, json.dumps({"id": "op-1", "resource_id": "job-42"}), ""
        if args[1:4] == ("ai", "job", "get"):
            return 0, json.dumps(created_jobs[0]), ""
        if args[1:4] == ("ai", "job", "logs"):
            return 0, "2026-12-01T00:00:00Z parabricks started\n", ""
        return 1, "", "unexpected command"

    config = NebiusConfig(project_id="proj-1", profile="bio-neb-sa")
    runner = NebiusJobRunner(NebiusCli(config, executor=executor))

    spec = JobSpec(
        name="traceome-run1-h100",
        image="cr.eu-north1.nebius.cloud/org/worker@sha256:abc",
        disk_size="250Gi",
        gpu="h100:1",
        labels=(("run_id", "run1"),),
        secret_env=(("AWS_SECRET_ACCESS_KEY", "s3-secret-id"),),
        inject_files=(("/tmp/req.json", "/work/req.json"),),
    )
    default_args = build_create_args(spec, project_id="proj-1")
    assert "--timeout" not in default_args
    assert "--disk-size" in default_args
    args_4h = build_create_args(
        spec.model_copy(update={"timeout_seconds": 14400}), project_id="proj-1"
    )
    assert args_4h[args_4h.index("--timeout") + 1] == "14400s"
    assert "--on-demand" in default_args and "--preemptible" not in default_args
    spot = spec.model_copy(update={"capacity": "preemptible"})
    spot_args = build_create_args(spot, project_id="proj-1")
    assert {"--preemptible", "--follows-spot-price"} <= set(spot_args)
    assert "--on-demand" not in spot_args
    assert compute_job_spec_digest(spot) != compute_job_spec_digest(spec)
    assert runner.lookup(spec) is None
    assert not any(a[1:4] == ("ai", "job", "create") for a in recorded_argvs)
    first = runner.submit(spec)
    assert first.job_id == "job-42" and first.reused is False

    second = runner.submit(spec)
    assert second.job_id == "job-42" and second.reused is True
    assert runner.lookup(spec) == second
    with pytest.raises(ProviderError, match="job_spec_mismatch"):
        runner.lookup(spot)
    assert sum(1 for a in recorded_argvs if a[1:4] == ("ai", "job", "create")) == 1

    mutated = spec.model_copy(update={"image": "cr.eu-north1.nebius.cloud/org/worker@sha256:diff"})
    with pytest.raises(ProviderError) as mismatch:
        runner.submit(mutated)
    assert mismatch.value.fault_class == "rejected"
    assert mismatch.value.detail == "job_spec_mismatch"

    dry_args = build_create_args(spec.model_copy(update={"dry_run": True}), project_id="proj-1")
    assert "--dry-run" in dry_args
    assert (
        f"{SPEC_DIGEST_LABEL}={compute_job_spec_digest(spec)}"
        in dry_args[dry_args.index("--labels") + 1]
    )

    def bad_id_exec(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        del argv, timeout
        return 1, "", "invalid argument: job-50391 malformed"

    with pytest.raises(ProviderError) as id_err:
        NebiusCli(config, executor=bad_id_exec).read_json(("ai", "job", "get", "--id", "job-50391"))
    assert id_err.value.fault_class == "rejected"


def test_nebius_job_runner_reconciles_ambiguous_and_already_exists_create() -> None:
    """Regression test for ADR 0017 and S15 (already_exists race reconciles once)."""
    for stderr_msg in (
        "HTTP 504 deadline exceeded",
        "rpc error: code = AlreadyExists already exists",
    ):
        create_calls = 0
        list_calls = 0
        spec = JobSpec(
            name="traceome-ambig",
            image="img@sha256:abc",
            disk_size="100Gi",
            cpu="amd:16",
        )

        def executor(
            argv: Sequence[str],
            timeout: float,
            *,
            msg: str = stderr_msg,
            expected_spec: JobSpec = spec,
        ) -> tuple[int, str, str]:
            nonlocal create_calls, list_calls
            del timeout
            if argv[1:4] == ("ai", "job", "list"):
                list_calls += 1
                if list_calls == 1:
                    return 0, json.dumps({"items": []}), ""
                return (
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {
                                        "id": "job-99",
                                        "name": "traceome-ambig",
                                        "labels": {
                                            SPEC_DIGEST_LABEL: compute_job_spec_digest(
                                                expected_spec
                                            )
                                        },
                                    },
                                    "status": {"state": "QUEUED"},
                                }
                            ]
                        }
                    ),
                    "",
                )
            if argv[1:4] == ("ai", "job", "create"):
                create_calls += 1
                return 1, "", msg
            return 1, "", "unexpected"

        runner = NebiusJobRunner(NebiusCli(NebiusConfig(project_id="proj-1"), executor=executor))
        obs = runner.submit(spec)
        assert obs.job_id == "job-99" and obs.reused is True and obs.resource_count == 1
        assert create_calls == 1 and list_calls == 2


def test_nebius_object_store_composite_multipart_reuse_reconcile_and_lifecycle(
    tmp_path: Path,
) -> None:
    """Regression tests for B2 (composite '-N' reuse), B3 (MPU reconcile), and H2 (lifecycle)."""
    s3 = FakeBotoS3Client()
    buckets: list[dict[str, Any]] = []

    def cli_exec(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        del timeout
        if argv[1:4] == ("storage", "bucket", "list"):
            return 0, json.dumps({"items": buckets}), ""
        if argv[1:4] == ("storage", "bucket", "create"):
            b = {
                "metadata": {"id": "bkt-1", "name": "traceome-run1", "parent_id": "proj-1"},
                "status": {"state": "ACTIVE", "region": "eu-north1"},
            }
            buckets.append(b)
            return 0, json.dumps(b), ""
        return 1, "", "unexpected"

    config = NebiusConfig(project_id="proj-1", region="eu-north1")
    store = NebiusObjectStore(
        config=config,
        s3_client=s3,
        cli=NebiusCli(config, executor=cli_exec),
        policy=S3Policy(
            multipart_threshold=16,
            part_size=10,
        ),
        sleep=lambda _: None,
    )

    b1 = store.ensure_bucket("traceome-run1")
    assert b1.reused is False and b1.resource_count == 1
    assert "traceome-run1" in s3.lifecycles
    rules = s3.lifecycles["traceome-run1"]["Rules"]
    assert rules[0]["AbortIncompleteMultipartUpload"]["DaysAfterInitiation"] == 7

    # Simulate a pre-existing bucket that has an operator rule but lacks TraceOme's MPU rule
    s3.lifecycles["traceome-run1"] = {
        "Rules": [{"ID": "operator-glacier", "Status": "Enabled", "Filter": {"Prefix": "old/"}}]
    }
    b2 = store.ensure_bucket("traceome-run1")
    assert b2.reused is True
    merged = {r["ID"]: r for r in s3.lifecycles["traceome-run1"]["Rules"]}
    assert set(merged) == {
        "operator-glacier",
        "traceome-abort-incomplete-mpu",
        "traceome-expire-staged-inputs",
    }
    expiry = merged["traceome-expire-staged-inputs"]
    assert expiry["Filter"] == {"Prefix": "staged-inputs/"} and expiry["Expiration"] == {"Days": 14}
    for never_expired in (
        "prepared-references/grch38/abc/ref.fna",
        "runs/r1/p1/sample.g.vcf.gz",
        "inputs/s5/read_1.fastq.gz",  # #38: a shared eval bucket's own FASTQs
    ):
        assert not never_expired.startswith(expiry["Filter"]["Prefix"])
    puts_before = s3.calls.count("put_bucket_lifecycle_configuration")
    store.ensure_bucket("traceome-run1")
    assert s3.calls.count("put_bucket_lifecycle_configuration") == puts_before

    # An adopted object can predate the worker’s CRC32C metadata.
    s3.objects[("traceome-run1", "bioneb/out.g.vcf.gz")] = {
        "body": b"gvcf",
        "crc32c": None,
        "etag": "e" * 32,
        "metadata": {"Checksum-Sha256": "a" * 64},
        "head": {
            "ChecksumCRC64NVME": "ZCU8GNa03uM=",
            "ChecksumType": "FULL_OBJECT",
            "LastModified": datetime(2026, 11, 8, 18, 0, tzinfo=UTC),
        },
    }
    foreign = store.head("traceome-run1", "bioneb/out.g.vcf.gz")
    assert foreign is not None and foreign.crc32c is None
    assert (foreign.sha256, foreign.server_checksum) == ("a" * 64, "crc64nvme:ZCU8GNa03uM=")
    assert foreign.last_modified == datetime(2026, 11, 8, 18, 0, tzinfo=UTC)

    big_file = tmp_path / "reads.fastq"
    big_payload = b"0123456789abcdefghijKLMNO"  # 25 bytes -> 3 parts (10, 10, 5)
    big_file.write_bytes(big_payload)
    mp1 = store.put_file("traceome-run1", "reads.fastq", str(big_file))
    assert mp1.reused is False and mp1.crc32c is not None and mp1.crc32c.endswith("-3")

    mp2 = store.put_file("traceome-run1", "reads.fastq", str(big_file))
    assert mp2.reused is True and mp2.crc32c == mp1.crc32c

    c1 = store.copy_object("traceome-run1", "reads.fastq", "traceome-run1", "reads_copy.fastq")
    assert c1.reused is False and c1.crc32c == crc32c_base64(big_payload)
    c2 = store.copy_object("traceome-run1", "reads.fastq", "traceome-run1", "reads_copy.fastq")
    assert c2.reused is True

    # P2: Backend that omits ChecksumCRC32C from HeadObject still reuses via checksum-crc32c-full
    s3.objects[("traceome-run1", "reads.fastq")]["crc32c"] = None
    mp3 = store.put_file("traceome-run1", "reads.fastq", str(big_file))
    assert mp3.reused is True

    diff_file = tmp_path / "reads_diff.fastq"
    diff_file.write_bytes(b"ZZZZZZZZZZabcdefghijKLMNO")
    with pytest.raises(ProviderError) as diff_err:
        store.put_file("traceome-run1", "reads.fastq", str(diff_file))
    assert diff_err.value.detail == "object_content_conflict"

    # A multipart completion can succeed before the client loses its response.
    def simulate_committed_then_nosuchupload(
        client: FakeBotoS3Client,
        bucket: str,
        key: str,
        body: bytes,
        crc: str,
        etag: str,
        metadata: dict[str, str],
    ) -> None:
        client.objects[(bucket, key)] = {
            "body": body,
            "crc32c": crc,
            "etag": etag,
            "metadata": metadata,
        }
        raise _client_error("NoSuchUpload", 404)

    s3.complete_hook = simulate_committed_then_nosuchupload
    reconciled = store.put_file("traceome-run1", "reconciled.fastq", str(big_file))
    assert reconciled.reused is True and reconciled.crc32c == mp1.crc32c

    other_parts = NebiusObjectStore(
        config=config,
        s3_client=s3,
        cli=NebiusCli(config, executor=cli_exec),
        policy=S3Policy(copy_multipart_threshold=16, copy_part_size=7),
    )
    s3.complete_hook = simulate_committed_then_nosuchupload
    copied = other_parts.copy_object("traceome-run1", "reconciled.fastq", "archive", "copy")
    assert copied.reused and copied.crc32c != reconciled.crc32c
    assert copied.full_crc32c == mp1.full_crc32c
    again = other_parts.copy_object("traceome-run1", "reconciled.fastq", "archive", "copy")
    assert again.reused and again.full_crc32c == mp1.full_crc32c
    s3.objects[("archive", "copy")]["metadata"]["checksum-crc32c-full"] = crc32c_base64(b"changed")
    with pytest.raises(ProviderError, match="object_content_conflict"):
        other_parts.copy_object("traceome-run1", "reconciled.fastq", "archive", "copy")


def test_worker_transfer_range_puller_atomic_write_and_md5_mirror_fallback(
    tmp_path: Path,
) -> None:
    """Regression test for B5/H6: real HTTP Range-to-disk puller + MD5 drift mirror fallback."""
    payload = b">chr1\n" + (b"ACGTACGT" * 20)
    expected_md5 = hashlib.md5(payload).hexdigest()
    range_requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "datacache.galaxyproject.org" in url:
            # Mirror #1 returns corrupted bytes (MD5 drift!) -> must fall through to Mirror #2
            if request.method == "HEAD":
                return httpx.Response(
                    200, headers={"Content-Length": str(len(payload)), "Accept-Ranges": "none"}
                )
            return httpx.Response(200, content=b"X" * len(payload))
        # Mirror #2 supports Range GETs (206 Partial Content)
        if request.method == "HEAD":
            return httpx.Response(
                200, headers={"Content-Length": str(len(payload)), "Accept-Ranges": "bytes"}
            )
        rng = request.headers.get("Range")
        assert rng is not None and rng.startswith("bytes=")
        range_requests.append(rng)
        s_str, e_str = rng.removeprefix("bytes=").split("-")
        chunk = payload[int(s_str) : int(e_str) + 1]
        return httpx.Response(
            206, content=chunk, headers={"Content-Range": f"bytes {s_str}-{e_str}/{len(payload)}"}
        )

    s3 = FakeBotoS3Client()
    store = NebiusObjectStore(config=NebiusConfig(), s3_client=s3, sleep=lambda _: None)
    policy = FailurePolicy(retry_attempts=2, backoff_seconds=0.0, max_backoff_seconds=0.0)
    dest = tmp_path / "hg38.fa"

    receipt = fetch_verified_file(
        urls=(
            "http://datacache.galaxyproject.org/hg38.fa",
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/hg38.fa",
        ),
        destination=dest,
        expected_byte_count=len(payload),
        expected_md5=expected_md5,
        range_chunk_bytes=64,
        failure_policy=policy,
        http_transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    assert receipt.used_ranges is True
    assert len(range_requests) == 3  # 166 bytes in 64-byte chunks: 0-63, 64-127, 128-165
    assert dest.read_bytes() == payload
    uploaded = store.put_file(
        "ref-bucket", "refs/hg38.fa", str(dest), expected_byte_count=receipt.byte_count
    )
    assert uploaded.crc32c == crc32c_base64(payload)

    sym = tmp_path / "link.fa"
    sym.symlink_to(dest)
    with pytest.raises(ProviderError) as sym_err:
        fetch_verified_file(
            ("https://ftp.ncbi.nlm.nih.gov/genomes/all/hg38.fa",),
            sym,
            http_transport=httpx.MockTransport(handler),
            sleep=lambda _: None,
        )
    assert sym_err.value.fault_class == "rejected"


def test_nebius_config_hides_secret_and_multipart_copy_and_unlabeled_job_refusal(
    tmp_path: Path,
) -> None:
    """Regression tests for Round 3 alignment blockers (AD5, >5GiB copy_object, AD6, AD7)."""
    cfg = NebiusConfig(
        project_id="proj-1",
        s3_access_key_id="AKIA-TEST",
        s3_secret_access_key="SUPER-SECRET-S3-VALUE",
    )
    assert "SUPER-SECRET-S3-VALUE" not in repr(cfg)
    assert "SUPER-SECRET-S3-VALUE" not in str(cfg)
    assert cfg.s3_secret_value() == "SUPER-SECRET-S3-VALUE"

    s3 = FakeBotoS3Client()
    store = NebiusObjectStore(
        config=cfg,
        s3_client=s3,
        policy=S3Policy(
            copy_multipart_threshold=100,
            copy_part_size=40,
        ),
        sleep=lambda _: None,
    )
    payload = b"BAMDATA-" * 16  # 128 bytes > 100-byte test threshold
    store.put_bytes("b1", "src.bam", payload)
    copied = store.copy_object("b1", "src.bam", "b1", "dst.bam")
    assert copied.byte_count == len(payload)
    assert copied.reused is False
    assert copied.full_crc32c == crc32c_base64(payload)
    assert s3.calls.count("upload_part_copy") == 4  # 40 + 40 + 40 + 8 bytes
    reused = store.copy_object("b1", "src.bam", "b1", "dst.bam")
    assert reused.reused is True

    def unlabeled_executor(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        del timeout
        if argv[1:4] == ("ai", "job", "list"):
            return (
                0,
                json.dumps(
                    {
                        "items": [
                            {
                                "metadata": {"id": "job-legacy", "name": "traceome-legacy"},
                                "status": {"state": "COMPLETED"},
                            }
                        ]
                    }
                ),
                "",
            )
        return 1, "", "unexpected"

    runner = NebiusJobRunner(NebiusCli(cfg, executor=unlabeled_executor, sleep=lambda _: None))
    spec = JobSpec(name="traceome-legacy", image="img@sha256:abc", disk_size="250Gi", gpu="h100:1")
    with pytest.raises(ProviderError) as unlabeled_err:
        runner.submit(spec)
    assert unlabeled_err.value.fault_class == "rejected"
    assert unlabeled_err.value.detail == "job_spec_mismatch"

    mem_store = InMemoryObjectStore()
    data = b">chr1\nACGT\n"
    dest = tmp_path / "demo.fa"
    receipt = fetch_verified_file(
        ("https://ftp.ncbi.nlm.nih.gov/genomes/all/demo.fa",),
        dest,
        expected_byte_count=len(data),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200, content=data)),
        sleep=lambda _: None,
    )
    uploaded = mem_store.put_file(
        "demo-bucket", "refs/demo.fa", str(dest), expected_byte_count=receipt.byte_count
    )
    assert uploaded.full_crc32c == crc32c_base64(data)
    assert mem_store.read_small("demo-bucket", "refs/demo.fa") == data


def test_nebius_job_runner_normalizes_in_flight_proto_states() -> None:
    """IMAGE_PULLING / INITIALIZING / STATE_UNSPECIFIED / CANCELLING stay non-terminal in-flight."""
    from traceome.adapters.nebius.jobs import _normalize_status

    for raw in ("STATE_UNSPECIFIED", "PROVISIONING", "INITIALIZING", "IMAGE_PULLING", "STARTING"):
        assert _normalize_status(raw) == "queued"
    for raw in ("RUNNING", "CANCELLING", "DELETING", "STOPPING"):
        assert _normalize_status(raw) == "running"
    assert _normalize_status("COMPLETED") == "succeeded"
    assert _normalize_status("FAILED") == "failed"
    assert _normalize_status("CANCELLED") == "cancelled"


def test_nebius_job_observation_parses_provider_timestamps_e5() -> None:
    from traceome.adapters.nebius.jobs import _extract_job_observation

    obs = _extract_job_observation(
        {
            "metadata": {
                "id": "aijob-1",
                "name": "traceome-gpu-x",
                "created_at": "2026-12-02T09:58:01.120Z",
            },
            "status": {
                "state": "COMPLETED",
                "exit_code": 0,
                "started_at": "2026-12-02T09:59:40.5Z",
                "finished_at": "2026-12-02T10:01:57Z",
            },
        }
    )
    assert (obs.created_at, obs.started_at, obs.finished_at) == (
        "2026-12-02T09:58:01.120Z",
        "2026-12-02T09:59:40.5Z",
        "2026-12-02T10:01:57Z",
    )
    queued = _extract_job_observation(
        {"metadata": {"id": "aijob-2", "name": "n"}, "status": {"state": "PROVISIONING"}}
    )
    assert queued.started_at is None and queued.finished_at is None
    assert obs.failure_origin is None and obs.state_code is None

    # Nebius puts the reason in status.state_details.code.
    def failed(code: str) -> JobObservation:
        details = {"code": code, "message": "Container exited with non-zero exit code."}
        return _extract_job_observation(
            {
                "metadata": {"id": "aijob-3", "name": "n"},
                "status": {"state": "ERROR", "state_details": details},
            }
        )

    container = failed("ContainerFailed")
    assert (container.failure_origin, container.state_code) == ("container", "ContainerFailed")
    assert container.detail == "Container exited with non-zero exit code."
    assert failed("Preempted").failure_origin == "provider"


def test_nebius_price_source_reads_spot_and_on_demand_rates() -> None:
    from traceome.adapters.nebius import NebiusPriceSource

    def executor(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        del timeout
        assert argv.count("--format") == 1 and argv[argv.index("--format") + 1] == "json"
        if argv[1:5] == ("billing", "v1alpha1", "spot-price", "list"):
            items = [
                {
                    "region": "eu-north2",
                    "compute_instance": {"platform": "gpu-h100-sxm"},
                    "price": {"value": "0.5"},
                },
                {
                    "region": "eu-north1",
                    "compute_instance": {"platform": "gpu-h100-sxm"},
                    "price": {"value": "0.79"},
                },
            ]
            return 0, json.dumps({"items": items}), ""
        if argv[1:5] == ("billing", "v1alpha1", "calculator", "estimate"):
            assert (
                "gpu-h100-sxm" in argv and "--resource-spec-compute-instance-spec-on-demand" in argv
            )
            return 0, json.dumps({"hourly_cost": {"general": {"total": {"cost": "4.5"}}}}), ""
        return 1, "", "unexpected command"

    prices = NebiusPriceSource(
        NebiusCli(NebiusConfig(project_id="proj-1"), executor=executor), clock=lambda: "T"
    )
    spot = prices.rate("h100:1", capacity="preemptible")
    assert (spot.usd_per_hour, spot.pulled_at) == (0.79, "T") and "eu-north1" in spot.source
    assert prices.rate("h100:1", capacity="on_demand").usd_per_hour == 4.5
    for hardware, capacity, detail in (
        ("amd:16", "preemptible", "spot_is_gpu_only"),
        ("h100:8", "on_demand", "no_price_mapping"),
    ):
        with pytest.raises(ProviderError) as err:
            prices.rate(hardware, capacity=capacity)  # type: ignore[arg-type]
        assert err.value.detail == detail

    for bad in ("inf", "nan", True, "-1"):
        payload = json.dumps({"hourly_cost": {"general": {"total": {"cost": bad}}}})
        broken = NebiusPriceSource(
            NebiusCli(NebiusConfig(), executor=lambda argv, t, p=payload: (0, p, "")),
            clock=lambda: "T",
        )
        with pytest.raises(ProviderError, match="nebius_price_payload_invalid"):
            broken.rate("h100:1", capacity="on_demand")


def test_nebius_secret_stash_resolves_selectors_via_metadata_only() -> None:
    from traceome.adapters.nebius import NebiusSecretStash

    secrets = {
        "mbsec-1": {
            "metadata": {"id": "mbsec-1", "parent_id": "proj-1", "name": "s3-key"},
            "spec": {"primary_version_id": "mbver-9"},
            "status": {"state": "ACTIVE"},
        }
    }
    versions = {"mbver-9": {"metadata": {"id": "mbver-9", "parent_id": "mbsec-1"}}}
    seen: list[tuple[str, ...]] = []

    def cli_exec(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        args = tuple(argv[1:])
        seen.append(args)
        assert "payload" not in args
        if args[:3] == ("mysterybox", "secret", "get"):
            item = secrets.get(args[4])
        elif args[:3] == ("mysterybox", "secret", "get-by-name"):
            item = next((v for v in secrets.values() if v["metadata"]["name"] == args[4]), None)
        else:
            item = versions.get(args[4])
        if item is None:
            return 1, "", "rpc error: code = NotFound desc = resource not found"
        return 0, json.dumps(item), ""

    stash = NebiusSecretStash(NebiusCli(NebiusConfig(project_id="proj-1"), executor=cli_exec))
    by_pair = stash.resolve("mbsec-1@mbver-9")
    assert by_pair is not None and (by_pair.secret_id, by_pair.version_id) == ("mbsec-1", "mbver-9")
    by_name = stash.resolve("s3-key")
    assert by_name is not None and by_name.state == "ACTIVE" and by_name.version_id == "mbver-9"
    by_version = stash.resolve("mbver-9")
    assert by_version is not None and by_version.secret_id == "mbsec-1"
    assert stash.resolve("mbsec-1@mbver-404") is None
    assert stash.resolve("does-not-exist") is None

    # A pinned version destroyed while its parent secret stays ACTIVE must not pass preflight.
    versions["mbver-old"] = {
        "metadata": {"id": "mbver-old", "parent_id": "mbsec-1"},
        "status": {"state": "DESTROYED"},
    }
    versions["mbver-9"]["status"] = {"state": "ACTIVE"}
    destroyed = stash.resolve("mbsec-1@mbver-old")
    assert destroyed is not None and destroyed.state == "DESTROYED"
    bare_destroyed = stash.resolve("mbver-old")
    assert bare_destroyed is not None and bare_destroyed.state == "DESTROYED"
    live = stash.resolve("mbsec-1@mbver-9")
    assert live is not None and live.state == "ACTIVE"

    from traceome.adapters.fakes import InMemoryComputeJobRunner
    from traceome.workflows.execution.models import ExecutionDeps
    from traceome.workflows.execution.preflight import (
        verify_secret_selectors as _verify_secret_selectors,
    )

    deps = ExecutionDeps(
        compute=InMemoryComputeJobRunner(),
        storage=InMemoryObjectStore(),
        secrets=stash,
        bucket="b",
        worker_image="img@sha256:" + "a" * 64,
        secret_env=(
            ("TRACEOME_S3_ACCESS_KEY_ID", "mbsec-1@mbver-9"),
            ("TRACEOME_S3_SECRET_ACCESS_KEY", "mbsec-1@mbver-old"),
        ),
    )
    with pytest.raises(ProviderError) as exc_info:
        _verify_secret_selectors(deps)
    assert exc_info.value.detail == "secret_selector_unresolved"
    assert "state DESTROYED" in str(exc_info.value.evidence["selectors"])


def test_settings_keep_offline_secretstr_and_expose_cloud_selector_bindings() -> None:
    from pydantic import SecretStr

    from traceome.settings import Settings

    local = Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        s3_access_key_id="AKIA",
        s3_secret_access_key=SecretStr("x"),
    )
    assert isinstance(local.s3_secret_access_key, SecretStr)
    assert local.worker_secret_env() == ()  # local dev: no MysteryBox needed
    cloud = Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        s3_access_key_id_secret_selector="mbsec-key@mbver-1",
        s3_secret_access_key_secret_selector="mbsec-secret@mbver-1",
    )
    assert cloud.worker_secret_env() == (
        ("TRACEOME_S3_ACCESS_KEY_ID", "mbsec-key@mbver-1"),
        ("TRACEOME_S3_SECRET_ACCESS_KEY", "mbsec-secret@mbver-1"),
    )


def test_htslib_s3_env_mirrors_the_boto3_client_within_the_biotools_allowlist() -> None:
    from traceome.adapters.biotools.adapter import ALLOWED_S3_ENV_KEYS

    config = NebiusConfig(
        region="eu-north1",
        s3_endpoint_url="https://storage.eu-north1.nebius.cloud",
        s3_access_key_id="AKID",
        s3_secret_access_key="s3cr3t",
    )
    env = config.htslib_s3_env()
    assert env == {
        "HTS_S3_HOST": "storage.eu-north1.nebius.cloud",
        "HTS_S3_ADDRESS_STYLE": "path",
        "AWS_DEFAULT_REGION": "eu-north1",
        "AWS_ACCESS_KEY_ID": "AKID",
        "AWS_SECRET_ACCESS_KEY": "s3cr3t",
    }
    assert set(env) <= ALLOWED_S3_ENV_KEYS
    assert "s3cr3t" not in repr(config)
    assert "AWS_ACCESS_KEY_ID" not in NebiusConfig().htslib_s3_env()


def test_s3_calls_and_journey_appends_reach_the_trace_without_secrets(tmp_path: Path) -> None:
    spans_file = tmp_path / "spans.jsonl"
    configure_observability(
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            observability_backend="jsonl",
            observability_jsonl_path=spans_file,
        )
    )
    try:
        store = NebiusObjectStore(
            config=NebiusConfig(s3_access_key_id="AKID", s3_secret_access_key="s3cr3t"),
            s3_client=FakeBotoS3Client(),
            sleep=lambda _: None,
        )
        store.put_bytes("b1", "runs/x.g.vcf.gz.tbi", b"INDEX")
        store.read_small("b1", "runs/x.g.vcf.gz.tbi")
        journey = LocalFileStore(
            tmp_path / "run", journey_id="11111111-1111-4111-8111-111111111111"
        )
        event = journey.append(
            "ToolCallRecorded",
            {
                "stage": "investigation",
                "role": "investigation_agent",
                "status": "s3cr3t-looks-like-a-code",
                "step": "https://example.invalid/?X-Amz-Signature=sig",
                "summary": "agent prose stays out",
            },
        )
    finally:
        reset_observability()

    text = spans_file.read_text(encoding="utf-8")
    for leaked in ("s3cr3t", "AKID", "agent prose", "X-Amz-Signature"):
        assert leaked not in text
    records = [json.loads(line) for line in text.splitlines()]
    s3 = [r["attributes"] for r in records if r["name"] == "traceome.adapters.nebius.s3"]
    assert [(a["s3.operation"], a["s3.outcome"]) for a in s3] == [
        ("head_object", "object_missing"),
        ("put_object", "ok"),
        ("head_object", "ok"),
        ("get_object", "ok"),
    ]
    assert all("s3.bucket" not in a and "s3.object" not in a for a in s3)
    assert (s3[1]["s3.bytes_sent"], s3[3]["s3.bytes_received"]) == (5, 5)
    logs = [r["attributes"] for r in records if r.get("kind") == "log"]
    assert logs == [
        {
            "journey.event_type": "ToolCallRecorded",
            "journey.event_id": event.event_id,
            "journey.journey_id": "11111111-1111-4111-8111-111111111111",
            "journey.stage": "investigation",
            "journey.role": "investigation_agent",
        }
    ]


def test_nebius_object_store_get_file_verifies_full_and_composite_crc32c(tmp_path: Path) -> None:
    s3 = FakeBotoS3Client()
    store = NebiusObjectStore(
        config=NebiusConfig(s3_access_key_id="AKID", s3_secret_access_key="secret"),
        s3_client=s3,
        policy=S3Policy(
            multipart_threshold=1024,
            part_size=512,
        ),
        sleep=lambda _: None,
    )

    small = b"@r1\nACGTACGT\n+\nIIIIIIII\n"
    store.put_bytes("b1", "in/small.fq", small)
    dest_small = tmp_path / "small.fq"
    got_small = store.get_file("b1", "in/small.fq", str(dest_small), expected_byte_count=len(small))
    assert dest_small.read_bytes() == small
    assert got_small.full_crc32c == crc32c_base64(small)

    src_multi = tmp_path / "src_multi.fq"
    multi_bytes = b"A" * 512 + b"C" * 512 + b"G" * 200
    src_multi.write_bytes(multi_bytes)
    uploaded = store.put_file("b1", "in/multi.fq", str(src_multi))
    assert uploaded.crc32c is not None and uploaded.crc32c.endswith("-3")
    s3.objects[("b1", "in/multi.fq")]["metadata"].pop("checksum-crc32c-full", None)

    dest_multi = tmp_path / "multi.fq"
    got_multi = store.get_file(
        "b1",
        "in/multi.fq",
        str(dest_multi),
        expected_byte_count=len(multi_bytes),
        expected_crc32c=uploaded.crc32c,
    )
    assert dest_multi.read_bytes() == multi_bytes
    assert got_multi.crc32c == uploaded.crc32c
    assert got_multi.full_crc32c == crc32c_base64(multi_bytes)

    s3.objects[("b1", "in/multi.fq")]["parts"][1] = b"T" * 512
    with pytest.raises(ProviderError, match="object_crc32c_mismatch"):
        store.get_file("b1", "in/multi.fq", str(tmp_path / "corrupt.fq"))

    bad_crc_dest = tmp_path / "bad_crc.fq"
    with pytest.raises(ProviderError, match="object_crc32c_mismatch"):
        store.get_file(
            "b1",
            "in/small.fq",
            str(bad_crc_dest),
            expected_crc32c="AAAAAA==",
        )
    assert not bad_crc_dest.exists()
    bad_crc_dest.write_bytes(b"previously verified")
    before = set(tmp_path.iterdir())
    with pytest.raises(ProviderError, match="object_crc32c_mismatch"):
        store.get_file("b1", "in/small.fq", str(bad_crc_dest), expected_crc32c="AAAAAA==")
    assert bad_crc_dest.read_bytes() == b"previously verified"
    assert set(tmp_path.iterdir()) == before

    shape_dest = tmp_path / "shape_change.fq"
    with pytest.raises(ProviderError, match="object_crc32c_mismatch"):
        store.get_file(
            "b1",
            "in/small.fq",
            str(shape_dest),
            expected_byte_count=len(small),
            expected_crc32c=uploaded.crc32c,
        )
    assert not shape_dest.exists()

    s3.objects[("b1", "in/no_crc.fq")] = {
        "body": small,
        "crc32c": None,
        "etag": "deadbeef",
        "metadata": {},
    }
    no_crc_dest = tmp_path / "no_crc.fq"
    with pytest.raises(ProviderError, match="object_crc32c_mismatch"):
        store.get_file(
            "b1",
            "in/no_crc.fq",
            str(no_crc_dest),
            expected_byte_count=len(small),
            expected_crc32c=uploaded.crc32c,
        )
    assert not no_crc_dest.exists()


def test_folder_listing_preserves_the_matching_prefix_and_stops_at_one_level() -> None:
    store = InMemoryObjectStore()
    for key in ("runs/one/in/data", "runs/one/log", "runs/two/file", "runs/direct", "other/file"):
        store.put_bytes("bucket", key, b"data")
    assert store.list_folders("bucket", "runs/") == ("runs/one", "runs/two")
    assert store.list_folders("bucket", "runs/o") == ("runs/one",)
    assert store.list_folders("bucket", "runs/one/") == ("runs/one/in",)
    assert store.list_folders("bucket", "missing") == ()


@pytest.mark.parametrize("wrong", ["repeated", "total", "missing", "version"])
def test_download_does_not_install_inconsistent_ranges(tmp_path: Path, wrong: str) -> None:
    dest = tmp_path / "genome.fa"
    dest.write_bytes(b"original")

    def reply(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(
                200, headers={"Content-Length": "8", "Accept-Ranges": "bytes", "ETag": '"v1"'}
            )
        first = request.headers.get("range") == "bytes=0-3"
        assert request.headers.get("If-Range") == '"v1"'
        headers = {"Content-Range": "bytes 0-3/8" if first else "bytes 4-7/8", "ETag": '"v1"'}
        if not first:
            if wrong == "repeated":
                headers["Content-Range"] = "bytes 0-3/8"
            if wrong == "total":
                headers["Content-Range"] = "bytes 4-7/9"
            if wrong == "missing":
                del headers["Content-Range"]
            if wrong == "version":
                headers["ETag"] = '"v2"'
        return httpx.Response(206, content=b"ABCD", headers=headers)

    with pytest.raises(ProviderError, match="transfer_range"):
        fetch_verified_file(
            ("https://ftp.ncbi.nlm.nih.gov/genomes/all/genome.fa",),
            dest,
            range_chunk_bytes=4,
            http_transport=httpx.MockTransport(reply),
        )
    assert dest.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [dest]
