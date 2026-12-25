"""Unit tests for Phase 3 domain port value contracts and non-destructive invariants."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from traceome.domain.ports import (
    ComputeJobPort,
    JobSpec,
    ObjectStorePort,
    VariantPlacement,
    VcfRegionQuery,
)


def test_job_spec_requires_disk_size_defaults_no_timeout_and_forbids_both_gpu_and_cpu() -> None:
    spec = JobSpec(
        name="job-1",
        image="cr.nebius.cloud/worker@sha256:abc",
        disk_size="250Gi",
        gpu="h100:1",
    )
    assert spec.gpu == "h100:1"
    assert spec.cpu is None
    assert spec.disk_size == "250Gi"
    assert spec.timeout_seconds is None

    # Explicit 4h GPU timeout is accepted
    spec_4h = spec.model_copy(update={"timeout_seconds": 14400})
    assert spec_4h.timeout_seconds == 14400

    # Omitting disk_size must fail (Phase 4 estimator supplies disk_size explicitly)
    with pytest.raises(ValidationError):
        JobSpec.model_validate(
            {"name": "job-missing-disk", "image": "cr.nebius.cloud/worker@sha256:abc"}
        )

    with pytest.raises(ValidationError, match="gpu and cpu"):
        JobSpec(
            name="job-2",
            image="cr.nebius.cloud/worker@sha256:abc",
            disk_size="250Gi",
            gpu="h100:1",
            cpu="amd:16",
        )


def test_variant_placement_allows_empty_indel_allele_and_forbids_dash() -> None:
    indel = VariantPlacement(
        variant_id="rs99",
        contig="NC_000001.11",
        position=100,
        ref="ATG",
        alt="",
        source="ncbi_dbsnp",
    )
    assert indel.alt == ""

    with pytest.raises(ValidationError, match="cannot be '-'"):
        VariantPlacement(
            variant_id="rs99",
            contig="NC_000001.11",
            position=100,
            ref="ATG",
            alt="-",
            source="ncbi_dbsnp",
        )


@pytest.mark.parametrize(
    ("contig", "start", "end"),
    [
        ("chr1", 0, 10),
        ("chr1", 100, 99),
    ],
)
def test_vcf_region_query_rejects_invalid_intervals(contig: str, start: int, end: int) -> None:
    with pytest.raises(ValidationError):
        VcfRegionQuery(contig=contig, start=start, end=end)


def test_cloud_ports_expose_no_destructive_methods() -> None:
    """ADR 0020/0037: storage and compute ports never expose delete or cancel methods."""
    forbidden = ("delete", "remove", "purge", "cancel", "destroy")
    for proto in (ObjectStorePort, ComputeJobPort):
        attrs = [name for name in dir(proto) if not name.startswith("_")]
        for attr in attrs:
            assert not any(word in attr.lower() for word in forbidden), (
                f"{proto.__name__}.{attr} violates non-destructive port invariant"
            )
