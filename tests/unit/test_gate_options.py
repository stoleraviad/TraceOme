"""Gate 1 choices shared by the workspace and the CLI."""

from typing import Any

import pytest
from pydantic import ValidationError
from tests.support.execution import execution_parameters
from tests.support.reviews import RUN, gate1_subject

from traceome.domain.execution import Stage2ReusePointer
from traceome.domain.review_subjects import Gate1Subject
from traceome.interfaces.gate_options import (
    GateOptionRefused,
    gate1_option_amendment,
    gate1_options,
)

_SOURCE = Stage2ReusePointer(
    run_id=RUN,
    plan_id=RUN,
    reuse_key="a" * 64,
    receipt_digest="b" * 64,
    reference_genome="GRCh38.p14",
    bucket="example",
    output_prefix="prior/",
    image="registry/worker:old",
    receipt_key="r.json",
)


def _subject(**fields: Any) -> Gate1Subject:
    return Gate1Subject.model_validate(
        {
            **gate1_subject(reuse=fields.get("reuses_stage2_outputs", False)),
            "parameters": {
                **execution_parameters().model_dump(mode="json"),
                "gpu_capacity": "preemptible",
                "h100_disk_gib": 400,
            },
            **fields,
        }
    )


@pytest.mark.parametrize(
    ("fields", "stage2", "offered", "gpu_enabled", "path"),
    [
        ({}, "full", False, True, "CPU BWA index build"),
        (
            {"reuses_stage2_outputs": True, "reuse_source": _SOURCE},
            "reuse",
            True,
            False,
            f"Reuse earlier run {RUN}",
        ),
        ({"declined_reuse_source": _SOURCE}, "full", True, True, "CPU BWA index build"),
        (
            {"reuses_stage2_outputs": True},
            "reuse",
            False,
            False,
            "Reuse this run's verified Stage 2 outputs",
        ),
    ],
)
def test_gate1_options_derive_from_the_subject(
    fields: dict[str, Any], stage2: str, offered: bool, gpu_enabled: bool, path: str
) -> None:
    options = gate1_options(_subject(**fields))
    assert options.stage2 == stage2
    assert (options.reuse_offer is not None) is offered
    assert options.gpu_enabled is gpu_enabled
    assert options.stage2_path == path
    assert options.gpu_capacity == "preemptible"


def test_gate1_option_amendments_and_refusals() -> None:
    reusing = _subject(reuses_stage2_outputs=True, reuse_source=_SOURCE)
    declined = _subject(declined_reuse_source=_SOURCE)
    plain = _subject(
        index_routes=["galaxy", "build"],
        index_source={"kind": "build", "rationale": "Build this reference."},
    )
    assert gate1_options(plain).index_alternatives == ("galaxy",)
    assert gate1_option_amendment(plain, index_route="galaxy").as_payload() == {
        "index_route": "galaxy"
    }
    with pytest.raises(GateOptionRefused, match="available reference"):
        gate1_option_amendment(plain, index_route="prepared")

    assert gate1_option_amendment(reusing, stage2="full").as_payload() == {
        "reuse_stage2_outputs": False
    }
    assert gate1_option_amendment(declined, stage2="reuse").as_payload() == {
        "reuse_stage2_outputs": True
    }
    assert gate1_option_amendment(plain, gpu_capacity="on_demand").as_payload() == {
        "execution_choices": {"gpu_capacity": "on_demand"}
    }
    assert gate1_option_amendment(
        reusing, stage2="full", gpu_capacity="on_demand"
    ).as_payload() == {
        "reuse_stage2_outputs": False,
        "execution_choices": {"gpu_capacity": "on_demand"},
    }

    with pytest.raises(GateOptionRefused, match="no earlier run"):
        gate1_option_amendment(plain, stage2="reuse")
    with pytest.raises(GateOptionRefused, match="while reusing"):
        gate1_option_amendment(reusing, gpu_capacity="on_demand")
    with pytest.raises(GateOptionRefused, match="while reusing"):
        gate1_option_amendment(declined, stage2="reuse", gpu_capacity="on_demand")
    with pytest.raises(GateOptionRefused, match="already uses Spot"):
        gate1_option_amendment(plain, gpu_capacity="preemptible")
    with pytest.raises(GateOptionRefused, match="already chose the reuse"):
        gate1_option_amendment(reusing, stage2="reuse")
    with pytest.raises(GateOptionRefused, match="choose"):
        gate1_option_amendment(plain)


def test_gate1_subject_never_holds_both_reuse_sources() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        _subject(reuses_stage2_outputs=True, reuse_source=_SOURCE, declined_reuse_source=_SOURCE)


@pytest.mark.parametrize("source", ["reuse_source", "declined_reuse_source"])
def test_both_choices_need_the_exact_receipt(source: str) -> None:
    unbound = _SOURCE.model_dump(exclude={"receipt_digest"})
    with pytest.raises(ValidationError) as caught:
        _subject(reuses_stage2_outputs=source == "reuse_source", **{source: unbound})
    (error,) = caught.value.errors()
    assert (error["loc"], error["type"]) == ((source, "receipt_digest"), "missing")
