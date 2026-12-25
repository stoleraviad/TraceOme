"""Local report invariants independent of source events and artifact access."""

import pytest
from pydantic import ValidationError
from tests.support.reports import artifact_ref, minimal_sections
from tests.support.reviews import BASIS, RUN, gate3_subject

from traceome.domain.provenance import FactReference
from traceome.domain.report import (
    ExplanatorySynthesis,
    JourneyLogLine,
    ReportEntryFact,
    ReportGroup,
    ReportPreference,
    ReportPreferences,
)
from traceome.workflows.reporting.models import ReportExplanationOutput


@pytest.mark.parametrize(
    "change",
    [
        {"status": "no_coverage"},
        {"section": "conflicted"},
        {"depth": 1},
        {"observed_alt": "T"},
        {"genotype_quality": -3},
    ],
)
def test_unverified_entry_cannot_report_a_call(change: dict[str, object]) -> None:
    entry = ReportEntryFact(
        record_kind="none",
        target_id="T-0001",
        label="A",
        claim_id=BASIS,
        section="stated",
        status="stated",
        verdict="stated",
        claim="Stated.",
        asserted_by=("researcher",),
    )
    with pytest.raises(ValidationError):
        entry.validated_copy(update=change)


def test_zero_quality_is_still_recorded_for_a_verified_target() -> None:
    row = ReportEntryFact(
        record_kind="exact_record",
        observed_ref="A",
        observed_alt="G",
        target_id="T-0001",
        label="A",
        claim_id=BASIS,
        section="no_coverage",
        status="no_coverage",
        verdict="verified",
        claim="Insufficient support.",
        asserted_by=("researcher",),
        genotype_quality=0,
        depth=12,
        genotype="0/0",
    )
    assert row.genotype_quality == 0
    with pytest.raises(ValidationError, match="cannot have a call"):
        row.validated_copy(
            update={"record_kind": "none", "observed_ref": None, "observed_alt": None}
        )


def test_group_and_preview_agree() -> None:
    group = ReportGroup(
        block="verified", section="no_coverage", caption="No coverage.", target_ids=("T-0001",)
    )
    for change in (
        {"block": "not_verified"},
        {"target_ids": ()},
        {"target_ids": ("T-0001", "T-0001")},
        {"differences": ("assembly_differs",)},
    ):
        with pytest.raises(ValidationError):
            group.validated_copy(update=change)
    sections = minimal_sections()
    for update in (
        {"groups": (group,)},
        {"entry_count": 1},
        {"entries_truncated": True},
        {"journey_log_artifact_ref": artifact_ref()},
    ):
        with pytest.raises(ValidationError):
            sections.validated_copy(update=update)
    with pytest.raises(ValidationError):
        sections.thresholds.validated_copy(update={"minimum_depth": 1})
    with pytest.raises(ValidationError):
        sections.thresholds.validated_copy(update={"minimum_depth": 0, "amended": True})


def test_report_preferences_identify_the_action_and_decision() -> None:
    item = ReportPreference(
        claim_id=BASIS,
        label="A",
        original_target_id="T-0001",
        target_id="T-0001",
        action="exclude",
        state="excluded",
        evidence_digest=BASIS,
        request_event_id=RUN,
        decision_event_id=RUN,
        decided_by="Sam",
        reason=None,
    )
    for state in ("restored", "absent"):
        with pytest.raises(ValidationError):
            item.validated_copy(update={"state": state})
    prefs = ReportPreferences.model_validate(gate3_subject()["preferences"])
    for change in (
        {"items": (item, item)},
        {"synthesis_reason": "Late change"},
        {"synthesis_decision_event_id": RUN},
        {"investigation_changed": True},
    ):
        with pytest.raises(ValidationError):
            prefs.validated_copy(update=change)


def test_log_and_explanations_require_support() -> None:
    for change in ({"phase": "done"}, {"level": "something"}):
        line = JourneyLogLine(
            event_id=RUN,
            seq=1,
            event_type="RunRequested",
            title="Requested.",
            phase="request",
            level="key",
        )
        with pytest.raises(ValidationError):
            line.validated_copy(update=change)
    with pytest.raises(ValidationError):
        ExplanatorySynthesis(
            report_id=RUN,
            basis_digest=BASIS,
            narrative="Observed.",
            disclaimer="Explanation.",
            references=(FactReference(path="all.count", value="42"),),
        )
    valid = {"highlights": ["{all.count}"]}
    assert ReportExplanationOutput.model_validate(valid).highlights == ("{all.count}",)
    for key, value in [
        ("exceptions", [{"target_id": "T-0001", "note": "None"}]),
        ("conclusion", "None"),
    ]:
        with pytest.raises(ValidationError) as refused:
            ReportExplanationOutput.model_validate({**valid, key: value})
        assert [(item["loc"], item["type"]) for item in refused.value.errors()] == [
            ((key,), "extra_forbidden")
        ]


@pytest.mark.parametrize(
    "text",
    [
        "The whole profile agrees.",
        "The whole profile disagrees.",
        "T-0001 has a heterozygous 0/1 call.",
        "{finding.low_quality} so the marker is absent.",
        " {finding.low_quality}{finding.low_depth}",
    ],
)
def test_highlights_cannot_smuggle_an_interpretation(text: str) -> None:
    with pytest.raises(ValidationError):
        ReportExplanationOutput.model_validate({"highlights": [text]})
    with pytest.raises(ValidationError):
        ReportExplanationOutput.model_validate({"highlights": [], "conclusion": text})


def test_writer_can_select_nothing_and_cannot_repeat_or_flood_the_summary() -> None:
    assert ReportExplanationOutput.model_validate({"highlights": []}).highlights == ()
    for refs in (["{finding.low_quality}"] * 2, [f"{{group.{i}}}" for i in range(6)]):
        with pytest.raises(ValidationError):
            ReportExplanationOutput.model_validate({"highlights": refs})
