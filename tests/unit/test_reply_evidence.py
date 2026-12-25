"""The investigator can choose a statement only from the current item's evidence."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from traceome.domain.observations import InvestigationTable, ObservedTargetRow
from traceome.workflows.evidence import (
    InvestigationSummaryOutput,
    ReplyChoices,
    reply_page,
    verify_reply_reads,
)


def table_for(**changes: Any) -> InvestigationTable:
    row = ObservedTargetRow(
        target_id="T-0001",
        label="marker",
        claim_id="1" * 64,
        expected_ref="A",
        expected_alt="C",
        verdict="verified",
        status="reference_confirmed",
        record_kind="reference_block",
        observed_alt="<NON_REF>",
        block_end=100,
        position=70,
        contig="7",
        genotype="0/0",
        depth=10,
        genotype_quality=20,
    )
    return InvestigationTable(
        support_rule="record-v2",
        run_id="journey",
        target_list_id="targets",
        reference_genome="assembly",
        vcf_uri="sample",
        minimum_depth=10,
        minimum_genotype_quality=20,
        window_flank_bases=0,
        rows=(row.validated_copy(update=changes),),
    )


def test_symbolic_block_retains_the_placeholder_from_the_file() -> None:
    page = reply_page(table_for(observed_alt="<*>"), "T-0001")
    assert "<*> is a symbolic placeholder" in page["parts"]["alternate"]
    assert "<NON_REF>" not in page["parts"]["alternate"]
    assert "named ALT is unknown" in page["parts"]["record"]


def response(*parts: str, resolution: str = "complete", **extra: str) -> InvestigationSummaryOutput:
    choices = dict.fromkeys(ReplyChoices.model_fields, False)
    choices.update(dict.fromkeys(parts, True))
    reply = {"target_id": "T-0001", "parts": choices, "resolution": resolution, **extra}
    return InvestigationSummaryOutput.model_validate({"summary": [], "replies": [reply]})


@pytest.mark.parametrize("assembly", ["GRCh37", None])
def test_rejected_locus_is_only_a_stated_coordinate_on_every_page(assembly: str | None) -> None:
    from traceome.workflows.investigation.table_query import TableQuery

    table = table_for(
        verdict="unresolvable",
        status=None,
        record_kind="none",
        observed_alt=None,
        block_end=None,
        depth=None,
        genotype=None,
        genotype_quality=None,
        stated_assembly=assembly,
    )
    answer = response("position").bind(table, {}).replies["T-0001"]
    assert "7:70 on assembly" not in answer.text
    assert "Stated 7:70" in answer.text and (assembly or "assembly unstated") in answer.text
    assert "unverified for this run" in answer.text
    rows = TableQuery().page(table)["rows"]
    assert isinstance(rows, list)
    assert rows[0]["stated_assembly"] == assembly
    assert rows[0]["position_scope"] == "stated"
    assert table.rows[0].locus is None
    verified = table_for(stated_assembly=assembly)
    assert verified.rows[0].locus == ("7", 70)
    assert "7:70 on assembly" in response("position").bind(verified, {}).replies["T-0001"].text


def test_reference_block_does_not_supply_an_interior_base_or_an_alt_call() -> None:
    table = table_for()
    bound = response("record", "reference", "genotype", "alternate").bind(table, {})
    note = bound.replies["T-0001"]
    assert "reference block" in note.text
    assert "Requested REF A" in note.text
    assert "No explicit REF at this position" in note.text
    assert "GT 0/0" in note.text and "only REF indices" in note.text
    assert "<NON_REF> is a symbolic placeholder" in note.text
    assert "requested ALT C" in note.text
    assert [r.path for r in note.references] == [
        "T-0001.reply.record",
        "T-0001.reply.reference",
        "T-0001.reply.genotype",
        "T-0001.reply.alternate",
    ]
    assert note.text == " ".join(ref.value for ref in note.references)
    start = response("reference").bind(table_for(observed_ref="A"), {})
    assert "Recorded REF A" in start.replies["T-0001"].text


@pytest.mark.parametrize(
    ("gt", "expected"),
    [
        ("0|2", "does not include it"),
        ("1/2", "includes it"),
        ("1", "includes it"),
        ("0/.", "undetermined"),
    ],
)
def test_listed_and_in_gt_are_independent(gt: str, expected: str) -> None:
    table = table_for(
        record_kind="exact_record",
        observed_ref="A",
        observed_alt="C,T,<NON_REF>",
        genotype=gt,
        block_end=None,
        status="different_allele_or_anomaly",
    )
    reply = response("alternate").bind(table, {}).replies["T-0001"]
    assert "lists the expected ALT C" in reply.text
    assert expected in reply.text


@pytest.mark.parametrize(
    ("gt", "encoding"),
    [
        ("0|2", "does not include it"),
        ("1/2", "includes it"),
        ("1/.", "includes it"),
        ("0/.", "undetermined"),
        ("3/9", "undetermined"),
    ],
)
def test_file_encoding_and_a_supported_call_are_distinct(gt: str, encoding: str) -> None:
    from traceome.workflows.evidence import called_genotype

    table = table_for(
        record_kind="exact_record",
        observed_ref="A",
        observed_alt="C,T,<NON_REF>",
        genotype=gt,
        block_end=None,
        status="low_confidence",
        depth=2,
        genotype_quality=6,
    )
    entry = table.rows[0]
    assert called_genotype(entry).includes_expected is None
    note = response("alternate").bind(table, {}).replies["T-0001"]
    assert "Record ALT C,T,<NON_REF>" in note.text
    assert encoding in note.text
    assert "does not establish a supported call" in note.text
    assert "DP 2 is below" in note.text and "GQ 6 is below" in note.text


def test_a_different_reference_does_not_establish_the_requested_alt() -> None:
    table = table_for(
        record_kind="exact_record",
        observed_ref="T",
        observed_alt="C,<NON_REF>",
        genotype="1/1",
        block_end=None,
        status="low_confidence",
        depth=2,
    )
    note = response("alternate").bind(table, {}).replies["T-0001"]
    assert "undetermined" in note.text and "includes it" not in note.text


def test_support_uses_recorded_inclusive_limits_without_rewriting_the_row() -> None:
    table = table_for()
    answer = response("support")
    reply = answer.bind(table, {}).replies["T-0001"].text
    assert "DP 10 meets" in reply and "GQ 20 meets" in reply
    other = table.validated_copy(update={"minimum_depth": 11, "minimum_genotype_quality": 21})
    reply = answer.bind(other, {}).replies["T-0001"].text
    assert "DP 10 is below" in reply and "GQ 20 is below" in reply
    assert "11" in reply and "21" in reply
    assert table.rows == other.rows


def test_limited_calls_retain_support_even_when_only_gt_is_requested() -> None:
    table = table_for(status="low_confidence", depth=6, genotype_quality=18)
    reply = response("genotype").bind(table, {}).replies["T-0001"]
    assert "GT 0/0" in reply.text
    assert "DP 6 is below" in reply.text and "GQ 18 is below" in reply.text
    assert [r.path for r in reply.references] == ["T-0001.reply.genotype", "T-0001.reply.support"]


def test_missing_fields_do_not_become_zero_or_evidence_of_absence() -> None:
    table = table_for(status="no_coverage", depth=None, genotype_quality=0, genotype="./.")
    reply = response("record", "support", "read_counts").bind(table, {}).replies["T-0001"].text
    assert "reference block" in reply and "No callable support" in reply
    assert "DP was not recorded" in reply and "GQ 0 is below" in reply
    assert "AD" in reply and "MIN_DP" in reply and "not available" in reply
    none = table_for(
        status="no_coverage",
        record_kind="none",
        observed_alt=None,
        block_end=None,
        genotype=None,
        depth=None,
        genotype_quality=None,
    )
    assert "No record covers" in response("record").bind(none, {}).replies["T-0001"].text
    unverified = table_for(
        status=None,
        verdict="conflicted",
        record_kind="none",
        observed_alt=None,
        block_end=None,
        genotype=None,
        depth=None,
        genotype_quality=None,
    )
    note = response("record").bind(unverified, {}).replies["T-0001"].text
    assert "not checked" in note and "No record covers" not in note


def test_cannot_mix_a_free_assertion_with_selected_evidence_or_reuse_another_page() -> None:
    with pytest.raises(ValidationError):
        response("record", text="The file calls an ALT.")
    with pytest.raises(ValidationError):
        response("invented")
    table = table_for()
    page = reply_page(table, "T-0001")
    assert response("support").bind(table, {}).replies["T-0001"].text == page["parts"]["support"]
    for pages in [
        [],
        [reply_page(table_for(claim_id="2" * 64), "T-0001")],
        [reply_page(table_for(depth=12), "T-0001")],
    ]:
        with pytest.raises(ValueError, match="read_reply_evidence"):
            verify_reply_reads(table, ("T-0001",), pages)
    verify_reply_reads(table, ("T-0001",), [page])
    with pytest.raises(ValueError, match="target"):
        reply_page(table, "T-9999")


def test_the_wire_offers_each_topic_once_and_a_disjoint_fallback() -> None:
    table = table_for()
    page = reply_page(table, "T-0001")
    fields = ReplyChoices.model_json_schema()
    assert set(fields["required"]) == set(page["parts"]) - {"unanswered", "partial"}
    assert fields["additionalProperties"] is False
    assert all(field["type"] == "boolean" for field in fields["properties"].values())
    with pytest.raises(ValidationError, match="Choose evidence"):
        response()
    reply = response(resolution="unresolved").bind(table, {}).replies["T-0001"]
    assert reply.text == page["parts"]["unanswered"]
    assert [r.path for r in reply.references] == ["T-0001.reply.unanswered"]
    raw = response("reference").model_dump(mode="json")
    for invalid in [
        ["reference"] * 11,
        {"reference": True},
        {**raw["replies"][0]["parts"], "unanswered": True},
    ]:
        raw["replies"][0]["parts"] = invalid
        with pytest.raises(ValidationError):
            InvestigationSummaryOutput.model_validate(raw)


def test_resolution_distinguishes_an_unanswered_request_from_a_missing_field() -> None:
    table = table_for()
    missing = response("source").bind(table, {}).replies["T-0001"]
    assert missing.text == "No source line is attached to this item."
    with pytest.raises(ValidationError, match="Choose evidence"):
        response("source", resolution="unresolved")
    unavailable = response(resolution="unresolved").bind(table, {}).replies["T-0001"]
    assert "unresolved" in unavailable.text and "source line" not in unavailable.text
    partial = response("genotype", resolution="partial").bind(table, {}).replies["T-0001"]
    assert "GT 0/0" in partial.text and "rest of this question unresolved" in partial.text
    assert [r.path for r in partial.references] == ["T-0001.reply.genotype", "T-0001.reply.partial"]
    with pytest.raises(ValidationError):
        response("record", resolution="assumed")


def test_a_below_minimum_value_is_visible_even_under_another_status() -> None:
    table = table_for(
        record_kind="exact_record",
        status="different_allele_or_anomaly",
        observed_ref="A",
        observed_alt="*,C,<NON_REF>",
        genotype="1|2",
        depth=5,
        genotype_quality=66,
        block_end=None,
    )
    note = response("alternate").bind(table, {}).replies["T-0001"]
    assert "includes it" in note.text and "*,C,<NON_REF>" in note.text
    assert "DP 5 is below" in note.text and "GQ 66 meets" in note.text
    assert [r.path for r in note.references] == ["T-0001.reply.alternate", "T-0001.reply.support"]


def test_the_sample_column_is_separate_from_the_cited_source() -> None:
    table = table_for().validated_copy(update={"sample_names": ("file-sample",)})
    note = response("sample").bind(table, {}).replies["T-0001"]
    assert "file-sample" in note.text
    multiple = table.validated_copy(update={"sample_names": ("file-sample", "second")})
    note = response("sample").bind(multiple, {}).replies["T-0001"]
    assert "multiple" in note.text and "file-sample" not in note.text


def test_a_page_for_the_same_claim_in_a_different_sample_cannot_substitute() -> None:
    table = table_for().validated_copy(update={"sample_names": ("first",)})
    other = table.validated_copy(update={"sample_names": ("second",)})
    with pytest.raises(ValueError, match="read_reply_evidence"):
        verify_reply_reads(table, ("T-0001",), [reply_page(other, "T-0001")])


@pytest.mark.parametrize("cycle", [True, False])
def test_repeated_or_unrequested_reads_are_bounded(tmp_path: Path, cycle: bool) -> None:
    import asyncio

    from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    from traceome.adapters.fakes import InMemoryVariantSource
    from traceome.agents.outcomes import Paused
    from traceome.agents.runtime import run_agent_loop
    from traceome.engine.store import LocalFileStore
    from traceome.workflows.investigation.agents import (
        InvestigationAgentDeps,
        build_investigation_agent,
        build_investigation_prompt,
    )

    table = table_for()
    store = LocalFileStore(tmp_path / "run")
    targets = ["T-0001"] * 8 if cycle else [f"T-{n:04}" for n in range(2, 10)]
    calls = [("load_capability", {"id": "reply_evidence"})]
    calls.extend(("read_reply_evidence", {"target_id": target}) for target in targets)
    steps = iter(enumerate(calls))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        index, (name, args) = next(steps)
        return ModelResponse(parts=[ToolCallPart(name, args, tool_call_id=f"call-{index}")])

    result = asyncio.run(
        run_agent_loop(
            build_investigation_agent(has_questions=True),
            prompt=build_investigation_prompt(table=table, amendment_notes="", has_questions=True),
            user_prompt="Read the record for the first target.",
            deps=InvestigationAgentDeps(
                table=table,
                question_ids=("T-0001",),
                variants=InMemoryVariantSource(),
            ),
            model=FunctionModel(respond),
            journey=store,
            artifacts=store,
            stage="investigation",
        )
    )
    assert isinstance(result, Paused) and result.cause == "stuck"
    receipts = [
        e.payload
        for e in store.events()
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == "read_reply_evidence"
    ]
    assert [r["stuck"] for r in receipts if r.get("stuck")] == ["warn", "pause"]
    if cycle:
        assert receipts[0]["status"] == "succeeded"
        assert all(r["status"] == "blocked_repeat" for r in receipts[1:])
    else:
        import json

        from traceome.domain.events import ArtifactReference

        for receipt in receipts:
            ref = ArtifactReference.model_validate(receipt["result_ref"])
            assert receipt.get("refusal_reason") and not receipt["progress"]
            assert json.loads(store.get_bytes(ref)) == {"error": receipt["refusal_reason"]}


def test_selected_column_and_ordered_allele_depths_stay_separate_from_support() -> None:
    table = table_for(
        record_kind="exact_record",
        observed_ref="A",
        observed_alt="G,C,<NON_REF>",
        genotype="2|0",
        allele_depths=(2, 0, 8, None),
        depth=13,
        genotype_quality=2,
        block_end=None,
        status="low_confidence",
    ).validated_copy(update={"sample_names": ("a", "b"), "selected_sample": "b"})
    note = response("sample", "read_counts").bind(table, {}).replies["T-0001"]
    assert "selected column is b" in note.text
    assert "AD 2,0,8,." in note.text and "A,G,C,<NON_REF>" in note.text
    assert "8/10 (80%)" in note.text and "8/13" not in note.text
    assert "GQ 2 is below" in note.text and "MIN_DP not recorded" in note.text


@pytest.mark.parametrize(
    ("genotype", "bins"),
    [
        ("1", (8, 2)),
        pytest.param("0/1/1", (8, 2), marks=pytest.mark.tail),
        ("0/1", (0, 0)),
        pytest.param("0/1", (None, 2), marks=pytest.mark.tail),
        ("0/1", (1, 4, 2)),
        pytest.param("0/0", (8, 2), marks=pytest.mark.tail),
        ("1/.", (8, 2)),
        ("0/1", None),
    ],
)
def test_no_split_from_total_depth_or_an_unidentified_pair(
    genotype: str, bins: tuple[int | None, ...] | None
) -> None:
    table = table_for(
        record_kind="exact_record",
        observed_ref="A",
        observed_alt="C",
        genotype=genotype,
        allele_depths=bins,
        depth=10,
        block_end=None,
    )
    text = response("read_counts").bind(table, {}).replies["T-0001"].text
    assert "%" not in text


def test_block_minimum_zero_is_retained_and_never_substituted_for_dp() -> None:
    table = table_for(min_dp=0, depth=19)
    text = response("read_counts", "support").bind(table, {}).replies["T-0001"].text
    assert "MIN_DP 0" in text and "DP 19 meets" in text and "AD not recorded" in text


def test_support_of_a_block_does_not_imply_a_site_measurement() -> None:
    table = table_for(status="low_confidence", min_dp=4, depth=19)
    note = response("support").bind(table, {}).replies["T-0001"]
    assert "Exact site depth is unknown" in note.text
    assert "DP 19 meets" in note.text and "MIN_DP 4 is below" in note.text
