"""Journey classification, lineage and amendments."""

from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import JsonValue, ValidationError
from tests.support.agent_runs import finish_data, start_data, turn_data
from tests.support.reviews import (
    agent_subject,
    amendment_subject,
    execution_subject,
    gate1_subject,
    gate2_subject,
)

from traceome.domain.agent import AgentUsageSummary
from traceome.domain.agent_records import build_journey_digest
from traceome.domain.events import JourneyEvent
from traceome.domain.handoffs import FastqInput, RunRequest
from traceome.domain.provenance import AgentNote
from traceome.domain.review import ReviewDecision, ReviewRequest
from traceome.engine.review import ReviewEngine
from traceome.engine.store import LocalFileStore
from traceome.workflows.amendments import (
    AmendmentInvalid,
    Gate1Amendment,
    amendable_fields,
    parse_amendment,
)
from traceome.workflows.journey_feed import (
    FeedCursorState,
    advance_journey_feed,
    build_journey_feed,
)
from traceome.workflows.milestones import (
    REFERENCE_SELECTED_EVENT,
    MilestoneEventValidator,
    project_milestones,
)

_SELECTION: dict[str, JsonValue] = {
    "inputs_digest": {"decisions": "a" * 64},
    "accession": "GCF_000001405.40",
    "assembly_name": "GRCh38.p14",
    "organism_name": "Homo sapiens",
    "taxon_id": 9606,
    "reference_bases": 3_100_000_000,
    "rationale": "Verified.",
}


def _store(tmp_path: Path) -> LocalFileStore:
    return LocalFileStore(tmp_path / "run", validators=[MilestoneEventValidator()])


def _agent_work_request(run_event_id: str, *, continue_count: int = 0) -> ReviewRequest:
    return ReviewRequest(
        kind="agent_work",
        request_id=str(uuid4()),
        stage="planning",
        reason="Agent reference_planner paused (question): which assembly?",
        basis_digest="a" * 64,
        legal_actions=("continue", "abort"),
        action_destinations={"continue": "agent", "abort": "stop"},
        consequences={"continue": "Answer.", "abort": "Stop."},
        subject={
            **agent_subject(),
            "role": "reference_planner",
            "cause": "question",
            "run_event_id": run_event_id,
            "continue_count": continue_count,
            "question": {
                "found_so_far": "Two assemblies.",
                "conflict": "Paper says hg19.",
                "question": "Use GRCh38 or hg19?",
            },
        },
        agent_notes=(
            AgentNote(
                role="reference_planner",
                text="Question: Use GRCh38 or hg19?",
                run_event_id=run_event_id,
            ),
        ),
    )


def _build_journey(tmp_path: Path) -> tuple[LocalFileStore, dict[str, str]]:
    store = _store(tmp_path)
    ids: dict[str, str] = {}
    engine = ReviewEngine(store)
    ids["inspected"] = store.append(
        "InputsInspected",
        {
            "fastq_count": 2,
            "paper_count": 0,
            "sample_id": "S",
            "work_id": "c" * 64,
            "total_fastq_bytes": 2048,
        },
    ).event_id
    role = "reference_planner"
    started = store.append("AgentRunStarted", start_data(role))
    ids["started"] = started.event_id
    ids["turn"] = store.append(
        "ModelTurnRecorded",
        turn_data(role, started.event_id, tools=("describe_assembly",)),
        parent_ids=(started.event_id,),
    ).event_id
    ids["tool"] = store.append(
        "ToolCallRecorded",
        {
            "role": role,
            "run_event_id": started.event_id,
            "request_number": 1,
            "tool_name": "describe_assembly",
            "args": {"accession": _SELECTION["accession"]},
            "status": "succeeded",
        },
        parent_ids=(ids["turn"],),
    ).event_id
    ask = _agent_work_request(started.event_id)
    ids["ask_turn"] = store.append(
        "ModelTurnRecorded",
        turn_data(role, started.event_id, request=2, tools=("ask_researcher",)),
        parent_ids=(ids["tool"],),
    ).event_id
    ids["ask_call"] = store.append(
        "ToolCallRecorded",
        {
            "role": role,
            "run_event_id": started.event_id,
            "request_number": 2,
            "tool_name": "ask_researcher",
            "args": ask.subject["question"],
            "status": "asked_researcher",
            "deferred_call_id": "ask1",
        },
        parent_ids=(ids["ask_turn"],),
    ).event_id
    ids["paused"] = store.append(
        "AgentRunFinished",
        finish_data(
            role,
            started.event_id,
            pause_reason="asks the researcher",
            asked=True,
            digest=build_journey_digest(store.events(), [started.event_id])[0],
            usage=AgentUsageSummary(requests=2, tool_calls=1),
        ),
        parent_ids=(ids["ask_call"],),
    ).event_id
    ask_ev = engine.request_review(ask)
    ids["ask"] = ask_ev.event_id
    receipt, _ = engine.record_decision(
        ask_ev.event_id,
        ReviewDecision(
            request_id=ask.request_id,
            basis_digest=ask.basis_digest,
            action="continue",
            decided_by="researcher@lab.org",
            reason="GRCh38.",
        ),
    )
    ids["answer"] = receipt.decision_event_id
    cont = store.append(
        "AgentRunStarted",
        start_data(role, continued_from=started.event_id, instruction="GRCh38."),
        parent_ids=(ids["paused"],),
    )
    ids["continued"] = cont.event_id
    ids["reply"] = store.append(
        "ModelTurnRecorded", turn_data(role, cont.event_id), parent_ids=(cont.event_id,)
    ).event_id
    ids["finished"] = store.append(
        "AgentRunFinished",
        finish_data(role, cont.event_id, continued=1, usage=AgentUsageSummary(requests=1)),
        parent_ids=(ids["reply"],),
    ).event_id
    ids["ref1"] = store.append(REFERENCE_SELECTED_EVENT, dict(_SELECTION)).event_id
    ids["ref2"] = store.append(
        REFERENCE_SELECTED_EVENT,
        {
            **_SELECTION,
            "supersedes_event_id": ids["ref1"],
            "stale_reason": "the researcher rejected the Gate 1 proposal",
        },
    ).event_id
    gate1 = ReviewRequest(
        kind="gate1",
        request_id=str(uuid4()),
        stage="planning",
        reason="Approve plan on GCF_000001405.40.",
        basis_digest="b" * 64,
        legal_actions=("approve", "abort"),
        action_destinations={"approve": "stage", "abort": "stop"},
        consequences={"approve": "Go.", "abort": "Stop."},
        subject={
            **gate1_subject(display="~$3.35 (estimate)"),
            "proposal_revision": 2,
            "replanned": [],
        },
    )
    ids["gate1"] = engine.request_review(gate1).event_id
    ids["unknown"] = store.append("SomethingNew", {"x": 1}).event_id
    return store, ids


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("invented", "decision.action"),
        pytest.param("missing", "destination", marks=pytest.mark.tail),
        pytest.param("wrong_destination", "destination disagrees", marks=pytest.mark.tail),
        pytest.param("parent", "parent_ids", marks=pytest.mark.tail),
        pytest.param("basis", "basis_mismatch", marks=pytest.mark.tail),
    ],
)
def test_feed_refuses_an_unbound_decision_on_full_and_saved_reads(
    tmp_path: Path, damage: str, message: str
) -> None:
    store, ids = _build_journey(tmp_path)
    events = store.events()
    cut = next(i for i, event in enumerate(events) if event.event_id == ids["answer"])
    answer = events[cut]
    payload = answer.model_dump(mode="json")["payload"]
    if damage == "invented":
        payload["decision"]["action"] = "invented"
    elif damage == "missing":
        del payload["destination"]
    elif damage == "wrong_destination":
        payload["destination"] = "stop"
    elif damage == "basis":
        payload["decision"]["basis_digest"] = "f" * 64
    parents = (ids["started"],) if damage == "parent" else answer.parent_ids
    changed = answer.validated_copy(update={"payload": payload, "parent_ids": parents})
    prefix = events[:cut]
    cursor = advance_journey_feed(FeedCursorState(), 1, prefix).state
    restored = FeedCursorState.model_validate_json(cursor.model_dump_json())
    with pytest.raises(ValueError, match=message):
        build_journey_feed((*prefix, changed))
    with pytest.raises(ValueError, match=message):
        advance_journey_feed(restored, cut + 1, (changed,))
    approved = advance_journey_feed(restored, cut + 1, (answer,))
    assert tuple(approved.updates) == (ids["ask"],)
    update = approved.updates[ids["ask"]]
    assert update.answered and update.changed_at == cut + 1


def test_saved_cursor_resumes_at_every_agent_event(tmp_path: Path) -> None:
    store, _ = _build_journey(tmp_path)
    events = store.events()
    expected = build_journey_feed(events)
    for cut in range(len(events) + 1):
        prefix = advance_journey_feed(FeedCursorState(), 1, events[:cut])
        saved = prefix.state.model_dump_json()
        assert '"transcript"' not in saved
        restored = FeedCursorState.model_validate_json(saved)
        remaining = advance_journey_feed(restored, cut + 1, events[cut:])
        assert remaining.new_items == expected.items[cut:]


def test_journey_feed_classifies_levels_phase_needs_you_and_you_deterministically(
    tmp_path: Path,
) -> None:
    store, ids = _build_journey(tmp_path)
    feed = build_journey_feed(store.events())
    assert feed == build_journey_feed(store.events())
    by_id = {item.event_id: item for item in feed.items}
    assert [item.seq for item in feed.items] == list(range(1, len(store.events()) + 1))

    def view(key: str) -> tuple[str, str, bool, bool]:
        item = by_id[ids[key]]
        return item.level, item.phase, item.needs_you, item.you

    assert view("inspected") == ("quiet", "planning", False, False)
    assert view("started") == ("quiet", "planning", False, False)
    assert view("tool") == ("step", "planning", False, False)
    assert view("turn") == ("noise", "planning", False, False)
    assert view("paused") == ("step", "planning", False, False)
    assert view("ask") == ("key", "planning", False, False)  # answered -> no longer needs you
    assert view("answer") == ("key", "planning", False, True)
    assert view("continued") == ("quiet", "planning", False, False)
    assert view("finished") == ("step", "planning", False, False)
    assert view("ref1") == ("step", "planning", False, False)
    assert view("gate1") == ("key", "planning", True, False)
    assert view("unknown") == ("noise", "planning", False, False)

    assert by_id[ids["paused"]].title == "reference_planner paused (question): asks the researcher"
    for item in (by_id[ids["paused"]], by_id[ids["ask"]]):
        assert "Agent note (reference_planner): Question: Use GRCh38 or hg19?" in item.details
        assert not [d for d in item.details if d.startswith("Question:")]
    assert by_id[ids["ask"]].review_kind == "agent_work"
    assert by_id[ids["answer"]].title == "You continued reference_planner (continue #1)"
    assert "Your words: GRCh38." in by_id[ids["answer"]].details
    assert by_id[ids["continued"]].title == "reference_planner continued (continue #1)"
    assert by_id[ids["finished"]].details == ("after 1 researcher-approved continue(s)",)
    assert by_id[ids["gate1"]].review_kind == "gate1"
    assert "Compute cost ~$3.35 (estimate)" in by_id[ids["gate1"]].details

    assert by_id[ids["ref1"]].superseded_by_event_id == ids["ref2"]
    assert by_id[ids["ref2"]].supersedes_event_id == ids["ref1"]
    assert by_id[ids["ref1"]].stale_reason is None
    assert by_id[ids["ref2"]].stale_reason == "the researcher rejected the Gate 1 proposal"
    assert (
        "Re-derived because the researcher rejected the Gate 1 proposal"
        in by_id[ids["ref2"]].details
    )

    assert [i.event_id for i in feed.needs_you] == [ids["gate1"]]
    assert {i.event_id for i in feed.key_items} == {ids["ask"], ids["answer"], ids["gate1"]}
    assert feed.at_levels("noise") == (
        by_id[ids["turn"]],
        by_id[ids["ask_turn"]],
        by_id[ids["reply"]],
        by_id[ids["unknown"]],
    )


def test_feed_keeps_recorded_filters_and_outcomes_without_repeating_agent_prose(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    role = "investigation_agent"
    started = store.append("AgentRunStarted", start_data(role, stage="investigation"))
    calls: list[tuple[str, dict[str, JsonValue], dict[str, JsonValue]]] = [
        ("group_rows_by_filter", {"status": "stated"}, {"status": "replayed"}),
        (
            "group_rows_by_filter",
            {"statuses": ["stated", "conflicted"]},
            {
                "status": "succeeded",
                "empty": True,
                "stuck": "warn",
                "stuck_reason": "Nothing found.",
            },
        ),
        (
            "get_target_detail",
            {"target_id": "T-0003"},
            {"status": "succeeded", "refusal_reason": "No more inspections for this row."},
        ),
        (
            "get_target_detail",
            {"target_id": "T-0049", "include_all_flanking": True},
            {"status": "failed", "error_type": "ValueError"},
        ),
        (
            "flag_for_researcher_review",
            {"target_ids": [f"T-{n:04}" for n in range(1, 50)], "reason": "private prose"},
            {"status": "succeeded"},
        ),
        (
            "query_table",
            {"text_grep": "x" * 300 + " rs12345"},
            {"status": "provider_failed", "fault_class": "transient"},
        ),
    ]
    parent = store.append(
        "ModelTurnRecorded",
        turn_data(role, started.event_id, tools=tuple(name for name, _, _ in calls)),
        parent_ids=(started.event_id,),
    ).event_id
    for tool, args, outcome in calls:
        parent = store.append(
            "ToolCallRecorded",
            {
                "role": role,
                "run_event_id": started.event_id,
                "request_number": 1,
                "tool_name": tool,
                "args": args,
                **outcome,
            },
            parent_ids=(parent,),
        ).event_id

    start, _, old, new, refused, detail, flag, long = build_journey_feed(store.events()).items
    assert refused.title.endswith("→ refused") and "succeeded" not in refused.title
    assert refused.details == ("No more inspections for this row.",)
    assert not start.details
    assert 'status="stated") → replayed' in old.title
    assert 'statuses=["stated","conflicted"]) → succeeded (empty, stuck: warn)' in new.title
    assert 'include_all_flanking=true, target_id="T-0049") → failed (ValueError)' in detail.title
    assert "49 IDs" in flag.title and "T-0001" in flag.title and "private prose" not in flag.title
    assert long.title.endswith("→ provider_failed (transient)")
    assert "rs12345" in long.title

    report = build_journey_feed(store.events(), include_agent_context=False)
    assert [item.event_id for item in report.items] == [ev.event_id for ev in store.events()]
    assert report.items[2].title == "investigation_agent: group_rows_by_filter → replayed"
    assert report.items[4].title == "investigation_agent: get_target_detail → refused"
    assert "T-0049" not in report.items[5].title and "rs12345" not in report.items[-1].title


@pytest.mark.parametrize(
    ("event", "missing"), [("InputsInspected", "paper_count"), ("ClaimRecorded", "claims")]
)
def test_missing_feed_counts_name_the_field(tmp_path: Path, event: str, missing: str) -> None:
    store = LocalFileStore(tmp_path / "run")
    store.append(event, {"fastq_count": 2})
    with pytest.raises(ValidationError, match=missing):
        build_journey_feed(store.events())


def test_researcher_and_agent_explanations_survive_wrapping(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "run")
    words = "Check both records. " * 20 + "Compare rs12345."
    intake = RunRequest(
        run_id=store.journey_id,
        sample_id="S",
        fastq_inputs=(
            FastqInput(location="s3://bucket/r1.fastq.gz", byte_count=1024, crc32c="AAAAAA=="),
        ),
        research_question=words,
        requested_by="researcher",
        requested_at="2026-12-07T00:00:00.000000Z",
    )
    store.append("RunRequested", intake.model_dump(mode="json"))
    role = "paper_reader"
    run = store.append("AgentRunStarted", start_data(role))
    pause = store.append(
        "AgentRunFinished",
        finish_data(role, run.event_id, pause_reason=words),
        parent_ids=(run.event_id,),
    )
    store.append(
        "AgentRunStarted",
        start_data(role, continued_from=run.event_id, instruction=words),
        parent_ids=(pause.event_id,),
    )
    request, _, paused, continued = build_journey_feed(store.events()).items
    assert words in request.title and words in continued.details[0] and words in paused.title


def test_agent_fact_lineage_requires_supersedes_of_the_latest_fact(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first = store.append(REFERENCE_SELECTED_EVENT, dict(_SELECTION))
    with pytest.raises(ValueError, match="without setting supersedes_event_id"):
        store.append(REFERENCE_SELECTED_EVENT, dict(_SELECTION))
    with pytest.raises(ValueError, match="does not reference a prior milestone"):
        store.append(REFERENCE_SELECTED_EVENT, {**_SELECTION, "supersedes_event_id": str(uuid4())})
    second = store.append(
        REFERENCE_SELECTED_EVENT, {**_SELECTION, "supersedes_event_id": first.event_id}
    )
    with pytest.raises(ValueError, match="must match active milestone"):
        store.append(
            REFERENCE_SELECTED_EVENT, {**_SELECTION, "supersedes_event_id": first.event_id}
        )
    state = project_milestones(store.events())
    assert state.reference_selected_event_id == second.event_id
    assert state.superseded_event_ids == (first.event_id,)


def test_typed_amendment_seam_derives_fields_and_reports_pydantic_field_errors() -> None:
    assert amendable_fields(Gate1Amendment) == (
        "reset_execution_choices",
        "reference_genome",
        "targets",
        "execution_choices",
        "paper_artifacts",
        "reuse_stage2_outputs",
        "index_route",
    )
    parsed = parse_amendment(Gate1Amendment, {"targets": "rs1"}, gate="Gate 1")
    assert parsed.targets == ("rs1",)
    with pytest.raises(AmendmentInvalid) as caught:
        parse_amendment(
            Gate1Amendment,
            {"targets": [], "execution_choices": {"h100_disk_gib": 10}},
            gate="Gate 1",
        )
    errors = {(e.field, e.error_type) for e in caught.value.field_errors}
    assert errors == {
        ("targets", "too_short"),
        ("execution_choices.h100_disk_gib", "greater_than_equal"),
    }
    assert str(caught.value).startswith("invalid Gate 1 amendment — ")
    with pytest.raises(ValidationError):
        Gate1Amendment.model_validate({"target_hints": ["rs1"]})


def test_gate1_feed_renders_replanned_only_when_present() -> None:
    def _gate1(replanned: list[str] | None) -> JourneyEvent:
        return JourneyEvent.model_validate(
            {
                "event_id": str(uuid4()),
                "journey_id": str(uuid4()),
                "occurred_at": "2026-12-08T12:00:00.000000Z",
                "event_type": "ReviewRequested",
                "payload": {
                    "request_id": str(uuid4()),
                    "legal_actions": ["abort"],
                    "action_destinations": {"abort": "stop"},
                    "consequences": {"abort": "Stop."},
                    "stage": "planning",
                    "kind": "gate1",
                    "reason": "Approve plan",
                    "basis_digest": "a" * 64,
                    "subject": {
                        **gate1_subject(),
                        "proposal_revision": 1 if replanned is None else 2,
                        "replanned": replanned,
                    },
                },
            }
        )

    feed = build_journey_feed((_gate1(None), _gate1([])))
    assert not any(d.startswith("Re-planned:") for d in feed.items[0].details)
    assert any(d == "Re-planned: proposal only" for d in feed.items[1].details)


_DRIFT = {
    "url": "https://example.org/ref.fa",
    "attempts": 2,
    "expected_md5": "a" * 32,
    "actual_md5": "b" * 32,
}


@pytest.mark.parametrize(
    ("kind", "stage", "subject", "expected_detail"),
    [
        (
            "agent_work",
            "planning",
            agent_subject(),
            "paper_reader paused (question), continue #2 so far",
        ),
        (
            "gate1",
            "planning",
            {**gate1_subject(), "proposal_revision": 2, "replanned": ["reference_genome"]},
            "Compute cost $1.50",
        ),
        (
            "gate2",
            "investigation",
            gate2_subject(),
            "Conflicted T-0001: allele mismatch",
        ),
        (
            "execution",
            "execution",
            {
                **execution_subject(),
                "status": "failed",
                "worker_failure": {
                    "location": "store",
                    "byte_count": 42,
                    "crc32c": None,
                    "step": "download",
                    "status": "failed",
                    "exit_code": 1,
                    "logs": [],
                    "source_drift": _DRIFT,
                },
                "conflict": {"kind": "source_drifted", **_DRIFT},
            },
            "Conflict: source_drifted at https://example.org/ref.fa",
        ),
        (
            "amendment_validation",
            "planning",
            amendment_subject(),
            "targets: must not be empty",
        ),
    ],
)
def test_review_requested_parses_typed_review_subjects(
    kind: str, stage: str, subject: dict[str, object], expected_detail: str
) -> None:
    event = JourneyEvent.model_validate(
        {
            "event_id": str(uuid4()),
            "journey_id": str(uuid4()),
            "occurred_at": "2026-12-08T12:00:00.000000Z",
            "event_type": "ReviewRequested",
            "payload": {
                "request_id": str(uuid4()),
                "legal_actions": ["abort"],
                "action_destinations": {"abort": "stop"},
                "consequences": {"abort": "Stop."},
                "stage": stage,
                "kind": kind,
                "reason": "Review needed",
                "basis_digest": "a" * 64,
                "subject": subject,
            },
        }
    )
    feed = build_journey_feed((event,))
    assert expected_detail in feed.items[0].details


@pytest.mark.parametrize(
    ("subject", "refused"),
    [
        ({}, "role"),
        ({"role": "two\nlines", "cause": "stuck"}, "role"),
        ({"role": "paper_reader", "cause": "tired"}, "cause"),
        ({"role": "paper_reader", "cause": "stuck", "continue_count": -1}, "continue_count"),
        (
            {"role": "paper_reader", "cause": "stuck", "omitted_digest_lines": -1},
            "omitted_digest_lines",
        ),
    ],
)
def test_review_requested_agent_work_rejects_malformed_subject(
    subject: dict[str, object], refused: str
) -> None:
    event = JourneyEvent.model_validate(
        {
            "event_id": str(uuid4()),
            "journey_id": str(uuid4()),
            "occurred_at": "2026-12-08T12:00:00.000000Z",
            "event_type": "ReviewRequested",
            "payload": {
                "request_id": str(uuid4()),
                "legal_actions": ["abort"],
                "action_destinations": {"abort": "stop"},
                "consequences": {"abort": "Stop."},
                "stage": "planning",
                "kind": "agent_work",
                "reason": "Paused",
                "basis_digest": "a" * 64,
                "subject": subject,
            },
        }
    )
    with pytest.raises(ValidationError, match=refused):
        build_journey_feed((event,))


@pytest.mark.parametrize(
    ("kind", "fields", "missing"),
    [
        ("InvestigationDraftBuilt", {"agent_rerun": False}, "agent_run_event_id"),
        pytest.param("ExplanatorySynthesisSkipped", {}, "reason", marks=pytest.mark.tail),
        pytest.param(
            "ExecutionProposalCompiled", {"targets": []}, "reference_genome", marks=pytest.mark.tail
        ),
        pytest.param(
            "FastqInputsStaged",
            {"objects": [], "reused": True},
            "receipt_key",
            marks=pytest.mark.tail,
        ),
        pytest.param(
            "ReferenceSelected", {"accession": "GCF_1"}, "assembly_name", marks=pytest.mark.tail
        ),
    ],
)
def test_feed_does_not_invent_missing_step_details(
    tmp_path: Path, kind: str, fields: dict[str, JsonValue], missing: str
) -> None:
    store = LocalFileStore(tmp_path / "run")
    store.append(kind, fields)
    with pytest.raises(ValidationError, match=missing):
        build_journey_feed(store.events())
    with pytest.raises(ValidationError, match=missing):
        advance_journey_feed(FeedCursorState(), 1, store.events())


@pytest.mark.parametrize("invalid", [True, pytest.param(0, marks=pytest.mark.tail)])
def test_feed_refuses_an_unsupported_gate2_skip(tmp_path: Path, invalid: bool | int) -> None:
    store = LocalFileStore(tmp_path / "run")
    store.append(
        "Gate2NotRequired",
        {
            "basis_digest": "f" * 64,
            "reason": "no_exceptions_and_require_gate2_false",
            "require_gate2": invalid,
            "total_targets": 2,
        },
    )
    with pytest.raises(ValidationError, match="require_gate2"):
        build_journey_feed(store.events())
