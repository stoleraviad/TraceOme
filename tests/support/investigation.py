"""Record a completed grouping and use Stage 3 to issue its draft and decision."""

from collections.abc import Sequence

from tests.support.agent_runs import finish_data, start_data, turn_data

from traceome.agents.guards import result_fingerprint
from traceome.agents.outcomes import AgentCheckpoint
from traceome.domain.agent import AgentUsageSummary
from traceome.domain.agent_records import ToolCallRecordedPayload
from traceome.domain.contracts import canonical_json_digest
from traceome.domain.events import JourneyEvent
from traceome.domain.handoffs import InvestigationOutcome, StageCompleted
from traceome.domain.item_trace import ItemTrace
from traceome.domain.observations import (
    INVESTIGATION_DRAFT_BUILT_EVENT,
    InvestigationFindings,
    InvestigationTable,
)
from traceome.domain.ports import ArtifactReader
from traceome.domain.review import ReviewDecision
from traceome.engine.review import ReviewEngine
from traceome.engine.store import LocalFileStore
from traceome.workflows.briefing import make_brief
from traceome.workflows.evidence import (
    InvestigationSummaryOutput,
    flag_result,
    grouping_digest,
    grouping_inputs,
    investigation_results,
    investigation_state,
)
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.investigation.stage import (
    _deliver_draft,
    _draft_from_grouping,
)
from traceome.workflows.milestones import project_milestones
from traceome.workflows.policies import INVESTIGATION_POLICY
from traceome.workflows.read_models.item_trace import build_item_trace


def trace_from_events(
    events: Sequence[JourneyEvent],
    artifacts: ArtifactReader,
    *,
    anchor_id: str | None = None,
    claim_id: str | None = None,
) -> ItemTrace:
    """Reopen the exact event sequence supplied by a replay or fault test."""
    history = InvestigationHistory.read(events, artifacts)
    return build_item_trace(
        project_milestones(history.events), history, anchor_id=anchor_id, claim_id=claim_id
    )


def record_grouping(
    store: LocalFileStore,
    table: InvestigationTable,
    source: JourneyEvent,
    findings: InvestigationFindings,
) -> InvestigationOutcome:
    role = "investigation_agent"
    assert findings.summary is not None
    uid = findings.summary.run_event_id
    inputs = grouping_inputs(table, str(source.payload["source"]), canonical_json_digest([]))
    work = AgentCheckpoint(
        sources={
            "table": findings.table_artifact_ref.artifact_id,
            "table_event_id": source.event_id,
            "inputs": canonical_json_digest(inputs),
            "source": inputs["source"],
        }
    )
    key = work.work_id(store.journey_id, "investigation", role)
    brief = make_brief(store.events(), role, work, evidence_ids=(source.event_id,)).model_dump(
        mode="json"
    )
    store.append(
        "AgentRunStarted",
        {
            **start_data(role, stage="investigation"),
            "work_id": key,
            "sources": dict(work.sources),
            "brief": brief,
            "brief_digest": canonical_json_digest(brief),
            "user_prompt_sha256": "c" * 64,
        },
        event_id=uid,
        parent_ids=(source.event_id,),
    )
    last = store.append(
        "ModelTurnRecorded",
        turn_data(role, uid, tools=("flag_for_researcher_review",) * len(findings.flagged)),
        parent_ids=(uid,),
    )
    flags = {}
    for tid, note in findings.flagged.items():
        assert note and note.run_event_id == uid
        flags[tid] = note.text
        call = ToolCallRecordedPayload(
            role=role,
            run_event_id=uid,
            request_number=1,
            tool_name="flag_for_researcher_review",
            args={"target_ids": [tid], "reason": note.text},
            status="succeeded",
            result_fingerprint=result_fingerprint(flag_result([tid])),
        )
        last = store.append(
            "ToolCallRecorded", call.model_dump(mode="json"), parent_ids=(last.event_id,)
        )
    output = InvestigationSummaryOutput.model_validate(
        {"summary": [{"group": "all", "check": "outcome"}]}
    )
    findings = findings.validated_copy(
        update={
            "summary": output.bind(table, flags).summary.note(role, uid),
            "results": investigation_results(table),
        }
    )
    groups = {tid: section.key for section in findings.sections for tid in section.target_ids}
    store.append(
        "AgentRunFinished",
        {
            **finish_data(role, uid, usage=AgentUsageSummary(requests=1, tool_calls=len(flags))),
            "work_id": key,
            "accepted": {
                "work_id": key,
                "output": output.model_dump(mode="json"),
                "conflicts": [],
                "state": investigation_state(grouping_digest(groups, flags), {}),
            },
        },
        parent_ids=(last.event_id,),
    )
    draft = _draft_from_grouping(
        table,
        findings,
        project_milestones(store.events()),
        policy=INVESTIGATION_POLICY,
        agent_run_event_id=uid,
        draft_inputs=inputs,
    )
    event = store.append(
        INVESTIGATION_DRAFT_BUILT_EVENT,
        draft.model_dump(mode="json"),
        parent_ids=(source.event_id, uid),
    )
    approval = None
    if draft.review:
        engine = ReviewEngine(store)
        request = engine.request_review(draft.review, parent_ids=(event.event_id,))
        approval, _ = engine.record_decision(
            request.event_id,
            ReviewDecision(
                request_id=draft.review.request_id,
                basis_digest=draft.basis_digest,
                action="approve",
                decided_by="Demo reviewer",
            ),
        )
    completed = _deliver_draft(
        store,
        project_milestones(store.events()),
        table_event=source,
        draft_event=event,
        draft=draft,
        run_id=store.journey_id,
        approval=approval,
    )
    assert isinstance(completed, StageCompleted)
    return completed.handoff
