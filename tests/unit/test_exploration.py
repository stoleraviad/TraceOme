"""Exercise the post-run reader through real approvals, questions and a fresh service."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import httpx
import httpx2
import pytest
from pydantic import JsonValue, SecretStr
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from traceome.adapters.llm import build_nebius_model
from traceome.domain.exploration import ConversationTurn, ExplorationAnswer, ExplorationQuestion
from traceome.domain.vocab import ReviewAction, RunMode
from traceome.interfaces import demo
from traceome.interfaces.api import create_app
from traceome.interfaces.commands import RunStatusView, SubmitReviewCommand
from traceome.interfaces.service import RunService, RunServiceError
from traceome.settings import Settings
from traceome.workflows.exploration import RunEvidence
from traceome.workflows.exploration import ask as ask_evidence


def review(
    service: RunService,
    state: RunStatusView,
    action: ReviewAction = "approve",
    payload: dict[str, JsonValue] | None = None,
) -> RunStatusView:
    request = state.pending_review
    assert request
    return service.submit_review(
        SubmitReviewCommand(
            run_id=state.run_id,
            request_event_id=request.request_event_id,
            action=action,
            payload=payload or {},
            decided_by="Researcher",
            reason="Check on the remaining targets." if action == "abort" else None,
        )
    )


def ask(
    service: RunService, run_id: str, message: str, previous: ExplorationAnswer | None = None
) -> ExplorationAnswer:
    return service.ask_run(
        run_id,
        ExplorationQuestion(
            revision=service.get_exploration(run_id).revision,
            question=message,
            history=(previous.turn,) if previous else (),
        ),
    )


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("file", marks=pytest.mark.tail)])
@pytest.mark.parametrize("action", ["intake", "correct", "add", "drop"])
def test_contig_case_survives_selection_and_reopening(
    tmp_path: Path, backend: Literal["sqlite", "file"], action: str
) -> None:
    from traceome.domain.review_subjects import Gate1Subject

    lower, upper = "v:2129317 C>T", "V:2129317 C>T"
    labels = (lower, upper) if action in ("intake", "drop") else (lower,)
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with closing(RunService(settings)) as service:
        first = service.start_run(
            service.demo_command(target_hints=labels, review_checkpoint="Inspect the contigs.")
        )
        assert first.pending_review and first.pending_review.kind == "gate1"
        assert Gate1Subject.model_validate(first.pending_review.subject).target_labels == labels
        if action == "correct":
            first = review(service, first, "amend", {"targets": [upper]})
            assert first.pending_review and first.pending_review.kind == "gate1"
            shown = Gate1Subject.model_validate(first.pending_review.subject)
            assert shown.target_labels == (upper,)
            assert shown.scope and shown.scope.unmatched == (lower,)
        gate = review(service, first)
        assert gate.pending_review and gate.pending_review.kind == "gate2"
        if action == "add":
            gate = review(service, gate, "amend", {"target_hints": [upper]})
        if action == "drop":
            gate = review(service, gate, "amend", {"drop_targets": [lower]})
        draft = review(service, gate)
        assert draft.pending_review and draft.pending_review.kind == "gate3"
        assert review(service, draft).state == "completed"
    with closing(RunService(settings)) as fresh:
        report = fresh.get_report(first.run_id)
        assert report.kind == "published"
        expected = {upper: "reference_confirmed"}
        if action in ("intake", "add"):
            expected[lower] = "unresolvable"
        assert {r.label: r.section for r in report.sections.entries} == expected
        assert [r.label for r in report.sections.unreported] == (
            [lower] if action == "drop" else []
        )
        selection = fresh.get_item_trace(first.run_id).selection
        assert selection is not None
        assert selection.scope.unmatched == ((lower,) if action == "correct" else ())


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("file", marks=pytest.mark.tail)])
def test_fresh_questions_open_checked_records_without_changing_the_report(
    tmp_path: Path,
    backend: Literal["sqlite", "file"],
) -> None:
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with closing(RunService(settings)) as service:
        command = service.demo_command(research_question="Which targets need a closer look?")
        state = service.start_run(command)
        gate = review(service, review(service, state))
        with pytest.raises(RunServiceError, match="report_not_published"):
            service.get_exploration(gate.run_id)
        with pytest.raises(RunServiceError, match="report_not_published"):
            service.ask_run(
                gate.run_id, ExplorationQuestion(revision="0" * 64, question="What happened?")
            )
        done = review(service, gate)
        run_id = done.run_id
        original = service.get_report(run_id)
        assert original.kind == "published"
        events = service.read_events(run_id)
        seen = service.get_exploration(run_id)
        assert seen.original_question == command.research_question and seen.row_count == 49
        assert seen.kind == "published" and seen.report_id == original.report_id
        assert seen.basis_digest == original.basis_digest
        assert seen.thresholds and seen.thresholds.minimum_depth == 10
        entry = original.sections.entries[6]
        answer = ask(service, run_id, "What does T-0007 show?")
        assert answer.revision == seen.revision and answer.turn.focus == ("T-0007",)
        assert answer.requests > 1 and answer.reads
        lines = answer.cards[0].lines
        assert "File fields · GT 1/1 · DP 2 · GQ 6" in lines
        assert f"Low confidence · {entry.claim}" in lines
        assert "DP 2 is below the saved minimum of 10." in lines
        assert "GQ 6 is below the saved minimum of 20." in lines
        (facts,) = (e.event_id for e in events if e.event_type == "GroundedReportPublished")
        assert [(link.label, link.event_id, link.claim_id) for link in answer.cards[0].sources] == [
            ("Open finding", facts, entry.claim_id),
            ("Observation table", original.sections.table_artifact_ref.source_event_id, None),
            ("Publication", facts, None),
        ]
    with closing(RunService(settings)) as fresh:
        assert fresh.get_exploration(run_id) == seen
        again = ask(fresh, run_id, "What about its allele depths?", answer)
        assert again.turn.focus == ("T-0007",) and "AD not recorded" in " ".join(
            again.cards[0].lines
        )
        simulated = ask(fresh, run_id, "Which targets have DP below 60?")
        result = simulated.cards[0]
        assert result.kind == "exploratory"
        expected = tuple(
            e.target_id for e in original.sections.entries if e.depth is not None and e.depth < 60
        )
        assert result.groups[0].target_ids == expected
        assert "DP 60" in " ".join(result.lines) and "GQ off" in " ".join(result.lines)
        unsupported = ask(fresh, run_id, "Re-run the analysis and publish a different report.")
        assert unsupported.cards[0].kind == "unavailable"
        with pytest.raises(RunServiceError, match="report_changed"):
            fresh.ask_run(run_id, ExplorationQuestion(revision="1" * 64, question="What happened?"))
        assert fresh.get_report(run_id) == original
        assert fresh.read_events(run_id) == events


def test_stop_before_planning_can_explain_its_limit_without_inventing_an_observation(
    tmp_path: Path,
) -> None:
    with closing(RunService(Settings(data_dir=tmp_path))) as service:
        stop = review(service, service.start_run(service.demo_command()), "abort")
        events = service.read_events(stop.run_id)
        seen = service.get_exploration(stop.run_id)
        assert seen.kind == "stopped" and seen.row_count is None and seen.report_id is None
        why = ask(service, stop.run_id, "Why did the run stop?")
        assert "Check on the remaining targets." in " ".join(why.cards[0].lines)
        target = ask(service, stop.run_id, "Show T-0001")
        assert target.cards[0].kind == "unavailable" and not target.turn.focus
        assert service.read_events(stop.run_id) == events


def test_closing_chat_keeps_partial_rows_and_marks_an_unapproved_comparison(
    tmp_path: Path,
) -> None:
    with closing(RunService(Settings(data_dir=tmp_path))) as service:
        first = service.start_run(service.demo_command())
        gate = review(service, review(service, first))
        changed = review(
            service,
            gate,
            "amend",
            {
                "comparison": {
                    "target_ids": ["T-0001", "T-0002"],
                    "question": "Who had the highest DP?",
                    "left": {"test": "highest_depth"},
                    "operation": "only",
                }
            },
        )
        stop = review(service, changed, "abort")
        events = service.read_events(stop.run_id)
        view = service.get_exploration(stop.run_id)
        assert view.kind == "stopped" and view.row_count == 49
        selected = ask(service, stop.run_id, "Explain the saved comparison.")
        assert "Unapproved" in selected.cards[0].title
        assert selected.cards[0].groups[0].target_ids == ("T-0002",)
        site = ask(service, stop.run_id, "What is recorded for T-0001?")
        assert "File fields · GT 0/0 · DP 13 · GQ 36" in site.cards[0].lines
        assert all(link.claim_id is None for link in site.cards[0].sources)
        assert service.read_events(stop.run_id) == events


@pytest.mark.parametrize("behavior", ["repeat", "invent", "recipe", "wrong_url", "budget"])
def test_agent_cannot_forge_evidence_or_loop(tmp_path: Path, behavior: str) -> None:
    requests = []

    def rogue(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        names = {tool.name for tool in info.function_tools}
        assert names == {
            "read_run",
            "read_page",
            "inspect_target",
            "find_targets",
            "compare_targets",
        }
        requests.append(names)
        if behavior == "repeat":
            call = ToolCallPart("read_run", {"topic": "stop"})
        elif behavior == "budget":
            assert len(requests) <= 8
            call = ToolCallPart(
                "read_run",
                {
                    "topic": (
                        "overview",
                        "question",
                        "plan",
                        "outputs",
                        "decisions",
                        "comparison",
                        "omissions",
                        "papers",
                    )[len(requests) - 1]
                },
            )
        elif behavior == "recipe":
            call = ToolCallPart("start_run", {})
        elif behavior == "wrong_url":
            call = ToolCallPart(
                "final_result", {"references": [1], "url": "https://example.invalid/"}
            )
        else:
            call = ToolCallPart("final_result", {"references": [999]})
        return ModelResponse(parts=[call])

    @asynccontextmanager
    async def factory(settings: Settings, mode: RunMode) -> AsyncIterator[Model]:
        assert mode == "demo"
        yield FunctionModel(rogue)

    with closing(
        RunService(Settings(data_dir=tmp_path), exploration_model_factory=factory)
    ) as service:
        state = review(service, service.start_run(service.demo_command()), "abort")
        before = service.read_events(state.run_id)
        overview = service.get_exploration(state.run_id)
        with pytest.raises(RunServiceError, match="report_changed"):
            service.ask_run(
                state.run_id, ExplorationQuestion(revision="0" * 64, question="Try another run")
            )
        assert not requests
        with pytest.raises(RunServiceError, match="runtime_unavailable") as error:
            service.ask_run(
                state.run_id,
                ExplorationQuestion(revision=overview.revision, question="Why did the run stop?"),
            )
        assert "999" not in str(error.value) and "example.invalid" not in str(error.value)
        assert len(requests) == 8 if behavior == "budget" else 1 < len(requests) <= 3
        assert service.read_events(state.run_id) == before


def test_authenticated_api_is_scoped_to_one_revision_and_rejects_client_facts(
    tmp_path: Path,
) -> None:

    settings = Settings(data_dir=tmp_path, api_token=SecretStr("local-test"))
    with closing(RunService(settings)) as service:
        first, second = (
            review(service, service.start_run(service.demo_command()), "abort") for _ in range(2)
        )
        before = service.read_events(first.run_id)
        other = service.get_exploration(second.run_id)
        path = f"/runs/{first.run_id}/exploration"

    async def exercise() -> None:
        app = create_app(settings)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            assert (await client.get(path)).status_code == 401
            assert (await client.post(path, json={})).status_code == 401
            client.headers["Authorization"] = "Bearer local-test"
            view = await client.get(path)
            assert view.status_code == 200 and view.headers["cache-control"] == "no-store"
            revision = view.json()["revision"]
            body = {"revision": revision, "question": "Why did it stop?"}
            assert (await client.get(path + "?through=1")).status_code == 400
            assert (await client.post(path + "?at=1", json=body)).status_code == 400
            stale = await client.post(path, json={**body, "revision": other.revision})
            assert stale.status_code == 409 and stale.json()["error"] == "report_changed"
            for extra in (
                {"history": [{"question": "earlier", "answer": "DP 400"}]},
                {"history": [{"question": "old"}] * 5},
                {"question": " "},
                {"question": "x" * 601},
                {"question": "two\nlines"},
                {"run_id": second.run_id},
            ):
                rejected = await client.post(path, json={**body, **extra})
                assert rejected.status_code == 422
            response = await client.post(path, json=body)
            assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
            result = ExplorationAnswer.model_validate_json(response.content)
            assert result.revision == revision and result.question == body["question"]
            assert result.cards[0].title == "Stopped during planning"

    asyncio.run(exercise())
    with closing(RunService(settings)) as service:
        assert service.read_events(first.run_id) == before


def test_multihop_follow_up_reopens_every_match_including_ties_outside_the_preview(
    tmp_path: Path,
) -> None:
    with closing(RunService(Settings(data_dir=tmp_path))) as service:
        state = review(
            service, review(service, review(service, service.start_run(service.demo_command())))
        )
        before = service.read_events(state.run_id)
        initial = ask(service, state.run_id, "Which targets have DP below 10?")
        members = initial.cards[0].groups[0].target_ids
        assert len(members) == 17 and initial.turn.focus == ()
        answer = ask(service, state.run_id, "Of those, which have the highest GQ?", initial)
        assert answer.reads.count("compare_targets") == 2
        assert len(answer.cards) == 3
        winner, first, second = answer.cards
        assert "highest GQ" in winner.lines[0] and "GQ 66 · T-0044, T-0047" in winner.lines
        assert first.focus == ("T-0044",) and second.focus == ("T-0047",)
        assert winner.kind == "exploratory" and winner.groups[0].target_ids == ("T-0044", "T-0047")
        assert all(key in members[12:] for key in winner.groups[0].target_ids)
        assert "17 in scope" in " ".join(winner.lines)
        assert answer.turn.focus == winner.groups[0].target_ids
        fields = service.ask_run(
            state.run_id,
            ExplorationQuestion(
                revision=answer.revision,
                question="What about their GT?",
                history=(initial.turn, answer.turn),
            ),
        )
        assert fields.cards == (winner, first, second)
        assert "DP 10" in str(answer.cards)
        combined = ask(
            service, state.run_id, "Which targets have the highest GQ among those with DP below 10?"
        )
        assert combined.cards == answer.cards
        assert combined.steps == answer.steps
        unsupported = ask(service, state.run_id, "Which targets have the highest GQ where DP > 10?")
        assert unsupported.cards[0].kind == "unavailable"
        missing = ask(service, state.run_id, "Of those, which have the highest GQ?")
        assert missing.cards[0].kind == "unavailable"
        empty = ask(service, state.run_id, "Which targets have DP below 0?")
        none = ask(service, state.run_id, "Of those, which have the highest GQ?", empty)
        assert none.cards[-1].kind == "unavailable" and "empty" in " ".join(none.cards[-1].lines)
        high = ask(service, state.run_id, "What were the saved highlights?")
        published = service.get_report(state.run_id)
        assert published.kind == "published" and published.explanatory_synthesis
        assert published.explanatory_synthesis.narrative in high.cards[0].lines
        assert published.publication.explanation
        assert (
            high.cards[0].sources[0].event_id
            == published.publication.explanation.event.source_event_id
        )
        assert service.read_events(state.run_id) == before


def test_reader_uses_the_configured_model_wire_format_and_only_bound_evidence(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    steps = [
        (
            "compare_targets",
            _below_ten().args_as_dict(),
        ),
        ("compare_targets", _highest_quality({"reference": 1, "group": "matches"})),
        ("inspect_target", {"target_id": "T-0047"}),
        ("final_result", {"references": [2, 3]}),
    ]

    def reply(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        calls.append(body)
        name, args = steps[len(calls) - 1]
        tools = {t["function"]["name"] for t in body["tools"]}
        assert name in tools
        assert "compare_targets" in tools and "load_capability" not in tools
        comparison = next(
            t["function"]["parameters"]
            for t in body["tools"]
            if t["function"]["name"] == "compare_targets"
        )
        assert {"left", "operation", "scope"} <= set(comparison["required"])
        assert not {"target_ids", "group", "within"} & comparison["properties"].keys()
        assert (
            not {"submit_review", "read_file", "run", "approve", "publish", "ask_researcher"}
            & tools
        )
        tool_call = {
            "id": f"call_{len(calls)}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return httpx2.Response(
            200,
            json={
                "id": "offline",
                "object": "chat.completion",
                "model": body["model"],
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "tool_calls": [tool_call]},
                    }
                ],
                "usage": {"prompt_tokens": 25, "completion_tokens": 8, "total_tokens": 33},
            },
        )

    @asynccontextmanager
    async def model(settings: Settings, mode: RunMode) -> AsyncIterator[Model]:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(reply)) as client:
            yield build_nebius_model(settings, http_client=client)

    settings = Settings(data_dir=tmp_path, nebius_api_key=SecretStr("unused-offline"))
    with closing(RunService(settings, exploration_model_factory=model)) as service:
        command = service.demo_command(research_question="Review my requested targets")
        state = review(service, review(service, review(service, service.start_run(command))))
        assert not calls
        result = ask(
            service, state.run_id, "Which targets have the highest GQ among those with DP below 10?"
        )
        assert result.steps == tuple(step[0] for step in steps)
        assert result.requests == len(calls) == 4 and (
            result.input_tokens,
            result.output_tokens,
        ) == (100, 32)
        assert result.cards[0].groups[0].target_ids == ("T-0044", "T-0047")
        assert "GQ 66" in str(result.cards[1].lines)
        assert "DP 10" in str(result.cards[0].lines)
        assert command.research_question in str(calls[0]["messages"])
        assert "T-0047" in str(calls[3]["messages"]) and "s3://" not in str(calls)
        assert str(tmp_path) not in str(calls) and "unused-offline" not in str(calls)
        before = service.read_events(state.run_id)
        revision = result.revision

    async def exhausted() -> None:
        calls.clear()
        steps[:] = [("final_result", {"references": [999]})] * 2
        app = create_app(settings, exploration_model_factory=model)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            failed = await client.post(
                f"/runs/{state.run_id}/exploration",
                json={"revision": revision, "question": "Private query"},
            )
            assert failed.status_code == 503 and failed.json()["error"] == "runtime_unavailable"
            assert failed.json().get("reader_usage") == {
                "requests": 2,
                "input_tokens": 50,
                "output_tokens": 16,
                "unmeasured_requests": 0,
            }
            assert len(calls) == 2
            assert all(
                value not in failed.text for value in ("999", "Private query", "unused-offline")
            )

    asyncio.run(exhausted())
    with closing(RunService(settings)) as fresh:
        assert fresh.read_events(state.run_id) == before


def test_compound_criteria_have_exact_scope_and_distinguish_off_from_reviewed(
    tmp_path: Path,
) -> None:
    with closing(RunService(Settings(data_dir=tmp_path))) as service:
        state = review(
            service, review(service, review(service, service.start_run(service.demo_command())))
        )
        report = service.get_report(state.run_id)
        assert report.kind == "published"
        rows = report.sections.entries
        both = ask(
            service, state.run_id, "Which targets have DP below 10 and GQ at least 20?"
        ).cards[0]
        assert both.kind == "exploratory" and "AND" in both.lines[0]
        assert both.groups[0].target_ids == tuple(
            row.target_id
            for row in rows
            if row.depth is not None
            and row.depth < 10
            and row.genotype_quality is not None
            and row.genotype_quality >= 20
        )
        either = ask(service, state.run_id, "Which targets have DP below 10 or GQ below 20?").cards[
            0
        ]
        assert "OR" in either.lines[0]
        assert either.groups[0].target_ids == tuple(
            row.target_id
            for row in rows
            if (row.depth is not None and row.depth < 10)
            or (row.genotype_quality is not None and row.genotype_quality < 20)
        )
        what_if = ask(service, state.run_id, "What if we raised DP to 12?").cards[0]
        assert "DP 12" in what_if.lines[0] and "GQ 20 (reviewed)" in what_if.lines[0]
        ambiguous = ask(
            service, state.run_id, "Which targets are NOT below DP 10 and GQ below 20?"
        ).cards[0]
        assert ambiguous.kind == "unavailable"
        for q in (
            "Which targets have DP <= 20?",
            "Which targets have DP below -5?",
            "Are there 7 targets with DP below 10?",
        ):
            assert ask(service, state.run_id, q).cards[0].kind == "unavailable"
        assert service.get_report(state.run_id) == report


def test_approved_publication_never_reactivates_an_expired_comparison(tmp_path: Path) -> None:
    with closing(RunService(Settings(data_dir=tmp_path))) as service:
        first = service.start_run(service.demo_command())
        draft = review(service, review(service, first))
        proposed = review(
            service,
            draft,
            "amend",
            {
                "comparison": {
                    "question": "Which targets have the highest DP?",
                    "target_ids": "all",
                    "operation": "only",
                    "left": {"test": "highest_depth"},
                }
            },
        )
        amended = review(service, proposed, "amend", {"excluded_target_ids": ["T-0001"]})
        done = review(service, amended)
        view = service.get_exploration(done.run_id)
        assert view.kind == "published" and view.row_count == 48
        assert "Expired comparison" in str(view.initial.lines)
        explanation = ask(service, done.run_id, "Explain the saved comparison.")
        card = explanation.cards[0]
        assert card.title == "Expired comparison" and card.groups == ()
        removed = ask(service, done.run_id, "What was excluded?")
        report = service.get_report(done.run_id)
        assert report.kind == "published" and report.sections.preferences
        assert (
            removed.cards[0].sources[0].event_id
            == report.sections.preferences.items[0].decision_event_id
        )
        current = ask(service, done.run_id, "Which targets have the highest DP?")
        assert current.cards[0].kind == "exploratory" and current.cards[0].groups
        assert not any("T-0001" in group.target_ids for group in current.cards[0].groups)


@pytest.fixture(scope="module")
def closed_run(tmp_path_factory: pytest.TempPathFactory) -> RunEvidence:
    with closing(RunService(Settings(data_dir=tmp_path_factory.mktemp("reader")))) as service:
        state = review(
            service, review(service, review(service, service.start_run(service.demo_command())))
        )
        return service.queries._exploration_evidence(state.run_id)


def _scripted_read(
    evidence: RunEvidence,
    question: str,
    *steps: list[ToolCallPart],
    history: tuple[ConversationTurn, ...] = (),
) -> tuple[ExplorationAnswer, list[list[ModelMessage]]]:
    calls: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(list(messages))
        assert len(calls) <= len(steps), messages[-1]
        return ModelResponse(parts=list(steps[len(calls) - 1]))

    output = asyncio.run(
        ask_evidence(
            FunctionModel(respond),
            evidence,
            ExplorationQuestion(question=question, revision=evidence.revision, history=history),
        )
    )
    return output, calls


def test_direct_reader_checks_revision_before_opening_model(closed_run: RunEvidence) -> None:
    seen = []

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        return ModelResponse(
            parts=[ToolCallPart("final_result", {"references": [], "reason": "clarify"})]
        )

    with pytest.raises(ValueError, match="revision"):
        asyncio.run(
            ask_evidence(
                FunctionModel(answer),
                closed_run,
                ExplorationQuestion(revision="0" * 64, question="What happened?"),
            )
        )
    assert not seen


@pytest.mark.parametrize("reverse", [False, True])
def test_a_guessed_item_cannot_be_selected_before_delivery(
    closed_run: RunEvidence, reverse: bool
) -> None:
    read = ToolCallPart("inspect_target", {"target_id": "T-0007"})
    answer = ToolCallPart("final_result", {"references": [1]})
    first = [answer, read] if reverse else [read, answer]
    result, calls = _scripted_read(
        closed_run, "Show T-0007", first, [ToolCallPart("final_result", {"references": [1]})]
    )
    assert len(calls) == 2
    sent = str(calls[1])
    assert "DP 2" in sent and "Low confidence" in sent and "GQ 6 is below" in sent
    assert result.cards[0].focus == ("T-0007",)


@pytest.mark.parametrize("wrong", ["T-0001", "T-9999"])
def test_an_opened_reference_still_needs_the_requested_identity(
    closed_run: RunEvidence, wrong: str
) -> None:
    result, calls = _scripted_read(
        closed_run,
        "What does T-0007 show?",
        [
            ToolCallPart("inspect_target", {"target_id": wrong}),
            ToolCallPart("inspect_target", {"target_id": "T-0007"}),
        ],
        [ToolCallPart("final_result", {"references": [1]})],
        [ToolCallPart("final_result", {"references": [2]})],
    )
    assert len(calls) == 3 and result.cards[0].focus == ("T-0007",)


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("file", marks=pytest.mark.tail)])
def test_no_ad_stays_outside_the_intersection_through_approval_and_exploration(
    tmp_path: Path, backend: Literal["file", "sqlite"]
) -> None:
    from traceome.domain.review_subjects import Gate3Subject

    settings = Settings(data_dir=tmp_path, store_backend=backend)
    question = "Which targets have AD and DP below 10?"
    with closing(RunService(settings)) as service:
        first = service.start_run(
            service.demo_command(target_hints=("unplaced",), review_checkpoint="Check.")
        )
        gate = review(service, review(service, first))
        draft = review(
            service,
            gate,
            "amend",
            {
                "comparison": {
                    "question": question,
                    "target_ids": "all",
                    "left": {"test": "has_ad"},
                    "operation": "intersection",
                    "right": {
                        "test": "below",
                        "minimum_depth": 10,
                        "minimum_genotype_quality": "off",
                    },
                    "assertion": {"measure": "count", "relation": "at_least", "number": 1},
                }
            },
        )
        assert draft.pending_review and draft.pending_review.kind == "gate3"
        comparison = Gate3Subject.model_validate(
            draft.pending_review.subject
        ).preferences.comparison
        assert comparison and comparison.result and comparison.result.verdict == "contradicted"
        approved = review(service, draft)
        assert approved.state == "completed"
    with closing(RunService(settings)) as fresh:
        report = fresh.get_report(approved.run_id)
        assert report.kind == "published" and report.sections.comparison == comparison
        (entry,) = report.sections.entries
        assert entry.record_kind == "none" and entry.allele_depths is None
        for text in (question, "Which targets have DP below 10 and DP at least 10?"):
            (card,) = ask(fresh, approved.run_id, text).cards
            assert card.kind == "exploratory"
            assert next(group for group in card.groups if group.key == "outside").target_ids == (
                entry.target_id,
            )
            assert any("No file record" in line for line in card.lines)


@pytest.mark.parametrize("fallback", [[1], [1, 2]])
def test_a_small_group_needs_a_calculation_to_select_its_winners(
    closed_run: RunEvidence, fallback: list[int]
) -> None:
    scope = ToolCallPart(
        "compare_targets",
        {
            "scope": "all",
            "operation": "only",
            "left": {"test": "passes", "minimum_depth": 100, "minimum_genotype_quality": "off"},
        },
    )
    prior, _ = _scripted_read(
        closed_run,
        "Which have DP at least 100?",
        [scope],
        [ToolCallPart("final_result", {"references": [1]})],
    )
    pair = ("T-0026", "T-0035")
    assert prior.turn.focus == pair
    read = [ToolCallPart("inspect_target", {"target_id": tid}) for tid in pair]
    first = ToolCallPart("final_result", {"references": [1]})
    result, calls = _scripted_read(
        closed_run,
        "Of those, which have the highest GQ?",
        read,
        [ToolCallPart("final_result", {"references": fallback})],
        [scope],
        [
            ToolCallPart(
                "compare_targets",
                _highest_quality({"reference": 3, "group": "matches"}),
            )
        ],
        [ToolCallPart("final_result", {"references": [4]})],
        history=(prior.turn,),
    )
    assert len(calls) == 5 and "compare_targets" in str(calls[2][-1])
    assert all(tid not in str(calls[0][0]) for tid in pair)
    (answer,) = result.cards
    assert answer.parents[0].group.target_ids == answer.groups[0].target_ids == pair
    assert "GQ 99 · T-0026, T-0035" in answer.lines

    fields, requests = _scripted_read(
        closed_run,
        "What about their GT?",
        [ToolCallPart("inspect_target", {"target_id": 1})],
        [scope],
        read,
        [ToolCallPart("final_result", {"references": [1, 2, 3]})],
        history=(prior.turn,),
    )
    assert "target_id" in str(requests[1][-1])
    assert fields.turn.focus == pair and fields.cards[0].groups[0].target_ids == pair
    named, _ = _scripted_read(closed_run, "Show T-0026", [read[0]], [first], history=(prior.turn,))
    assert named.turn.focus == ("T-0026",)


def test_failed_comparison_cannot_be_replaced_with_both_input_rows(closed_run: RunEvidence) -> None:
    ids = ("T-0026", "T-0035")
    earlier = ConversationTurn(
        question="Which have DP at least 100?", revision=closed_run.revision, focus=ids
    )
    answer, calls = _scripted_read(
        closed_run,
        "Of those, which have the highest GQ?",
        [ToolCallPart("inspect_target", {"target_id": item}) for item in ids],
        [ToolCallPart("compare_targets", _highest_quality(list(ids)))],
        [ToolCallPart("final_result", {"references": [1, 2]})],
        [ToolCallPart("final_result", {"references": [], "reason": "clarify"})],
        history=(earlier,),
    )
    assert len(calls) == 4 and "comparison failed" in str(calls[-1][-1])
    assert answer.cards[0].kind == "unavailable" and not answer.turn.focus


def _highest_quality(scope: object = "all") -> dict[str, object]:
    return {"scope": scope, "left": {"test": "highest_quality"}, "operation": "only"}


def _below_ten() -> ToolCallPart:
    return ToolCallPart(
        "compare_targets",
        {
            "scope": "all",
            "operation": "only",
            "left": {"test": "below", "minimum_depth": 10, "minimum_genotype_quality": "off"},
        },
    )


@pytest.mark.parametrize(
    ("test", "minimum", "expected", "other"),
    [
        ("change_depth", 12, (12, 37), "GQ 37 (reviewed)"),
        ("change_quality", 29, (17, 29), "DP 17 (reviewed)"),
    ],
)
def test_a_trial_minimum_keeps_the_other_reviewed_limit(
    closed_run: RunEvidence, test: str, minimum: int, expected: tuple[int, int], other: str
) -> None:
    from traceome.domain.observations import ObservationThresholds

    revised = replace(
        closed_run, thresholds=ObservationThresholds(minimum_depth=17, minimum_genotype_quality=37)
    )
    trial = {"test": test, "minimum": minimum}
    result, calls = _scripted_read(
        revised,
        "Try changing one cutoff",
        [
            ToolCallPart(
                "compare_targets",
                {
                    "scope": "all",
                    "operation": "only",
                    "left": {**trial, "minimum_genotype_quality": "off"},
                },
            )
        ],
        [ToolCallPart("compare_targets", {"scope": "all", "operation": "only", "left": trial})],
        [ToolCallPart("final_result", {"references": [1]})],
    )
    assert "reviewed_minima" in str(calls[0]) and "37" in str(calls[0])
    assert result.reads == ("compare_targets",)
    (card,) = result.cards
    assert other in card.lines[0]
    matches = tuple(
        row.target_id
        for row in revised.rows
        if row.depth is not None
        and row.depth >= expected[0]
        and row.genotype_quality is not None
        and row.genotype_quality >= expected[1]
    )
    assert matches and card.groups[0].target_ids == matches


def test_distinct_empty_searches_keep_their_query_and_cannot_rank_everything(
    closed_run: RunEvidence,
) -> None:
    result, calls = _scripted_read(
        closed_run,
        "Rank the first group by quality",
        [ToolCallPart("find_targets", {"text": "absent one"})],
        [
            ToolCallPart("find_targets", {"text": "absent two"}),
            ToolCallPart("find_targets", {"text": "absent three"}),
        ],
        [ToolCallPart("compare_targets", _highest_quality())],
        [
            ToolCallPart(
                "compare_targets",
                _highest_quality({"reference": 1, "group": "matches"}),
            )
        ],
        [ToolCallPart("final_result", {"references": [4]})],
    )
    assert "absent two" in str(calls[2][-1]) and "absent three" in str(calls[2][-1])
    assert "scope" in str(calls[3][-1])
    (card,) = result.cards
    assert card.kind == "unavailable" and "empty" in card.lines[0]
    assert card.parents[0].selection == "Search for absent one"
    assert card.parents[0].group.target_ids == ()


@pytest.mark.parametrize("reverse", [False, True])
def test_final_answer_must_wait_for_a_pending_rank(closed_run: RunEvidence, reverse: bool) -> None:
    rank = ToolCallPart("compare_targets", _highest_quality({"reference": 1, "group": "matches"}))
    first = ToolCallPart("final_result", {"references": [1]})
    result, calls = _scripted_read(
        closed_run,
        "Who has highest GQ among targets with DP below 10?",
        [_below_ten()],
        [first, rank] if reverse else [rank, first],
        [ToolCallPart("final_result", {"references": [2]})],
    )
    assert len(calls) == 3 and "GQ 66" in str(calls[2][-1])
    assert result.turn.focus == ("T-0044", "T-0047")
    assert len(result.cards[0].parents[0].group.target_ids) == 17


@pytest.mark.parametrize("named", [False, True])
def test_unrelated_search_and_row_cannot_substitute_for_each_other(
    closed_run: RunEvidence, named: bool
) -> None:
    answer, calls = _scripted_read(
        closed_run,
        "Show T-0001" if named else "Which targets have low confidence?",
        [
            ToolCallPart("inspect_target", {"target_id": "T-0001"}),
            ToolCallPart("find_targets", {"text": "status:low_confidence"}),
        ],
        [ToolCallPart("final_result", {"references": [1, 2] if named else [1]})],
        [ToolCallPart("final_result", {"references": [1] if named else [2]})],
    )
    assert len(calls) == 3
    (selected,) = answer.cards
    if named:
        assert selected.focus == ("T-0001",) and not selected.groups
    else:
        assert len(selected.groups[0].target_ids) == 15
        assert "T-0001" not in selected.groups[0].target_ids


def test_out_of_scope_comparison_names_the_gap_without_ranking_a_subset(
    closed_run: RunEvidence,
) -> None:
    answer = asyncio.run(
        ask_evidence(
            demo.exploration_model(),
            closed_run,
            ExplorationQuestion(
                question="Which of T-0001 and T-9999 have the highest GQ?",
                revision=closed_run.revision,
            ),
        )
    )
    (card,) = answer.cards
    assert card.kind == "unavailable" and not answer.turn.focus
    assert "T-9999" in str(card.lines) and "scope" in str(card.lines)
    assert not card.groups and answer.reads == ("compare_targets",)


def test_a_rejected_rank_cannot_fall_back_to_the_first_step(closed_run: RunEvidence) -> None:
    rank = ToolCallPart("compare_targets", _highest_quality({"reference": 1, "group": "matches"}))
    answer, calls = _scripted_read(
        closed_run,
        "Who has highest GQ among targets with DP below 10?",
        [_below_ten(), rank],
        [ToolCallPart("final_result", {"references": [1]})],
        [rank],
        [ToolCallPart("final_result", {"references": [2]})],
    )
    assert len(calls) == 4 and "comparison failed" in str(calls[2][-1])
    assert answer.turn.focus == ("T-0044", "T-0047")


def test_the_last_rank_is_required_even_if_the_filter_found_the_same_ids(
    closed_run: RunEvidence,
) -> None:
    answer, calls = _scripted_read(
        closed_run,
        "Which targets with DP at least 100 have the highest GQ?",
        [
            ToolCallPart(
                "compare_targets",
                {
                    "scope": "all",
                    "operation": "only",
                    "left": {
                        "test": "passes",
                        "minimum_depth": 100,
                        "minimum_genotype_quality": "off",
                    },
                },
            )
        ],
        [
            ToolCallPart(
                "compare_targets",
                _highest_quality({"reference": 1, "group": "matches"}),
            )
        ],
        [ToolCallPart("final_result", {"references": [1]})],
        [ToolCallPart("final_result", {"references": [2]})],
    )
    assert len(calls) == 4 and "final comparison" in str(calls[3][-1])
    assert "GQ 99 · T-0026, T-0035" in answer.cards[0].lines


def test_absent_saved_comparison_does_not_create_a_population(closed_run: RunEvidence) -> None:
    answer, _ = _scripted_read(
        replace(closed_run, comparison=None),
        "Was a comparison saved? Which targets have DP below 10?",
        [ToolCallPart("read_run", {"topic": "comparison"})],
        [_below_ten()],
        [ToolCallPart("final_result", {"references": [1, 2]})],
    )
    missing, calculated = answer.cards
    assert missing.kind == "unavailable"
    assert len(calculated.groups[0].target_ids) == 17 and not calculated.parents


def test_scoped_rank_refuses_an_unrelated_row_beside_the_result(closed_run: RunEvidence) -> None:
    result, calls = _scripted_read(
        closed_run,
        "Which targets with DP below 10 have the highest GQ? Show their records.",
        [_below_ten()],
        [ToolCallPart("compare_targets", _highest_quality({"reference": 1, "group": "matches"}))],
        [
            ToolCallPart("inspect_target", {"target_id": tid})
            for tid in ("T-0001", "T-0044", "T-0047")
        ],
        [ToolCallPart("final_result", {"references": [2, 3, 4, 5]})],
        [ToolCallPart("final_result", {"references": [2, 4, 5]})],
    )
    assert len(calls) == 5
    assert result.turn.focus == ("T-0044", "T-0047")


def test_a_repeated_page_uses_the_same_guard_as_a_repeated_lookup(closed_run: RunEvidence) -> None:
    page = ToolCallPart("read_page", {"reference": 1, "group": "matches", "offset": 12})
    _, calls = _scripted_read(
        closed_run,
        "Which targets have DP below 10?",
        [_below_ten()],
        [page],
        [page],
        [ToolCallPart("final_result", {"references": [1]})],
    )
    assert "T-0047" in str(calls[2][-1])
    assert "warning" in str(calls[3][-1]) and "T-0047" not in str(calls[3][-1])


def test_a_single_example_cannot_replace_the_search_group(closed_run: RunEvidence) -> None:
    answer, calls = _scripted_read(
        closed_run,
        "Which targets have low confidence?",
        [ToolCallPart("find_targets", {"text": "status:low_confidence"})],
        [ToolCallPart("inspect_target", {"target_id": "T-0007"})],
        [ToolCallPart("final_result", {"references": [2]})],
        [ToolCallPart("final_result", {"references": [1, 2]})],
    )
    assert len(calls) == 4 and "every matching target" in str(calls[3][-1])
    matches = answer.cards[0].groups[0].target_ids
    assert len(matches) == 15 and "T-0007" in matches
    assert answer.cards[1].focus == ("T-0007",)
    assert not answer.turn.focus


def test_fields_for_a_mixed_pair_keep_the_unavailable_member(closed_run: RunEvidence) -> None:
    def query(question: str, *history: ConversationTurn) -> ExplorationAnswer:
        return asyncio.run(
            ask_evidence(
                demo.exploration_model(),
                closed_run,
                ExplorationQuestion(
                    question=question, history=history, revision=closed_run.revision
                ),
            )
        )

    pair = query("Show T-0007 and T-9999")
    assert [card.kind for card in pair.cards] == ["recorded", "unavailable"]
    assert not pair.turn.focus
    assert query("What about their GT?", pair.turn).cards == pair.cards


@pytest.mark.parametrize(
    ("invalid", "reason"),
    [
        ({"scope": "all"}, "operation"),
        ({"operation": "symmetric_difference"}, "scope"),
        ({"scope": "all", "operation": "symmetric_difference", "group": "matches"}, "group"),
    ],
)
def test_two_rules_do_not_need_a_previous_group(
    closed_run: RunEvidence, invalid: dict[str, str], reason: str
) -> None:
    rules = {
        "left": {"test": "below", "minimum_depth": 10, "minimum_genotype_quality": "off"},
        "right": {"test": "below", "minimum_depth": "off", "minimum_genotype_quality": 25},
    }
    answer, calls = _scripted_read(
        closed_run,
        "Which targets meet exactly one condition, DP below 10 or GQ below 25?",
        [ToolCallPart("compare_targets", {**rules, **invalid})],
        [
            ToolCallPart(
                "compare_targets", {**rules, "operation": "symmetric_difference", "scope": "all"}
            )
        ],
        [ToolCallPart("final_result", {"references": [1]})],
    )
    retry = str(calls[1][-1])
    assert reason in retry.lower() and ("required" in retry.lower() or "extra" in retry.lower())
    (card,) = answer.cards
    assert not card.parents
    low_depth = {r.target_id for r in closed_run.rows if r.depth is not None and r.depth < 10}
    low_quality = {
        r.target_id
        for r in closed_run.rows
        if r.genotype_quality is not None and r.genotype_quality < 25
    }
    assert low_depth & low_quality and low_quality - low_depth and low_depth - low_quality
    assert set(card.groups[0].target_ids) == low_depth ^ low_quality


def test_a_followup_must_choose_its_population_even_when_the_same_ids_match(
    closed_run: RunEvidence,
) -> None:
    low = _below_ten().args_as_dict()["left"]
    high = {"test": "passes", "minimum_depth": 6, "minimum_genotype_quality": "off"}
    both = {"left": high, "operation": "intersection", "right": low}
    old = ConversationTurn(question="Which have DP below 10?", revision=closed_run.revision)
    answer, calls = _scripted_read(
        closed_run,
        "Of those, how many had DP of at least 6?",
        [ToolCallPart("compare_targets", both)],
        [_below_ten()],
        [
            ToolCallPart(
                "compare_targets",
                {
                    "scope": {"reference": 1, "group": "matches"},
                    "left": high,
                    "operation": "only",
                },
            )
        ],
        [ToolCallPart("final_result", {"references": [2]})],
        history=(old,),
    )
    assert "scope" in str(calls[1][-1]) and "required" in str(calls[1][-1]).lower()
    (subset,) = answer.cards
    assert len(subset.parents) == 1 and len(subset.parents[0].group.target_ids) == 17
    assert [len(g.target_ids) for g in subset.groups] == [5, 0, 12]
    assert subset.groups[0].target_ids == ("T-0011", "T-0013", "T-0023", "T-0036", "T-0042")
    fresh, _ = _scripted_read(
        closed_run,
        "Across all entries, which have DP at least 6 and below 10?",
        [ToolCallPart("compare_targets", {**both, "scope": "all"})],
        [ToolCallPart("final_result", {"references": [1]})],
        history=(old,),
    )
    (full,) = fresh.cards
    assert not full.parents and full.groups[0] == subset.groups[0]
    assert [len(g.target_ids) for g in full.groups] == [5, 0, 44]


@pytest.mark.parametrize("scope", ["preview", "all", "same_request"])
def test_a_parent_population_must_be_delivered_and_preserved(
    closed_run: RunEvidence, scope: str
) -> None:
    members = [r.target_id for r in closed_run.rows if r.depth is not None and r.depth < 10]
    assert len(members) == 17
    rank = _highest_quality({"reference": 1, "group": "matches"})
    steps = [[_below_ten()]]
    if scope == "same_request":
        steps[-1].append(ToolCallPart("compare_targets", rank))
    else:
        invalid = members[:12] if scope == "preview" else "all"
        steps.append([ToolCallPart("compare_targets", _highest_quality(invalid))])
    steps.extend(
        [
            [ToolCallPart("compare_targets", rank)],
            [ToolCallPart("final_result", {"references": [2]})],
        ]
    )
    result, calls = _scripted_read(
        closed_run, "Who has highest GQ among targets with DP below 10?", *steps
    )
    (winner,) = result.cards
    assert winner.groups[0].target_ids == ("T-0044", "T-0047")
    assert "17 in scope" in " ".join(winner.lines)
    assert "scope" in str(calls[-2][-1])
    (parent,) = winner.parents
    assert (
        parent.reference == 1
        and parent.group.key == "matches"
        and parent.group.target_ids == tuple(members)
    )


def test_a_lookup_after_a_calculation_cannot_replace_its_scope(closed_run: RunEvidence) -> None:
    result, calls = _scripted_read(
        closed_run,
        "Who has highest GQ among targets with DP below 10?",
        [_below_ten()],
        [ToolCallPart("find_targets", {"text": "status:low_confidence"})],
        [ToolCallPart("compare_targets", _highest_quality({"reference": 2, "group": "matches"}))],
        [ToolCallPart("compare_targets", _highest_quality({"reference": 1, "group": "matches"}))],
        [ToolCallPart("final_result", {"references": [3]})],
    )
    assert "scope" in str(calls[3][-1])
    winner = result.cards[0]
    assert winner.groups[0].target_ids == ("T-0044", "T-0047")
    assert winner.parents[0].reference == 1


def test_a_subset_ranking_keeps_the_initial_explicit_target_ids(closed_run: RunEvidence) -> None:
    low = _below_ten().args_as_dict()
    result, _ = _scripted_read(
        closed_run,
        "Of T-0001 and T-0007, who has highest GQ among those with DP below 10?",
        [ToolCallPart("compare_targets", {**low, "scope": ["T-0001", "T-0007"]})],
        [
            ToolCallPart(
                "compare_targets",
                _highest_quality({"reference": 1, "group": "matches"}),
            )
        ],
        [ToolCallPart("final_result", {"references": [2]})],
        [ToolCallPart("final_result", {"references": [], "reason": "clarify"})],
    )
    card = result.cards[0]
    assert card.kind == "exploratory" and card.groups[0].target_ids == ("T-0007",)
    assert "T-0001, T-0007" in card.parents[0].selection


def test_a_label_cannot_join_an_exact_search_group(closed_run: RunEvidence) -> None:
    first, *rest = closed_run.rows
    renamed = first.validated_copy(update={"label": "T-0007 · status:low_confidence"})
    rows = replace(closed_run, rows=(renamed, *rest))
    assert rows.find("T-0007").groups[0].target_ids == ("T-0007",)
    assert "T-0001" not in rows.find("status:low_confidence").groups[0].target_ids
    assert rows.find("low_confidence").groups[0].target_ids == ("T-0001",)


def test_stated_location_is_searchable_by_name_but_never_a_run_locus(
    closed_run: RunEvidence,
) -> None:
    from traceome.domain.observations import InvestigationTable, ObservedTargetRow, summarize_table
    from traceome.workflows.investigation.table_query import TableQuery

    stated = ObservedTargetRow(
        target_id="T-8832",
        label="Stated target",
        claim_id="b" * 64,
        verdict="unresolvable",
        contig="chr42",
        position=101,
        stated_assembly="GRCh37",
        record_kind="none",
        status=None,
    )
    table = InvestigationTable(
        support_rule="record-v2",
        run_id="study",
        target_list_id="selected",
        reference_genome="GRCh38",
        rows=(stated,),
        vcf_uri="file.g.vcf",
        minimum_depth=10,
        minimum_genotype_quality=20,
        window_flank_bases=1,
    )
    view = replace(closed_run, rows=table.rows)
    assert view.find("Stated target").focus == view.find("T-8832").focus == ("T-8832",)
    assert "unverified" in view.target("T-8832").lines[0]
    assert not view.find("chr42:101").groups[0].target_ids
    assert not view.find("contig:chr42").groups[0].target_ids
    assert not TableQuery(contig="chr42").matches(stated)
    assert not summarize_table(table).contigs
    verified = stated.validated_copy(
        update={
            "target_id": "T-8833",
            "verdict": "verified",
            "status": "no_coverage",
            "stated_assembly": "GRCh38",
        }
    )
    other = verified.validated_copy(update={"contig": "CHR42", "target_id": "T-8834"})
    view = replace(view, rows=(stated, verified, other))
    assert view.find("CHR42:101").focus == view.find("contig:CHR42").focus == ("T-8834",)
    reply = asyncio.run(
        ask_evidence(
            demo.exploration_model(),
            view,
            ExplorationQuestion(question="Find CHR42:101", revision=view.revision),
        )
    )
    assert reply.turn.focus == ("T-8834",)
    assert view.find("chr42:101").focus == view.find("contig:chr42").focus == ("T-8833",)


def test_scoped_rank_discloses_unmeasured_fields_and_interval_scope(
    closed_run: RunEvidence,
) -> None:
    from traceome.domain.comparison import ComparisonPlan, RecordRule
    from traceome.domain.observations import ObservedTargetRow

    block = ObservedTargetRow(
        target_id="T-8888",
        label="Block",
        claim_id="b" * 64,
        verdict="verified",
        contig="chr1",
        position=42,
        record_kind="reference_block",
        status="low_confidence",
        observed_alt="<NON_REF>",
        block_end=50,
        genotype="0/0",
        depth=None,
        genotype_quality=33,
    )
    view = replace(closed_run, rows=(block, *closed_run.rows))
    plan = ComparisonPlan(
        question="Highest DP?",
        target_ids=(block.target_id,),
        left=RecordRule(test="highest_depth"),
        operation="only",
    )
    card = view.compare(plan)
    assert any("No DP recorded" in line and "T-8888" in line for line in card.lines)
    assert any("Exact site depth is unknown" in line for line in card.lines)
    assert not any(line.startswith("DP ") and "T-8888" in line for line in card.lines)
    exact = next(
        row
        for row in closed_run.rows
        if row.record_kind == "exact_record" and row.depth is not None
    )
    second = view.compare(plan.validated_copy(update={"target_ids": (exact.target_id,)}))
    assert not any(
        "reference block" in line.lower() or "No DP recorded" in line for line in second.lines
    )


def test_demo_accepts_the_same_status_as_the_published_filter(closed_run: RunEvidence) -> None:
    answer = asyncio.run(
        ask_evidence(
            demo.exploration_model(),
            closed_run,
            ExplorationQuestion(
                question="Which targets have no usable call?", revision=closed_run.revision
            ),
        )
    )
    assert answer.reads == ("find_targets",)
    assert answer.cards[0] == closed_run.find("status:no_coverage")


def test_read_next_group_page_without_losing_scope(closed_run: RunEvidence) -> None:
    result, calls = _scripted_read(
        closed_run,
        "Which targets have DP below 10?",
        [_below_ten()],
        [ToolCallPart("read_page", {"reference": 1, "group": "matches", "offset": 12})],
        [ToolCallPart("final_result", {"references": [1]})],
    )
    assert (
        "next_offset" in str(calls[1][-1])
        and "T-0047" not in str(calls[1][-1]).split("unresolved")[0]
    )
    assert "T-0047" in str(calls[-1][-1])
    assert len(result.cards[0].groups[0].target_ids) == 17


@pytest.mark.parametrize(
    "question",
    [
        "Which low confidence targets have the highest DP?",
        "Which low confidence targets have DP below 10?",
        "Which targets have DP below 10 but missing GQ?",
        "Which no coverage targets list the requested ALT?",
        "Which targets have DP below 10 but only on X?",
        "Which targets with no GQ have DP below 10?",
        "Which targets have DP below 10.5?",
        "Which targets have the highest DP among those without GQ?",
    ],
)
def test_demo_refuses_instead_of_dropping_a_qualifier(
    closed_run: RunEvidence, question: str
) -> None:
    from traceome.interfaces.demo import exploration_model

    answer = asyncio.run(
        ask_evidence(
            exploration_model(),
            closed_run,
            ExplorationQuestion(question=question, revision=closed_run.revision),
        )
    )
    assert answer.cards[0].kind == "unavailable" and not answer.reads


@pytest.mark.parametrize(
    ("usage", "unknown"),
    [
        (None, 2),
        ({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, 0),
        ({"prompt_tokens": 7}, -1),
        ({"prompt_tokens": 64001, "completion_tokens": 3, "total_tokens": 64004}, -1),
    ],
)
async def test_model_usage_is_reported_or_honestly_unavailable(
    closed_run: RunEvidence, usage: dict[str, int] | None, unknown: int
) -> None:
    from pydantic_ai import UsageLimitUnavailableWarning

    from traceome.workflows.exploration import ExplorationUnavailable

    calls = 0

    def respond(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        name, args = (
            ("read_run", {"topic": "overview"})
            if calls == 1
            else ("final_result", {"references": [1]})
        )
        tool = {
            "id": str(calls),
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return httpx2.Response(
            200,
            json={
                "id": "offline",
                "object": "chat.completion",
                "model": json.loads(request.content)["model"],
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "tool_calls": [tool]},
                    }
                ],
                **({"usage": usage} if usage is not None else {}),
            },
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        model = build_nebius_model(Settings(nebius_api_key=SecretStr("unused")), http_client=client)
        request = ExplorationQuestion(revision=closed_run.revision, question="What happened?")
        if unknown < 0:
            with pytest.raises(ExplorationUnavailable) as failure:
                await ask_evidence(model, closed_run, request)
            assert calls == 1
            recorded = failure.value.usage
            if usage and "completion_tokens" in usage:
                assert recorded and (recorded.requests, recorded.input_tokens) == (1, 64001)
            else:
                assert recorded is None
            return
        if usage is None:
            with pytest.warns(UsageLimitUnavailableWarning):
                result = await ask_evidence(model, closed_run, request)
        else:
            result = await ask_evidence(model, closed_run, request)
        assert result.requests == calls == 2 and not result.scripted
        assert (
            result.unmeasured_requests == unknown
            and result.input_tokens == result.output_tokens == 0
        )


def test_earlier_questions_require_the_same_snapshot(closed_run: RunEvidence) -> None:
    request = ExplorationQuestion(
        revision=closed_run.revision,
        question="What about its AD?",
        history=(ConversationTurn(question="Show T-0007", focus=("T-0007",), revision="0" * 64),),
    )
    with pytest.raises(ValueError, match="revision"):
        request.require_revision(closed_run.revision)


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("file", marks=pytest.mark.tail)])
def test_stop_after_failed_revisit_keeps_new_decisions_and_only_retained_rows(
    tmp_path: Path, backend: Literal["file", "sqlite"]
) -> None:
    from tests.support.fakes import Faulty

    from traceome.domain.faults import ProviderError
    from traceome.interfaces.runtime import RuntimeContext, build_runtime
    from traceome.workflows.read_models.closing import render_stopped_report_markdown

    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with closing(RunService(settings)) as service:
        labels = service.demo_command().target_hints[:6]
        gate = review(
            service,
            service.start_run(
                service.demo_command(target_hints=labels, review_checkpoint="Check selection.")
            ),
        )

    def interrupted(settings: Settings, **kwargs: Any) -> RuntimeContext:
        runtime = build_runtime(settings, **kwargs)
        refusal = {("read_vcf_header", 0): ProviderError("rejected", "vcf_unreadable")}
        return replace(runtime, biotools=lambda path: Faulty(runtime.biotools(path), refusal).port)

    with closing(RunService(settings, runtime_factory=interrupted)) as failed:
        fault = review(
            failed,
            gate,
            "amend",
            {"drop_targets": ["T-0001"], "replace_targets": {"T-0002": "chr1:555"}},
        )
        assert fault.pending_review and fault.pending_review.kind == "fault"
        assert "vcf_unreadable" in fault.pending_review.reason
        decision = fault.milestones.reviews.receipts[-1].decision_event_id
        run_id = review(failed, fault, "abort").run_id

    with closing(RunService(settings)) as fresh:
        report = fresh.get_report(run_id)
        assert report.kind == "stopped"
        partial = report.sections.evidence
        assert partial and {item.label for item in partial.unreported} == set(labels[:2])
        assert {item.decision_event_id for item in partial.unreported} == {decision}
        assert tuple(row.label for row in partial.rows) == labels[2:]
        assert partial.rows[0].target_id == "T-0003"
        assert partial.notice and "earlier" in partial.notice and "chr1:555" in partial.notice
        page = render_stopped_report_markdown(report.sections, report.run_path)
        assert decision in page and "chr1:555" in page
        card = ask(fresh, run_id, "What was excluded?").cards[0]
        assert decision in {link.event_id for link in card.sources}
        assert all(label in str(card.lines) for label in labels[:2])
        assert ask(fresh, run_id, "What does T-0002 show?").cards[0].kind == "unavailable"
        assert fresh.get_exploration(run_id).row_count == 4


@pytest.mark.parametrize(
    ("stop_at", "backend"),
    [
        ("investigation", "sqlite"),
        ("report", "sqlite"),
        pytest.param("comparison", "file", marks=pytest.mark.tail),
        ("replan", "sqlite"),
    ],
)
def test_closing_record_keeps_exact_removed_claims_and_unapproved_decisions(
    tmp_path: Path, stop_at: str, backend: Literal["file", "sqlite"]
) -> None:
    from traceome.workflows.read_models.closing import render_stopped_report_markdown

    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with closing(RunService(settings)) as service:
        labels = service.demo_command().target_hints[:6]
        gate = review(
            service,
            service.start_run(
                service.demo_command(target_hints=labels, review_checkpoint="Check selection.")
            ),
        )
        edited = review(
            service,
            gate,
            "amend",
            {"drop_targets": ["T-0001"], "replace_targets": {"T-0002": "chr1:555"}},
        )
        removal = edited.milestones.reviews.receipts[-1].decision_event_id
        exclusion = None
        if stop_at != "investigation":
            payload: dict[str, JsonValue] = {"excluded_target_ids": ["T-0002"]}
            if stop_at == "comparison":
                payload["comparison"] = {
                    "question": "Highest?",
                    "target_ids": "all",
                    "operation": "only",
                    "left": {"test": "highest_depth"},
                }
            edited = review(service, review(service, edited), "amend", payload)
            exclusion = edited.milestones.reviews.receipts[-1].decision_event_id
            if stop_at == "replan":
                edited = review(service, edited, "replan")
        run_id = review(service, edited, "abort").run_id

    with closing(RunService(settings)) as fresh:
        report = fresh.get_report(run_id)
        assert report.kind == "stopped"
        ev = report.sections.evidence
        assert ev and len(ev.rows) == 5
        assert {(u.label, u.reason, u.decision_event_id) for u in ev.unreported} == {
            (labels[0], "dropped_at_gate2", removal),
            (labels[1], "replaced_at_gate2", removal),
        }
        page = render_stopped_report_markdown(report.sections, report.run_path)
        card = ask(fresh, run_id, "What was excluded?").cards[0]
        assert removal in {link.event_id for link in card.sources}
        assert removal in page
        for u in ev.unreported:
            assert u.label in page and u.label in str(card.lines)
        if stop_at in {"investigation", "replan"}:
            assert not ev.draft_exclusions and "Excluded from this draft" not in page
            return
        assert exclusion
        (excluded,) = ev.draft_exclusions
        assert (excluded.target_id, excluded.label) == ("T-0002", labels[2])
        assert ev.rows[0].label == "chr1:555" and ev.rows[1].claim_id == excluded.claim_id
        assert excluded.decision_event_id == exclusion
        assert exclusion in {link.event_id for link in card.sources}
        assert "Excluded from this draft" in page and exclusion in page
        details = ask(fresh, run_id, "What is recorded for T-0002?").cards[0]
        assert "excluded" in str(details.lines).lower()
        assert exclusion in {link.event_id for link in details.sources}
        assert "2 removed" in str(fresh.get_exploration(run_id).initial.lines)


def test_unreadable_draft_keeps_measurements_and_refuses_to_count_exclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traceome.domain.events import ArtifactReference
    from traceome.domain.review_subjects import Gate3Subject
    from traceome.engine.cas import LocalCasArtifactStore

    settings = Settings(data_dir=tmp_path)
    with closing(RunService(settings)) as service:
        gate = review(
            service,
            review(
                service,
                service.start_run(
                    service.demo_command(
                        target_hints=service.demo_command().target_hints[:6],
                        review_checkpoint="Check.",
                    )
                ),
            ),
        )
        edited = review(service, gate, "amend", {"excluded_target_ids": ["T-0001"]})
        assert edited.pending_review
        entries = Gate3Subject.model_validate(edited.pending_review.subject).entries_artifact
        run_id = review(service, edited, "abort").run_id
    read = LocalCasArtifactStore.get_bytes

    def missing(store: LocalCasArtifactStore, ref: ArtifactReference) -> bytes:
        if ref == entries:
            raise FileNotFoundError()
        return read(store, ref)

    monkeypatch.setattr(LocalCasArtifactStore, "get_bytes", missing)
    with closing(RunService(settings)) as service:
        report = service.get_report(run_id)
        assert report.kind == "stopped"
        ev = report.sections.evidence
        assert ev and len(ev.rows) == 6 and not ev.draft_exclusions
        assert ev.notice and "unknown" in ev.notice
        card = ask(service, run_id, "What was excluded?").cards[0]
        assert ev.notice in card.lines


def test_file_gt_question_preserves_record_provenance_through_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise block interiors, an anchor, mismatch, deletion, multiallelic and split calls."""
    contig = "NC_003279.8"
    sites = (
        (105, "G", "T"),
        (303, "T", "C"),
        (611, "G", "A"),
        (900, "C", "A"),
        (1100, "G", "A"),
        (1300, "G", "T"),
        (1500, "G", "T"),
        (1700, "A", "T"),
    )
    records = (
        "100\t.\tA\t<NON_REF>\t.\t.\tEND=118\tGT:DP:GQ:MIN_DP\t0/0:10:27:9",
        "300\t.\tC\t<NON_REF>\t.\t.\tEND=307\tGT:DP:GQ:MIN_DP\t0/0:13:36:13",
        "600\t.\tA\t<NON_REF>\t.\t.\tEND=622\tGT:DP:GQ:MIN_DP\t0:21:99:10",
        "900\t.\tC\t<NON_REF>\t.\t.\tEND=905\tGT:DP:GQ:MIN_DP\t0/0:16:50:14",
        "1100\t.\tT\tA\t.\t.\t.\tGT:DP:GQ\t0/1:13:50",
        "1300\t.\tG\tT,*\t.\t.\t.\tGT:DP:GQ\t0/2:15:70",
        "1500\t.\tG\tC,T\t.\t.\t.\tGT:DP:GQ:AD\t0/2:16:60:10,.,6",
        "1700\t.\tA\tC\t.\t.\t.\tGT:DP:GQ\t0/1:18:65",
        "1700\t.\tA\tT\t.\t.\t.\tGT:DP:GQ\t0/0:17:62",
    )
    panel = replace(
        demo.default_scenario(),
        target_hints=tuple(f"I:{pos} {ref}>{alt}" for pos, ref, alt in sites),
        reference_spans={(contig, pos, 1): ref for pos, ref, _ in sites},
        group_statuses=(
            "reference_confirmed",
            "low_confidence",
            "different_allele_or_anomaly",
            "variant_present",
        ),
        gvcf_sample="index_sample",
        gvcf_records=tuple(f"{contig}\t{line}" for line in records),
    )
    monkeypatch.setattr(demo, "scenarios", lambda: {panel.name: panel})
    settings = Settings(data_dir=tmp_path)
    with closing(RunService(settings)) as service:
        state = service.start_run(service.demo_command())
        gate3 = review(service, review(service, state))
        assert gate3.pending_review and gate3.pending_review.kind == "gate3"
        proposal = review(
            service,
            gate3,
            "amend",
            {
                "comparison": {
                    "question": "Does the file GT include the requested ALT on at least two targets?",
                    "left": {"test": "calls_alt"},
                    "operation": "only",
                    "target_ids": "all",
                    "assertion": {"measure": "count", "relation": "at_least", "number": 2},
                }
            },
        )
        assert proposal.pending_review
        preview = service.get_report_entries(
            state.run_id, anchor_id=proposal.pending_review.request_event_id
        )
        saved = preview.context.comparison
        assert saved and saved.result and saved.result.verdict == "insufficient"
        assert saved.result.possible_counts == (1, 2, 3, 4, 5)
        expected = {
            "unresolved": ("T-0001", "T-0002", "T-0003", "T-0005"),
            "matches": ("T-0007",),
            "outside": ("T-0004", "T-0006", "T-0008"),
        }
        assert saved.result.groups() == expected
        run_id = review(service, proposal).run_id
    with closing(RunService(settings)) as reopened:
        report = reopened.get_report(run_id)
        assert report.kind == "published"
        page = reopened.get_report_entries(run_id, anchor_id=report.report_id)
        assert page.context.comparison == saved and page.entries == preview.entries
        assert reopened.get_exploration(run_id).file_sample == "index_sample"
        rows = report.sections.entries
        assert [
            (r.observed_ref, r.genotype, r.depth, r.genotype_quality, r.min_dp) for r in rows[:4]
        ] == [
            (None, "0/0", 10, 27, 9),
            (None, "0/0", 13, 36, 13),
            (None, "0", 21, 99, 10),
            ("C", "0/0", 16, 50, 14),
        ]
        assert rows[0].status == "low_confidence"
        assert rows[4].allele_concordance == "ref_mismatch"
        assert rows[5].allele_concordance == "spanning_deletion"
        assert rows[6].allele_depths == (10, None, 6)
        assert rows[7].allele_concordance == "competing_call"
        details = ask(reopened, run_id, "What does T-0001 show?").cards[0]
        assert "File fields · GT 0/0 · DP 10 · GQ 27" in details.lines
        assert "AD not recorded. MIN_DP 9." in details.lines
        assert f"File record {contig}:100–118 (start REF A)" in details.lines
        assert any("Exact site depth is unknown" in line for line in details.lines)
        assert any("named ALT" in line and "unknown" in line for line in details.lines)
        for query, kind in (
            ("Show the saved comparison", "recorded"),
            ("Which targets call the requested ALT?", "exploratory"),
        ):
            card = ask(reopened, run_id, query).cards[0]
            assert card.kind == kind
            assert {g.key: g.target_ids for g in card.groups} == expected
        assert reopened.get_report(run_id) == report


def test_stopped_run_exploration_surfaces_failed_execution_job_details(tmp_path: Path) -> None:
    from traceome.domain.execution import EXECUTION_JOB_OBSERVED_EVENT, ExecutionJobObservedPayload
    from traceome.domain.faults import Fault
    from traceome.workflows.milestones import RUN_STOPPED_EVENT
    from traceome.workflows.read_models.exploration import exploration_evidence_from_snapshot

    settings = Settings(data_dir=tmp_path, store_backend="sqlite")
    with closing(RunService(settings)) as service:
        state = service.start_run(service.demo_command(target_hints=("V:2129317 C>T",)))
        run_id = state.run_id
        tail = service.read_events(run_id)[-1].event_id
        store = service._runs.open(run_id, snapshot=False).store
        job_event = store.append(
            EXECUTION_JOB_OBSERVED_EVENT,
            payload=ExecutionJobObservedPayload(
                operation="prepare_reference",
                job_id="aijob-test-failed-123",
                job_name="traceome-cpu-test",
                status="failed",
                exit_code=1,
                state_code="ContainerFailed",
                detail="WorkerRequest schema mismatch",
                failure_reason="container_failed",
                worker_failure=None,
                created_at=None,
                started_at=None,
                finished_at=None,
                queue_seconds=None,
                run_seconds=1.5,
            ).model_dump(mode="json"),
            parent_ids=(tail,),
        )
        store.append(
            RUN_STOPPED_EVENT,
            payload=Fault(
                stage="execution",
                step="prepare_reference",
                fault_class="rejected",
                original_class="rejected",
                route="stop",
                detail="stopped after failed worker container",
                invariant_id=None,
            ).model_dump(mode="json"),
            parent_ids=(job_event.event_id,),
        )
        snap = service._runs.open(run_id).snapshot().journey
        evidence = exploration_evidence_from_snapshot(snap, mode="demo")
        card = evidence.read("stop")
        assert any(
            "aijob-test-failed-123" in line and "container_failed" in line for line in card.lines
        )
        assert any(link.event_id == job_event.event_id for link in card.sources)
