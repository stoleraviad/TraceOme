"""A researcher can reopen a recorded review without acting on it or seeing the future."""

import asyncio
from collections.abc import Iterator
from contextlib import aclosing, closing
from pathlib import Path
from typing import Literal

import httpx
import pytest
from pydantic import JsonValue, SecretStr
from starlette.requests import Request

from traceome.interfaces.api import create_app
from traceome.interfaces.api.models import ReportEntryParams
from traceome.interfaces.commands import SubmitReviewCommand
from traceome.interfaces.journey import JourneyView
from traceome.interfaces.service import RunService
from traceome.interfaces.web.client import ApiError, ControlPlaneClient
from traceome.interfaces.web.pages.findings import report_browser
from traceome.interfaces.web.pages.workspace import runs_browser, workspace_browser
from traceome.settings import Settings


async def test_pages_close_failed_connections_and_keep_private_transport_details_out() -> None:
    request = Request({"type": "http", "headers": [], "query_string": b""})
    run = "80c105ce-8a3a-40d3-8498-55fb48c74d74"
    closed: list[bool] = []

    def unavailable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("private host information", request=request)

    class Transport(httpx.MockTransport):
        async def aclose(self) -> None:
            closed.append(True)
            await super().aclose()

    def client() -> ControlPlaneClient:
        return ControlPlaneClient(transport=Transport(unavailable))

    responses = [
        await runs_browser(request, client),
        await workspace_browser(request, run, client),
        await report_browser(request, run, client),
    ]
    assert len(closed) == len(responses)
    for response in responses:
        assert response.status_code == 502
        assert b"private host" not in bytes(response.body)


@pytest.fixture(scope="module")
def reviewed_run(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Settings, str]]:
    settings = Settings(
        data_dir=tmp_path_factory.mktemp("replay"),
        api_token=SecretStr("local"),
        executor_backend="in_process",
    )
    service = RunService(settings)
    try:
        cmd = service.demo_command(
            target_hints=service.demo_command().target_hints[:4],
            research_question="Which items match <b>this</b> question?",
            review_checkpoint="Review all items.",
        )
        state = service.start_run(cmd)
        decisions: list[dict[str, JsonValue]] = [
            {},
            {"drop_targets": ["T-0001"]},
            {},
            {"excluded_target_ids": ["T-0002"]},
            {},
        ]
        for payload in decisions:
            assert state.pending_review
            state = service.submit_review(
                SubmitReviewCommand(
                    run_id=state.run_id,
                    request_event_id=state.pending_review.request_event_id,
                    decided_by="Reviewer",
                    action="amend" if payload else "approve",
                    payload=payload,
                    reason="A separate decision.",
                )
            )
        assert state.state == "completed"
        before = service.read_events(state.run_id)
        yield settings, state.run_id
        assert service.read_events(state.run_id) == before
    finally:
        service.close()


async def test_run_and_journey_agree_on_the_active_header(
    reviewed_run: tuple[Settings, str],
) -> None:
    settings, run = reviewed_run
    api = create_app(settings)

    class ActiveTransport(httpx.ASGITransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            response = await super().handle_async_request(request)
            response.headers["X-TraceOme-Active"] = "True"
            return response

    async with (
        api.router.lifespan_context(api),
        aclosing(
            ControlPlaneClient(transport=ActiveTransport(app=api), api_token="local")
        ) as client,
    ):
        _, active = await client.get_run(run)
        snapshot = await client.get_journey(run)
        assert active and snapshot and snapshot.active


async def test_journey_window_is_authorized_and_replays_each_gate_at_its_own_revision(
    reviewed_run: tuple[Settings, str],
) -> None:
    settings, run = reviewed_run
    api = create_app(settings)
    transport = httpx.ASGITransport(app=api)
    path = f"/runs/{run}/journey"
    async with (
        api.router.lifespan_context(api),
        httpx.AsyncClient(transport=transport, base_url="http://api") as http,
    ):
        assert (await http.get(path)).status_code == 401
        http.headers["Authorization"] = "Bearer local"
        response = await http.get(path)
        response.raise_for_status()
        assert response.headers["cache-control"] == "no-store"
        head = JourneyView.model_validate_json(response.content)
        assert head.available == head.through
        assert head.report and head.anchor == head.report.report_id
        assert head.trace is None and head.entries is None
        assert head.retained == 3 and head.removed == 1
        assert head.pending is None
        assert not head.feed.needs_you
        assert all(stage.status == "completed" for stage in head.path)
        assert (
            await http.get(path, headers={"If-None-Match": response.headers["etag"]})
        ).status_code == 304
        assert (await http.get(path, params={"through": head.available + 1})).status_code == 400
        assert (await http.get(path, params={"through": 0})).status_code == 400
        assert (await http.get(path + "?through=1&through=2")).status_code == 400
        assert (await http.get(path + "?expand=reporting&limit=2")).status_code == 422
        async with aclosing(ControlPlaneClient(transport=transport, api_token="local")) as client:
            first = await client.get_journey(run, through=1)
            assert first is not None and first.view.mode is None and first.view.plan is None
            assert first.view.reviews == () and first.view.report is None
            assert not first.active and first.view.available == head.available
            assert await client.get_journey(run, known=response.headers["etag"]) is None
            page_args = ReportEntryParams(anchor_id=head.report.report_id, limit=1)
            published = await client.get_journey(
                run, expand="reporting", report=page_args, known=response.headers["etag"]
            )
            assert published and published.view.trace is None
            assert published.view.entries == await client.get_report_entries(run, page_args)
            assert published.view.entries and len(published.view.entries.entries) == 1
            assert (
                await client.get_journey(
                    run, expand="reporting", report=page_args, known=published.tag
                )
                is None
            )
            changed = await client.get_journey(
                run,
                expand="reporting",
                report=page_args.validated_copy(update={"offset": 1}),
                known=published.tag,
            )
            assert changed and changed.view.entries and changed.view.entries.offset == 1
            pauses = [i for i in head.feed.items if i.event_type == "ReviewRequested"]
            focused = await client.get_journey(
                run, expand="current", focus=pauses[1].event_id, known=published.tag
            )
            assert focused and focused.view.trace and not focused.view.entries
            assert focused.view.trace.anchor_id == head.report.report_id
            assert len(focused.view.trace.items) == 4
            assert [p.review_kind for p in pauses] == ["gate1", "gate2", "gate2", "gate3", "gate3"]
            for index, pause in enumerate(pauses):
                record = await client.get_journey(run, through=pause.seq, expand="current")
                assert record and not record.active
                view = record.view
                assert view.through == pause.seq and view.feed.items[-1].needs_you
                assert view.state == "paused" and view.pending == view.reviews[-1]
                assert view.pending and view.pending.receipt is None
                assert len(view.reviews) == index + 1
                assert view.pending_event_id == pause.event_id
                assert view.anchor == pause.event_id
                assert view.briefs and view.briefs.event_count == pause.seq
                if pause.review_kind == "gate1":
                    assert view.outputs is None and not view.report and not view.plan
                    assert view.proposal and len(view.proposal.target_labels) == 4
                elif pause.review_kind == "gate2":
                    assert view.report is None and view.retained is None
                    trace = view.trace
                    assert trace and trace.anchor_id == pause.event_id and not view.entries
                    assert trace.event_count == pause.seq
                    assert sum(i.current_target_id is not None for i in trace.items) == 5 - index
                else:
                    assert view.report
                    params = ReportEntryParams(anchor_id=pause.event_id)
                    page = view.entries
                    assert page and page.anchor_id == pause.event_id and not view.trace
                    assert page.scope == "review" and page.total == 6 - index
                    with pytest.raises(ApiError, match="report_changed"):
                        await client.get_report_entries(run, params)
                    with pytest.raises(ApiError, match="report_changed"):
                        await client.get_journey(
                            run,
                            expand="reporting",
                            report=ReportEntryParams(anchor_id=head.report.report_id),
                            through=pause.seq,
                        )


async def test_replay_of_a_stopped_file_run_does_not_anticipate_the_stop(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, store_backend="file", executor_backend="in_process")
    service = RunService(settings)
    try:
        state = await asyncio.to_thread(service.start_run, service.demo_command(target_hints=()))
        review = state.pending_review
        assert review
        prefix = service.get_journey(state.run_id)
        await asyncio.to_thread(
            service.submit_review,
            SubmitReviewCommand(
                run_id=state.run_id,
                request_event_id=review.request_event_id,
                decided_by="Reviewer",
                action="abort",
                reason="End this example.",
            ),
        )
        final = service.get_journey(state.run_id)
        assert final.stop and final.path[0].status == "stopped"
        assert final.report is None and final.anchor is None
        at_review = service.get_journey(state.run_id, through=prefix.through)
        assert at_review == prefix.validated_copy(update={"available": final.through})
    finally:
        service.close()

    api = create_app(settings)
    async with api.router.lifespan_context(api):

        def client() -> ControlPlaneClient:
            return ControlPlaneClient(transport=httpx.ASGITransport(app=api))

        response = await workspace_browser(
            Request({"type": "http", "headers": [], "query_string": b""}), state.run_id, client
        )
        assert response.status_code == 200
        html = bytes(response.body).decode()
        assert "Run stopped · Planning" in html and "Reviewer stopped the run" in html
        assert "End this example." in html and "Review and decide" not in html
        before = await workspace_browser(
            Request(
                {"type": "http", "headers": [], "query_string": f"at={prefix.through}".encode()}
            ),
            state.run_id,
            client,
        )
        assert before.status_code == 200 and "End this example." not in bytes(before.body).decode()


@pytest.mark.parametrize(
    ("scalar", "replace_papers"),
    [
        (True, False),
        (False, True),
        pytest.param(True, True, marks=pytest.mark.tail),
    ],
)
def test_explicit_gate1_targets_survive_replay_and_paper_edits(
    tmp_path: Path, scalar: bool, replace_papers: bool
) -> None:
    settings = Settings(data_dir=tmp_path)
    with closing(RunService(settings)) as service:
        hints = service.demo_command().target_hints
        first = service.start_run(
            service.demo_command(target_hints=hints[:2], review_checkpoint="Review all items.")
        )
        assert first.pending_review and first.pending_review.kind == "gate1"
        payload: dict[str, JsonValue] = {"targets": hints[2] if scalar else [hints[2]]}
        if replace_papers:
            payload["paper_artifacts"] = []
        edited = service.submit_review(
            SubmitReviewCommand(
                run_id=first.run_id,
                request_event_id=first.pending_review.request_event_id,
                action="amend",
                payload=payload,
                decided_by="Reviewer",
            )
        )
        assert edited.pending_review and edited.pending_review.kind == "gate1"
        assert edited.pending_review.subject["target_labels"] == [hints[2]]

    with closing(RunService(settings)) as service:
        selection = service.get_journey(first.run_id)
        assert selection.request.target_hints == hints[:2]
        assert edited.pending_review
        approved = service.submit_review(
            SubmitReviewCommand(
                run_id=first.run_id,
                request_event_id=edited.pending_review.request_event_id,
                action="approve",
                decided_by="Reviewer",
            )
        )
        assert approved.pending_review and approved.pending_review.kind == "gate2"
        trace = service.get_item_trace(first.run_id)
        assert [item.card.stated.label for item in trace.items] == [hints[2]]
        assert trace.items[0].included_at_gate1


@pytest.mark.parametrize("scalar", [True, False])
def test_added_hint_survives_restart_and_publication(tmp_path: Path, scalar: bool) -> None:
    settings = Settings(data_dir=tmp_path)
    with closing(RunService(settings)) as service:
        hints = service.demo_command().target_hints
        state = service.start_run(
            service.demo_command(target_hints=hints[:2], review_checkpoint="Review all items.")
        )
        edits: list[dict[str, JsonValue]] = [
            {},
            {"target_hints": hints[2] if scalar else [hints[2]]},
        ]
        for payload in edits:
            assert state.pending_review
            state = service.submit_review(
                SubmitReviewCommand(
                    run_id=state.run_id,
                    request_event_id=state.pending_review.request_event_id,
                    decided_by="Reviewer",
                    action="amend" if payload else "approve",
                    payload=payload,
                )
            )
    with closing(RunService(settings)) as service:
        trace = service.get_item_trace(state.run_id)
        assert {i.card.stated.label for i in trace.items} == set(hints[:3])
        assert [i.card.stated.label for i in trace.items if not i.included_at_gate1] == [hints[2]]
        for kind in ("gate2", "gate3"):
            assert state.pending_review and state.pending_review.kind == kind
            state = service.submit_review(
                SubmitReviewCommand(
                    run_id=state.run_id,
                    request_event_id=state.pending_review.request_event_id,
                    decided_by="Reviewer",
                    action="approve",
                )
            )
        view = service.get_journey(state.run_id)
        assert view.state == "completed" and view.retained == 3
        assert view.request.target_hints == hints[:2]


async def test_active_only_trace_refuses_an_ignored_cutoff(
    reviewed_run: tuple[Settings, str],
) -> None:
    settings, run = reviewed_run
    api = create_app(settings)
    async with (
        api.router.lifespan_context(api),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://api",
            headers={"Authorization": "Bearer local"},
        ) as http,
    ):
        for route in ("trace", "trace/questions"):
            path = f"/runs/{run}/{route}"
            assert (await http.get(path)).status_code == 200
            assert (await http.get(path, params={"through": 1})).status_code == 422
            assert (
                await http.get(path + "?claim_id=" + "0" * 64 + "&claim_id=" + "1" * 64)
            ).status_code == 400


async def test_investigation_navigation_carries_the_review_and_replays_the_question(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path, executor_backend="in_process")
    with closing(RunService(settings)) as service:
        initial = await asyncio.to_thread(service.start_run, service.demo_command())
        assert initial.pending_review
        pending = await asyncio.to_thread(
            service.submit_review,
            SubmitReviewCommand(
                run_id=initial.run_id,
                request_event_id=initial.pending_review.request_event_id,
                decided_by="Researcher",
                action="approve",
            ),
        )
        assert pending.pending_review and pending.pending_review.kind == "gate2"
        anchor = pending.pending_review.request_event_id
        before = service.get_journey(initial.run_id)
        api = create_app(settings)
        async with api.router.lifespan_context(api):

            async def page(query: str = ""):
                return await workspace_browser(
                    Request({"type": "http", "headers": [], "query_string": query.encode()}),
                    initial.run_id,
                    lambda: ControlPlaneClient(transport=httpx.ASGITransport(app=api)),
                )

            shown = bytes((await page()).body).decode()
            assert 'name="anchor" value="' + anchor + '"' in shown
            assert 'name="stage" value="investigation"' in shown
            next_page = shown.split('rel="next" href="')[1].split('"')[0]
            assert "anchor=" + anchor in next_page and "stage=investigation" in next_page
            assert "Original request" in shown
            prompt = "Why include this item?"
            amended = await asyncio.to_thread(
                service.submit_review,
                SubmitReviewCommand(
                    run_id=initial.run_id,
                    request_event_id=anchor,
                    decided_by="Researcher",
                    action="amend",
                    payload={"reconsider": {"T-0002": prompt}, "drop_targets": ["T-0001"]},
                ),
            )
            assert amended.pending_review
            expired = await page(f"stage=investigation&anchor={anchor}&start=12")
            assert expired.status_code == 409
            assert f'href="/workspace/{initial.run_id}"' in bytes(expired.body).decode()
            assert prompt not in bytes((await page(f"at={before.through}")).body).decode()
            revised = service.get_journey(initial.run_id)
            history = bytes(
                (await page(f"at={revised.through}&stage=investigation&tab=approved")).body
            ).decode()
            assert "Approved at Gate 1" in history
            assert (
                prompt in history
                and "The selected evidence leaves this question unresolved." in history
            )
            assert service.get_journey(initial.run_id) == revised


@pytest.mark.parametrize("backend", ["sqlite", "file"])
@pytest.mark.parametrize("corruption", ["missing", "different"])
async def test_journey_revalidation_refuses_unreadable_evidence(
    tmp_path: Path, backend: Literal["file", "sqlite"], corruption: str
) -> None:
    from traceome.domain.review_subjects import Gate3Subject

    settings = Settings(data_dir=tmp_path, store_backend=backend, executor_backend="in_process")
    with closing(RunService(settings)) as service:
        state = await asyncio.to_thread(
            service.start_run,
            service.demo_command(
                target_hints=service.demo_command().target_hints[:3], review_checkpoint="Check."
            ),
        )
        run = state.run_id
        for kind in ("gate1", "gate2"):
            assert state.pending_review and state.pending_review.kind == kind
            state = await asyncio.to_thread(
                service.submit_review,
                SubmitReviewCommand(
                    run_id=run,
                    request_event_id=state.pending_review.request_event_id,
                    action="approve",
                ),
            )
        assert state.pending_review and state.pending_review.kind == "gate3"
        subject = Gate3Subject.model_validate(state.pending_review.subject)
        ref = (
            subject.entries_artifact
            if corruption == "missing"
            else next(
                e.artifact_references[0]
                for e in service.read_events(run)
                if e.event_type == "GvcfObservationTableBuilt"
            )
        )
    api = create_app(settings)
    async with (
        api.router.lifespan_context(api),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://api") as http,
    ):
        path = f"/runs/{run}/journey?expand=reporting"
        first = await http.get(path)
        first.raise_for_status()
        assert first.json()["entries"]
        headers = {"If-None-Match": first.headers["etag"]}
        assert (await http.get(path, headers=headers)).status_code == 304
        (file,) = tmp_path.rglob(ref.artifact_id.split(":")[-1])
        if corruption == "missing":
            file.unlink()
        else:
            file.write_bytes(b"x" * file.stat().st_size)
        repeat = await http.get(path, headers=headers)
        plain = await http.get(path)
        assert (plain.status_code, plain.json()["error"]) == (
            (500, "run_unreadable") if corruption == "missing" else (409, "report_incomplete")
        )
        assert repeat.status_code == plain.status_code and repeat.json() == plain.json()
        query = b"stage=reporting" if corruption == "missing" else b""
        current = await workspace_browser(
            Request({"type": "http", "headers": [], "query_string": query}),
            run,
            lambda: ControlPlaneClient(transport=httpx.ASGITransport(app=api)),
        )
        assert current.status_code == plain.status_code
        html = bytes(current.body).decode()
        assert 'href="/">Back to runs' in html and f'href="/workspace/{run}"' not in html


async def test_private_search_reaches_both_readers_without_entering_links_or_api_urls(
    reviewed_run: tuple[Settings, str],
) -> None:
    import re
    from urllib.parse import urlencode

    settings, run = reviewed_run
    api = create_app(settings)
    marker = "local-marker-987"
    sent: list[httpx.Request] = []

    class Inspect(httpx.ASGITransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return await super().handle_async_request(request)

    def reader() -> ControlPlaneClient:
        return ControlPlaneClient(transport=Inspect(app=api), api_token="local")

    def request(path: str, fields: dict[str, str]) -> Request:
        async def receive() -> dict[str, object]:
            return {"type": "http.request", "body": urlencode(fields).encode(), "more_body": False}

        return Request(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "headers": [(b"content-type", b"application/x-www-form-urlencoded")],
                "query_string": b"",
            },
            receive,
        )

    async with api.router.lifespan_context(api), aclosing(reader()) as client:
        report = await client.get_report(run)
        assert report.kind == "published"
        fields = {
            "anchor_id": report.report_id,
            "basis_digest": report.basis_digest,
            "search": marker,
        }
        for embedded in (False, True):
            if embedded:
                page = await workspace_browser(
                    request(f"/workspace/{run}", {"stage": "reporting", **fields, "q": marker}),
                    run,
                    reader,
                )
            else:
                page = await report_browser(request(f"/reports/{run}", fields), run, reader)
            assert page.status_code == 200
            html = bytes(page.body).decode()
            assert marker in html and "No findings match" in html
            assert not any(
                marker in value
                for value in re.findall(
                    r'(?:href|action|data-copy|hx-(?:get|post|push-url))="([^"]+)"', html
                )
            )
            assert 'method="post"' in html
            assert sent[-1].method == "POST" and marker.encode() in sent[-1].content
        assert not any(marker in str(req.url) for req in sent)
