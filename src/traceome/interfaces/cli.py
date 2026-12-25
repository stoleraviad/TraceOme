"""Run TraceOme commands against the local service."""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any, TextIO

from pydantic import BaseModel, ValidationError

from traceome import __version__
from traceome.domain.faults import ProviderError
from traceome.domain.ports import JobObservation
from traceome.domain.publication import AXIS_LABELS, FINDING_AXES, finding_label
from traceome.domain.review_subjects import Gate1Subject
from traceome.interfaces.api.models import ReportEntryParams
from traceome.interfaces.cli_render import (
    _render_comparison,
    render_briefs,
    render_feed,
    render_questions,
    render_report_extras,
    render_review,
    render_status,
    render_trace,
)
from traceome.interfaces.cli_render import (
    gate1_shortcuts as _gate1_shortcuts,
)
from traceome.interfaces.commands import (
    FollowUpCommand,
    FollowUpOptions,
    PendingReviewView,
    RunStatusView,
    StartRunCommand,
    StoppedReportView,
    SubmitReviewCommand,
)
from traceome.interfaces.gate_options import (
    GPU_CAPACITY_LABELS,
    GateOptionRefused,
    Stage2Choice,
    gate1_option_amendment,
    other_gpu_capacity,
)
from traceome.interfaces.reaper import DEFAULT_MAX_JOB_AGE_HOURS, DEFAULT_MAX_STAGED_AGE_DAYS
from traceome.interfaces.runtime import run_tracing
from traceome.interfaces.service import RunService, RunServiceError
from traceome.observability import traced_span
from traceome.settings import Settings
from traceome.workflows.amendments import Gate1Amendment
from traceome.workflows.evidence import record_details
from traceome.workflows.read_models.closing import (
    render_run_path_markdown,
    render_stopped_report_markdown,
)

EXIT_OK = 0
EXIT_REFUSED = 2
EXIT_STOPPED = 3
"""The run ended (abort or a hard stop): its view says where and why."""


class _CliError(ValueError):
    """A local command error that never crosses the service API."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"{code}: {detail}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="traceome",
        description="TraceOme: traceable, human-supervised bioinformatics platform.",
    )
    parser.add_argument("--version", action="version", version=f"traceome {__version__}")
    groups = parser.add_subparsers(dest="command")

    groups.add_parser("config", help="Print the secret-free run options as JSON.")

    run = groups.add_parser("run", help="Start, resume and inspect runs.")
    run_cmds = run.add_subparsers(dest="run_command", required=True)

    start = run_cmds.add_parser("start", help="Start a run (flags or --input-json).")
    start.add_argument("--input-json", metavar="FILE", help="StartRunCommand JSON file, or -")
    start.add_argument("--sample", help="Sample ID.")
    question = start.add_mutually_exclusive_group()
    question.add_argument("--question", help="The research question.")
    question.add_argument("--question-file", metavar="FILE", help="Read the question from FILE.")
    start.add_argument("--fastq", action="append", help="Local path or s3:// URI (repeatable).")
    start.add_argument("--paper", action="append", help="Local paper file (repeatable).")
    start.add_argument(
        "--review-checkpoint",
        metavar="QUESTION",
        help="Always stop after investigation to review this question before reporting.",
    )
    start.add_argument("--target", action="append", help="Target hint (repeatable).")
    start.add_argument("--bucket", help="Bucket for staging and outputs.")
    start.add_argument(
        "--reuse",
        action="store_true",
        help="Look for matching references and completed results at Gate 1.",
    )
    start.add_argument(
        "--reuse-bucket",
        help="Trusted source for --reuse (live default from TRACEOME_DEFAULT_REUSE_BUCKET, demo uses the destination).",
    )
    start.add_argument(
        "--bucket-mode", choices=("same_as_fastq", "configured_bucket"), default=None
    )
    start.add_argument("--mode", choices=("live", "demo"), default=None)
    start.add_argument("--scenario", help="Recorded demo scenario to replay (demo mode only).")
    start.add_argument("--by", help="Who requests the run (default: TRACEOME_REQUESTED_BY).")
    start.add_argument(
        "--s3-access-key-secret-selector",
        help="Optional per-run Nebius SecretStash selector for worker S3 access key ID (live only).",
    )
    start.add_argument(
        "--s3-secret-key-secret-selector",
        help="Optional per-run Nebius SecretStash selector for worker S3 secret key (live only).",
    )
    _add_interactive(start)
    _add_json(start)

    resume = run_cmds.add_parser("resume", help="Advance a run to its next pause.")
    resume.add_argument("run_id")
    _add_interactive(resume)
    _add_json(resume)

    status = run_cmds.add_parser("status", help="Show a run without advancing it.")
    status.add_argument("run_id")
    _add_json(status)

    feed = run_cmds.add_parser("feed", help="Show what happened along the way.")
    feed.add_argument("run_id")
    feed.add_argument("--all", action="store_true", help="Include bookkeeping (quiet) items.")
    _add_json(feed)
    parent = run_cmds.add_parser("parent", help="Verify and compare a follow-up with its source.")
    parent.add_argument("run_id")
    _add_json(parent)
    choices = run_cmds.add_parser("starting-points", help="Show selections from a published run.")
    choices.add_argument("run_id")
    _add_json(choices)
    follow = run_cmds.add_parser("follow-up", help="Start a new linked run with fresh reviews.")
    follow.add_argument("run_id")
    follow.add_argument(
        "--from",
        dest="source",
        required=True,
        help="intake, publication or a source event ID from starting-points",
    )
    follow.add_argument("--through", help="Require the exact parent head event ID.")
    follow.add_argument("--question", required=True)
    follow.add_argument("--review-checkpoint")
    follow.add_argument("--by")
    selection = follow.add_mutually_exclusive_group()
    selection.add_argument("--target", action="append", help="Replace the selection (repeatable).")
    selection.add_argument("--no-targets", action="store_true", help="Start without named items.")
    follow.add_argument("--paper", action="append", help="New local paper (repeatable).")
    follow.add_argument("--include-original-papers", action="store_true")
    follow.add_argument(
        "--reuse",
        action="store_true",
        help="Ask the existing reuse policy to check for matching work.",
    )
    follow.add_argument("--reuse-bucket", help="Trusted source for --reuse on this linked run.")
    _add_json(follow)
    _add_interactive(follow)
    briefs = run_cmds.add_parser("briefs", help="Inspect each agent's recorded working context.")
    briefs.add_argument("run_id")
    _add_json(briefs)
    entries = run_cmds.add_parser(
        "entries", help="Search the complete report in its recorded order."
    )
    entries.add_argument("run_id")
    entries.add_argument(
        "--anchor-id", required=True, help="Gate 3 request event or published report ID."
    )
    entries.add_argument(
        "--search",
        default="",
        help="Match a target, source text, earlier target, file genotype, outcome or verdict.",
    )
    entries.add_argument("--offset", type=int, default=0)
    entries.add_argument("--limit", type=int, default=25)
    entries.add_argument("--group-by", choices=FINDING_AXES, default="outcome")
    entries.add_argument("--claim-id", help="Focus on one exact claim in this edition.")
    entries.add_argument("--basis-digest", help="Require this exact frozen report basis.")
    for axis in FINDING_AXES:
        entries.add_argument(f"--{axis}", help=f"Select one {AXIS_LABELS[axis].lower()} code.")
    output = entries.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="Print the view as JSON.")
    output.add_argument(
        "--web-path",
        action="store_true",
        help="Link to the pinned edition, claim and filters. Search text and its page offset stay private.",
    )
    trace = run_cmds.add_parser("trace", help="Trace items back through investigation decisions.")
    trace.add_argument("run_id")
    trace.add_argument("--anchor-id", help="Require this exact review event or published report.")
    trace.add_argument(
        "--claim-id", help="Limit to one stable claim while keeping decision history."
    )
    trace.add_argument(
        "--questions",
        action="store_true",
        help="Show only item questions and their decision history.",
    )
    _add_json(trace)

    review = groups.add_parser("review", help="Answer the run's pending review.")
    review.add_argument("run_id")
    review.add_argument("--action", help="approve, amend, replan, continue, retry, abort, …")
    payload = review.add_mutually_exclusive_group()
    payload.add_argument("--payload-json", metavar="JSON", help="Amendment object (with amend).")
    payload.add_argument("--payload-file", metavar="FILE", help="Amendment JSON file.")
    review.add_argument(
        "--gpu-capacity",
        choices=tuple(GPU_CAPACITY_LABELS),
        help="Gate 1 option: Spot (preemptible) or on-demand GPU (implies --action amend).",
    )
    review.add_argument(
        "--reuse-stage2",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gate 1 option: reuse the offered earlier run, or run in full (implies amend).",
    )
    review.add_argument("--reason", help="Your words: an answer to the agent, or a note.")
    review.add_argument("--by", help="Who decides (default: TRACEOME_REQUESTED_BY).")
    review.add_argument(
        "--request",
        metavar="EVENT_ID",
        help="Review event ID shown by run status. Required for scripted decisions.",
    )
    review.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Advance after recording the decision (default: yes).",
    )
    _add_interactive(review)
    _add_json(review)

    report = groups.add_parser(
        "report", help="Show the published report, or a stopped run's closing report."
    )
    report.add_argument("run_id")
    report.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
        help=(
            "text/markdown: the stored report page (or a stopped run's closing report) plus "
            "actuals; json: the ReportView."
        ),
    )

    serve = groups.add_parser("serve", help="Run the FastAPI HTTP + SSE control plane.")
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1; non-loopback requires TRACEOME_API_TOKEN).",
    )
    serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    serve.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Allow binding to a non-loopback host without TRACEOME_API_TOKEN (private bridge only).",
    )

    demo_group = groups.add_parser("demo", help="Manage the recorded demo scenarios.")
    demo_cmds = demo_group.add_subparsers(dest="demo_command", required=True)
    record = demo_cmds.add_parser(
        "record", help="Write a demo scenario from a finished live run's folder."
    )
    record.add_argument("run_dir", metavar="RUN_DIR", type=Path, help="The live run's folder.")
    record.add_argument("--name", required=True, help="Scenario name (the JSON file's stem).")
    record.add_argument("--source", help="Where it was recorded from (shown in the picker).")
    record.add_argument(
        "--gvcf",
        metavar="PATH_OR_S3_URI",
        help="Read the records around each target from the run's gVCF instead of its "
        "observation table (needed when the table truncated a target's records).",
    )
    record.add_argument(
        "--flank-bases",
        type=int,
        default=None,
        help="With --gvcf: bases read on each side of a target (default: the table's window).",
    )
    record.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Folder to write <name>.json to (default: the shipped demo_data folder).",
    )

    reap = groups.add_parser(
        "reap",
        help="Inspect expired staged inputs and active jobs above an age cutoff (dry-run by default).",
    )
    reap.add_argument(
        "--bucket",
        help="S3 bucket to scan under staged-inputs/ (default: TRACEOME_S3_BUCKET; omit to reap jobs only).",
    )
    reap.add_argument(
        "--max-staged-age-days",
        type=int,
        default=DEFAULT_MAX_STAGED_AGE_DAYS,
        help=("Age threshold in days for staged-inputs/ objects (default: %(default)s)."),
    )
    reap.add_argument(
        "--max-job-age-hours",
        type=int,
        default=DEFAULT_MAX_JOB_AGE_HOURS,
        help="Age threshold in hours for active queued/running traceome-spec jobs (default: %(default)s).",
    )
    reap.add_argument(
        "--apply",
        action="store_true",
        help="Delete expired staged inputs and cancel only selected jobs (default: dry-run).",
    )
    reap.add_argument(
        "--cancel-job",
        action="append",
        default=[],
        metavar="JOB_ID",
        help="Select an active TraceOme job above the age cutoff for cancellation. Repeat for each job. Requires --apply.",
    )
    _add_json(reap)

    web = groups.add_parser("web", help="Run the NiceGUI Web UI over the FastAPI control plane.")
    target = web.add_mutually_exclusive_group()
    target.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
        help="Control plane base URL (default: http://127.0.0.1:8000).",
    )
    target.add_argument(
        "--demo",
        action="store_true",
        help="One command, no keys: also run the control plane in this process and open the "
        "browser at the launcher (replay a recorded run from its picker).",
    )
    target.add_argument(
        "--embedded-api",
        action="store_true",
        help="Run the control plane on 127.0.0.1 in this process without auto-opening a browser "
        "(ideal for single-container Nebius Devlab).",
    )
    web.add_argument(
        "--trusted-ingress",
        metavar="CIDR",
        help="Allow browser connections only from this authenticated proxy IP or network. Use private-bridge only on an isolated container network.",
    )
    web.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    web.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    return parser


def _add_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="Print the view as JSON.")


def _add_interactive(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--interactive", action="store_true", help="Prompt for each review until the run settles."
    )


def _dump(model: BaseModel, out: TextIO) -> None:
    out.write(model.model_dump_json(indent=2) + "\n")


def _gate1_shortcut(pending: PendingReviewView, word: str) -> Gate1Amendment:
    subject = Gate1Subject.model_validate(pending.subject)
    if word in subject.index_routes:
        return gate1_option_amendment(subject, index_route=word)
    if word == "gpu":
        capacity = other_gpu_capacity(subject.parameters.gpu_capacity)
        return gate1_option_amendment(subject, gpu_capacity=capacity)
    stage2: Stage2Choice = "reuse" if word == "reuse" else "full"
    return gate1_option_amendment(subject, stage2=stage2)


def _follow_up_command(args: argparse.Namespace, options: FollowUpOptions) -> FollowUpCommand:
    choice = next(
        (
            c
            for c in options.choices
            if c.source.source_event_id == args.source
            or (args.source in {"intake", "publication"} and c.kind == args.source)
        ),
        None,
    )
    if choice is None or args.through and args.through != options.through.source_event_id:
        raise RunServiceError("follow_up_stale", "Choose a current event from run starting-points.")
    hints = () if args.no_targets else (tuple(args.target) if args.target else None)
    return FollowUpCommand(
        source=choice.source,
        through=options.through,
        research_question=args.question,
        review_checkpoint=args.review_checkpoint,
        requested_by=args.by,
        target_hints=hints,
        paper_paths=tuple(args.paper or ()),
        include_original_papers=args.include_original_papers,
        reuse=args.reuse,
        reuse_bucket=args.reuse_bucket,
    )


def _read_json_source(source: str) -> str:
    return sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")


def _start_command(args: argparse.Namespace, service: RunService) -> StartRunCommand:
    if args.input_json:
        flags = (
            args.sample,
            args.question,
            args.question_file,
            args.review_checkpoint,
            args.fastq,
            args.paper,
            args.target,
            args.bucket,
            args.reuse_bucket,
            args.scenario,
            args.mode,
            args.bucket_mode,
            args.by,
            args.s3_access_key_secret_selector,
            args.s3_secret_key_secret_selector,
        )
        if args.reuse or any(flag is not None for flag in flags):
            raise _CliError("input_conflict", "--input-json replaces the other start flags")
        return StartRunCommand.model_validate_json(_read_json_source(args.input_json))
    mode = args.mode or "live"
    question = (
        Path(args.question_file).read_text(encoding="utf-8").strip()
        if args.question_file
        else args.question
    )
    fields: dict[str, Any] = {
        "review_checkpoint": args.review_checkpoint,
        "s3_access_key_id_secret_selector": args.s3_access_key_secret_selector,
        "s3_secret_access_key_secret_selector": args.s3_secret_key_secret_selector,
        "paper_paths": args.paper or [],
        "bucket": args.bucket,
        "reuse": args.reuse,
        "reuse_bucket": args.reuse_bucket,
        "bucket_mode": args.bucket_mode or "configured_bucket",
        "requested_by": args.by,
    }
    if mode == "demo":
        return service.demo_command(
            scenario=args.scenario,
            sample_id=args.sample,
            research_question=question,
            fastq_inputs=args.fastq or (),
            target_hints=args.target,
            **fields,
        )
    fields |= {
        "sample_id": args.sample,
        "research_question": question,
        "fastq_inputs": args.fastq or [],
        "target_hints": args.target or [],
        "mode": mode,
        "scenario": args.scenario,
    }
    return StartRunCommand.model_validate(fields)


def _review_command(args: argparse.Namespace, service: RunService) -> SubmitReviewCommand:
    request = args.request
    if not request:
        raise _CliError(
            "review_request_missing",
            f"Inspect traceome run status {args.run_id} and supply --request EVENT_ID or use --interactive.",
        )
    payload: Any = {}
    if args.payload_json:
        payload = json.loads(args.payload_json)
    elif args.payload_file:
        payload = json.loads(_read_json_source(args.payload_file))
    if _has_gate1_options(args):
        pending = service.get_status(args.run_id).pending_review
        if pending is None:
            raise _CliError("review_none_pending", f"run {args.run_id} awaits no review")
        payload = _gate1_options(args, pending, request).as_payload()
    fields = {
        "run_id": args.run_id,
        "request_event_id": request,
        "action": args.action,
        "payload": payload,
        "reason": args.reason,
        "decided_by": args.by,
    }
    return SubmitReviewCommand.model_validate(fields)


def _has_gate1_options(args: argparse.Namespace) -> bool:
    return args.gpu_capacity is not None or args.reuse_stage2 is not None


def _gate1_options(
    args: argparse.Namespace, pending: PendingReviewView, request: str
) -> Gate1Amendment:
    """Apply the capacity and reuse options to the Gate 1 amendment."""
    if args.payload_json or args.payload_file:
        raise _CliError(
            "review_option_conflict", "Gate 1 option flags replace --payload-json/--payload-file"
        )
    if args.action != "amend":
        raise _CliError(
            "review_option_conflict", f"Gate 1 option flags submit amend, not {args.action}"
        )
    if pending.kind != "gate1" or pending.request_event_id != request:
        raise _CliError("review_option_refused", "Gate 1 option flags need a pending Gate 1")
    stage2: Stage2Choice | None = (
        None if args.reuse_stage2 is None else ("reuse" if args.reuse_stage2 else "full")
    )
    try:
        return gate1_option_amendment(
            Gate1Subject.model_validate(pending.subject),
            gpu_capacity=args.gpu_capacity,
            stage2=stage2,
        )
    except GateOptionRefused as exc:
        raise _CliError("review_option_refused", str(exc)) from exc


def _interactive(
    service: RunService,
    view: RunStatusView,
    *,
    out: TextIO,
    prompt: Callable[[str], str],
    decided_by: str | None = None,
) -> RunStatusView:
    """Ask for each pending review until the run settles or the researcher stops answering."""
    while view.pending_review is not None:
        pending = view.pending_review
        render_review(pending, out)
        choices = "/".join((*pending.legal_actions, *_gate1_shortcuts(pending)))
        try:
            action = prompt(f"Action [{choices}] (blank stops): ").strip()
            if not action:
                break
            reason = prompt("Your words (optional): ").strip() or None
            raw = prompt("Amendments JSON: ").strip() if action == "amend" else ""
        except EOFError:
            break
        try:
            payload: Any = json.loads(raw) if raw else {}
            if action in _gate1_shortcuts(pending):
                payload, action = _gate1_shortcut(pending, action).as_payload(), "amend"
            cmd = SubmitReviewCommand.model_validate(
                {
                    "run_id": view.run_id,
                    "request_event_id": pending.request_event_id,
                    "action": action,
                    "payload": payload,
                    "reason": reason,
                    "decided_by": decided_by,
                }
            )
            view = service.submit_review(cmd)
        except (RunServiceError, ValidationError, json.JSONDecodeError, GateOptionRefused) as exc:
            out.write(f"refused: {exc}\n")
            continue
        render_status(view, out)
    return view


def _emit_status(
    view: RunStatusView, args: argparse.Namespace, service: RunService, out: TextIO
) -> int:
    """Print the view; with ``--interactive`` first ask each review. Under ``--json`` the whole
    conversation (prompts included) goes to stderr, so stdout carries the one JSON view only."""
    if getattr(args, "interactive", False):
        chat = sys.stderr if args.json else out

        def ask(text: str) -> str:
            chat.write(text)
            chat.flush()
            return input()

        render_status(view, chat)
        view = _interactive(
            service, view, out=chat, prompt=ask, decided_by=getattr(args, "by", None)
        )
        if args.json:
            _dump(view, out)
    elif args.json:
        _dump(view, out)
    else:
        render_status(view, out)
    return EXIT_STOPPED if view.state == "stopped" else EXIT_OK


def _heartbeat_line(obs: JobObservation) -> None:
    sys.stderr.write(f"heartbeat: {obs.name} ({obs.job_id}) {obs.status}\n")


def _record_demo(args: argparse.Namespace, settings: Settings, out: TextIO) -> int:
    from traceome.interfaces import demo
    from traceome.interfaces.commands import SCENARIO_NAME_RE
    from traceome.interfaces.demo_record import (
        ScenarioRecordError,
        gvcf_reader,
        record_scenario,
        write_scenario,
    )

    if not SCENARIO_NAME_RE.fullmatch(args.name):
        raise _CliError("scenario_name_invalid", f"{args.name!r} is not a scenario name")
    if args.flank_bases is not None and args.flank_bases < 0:
        raise _CliError("flank_bases_invalid", "--flank-bases must be >= 0")
    folder = args.out or demo.data_dir()
    try:
        scenario = record_scenario(
            args.run_dir,
            source=args.source,
            gvcf=gvcf_reader(args.gvcf, settings) if args.gvcf else None,
            flank_bases=args.flank_bases,
            db_path=settings.resolved_db_path(),
        )
    except ScenarioRecordError as exc:
        raise _CliError("scenario_record_refused", str(exc)) from exc
    path = write_scenario(scenario, folder / f"{args.name}.json")
    out.write(f"wrote demo scenario {args.name}: {path}\n")
    return EXIT_OK


def _reap_cloud(args: argparse.Namespace, settings: Settings, out: TextIO) -> int:
    from traceome.interfaces.reaper import execute_reap, live_reap_ports

    bucket = args.bucket or settings.s3_bucket
    storage, compute = live_reap_ports(settings)
    try:
        report = execute_reap(
            bucket=bucket,
            storage=storage if bucket else None,
            compute=compute,
            apply=bool(args.apply),
            max_staged_age_days=args.max_staged_age_days,
            max_job_age_hours=args.max_job_age_hours,
            cancel_job_ids=args.cancel_job,
        )
    except (ProviderError, ValueError) as exc:
        raise _CliError("reap_failed", str(exc)) from exc
    if args.json:
        _dump(report, out)
    else:
        mode_tag = "APPLIED" if report.applied else "DRY-RUN"
        out.write(
            f"Reap [{mode_tag}]: {len(report.plan.stale_objects)} stale staged-inputs/ object(s), "
            f"{len(report.plan.stale_jobs)} active TraceOme job(s) above cutoff\n"
        )
        for obj in report.plan.stale_objects:
            out.write(f"  object: s3://{obj.bucket}/{obj.key} ({obj.byte_count} bytes)\n")
        for job in report.plan.stale_jobs:
            action = "cancelled" if job.job_id in report.cancelled_job_ids else "candidate"
            out.write(f"  {action} {job.job_id} ({job.name}, {job.status})\n")
    return EXIT_OK


def _run(args: argparse.Namespace, settings: Settings, out: TextIO) -> int:
    if args.command == "serve":
        import uvicorn

        from traceome.interfaces.api import create_app
        from traceome.interfaces.listener import is_loopback_host

        if (
            not is_loopback_host(args.host)
            and settings.api_token is None
            and not args.allow_unauthenticated
        ):
            raise _CliError(
                "auth_required",
                "refusing to bind to non-loopback host without TRACEOME_API_TOKEN "
                "(pass --allow-unauthenticated only on a private network)",
            )
        uvicorn.run(create_app(settings), host=args.host, port=args.port, access_log=False)
        return EXIT_OK
    if args.command == "web":
        from traceome.interfaces.listener import WebIngress

        try:
            WebIngress.for_bind(args.host, args.trusted_ingress)
        except ValueError as exc:
            raise _CliError("auth_required", str(exc)) from exc
        from traceome.interfaces.web.app import run_web

        api_token = settings.api_token.get_secret_value() if settings.api_token else None
        if not args.demo and not args.embedded_api:
            run_web(
                api_url=args.api_url,
                api_token=api_token,
                host=args.host,
                port=args.port,
                trusted_ingress=args.trusted_ingress,
            )
            return EXIT_OK
        from traceome.interfaces.api import background_server, create_app

        with background_server(create_app(settings)) as api_url:
            label = "TraceOme demo" if args.demo else "TraceOme"
            out.write(
                f"{label}: control plane {api_url}, workspace http://{args.host}:{args.port}\n"
            )
            out.flush()
            run_web(
                api_url=api_url,
                api_token=api_token,
                host=args.host,
                port=args.port,
                show=bool(args.demo),
                trusted_ingress=args.trusted_ingress,
            )
        return EXIT_OK
    if args.command == "demo":
        return _record_demo(args, settings, out)
    if args.command == "reap":
        return _reap_cloud(args, settings, out)
    with closing(RunService(settings, on_heartbeat=_heartbeat_line)) as service:
        return _run_command(args, service, out)


def _run_command(args: argparse.Namespace, service: RunService, out: TextIO) -> int:
    if args.command == "config":
        _dump(service.list_options(), out)
        return EXIT_OK
    if args.command == "report":
        view = service.get_report(args.run_id)
        if args.format == "json":
            _dump(view, out)
            return EXIT_OK
        if isinstance(view, StoppedReportView):
            out.write(render_stopped_report_markdown(view.sections, view.run_path))
            render_report_extras(view, out)
            return EXIT_OK
        if view.markdown_artifact is None:
            raise _CliError("report_page_missing", f"run {args.run_id} stored no report page")
        out.write("## Run path\n\n" + render_run_path_markdown(view.run_path) + "\n")
        out.write(service.read_artifact(args.run_id, view.markdown_artifact).decode("utf-8"))
        render_report_extras(view, out)
        return EXIT_OK
    if args.command == "review":
        if not args.action and _has_gate1_options(args):
            args.action = "amend"
        if not args.action and not args.interactive:
            raise _CliError("review_action_missing", "give --action or --interactive")
        if args.action:
            view = service.submit_review(_review_command(args, service), resume=args.resume)
        else:
            view = service.get_status(args.run_id)
            if args.request and (
                not view.pending_review or view.pending_review.request_event_id != args.request
            ):
                raise _CliError("review_changed", "Inspect the new review before responding.")
        return _emit_status(view, args, service, out)
    sub = args.run_command
    if sub == "parent":
        comparison = service.get_parent_comparison(args.run_id)
        if args.json:
            _dump(comparison, out)
        else:
            origin = comparison.origin
            out.write(
                f"Parent {origin.parent_run_id} · {origin.kind} · through event {origin.through_count}\n"
            )
            out.write(
                f"  Original · {comparison.parent_question}\n  New · {comparison.research_question}\n"
            )
            out.write(f"  Lookup source · {origin.lookup_bucket or 'off'}\n")
            out.write(f"  Added · {', '.join(comparison.added) or 'none'}\n")
            out.write(f"  Left out · {', '.join(comparison.left_out) or 'none'}\n")
        return EXIT_OK
    if sub == "starting-points":
        choices = service.get_follow_up_options(args.run_id)
        if args.json:
            _dump(choices, out)
        else:
            out.write(
                f"Parent {choices.parent_run_id} · through {choices.through.source_event_id}\n"
            )
            for point in choices.choices:
                out.write(
                    f"  {point.kind} · {point.source.source_event_id} · {len(point.labels)} items\n"
                )
                out.write(f"    {', '.join(point.labels) or 'No named items'}\n")
                if point.needs_edit:
                    out.write(f"    Edit before use · {', '.join(point.needs_edit)}\n")
        return EXIT_OK
    if sub == "follow-up":
        options = service.get_follow_up_options(args.run_id)
        child = service.start_follow_up(args.run_id, _follow_up_command(args, options))
        return _emit_status(child, args, service, out)
    if sub == "briefs":
        briefs = service.get_agent_briefs(args.run_id)
        _dump(briefs, out) if args.json else render_briefs(briefs, out)
        return EXIT_OK
    if sub == "entries":
        params = ReportEntryParams.model_validate(
            {key: vars(args)[key] for key in ReportEntryParams.model_fields}
        )
        page = service.get_report_entries(
            args.run_id,
            anchor_id=args.anchor_id,
            search=args.search,
            offset=args.offset,
            limit=args.limit,
            filters=params.filters,
            basis_digest=params.basis_digest,
        )
        if args.web_path:
            pinned = params.validated_copy(
                update={"basis_digest": page.basis_digest, "search": page.search}
            )
            out.write(pinned.browser_path(page.run_id) + "\n")
        elif args.json:
            _dump(page, out)
        else:
            out.write(
                f"Report {page.report_id} · {page.scope} · {page.matched} of {page.total} match\n"
            )
            out.write(f"Research question\n{page.context.research_question}\n")
            thresholds = page.context.thresholds
            if page.context.file_sample:
                out.write(f"File sample · {page.context.file_sample}\n")
            _render_comparison(page.context.comparison, out)
            out.write(
                f"File GT is the raw field. Limits · DP ≥ {thresholds.minimum_depth} · GQ ≥ {thresholds.minimum_genotype_quality}\n"
            )
            out.write(f"Group by {AXIS_LABELS[params.group_by]} · before this filter\n")
            for group in page.groups:
                out.write(f"  {group.label} ({group.value}) · {group.count}\n")
            for entry in page.entries:
                out.write(f"{entry.label} · {finding_label(entry.status)} · {entry.target_id}\n")
                for citation in entry.citations:
                    out.write(
                        f"  Source text · {citation.line}\n  Extract {citation.source_event_id} · span {citation.start_offset}–{citation.end_offset}\n"
                    )
                for prior in entry.earlier_claims:
                    out.write(
                        f"  Earlier target only · {prior.label} · replacement decision {prior.decision_event_id}\n"
                    )
                    for citation in prior.citations:
                        out.write(
                            f"    Earlier source · {citation.line} · extract {citation.source_event_id} · span {citation.start_offset}–{citation.end_offset}\n"
                        )
                out.write(
                    f"  {entry.record_kind} · File GT {entry.genotype or '—'} · DP {entry.depth if entry.depth is not None else '—'} · GQ {entry.genotype_quality if entry.genotype_quality is not None else '—'}\n"
                )
                for detail in record_details(entry):
                    out.write(f"  {detail}\n")
                out.write(f"  {entry.claim}\n  Claim {entry.claim_id}\n")
            if page.next_offset is not None:
                out.write(f"Next page · --offset {page.next_offset}\n")
        return EXIT_OK
    if sub == "trace":
        trace = service.get_item_trace(
            args.run_id, anchor_id=args.anchor_id, claim_id=args.claim_id
        )
        if args.questions:
            index = trace.question_index()
            _dump(index, out) if args.json else render_questions(index, out)
        else:
            _dump(trace, out) if args.json else render_trace(trace, out)
        return EXIT_OK
    if sub == "feed":
        feed = service.get_feed(args.run_id, include_quiet=args.all)
        _dump(feed, out) if args.json else render_feed(feed, out)
        return EXIT_OK
    if sub == "status":
        view = service.get_status(args.run_id)
    elif sub == "resume":
        view = service.resume_run(args.run_id)
    else:
        view = service.start_run(_start_command(args, service))
    return _emit_status(view, args, service, out)


def _cli_span_name(args: argparse.Namespace) -> str:
    sub = getattr(args, "run_command", None) or getattr(args, "demo_command", None)
    return f"traceome.cli.{args.command}.{sub}" if sub else f"traceome.cli.{args.command}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_OK
    settings = Settings()
    try:
        with run_tracing(settings):
            if args.command in {"serve", "web"}:
                return _run(args, settings, sys.stdout)
            span_attrs: dict[str, Any] = {"traceome.cli.command": args.command}
            if getattr(args, "run_id", None):
                span_attrs["traceome.run_id"] = args.run_id
            with traced_span(_cli_span_name(args), **span_attrs):
                return _run(args, settings, sys.stdout)
    except (RunServiceError, _CliError, ValidationError, json.JSONDecodeError, OSError) as exc:
        code = exc.code if isinstance(exc, (RunServiceError, _CliError)) else type(exc).__name__
        if getattr(args, "json", False) or getattr(args, "format", None) == "json":
            sys.stdout.write(json.dumps({"error": code, "detail": str(exc)}) + "\n")
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
