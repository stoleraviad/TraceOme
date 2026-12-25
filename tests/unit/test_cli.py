"""CLI text, JSON and the commands that reach RunService."""

import io
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from traceome import __version__
from traceome.interfaces import demo
from traceome.interfaces.cli import EXIT_REFUSED, EXIT_STOPPED, main, render_report_extras
from traceome.interfaces.commands import PublishedReportView, TranscriptPointer
from traceome.interfaces.service import RunService
from traceome.settings import Settings


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for var in ("TRACEOME_WORKER_IMAGE", "TRACEOME_S3_BUCKET", "TRACEOME_NEBIUS_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRACEOME_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TRACEOME_ENV", "test")
    monkeypatch.chdir(tmp_path)
    return tmp_path / "data"


def _json(capsys: pytest.CaptureFixture[str], argv: list[str]) -> Any:
    assert main(argv) == 0
    return json.loads(capsys.readouterr().out)


def test_config_prints_secret_free_options(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    options = _json(capsys, ["config"])
    assert options["version"] == __version__ and options["env"] == "test"
    assert options["data_dir"] == str(data_dir.resolve())
    assert options["live_ready"] is False and options["modes"] == ["live", "demo"]


def test_demo_start_from_input_json_pauses_at_gate1(
    data_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario = demo.default_scenario()
    command = {
        "sample_id": scenario.sample_id,
        "research_question": scenario.research_question,
        "fastq_inputs": [str(p) for p in demo.build_demo_fastqs(tmp_path / "in", scenario)],
        "target_hints": list(scenario.target_hints[:2]),
        "mode": "demo",
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(command)))
    view = _json(capsys, ["run", "start", "--input-json", "-", "--json"])
    assert view["state"] == "paused" and view["pending_review"]["kind"] == "gate1"

    assert main(["run", "status", view["run_id"]]) == 0
    text = capsys.readouterr().out
    assert "Review needed (gate1, planning)" in text
    assert "Agent note (reference_planner): " in text

    assert main(["run", "feed", view["run_id"]]) == 0
    feed = capsys.readouterr().out
    assert f"Gate 1: {view['pending_review']['reason']}" in feed
    assert f"Agent note (reference_planner): {scenario.planner_rationale}" in feed
    assert f'describe_assembly(accession="{scenario.assembly.accession}") → succeeded' in feed

    assert (
        main(
            [
                "review",
                view["run_id"],
                "--request",
                view["pending_review"]["request_event_id"],
                "--action",
                "abort",
                "--json",
            ]
        )
        == EXIT_STOPPED
    )
    assert json.loads(capsys.readouterr().out)["stop"]["step"] == "aborted"
    assert main(["run", "status", view["run_id"]]) == EXIT_STOPPED
    status = capsys.readouterr().out
    assert "Stopped (" in status and f"Closing report: traceome report {view['run_id']}" in status
    assert main(["report", view["run_id"]]) == 0
    page = capsys.readouterr().out
    assert page.startswith(f"# TraceOme Closing Report — run stopped (`{view['run_id']}`)")
    assert "> **Stopped in Planning** — rejected at coordinator/aborted" in page
    assert "Planning [STOPPED] ──▶ Execution [not executed]" in page
    assert "## Run actuals vs Gate 1 estimate" in page
    stopped = _json(capsys, ["report", view["run_id"], "--format", "json"])
    assert (stopped["kind"], stopped["sections"]["stop"]["stage"]) == ("stopped", "planning")


def test_interactive_demo_settles_with_json_only_on_stdout(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = iter(["approve", "", "approve", "", "approve", "Looks right."])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    assert main(["run", "start", "--mode", "demo", "--interactive", "--json"]) == 0
    captured = capsys.readouterr()
    view = json.loads(captured.out)
    assert "Review needed (gate2, investigation)" in captured.err
    assert "Action [" in captured.err
    assert view["state"] == "completed"
    decisions = [r["decision"] for r in view["milestones"]["reviews"]["receipts"]]
    assert [(d["action"], d["reason"]) for d in decisions] == [
        ("approve", None),
        ("approve", None),
        ("approve", "Looks right."),
    ]
    run_id = view["run_id"]

    report = PublishedReportView.model_validate(
        _json(capsys, ["report", run_id, "--format", "json"])
    )
    assert report.markdown_artifact is not None and report.actuals.estimate is not None
    selection = [
        "run",
        "entries",
        run_id,
        "--anchor-id",
        report.report_id,
        "--group-by",
        "target",
        "--search",
        " No coverage ",
        "--limit",
        "2",
    ]
    selected = _json(capsys, [*selection, "--json"])
    assert selected["matched"] == 6 and len(selected["entries"]) == 2
    assert main([*selection, "--web-path"]) == 0
    address = urlsplit(capsys.readouterr().out.strip())
    assert address.path == f"/reports/{run_id}" and not address.netloc
    assert parse_qs(address.query) == {
        "anchor_id": [report.report_id],
        "basis_digest": [report.basis_digest],
        "group_by": ["target"],
        "limit": ["2"],
    }
    assert main([*selection, "--basis-digest", "0" * 64, "--json"]) == EXIT_REFUSED
    assert json.loads(capsys.readouterr().out)["error"] == "report_changed"
    assert main(["report", run_id]) == 0
    text = capsys.readouterr().out
    page = RunService(Settings()).read_artifact(run_id, report.markdown_artifact).decode()
    assert text.startswith("## Run path\n\nPlanning [done] ──▶ Execution [done]")
    assert page in text and "## Run actuals vs Gate 1 estimate" in text
    assert "## Agent-selected highlights" in text
    assert "## Question transcripts" not in text
    pointer = TranscriptPointer(
        role="paper_reader",
        run_event_id=run_id,
        finished_event_id=run_id,
        artifact=report.markdown_artifact,
    )
    out = io.StringIO()
    render_report_extras(report.model_copy(update={"transcripts": (pointer,)}), out)
    assert f"- paper_reader: `{pointer.artifact.artifact_id}`" in out.getvalue()

    feed = _json(capsys, ["run", "feed", run_id, "--json"])
    assert feed["items"][0]["title"].startswith("You asked:")
    frozen = next(i for i in feed["items"] if i["event_type"] == "ReportBasisFrozen")
    assert frozen["title"] == f"Report basis frozen ({report.sections.entry_count} entries)"

    answers = iter(["build", "", ""])
    assert main(["run", "start", "--mode", "demo", "--reuse", "--interactive"]) == 0
    text = capsys.readouterr().out
    assert "full, prepared, build" in text and "Stage 2 path: CPU BWA index build" in text


@pytest.mark.parametrize(
    ("argv", "code"),
    [
        (["run", "status", "00000000-0000-4000-8000-000000000000", "--json"], "run_not_found"),
        (["run", "status", "../etc", "--json"], "run_id_invalid"),
        (["run", "start", "--sample", "S", "--question", "Q", "--fastq", "x.fq", "--json"], None),
        (["run", "start", "--input-json", "-", "--sample", "S", "--json"], "input_conflict"),
        (
            [
                "run",
                "start",
                "--input-json",
                "-",
                "--s3-secret-key-secret-selector",
                "sel",
                "--json",
            ],
            "input_conflict",
        ),
        (
            ["run", "start", "--mode", "demo", "--s3-access-key-secret-selector", "sel", "--json"],
            "ValidationError",
        ),
    ],
)
def test_refusals_exit_2_with_a_json_error(
    data_dir: Path, capsys: pytest.CaptureFixture[str], argv: list[str], code: str | None
) -> None:
    assert main(argv) == EXIT_REFUSED
    captured = capsys.readouterr()
    error = json.loads(captured.out)
    assert error["error"] == (code or "bucket_unresolved")
    assert captured.err.startswith("error: ")


def test_gate1_options_from_the_cli(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = iter(["gpu", "", ""])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    assert main(["run", "start", "--mode", "demo", "--interactive"]) == 0
    text = capsys.readouterr().out
    assert "  GPU capacity: Spot (preemptible)\n" in text
    assert "  Stage 2 path: " in text and "Options (submit amend): gpu" in text
    assert "  GPU capacity: On-demand\n" in text
    assert "  parameters: {" not in text

    run_id = RunService(Settings()).list_runs()[0].run_id
    current = _json(capsys, ["run", "status", run_id, "--json"])["pending_review"]
    view = _json(
        capsys,
        [
            "review",
            run_id,
            "--request",
            current["request_event_id"],
            "--gpu-capacity",
            "preemptible",
            "--json",
        ],
    )
    assert view["pending_review"]["subject"]["parameters"]["gpu_capacity"] == "preemptible"

    for argv, code in [
        (["--no-reuse-stage2"], "review_option_refused"),
        (["--gpu-capacity", "on_demand", "--action", "approve"], "review_option_conflict"),
        (["--gpu-capacity", "on_demand", "--payload-json", "{}"], "review_option_conflict"),
    ]:
        assert (
            main(
                [
                    "review",
                    run_id,
                    "--request",
                    view["pending_review"]["request_event_id"],
                    *argv,
                    "--json",
                ]
            )
            == EXIT_REFUSED
        )
        assert json.loads(capsys.readouterr().out)["error"] == code


def test_only_the_reviewed_request_can_be_approved_from_a_script(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    view = _json(capsys, ["run", "start", "--mode", "demo", "--json"])
    run_id = view["run_id"]
    first = view["pending_review"]["request_event_id"]
    for args in (["--action", "approve"], ["--gpu-capacity", "on_demand"], ["--action", "abort"]):
        assert main(["review", run_id, *args, "--json"]) == EXIT_REFUSED
        assert json.loads(capsys.readouterr().out)["error"] == "review_request_missing"
    assert main(["run", "status", run_id]) == 0
    assert f"traceome review {run_id} --request {first} --action approve" in capsys.readouterr().out
    approve = [
        "review",
        run_id,
        "--request",
        first,
        "--action",
        "approve",
        "--reason",
        "Approve plan",
        "--json",
    ]
    gate2 = _json(capsys, approve)
    second = gate2["pending_review"]["request_event_id"]
    assert second != first and gate2["pending_review"]["kind"] == "gate2"
    assert _json(capsys, approve)["pending_review"] == gate2["pending_review"]
    assert (
        main(["review", run_id, "--request", first, "--action", "abort", "--json"]) == EXIT_REFUSED
    )
    capsys.readouterr()
    assert (
        _json(capsys, ["run", "status", run_id, "--json"])["pending_review"]["request_event_id"]
        == second
    )


def test_disk_capacity_timeouts_and_outputs_survive_independent_cli_edits(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    view = _json(capsys, ["run", "start", "--mode", "demo", "--json"])
    initial = view["pending_review"]["subject"]["parameters"]

    def change(payload: dict[str, object] | str) -> dict[str, Any]:
        nonlocal view
        options = (
            ["--gpu-capacity", payload]
            if isinstance(payload, str)
            else ["--action", "amend", "--payload-json", json.dumps(payload)]
        )
        view = _json(
            capsys,
            [
                "review",
                view["run_id"],
                "--request",
                view["pending_review"]["request_event_id"],
                *options,
                "--json",
            ],
        )
        assert view["pending_review"]["kind"] == "gate1"
        return view["pending_review"]["subject"]["parameters"]

    change(
        {
            "execution_choices": {
                "gpu_capacity": "on_demand",
                "gpu_timeout_seconds": 900,
                "disable_cpu_timeout": True,
                "bam_download": True,
            }
        }
    )
    disk = change({"execution_choices": {"h100_disk_gib": 500}})
    assert (disk["gpu_capacity"], disk["gpu_timeout_seconds"], disk["cpu_timeout_seconds"]) == (
        "on_demand",
        900,
        None,
    )
    assert disk["bam_download"] and disk["h100_disk_gib"] == 500
    capacity = change("preemptible")
    assert capacity == {**disk, "gpu_capacity": "preemptible"}
    timed = change(
        {"execution_choices": {"disable_gpu_timeout": True, "cpu_timeout_seconds": 1200}}
    )
    assert timed == {**capacity, "gpu_timeout_seconds": None, "cpu_timeout_seconds": 1200}
    assert change({"reset_execution_choices": True}) == initial


def test_old_gate1_replaces_choices_once_then_new_amendments_merge(
    data_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from functools import partial

    from traceome.workflows.planning import estimator

    def edit(view: dict[str, Any], **kwargs: object) -> dict[str, Any]:
        return _json(
            capsys,
            [
                "review",
                view["run_id"],
                "--request",
                view["pending_review"]["request_event_id"],
                "--action",
                "amend",
                "--payload-json",
                json.dumps({"execution_choices": kwargs}),
                "--json",
            ],
        )

    with monkeypatch.context() as old:
        old.setattr(
            estimator, "review_terms", partial(estimator.review_terms, execution_edit="replace")
        )
        initial = _json(capsys, ["run", "start", "--mode", "demo", "--json"])
        disk = initial["pending_review"]["subject"]["parameters"]["h100_disk_gib"]
        first = edit(initial, h100_disk_gib=500)
        assert first["pending_review"]["subject"]["parameters"]["h100_disk_gib"] == 500 != disk
        assert "execution_edit" not in first["pending_review"]["subject"]
    replaced = edit(first, gpu_capacity="on_demand")
    assert replaced["pending_review"]["subject"]["execution_edit"] == "merge"
    assert replaced["pending_review"]["subject"]["parameters"]["h100_disk_gib"] == disk
    merged = edit(replaced, h100_disk_gib=500)
    params = merged["pending_review"]["subject"]["parameters"]
    assert (params["h100_disk_gib"], params["gpu_capacity"]) == (500, "on_demand")
