"""Unit tests for JourneySnapshot read kernel, multi-run SQLite cache isolation, and non-terminal exploration."""

from contextlib import closing
from pathlib import Path

from traceome.interfaces.service import RunService
from traceome.settings import Settings
from traceome.workflows.read_models.exploration import exploration_evidence_from_snapshot
from traceome.workflows.read_models.snapshot import JourneySnapshot


def test_sqlite_multi_run_cache_isolates_unrelated_runs_and_shares_snapshot(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, store_backend="sqlite")
    with closing(RunService(settings)) as service:
        run_a = service.start_run(service.demo_command()).run_id
        opened_a1 = service._runs.open(run_a)
        snap_a1 = opened_a1.snapshot()

        # Starting a second run in the same SQLite database must not evict run A.
        run_b = service.start_run(service.demo_command()).run_id
        opened_a2 = service._runs.open(run_a)
        opened_b = service._runs.open(run_b)

        assert opened_a2 is opened_a1
        assert opened_a2.store.events() is snap_a1.events
        assert opened_b is not opened_a1

        journey = snap_a1.journey
        assert isinstance(journey, JourneySnapshot)
        first = snap_a1.events[0]
        assert journey.causal.by_id[first.event_id] == first
        assert journey.causal.positions[first.event_id] == 0
        assert journey.history.runs is journey.runs


def test_exploration_evidence_from_snapshot_supports_non_terminal_run(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, store_backend="sqlite")
    with closing(RunService(settings)) as service:
        paused = service.start_run(service.demo_command())
        snap = service._runs.open(paused.run_id).snapshot()
        evidence = exploration_evidence_from_snapshot(snap.journey, mode=snap.config.mode)

        assert evidence.run_id == paused.run_id
        assert evidence.stop is None
        assert evidence.report_id is None
        assert evidence.notice is not None
        assert "in progress" in evidence.notice.lower()
