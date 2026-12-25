# Development

## Setup

Install dependencies (including dev tools) with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

Optional observability extras (Logfire / OpenTelemetry):

```bash
uv sync --locked --extra observability
```

## Quality gates

Run the full fast verification suite locally:

```bash
uv run ruff format --check
uv run ruff check
uv run pyright
uv run lint-imports
uv run pytest
```

To include tail edge-case tests:

```bash
uv run pytest -m "not live"
```

## Demo scenarios

Each shipped demo scenario is a single JSON file in `src/traceome/interfaces/demo_data/<name>.json` and appears in the launcher's picker.

To record a new scenario from a finished live run:

```bash
uv run traceome demo record .traceome/live-runs/<run> --name <scenario-name>
```

Recording extracts only the run's request, targets, reference records, run-sequence bases, gVCF records around each target, and job timings—never bucket, account, or job identifiers. Add `--gvcf <path|s3://…>` to read records directly from the gVCF. The included scenario `celegans-m19b` is a *C. elegans* WBcel235 run with 49 targets.

## Architecture & design records

- [Architecture overview](architecture.md)
- [Architecture Decision Records](adr/)
