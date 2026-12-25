# TraceOme

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![NVIDIA Parabricks](https://img.shields.io/badge/NVIDIA-Parabricks%204.8-76b900.svg)](https://docs.nvidia.com/clara/parabricks/)
[![Nebius Token Factory](https://img.shields.io/badge/Nebius-Token%20Factory-1f2937.svg)](https://tokenfactory.nebius.com)
[![Website](https://img.shields.io/badge/website-traceome.web.app-2bb58f.svg)](https://traceome.web.app)
[![Demo replay](https://img.shields.io/badge/demo-live%20replay-d9480f.svg)](https://traceome.web.app/demo.html)
[![Video](https://img.shields.io/badge/video-YouTube-c4302b.svg)](https://youtu.be/FKvc8jEmv4k)

**Finding the variant is easy. Trusting the answer is the work.**

TraceOme preserves the **Journey** of a genomics investigation—from raw FASTQ reads through NVIDIA Clara Parabricks on H100 GPUs and gVCF observations to a grounded report—so researchers (or a fresh agent after a restart) can trace every finding or omission back to the exact decision and evidence.

> **Research use only** — not a clinical or diagnostic tool.
> **Hackathon judges:** the exact submitted version is preserved at tag [`hackathon-submission`](https://github.com/stoleraviad/TraceOme/tree/hackathon-submission).

![TraceOme four-stage Journey flow with three human approval gates](docs/images/journey-flow.svg)

Every step appends typed facts to one **Journey**: model turns, tool calls, source retrievals, digest-bound approvals, and content-addressed files. The web workspace, CLI, reports, and agents all read that same record.

---

## Core pattern ideas

- **Append-only, content-addressed Journey:** immutable events in SQLite/JSONL with SHA-256 artifact storage ([engine](src/traceome/engine/README.md)).
- **Digest-bound human authority:** paid GPU runs (Gate 1), investigation conflicts (Gate 2), and report publication (Gate 3) require approval of the exact canonical digest shown.
- **Epistemic separation:** deterministic Python owns scientific facts and source membership; LLMs make bounded choices and write labelled notes, never scientific claims ([agents](src/traceome/agents/README.md)).
- **Enforced hexagonal boundaries:** 28 `import-linter` contracts isolate 6 layers in CI; Stage 2 (`execution`) cannot import an LLM ([workflows](src/traceome/workflows/README.md)).

---

## Try the Zero-GPU demo runner

Run the real 4-stage engine, review gates, SQLite Journey, native `pysam` gVCF reads, and web workspace locally—**no API keys or GPU required**—replaying a recorded 49-target *C. elegans* (`WBcel235`) live run (`celegans-m19b`):

```bash
git clone https://github.com/stoleraviad/TraceOme.git && cd TraceOme
uv sync --locked
uv run traceome web --demo --port 8090    # open http://127.0.0.1:8090
```

Prefer a terminal? `uv run traceome run start --mode demo --interactive`. See [interfaces](src/traceome/interfaces/README.md) for how the demo runner and `traceome demo record` work.

---

## Evaluation summary

*Historical planning ladder from the **earlier BioNeb prototype build** (48/50 SHA-256 verified automated checker attempts across 21 commits; diagnostic scores, not general accuracy). Multi-species v0.8.0 re-runs are planned next — see [Evals & Re-Run Plan](docs/evals.md) for full methodology, caveats, and the 3-wave re-run plan.*

| Level (earlier BioNeb build) | Hard planning gates | All planning questions | Review topics matched |
| :--- | ---: | ---: | ---: |
| **L2** (bare IDs) | **21 / 22 (95.5%)** | 11 / 22 (50.0%) | 13 / 18 (72.2%) |
| **L3** (named assembly / gene) | **11 / 15 (73.3%)** | 3 / 15 (20.0%) | 5 / 15 (33.3%) |
| **L4** (ambiguous / open) | **1 / 1** *(n = 1)* | 1 / 1 | 1 / 1 |
| **L5** (paper-driven / free-form) | **6 / 10 (60.0%)** | 6 / 10 (60.0%) | *not scored* |

- **Hackathon E2E parity ([`hackathon-submission`](https://github.com/stoleraviad/TraceOme/tree/hackathon-submission)):** 29/29 identical findings across Qwen3.5-397B ↔ NVIDIA Nemotron 3.5 Super VL on HG001 (24 rsIDs, 2/2 planted bad inputs unresolved, 145 HTTP 200 requests, 1,834 facts, 337 re-verified files).
- **Current v0.8.0 baseline:** `celegans-m19b` (49 targets, 1,691 gVCF records) · **206** modules · **1,708** tests · **28** `import-linter` contracts.

---

## Architecture & deeper guides

Each layer links directly to its own README with a Mermaid flow diagram and symbol map:

| Area | Summary |
| :--- | :--- |
| [**Domain**](src/traceome/domain/README.md) | Pure-leaf canonical contracts, immutable stage handoffs, digests, vocabulary, and narrow I/O ports |
| [**Engine**](src/traceome/engine/README.md) | Append-only journal (SQLite/JSONL), SHA-256 content-addressed storage, and `ReviewEngine` |
| [**Agents**](src/traceome/agents/README.md) | Shared domain-agnostic agent loop, `ToolLedger`, repeat guards, checkpoints, and pause/resume |
| [**Adapters**](src/traceome/adapters/README.md) | Hexagonal adapters for Nebius H100/S3, NCBI, EVA, Galaxy, Europe PMC, `pysam`/`bcftools`, LLMs, and offline fakes |
| [**Workflows**](src/traceome/workflows/README.md) | Coordinator, 4 independent stages (`planning`, `execution`, `investigation`, `reporting`), exploration, and read models |
| [**Interfaces**](src/traceome/interfaces/README.md) | `RunService`, CLI, FastAPI/SSE API, HTMX workspace, NiceGUI controls, and Zero-GPU demo runner |
| [**Containers**](containers/README.md) | Digest-pinned NVIDIA Clara Parabricks 4.8 worker image, app Dockerfile, and reproducible host-build packets |
| [**Docs & tests**](docs/architecture.md) | [Getting Started](docs/getting-started.md) · [Evals & Re-Run Plan](docs/evals.md) · [Architecture](docs/architecture.md) · [ADRs](docs/adr/) · [Development](docs/development.md) · [Tests (1,708)](tests/) |

## License

[MIT](LICENSE)
