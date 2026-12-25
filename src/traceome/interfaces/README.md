# Delivery surfaces & Zero-GPU demo runner

`interfaces` is the outer delivery shell. Every surface—CLI, FastAPI HTTP/SSE control plane, HTMX Journey workspace, and NiceGUI run controls—drives the same [RunService](service.py) and [RunQueryService](queries.py).

```mermaid
flowchart LR
    Web["Journey Workspace<br/>web/pages/ (HTMX)"] -->|HTTP GET| API["api/<br/>FastAPI + SSE + DBOS"]
    Ctrl["Run Controls<br/>web/controls/ (NiceGUI)"] -->|HTTP + SSE| API
    CLI["cli.py<br/>traceome CLI"] --> Svc
    API --> Svc["service.py (RunService)<br/>queries.py (RunQueryService)"]
    Svc --> RT["runtime.py<br/>build_runtime(live | demo)"]
    RT -->|live| Live["Nebius · NCBI · EVA · LLM"]
    RT -->|demo| Demo["demo.py + celegans-m19b.json<br/>FunctionModel + fakes + real pysam"]
```

## Zero-GPU demo runner

TraceOme ships a self-contained offline demo runner that executes the **real** Stage 1–4 workflow code, review engine, Journey store, and web/CLI surfaces without API keys or a GPU:

- [demo.py](demo.py) — loads a recorded scenario JSON from [demo_data/](demo_data/), wires `FunctionModel` scripted agents and [in-memory cloud/API fakes](../adapters/fakes.py), and reads real bgzipped/tabix-indexed gVCF records natively through `pysam` (`PysamBioToolsAdapter`).
- [demo_exploration.py](demo_exploration.py) — deterministic scripted responder for read-only post-run exploration in demo mode.
- [demo_record.py](demo_record.py) — `traceome demo record` extracts a finished live run's request, targets, reference records, gVCF slices, and job timings into a single portable scenario file, scrubbing all bucket, account, and job identifiers.
- [demo_data/celegans-m19b.json](demo_data/celegans-m19b.json) — recorded live *C. elegans* (`WBcel235`, `SRR7145496`) run with 49 targets and 1,691 gVCF records.

## Delivery surfaces

| Surface | Entry points | Description |
| --- | --- | --- |
| **Application driver** | [service.py](service.py), [queries.py](queries.py), [runtime.py](runtime.py), [commands.py](commands.py) | Single entrypoint for starting runs, submitting gate reviews, querying projections, and wiring live vs. demo runtimes |
| **CLI** | [cli.py](cli.py), [cli_render.py](cli_render.py) | `traceome run`, `traceome review`, `traceome demo`, `traceome serve`, `traceome web`, `traceome config` |
| **HTTP/SSE API** | [api/](api/) (`app.py`, `runner.py`, `dbos_runner.py`, `events.py`, `server.py`) | FastAPI control plane with Server-Sent Events (SSE) live Journey streaming and optional DBOS durability |
| **Web workspace & controls** | [web/](web/) (`pages/`, `controls/`, `templates/`, `client.py`, `view_models.py`) | Four-stage Journey workspace (FastAPI + Jinja2 + HTMX at `/workspace/{run_id}`) and NiceGUI run controls (`/controls`), communicating with the API strictly over HTTP + SSE |
| **Legacy reuse adapter** | [bioneb_adoption.py](bioneb_adoption.py) | Read-only verification bridge for adopting legacy verified outputs during opt-in cross-run reuse |
