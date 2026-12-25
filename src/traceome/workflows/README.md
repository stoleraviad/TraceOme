# Four-stage workflow engine

Workflows implement TraceOme's four independent deep-module stages, joined only by immutable [domain handoffs](../domain/handoffs.py). `import-linter` enforces that the four stage packages cannot import one another, and that Stage 2 (`execution`) cannot import an LLM or `agents`.

```mermaid
sequenceDiagram
    participant C as Coordinator
    participant S1 as 1. planning/
    participant S2 as 2. execution/ (no LLM)
    participant S3 as 3. investigation/
    participant S4 as 4. reporting/
    actor R as Researcher (Gates 1–3)

    C->>S1: RunRequest
    S1-->>R: Gate 1 · Plan & GPU estimate
    R->>C: Approve digest → ApprovedExecutionPlan
    C->>S2: ApprovedExecutionPlan
    S2-->>C: VerifiedExecutionOutputs (CRC32C / SHA-256)
    C->>S3: VerifiedExecutionOutputs + TargetList
    opt Conflict or steering needed
        S3-->>R: Gate 2 · Ambiguous / conflicted items
        R->>C: Approve or Amend selection
    end
    S3-->>C: InvestigationOutcome
    C->>S4: InvestigationOutcome
    S4-->>R: Gate 3 · Frozen draft digest
    R->>C: Approve publication → GroundedReport
```

| Module | Role |
| --- | --- |
| [coordinator.py](coordinator.py) & [milestones.py](milestones.py) | Selects the next stage from recorded milestones and open reviews; resumes cleanly after crashes or restarts |
| [planning/](planning/) | Stage 1: resolves organism, reference assembly, index route (`prepared`/`galaxy`/`build`), cross-run reuse, target list, and GPU cost estimate before Gate 1 |
| [execution/](execution/) | Stage 2 (**no LLM imports**): preflight digest checks, S3 staging, Parabricks H100 worker job submission/heartbeat monitoring, and CRC32C/SHA-256 output verification |
| [investigation/](investigation/) | Stage 3: normalizes targets, queries gVCF observations (`observer.py`, `table_build.py`), runs bounded checker/agent passes, and pauses at Gate 2 on conflicts or ambiguity |
| [reporting/](reporting/) | Stage 4: freezes the deterministic report basis (`basis.py`, `preferences.py`), generates optional labelled prose (`agents.py`), and publishes after Gate 3 digest approval |
| [exploration/](exploration/) | Read-only post-run Q&A grounded strictly in saved evidence of a published or stopped run |
| [evidence/](evidence/) & [selection/](selection/) | Shared provenance receipts, reference membership checks, and Gate 1/2/3 selection/amendment rules |
| [read_models/](read_models/) & [journey_feed.py](journey_feed.py) | Projections (`JourneySnapshot`, item trace, run actuals, closing reports, incremental feed cursor) |
