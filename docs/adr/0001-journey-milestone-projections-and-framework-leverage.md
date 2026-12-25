# ADR 0001 — Journey as Single Source of Truth, Milestone Projections, and Framework Leverage

- **Status:** Accepted
- **Date:** 2026-11-30
- **Context:** Phase 1 (`#3`), establishing TraceOme's core architectural standards during clean rebuild from the read-only BioNeb donor.

## Context & Problem

TraceOme's North Star is:

> *"An LLM can resolve a genome and find an SNV—what happened along the way, why it did what it did, and whether the researcher was asked about key decisions is the goal of this app."*

Two failure modes emerged in prior architectures:
1. **Split-Brain State (LangGraph-style mutable graph state):** Maintaining a mutable workflow state dict alongside logs creates two competing sources of truth. When a researcher amends a fact (e.g., reference genome or target SNV) or resumes after a crash, side-state and audit history can drift.
2. **Implicit Blackboard Coupling & Hand-Rolled Plumbing (Legacy BioNeb):** Reading raw stage-internal events across stages forced lazy-import cycles (`journey_contracts.py`) and 14 coupled fold registries. Meanwhile, hand-rolling LLM turn transport, tool retries, and HTTP plumbing added tens of thousands of lines of maintenance burden unrelated to TraceOme's scientific value.

## Decision

TraceOme adopts three complementary, non-overlapping standards:

### 1. Journey as the Single Source of Truth + Published Milestone Projections
- **Only the append-only Journey (`JourneyStore` + SHA-256 CAS `ArtifactStore`) holds facts.** No secondary mutable workflow state exists outside the Journey.
- The **4 grand workflow stages** (`planning`, `execution`, `investigation`, `reporting`) communicate exclusively through immutable domain contracts in `traceome.domain.handoffs` (`RunRequest`, `ApprovedExecutionPlan`, `TargetList`, `VerifiedExecutionOutputs`, `InvestigationOutcome`, `GroundedReport`) alongside `ExplanatorySynthesis` in `traceome.domain.report`.
- These handoff models are **not a secondary store**—they are the **typed payloads of canonical milestone events** appended to the Journey (with `parent_ids` linking to their evidence and `ReviewReceipt`s, and `supersedes_event_id` linking amended versions to superseded milestones).
- When a researcher amends a fact via HITL review, the amendment is appended to the Journey (`ReviewDecisionRecorded`), the owning stage re-folds from the Journey, and publishes a new superseding milestone event. Downstream stages, CLI, and Web UI read the latest admitted milestone event directly from `JourneyStore` without importing sibling stages.

### 2. Hexagonal Ports & Adapters at External I/O
- External systems (Journey/Artifact stores, LLMs, Nebius/S3 compute, NCBI/EVA/Galaxy, `pysam`/`bcftools`) sit behind narrow `Protocol` interfaces in `traceome.domain.ports`, wired only at the composition root (`traceome.interfaces`).
- Write-time semantic invariants use injected `EventValidator` hooks rather than lazy imports from `engine` into `workflows`.

### 3. Leverage Proven Frameworks — Own the Scientific & Authority Moat
- Where a mature framework or library solves general-purpose infrastructure cleanly, **prefer adopting the proven framework** rather than hand-rolling plumbing—evaluated case-by-case at each phase rather than locked to a rigid pre-chosen list.
- Illustrative examples of this pattern across layers:
  - Validation & serialization libraries (e.g., **Pydantic v2**) for strict boundary contracts and JSON schemas.
  - Agent runtimes (e.g., **Pydantic AI** — `Agent`, `RunContext`, `Capabilities`/`Hooks`, `DeferredToolRequests`, `TestModel`, and durable execution wrappers such as DBOS) inside agentic stages (`planning`, `investigation`, `reporting`), with composable capabilities in `traceome.agents.runtime` and `AgentAttempt` capturing model turns and tool calls into `JourneyStore`.
  - Web/API frameworks (e.g., **FastAPI** or similar) for thin delivery layers in `interfaces/`.
- **Stage 2 (`execution`) remains 100% deterministic (zero LLM)** for paid GPU Parabricks runs.
- **TraceOme owns its irreplaceable domain moat** in `traceome.domain` & `traceome.engine`:
  - Epistemic grounding & whole-word membership verification (ADR 0049 `Cited`, `site_in_quote`).
  - Cryptographic HITL authority binding (ADR 0038 `basis_digest` + idempotent `ReviewDecision` evaluation).
  - Portable, SHA-256 content-addressed scientific provenance (`JourneyBundleIdentity`, `ArtifactProof`).

## Consequences

- **Positive:** Zero split-brain on amendments or crash-resume; strict acyclic package DAG enforced by `import-linter`; drastically smaller agent/API surface area; faster learning and adoption of modern Python frameworks.
- **Trade-off:** Every stage must append its milestone fact to the Journey *before* returning a handoff projection, and `domain/handoffs.py` must stay lean and cohesive so it never bloats into a dump of stage-private internals.
