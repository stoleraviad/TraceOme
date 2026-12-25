# ADR 0003 — Agent Tool Cache, Ledger Grounding and One Closed Vocabulary

- **Status:** Accepted
- **Date:** 2026-12-04
- **Context:** Issue `#21` (F1 of `#19`). The frozen contract and its two amendments are comments on `#21`. This ADR evolves donor ADRs 0040 and 0044.

## Context & Problem

Live runs i6a and i6e showed three agent-loop failures that no single stage owned:

- **Repeated identical work.** In i6e the investigation agent ran the same grouping twice with an identical result. Its progress rule (`state_epoch`) counted *every* mutating call as progress, even one that changed nothing. Read tools re-ran on every repeat after progress, and Stage 1 re-downloaded papers.
- **Memory lost on `continue`.** A paused run's tool results lived only in per-run deps. After `continue`, the reference planner had to re-call NCBI before its membership check would accept a choice. The paper reader lost the Europe PMC papers it had fetched, and Stage 1 extracted the attachments again.
- **Free text used as a key.** The investigation agent named its own sections (`vibes_based_grouping`), and those names reached `ReportBasisFrozen`. Closed terms were scattered: `ObservationStatus` in Stage 3, `ReviewKind` in the journey feed, `PauseCause` in the agents layer, assembly aliases in a policy, accession regexes copied into three modules. Report entries typed `status` as an open string. The feed guessed a review's kind from the shape of its subject.

## Decision

1. **The field rule.** Every field an agent's output or tool arguments touch is one of three kinds. A new agent-facing field must declare which.
   - **CLOSED** — a code-owned `Literal` from `traceome.domain.vocab`. A model never writes one freely.
   - **MEMBERSHIP** — the model copies an id or quote that a tool or input returned. Code checks that the value is in that set (`ToolLedger`, below, or the stage's own input packet).
   - **PROSE** — free text with guardrails only (ADR 0051 verdict words). It is never a key and never joined on, and it reaches a researcher only as a tagged `AgentNote`, never in a fact slot ([ADR 0007](0007-tagged-provenance.md)).
2. **One closed vocabulary.** `domain/vocab.py` holds every bounded term that more than one module reads: `ObservationStatus`, `ClaimVerdict`, `RowKey`, `SectionKey`, `AlleleConcordance`, `UnreportedReason`, `AgentRole`, `PauseCause`, `AgentRunOutcome`, `ToolCallStatus`, `FaultClass` and `ReviewKind`. The same field uses the same alias wherever it appears: stage model, Journey payload, report entry, feed. Module-private technical enums (sort keys, schema versions, job states) stay next to their only reader.
3. **Stage 3 group keys are computed by code (S1).** The investigation agent no longer names sections. Code groups every `CONFIDENT_STATUSES` row (`variant_present`, `reference_confirmed`) before the agent runs, and `group_rows_by_filter(statuses=[…], …filters)` accounts for the remaining rows in one call (#56). A status sweep never clears a flag: a flagged row is regrouped only when `target_ids` names it, and the result lists the rows it left as `kept_flagged`; each matched row is keyed by its own code-computed row key (ADR 0004 `RowKey`), and the group's caption is written by code (ADR 0007). Carried findings re-key each row by its key in the new table, matching rows by `claim_id` (ADR 0005). An off-vocabulary section is refused at the tool boundary, because the argument no longer exists. The old "reference-confirmed heading" word guard is now structural and has been removed.
4. **Progress means a real change.** Under `progress="state_epoch"`, a mutating call is progress only when the deps' `ProgressState.progress_digest()` changed since the last call. Deps without that protocol keep the old rule. An identical call with no progress since it last ran is still refused as `blocked_repeat` (warn once, then pause). Moving rows away and back is real progress and is allowed.
5. **Run Tool Cache.** It lives in `_ToolGuardCapability.wrap_tool_execute` (`agents/runtime.py`) and has two modes. **Idempotent** is the default; **mutating** is opt-in per tool in `LoopPolicy`. For each call, in order:
   1. A repeat with no progress since → `blocked_repeat`.
   2. An identical idempotent call that is already cached → `replayed`: the cached result plus a one-line note. The tool is never re-executed.
   3. Otherwise → execute.

   Mutating tools always run. They change only the agent's own accounting, never what a read-only tool returns, so they leave the cache alone. Each successful idempotent result is stored as a content-addressed artifact, and `ToolCallRecorded.result_ref` points to it. A `continue` rebuilds the cache from the paused chain, so the Journey stays small and still records what the agent saw.
6. **Ledger grounding through `validation_context`.** `agents/guards.py`'s `ToolLedger` records every executed or replayed result of the run and its paused chain. `run_agent_loop` passes the run's ledger via Pydantic AI per-run `metadata`, and every `LoopAgent` reads it via `validation_context=ledger_from_context` (no global context variable) so output validators receive it as `ctx.validation_context`. `reference_planner`'s ADR 0049 membership check (`materialize_reference_selection`) reads the ledger instead of the `observed_*` deps dicts. The paper reader verifies exact quotations at their original offsets within continuous coverage from the selected paper’s recorded windows. Overlapping and adjacent windows count together. A gap requires another read. Code copies the spelling of whole rsIDs from the quote after case-insensitive comparison. A replayed result therefore grounds a choice exactly like a fresh one. There is no custom handle DSL.
7. **Stage 1 continue keeps its papers.** On `continue`, Stage 1 reuses the paused chain's attachment extractions and restores the Europe PMC papers it fetched, at the same `paper_index`. A second fetch of the same PMCID replays from the cache.
8. **One normalizer.** `domain/assembly_names.py` (versioned by `NORMALIZER_VERSION`) owns the accession pattern, the assembly-name alias table, `assembly_key` and `match_contig`. Stage 1 and Stage 3 use it.
9. **Explicit review kind.** `ReviewRequest.kind` is required and set where the request is built. `engine.review.new_review_request` and `open_review` take one `{action: (destination, consequence)}` map, so a request's legal actions, destinations and consequences cannot disagree. The journey feed reads `kind` and no longer guesses it; agent phases come from `AgentRunStarted.stage`.
10. **Researcher values follow the same field rule (owner amendment 2).** Nothing a researcher types is silently ignored, fabricated or kept as an unchecked key; a bad value opens the `amendment_validation` review with a field error.
    - **MEMBERSHIP:** Gate 2 `drop_targets`, `replace_targets` keys and `retry_targets` must name a row of the table that review showed. Gate 3 `excluded_target_ids` must name an entry of the report. Gate 1 `targets` keeps a label an earlier proposal showed. The field error lists the valid ids (capped).
    - **Closed shape:** every new SNV hint (request, Gate 1, Gate 2) is a coordinate `contig:pos [REF>ALT]` (A/C/G/T/N, pos ≥ 1), an rsID, or a gene symbol with an optional change token. A gene-only hint stays a visible label-only target.
    - **`reference_genome`:** an accession is enforced as is. A name is enforced by `assembly_key` on the NCBI record the planner selected, so `hg38` accepts `GRCh38.p14`.
    - **Not here:** whether a stated SNV is true (REF on the run FASTA, rsID current, which assembly). That is F2's evidence core (`#22`); a researcher's SNV is a claim like a paper's.
11. **A smaller runtime.** One `_Halt(reason, route, fault_class, original_class)` replaces five private exceptions. `for_run` returns `self` because `run_agent_loop` builds one capability per run. `run_stage_agent` is the one run-then-route seam used by planning (twice) and investigation.

## Consequences

- An agent cannot loop on a no-op mutation, re-fetch a paper, or lose evidence across `continue`, and each of these shows up in the Journey (`blocked_repeat`, `replayed`, `result_ref`).
- Reports, Gate 2 and the feed share one key per Stage 3 row: the observation status of a verified claim, else its verdict (ADR 0004).
- Replaying a result means a source that changed during a run is not re-read in that run. This is intended: the result the agent reasoned on is the one recorded.
- **No compatibility for older Journeys (owner decision, review round 1).** A `ReviewRequested` without `kind` fails validation; dev Journeys recorded before `#21` are re-run, not migrated or guessed.
- `run_agent_loop` takes an `artifacts` port. Without one, the cache works within a run but cannot rebuild after `continue`, and a paused run's transcript is kept inline in its event (#57).
- **Deferred (unchanged from `#21`):** composition-root `EventCatalog`, an `X2` projection kernel, the `Observed[T]` handle DSL, `InjectionSlot` role views, `compact_history`, `journey_search` / `read_event`, `progress="journey"`.

## Further notes

- **Donor ADR 0040** (one default agentic loop): kept the single loop for every role and its repeated-call rule. Dropped the per-role registry rows, admission explanations and callable-now views; Pydantic AI capabilities and `LoopPolicy` cover them.
- **Donor ADR 0044** (the loop owns its turn contract): kept "the loop, not the stage, refuses a repeat" and the warn-then-pause stop. The donor's reply-routing and transcript-composer machinery is replaced by Pydantic AI's native tool-call validation and retries.
- Proven offline by:
  - `test_identical_grouping_is_not_repeated_within_one_run`
  - adversarial `off_vocab-investigation_agent`
  - `test_identical_call_after_progress_is_replayed_from_the_run_tool_cache`
  - `test_continue_rebuilds_the_tool_cache_from_the_paused_chain`
  - `test_paper_reader_continue_keeps_its_papers_without_refetching_or_reextracting`
  - `test_run_planning_stuck_agent_opens_shared_review_and_continue_resumes_it`
  - `test_gate1_researcher_values_are_refused_when_malformed_and_a_name_is_enforced_on_ncbi`, `test_gate2_invalid_typed_amendment_routes_pydantic_field_errors`, `test_gate3_typed_amendment_derives_fields_and_routes_invalid_values_to_validation`, `test_target_hint_is_one_closed_shape_or_refused`
