# ADR 0004 — Scientific Evidence Core and the Variant Card

- **Status:** Accepted
- **Date:** 2026-12-04
- **Context:** Issue `#22` (F2 of `#19`). The frozen contract is a comment on `#22`. This ADR evolves donor ADRs 0049 and 0034.

## Context & Problem

Three failures shared one root: a scientific fact or a derived Journey fact was trusted without code checking it.

- **Fail-open run assembly.** Stage 3 learned the run's assembly through an optional `references.describe_assembly` lookup. Without that port, any stated assembly *name* was taken to be the run's, so `hg19` coordinates could be observed on a `GRCh38` gVCF.
- **Unchecked statements.** A paper target or a researcher SNV became a row once its rsID or coordinates resolved. Nothing checked that the REF base is on the run's FASTA, that the rsID is still current, or that rsID and coordinates agree. The outcome lived in one open `resolution_status` string per row, so Gate 2, the report and the feed each read it differently.
- **Position arithmetic.** Stage 1 and Stage 3 decided whether to reuse a fact by comparing Journey indexes (`papers_dirty_at`, `reference_stale_at = max(…)`, `note_only_at`, a positional retry window, a six-way `rerun_agent`). Nothing recorded *why* a fact was re-derived, and Gate 1 compiled the proposal twice to learn its plan digest.
- **Duplicated once-only events.** On a GPU retry Stage 2 appended `PreparedReferenceReused` again, and `FastqInputsStaged` again because its `reused` flag flipped from false to true.

## Decision

1. **The run assembly travels with the plan.** `ApprovedExecutionPlan.run_assembly` (`accession`, `paired_accession`, `assembly_name`) is copied from the verified Stage 1 `ReferenceSelection` and carried into `VerifiedExecutionOutputs`. Validators require `accession == reference_genome`. Stage 3 has no reference port. A stated name counts as the run's assembly only if its `assembly_key` equals the run's NCBI name. Even then the claim must pass the same checks, including REF on the run FASTA. Any other name is `unresolvable`.
2. **A statement is a claim.** Each Stage 3 target, whether from a paper or a researcher, is a `Claim` recorded in a `ClaimRecorded` event. Its `claim_id` digests the claim kind and the stated `TargetSite`, so the same statement is one claim however often it is restated. S3 file checksums are not claims; they stay in Stage 2 (ADR 0002).
3. **Checks run in batches.** A checker answers N claims in one `CheckBatchRan` event (`method`, `call_id`, one `CheckAnswer` per claim). Each answer carries:
   - `outcome`: `pass`, `conflict`, `unresolvable` or `not_applicable`;
   - closed `DifferenceCode`s;
   - a note that states both values when they differ;
   - a `RunPlacement`, allowed only on `pass`.

   The checkers are:
   - `researcher_approved`: the researcher's current decision on the target. A `pass` names the Gate decision that approved it. A `not_applicable` answer with a closed `removed` reason (`dropped_at_gate2`, `replaced_at_gate2`) names the Gate 2 decision that removed it. It never affects the verdict;
   - `dbsnp_current`: follows merges and places an rsID-only claim; reports `rsid_merged`, `rsid_withdrawn`, `merge_cycle` and `multiple_placements`;
   - `rsid_vs_coords`: stated coordinates against the rsID's record. On the run it reports `position_moved` or `rsid_differs`. On another assembly it translates through the rsID's allele index (`assembly_differs`);
   - `assembly_on_run`: coordinates without an rsID count only when stated on `run_assembly`. Any other assembly is `unresolvable` with `assembly_differs`;
   - `spdi_on_run`;
   - `ref_on_run_fasta`: reads the bases with NCBI `fetch_reference_span`, where EVA aliases map header contigs to RefSeq accessions.

   A record never replaces the claim: a stated REF or ALT the rsID's record contradicts is a `conflict` (`rsid_differs`), and a stated contig must be the translated allele's chromosome. Each stated allele needs positive evidence: a record allele that is missing (`None`, which the port allows) is never agreement. On the run, a missing REF is checked on the run FASTA, and a missing ALT is `unresolvable`. Across assemblies, both the stated-assembly allele and the run allele must carry the stated REF and ALT, else `unresolvable`. A provider fault is `unresolvable` and is never covered by another source or candidate (no EVA fallback after a dbSNP fault, no SPDI pass with an unread equivalents set). SPDI uniqueness compares whole variants, so two alleles at one locus are `multiple_placements`. A differing assembly without a successful rsID translation is `unresolvable` (Q2).

   An unstated ALT is never picked either (owner decision H1): an rsID-only claim on a record with several ALTs at its locus is placed with `alt = None` and `record_alts` copied from the record. An ALT call there is observed as the new status `ambiguous_finding` (concordance `ambiguous`), presenting the record's ALTs beside the call; a hom-ref call stays `reference_confirmed`. `ambiguous_finding` is named to cover any confident call that cannot be tied to one expected allele, and it opens Gate 2 by default.

   An unstated REF is never filled in from the FASTA. The check adds a note saying which base the run sequence has. At most one `CheckBatchRan` is recorded per `(method, claim_id)`, with two exceptions. A researcher's `retry_targets` re-runs only the unresolvable answers, plus the REF check behind any placing check that re-ran. `researcher_approved` is answered again whenever the researcher's decision on the claim changes (a Gate 2 removal, or approval by a later decision); the card shows the latest answer, and the Journey keeps every earlier one.
4. **The verdict is derived, never stored.** `derive_verdict` is the only rule:
   - any `conflict` → `conflicted`;
   - otherwise, a placing pass whose REF the run sequence confirmed → `verified`;
   - otherwise, any `unresolvable` answer → `unresolvable`;
   - otherwise → `stated`.

   `require_usable` is the single fail-closed gate, and it is executable. `normalized_from_card` takes a verified card's placement only through it (a verified card without a placement is refused). The observer reads the granted locus (`NormalizedTarget.locus`) and never re-derives it. Every other row has `status = None`, shows its stated values for display only, and is never observed.
5. **One read model.** `EvidenceIndex.from_events` rebuilds every `VariantCard` in one pass. A card holds pointers to its claim and check items, the verdict and placement derived from them, and per check the outcome, codes and note. Stage 3 and Gate 2 read cards, or rows projected from them; the report joins each row to its card by `claim_id` (ADR 0005). None re-derives evidence. Each card check keeps the answer's `evidence_event_id`, so a `researcher_approved` check names the decision that approved its target.
6. **One row key.** A row's key is its `ObservationStatus` when verified. Otherwise it is the verdict (`stated`, `conflicted`, `unresolvable`), so F1's `(verdict, status)` pair collapses to one `RowKey`. Gate 2 groups unverified rows by `(verdict, differences)` as `unverified_groups`. `gate2_trigger_keys` is the sparse trigger policy.
7. **Rejected targets are enforced in code.** A paper target rejected at Gate 1 stays out of the default list even if the reader extracts it again. Only the researcher's own `targets` amendment can bring it back.
8. **Derived facts name their inputs.** `PaperTargetsExtracted`, `ReferenceSelected`, `ExecutionProposalCompiled` and `InvestigationDraftBuilt` record `inputs_digest: {input name: digest}` and `stale_reason`.
   - A fact is reused only while every digest is unchanged. Otherwise it is re-derived, and its `stale_reason` names the decision or input that changed.
   - Decisions are tracked by event id, never by Journey position. A Stage 3 table records the `retry_decision_ids` it applied.
   - The investigation draft digests each row's key by `claim_id`, so a dropped row carries forward and a changed or added row re-runs the agent. Before it re-runs, the newest draft of the same run whose `inputs_digest` matches exactly (an amend that was reverted) is carried instead, against that draft's own table.
   - Gate 1 reads `execution_plan_digest` before compiling, so the proposal is compiled once.
   - `JourneyFeed` items expose `stale_reason`.
9. **Stage 2 once-only steps are keyed.** `_Chain.append_once(type, payload, step_key="receipt_key")` skips an event whose step key is already recorded, so a retry never duplicates `PreparedReferenceReused` or `FastqInputsStaged`. Durable step orchestration stays with Phase 6 (`#8`).

## Consequences

- An unverified placement cannot reach the gVCF observer, and each check is visible in the Journey and the feed (`Recorded N claim(s)`, `Checked N claim(s) with <method>`).
- The report reads `VariantCard`s and groups unverified rows like `unverified_groups` (ADR 0005). Its claim sentences cover every `RowKey`, including `stated`, `conflicted` and `unresolvable`.
- A withdrawn or merged-into-many rsID is now `conflicted`, not unresolved, so `drop_all_unresolved` does not drop it. The researcher acts on its group by name.
- The REF check costs one NCBI span fetch per placed claim. It runs in parallel, at most `lookups_in_flight` at a time, under the transport's NCBI rate budget.
- **No compatibility with Journeys from before `#22` (owner decision Q3 A).** A plan without `run_assembly`, or a fact without `inputs_digest`, fails validation or is re-derived. Dev Journeys are re-run.
- **Deferred:** an OpenRefine-style `act_on_group` tool (tail rows still go to the existing Stage 3 agent and Gate 2), and a generic Journey invariant checker (each live-run bug gets one red test instead).

## Further notes

- **Donor ADR 0049** (code copies, the model decides, code checks membership): kept "a model-named value is checked by membership in what its source returned". The verdict is computed by code from recorded answers, and no model writes it. The donor's value-guard table and per-surface word lists are dropped.
- **Donor ADR 0034** (correlated tool execution preserves domain truth): kept "a tool success is not evidence until its call, result and artifact are linked". Each `CheckAnswer` points at its batch through `Pointer(event_id, index)`, and `researcher_approved` points at its decision through `evidence_event_id`. The donor's per-surface admission and return-binding protocol is not ported.
- The `DifferenceCode` list extends donor `snp_card.py` `SourceDifference`. The donor's four codes (`rsid_merged`, `rsid_differs`, `assembly_differs`, `position_moved`) are kept, and `rsid_withdrawn`, `ref_mismatch`, `multiple_placements` and `merge_cycle` are added.
- Proven offline by:
  - `test_target_stated_on_an_unverified_assembly_name_fails_closed`
  - `test_prepared_reference_reuse_is_recorded_once_across_a_retry`
  - `test_cpu_failure_retry_skips_staged_upload_branch_and_records_failure_pointer` (`FastqInputsStaged` once)
  - `test_batch_checkers_fail_closed_on_record_states_ref_and_spdi_matches`
  - `test_gate2_dp_gq_reclassifies_in_memory_and_scopes_drop_add_retry` (one batch per `(method, claim_id)`, +1 on retry)
  - `test_gate1_reject_passes_rejected_facts_to_both_agents_and_never_loops_back` (rejected targets, `stale_reason`)
  - `test_journey_feed_classifies_levels_phase_needs_you_and_you_deterministically` (`stale_reason` in the feed)
