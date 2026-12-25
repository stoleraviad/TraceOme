# ADR 0005 — Honest Report Basis and Presentation

- **Status:** Accepted
- **Date:** 2026-12-04
- **Context:** Issue `#23` (F3 of `#19`). The frozen contract is a comment on `#23`. This ADR ports donor ADRs 0038 (*Exact authority and an honest report basis*) and 0051 (*The app presents, the researcher interprets*).

## Context & Problem

The report is where the researcher learns what the run did, so it has to be exactly what was approved and complete for someone who did not watch the run. Before `#23` it was neither:

- **The approval did not cover the page.** The Gate 3 `basis_digest` was a hand-picked dict that left out the investigation summary, run metadata, execution provenance and the inline entries. The page could change while its digest stayed the same (the strict xfail `test_report_digest_covers_every_published_section`).
- **The report re-parsed loose JSON.** Rows were rebuilt from untyped `findings` dicts and table JSON. The report never read the `VariantCard` (ADR 0004), and an unknown key fell back to a default.
- **Invented provenance.** A row with no paper citation was attributed to `researcher`, whoever stated it.
- **Silent loss.** Nothing checked that every observed target reached the report, and targets the researcher dropped at Gate 2 vanished from it.

## Decision

1. **Exact authority.** An approval binds the exact digest of the object the reviewer saw. No other channel widens it, and approval never establishes scientific truth: verdicts are derived from checks (ADR 0004), not from a click.
2. **One typed basis, one digest.** `domain/report.py`'s `ReportSections` is the single source of everything a `GroundedReport` publishes.
   - `report_basis_digest(sections, evidence_pointers, citations)` covers every published field. The only exceptions are the two artifact pointers in `POINTER_FIELDS`: they are minted per freeze, and their content is covered by `entries_digest` and `journey_log_digest`.
   - `FrozenReportBasis` and `GroundedReport` refuse a `basis_digest` that does not cover their sections. `report_id` is derived from the digest.
3. **The report is a reader.** Stage 3's output is a typed handoff in `domain/observations.py`: `InvestigationTable` (stored once as an artifact) and `InvestigationFindings` on `InvestigationOutcome`.
   - Each report row is `VariantCard ⨝ ObservedTargetRow ⨝ section`, joined by `claim_id`.
   - The verdict and difference codes come off the card, built from the evidence as it stood when the table was recorded. The observation comes off the typed row, and the section off the findings.
   - Nothing is re-derived or defaulted. A row whose verdict disagrees with its card, or that has no recorded claim, is a fault.
4. **Conservation.** At freeze, every row of the observed table is placed exactly once (a group or a flag), the findings name no other row, and no unreported target still has a row.
   - **The report reads the researcher's decisions off the cards.** Stage 3 records each claim's current decision as its latest `researcher_approved` answer (ADR 0004): approved by a gate, or `removed` by a Gate 2 decision with its reason. The report never re-reads an amendment.
   - **The approved universe is closed.** Every Gate 1 target and every claim a card shows decided is accounted for. An approved claim has exactly one row. A removed claim has exactly one unreported record, whose reason and decision match the card. A row whose card shows no approval, and an unreported record its card does not show, are faults.
   - Gate 3 exclusions are kept as audited records.
   - Targets removed at Gate 2 are listed as unreported, keyed by `claim_id`, with a closed `UnreportedReason` (`dropped_at_gate2`, `replaced_at_gate2`) and the decision's event id. A replacement that re-states the same site keeps its claim and is not unreported. A replacement that would duplicate a kept target's label is refused as an invalid amendment and asked again. Rejected work stays visible without being presented as a finding.
   - Any break stops the stage (`StageStopped`, invariant `ADR-0005`). It is never published.
5. **Present every item, green or red.** The report has three blocks:
   - **Verified:** rows grouped by observation status.
   - **Not verified:** rows grouped by `(verdict, differences)`, the shape of Gate 2's `unverified_groups`. Each shows its check notes and the Gate 2 decision that accepted it.
   - **Flagged:** rows the investigation agent flagged for review.

   Every row carries:
   - who stated it (`asserted_by`: the numbered paper(s), else `researcher` or `database` from `TargetSite.source`);
   - who approved it (`approved_by`: the `researcher_approved` check's `evidence_event_id` on the card);
   - one fixed claim sentence per `RowKey`.

   A limited result (`low_confidence`, `no_coverage`, `ambiguous_finding`) is presented with its status, never hidden, ranked away or judged. The app observes and tags; the researcher interprets. A paper's findings are shown as the paper's, with verbatim quotes.
6. **Explanation is separate and bounded.** One `report_explainer` run reads the bounded `ExplainerPacket` (totals, groups, findings, comparisons and budgeted exception rows). Rather than writing free-text prose, the writer selects up to five complete `{highlight}` reference keys offered by the packet in presentation order; invalid keys are refused with `ModelRetry`. Code resolves every selected reference into its exact recorded statement and tags it as an `AgentNote` (ADR 0007).

   The `ExplanatorySynthesis` is a separate artifact bound to the basis digest. It never adds a fact, and its failure leaves the deterministic report intact (facts-only).
7. **One owner per view.** `JourneyFeed` owns the process view (the report's Key Decision Flow is taken from it). The report basis owns the per-target entries. A rendering (markdown, Gate 3 subject, later the API or GUI) shows the owner's items as given and re-counts, re-words or re-groups nothing.

## Consequences

- What the researcher approves at Gate 3 is exactly what is published, and the published object checks it.
- Phase 5 (`#7`) reads typed `ReportSections`: verified and unverified rows, unreported and excluded targets, and approval provenance.
- Stage 3 carries its findings, reuses observed rows across a Gate 2 amend, and digests the draft's inputs by `claim_id`, not by label. A replacement that keeps a label but changes the site is a new claim and is observed afresh.
- **The report is an extract.** It reads what the stages recorded and re-derives none of it. If a stage's own record needs strengthening, that is logged as a gap on the stage, not patched in the report. Known gap: whether Stage 3 read a Gate 2 amendment's selectors correctly is checked only by Stage 3's own tests; the report trusts the card.
- **No compatibility with Journeys recorded before `#23`** (the standing rule of `#21` and `#22`). An untyped `findings` or `structured_sections` payload fails validation, and dev Journeys are re-run.
- **Deferred:** the donor's rule that a GUI only reflects the CLI's JSON belongs to the Phase 5 API and GUI (`#7`). The prose extractor registry (S8-E) stays deferred.

## Further notes

- **Donor ADR 0038:** kept exact authority, "approval never fabricates truth", a frozen basis that accounts for rejections and exclusions, and an explanation that preserves the deterministic report. Dropped the donor's `Qualification` records and accounting-by-event-digest machinery: the typed rows, `UnreportedTarget` and the one digest cover them.
- **Donor ADR 0051:** kept "observe and present, never interpret", tags instead of verdicts, papers as the paper's, and one owner per view. The GUI rule is deferred to `#7`.
- Proven offline by:
  - `test_report_digest_covers_every_published_section` (every field but `POINTER_FIELDS`)
  - `test_outputs_investigation_and_grounded_report_bindings` (a digest that does not cover the page is refused)
  - `test_report_conservation_stops_instead_of_publishing` (placement, the approved universe, and a real Gate 2 decision cited for a removal it never made)
  - `test_gate2_removed_targets_are_accounted_not_reported`
  - `test_stage3_per_target_lookup_fault_isolation_non_sticky_amend_and_claim_check` (Gate 2 drops recorded as unreported)
  - `test_gate2_dp_gq_reclassifies_in_memory_and_scopes_drop_add_retry` (a same-label replacement is a new claim, observed afresh; removals are written on the cards; a replacement duplicating a kept label is refused, one replacing a bulk-dropped label is not; a claim dropped and added back is re-approved on its card with no stale removal note)
  - `test_target_dropped_before_any_placement_is_recorded_on_its_card_and_conserved` (a removal before any claim was placed)
  - `test_report_rows_render_green_red_and_flagged_blocks_read_off_their_cards` (cards as of the table; one verdict with two code sets is two groups)
  - `test_rp3_explainer_covers_groups_exceptions_and_one_conclusion_with_retries` (two same-verdict groups keep their own members)
  - `test_full_4stage_e2e_happy_path_and_gate3_replan_reuses_gvcf` (rows read off cards end to end)
