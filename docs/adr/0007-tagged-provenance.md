# ADR 0007 — Tagged Provenance

- **Status:** Accepted
- **Date:** 2026-12-05
- **Context:** Issue `#25` (F4 of `#19`), the post-mortem of live run m19. The frozen contract is a comment on `#25`. This ADR sharpens ADR 0003's PROSE rule and ADR 0002's trust rule into one pattern.

## Context & Problem

The m19 run reached a correct table and a wrong page. Each fault had the same shape: something the researcher saw did not say where it came from or how it was checked.

- **Agent prose in fact slots.** The Stage 3 agent's section rationale said "meeting DP>=10 and GQ>=20" for rows at DP 5. The report printed it as the group caption, and the explainer copied it into its group line. The cards were right; the caption was the agent's.
- **Agent prose as a gate reason.** The model returned `needs_researcher_review=false` with `review_reason="None"`. The stage wrote `agent_review_reason or <summary>`, so the researcher saw a Gate 2 whose reason read "None".
- **Unrecorded checks.** In-place FASTQs with only a composite CRC were checked by byte count alone, and nothing recorded that. htslib downloaded the remote `.tbi` into each call folder without any check.
- **Silent telemetry.** Journey events and S3 calls did not reach the trace, so the Logfire view of Stage 2 was one opaque block.

## Decision

1. **Code writes every fact.** A review's `reason`, a report group's caption and the explainer's group lines are rendered by code from recorded facts. A caption is the fixed claim sentence (`claim_for`) plus the rows' facts: count, genotype counts, DP and GQ ranges. An exception's fact line decodes each GT slot against REF and the ALTs and says whether the expected ALT is in the called genotype (`exception_facts`, #56 F27), so the explainer never decodes GT. It says so only when the record's REF matches the expected REF (case-insensitive), and says "is NOT" only when every GT slot was called and the row is not `no_coverage` (a GQ 0 call must never read as absence, ADR 0051); a record anchored on another REF (for example a multiallelic record trimmed differently) gets no membership line. The Stage 3 agent's `get_target_detail` shows the flanking records nearest the target with a `PacketCut` (#56); the observation table keeps every one. The Stage 3 agent no longer writes a section rationale (`group_rows_by_filter` has no such argument).
2. **Agent text is a typed, tagged `AgentNote`.** `domain/provenance.py`'s `AgentNote(role, text, run_event_id)` is the one carrier of agent words that reach a researcher.
   - `ReviewRequest.agent_notes` carries them on every review in every stage: an agent pause (what it found and its blocker, or its conflict and question), Gate 1 (the paper reader's and reference planner's rationales), Gate 2 (the investigation agent's review reason and each flag as `<target>: <reason>`) and Gate 3 (the explainer's code-resolved `{highlight}` references from `ExplainerPacket`).
   - Stored agent words are typed too: a flag reason is `FlaggedTarget.note` in the findings and `ReportEntryFact.agent_note` on the report row; the investigation summary is `InvestigationFindings.summary` and `ReportSections.investigation_summary`. A carried draft keeps the note of the run that wrote it.
   - The journey feed and the report's Key Decision Flow show each note as `Agent note (<role>): …`, read from those records; a flag on a report row and the explainer's exception notes and conclusion are labelled the same way. The feed shows agent prose only from those notes. Recorded tool inputs appear as `key=value` arguments. The feed excludes all `NoteText` arguments (#59).
   - A fresh run of a role, the report explainer included, is shown its earlier notes from this Journey; a `continue` resumes its own transcript, which holds them (#57).
3. **A broken rule is a fault, routed like any other.** `note_problem` refuses an empty or placeholder note (`"tbd"`, `"..."`, …). An optional field of an `LlmOutputContract` reads a null-like text (`"None"`, `"null"`, `"n/a"`, …) as no value instead (`MaybeOneLine`, `MaybeNoteText`; #56), and the investigation agent asks for review only by setting `review_reason`, so the two can never disagree. Every model-facing note field and tool argument is typed `NoteText` (planning rationales, `report_stuck`, `ask_researcher`, `flag_for_researcher_review`), and the investigation and explainer validators apply the same rule, so a bad note is a validation retry (`ModelRetry`), never a silent drop. When the retry budget is spent, the run fails as `FaultClass="semantic"` and the role's `FailurePolicy.semantic_route` decides: a code-reasoned review, or a stop. There is no new failure module, and nothing parses prose for numbers.
4. **Every trusted object has a derived `ArtifactCard`.** The events that move or reuse an object record one line per object: the action (`created`, `reused`, `staged_in_place`, `copied`, `downloaded`), the `IntegrityCheck` (`byte_count_only`, `crc32c_full`, `sha256`, `receipt_trusted`), who ran it (`worker` or `host`) and the object's identity.
   - `ArtifactIndex.from_events` rebuilds every card in one pass, keyed by the object's location, like `EvidenceIndex`. Cards are never stored.
   - For a worker input, the tag is the check the worker was told to run: a successful job proves it passed. An in-place input with only a composite CRC is honestly `byte_count_only`.
   - The report lists the cards in an Artifacts section.
5. **Stage 3 reads a verified local index.** The gVCF index is read once per run through the storage port; its bytes must match the byte count and whole-object CRC32C of its Stage 2 proof, and it is then placed in the run's biotools folder. A remote gVCF with no index proof, or an index proof with no whole-object CRC32C, is refused before any native call. The one exception is a read-only discovered BioNeb index ([ADR 0002](0002-create-once-trust-artifacts.md)): its proof carries SHA-256 instead, and Stage 3 re-hashes the downloaded bytes against it (`check="sha256"`). bcftools gets `s3://….g.vcf.gz##idx##<local .tbi>`, so htslib streams only the gVCF ranges it needs and never fetches an index itself. The htslib S3 environment comes from `NebiusConfig.htslib_s3_env()`, beside `create_nebius_s3_client`; its keys are within `ALLOWED_S3_ENV_KEYS`, and its values live only in the subprocess environment.
6. **The trace mirrors the Journey.** `JourneyStore.append` emits one log per event with allowlisted scalars only (type, id, journey, a few payload fields), never the payload; each of those fields keeps only a value from its closed vocabulary (`TRACE_PAYLOAD_CODES`). Every S3 call is one content-free span, body read included, with its operation, byte counts and outcome — never bucket names, object keys, secrets or presigned URLs.

## Consequences

- A researcher can tell, for every sentence and every object, whether code or an agent wrote it and which check gated it.
- A model that keeps writing placeholders costs a retry, then a review with a code reason; it can no longer blank a gate.
- Report captions are terser than agent prose: they restate recorded facts only. Interpretation stays with the researcher (ADR 0005).

## Further notes

- Builds on ADR 0003 (CLOSED / MEMBERSHIP / PROSE): PROSE is now always an `AgentNote` and never fills a fact slot.
- Builds on ADR 0002 (create once, trust artifacts): the trust rule stays; what changes is that each object's check is recorded, so "trusted" says how.
- Builds on ADR 0004's derived-card pattern: `ArtifactCard` mirrors `VariantCard`.
- Proven offline by the `#25` tests named after each m19 bug: `test_agent_placeholder_review_reason_never_becomes_a_gate_reason`, `test_report_captions_and_explainer_group_lines_are_written_by_code`, `test_amend_then_revert_reuses_the_same_run_draft`, `test_in_place_composite_only_fastq_is_tagged_byte_count_only`, `test_stage3_reads_a_verified_local_index_and_streams_the_gvcf`, `test_s3_calls_and_journey_appends_reach_the_trace_without_secrets`. Review round 1 added `test_stage3_refuses_an_unverifiable_index`, `test_placeholder_pause_note_is_retried_never_shown` and `test_planning_rationale_placeholder_fails_output_validation`.
