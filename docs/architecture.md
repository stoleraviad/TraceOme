# TraceOme architecture

TraceOme preserves a researcher's question, the work Astra did, the decisions the researcher made and the evidence for each finding or omission. Each run has an ordered Journey. The CLI, API and web workspace read that record.

**Code is the memory.** This guide points to the places that own a decision. Check the current types, writers, readers and tests before changing it. The [ADRs](adr/) explain earlier choices, and [Getting Started](getting-started.md) walks through the product.

## Where to change a decision

| If you want to change | Start here | Check the result here |
| --- | --- | --- |
| What the researcher can amend | [Gate amendments](../src/traceome/workflows/amendments.py) | [Review subjects](../src/traceome/domain/review_subjects.py) and [review tests](../tests/unit/test_review_subjects.py) |
| How a recorded answer changes the Journey | [Review transitions](../src/traceome/domain/review.py) and [review writes](../src/traceome/engine/review.py) and [Journey feed](../src/traceome/workflows/journey_feed.py) | [Full and incremental feed tests](../tests/unit/test_workflows_journey_feed.py) |
| How a label or edit selects a claim | [Selection](../src/traceome/workflows/selection/) | [Planning](../tests/unit/test_workflows_planning.py) and [investigation](../tests/unit/test_workflows_investigation.py) |
| What makes two plans or reusable outputs equivalent | [Plan identity and review terms](../src/traceome/workflows/selection/plan.py) | [Approved handoffs](../src/traceome/domain/handoffs.py) |
| Which work a retry can reuse | [Planning records](../src/traceome/domain/proposal.py) and [execution receipts](../src/traceome/workflows/execution_receipts.py) | [Execution](../tests/unit/test_workflows_execution.py) and [restart tests](../tests/unit/test_workflows_recovery.py) |
| When Astra must pause or can retry | [Loop policy](../src/traceome/agents/loop_policy.py) and [fault reactions](../src/traceome/domain/faults.py) | [Runtime](../tests/unit/test_agents_runtime.py) and [replay](../tests/unit/test_agent_records.py) |
| How Astra checks a group for exceptions | [Comparison choices](../src/traceome/workflows/evidence/comparisons.py) and [final flags](../src/traceome/workflows/evidence/record.py) | [Group membership tests](../tests/unit/test_fact_references.py) and [investigation retries](../tests/unit/test_workflows_investigation.py) |
| How Astra selects values in a note | [Fact references](../src/traceome/workflows/evidence/references.py) and [saved notes](../src/traceome/domain/provenance.py) | [Field and scope tests](../tests/unit/test_fact_references.py) and [publication checks](../tests/unit/test_publication_reader.py) |
| Which evidence supports an observation | [Observation model](../src/traceome/domain/observations.py) and [investigation record](../src/traceome/workflows/evidence/record.py) | [Investigation receipts](../src/traceome/workflows/evidence/receipts.py) |
| What a published report can contain | [Report basis](../src/traceome/workflows/reporting/basis.py) and [preferences](../src/traceome/workflows/reporting/preferences.py) | [Publication reader tests](../tests/unit/test_publication_reader.py) |
| What a historical reader can see | [Journey view](../src/traceome/interfaces/journey.py), [snapshot kernel](../src/traceome/workflows/read_models/snapshot.py) and [queries](../src/traceome/interfaces/queries.py) | [Workspace tests](../tests/unit/test_journey_workspace.py) |

## Four stage handoffs

The [coordinator](../src/traceome/workflows/coordinator.py) advances a run. Each stage returns `StageCompleted`, `StagePausedForReview` or `StageStopped`. The [handoff contracts](../src/traceome/domain/handoffs.py) define the values that cross a stage boundary.

```mermaid
sequenceDiagram
    actor R as Researcher
    participant W as Workflows (Stages 1–4)
    participant J as Journey & ReviewEngine
    participant GPU as Parabricks H100 (Stage 2)

    R->>W: RunRequest (question, FASTQs, targets/paper)
    W->>J: Stage 1 · Planning (ref, targets, reuse, cost)
    J-->>R: Gate 1 · Execution Plan (bound to canonical digest)
    R->>J: Approve or Amend exact digest
    J->>W: ApprovedExecutionPlan + TargetList

    W->>GPU: Stage 2 · Submit worker job (no LLM imports)
    GPU-->>W: BAM + gVCF + WorkerReceipt
    W->>J: Verify CRC32C / SHA-256 → VerifiedExecutionOutputs

    W->>J: Stage 3 · Investigation (pysam gVCF + EVA/NCBI)
    opt Conflict, ambiguity, or researcher pause
        J-->>R: Gate 2 · Review conflicts / steering question
        R->>J: Approve or Amend selection
    end
    J->>W: InvestigationOutcome

    W->>J: Stage 4 · Freeze report basis + labelled prose
    J-->>R: Gate 3 · Frozen Draft (bound to exact digest)
    R->>J: Approve publication
    J-->>R: GroundedReport + read-only Explore
```

| Stage | Input | Result |
| --- | --- | --- |
| [Planning](../src/traceome/workflows/planning/) | `RunRequest`, inputs and any amendments | Gate 1 approves an `ApprovedExecutionPlan` and a `TargetList`. |
| [Execution](../src/traceome/workflows/execution/) | Approved plan | `VerifiedExecutionOutputs` bind the outputs to the plan. |
| [Investigation](../src/traceome/workflows/investigation/) | Verified outputs and target list | `InvestigationOutcome` identifies the table and accepted findings. Gate 2 opens on request or when policy requires it. |
| [Reporting](../src/traceome/workflows/reporting/) | Investigation outcome | Gate 3 approves the `GroundedReport` and the choice to include or omit an explanation. |

### Selection and reviews

Read each Journey event with its contract or a typed view of the fields you need. The [run configuration](../src/traceome/domain/handoffs.py) sets the mode for the service, SQLite summaries and the feed. SQLite can rebuild its views from the Journey. The [trace logger](../src/traceome/observability.py) filters diagnostic codes and the reuse flag. These values do not control a run.

[Paper evidence](../src/traceome/workflows/papers.py) keeps the site quote and any separate assembly witness. Gate 1 shows both. The saved label identifies the cited subject or coordinate. Planning and report verification require the whole subject, coordinate and any written REF and ALT together. A quote cut just before the alleles is incomplete. Ambiguous pairings require a narrower quote or separate proposals. A conflict between recognizable builds requires an unambiguous site line or an unstated build. The researcher still decides whether the paper supports the proposed association.

[ReviewEngine](../src/traceome/engine/review.py), the [feed](../src/traceome/workflows/journey_feed.py) and [milestones](../src/traceome/workflows/milestones.py) apply the same review transitions. Each recorded answer must match the request, parent, basis, legal action and destination. A replay of the same decision returns its receipt. A different decision for an answered request is a conflict. Each stage checks the facts behind a receipt before it acts. A continuation must match the saved pause and the question the researcher saw. Sending the run back to an earlier stage withdraws its previous approval.

- **Gate 1.** [Scope](../src/traceome/workflows/selection/scope.py) preserves the original prompt and reads an edit against the labels the researcher saw. [Selectors](../src/traceome/domain/steering.py) preserve contig case, including when a researcher corrects a name. If one edit replaces papers and supplies targets, the explicit targets apply. New proposals merge execution changes with the reviewed settings. Use `reset_execution_choices` to start over. Earlier proposals retain replacement semantics. [Review verification](../src/traceome/workflows/selection/review.py) checks the complete proposal against its sources.
- **Gate 2.** [Selection edits](../src/traceome/workflows/selection/edits.py) apply to the originating table and bind Gate 2 steering questions (`QuestionRound`) to their decision and claim. An ambiguous label requires a displayed ID. Removing and later restoring a claim requires a new inclusion decision. A reply can explain a finding. It cannot change the observation.
- **Gate 3.** Excluding a row changes the report selection. The earlier investigation remains available. The [report reader](../src/traceome/workflows/reporting/reader.py) checks the frozen selection, saved artifacts, writer or skip, actual review and publication path, distinguishing saved facts from a complete publication. A restart repeats these checks before it publishes.

[Execution](../src/traceome/workflows/execution/stage.py) (with [preflight](../src/traceome/workflows/execution/preflight.py) and [monitoring](../src/traceome/workflows/execution/monitoring.py)) verifies an approved reuse source without preparing a destination bucket or resolving worker credentials. A missing or changed source stops reuse. For a new job, [input checks](../src/traceome/workflows/execution/staging.py) verify a saved staging receipt before dispatch. [JobHistory](../src/traceome/workflows/execution_receipts.py) binds an attempt to its worker identity and recorded timing through restart.

A [follow-up](../src/traceome/workflows/read_models/follow_up.py) starts a new request linked to a published parent. The parent retains its original decisions and approvals.

## Package dependencies

The [import contracts and Ruff rules](../pyproject.toml) and [architecture tests](../tests/architecture/test_invariants.py) state the checks that run in CI. Use the public interface of each stage from outside that stage.

- [Domain](../src/traceome/domain/) owns values, vocabularies, validation and ports. It has no application dependencies.
- [Engine](../src/traceome/engine/) owns persistence and review transitions. [Agents](../src/traceome/agents/) owns the generic model loop. [Adapters](../src/traceome/adapters/) implement external I/O.
- [Workflows](../src/traceome/workflows/) use the ports and shared decision code. The four stages do not import each other's private modules.
- [Read models](../src/traceome/workflows/read_models/) assemble the [JourneySnapshot kernel](../src/traceome/workflows/read_models/snapshot.py), closing reports, follow-up options, item traces, question history, brief history, actuals and SQLite projections. The [Journey feed](../src/traceome/workflows/journey_feed.py) also supplies the report appendix. Keeping it below reporting lets the report use the same descriptions as the browser.
- [Interfaces](../src/traceome/interfaces/) connect the runtime and expose commands and views. [RunService](../src/traceome/interfaces/service.py) drives lifecycle mutations and delegates read projections to [RunQueryService](../src/traceome/interfaces/queries.py). The web process uses [one HTTP and SSE client](../src/traceome/interfaces/web/client.py) to reach the control plane, split cleanly into stateless HTMX [pages](../src/traceome/interfaces/web/pages/) (zero NiceGUI imports) and NiceGUI [controls](../src/traceome/interfaces/web/controls/).

Python callers can start each stage through its package and open runs through [RunService](../src/traceome/interfaces/service.py). The [API package](../src/traceome/interfaces/api/) exposes `create_app` and `background_server`. Import [wire types](../src/traceome/interfaces/api/models.py), [runner types](../src/traceome/interfaces/api/runner.py) and individual providers from their defining modules. This lets the worker and read-only views load without the model runtime.

## From a recorded attempt to a finding

[Briefing](../src/traceome/workflows/briefing.py) selects evidence for a fresh agent request. The Journey records its cutoff, digest and sources. The [brief reader](../src/traceome/workflows/read_models/brief_log.py) checks them against the recorded decisions. A continuation uses the paused transcript and the researcher's answer. An amendment starts fresh work.

[AgentAttempt](../src/traceome/agents/attempt.py) advances after each acknowledged write. [Agent records](../src/traceome/domain/agent_records.py) bind starts, model turns, retries, tool calls and outcomes to an attempt. Each researcher question must be the only call on its turn. The reply returns to that call alone. Usage distinguishes scripted requests, reported amounts and missing measurements. Full replay and incremental feed updates use `advance_agent`. A cut-off reply can use tokens and still require a retry of the same request. A missing finish leaves the recorded spend visible. [Checkpoints](../src/traceome/agents/outcomes.py) can recover accepted output only for the same work. [Guards and ToolLedger](../src/traceome/agents/guards.py) detect repeated calls and a lack of progress.

[Investigation queries](../src/traceome/workflows/investigation/table_query.py) use the same typed filters for grouping and paging. Pydantic AI exposes each field to the model. Journey receipts keep those fields for replay. Pages retain the query and sort order. Inspection counts include records omitted when the table was built.

[Evidence](../src/traceome/domain/evidence.py) keeps a claim's verdict separate from the observation made at a verified location. An unresolved claim stays visible. Use `TargetPosition.locus` for file reads and `position_label` to distinguish stated positions from verified coordinates. [Observation](../src/traceome/workflows/investigation/observer.py) distinguishes an exact record, a reference block, an earlier overlapping record and a missing record. Only a record’s first position supplies its explicit REF. File ALTs must differ from REF, including when the letter case differs. A fresh reader [checks the chosen record](../src/traceome/workflows/evidence/facts.py) against the retained records. For position-only requests, the [table reader](../src/traceome/workflows/evidence/record.py) compares an explicit file REF with the run sequence known at that table’s event. The [observation table](../src/traceome/domain/observations.py) and report metadata identify the selected file column when known. Their rows keep file GT, DP, GQ, ordered AD bins and MIN_DP when available. A read split requires the two identified, measured bins of a diploid REF and requested ALT call. DP supplies no split. The [investigation policy](../src/traceome/workflows/policies.py) owns thresholds and review triggers.

The [investigation](../src/traceome/workflows/evidence/facts.py) records findings before Gate 2. Each [finding](../src/traceome/domain/observations.py) identifies its supporting items. A row can support more than one finding. Check recorded depth and genotype quality independently of the allele result. Keep a missing record, a record without a usable call, a missing measurement and a measured zero distinct. The investigator can select [references](../src/traceome/workflows/evidence/references.py) such as `{item.coverage}` and `{item.genotype_quality}` as a whole flag reason. Code supplies the field label. A separate comment cannot interpolate a measurement. A new table produces new findings. Earlier notes stay with their original table. A carried grouping keeps the original request from Astra for Gate 2 review until the researcher decides on the revised findings.

[Recorded comparisons](../src/traceome/workflows/evidence/comparisons.py) use the same checks at investigation and publication. The investigator can request a source grouping. A grouping uses one varying, repeated field before the cited value on aligned lines from one source. The quoted label describes a field. It does not prove a relationship. An ambiguous or incomplete mapping leaves the question open. The recorded choice binds the source event, field number and mapping from claim to label. A tab separates fields in tabular text. Exclusions filter that original mapping. A new source, column or claim needs a new choice. The reader checks the resulting groups again. The writer can select those references. The code report retains them even if the writer skips them. The item references `{item.source}` and `{item.evidence}` keep a current source separate from the file fields or the recorded reason an item could not be checked.

The investigator loads `reply_evidence` only for Gate 2 item questions. [One checked page](../src/traceome/workflows/evidence/references.py) supplies the sample, source, file fields and limits for that claim. The investigator selects whole statements and an answer status. The [receipt reader](../src/traceome/workflows/evidence/receipts.py) checks that the page was delivered before that answer. An unknown, superseded or unread claim cannot supply a reply. A partial or unresolved answer stays visible. Older free-text replies cannot serve as evidence under this contract.

The [code-generated report](../src/traceome/workflows/reporting/basis.py) preserves the question, presents source text alongside file fields and leaves interpretation to the researcher. An exact source span identifies the supplied text. It does not verify a scientific claim. [Selection review](../src/traceome/workflows/selection/review.py) traces each replacement through its decision. A superseded target's paper line remains history. It cannot supply evidence for the new target. Exclusions remove rows from findings. Keep the investigator’s summary and flag notes with the review in the Journey. The report records the human decisions, links to the original events, and presents the saved measurements and findings. A missing record and a record with no usable call can share an internal status. Use the record kind and file fields to distinguish them. [Search and filters](../src/traceome/workflows/reporting/reader.py) apply to the entire included selection before paging.

A researcher can propose a comparison at Gate 3. The [decision](../src/traceome/domain/comparison.py) names the question, included targets, one or two rules and an optional assertion. For each minimum, keep the recorded value, set a nonnegative integer or switch it off. The [calculation](../src/traceome/workflows/comparison.py) retains ties, missing data, definite and unresolved membership and possible counts. A claim has a definite answer only when every attainable outcome agrees. The [review history](../src/traceome/workflows/reporting/preferences.py) binds the proposal to the displayed evidence and original minima. An edit can expire the result. The [reader](../src/traceome/workflows/reporting/reader.py) reconstructs the proposal from the decisions before the freeze and recalculates it from the table on approval and restart.

The [optional writer](../src/traceome/workflows/reporting/agents.py) chooses up to five complete facts in presentation order. A reference such as `{finding.low_depth}` displays the statement and its count across included items. The writer can select individual examples only from its recorded sample. A review flag does not change a measurement. Code resolves and checks the references again on reopening. The table stays complete if the writer selects nothing, fails or is disabled.

The [report packet](../src/traceome/workflows/reporting/packet.py) owns the available choices and coverage summary. The writer has no lookup tools. An accepted choice records the basis, detailed examples and selected statements. The [post-run reader](../src/traceome/workflows/exploration/evidence.py) can query the complete selection after verification. Both paths leave the reviewed report unchanged.

Genotypes use the native VCF representation. It retains allele order, missing slots and phase distinctions, and may omit a redundant leading separator. The [file GT and support checks](../src/traceome/workflows/evidence/facts.py) answer separate questions. A named allele can appear in GT even when FILTER, sample FT, a low block minimum or inadequate DP or GQ prevent a supported call. A reference block reports indices across its span. The file gives an explicit REF only at the start. At an interior site the named-ALT comparison stays unresolved. File DP and GQ describe the block. A measured zero stays separate from a missing value. A new minimum reclassifies the recorded rows without requesting new measurements.

[InvestigationHistory](../src/traceome/workflows/evidence/receipts.py) associates each table, draft and review with its recorded inputs. A carried flag follows its original claim across row renumbering. A changed table leaves the agent’s earlier words on the original draft. The report and the [item trace](../src/traceome/workflows/read_models/item_trace.py) share the verified attempts within one read. Only attempts finished before the freeze can supply a draft's evidence. A later explanation has its own checks. [Coverage](../src/traceome/workflows/reporting/packet.py) records which entries the explainer could see. [Provenance](../src/traceome/domain/provenance.py) distinguishes model notes from recorded facts.

## Reading and recovering a Journey

[Journal checks](../src/traceome/engine/journal.py) apply to file and SQLite stores. The [run repository](../src/traceome/interfaces/repository.py) selects the backend. Each [snapshot](../src/traceome/interfaces/snapshot.py) binds the milestones, evidence, reports and traces to one admitted event prefix. The replay length can extend past that prefix. Both stores derive every card from the admitted claims and checks. The [evidence index](../src/traceome/domain/evidence.py) accepts a batch only after every claim it answers has been recorded. Older SQLite evidence tables are left in place and ignored. Only run listings and the activity feed have persistent projections. [SQLite projections](../src/traceome/workflows/read_models/projections.py) own their schema versions and rebuild rules. An incompatible cursor can be rebuilt from a valid Journey. A changed event contract can require a fresh development run.

[Local artifacts](../src/traceome/engine/cas.py) use SHA-256 identities. Reopening a Journey checks file metadata. Reading uncached bytes checks length and digest. The cache can return bytes already verified by that store. Large cloud transfers use the recorded checks in [storage](../src/traceome/adapters/nebius/storage.py), including CRC32C where available.

[Run executors](../src/traceome/interfaces/api/runner.py) own dispatch, subscriber notices and shutdown. The [DBOS executor](../src/traceome/interfaces/api/dbos_runner.py) recovers workflows for the matching application version. The Journey contract suffix separates this build from older executors with the same package version. The first server records its database filename in `traceome-dbos.sqlite.lock`. Keep the lock and its workflow database together with the Journey data. The server and CLI both refuse to resume if the bound database is missing or `TRACEOME_DBOS_DB_FILENAME` differs. Restore the complete directory from the same backup. Finish pending workflows with the original build. Under the run lock, every writer checks [durable ownership](../src/traceome/interfaces/durable.py), including the CLI while the server is down. Readers remain available.

[Fault review](../src/traceome/workflows/fault_review.py) maps failures to the available actions. A run can end at any stage. Its [closing report](../src/traceome/workflows/read_models/closing.py) shows the reason, Run Path and evidence recorded by that point. If a revisit stops before a new table, only retained claims keep their earlier measurements and limits. The report identifies removals and missing observations. A checked comparison from a current draft remains unapproved.

### Browser and API

The [browser listener](../src/traceome/interfaces/listener.py) defaults to a loopback peer and host. A non-loopback bind requires `--trusted-ingress` and an upstream that authenticates the operator. Use a narrow proxy address or network. The `private-bridge` option assumes an isolated container network and restricted host publishing. The socket peer determines access. Forwarded headers do not expand the network. The API has its own bearer token. Treat the browser as a single-operator client.

Submit CLI decisions with the displayed `--request` ID or use the interactive review. The browser keeps a pending edit when a refresh arrives. A revised request needs a new decision. Approval of Gate 3 also requires the complete draft to load and match its artifact reference.


- `/` lists runs. [The workspace](../src/traceome/interfaces/web/pages/workspace.py) at `/workspace/{run_id}` shows the initial request, decisions and evidence. `/controls` opens the NiceGUI launcher, active reviews and detailed inspectors.
- The [control plane](../src/traceome/interfaces/api/app.py) accepts an inclusive event position on `GET /runs/{run_id}/journey?through=N`. It rebuilds that prefix before it expands a stage. A search, page or selected item keeps the visible position. Follow returns to the latest view.
- `/trace` and `/trace/questions` under a run read the current selection. They reject `through`. The [report browser](../src/traceome/interfaces/web/pages/findings.py) and [entry query](../src/traceome/domain/publication.py) identify a selected edition. A stale review link cannot approve a replacement request. Browser searches use POST. Links retain exact filters, the claim and the edition. They omit free-text search and its page offset.
- Post-run chat at `/workspace/{run_id}/explore` opens only for a published or stopped run. `GET` and `POST /runs/{run_id}/exploration` use the same [report verification](../src/traceome/interfaces/snapshot.py) as the report view. The [projection](../src/traceome/workflows/read_models/exploration.py) binds the run, head, mode and available evidence to a revision. Each question reopens that revision.
- The [reader](../src/traceome/workflows/exploration/agents.py) has no stage access or write port. It can select [evidence cards](../src/traceome/workflows/exploration/evidence.py) issued during this question. The cards carry the observations, calculations and links. Each selected card must have reached the model on an earlier turn. A chained calculation uses the complete named group from the first selection or the latest calculation. A later lookup cannot replace this scope. The displayed scope includes those steps. The server records no chat events. The browser keeps the conversation in session storage for this run and revision.

### Execution and external services

[Runtime assembly](../src/traceome/interfaces/runtime.py) selects offline or live dependencies. The [HTTP transport](../src/traceome/adapters/http.py) charges attempts to shared [rate budgets](../src/traceome/adapters/policies.py). [Spans](../src/traceome/observability.py) record start and end times. [Actuals](../src/traceome/workflows/read_models/run_actuals.py) include failed jobs and use recorded rates to estimate cost.

[Output options](../src/traceome/domain/execution.py) bind the same optional files at estimation, review, reuse and dispatch. Each index role must point to its sibling of the prepared FASTA. Each requested result must match its role and file name. GPU capacity affects plan identity. The reusable output key omits capacity. [Index source](../src/traceome/domain/index_source.py) identifies the preparation route. [Assembly checks](../src/traceome/domain/assembly_names.py) compare contigs for both the Galaxy adapter and imported results. The proposal pins the complete worker receipt digest. [Execution verification](../src/traceome/workflows/execution/verification.py) checks the source, ordered inputs, output roles and objects again before reuse. An older protocol has a separate storage prefix.

[Job history](../src/traceome/workflows/execution_receipts.py) records the approved request before dispatch and the provider job ID after acknowledgement. Recovery without an ID can only look up the matching name and specification. If no match is visible, the run pauses and costs stay uncertain. Each provider ID belongs to one named attempt. A worker upload alone cannot establish job completion or duration. After a terminal failure a researcher-approved retry writes to a separate output prefix. Fresh and resumed transfers preserve the approved whole-object CRC32C when available.

Worker requests and receipts use [schema 3](../src/traceome/workflows/execution/models.py). Deploy a matching worker image before real execution. Schema 2 cannot prove the ordered inputs and requested outputs. Old staged paper IDs require a fresh upload under the full content digest. New investigation tables require `record-v2`. Use the original build for unversioned tables and earlier experimental formats. A fresh run leaves the old evidence intact.

[Worker startup](../src/traceome/interfaces/worker.py) wires external access. [Worker execution](../src/traceome/workflows/execution/worker.py) controls subprocesses and writes receipts. [Failure classification](../src/traceome/workflows/execution/job_failure.py) determines what the researcher sees. Retrying keeps the approved plan. Changing capacity requires a new review. Only the [maintenance command](../src/traceome/interfaces/reaper.py) wires [destructive adapters](../src/traceome/adapters/nebius/reaper.py).

For operational checks and local workflows, see [Getting Started](getting-started.md) and [Development](development.md).
