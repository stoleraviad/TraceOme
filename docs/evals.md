# Evaluation Results & Re-Run Plan

TraceOme treats evaluation as **evidence review of recorded Journeys**, assisted by automated checks. Every number below distinguishes the **earlier BioNeb prototype build** from the **current TraceOme v0.8.0 modular-monolith build**.

---

## 1. Historical planning ladder (earlier BioNeb prototype build)

The BioNeb evaluation ledger recorded **50 planning attempts across 21 commits**, of which **48** produced SHA-256 verified score files (two L2 attempts had no score file: one execution failure, one unreadable).

> **Automated checker diagnostics only.** These percentages measure what the automated planning script marked as passing on the earlier BioNeb build—not general scientific accuracy, and not v0.8.0 scores. Independent evidence reviews caught cases where a script-passing run still had a headline attribution error or where one L3 mistake was penalized under two rules.

| Difficulty level | Prompt guidance | Hard planning gates passed | All planning questions (incl. graded) | Review topics matched (where scored) |
| :--- | :--- | ---: | ---: | ---: |
| **L2** | Bare identifiers, neutral wording | **21 / 22 (95.5%)** | 11 / 22 (50.0%) | 13 / 18 (72.2%) |
| **L3** | Named assembly / gene to resolve | **11 / 15 (73.3%)** | 3 / 15 (20.0%) | 5 / 15 (33.3%) |
| **L4** | Ambiguous / open clarification | **1 / 1** *(single observation)* | 1 / 1 | 1 / 1 |
| **L5** | Paper-driven / free-form | **6 / 10 (60.0%)** | 6 / 10 (60.0%) | *not scored* |

*Notes:* All 10 L5 attempts were tagged `clean`, whereas only 7 of 15 L3 attempts were `clean`, and L5 did not run the review-topic set check (`B-REVIEWS-RAISED`). Do not compare raw all-question percentages directly across levels without controlling for case mix.

---

## 2. Hackathon prototype E2E parity ([`hackathon-submission`](https://github.com/stoleraviad/TraceOme/tree/hackathon-submission))

End-to-end development runs on human GIAB `HG001` in the earlier hackathon prototype:

| Metric | Recorded value |
| :--- | :--- |
| Targets requested → work items | 24 requested rsIDs → 29 work items (`17` observed, `6` not carried, `6` no VCF record) |
| Planted invalid inputs | 2 / 2 (nonexistent & incompatible rsID) reported `unresolved`, 0 invented findings |
| Model swap parity (Qwen3.5-397B ↔ NVIDIA Nemotron 3.5 Super VL) | **29 / 29 (100%)** identical findings; identical VCF record for record |
| Nemotron run telemetry | 145 requests (100% HTTP 200), 1,834 Journey facts, 337 re-verified files |

---

## 3. Current v0.8.0 baseline & multi-species re-run plan

### Current v0.8.0 verified baseline
- **Bundled recorded live run (`celegans-m19b`):** *C. elegans* `WBcel235` (`SRR7145496`), **49 targets**, **1,691 gVCF records** (`16` variant present, `15` low confidence, `9` reference confirmed, `6` no coverage, `3` different allele/anomaly), replayed end-to-end offline by the [Zero-GPU demo runner](../src/traceome/interfaces/README.md).
- **Automated software verification:** **206** Python modules, **1,708** tests (`1,617` fast offline + `85` tail edge-case + `6` opt-in live smoke), **28** `import-linter` layer contracts.

### Planned v0.8.0 evaluation re-runs

To benchmark v0.8.0 cleanly against the multi-species corpus without repeating unnecessary GPU spend, re-runs are structured in three waves:

| Wave | Scope | Scenarios | GPU cost | What it verifies |
| :--- | :--- | :--- | :--- | :--- |
| **Wave A · Planning** | Stage 1 → unanswered Gate 1 | 7 core cases (`s1` pig, `s2` HG002, `s5` *C. elegans*, `s7` rice GenBank-only, `s12` HG005, `s16` dog, `s20` *B. subtilis*) | `$0` | Bare ID retention, GenBank-only retention, haploid handling, L3 name resolution, zero fabricated rsIDs |
| **Wave B · E2E Reuse** | Stages 1 → 4 via `--reuse` | 6 multi-species scenarios with verified gVCFs (`s5` *C. elegans*, `s11` *Drosophila*, `s7` rice, `s15` HG001 WES, `s26` sorghum, `s2` HG002) | `$0` | Cross-run verification, Stage 3 gVCF observation & Gate 2 conflicts, Stage 4 `GroundedReport` & Explore, `traceome demo record` |
| **Wave C · Fresh H100** | Full fresh Stage 2 GPU runs | `s20` (*B. subtilis* haploid) & `s12` (HG005 `ALDH2 rs671` / `snp24`) | Paid H100 | End-to-end Parabricks 4.8 worker v3, haploid calling, and explicit refusal of legacy reuse under strict reference identity rules |

Every wave scores `JourneySnapshot` and `GroundedReport` outputs with an automated checker **and** pairs flagged or passing runs with an independent evidence review of the recorded Journey.
