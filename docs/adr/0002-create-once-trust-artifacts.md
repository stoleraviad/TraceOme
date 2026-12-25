# ADR 0002 — Create Once, Trust Artifacts

- **Status:** Accepted
- **Date:** 2026-12-02
- **Context:** Adapting donor ADR 0029 ("create once, trust artifacts") to TraceOme's local CAS, S3 Checksum of Record, composite CRC32C, and read-only cross-run discovery.

## Context & Problem

Integrity checks that run on every use cost real time and memory without making anything safer.
Reopening a Journey re-hashed every referenced artifact (≈1 GB of FASTQ per run). Stage 2 copied
researcher FASTQs into the local CAS and could fall back to reading a whole FASTQ into RAM
(`get_bytes`) before uploading. Chunk sizes and cache limits were hard-coded in several modules.
Donor ADR 0029 already settled the rule: prove content once where it is created or moved, then trust it.

## Decision

1. **Checksum of Record — prove at creation and at each transfer, once.**
   - Each storage boundary has one Checksum of Record, checked once on our own transfer:
     - **Local CAS:** SHA-256 (`put_bytes`/`put_file` hash while writing; the first time an existing artifact is referenced by an event appended to a Journey, it is stream-verified once). CRC32C is never a CAS address.
     - **S3 transit & object storage:** full CRC32C (`put_bytes`/`put_file` send CRC32C + `checksum-crc32c-full` metadata; `get_file` verifies whole-object `crc32c_full`, or streams `PartNumber=1..N` to verify per-part + composite `crc32c_composite` on in-place multipart objects lacking `checksum-crc32c-full` metadata while computing `crc32c_full`). Copies keep the source identity. Reading back a written destination just to re-check it is not allowed.
     - **Public upstream publishers (NCBI/Galaxy):** MD5 only where the publisher provides one.
   - The check is recorded per object on its card ([ADR 0007](0007-tagged-provenance.md)): `crc32c_full`, `crc32c_composite`, `sha256`, `receipt_trusted`, or `byte_count_only` (when an object carries no CRC32C). The worker records `WorkerReceipt.inputs_verified[{key, byte_count, crc32c_full}]` and whole-object full CRC32C on every output (`.tbi` stays single-part with full CRC32C).
   - FASTQ inputs: intake records the observed identity (local `stat` size + mtime, or S3 `HEAD` size + CRC32C + ETag). Stage 2 compares that identity once at the upload/copy edge.
2. **Trust ordinary use (metadata HEADs allowed; never re-hash bytes).**
   - Reopening a Journey checks only that each referenced artifact is still a regular file of the recorded size (`lstat`). It does not re-hash.
   - Reusing a receipt-listed object (prepared reference, staged inputs) never re-reads or re-hashes its bytes. Stage 2's verification entry points (`verify_attempt_receipt`, `verify_prepared_reference_receipt`, `verify_reuse_receipt` in `workflows/execution/verification.py`) perform metadata-only S3 `HEAD` checks on the receipt and each listed object (confirming byte count and CRC32C still match the receipt), and Stage 3 performs one `HEAD` + one verified download of the small `.tbi` index per run.
   - Cross-run lookup requires an explicit trusted source. When enabled, Stage 1 verifies prepared references through the same receipt checks as Stage 2. It binds the prepared receipt digest, bucket and prefix to approval. A changed or missing approved receipt stops reuse before a new job can be submitted. A fresh verified GPU run
     writes `stage2-reuse/<stage2_reuse_key>.json` once. The key covers the FASTQ intake identities, the
     reference and prebuilt index, and the output flags, but not the worker image. Gate 1 offers that
     pointer and approval binds it through `plan_digest`. Stage 2 then re-verifies the origin receipt
     (byte count + CRC32C per output, origin run and plan ids) before it trusts it, and a missing or
     changed origin pauses Stage 2 for review instead of recomputing.
   - Automatic BioNeb discovery (`interfaces/bioneb_adoption.py`) is strictly read-only — it never writes receipts or pointers into the bucket. Legacy BioNeb eval outputs carry no CRC32C and are never rewritten to add one. Discovery translates the original manifest and worker receipt in memory, checking each output against BioNeb's own SHA-256 metadata and the store's full-object checksum (CRC64NVME or CRC32). Approval binds the manifest and translated receipt digests, including the original output checksums. The approved germline recipe is accepted with the default output options and the original sample disclosed. The recorded reference and FASTQ command arguments must match their manifest input paths, with all sidecars beside the same FASTA. Each reference object must match the corresponding Galaxy source and size, and the FAI digest must equal that of the Galaxy FAI checked against NCBI. Only on that cross-run reuse does Stage 2 accept an output without CRC32C, and Stage 3 re-hashes the downloaded `.tbi` index (`sha256`). Fresh runs and same-run reuse stay CRC32C-only.
   - This does not promise to catch silent out-of-band changes by the trusted owner or provider.
3. **Uncached `get_bytes` reads stay verified; cache cap stays bounded.** `ArtifactStore.get_bytes` verifies length and SHA-256 on every uncached read regardless of size. `ArtifactIOPolicy.max_cacheable_bytes` (default 16 MiB) caps only what the store retains in its in-memory LRU cache so small JSON documents, papers and receipts stay fast without pinning large payloads in RAM.
4. **One policy.** `traceome.domain.contracts.ArtifactIOPolicy` (`copy_chunk_bytes`,
   `worker_stream_chunk_bytes`, `cache_limit`, `max_cacheable_bytes`) is the single source.
   `LocalFileStore(policy=...)`, `engine.persistence`, `adapters.policies` and `workflows.policies`
   all import the same `ARTIFACT_IO_POLICY`.
5. **No local copy of researcher bulk inputs.** FASTQs are a local path or an `s3://` URI. Stage 2 streams
   local files straight to S3. Same-bucket S3 inputs are used in place. Cross-bucket inputs are copied
   server-side.

## Consequences

- Journey open is O(number of artifacts) `lstat` calls instead of O(total bytes) hashing.
- Changing an artifact on disk without changing its size goes unnoticed at open. A later small
  `get_bytes` read or the next transfer edge still catches it.
- Changed inputs need a new admission (a new `RunRequest` identity). They are never silently re-adopted.
- ADR 0017 collision checks and lost-response reconciliation at creation stay in place. They protect
  creation; they do not re-verify content for consumers.
