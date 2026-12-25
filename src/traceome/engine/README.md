# Journey storage and review

The engine records events, stores artifacts and applies review decisions. The application supplies the validators that understand stages. The [import contracts](../../../pyproject.toml) isolate the engine from workflow, delivery, agent and adapter code.

```mermaid
sequenceDiagram
    participant Stage as Workflow Stage
    participant Rev as ReviewEngine (review.py)
    participant J as Journal (journal.py)
    participant Store as SQLite / JSONL + CAS
    actor R as Researcher

    Stage->>Rev: open review request (subject + canonical basis digest)
    Rev->>J: validate parents & refs
    J->>Store: atomic append (create-once, SHA-256 CAS)
    Store-->>R: show exact proposal & digest

    R->>Rev: submit decision (request_id, basis_digest, action)
    alt digest & request match
        Rev->>J: append ReviewDecisionRecorded + update milestones
        J->>Store: commit transaction
        Store-->>Stage: receipt (authorized to advance)
    else stale digest or conflicting repeat
        Rev-->>R: ReviewDecisionRefused (conflict — nothing mutated)
    end
```

## Follow a write

1. [Journal](journal.py) constructs the event and checks its parents, references and registered validators. It also computes bundle identity for both stores.
2. [File storage](store.py) checks the current journal before it appends. [SQLite storage](sqlite_store.py) uses transactions. A failed read rolls back. A read transaction cannot turn into a write transaction.
3. [Persistence](persistence.py) supplies durable writes, create-once publication and reads that refuse symlinks. [Artifact storage](cas.py) shares those operations across both stores. Reopen checks metadata. An uncached content read checks size and SHA-256.

## Follow a review

[ReviewEngine](review.py) records a request or decision. The same transition updates the full review history and the workflow milestones. A decision must identify the request and the reviewed basis. A repeated decision must agree with the recorded JSON. See the [domain values](../domain/review.py) for the possible outcomes and [errors](errors.py) for storage failures.
