# Domain contracts

The domain defines the facts a Journey can record. It uses no other TraceOme package (enforced by `import-linter`). [Ports](ports.py) describe the I/O that workflows can request; the engine and adapters implement them.

```mermaid
flowchart TB
    subgraph Domain["domain/ (pure leaf — zero internal imports)"]
        V["vocab.py · faults.py · contracts.py"]
        H["handoffs.py · execution.py · observations.py · report.py"]
        R["events.py · review.py · evidence.py · provenance.py"]
        P["ports.py (narrow I/O protocols)"]
    end
    Engine["engine/"] -->|implements store & CAS| P
    Adapters["adapters/"] -->|implements cloud, NCBI, EVA, pysam, LLM| P
    Workflows["workflows/"] -->|produces & verifies| H
    Agents["agents/"] -->|records attempts| R
```

| Decision | Where to look |
| --- | --- |
| What can cross a stage boundary | [Handoffs](handoffs.py), [execution values](execution.py), [proposal](proposal.py), [observations](observations.py), [report](report.py) |
| What makes two records equal | [Canonical values and digests](contracts.py), [immutable containers](immutable.py), [events and pointers](events.py) |
| Who can answer a question | [Review subjects](review_subjects.py), [decisions and receipts](review.py), [item trace](item_trace.py) |
| What the agent received or used | [Briefs](brief.py), [usage, digest lines and researcher questions](agent.py), [ordered attempts and accepted results](agent_records.py) |
| What supports a statement | [Evidence](evidence.py), [source membership](grounding.py), [assembly names](assembly_names.py), [provenance](provenance.py) |
| Which values are allowed | [Vocabulary](vocab.py) and [fault reactions](faults.py) |

The [architecture guide](../../../docs/architecture.md) connects these values to writers and readers. The [architecture tests](../../../tests/architecture/test_invariants.py) check model ownership and validation.
