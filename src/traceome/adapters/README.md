# External adapters (hexagonal boundaries)

Adapters implement the narrow [domain ports](../domain/ports.py) at every external boundary. They may import `domain` and `settings`, and are forbidden from importing `engine`, `agents`, `workflows`, or `interfaces` (enforced by `import-linter`).

```mermaid
flowchart LR
    Ports["domain/ports.py<br/>(narrow protocols)"]
    subgraph Live["Live adapters"]
        Neb["nebius/<br/>H100 Jobs · S3 · Prices · Secrets"]
        Bio["ncbi/ · eva.py · galaxy.py · papers.py"]
        Tools["biotools/<br/>pysam · bcftools · tabix"]
        LLM["llm.py<br/>Token Factory / OpenAI"]
    end
    subgraph Offline["Offline / Demo"]
        Fakes["fakes.py<br/>in-memory ports"]
    end
    Ports -.-> Live
    Ports -.-> Offline
```

| Boundary | Modules | Responsibility |
| --- | --- | --- |
| **Nebius AI Cloud** | [nebius/](nebius/) (`jobs.py`, `storage.py`, `buckets.py`, `prices.py`, `secrets.py`, `reaper.py`, `cli.py`) | H100 Parabricks job submission/monitoring, S3 object storage, pricing snapshots, SecretStash credentials, orphan cleanup |
| **NCBI** | [ncbi/](ncbi/) (`reference.py`, `assembly_report.py`, `variants.py`) | Taxonomy, reference genome metadata, assembly reports, dbSNP/Variation Services lookups |
| **EVA & Galaxy** | [eva.py](eva.py), [galaxy.py](galaxy.py) | European Variation Archive variant lookups; prebuilt Galaxy reference index discovery |
| **Bioinformatics tools** | [biotools/](biotools/) (`adapter.py`, `vcf_index.py`, `entry.py`) | Local `pysam` / `bcftools` gVCF queries, bgzip/tabix indexing, and native contig/sequence inspection |
| **Literature** | [papers.py](papers.py) | Paper PDF / Europe PMC text extraction |
| **LLMs** | [llm.py](llm.py) | OpenAI-compatible model factory (Nebius Token Factory / OpenAI) |
| **HTTP, retry & integrity** | [http.py](http.py), [retry.py](retry.py), [policies.py](policies.py), [checksums.py](checksums.py), [transfer.py](transfer.py), [identifiers.py](identifiers.py) | Bounded HTTP client, retry policies, CRC32C/SHA-256 verification, and canonical identifier normalization |
| **In-memory fakes** | [fakes.py](fakes.py) | Deterministic in-memory implementations of every port for offline tests and the Zero-GPU demo runner |
