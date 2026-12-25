"""Boundary and internal contracts for Stage 3 (``workflows.investigation``)."""

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import (
    model_validator,
)

from traceome.agents.loop_agent import AgentModel
from traceome.domain.contracts import (
    Digest,
    OneLine,
    OneLineTuple,
    Text,
)
from traceome.domain.grounding import CitedTuple
from traceome.domain.observations import (
    DifferenceTuple,
    TargetPosition,
)
from traceome.domain.ports import (
    ArtifactStore,
    BioToolsPort,
    ObjectStorePort,
    PaperSourcePort,
    VariantSourcePort,
)
from traceome.workflows.policies import INVESTIGATION_POLICY, InvestigationPolicy


class NormalizedTarget(TargetPosition):
    """A stated target with an optional verified placement for reading the run file."""

    target_id: OneLine
    label: OneLine
    gene: OneLine | None = None
    change: OneLine | None = None
    ref: OneLine | None = None
    alt: OneLine | None = None
    reference_bases: OneLine | None = None
    spdi: OneLine | None = None
    record_alts: OneLineTuple = ()
    """Source alternatives retained when the claim leaves the allele unspecified."""
    claim_id: Digest
    differences: DifferenceTuple = ()
    note: Text | None = None
    translation_note: Text | None = None
    citations: CitedTuple = ()

    @model_validator(mode="after")
    def _verified_has_a_locus(self) -> "NormalizedTarget":
        if self.verdict == "verified" and (self.contig is None or self.position is None):
            raise ValueError("a verified target carries the run placement's contig and position")
        return self


@dataclass(frozen=True, slots=True)
class InvestigationDeps:
    """Least-privilege ports injected into Stage 3 (NEVER holds ``ComputeJobPort``!)."""

    biotools: BioToolsPort
    variants: VariantSourcePort
    artifacts: ArtifactStore
    storage: ObjectStorePort | None = None
    papers: PaperSourcePort | None = None
    model: AgentModel = None
    s3_env: Mapping[str, str] | None = None
    policy: InvestigationPolicy = INVESTIGATION_POLICY
