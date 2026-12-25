"""The approved reference preparation route and the files that determine its identity."""

from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, model_validator

from traceome.domain.contracts import (
    Digest,
    JsonTuple,
    OneLine,
    StrictFrozenContract,
)

IndexRoute = Literal["prepared", "galaxy", "build"]

GALAXY_FILES = {
    "genomic_fasta": "",
    "fasta_fai": ".fai",
    "bwa_amb": ".amb",
    "bwa_ann": ".ann",
    "bwa_bwt": ".bwt",
    "bwa_pac": ".pac",
    "bwa_sa": ".sa",
}
GALAXY_SUFFIXES = tuple(GALAXY_FILES.values())


GalaxyMiss = Literal["no_catalogue_match", "contig_mismatch", "missing_file"]


class GalaxyFile(StrictFrozenContract):
    url: OneLine
    byte_count: StrictInt = Field(gt=0)
    md5: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")] | None = None


class PrebuiltGalaxyManifest(StrictFrozenContract):
    kind: Literal["galaxy"] = "galaxy"
    rationale: OneLine
    accession: Annotated[str, Field(pattern=r"^GC[AF]_[0-9]{9}\.[0-9]+$")]
    fai_sha256: Digest
    files: JsonTuple[GalaxyFile]

    @model_validator(mode="after")
    def _complete_bundle(self) -> Self:
        if len(self.files) != len(GALAXY_SUFFIXES):
            raise ValueError("Galaxy requires a FASTA, FAI and all five BWA files")
        for item, suffix in zip(self.files, GALAXY_SUFFIXES, strict=True):
            if not item.url.endswith(f"/{self.accession}.fa{suffix}"):
                raise ValueError("Galaxy files must share the exact assembly and suffix order")
        return self


class BuildFromFasta(StrictFrozenContract):
    kind: Literal["build"] = "build"
    rationale: OneLine


class ReusePreparedS3Index(StrictFrozenContract):
    kind: Literal["prepared"] = "prepared"
    rationale: OneLine
    bucket: OneLine
    prefix: OneLine
    receipt_digest: Digest
    galaxy: PrebuiltGalaxyManifest | None = None


IndexSource = Annotated[
    ReusePreparedS3Index | PrebuiltGalaxyManifest | BuildFromFasta,
    Field(discriminator="kind"),
]
