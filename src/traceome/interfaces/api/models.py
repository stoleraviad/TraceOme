"""Define the HTTP and event-stream contracts shared by the server and browser."""

import re
from typing import Annotated, Final, Literal, Self
from urllib.parse import urlencode

from pydantic import Field, StrictInt, model_validator

from traceome.domain.contracts import (
    Digest,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
    canonical_uuid,
)
from traceome.domain.exploration import ReaderUsage
from traceome.domain.handoffs import ReviewCheckpoint, TargetHintTuple
from traceome.domain.publication import (
    FindingFilters,
    PageLimit,
    PageOffset,
    PageSearch,
    ReportEntryQuery,
)
from traceome.interfaces.commands import (
    ReviewDecisionFields,
    RunServiceErrorCode,
    RunStatusView,
    ScenarioName,
    SubmitReviewCommand,
)
from traceome.interfaces.journey import JourneyExpansion


class TraceParams(StrictFrozenContract):
    anchor_id: Uuid | None = None
    claim_id: Digest | None = None


class _PageOptions(FindingFilters):
    """Shared GET parameters for the browser and control plane."""

    basis_digest: Digest | None = None
    offset: PageOffset = Field(default=0, strict=False)
    limit: PageLimit = Field(default=25, strict=False)
    search: PageSearch = ""

    @property
    def filters(self) -> FindingFilters:
        return FindingFilters.model_validate(
            self.model_dump(include=set(FindingFilters.model_fields))
        )


class ReportEntryParams(_PageOptions):
    anchor_id: Uuid

    def browser_path(self, run_id: str) -> str:
        """A relative link keeps server addresses and access credentials out of the selection."""
        query = urlencode(
            self.model_dump(
                exclude_defaults=True, exclude={"search", "offset"} if self.search else None
            )
        )
        return f"/reports/{canonical_uuid(run_id)}?{query}"


class JourneyParams(_PageOptions):
    """Select at most one detail view from the same snapshot as the Journey."""

    through: int | None = Field(default=None, strict=False)
    expand: JourneyExpansion | None = None
    focus: Uuid | None = None
    anchor_id: Uuid | None = None

    @model_validator(mode="after")
    def _pinned_selection(self) -> Self:
        if self.anchor_id:
            if self.expand != "reporting":
                raise ValueError("Select reporting to request a report page")
        elif self.model_dump(include=set(_PageOptions.model_fields), exclude_defaults=True):
            raise ValueError("Filtered pages require an exact report or review")
        return self

    def page_query(self) -> ReportEntryQuery | None:
        if self.anchor_id is None:
            return None
        return ReportEntryQuery(
            anchor_id=self.anchor_id,
            offset=self.offset,
            limit=self.limit,
            search=self.search.strip(),
            filters=self.filters,
        )


class HealthView(StrictFrozenContract):
    """Liveness check response."""

    status: Literal["ok"] = "ok"
    version: OneLine


class ErrorResponse(StrictFrozenContract):
    """Uniform machine-readable error envelope matching CLI ``--json``."""

    error: RunServiceErrorCode
    detail: Text
    reader_usage: ReaderUsage | None = Field(default=None, exclude_if=lambda v: v is None)


UPLOAD_ID_RE: Final = re.compile(r"[0-9a-f]{64}-[A-Za-z0-9._-]+")
"""Content digest of the uploaded paper."""

UploadId = Annotated[OneLine, Field(pattern=f"^{UPLOAD_ID_RE.pattern}$")]


class PaperUploadView(StrictFrozenContract):
    """Metadata returned by ``POST /uploads/papers`` for use in ``StartRunCommand.paper_paths``."""

    upload_id: UploadId
    filename: OneLine
    media_type: OneLine
    byte_count: StrictInt = Field(ge=1)
    sha256: Digest


class StartDemoRunBody(StrictFrozenContract):
    """Optional overrides for ``POST /runs/demo`` (``RunService.demo_command`` fills the rest from
    the recorded scenario, default ``RunOptions.default_demo_scenario``)."""

    intent_id: Uuid | None = None
    scenario: ScenarioName | None = None
    reuse: bool = False
    sample_id: OneLine | None = None
    review_checkpoint: ReviewCheckpoint | None = None
    research_question: Text | None = None
    paper_paths: OneLineTuple = ()
    target_hints: TargetHintTuple | None = None
    requested_by: OneLine | None = None


class ReviewDecisionBody(ReviewDecisionFields):
    """Path-scoped body for ``POST /runs/{run_id}/reviews`` (``SubmitReviewCommand`` minus ``run_id``)."""

    def to_command(self, run_id: str) -> SubmitReviewCommand:
        return SubmitReviewCommand(
            run_id=run_id,
            request_event_id=self.request_event_id,
            action=self.action,
            payload=self.payload,
            reason=self.reason,
            decided_by=self.decided_by,
        )


class RunStatusEvent(StrictFrozenContract):
    """SSE ``status`` payload emitted on subscription, lifecycle transitions, or completion."""

    status: RunStatusView | None = None
    active: bool
    error: Text | None = None
