"""Values shared by the agent runtime, researcher review and Journey projections."""

from typing import Literal

from pydantic import Field, StrictInt

from traceome.domain.contracts import Digest, OneLine, StrictFrozenContract, Text

ProgressMode = Literal["result", "state_epoch"]
"""``result`` (default): a never-seen result fingerprint is progress.
``state_epoch`` (opt-in): only a mutating call that changed the agent's working state is progress."""


class ItemProgress(StrictFrozenContract):
    """One tool call's item and the state that would justify revisiting it."""

    item_id: OneLine
    label: OneLine
    state_digest: Digest


class AgentUsageSummary(StrictFrozenContract):
    """Token and turn accounting captured from one agent run."""

    requests: StrictInt = Field(default=0, ge=0)
    unmeasured_requests: StrictInt = Field(default=0, ge=0, exclude_if=lambda n: n == 0)
    tool_calls: StrictInt = Field(default=0, ge=0)
    input_tokens: StrictInt = Field(default=0, ge=0)
    output_tokens: StrictInt = Field(default=0, ge=0)


class DigestLine(StrictFrozenContract):
    """One code-built line of the journey digest (consecutive identical calls collapse)."""

    request_number: StrictInt = Field(ge=0)
    tool_name: OneLine
    args: OneLine
    status: OneLine
    note: OneLine | None = None
    """Diagnostic copied from ``ToolCallRecorded``; ``None`` when the call recorded none."""
    times: StrictInt = Field(default=1, ge=1)

    def format_line(self) -> str:
        repeat = f" (x{self.times})" if self.times > 1 else ""
        tail = f" — {self.note}" if self.note else ""
        return (
            f"#{self.request_number} {self.tool_name}({self.args}) -> {self.status}{repeat}{tail}"
        )


class ResearcherQuestion(StrictFrozenContract):
    """One intent question an agent asks through ``ask_researcher`` (donor shape)."""

    found_so_far: Text
    conflict: Text
    question: Text
