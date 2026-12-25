"""Shared persistence & event-validation exception hierarchy for ``traceome.engine``."""


class JourneyValidationError(ValueError):
    """Raised when a Journey log, artifact, or candidate append violates structural invariants."""


class JourneyChanged(JourneyValidationError):
    """The append-only prefix changed between deciding what to write and taking the writer lock."""


class JourneyAlreadyExists(JourneyChanged):
    """Two launches tried to publish the same Journey."""


class EventValidationError(JourneyValidationError):
    """Raised when an injected ``EventValidator`` refuses a candidate append before writing."""

    def __init__(self, validator_name: str, event_type: str, reason: str) -> None:
        super().__init__(f"{event_type} refused by {validator_name}: {reason}")
        self.validator_name = validator_name
        self.event_type = event_type
        self.reason = reason
