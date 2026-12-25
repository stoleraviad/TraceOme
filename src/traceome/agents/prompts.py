"""Single-active prompt loading with strict placeholder validation and SHA-256 provenance."""

from pathlib import Path
from string import Formatter

from pydantic import Field, StrictStr, ValidationError

from traceome.domain.contracts import Digest, OneLine, StrictFrozenContract, sha256_bytes
from traceome.domain.faults import reason_evidence

_FORMATTER = Formatter()


class PromptRenderError(ValueError):
    """Raised before any model call when a prompt template cannot be loaded or rendered."""


class PromptSpec(StrictFrozenContract):
    """Immutable, content-addressed prompt rendered for one agent run."""

    role: OneLine
    template_sha256: Digest
    rendered_sha256: Digest
    rendered_text: StrictStr = Field(min_length=1)


def template_fields(template: str) -> frozenset[str]:
    """Return the exact set of named ``{identifier}`` placeholders in ``template``."""
    fields: set[str] = set()
    try:
        parsed = list(_FORMATTER.parse(template))
    except ValueError as exc:
        raise PromptRenderError(f"malformed prompt template: {exc}") from exc

    for _, field_name, format_spec, conversion in parsed:
        if field_name is None:
            continue
        if not field_name or not field_name.isidentifier():
            raise PromptRenderError(
                f"prompt placeholder {field_name!r} must be a simple named identifier"
            )
        if format_spec:
            raise PromptRenderError(
                f"prompt placeholder {field_name!r} must not declare a format spec"
            )
        if conversion is not None:
            raise PromptRenderError(
                f"prompt placeholder {field_name!r} must not declare a conversion flag"
            )
        fields.add(field_name)
    return frozenset(fields)


def render_prompt(role: str, template: str, /, **variables: str) -> PromptSpec:
    """Validate placeholders strictly, render ``template``, and compute SHA-256 provenance.

    ``role`` and ``template`` are positional-only so prompt templates may freely use
    ``{role}`` or ``{template}`` placeholders without keyword collisions.
    """
    if not template.strip():
        raise PromptRenderError("prompt template must not be blank")

    required = template_fields(template)
    provided = frozenset(variables)

    missing = sorted(required - provided)
    if missing:
        raise PromptRenderError(f"missing prompt variables for {role!r}: {', '.join(missing)}")

    unexpected = sorted(provided - required)
    if unexpected:
        raise PromptRenderError(
            f"unexpected prompt variables for {role!r}: {', '.join(unexpected)}"
        )

    for key, value in variables.items():
        if not isinstance(value, str):
            raise PromptRenderError(f"prompt variable {key!r} must be a string")

    rendered = template.format(**variables)
    if not rendered.strip():
        raise PromptRenderError("rendered prompt must not be blank")

    try:
        return PromptSpec(
            role=role,
            template_sha256=sha256_bytes(template.encode("utf-8")),
            rendered_sha256=sha256_bytes(rendered.encode("utf-8")),
            rendered_text=rendered,
        )
    except ValidationError as exc:
        reason = reason_evidence(exc)["reason"]
        raise PromptRenderError(f"invalid prompt metadata: {reason}") from exc


def load_prompt(path: Path, role: str, /, **variables: str) -> PromptSpec:
    """Load a UTF-8 prompt template from ``path`` and render it with SHA-256 provenance."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise PromptRenderError(f"could not read prompt file {path}: {exc}") from exc

    try:
        template = raw.decode("utf-8").removeprefix("\ufeff")
    except UnicodeDecodeError as exc:
        raise PromptRenderError(f"prompt file {path} is not valid UTF-8: {exc}") from exc

    return render_prompt(role, template, **variables)
