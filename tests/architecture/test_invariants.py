"""Check contract semantics that import rules and the type checker cannot express."""

import ast
import importlib
import inspect
import pkgutil
import subprocess
import sys
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, get_args, get_origin

import pytest
from pydantic import AfterValidator, BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic.json_schema import models_json_schema
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset

import traceome
from traceome.domain.activity import FeedItem
from traceome.domain.contracts import FrozenContract, LlmOutputContract, StrictFrozenContract
from traceome.domain.immutable import ReadOnlyDict, read_only_json
from traceome.domain.provenance import MaybeNoteText, require_note
from traceome.settings import Settings
from traceome.workflows.evidence import EvidenceChoice
from traceome.workflows.investigation.agents import build_investigation_agent
from traceome.workflows.journey_feed import CLASSIFIED_EVENT_TYPES, TOOL_ARGUMENTS
from traceome.workflows.milestones import RunMilestones
from traceome.workflows.planning.agents import (
    build_paper_reader_agent,
    build_reference_planner_agent,
)
from traceome.workflows.planning.models import PaperReadingOutput, PaperTargetCandidate
from traceome.workflows.reporting.agents import build_report_explainer_agent
from traceome.workflows.reporting.models import (
    ReportExplanationOutput,
)

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "traceome"

_MODEL_COPY_UPDATE_EXEMPT_FILES = frozenset(
    {
        _SRC_ROOT / "workflows" / "milestones.py",
        _SRC_ROOT / "workflows" / "journey_feed.py",
    }
)


@cache
def _modules() -> tuple[ModuleType, ...]:
    return tuple(
        importlib.import_module(item.name)
        for item in pkgutil.walk_packages(traceome.__path__, prefix="traceome.")
    )


@cache
def _models() -> tuple[type[BaseModel], ...]:
    models: list[type[BaseModel]] = []
    for module in _modules():
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and issubclass(cls, BaseModel):
                models.append(cls)
    return tuple(models)


def _discover_llm_output_models() -> list[type[LlmOutputContract]]:
    return [
        cls
        for cls in _models()
        if issubclass(cls, LlmOutputContract) and cls is not LlmOutputContract
    ]


def test_journey_feed_and_browser_classify_every_recorded_event_type() -> None:
    from traceome import observability
    from traceome.interfaces.web.pages.stages import TOPICS

    recorded = {
        value
        for module in _modules()
        for attr, value in vars(module).items()
        if attr.endswith("_EVENT") and isinstance(value, str)
    }
    assert recorded == CLASSIFIED_EVENT_TYPES
    assert recorded == set(TOPICS)
    assert recorded == observability._EVENTS
    assert TOPICS["ExecutionJobRequested"] == TOPICS["ExecutionJobSubmitted"] == "Jobs"


def test_models_are_frozen_and_use_owning_bases() -> None:
    assert Settings in _models()
    violations = [
        f"{cls.__module__}.{cls.__name__}"
        for cls in _models()
        if cls.model_config.get("frozen") is not True
        or not issubclass(cls, (FrozenContract, StrictFrozenContract, Settings))
    ]
    assert not violations


def test_array_limits_are_visible_to_clients_as_item_counts() -> None:
    _, schemas = models_json_schema([(model, "validation") for model in _models()])

    def check(node: Any, path: str) -> None:
        if isinstance(node, dict):
            if node.get("type") == "array":
                assert not {"minLength", "maxLength"}.intersection(node), path
            for key, value in node.items():
                check(value, f"{path}.{key}")
        elif isinstance(node, list):
            for item in node:
                check(item, path)

    check(schemas, "validation")
    parts = PaperReadingOutput.model_json_schema()["properties"]["question_parts"]
    assert parts["maxItems"] == 6


def _mutable_mapping(annotation: Any) -> bool:
    origin = get_origin(annotation)
    if origin is Annotated:
        base, *metadata = get_args(annotation)
        if AfterValidator(read_only_json) in metadata:
            return False
        if AfterValidator(ReadOnlyDict) in metadata and get_origin(base) is dict:
            return any(_mutable_mapping(arg) for arg in get_args(base))
        return _mutable_mapping(base)
    return (origin or annotation) in (dict, Mapping) or any(
        _mutable_mapping(arg) for arg in get_args(annotation)
    )


def test_frozen_models_protect_mappings_including_defaults_and_optional_fields() -> None:
    violations: list[str] = []
    for cls in _models():
        for name, info in cls.model_fields.items():
            if _mutable_mapping(info.rebuild_annotation()):
                violations.append(f"{cls.__name__}.{name}")
            if (info.default_factory is dict or isinstance(info.default, dict)) and not (
                info.validate_default or cls.model_config.get("validate_default")
            ):
                violations.append(f"{cls.__name__}.{name} default")
    assert not violations


def test_decision_readers_use_typed_events_and_subjects() -> None:
    """Keep raw field lookups in the allowlisted trace logger."""
    violations: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for block in tree.body:
            if (
                path == _SRC_ROOT / "observability.py"
                and isinstance(block, ast.FunctionDef)
                and block.name == "log_event"
            ):
                continue
            for node in ast.walk(block):
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr == "get"
                    or isinstance(node, (ast.Subscript, ast.Assign, ast.AnnAssign, ast.NamedExpr))
                ):
                    source = node.value
                else:
                    continue
                if isinstance(source, ast.Attribute) and source.attr in {"payload", "subject"}:
                    violations.append(f"{path.relative_to(_SRC_ROOT)}:{node.lineno}")
    assert not violations, (
        "Validate the event or use the typed review subject before reading its fields. "
        + ", ".join(violations)
    )


def test_no_model_copy_update_bypasses_contract_validators() -> None:
    for exempt_model in (RunMilestones, FeedItem):
        assert not exempt_model.__pydantic_decorators__.model_validators, (
            f"{exempt_model.__name__} gained a @model_validator; remove its model_copy exemption"
        )

    violations: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        if path in _MODEL_COPY_UPDATE_EXEMPT_FILES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "model_copy"
                and any(kw.arg == "update" for kw in node.keywords)
            ):
                rel = path.relative_to(_SRC_ROOT.parent.parent)
                violations.append(
                    f"{rel}:{node.lineno}: use validated_copy(update=...) instead of "
                    "model_copy(update=...) so @model_validator invariants always run"
                )
    assert not violations, "Validator-bypassing model_copy(update=...) calls:\n" + "\n".join(
        violations
    )


@pytest.mark.parametrize("null_like", ["None", " null ", "N/A", ""])
def test_llm_output_optional_fields_read_null_like_text_as_none(null_like: str) -> None:
    strict = ConfigDict(strict=True)
    refused: list[str] = []
    for model_cls in _discover_llm_output_models():
        for name, info in model_cls.model_fields.items():
            if info.is_required() or info.default is not None:
                continue
            field_type: Any = Annotated[info.annotation, *info.metadata]
            try:
                value = TypeAdapter(field_type, config=strict).validate_python(null_like)
            except ValidationError:
                value = null_like
            if value is not None:
                refused.append(f"{model_cls.__name__}.{name}")
    assert not refused, "Optional LLM output fields refusing null-like text:\n" + "\n".join(refused)


def test_validated_copy_enforces_model_validators() -> None:
    candidate = PaperTargetCandidate(
        label="chr1:100 A>G",
        quote="chr1:100 A>G",
        paper_index=0,
        contig="chr1",
        position=100,
        ref="A",
        alt="G",
    )
    updated = candidate.validated_copy(update={"stated_assembly": "GRCh38"})
    assert updated.stated_assembly == "GRCh38"

    with pytest.raises(ValidationError, match="position requires contig"):
        candidate.validated_copy(update={"contig": None})

    with pytest.raises(ValidationError, match="ref requires contig and position"):
        candidate.validated_copy(update={"contig": None, "position": None})

    with pytest.raises(ValidationError, match="alt requires ref"):
        candidate.validated_copy(update={"ref": None})


def test_llm_output_models_document_every_field_and_enforce_coupling() -> None:
    models = _discover_llm_output_models()
    assert len(models) >= 6, f"Expected >= 6 LlmOutputContract models, found {len(models)}"
    missing: list[str] = []
    for model_cls in models:
        for field_name, field_info in model_cls.model_fields.items():
            if not (field_info.description and field_info.description.strip()):
                missing.append(f"{model_cls.__name__}.{field_name}")
    assert not missing, "LLM output fields missing Field(description=...):\n" + "\n".join(missing)

    with pytest.raises(ValidationError, match="each highlight only once"):
        ReportExplanationOutput(highlights=("{T-0001.observation}", "{T-0001.observation}"))


def contains_note(annotation: object) -> bool:
    return annotation == AfterValidator(require_note) or any(
        contains_note(arg) for arg in get_args(annotation)
    )


def test_agent_prose_uses_the_note_validator() -> None:
    def contains_text(annotation: object) -> bool:
        return annotation is str or any(contains_text(arg) for arg in get_args(annotation))

    quotes_and_identifiers = {
        "highlights",
        "accession",
        "excerpt",
        "quote",
        "label",
        "labels",
        "target_id",
        "stated_assembly",
        "contig",
        "ref",
        "alt",
        "gene",
        "change",
    }
    unguarded = {
        name
        for cls in _discover_llm_output_models()
        for name, field in cls.model_fields.items()
        if not (cls is EvidenceChoice and name in {"group", "check"})
        and contains_text(field.rebuild_annotation())
        and not contains_note(field.rebuild_annotation())
    }
    assert unguarded == quotes_and_identifiers


def test_feed_exposes_structured_tool_inputs_and_never_note_text() -> None:
    assert contains_note(MaybeNoteText)

    def check(toolset: AbstractToolset[Any]) -> None:
        if isinstance(toolset, FunctionToolset):
            for tool in toolset.tools.values():
                inputs = {
                    name: param.annotation
                    for name, param in inspect.signature(tool.function).parameters.items()
                    if name != "ctx"
                }
                schema = tool.function_schema
                if schema.single_arg_name:
                    request = inputs[schema.single_arg_name]
                    assert issubclass(request, BaseModel)
                    inputs = {
                        name: field.rebuild_annotation()
                        for name, field in request.model_fields.items()
                    }
                assert inputs.keys() == schema.json_schema.get("properties", {}).keys(), tool.name
                for name, annotation in inputs.items():
                    prose = contains_note(annotation)
                    assert (name in TOOL_ARGUMENTS) != prose, (tool.name, name)

    for build in (
        build_paper_reader_agent,
        build_reference_planner_agent,
        build_investigation_agent,
        build_report_explainer_agent,
    ):
        for toolset in build().agent.toolsets:
            toolset.apply(check)


def test_reading_wire_views_loads_no_runner_storage_or_browser() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from traceome.interfaces import journey
from traceome.interfaces.web import client
forbidden = {
    "traceome.engine.sqlite_store", "traceome.engine.store", "traceome.agents.runtime",
    "traceome.interfaces.service", "traceome.interfaces.runtime",
    "pydantic_ai", "openai", "fastapi", "nicegui", "dbos"
}
assert not (loaded := forbidden & sys.modules.keys()), loaded
""",
        ],
        check=True,
    )


def test_worker_entry_point_does_not_load_agent_or_web_dependencies() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import traceome.interfaces.worker
extra = {"pydantic_ai", "pysam", "fastapi", "nicegui", "dbos", "httpx2"} & sys.modules.keys()
assert not extra, extra
""",
        ],
        check=True,
    )


def test_biotools_entry_point_loads_no_pydantic_or_application_modules() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import traceome.adapters.biotools.entry
extra = {
    name
    for name in sys.modules
    if name == "pydantic"
    or name.startswith("pydantic.")
    or name.startswith("traceome.domain")
    or name == "traceome.adapters.biotools.adapter"
}
assert not extra, extra
""",
        ],
        check=True,
    )


def test_span_attributes_and_operations_stay_within_observability_allowlists() -> None:
    from traceome import observability

    allowed_keys = observability._NUMBERS | set(observability._CODES) | observability._IDS
    violations: list[str] = []

    def check_keywords(path: Path, node: ast.Call) -> None:
        rel = path.relative_to(_SRC_ROOT)
        for kw in node.keywords:
            if kw.arg is not None:
                if kw.arg not in allowed_keys:
                    violations.append(f"{rel}:{node.lineno}: disallowed span attr {kw.arg!r}")
            elif isinstance(kw.value, ast.Dict):
                for key in kw.value.keys:
                    if (
                        isinstance(key, ast.Constant)
                        and isinstance(key.value, str)
                        and key.value not in allowed_keys
                    ):
                        violations.append(
                            f"{rel}:{node.lineno}: disallowed span attr {key.value!r}"
                        )

    for path in sorted(_SRC_ROOT.rglob("*.py")):
        if path == _SRC_ROOT / "observability.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id == "traced_span":
                if node.args and isinstance(node.args[0], ast.Constant):
                    op = node.args[0].value
                    if (
                        not isinstance(op, str)
                        or not op.startswith("traceome.")
                        or op[9:] not in observability._OPERATIONS
                    ):
                        violations.append(
                            f"{path.relative_to(_SRC_ROOT)}:{node.lineno}: unknown span {op!r}"
                        )
                check_keywords(path, node)
            elif (
                isinstance(func, ast.Name)
                and func.id == "set_current_span_attributes"
                or (
                    isinstance(func, ast.Attribute)
                    and func.attr == "set"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "span"
                )
            ):
                check_keywords(path, node)

    assert not violations, "Span calls outside observability allowlists:\n" + "\n".join(violations)


def test_every_service_error_has_a_status() -> None:
    from traceome.interfaces.api.app import _ERROR_STATUS
    from traceome.interfaces.service import RunServiceErrorCode

    assert set(get_args(RunServiceErrorCode)) == set(_ERROR_STATUS)


def test_report_queries_share_the_same_bounds_and_defaults() -> None:
    from traceome.domain.publication import ReportEntryQuery
    from traceome.interfaces.api.models import JourneyParams, ReportEntryParams

    expected = ReportEntryQuery.model_json_schema()["properties"]
    for model in (ReportEntryParams, JourneyParams):
        fields = model.model_json_schema()["properties"]
        for field in ("offset", "limit", "search"):
            assert fields[field] == expected[field]


def test_policy_defaults_and_researcher_edits_are_read_only() -> None:
    from traceome.agents.loop_policy import LoopPolicy
    from traceome.domain.faults import FailurePolicy
    from traceome.workflows.amendments import Gate2Amendment

    policy = LoopPolicy()
    edit = Gate2Amendment(reconsider={"T-0001": "What changed?"})
    assert edit.reconsider is not None
    for mapping in (
        policy.tools,
        policy.roles,
        policy.for_role("reader").tools,
        FailurePolicy().reactions,
        edit.reconsider,
    ):
        with pytest.raises(TypeError, match="read-only"):
            mapping.clear()
    assert Gate2Amendment.model_validate_json(edit.model_dump_json()) == edit


def test_verbatim_question_and_interpretation_have_different_text_rules() -> None:
    from traceome.domain.request_scope import QuestionPart

    part = QuestionPart(excerpt="None", intent="unclear", expected_answer="Ask for clarification.")
    assert part.excerpt == "None"
    with pytest.raises(ValidationError):
        part.validated_copy(update={"expected_answer": "None"})


def _broad_handlers(tree: ast.Module) -> list[ast.ExceptHandler]:
    exceptions = {"Exception", "BaseException"}
    suppressors = {"suppress"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for ref in node.names:
                if ref.asname and node.module == "contextlib" and ref.name == "suppress":
                    suppressors.add(ref.asname)
                if ref.asname and node.module == "builtins" and ref.name in exceptions:
                    exceptions.add(ref.asname)

    def name(expr: ast.expr) -> str:
        if isinstance(expr, ast.Name):
            return expr.id
        return expr.attr if isinstance(expr, ast.Attribute) else ""

    def broad(expr: ast.expr) -> bool:
        if isinstance(expr, ast.Tuple):
            return any(broad(part) for part in expr.elts)
        return name(expr) in exceptions

    handlers = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and name(node.func) in suppressors:
            assert not any(broad(arg) for arg in node.args), (
                f"Broad suppression at line {node.lineno}"
            )
        if isinstance(node, ast.ExceptHandler) and (node.type is None or broad(node.type)):
            if isinstance(node.body[-1], ast.Raise) and not any(
                isinstance(child, (ast.Return, ast.Break, ast.Continue)) for child in ast.walk(node)
            ):
                continue
            handlers.append(node)
    return handlers


def test_only_named_fault_boundaries_can_consume_a_broad_exception() -> None:
    allowed = {
        "agents/runtime.py:run_agent_loop",
        "observability.py:_sink",
        "interfaces/api/runner.py:worker_result",
        "interfaces/web/controls/actions.py:run_ui_action",
        "workflows/coordinator.py:_run_stage",
        "workflows/execution/monitoring.py:notify_heartbeat",
        "workflows/execution/worker.py:execute_worker_request",
    }
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for handler in _broad_handlers(tree):
            owners = [
                fn
                for fn in ast.walk(tree)
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                and fn.lineno < handler.lineno <= (fn.end_lineno or fn.lineno)
            ]
            owner = max(owners, key=lambda fn: fn.lineno).name if owners else "<module>"
            location = f"{path.relative_to(_SRC_ROOT)}:{owner}"
            assert location in allowed, location
            allowed.remove(location)
            assert handler.type and ast.unparse(handler.type) == "Exception", location
            reason = source.splitlines()[handler.lineno - 2].strip()
            assert reason.startswith(("# Fault boundary: ", "# External constraint: ")), location
    assert not allowed, f"Remove unused fault boundaries: {allowed}"


@pytest.mark.parametrize(
    "expression",
    [
        "contextlib.suppress(BaseException)",
        "suppress(OSError, Exception)",
        "quiet(builtins.Exception)",
    ],
)
def test_suppression_check_covers_aliases(expression: str) -> None:
    tree = ast.parse(f"from contextlib import suppress as quiet\nwith {expression}: pass")
    with pytest.raises(AssertionError, match="Broad suppression"):
        _broad_handlers(tree)
