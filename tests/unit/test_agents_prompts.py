"""Unit tests for traceome.agents.prompts (Types-First TDD)."""

import hashlib
from pathlib import Path

import pytest

from traceome.agents.prompts import (
    PromptRenderError,
    load_prompt,
    render_prompt,
    template_fields,
)


def test_template_fields_extracts_named_placeholders_and_ignores_escaped_braces() -> None:
    tpl = "Role {role}: inspect {{literal}} for {target} (again: {role})."
    assert template_fields(tpl) == frozenset({"role", "target"})


@pytest.mark.parametrize(
    "bad_template",
    [
        "Positional {} placeholder",
        "Indexed {0} placeholder",
        "Attribute {obj.attr} placeholder",
        "Subscript {obj[0]} placeholder",
        "Format spec {name:>10} placeholder",
        "Conversion {name!r} placeholder",
        "Unmatched {open brace",
        "Unmatched close} brace",
    ],
)
def test_template_fields_rejects_non_simple_or_malformed_placeholders(bad_template: str) -> None:
    with pytest.raises(PromptRenderError):
        template_fields(bad_template)


def test_render_prompt_computes_exact_known_answer_sha256_digests() -> None:
    template = "Analyze {sample} against {ref}."
    spec = render_prompt("planner", template, sample="NA12878", ref="GRCh38")

    expected_rendered = "Analyze NA12878 against GRCh38."
    assert spec.role == "planner"
    assert spec.rendered_text == expected_rendered
    assert spec.template_sha256 == hashlib.sha256(template.encode("utf-8")).hexdigest()
    assert spec.rendered_sha256 == hashlib.sha256(expected_rendered.encode("utf-8")).hexdigest()
    assert spec.template_sha256 != spec.rendered_sha256


def test_render_prompt_with_no_placeholders_has_matching_template_and_rendered_digests() -> None:
    template = "Return a grounded JSON summary."
    spec = render_prompt("reporter", template)
    assert spec.rendered_text == template
    assert spec.template_sha256 == spec.rendered_sha256


def test_render_prompt_fails_fast_on_missing_or_extra_variables() -> None:
    template = "Resolve {sample} on {ref}."
    with pytest.raises(PromptRenderError, match="missing"):
        render_prompt("planner", template, sample="S1")

    with pytest.raises(PromptRenderError, match="unexpected"):
        render_prompt("planner", template, sample="S1", ref="GRCh38", extra="nope")


@pytest.mark.parametrize("blank", ["", "   ", "\n\t\n"])
def test_render_prompt_rejects_blank_template(blank: str) -> None:
    with pytest.raises(PromptRenderError):
        render_prompt("planner", blank)


def test_render_prompt_rejects_non_string_variable() -> None:
    with pytest.raises(PromptRenderError):
        render_prompt("planner", "Value: {x}", x=123)  # type: ignore[arg-type]


def test_load_prompt_reads_utf8_file_and_fails_fast_on_missing_or_bad_encoding(
    tmp_path: Path,
) -> None:
    prompt_file = tmp_path / "investigator.md"
    prompt_file.write_text("\ufeffCheck {variant} in {region}.", encoding="utf-8")

    spec = load_prompt(prompt_file, "investigator", variant="chr1:100 A>G", region="BRCA1")
    assert spec.rendered_text == "Check chr1:100 A>G in BRCA1."
    assert not spec.rendered_text.startswith("\ufeff")

    with pytest.raises(PromptRenderError, match=r"missing|not found|read"):
        load_prompt(tmp_path / "does_not_exist.md", "investigator")

    bad_file = tmp_path / "bad.md"
    bad_file.write_bytes(b"\xff\xfeinvalid")
    with pytest.raises(PromptRenderError, match="UTF-8"):
        load_prompt(bad_file, "investigator")


def test_render_and_load_prompt_allow_role_template_and_path_placeholders(tmp_path: Path) -> None:
    spec = render_prompt(
        "planner",
        "Role={role}, template={template}.",
        role="genomics-planner",
        template="v-active",
    )
    assert spec.rendered_text == "Role=genomics-planner, template=v-active."

    prompt_file = tmp_path / "p.md"
    prompt_file.write_text("Path={path}, role={role}.", encoding="utf-8")
    loaded = load_prompt(prompt_file, "planner", path="/data/a.vcf", role="analyst")
    assert loaded.rendered_text == "Path=/data/a.vcf, role=analyst."


def test_render_prompt_maps_invalid_role_to_prompt_render_error() -> None:
    with pytest.raises(PromptRenderError, match="invalid prompt metadata"):
        render_prompt("bad\nrole", "Valid template.")
