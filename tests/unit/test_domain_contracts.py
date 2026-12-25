"""Unit tests for canonical domain value types, hashing, and artifact proofs."""

from typing import Annotated

import pytest
from pydantic import AfterValidator, StringConstraints, TypeAdapter, ValidationError

from traceome.domain.contracts import (
    ONE_LINE_PATTERN,
    ArtifactIdentity,
    ArtifactProof,
    ArtifactProofId,
    ContentId,
    Digest,
    FrozenContract,
    JsonTuple,
    NonEmptyTuple,
    OneLine,
    PrefixedDigest,
    StrictFrozenContract,
    Text,
    Uuid,
    canonical_json,
    canonical_json_digest,
    canonical_uuid,
    is_digest,
    is_one_line,
    is_text,
    is_uuid,
    mint_id,
    prefixed_digest,
    sha256_bytes,
    shown_to_model,
    validate_one_line,
)

VALID_UUID = "123e4567-e89b-12d3-a456-426614174000"
VALID_HEX = "a" * 64

KNOWN_SAMPLE_DIGEST = "d54b12e4d04fc4825c9cf655ea7fc9646e75eaf3e0e1bb726eead37376c313fd"
KNOWN_PROOF_ID = "artifact-proof:df8a99e952ddf6a237dd85f4155d149917a646e2aeaab26c0d435d11c36ad39a"


def test_json_arrays_are_immutable_without_coercing_items_or_losing_order() -> None:
    class Panel(StrictFrozenContract):
        selected: NonEmptyTuple[int]
        missing: JsonTuple[int]

    panel = Panel.model_validate_json('{"selected":[2,0,2],"missing":[]}')
    assert panel.selected == (2, 0, 2) and panel.missing == ()
    assert Panel.model_validate(panel.model_dump(mode="json")) == panel
    for invalid in ([], [True], ["1"], {2, 0}):
        with pytest.raises(ValidationError):
            panel.validated_copy(update={"selected": invalid})


def test_contract_base_postures() -> None:
    class Coercing(FrozenContract):
        count: int

    class Strict(StrictFrozenContract):
        count: int

    c = Coercing(count="5")  # type: ignore[arg-type]
    assert c.count == 5
    with pytest.raises(ValidationError):
        Coercing(count=5, extra_field=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        c.count = 6  # type: ignore[misc]

    s = Strict(count=5)
    assert s.count == 5
    with pytest.raises(ValidationError):
        Strict(count="5")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Strict(count=5, extra_field=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        s.count = 6  # type: ignore[misc]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(VALID_UUID, True, id="canonical-lowercase"),
        pytest.param(VALID_UUID.upper(), False, id="uppercase-rejected"),
        pytest.param(VALID_UUID.replace("-", ""), False, id="no-hyphens-rejected"),
        pytest.param(f" {VALID_UUID}", False, id="leading-space-rejected"),
        pytest.param("not-a-uuid", False, id="garbage-string"),
        pytest.param(None, False, id="none"),
        pytest.param(12345, False, id="int"),
    ],
)
def test_uuid_validation(value: object, expected: bool) -> None:
    assert is_uuid(value) is expected
    adapter = TypeAdapter(Uuid)
    if expected:
        assert canonical_uuid(value, "run_id") == value
        assert adapter.validate_python(value) == value
    else:
        with pytest.raises(ValueError, match="run_id must be a canonical UUID"):
            canonical_uuid(value, "run_id")
        with pytest.raises(ValidationError):
            adapter.validate_python(value)


@pytest.mark.parametrize(
    ("value", "prefix", "expected"),
    [
        pytest.param(VALID_HEX, None, True, id="raw-sha256"),
        pytest.param(VALID_HEX.upper(), None, False, id="uppercase-hex"),
        pytest.param("a" * 63, None, False, id="too-short"),
        pytest.param("g" * 64, None, False, id="non-hex"),
        pytest.param(f"report-basis:{VALID_HEX}", "report-basis", True, id="valid-prefix"),
        pytest.param(f"other:{VALID_HEX}", "report-basis", False, id="wrong-prefix"),
        pytest.param(VALID_HEX, "report-basis", False, id="missing-prefix"),
        pytest.param(123, None, False, id="non-string"),
    ],
)
def test_digest_validation(value: object, prefix: str | None, expected: bool) -> None:
    assert is_digest(value, prefix=prefix) is expected


def test_digest_invalid_prefix_raises() -> None:
    with pytest.raises(ValueError, match="prefix"):
        is_digest(VALID_HEX, prefix="Bad_Prefix")


def test_digest_pydantic_types_and_per_kind_alias() -> None:
    assert TypeAdapter(Digest).validate_python(VALID_HEX) == VALID_HEX
    with pytest.raises(ValidationError):
        TypeAdapter(Digest).validate_python("A" * 64)

    prefixed = f"report-basis:{VALID_HEX}"
    assert TypeAdapter(PrefixedDigest).validate_python(prefixed) == prefixed
    with pytest.raises(ValidationError):
        TypeAdapter(PrefixedDigest).validate_python(f"BAD:{VALID_HEX}")

    proof_id = f"artifact-proof:{VALID_HEX}"
    assert TypeAdapter(ArtifactProofId).validate_python(proof_id) == proof_id
    with pytest.raises(ValidationError):
        TypeAdapter(ArtifactProofId).validate_python(f"plan:{VALID_HEX}")


@pytest.mark.parametrize(
    ("value", "text_ok", "one_line_ok"),
    [
        pytest.param("hello", True, True, id="simple"),
        pytest.param("hello world", True, True, id="internal-space"),
        pytest.param("line1\nline2", True, False, id="newline"),
        pytest.param("line1\rline2", True, False, id="carriage-return"),
        pytest.param("has\x00nul", True, False, id="nul-byte"),
        pytest.param("", False, False, id="empty"),
        pytest.param("   ", False, False, id="spaces-only"),
        pytest.param(" leading", False, False, id="leading-space"),
        pytest.param("trailing ", False, False, id="trailing-space"),
        pytest.param("\x1cvalue", False, False, id="ascii-fs-stripped-by-python"),
        pytest.param("value\x1f", False, False, id="ascii-us-stripped-by-python"),
    ],
)
def test_text_and_one_line_rules(value: str, text_ok: bool, one_line_ok: bool) -> None:
    assert is_text(value) is text_ok
    assert is_one_line(value) is one_line_ok

    text_adapter = TypeAdapter(Text)
    one_line_adapter = TypeAdapter(OneLine)
    if text_ok:
        assert text_adapter.validate_python(value) == value
    else:
        with pytest.raises(ValidationError):
            text_adapter.validate_python(value)

    if one_line_ok:
        assert one_line_adapter.validate_python(value) == value
    else:
        with pytest.raises(ValidationError):
            one_line_adapter.validate_python(value)


def test_bounded_one_line_uses_string_too_long_and_json_schema() -> None:
    class Sample(StrictFrozenContract):
        label: Annotated[
            str,
            StringConstraints(strict=True, min_length=1, max_length=5, pattern=ONE_LINE_PATTERN),
            AfterValidator(validate_one_line),
        ]

    assert Sample(label="abcde").label == "abcde"
    with pytest.raises(ValidationError) as exc_info:
        Sample(label="abcdef")
    err = exc_info.value.errors()[0]
    assert err["type"] == "string_too_long"
    assert "at most 5 characters" in err["msg"]

    schema = Sample.model_json_schema()
    assert schema["properties"]["label"]["maxLength"] == 5


def test_canonical_json_and_known_answer_hashing() -> None:
    first = {"b": 1, "a": "café"}
    second = {"a": "café", "b": 1}
    rendered = canonical_json(first)
    assert rendered == '{"a":"café","b":1}'
    assert canonical_json_digest(first) == KNOWN_SAMPLE_DIGEST
    assert canonical_json_digest(second) == KNOWN_SAMPLE_DIGEST
    assert sha256_bytes(rendered.encode("utf-8")) == KNOWN_SAMPLE_DIGEST
    assert prefixed_digest("plan", first) == f"plan:{KNOWN_SAMPLE_DIGEST}"

    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


def test_mint_id_excludes_id_fields_and_changes_on_payload_change() -> None:
    class Proposal(FrozenContract):
        proposal_id: str
        genome: str

    p1 = Proposal(proposal_id="temp-1", genome="GRCh38")
    p2 = Proposal(proposal_id="temp-2", genome="GRCh38")
    p3 = Proposal(proposal_id="temp-1", genome="GRCh37")
    id1 = mint_id("proposal", p1, "proposal_id")
    assert id1 == mint_id("proposal", p2, "proposal_id")
    assert id1 != mint_id("proposal", p3, "proposal_id")
    assert is_digest(id1, prefix="proposal")
    assert is_digest(mint_id(None, p1, "proposal_id"))


def test_shown_to_model_sanitizes_control_chars_including_del_preserving_newlines() -> None:
    raw = {"k\x07ey": ["a\x00b\nc\x1fd\x7fe", 42]}
    cleaned = shown_to_model(raw)
    assert cleaned == {"k ey": ["a b\nc d e", 42]}


def test_content_id_roundtrip_and_rejection() -> None:
    cid = ContentId.of(b"traceome")
    assert str(cid) == f"sha256:{sha256_bytes(b'traceome')}"
    assert ContentId.parse(str(cid)) == cid

    with pytest.raises(ValueError, match="sha256"):
        ContentId.parse(f"md5:{VALID_HEX}")
    with pytest.raises(ValueError, match="64 lowercase hex"):
        ContentId("not-hex")


def test_artifact_proof_requires_explicit_expected_identity_and_pins_proof_id() -> None:
    ident = ArtifactIdentity(byte_count=12, sha256=VALID_HEX)
    other = ArtifactIdentity(byte_count=12, sha256="b" * 64)

    proof = ArtifactProof(
        identity=ident,
        location="s3://bucket/sample.g.vcf.gz",
        producer="parabricks-worker",
        expected_identity=ident,
    )
    assert proof.proof_id == KNOWN_PROOF_ID

    acquired_only = ArtifactProof(
        identity=ident,
        location="s3://bucket/sample.g.vcf.gz",
        producer="parabricks-worker",
        expected_identity=None,
    )
    assert acquired_only.proof_id != proof.proof_id
    assert is_digest(acquired_only.proof_id, prefix="artifact-proof")

    with pytest.raises(ValidationError):
        ArtifactProof.model_validate(
            {
                "identity": ident,
                "location": "s3://bucket/sample.g.vcf.gz",
                "producer": "parabricks-worker",
            }
        )

    with pytest.raises(ValidationError, match="differs from independent expectation"):
        ArtifactProof(
            identity=ident,
            location="s3://bucket/sample.g.vcf.gz",
            producer="parabricks-worker",
            expected_identity=other,
        )


def test_artifact_identity_supports_crc32c_and_requires_at_least_one_checksum() -> None:
    crc_ident = ArtifactIdentity(byte_count=1024, crc32c="4waSgw==")
    assert crc_ident.sha256 is None
    assert crc_ident.crc32c == "4waSgw=="
    assert crc_ident.model_dump(mode="json") == {"byte_count": 1024, "crc32c": "4waSgw=="}
    assert ArtifactIdentity.model_validate(crc_ident.model_dump(mode="json")) == crc_ident

    both_ident = ArtifactIdentity(byte_count=1024, sha256=VALID_HEX, crc32c="4waSgw==")
    assert both_ident.model_dump(mode="json") == {
        "byte_count": 1024,
        "sha256": VALID_HEX,
        "crc32c": "4waSgw==",
    }

    crc_proof = ArtifactProof(
        identity=crc_ident,
        location="s3://bucket/sample.g.vcf.gz",
        producer="parabricks-worker",
        expected_identity=crc_ident,
    )
    assert is_digest(crc_proof.proof_id, prefix="artifact-proof")

    with pytest.raises(ValidationError, match="at least one of sha256 or crc32c"):
        ArtifactIdentity(byte_count=1024)

    with pytest.raises(ValidationError, match="differs from independent expectation"):
        ArtifactProof(
            identity=crc_ident,
            location="s3://bucket/sample.g.vcf.gz",
            producer="parabricks-worker",
            expected_identity=ArtifactIdentity(byte_count=1024, crc32c="AAAAAA=="),
        )


def test_input_digests_cannot_change_after_validation() -> None:
    from traceome.domain.contracts import InputsDigest

    digest = TypeAdapter(InputsDigest).validate_python({"request": VALID_HEX})
    with pytest.raises(TypeError):
        digest["request"] = "b" * 64
