"""Extract citable text from submitted papers."""

import io

from defusedxml import ElementTree as SafeET
from defusedxml.common import DefusedXmlException
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from traceome.domain.faults import FaultClass
from traceome.workflows.papers import ExtractedPaperText
from traceome.workflows.policies import PAPER_INTAKE_POLICY, PaperIntakePolicy


class PaperIntakeError(ValueError):
    """Classified intake failure raised when an optional paper cannot be safely extracted."""

    def __init__(self, fault_class: FaultClass, code: str, detail: str) -> None:
        self.fault_class: FaultClass = fault_class
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


def _extract_pdf(content: bytes, policy: PaperIntakePolicy) -> ExtractedPaperText:
    try:
        reader = PdfReader(io.BytesIO(content))
        page_count = len(reader.pages)
    except (PdfReadError, ValueError, OSError) as exc:
        raise PaperIntakeError(
            "rejected", "pdf_unreadable", f"could not parse PDF: {type(exc).__name__}"
        ) from exc

    if page_count < 1:
        raise PaperIntakeError("rejected", "pdf_empty", "PDF contains zero pages")
    if page_count > policy.max_pages:
        raise PaperIntakeError(
            "rejected",
            "pdf_too_many_pages",
            f"PDF has {page_count} pages, exceeding limit {policy.max_pages}",
        )

    chunks: list[str] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        # External constraint: pypdf page extraction can fail outside its PDF exception types.
        except Exception as exc:
            raise PaperIntakeError(
                "rejected",
                "pdf_page_extraction_failed",
                f"failed extracting page {index}: {type(exc).__name__}",
            ) from exc
        cleaned = raw_text.strip()
        if cleaned:
            chunks.append(f"--- Page {index} ---\n{cleaned}")

    combined = "\n\n".join(chunks).strip()
    if not combined:
        raise PaperIntakeError(
            "rejected",
            "pdf_no_selectable_text",
            "PDF contains no selectable text (possibly scanned image); supply text/PMCID or target hints",
        )
    return ExtractedPaperText(media_type="application/pdf", page_count=page_count, text=combined)


def _extract_xml(content: bytes) -> ExtractedPaperText:
    try:
        root = SafeET.fromstring(content)
    except (SafeET.ParseError, DefusedXmlException, ValueError) as exc:
        raise PaperIntakeError(
            "rejected",
            "xml_unreadable",
            f"could not safely parse XML: {type(exc).__name__}",
        ) from exc

    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag in {"title", "article-title", "p", "tr", "list-item", "br"}:
            elem.tail = "\n" + (elem.tail or "")
        elif tag in {"td", "th"}:
            elem.tail = "\t" + (elem.tail or "")
    combined = "".join(root.itertext()).strip()
    if not combined:
        raise PaperIntakeError(
            "rejected", "xml_no_text", "XML document contains no extractable text"
        )
    return ExtractedPaperText(media_type="application/xml", page_count=1, text=combined)


def _extract_plain_text(content: bytes, media_type: str) -> ExtractedPaperText:
    try:
        decoded = content.decode("utf-8").removeprefix("\ufeff").strip()
    except UnicodeDecodeError as exc:
        raise PaperIntakeError(
            "rejected", "text_not_utf8", "plain text paper artifact is not valid UTF-8"
        ) from exc
    if not decoded:
        raise PaperIntakeError("rejected", "text_empty", "paper artifact contains no text")
    return ExtractedPaperText(media_type=media_type, page_count=1, text=decoded)


def extract_paper_text(
    content: bytes,
    media_type: str,
    *,
    policy: PaperIntakePolicy = PAPER_INTAKE_POLICY,
) -> ExtractedPaperText:
    """Deterministically extract UTF-8 text from PDF, JATS XML, or plain text/CSV/TSV."""
    if not content:
        raise PaperIntakeError("rejected", "paper_empty_bytes", "paper artifact is empty")
    if len(content) > policy.max_paper_bytes:
        raise PaperIntakeError(
            "rejected",
            "paper_too_large",
            f"paper artifact is {len(content)} bytes, exceeding limit {policy.max_paper_bytes}",
        )

    normalized = media_type.split(";", 1)[0].strip().casefold()
    if normalized == "application/pdf":
        return _extract_pdf(content, policy)
    if normalized in {"application/xml", "text/xml", "application/jats+xml"}:
        return _extract_xml(content)
    if normalized in {
        "text/plain",
        "text/markdown",
        "text/csv",
        "text/tab-separated-values",
    }:
        return _extract_plain_text(content, normalized)

    raise PaperIntakeError(
        "rejected",
        "unsupported_paper_media_type",
        f"unsupported paper media type: {media_type!r}",
    )
