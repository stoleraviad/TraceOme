"""Filter, group and page observations with a recorded count of omitted rows."""

from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, model_validator

from traceome.agents.packets import PacketCut
from traceome.domain.contracts import (
    JsonTuple,
    NonEmptyTuple,
    OneLine,
    StrictFrozenContract,
)
from traceome.domain.observations import (
    InvestigationTable,
    ObservedTargetRow,
    TargetEvidence,
    target_id_sort_key,
)
from traceome.domain.vocab import RowKey
from traceome.workflows.evidence import finding_reference
from traceome.workflows.investigation.observer import nearest_records
from traceome.workflows.policies import INVESTIGATION_POLICY, InvestigationPolicy

SortKey = Literal["target_id", "dp_asc", "dp_desc", "gq_asc", "gq_desc", "position"]


def _in_range(value: int | None, low: int | None, high: int | None) -> bool:
    if value is None:
        return low is None and high is None
    return (low is None or value >= low) and (high is None or value <= high)


_Measurement = Annotated[StrictInt, Field(ge=0)]


class _Filters(StrictFrozenContract):
    contig: OneLine | None = Field(default=None, description="Verified contig on the run assembly.")
    gene: OneLine | None = None
    min_dp: _Measurement | None = Field(
        default=None, description="Minimum recorded sample DP, inclusive."
    )
    max_dp: _Measurement | None = Field(
        default=None, description="Maximum recorded sample DP, inclusive."
    )
    min_gq: _Measurement | None = Field(
        default=None, description="Minimum recorded sample GQ, inclusive."
    )
    max_gq: _Measurement | None = Field(
        default=None, description="Maximum recorded sample GQ, inclusive."
    )

    @model_validator(mode="after")
    def _ranges(self) -> Self:
        for low, high in ((self.min_dp, self.max_dp), (self.min_gq, self.max_gq)):
            if low is not None and high is not None and low > high:
                raise ValueError("A minimum cannot exceed its maximum.")
        return self

    def matches(self, row: ObservedTargetRow) -> bool:
        return (
            (self.contig is None or (row.locus is not None and row.contig == self.contig))
            and (self.gene is None or (row.gene or "").casefold() == self.gene.casefold())
            and _in_range(row.depth, self.min_dp, self.max_dp)
            and _in_range(row.genotype_quality, self.min_gq, self.max_gq)
        )


class GroupRows(_Filters):
    statuses: JsonTuple[RowKey] = Field(
        min_length=1, description="Each row keeps its own recorded status or unresolved verdict."
    )
    target_ids: NonEmptyTuple[OneLine] | None = Field(
        default=None, description="Name exact IDs to include flagged items."
    )

    def select(self, table: InvestigationTable) -> list[ObservedTargetRow]:
        rows = (
            table.rows
            if self.target_ids is None
            else tuple(table.by_id[i] for i in self.target_ids)
        )
        return sorted(
            (r for r in rows if r.key in self.statuses and self.matches(r)),
            key=lambda r: target_id_sort_key(r.target_id),
        )


def _searchable(row: ObservedTargetRow) -> str:
    return " ".join(
        filter(
            None,
            (
                row.target_id,
                row.label,
                row.gene,
                row.change,
                row.contig,
                str(row.position or ""),
                row.genotype,
                row.key,
                row.resolution_note,
            ),
        )
    ).casefold()


class TableQuery(_Filters):
    status: RowKey | None = None
    text_grep: OneLine | None = Field(
        default=None,
        description="Case-insensitive substring of the ID, label, gene, change, contig, position, GT, status or note.",
    )
    sort_by: SortKey = "target_id"
    offset: StrictInt = Field(default=0, ge=0)
    limit: StrictInt | None = Field(default=None, ge=1)

    def _select(self, table: InvestigationTable) -> list[ObservedTargetRow]:
        needle = self.text_grep.casefold() if self.text_grep else None
        rows = [
            r
            for r in table.rows
            if (self.status is None or r.key == self.status)
            and self.matches(r)
            and (not needle or needle in _searchable(r))
        ]
        if self.sort_by == "position":
            rows.sort(
                key=lambda r: (r.contig or "", r.position or 0, target_id_sort_key(r.target_id))
            )
        elif self.sort_by == "target_id":
            rows.sort(key=lambda r: target_id_sort_key(r.target_id))
        else:
            sign = -1 if self.sort_by.endswith("_desc") else 1

            def order(r: ObservedTargetRow) -> tuple[bool, int, tuple[int, str]]:
                value = r.depth if self.sort_by.startswith("dp_") else r.genotype_quality
                return value is None, sign * (value or 0), target_id_sort_key(r.target_id)

            rows.sort(key=order)
        return rows

    def page(
        self, table: InvestigationTable, *, policy: InvestigationPolicy = INVESTIGATION_POLICY
    ) -> dict[str, object]:
        """Page and continue one validated query over the same recorded population."""
        matched = self._select(table)
        limit = min(self.limit or policy.default_page_limit, policy.max_page_limit)
        page = matched[self.offset : self.offset + limit]
        end = self.offset + len(page)
        cut = None
        if end < len(matched):
            following = self.validated_copy(update={"offset": end, "limit": limit})
            terms = ", ".join(
                f"{k}={v!r}" for k, v in following.model_dump(exclude_none=True).items()
            )
            cut = PacketCut(
                field="rows",
                omitted_count=len(matched) - end,
                why=f"bounded page limit ({limit}, max {policy.max_page_limit})",
                read_with=f"query_table({terms})",
            ).model_dump(mode="json")
        fields = {*TargetEvidence.model_fields, "gene", "target_id", "label", "differences"}
        return {
            "total_matched": len(matched),
            "offset": self.offset,
            "returned_count": len(page),
            "rows": [
                {
                    **r.model_dump(mode="json", include=fields),
                    "status": r.key,
                    "position_scope": "run"
                    if r.locus
                    else "stated"
                    if r.position_label
                    else "unknown",
                    "statement_ref": finding_reference(r),
                    **_source_preview(r),
                    "flanking_total_count": r.flanking_total_count,
                    "truncated_flanking_count": r.truncated_flanking_count,
                }
                for r in page
            ],
            "cut": cut,
        }


def target_detail(
    row: ObservedTargetRow,
    *,
    include_all_flanking: bool = False,
    policy: InvestigationPolicy = INVESTIGATION_POLICY,
) -> dict[str, object]:
    """Return one target, the nearest stored records and a way to request omitted rows."""
    records = row.flanking_records
    shown = records
    if not include_all_flanking and row.position is not None:
        shown = nearest_records(records, row.position, policy.detail_flanking_limit)
    cut = None
    if omitted := row.flanking_total_count - len(shown):
        why = f"Showing {len(shown)} of {len(records)} stored records nearest the target."
        how = []
        if len(shown) < len(records):
            how.append(f"get_target_detail(target_id={row.target_id!r}, include_all_flanking=True)")
        if row.truncated_flanking_count:
            why += f" The table omitted {row.truncated_flanking_count} other records."
            how.append(
                f"inspect_gvcf_window(target_id={row.target_id!r}) with a narrower flank if needed"
            )
        cut = PacketCut(
            field="flanking_records", omitted_count=omitted, why=why, read_with=" or ".join(how)
        ).model_dump(mode="json")
    return {
        **row.model_dump(mode="json", exclude={"flanking_records"}),
        "position_label": row.position_label,
        "statement_ref": finding_reference(row),
        "flanking_records": [r.model_dump(mode="json") for r in shown],
        "flanking_total_count": row.flanking_total_count,
        "cut": cut,
    }


def _source_preview(row: ObservedTargetRow, limit: int = 240) -> dict[str, object]:
    if not row.citations:
        return {}
    first = row.citations[0].line
    return {
        "source_line": first[:limit],
        "more_source": len(row.citations) > 1 or len(first) > limit,
    }
