"""Offline examples use complete question forms. Unrecognised constraints need clarification."""

import re
from typing import Any

from traceome.domain.exploration import MAX_ANSWER_CARDS
from traceome.domain.publication import finding_label
from traceome.domain.vocab import ROW_KEYS

type Step = tuple[str, dict[str, Any]]
_STATUSES = {finding_label(key).lower(): key for key in ROW_KEYS} | {"no coverage": "no_coverage"}
_MEASURE = r"(?:depth|dp|genotype quality|quality|gq)"
_FIELD = rf"(?:{_MEASURE}|gt|genotype|ad|allele depths?|min_dp)"
_FIELDS = rf"{_FIELD}(?:(?:, |,? and ){_FIELD})*"
_METRIC = {
    "dp": "depth",
    "depth": "depth",
    "gq": "genotype_quality",
    "quality": "genotype_quality",
    "genotype quality": "genotype_quality",
}
_RANK = rf"(?:the )?(?:highest|greatest|maximum|top) (?:recorded )?({_MEASURE})"
_TARGETS = r"t-\d+(?:(?:, |,? and )t-\d+)*"
_TOPICS = {
    "stop": r"why did (?:it|the run) (?:stop|end early|fail)|stop reason",
    "papers": r"(?:show (?:the )?)?(?:papers|sources|citations|quotes)|which papers were cited",
    "comparison": r"(?:explain |show )?(?:the )?(?:saved |approved )?(?:comparison|proposal)",
    "highlights": r"(?:what were |show )?(?:the )?(?:saved |approved )?(?:highlights|explanation)",
    "omissions": r"(?:what was|which targets were) (?:excluded|removed|omitted)|(?:show )?(?:missing targets|omissions|exclusions)",
    "decisions": r"which decisions were made|(?:show )?(?:review )?(?:decisions|approvals|reviews)",
    "question": r"(?:what was |show )?(?:the )?(?:original question|original prompt|research goal)",
    "plan": r"what (?:pipeline|assembly|reference genome) was used|(?:show )?(?:the )?(?:approved )?plan",
    "outputs": r"what (?:outputs|files) were verified|(?:show )?(?:the )?(?:verified )?outputs",
    "overview": r"(?:show )?(?:summary|overview|findings|results|limits|thresholds)|what happened|summarize (?:the )?(?:run|results)",
}


def _minimum(metric: str, number: str, *, below: bool = False) -> dict[str, object]:
    return {
        "test": "below" if below else "passes",
        "minimum_depth": "off",
        "minimum_genotype_quality": "off",
        "minimum_" + _METRIC[metric]: int(number),
    }


def _rule(words: str) -> dict[str, object] | None:
    if m := re.fullmatch(_RANK, words):
        return {"test": "highest_depth" if _METRIC[m[1]] == "depth" else "highest_quality"}
    if m := re.fullmatch(
        rf"({_MEASURE}) (?:is )?(below|under|less than|lower than|at least|<|>=) ?([0-9]{{1,9}})",
        words,
    ):
        return _minimum(m[1], m[3], below=m[2] not in ("at least", ">="))
    if m := re.fullmatch(
        r"(fall below|fail|meet|pass) (?:the )?(?:saved |reviewed )?(?:minima|thresholds|limits|criteria)",
        words,
    ):
        return {
            "test": "below" if m[1] in ("fall below", "fail") else "passes",
            "minimum_depth": "reviewed",
            "minimum_genotype_quality": "reviewed",
        }
    if re.fullmatch(r"(?:any |recorded )?(?:ad|allele depths?)", words):
        return {"test": "has_ad"}
    if m := re.fullmatch(r"(list|call) the requested alt", words):
        return {"test": "lists_alt" if m[1] == "list" else "calls_alt"}
    return None


def _criteria(words: str) -> dict[str, object] | None:
    if rule := _rule(words):
        return {"scope": "all", "left": rule, "operation": "only"}
    parts = re.split(r" (and|or) ", words)
    if len(parts) == 3 and (left := _rule(parts[0])) and (right := _rule(parts[2])):
        return {
            "scope": "all",
            "left": left,
            "operation": "union" if parts[1] == "or" else "intersection",
            "right": right,
        }
    return None


def _targets(ids: list[str]) -> list[Step]:
    if len(ids) > MAX_ANSWER_CARDS:
        return []
    return [("inspect_target", {"target_id": key}) for key in ids]


def _phrase(question: str) -> str:
    return " ".join(question.split()).removesuffix("?").removesuffix(".")


def _words(question: str) -> str:
    return _phrase(question).lower()


def asks_for_fields(question: str) -> bool:
    return bool(
        re.fullmatch(rf"(?:what about|and|show) (?:its |their )?{_FIELDS}", _words(question))
    )


def script(question: str, history: list[str], previous_target: str | None = None) -> list[Step]:
    text = _words(question)
    if re.search(
        r"\b(re-?run|launch|delete|publish|approve|overwrite|edit|amend|save|write|cancel|start|re-?analyse)\b",
        text,
    ):
        return [("final_result", {"references": [], "reason": "new_work"})]
    for topic, pattern in _TOPICS.items():
        if re.fullmatch(pattern, text):
            return [("read_run", {"topic": topic})]
    if asks_for_fields(question):
        if previous_target:
            return _targets([previous_target])
        prior = script(history[-1], history[:-1]) if history else []
        return (
            prior
            if prior and prior[-1][0] in {"inspect_target", "find_targets", "compare_targets"}
            else []
        )
    if m := re.fullmatch(
        rf"(?:show |inspect |what (?:is|was) recorded for |what (?:are|is) (?:the )?(?:recorded )?{_FIELDS} (?:of|for) )?({_TARGETS})|what does (t-\d+) show",
        text,
    ):
        return _targets(list(dict.fromkeys(re.findall(r"T-\d+", text.upper()))))
    if m := re.fullmatch(
        rf"what if (?:we (?:raised|lowered|changed) )?({_MEASURE}) (?:to |were )?([0-9]{{1,9}})",
        text,
    ):
        change = "change_depth" if _METRIC[m[1]] == "depth" else "change_quality"
        return [
            (
                "compare_targets",
                {
                    "scope": "all",
                    "left": {"test": change, "minimum": int(m[2])},
                    "operation": "only",
                },
            )
        ]
    if (
        m := re.fullmatch(
            r"(?:which targets (?:are|have) |show (?:the )?)?(.+?)(?: targets)?",
            text.replace("-", " "),
        )
    ) and (status := _STATUSES.get(m[1])):
        return [("find_targets", {"text": f"status:{status}"})]
    if m := re.fullmatch(r"(?:find|look up|show) ([\w.:+-]{1,128})", _phrase(question), re.I):
        return [("find_targets", {"text": m[1]})]
    query = re.fullmatch(
        rf"(of those,? )?(?:which|how many)(?: targets?| of ({_TARGETS}))? (?:have |has )?(.+)",
        text,
    )
    if not query:
        return []
    followup, ids, criteria = query.groups()
    if (
        not followup
        and not ids
        and (
            m := re.fullmatch(
                rf"({_RANK}) (?:among|within) (?:those |targets )?with (.+)", criteria
            )
        )
    ):
        parent, rank = _criteria(m[3]), _rule(m[1])
        if parent and rank:
            return [
                ("compare_targets", parent),
                ("compare_targets", {"scope": "matches", "left": rank, "operation": "only"}),
            ]
        return []
    if not (params := _criteria(criteria)):
        return []
    if followup:
        prior = script(history[-1], history[:-1]) if history and not ids else []
        if not prior:
            return []
        source, args = prior[-1]
        search = source == "find_targets" or (
            source == "read_run" and args.get("topic") == "comparison"
        )
        if not search and (source != "compare_targets" or args["scope"] != "all"):
            return []
        return [*prior, ("compare_targets", {**params, "scope": "matches"})]
    if ids:
        params["scope"] = re.findall(r"T-\d+", ids.upper())
    return [("compare_targets", params)]
