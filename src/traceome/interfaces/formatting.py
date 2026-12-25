"""Labels and order for the publication path and item history in the CLI and web UI."""

from traceome.domain.execution import RunActuals
from traceome.domain.exploration import ReaderUsage
from traceome.domain.item_trace import TraceQuestion
from traceome.domain.publication import PublicationPath, ReportEvent


def publication_steps(path: PublicationPath) -> tuple[tuple[str, ReportEvent], ...]:
    choice = "Explanation drafted" if path.explanation else "Explanation omitted"
    steps = [
        ("Appendix ends", path.boundary.appendix),
        ("Document frozen", path.boundary.frozen),
        (choice, path.choice),
        ("Publication requested", path.review),
        ("Publication approved", path.approval),
        ("Recorded findings published", path.facts),
    ]
    if path.explanation:
        steps.append(("Explanation published", path.explanation))
    return tuple(steps)


def question_path(question: TraceQuestion) -> str:
    parts = [f"Asked on {question.asked.original_target_id}"]
    if question.response_target_id:
        parts.append(f"Reviewed as {question.response_target_id}")
    if question.current_target_id:
        parts.append(f"Now {question.current_target_id}")
    parts.append(question.disposition.replace("_", " ").capitalize())
    return " · ".join(parts)


def question_reply(question: TraceQuestion) -> str:
    if question.reply:
        return f"Agent note ({question.reply.role}) · {question.reply.text}"
    if question.reply_status == "no_recorded_reply":
        return "Review completed without an item-specific reply."
    return "No completed response has been confirmed for this question."


def reader_failure(usage: ReaderUsage | None) -> str:
    """A failed question may incur charges beyond the responses recorded by the model client."""
    message = (
        "The reader could not verify an answer. Try a narrower question or check the model "
        "configuration. Live attempts may still incur charges."
    )
    if usage is None:
        return message + " Usage unavailable."
    unit = "response" if usage.requests == 1 else "responses"
    parts = [f"{usage.requests} model {unit}"]
    if usage.requests > usage.unmeasured_requests:
        parts.append(
            f"Token lower bound · {usage.input_tokens:,} input tokens and {usage.output_tokens:,} output tokens"
        )
    if usage.unmeasured_requests:
        parts.append(f"Usage not reported · {usage.unmeasured_requests}")
    return message + " " + " · ".join(parts)


def token_summary(actuals: RunActuals) -> str:
    responses = sum(row.requests for row in actuals.tokens)
    if not responses and not actuals.failed_requests:
        return "No model responses recorded"
    parts = [f"{responses} model responses"]
    if responses > actuals.unmeasured_requests:
        counts = f"{actuals.input_tokens:,} in / {actuals.output_tokens:,} out"
        prefix = (
            "Token lower bound"
            if actuals.unmeasured_requests or actuals.failed_requests
            else "Tokens"
        )
        parts.append(f"{prefix} · {counts}")
    if actuals.scripted_requests:
        parts.append(f"Scripted estimates · {actuals.scripted_requests}")
    if actuals.unmeasured_requests:
        parts.append(f"Usage not reported · {actuals.unmeasured_requests}")
    if actuals.failed_requests:
        parts.append(f"Failed requests without a model response · {actuals.failed_requests}")
    return " · ".join(parts)
