"""Let the writer order recorded facts for one reviewed report."""

from pathlib import Path

from pydantic_ai import ModelRetry, RunContext

from traceome.agents.loop_agent import LoopAgent, build_loop_agent
from traceome.agents.prompts import PromptSpec, load_prompt
from traceome.domain.brief import AgentBrief
from traceome.domain.contracts import canonical_json
from traceome.workflows.agent_loop import loop_for
from traceome.workflows.policies import REPORTING_POLICY, ReportingPolicy
from traceome.workflows.reporting.models import ReportExplanationOutput
from traceome.workflows.reporting.packet import ExplainerPacket

_PROMPTS_DIR = Path(__file__).parent / "prompts"


def build_report_explainer_prompt(
    *,
    reference_genome: str,
    packet: ExplainerPacket,
) -> PromptSpec:
    """Load and render Stage 4's SHA-256 content-addressed ``report_explainer`` prompt."""
    return load_prompt(
        _PROMPTS_DIR / "report_explainer.md",
        "report_explainer",
        reference_genome=reference_genome,
        group_sections=", ".join(g.name for g in packet.groups) or "none",
        exception_ids=", ".join(e.target_id for e in packet.exceptions) or "none",
    )


def format_explainer_user_prompt(
    packet: ExplainerPacket,
    *,
    policy: ReportingPolicy = REPORTING_POLICY,
    brief: AgentBrief | None = None,
) -> str:
    """Serialize the bounded packet for the explainer."""
    payload = packet.payload(policy)
    if brief is not None:
        payload["working_context"] = brief.model_dump(mode="json")
    return "Select highlights from this report packet:\n" + canonical_json(payload)


def build_report_explainer_agent() -> LoopAgent[ExplainerPacket, ReportExplanationOutput]:
    """Build Stage 4's zero-network ``report_explainer`` agent with ADR 0051/0052 validation."""
    loop_agent = build_loop_agent(
        loop=loop_for("report_explainer"),
        deps_type=ExplainerPacket,
        output_type=ReportExplanationOutput,
    )

    @loop_agent.result_validator
    def verify_explanation(
        ctx: RunContext[ExplainerPacket],
        output: ReportExplanationOutput,
    ) -> ReportExplanationOutput:
        try:
            ctx.deps.resolve(output)
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc
        return output

    return loop_agent
