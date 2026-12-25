"""Agent contracts, policies, guards, prompt loading and the shared execution loop."""

from traceome.agents.guards import GuardConfig, StuckDetector, ToolLedger, result_fingerprint
from traceome.agents.loop_agent import (
    ASK_RESEARCHER,
    AgentModel,
    LoopAgent,
    ToolRefusal,
    build_loop_agent,
    is_scripted_model,
)
from traceome.agents.loop_policy import (
    LoopOverride,
    LoopPolicy,
    LoopSettings,
    RoleLoop,
    ToolLoopOverride,
)
from traceome.agents.outcomes import (
    AgentCheckpoint,
    AgentCompleted,
    AgentOutcome,
    AgentStopped,
    AgentUsageSummary,
    Continuation,
    DigestLine,
    PauseCause,
    Paused,
    ResearcherQuestion,
    StuckReport,
)
from traceome.agents.packets import PacketCut, check_packet_rows, clip_text_ends, whole_token_window
from traceome.agents.prompts import PromptSpec, load_prompt, render_prompt
from traceome.agents.runtime import run_agent_loop

__all__ = [
    "ASK_RESEARCHER",
    "AgentCheckpoint",
    "AgentCompleted",
    "AgentModel",
    "AgentOutcome",
    "AgentStopped",
    "AgentUsageSummary",
    "Continuation",
    "DigestLine",
    "GuardConfig",
    "LoopAgent",
    "LoopOverride",
    "LoopPolicy",
    "LoopSettings",
    "PacketCut",
    "PauseCause",
    "Paused",
    "PromptSpec",
    "ResearcherQuestion",
    "RoleLoop",
    "StuckDetector",
    "StuckReport",
    "ToolLedger",
    "ToolLoopOverride",
    "ToolRefusal",
    "build_loop_agent",
    "check_packet_rows",
    "clip_text_ends",
    "is_scripted_model",
    "load_prompt",
    "render_prompt",
    "result_fingerprint",
    "run_agent_loop",
    "whole_token_window",
]
