# The default agent loop

Planning, investigation and reporting use the same runtime. This package can read domain types. It cannot import workflows, adapters or delivery code.

```mermaid
flowchart LR
    Prep["loop_policy.py + prompts.py + packets.py"] --> Run["runtime.py + loop_agent.py"]
    Run --> Att["attempt.py (AgentAttempt)<br/>ack-chained receipts"]
    Att --> Tools["guards.py<br/>repeat detection + ToolLedger"]
    Tools -->|progress| Run
    Tools -->|refused| Out["outcomes.py"]
    Run --> Out
    Out --> Done["Completed (accepted output)"]
    Out --> Pause["Paused (researcher question)"]
    Out --> Stop["Stopped / Fault (checkpointed)"]
```

## Follow one attempt

1. [Loop policy](loop_policy.py) resolves the limits for the role and each tool. [Prompts](prompts.py) loads a template and records its digest. [Packets](packets.py) selects complete rows and records omissions.
2. [Loop agent](loop_agent.py) builds the agent and its output validator. [Runtime](runtime.py) runs the model loop. [AgentAttempt](attempt.py) records starts, turns, retries, calls and outcomes. A write becomes the parent of the next receipt only after the store acknowledges it. The model carries its own request settings.
3. [Guards](guards.py) compares a call with earlier calls for the same item or run (`ToolLedger` makes returned values available for validation; refused results stay out of the ledger and cache). A changed result or a change in working state can count as progress.
4. [Outcomes](outcomes.py) describes a completion, pause, stop, model fault reporting (without copying provider text), and checkpoint recovery from recorded inputs.
5. [Agent records](../domain/agent_records.py) check each event against its attempt. Both the incremental feed and full replay use `advance_agent`. Use `project_agent_runs` to retrieve accepted results, usage and the ordered calls behind each attempt.

## Continue a pause

A pause stores the question and notes once under `AgentRunFinished.pause`. The saved transcript is an artifact, or an inline value when the caller has no artifact store. A researcher answer completes a deferred question. Other pauses resume with the reason and the approved instruction. The new attempt gets a fresh budget and retains the earlier calls for repeat detection. An amendment starts fresh work.
