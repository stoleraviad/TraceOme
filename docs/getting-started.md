# Getting Started

This guide covers running the offline Zero-GPU demo, exploring the Journey workspace, and configuring live runs on Nebius AI Cloud.

## Offline Zero-GPU demo

Use Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). No API keys or GPU are required.

```bash
git clone https://github.com/stoleraviad/TraceOme.git
cd TraceOme
uv sync --locked
uv run traceome web --demo --port 8090    # http://127.0.0.1:8090
```

Select **New run → Zero-GPU Demo Run** and press **Launch Demo Run**. The workspace follows the run through all four stages; choose **Review and decide** at each of the three demo gates. The demo executes the real stages, review logic, and report code using recorded external responses.

Prefer a terminal? Walk the same run interactively in the CLI:

```bash
uv run traceome run start --mode demo --interactive
```

## Exploring the Journey

Select a run to view the research question and current stage. All four stages stay visible in the header with the append-only Journey on the right.

- **Follow run** returns to the active stage.
- **Replay a review** shows what was known at a past gate without controls to mutate the run.
- **Explore** opens a read-only conversation grounded in the saved evidence of a published or stopped run.
- At Gate 3 or after publication, **Reporting** opens with the question and outcome counts. Choose a group, change **Group by**, and open a row:
  - **Why this item?** follows the claim into Investigation.
  - **View decisions** explains omissions.
  - **Standalone findings** opens the same selection in a separate reader with **Copy view**.
- For a published run, open `/reports/{run_id}` on the web server, or inspect entries programmatically via `uv run traceome run entries RUN_ID --json` / `--web-path`.

## Run controls walkthrough

The launch, review, and detailed report screens remain available at `/controls`. Choose **Open workspace** to inspect the selected run in the four-stage view.

| | |
| --- | --- |
| ![Launcher with the recorded-run picker](images/01-launcher.png) | ![Gate 1: execution plan, estimate, and planner note](images/02-gate1-and-live-feed.png) |
| **Launcher.** Pick a recorded run; the live Journey feed sits on the right. | **Gate 1 · Execution Plan.** Reference, targets, and GPU cost estimate wait for your approval. Agent prose is labelled separately from code facts. |
| ![Stage 2: Parabricks job heartbeat](images/03-live-stage2-heartbeat.png) | ![Gate 2: investigation outcome](images/04-gate2.png) |
| **Stage 2 · Execution.** Live SSE status bar tracks the Parabricks job heartbeat. | **Gate 2 · Investigation.** Each target's gVCF observation, grouped by status, before anything is reported. |
| ![Gate 3: frozen draft report](images/05-gate3-frozen-draft.png) | ![Published grounded report](images/06-grounded-report.png) |
| **Gate 3 · Publication.** Approve the exact draft bound to its content digest. | **Grounded report.** Every row shows its gVCF observation and verdict alongside actual job time and token use. |

## Cross-run reuse

Cross-run reuse is opt-in:

- Pass `--reuse` to `traceome run start` to check the configured source bucket at Gate 1.
- Set `TRACEOME_DEFAULT_REUSE_BUCKET` to override the default bucket, or pass `--reuse-bucket NAME` per run. New outputs are always written to the configured output bucket.
- Gate 1 surfaces compatible finished results first. For a full run, select an available `prepared`, `galaxy`, or `build` route to update the cost estimate.

## Live runs (Nebius AI Cloud)

Live mode runs NVIDIA Clara Parabricks jobs on Nebius H100 GPUs with S3 object storage and Nebius Token Factory LLMs.

1. Copy `.env.example` to `.env` and fill in your credentials.
2. Verify configuration with `uv run traceome config`.
3. Start the API and web workspace:
   ```bash
   uv run traceome serve
   uv run traceome web --api-url http://127.0.0.1:8000
   ```

## CLI review & server access

To review a pending gate from the CLI:

```bash
uv run traceome run status RUN_ID
uv run traceome review RUN_ID --request EVENT_ID --action approve
```

Keep the browser bound to loopback (`127.0.0.1`) for local use. Binding to a non-loopback address requires `--trusted-ingress` behind an authenticated reverse proxy. See [access and execution boundaries](architecture.md#browser-and-api) before deploying.
