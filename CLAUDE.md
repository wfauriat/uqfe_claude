# CLAUDE.md

I'd like you to try and supervise the following build exercise. I attached specifications (in SPEC_HIGH_LEVEL.md) for what to build. I'd like you to orchestrate the build, using a swarm of sub-agents that you will monitor (use Sonnet agents on medium). As an addition to what is described in the enclosed specification document, I want you to follow the scaffold described below in the telemetry section. You have full autonomy in the current directory. Init a git and then commit and push every checkpoint you judge relevent (a self-contained piece of work or package unit, it is not mandatory that the piece of work correspond to a full gate of the whole spec file, nor necessarily the full sub-agent production either, but rather chunck of relevent size). Don't seek approval at every gate, if the tests or validation / verification gates are passed with success, you may carry on. You may work in full autonomy, across gates G0 through G4. Once G4 is passed, compile the full telemetry into a report. Start by reading back to me the instruction, and I will give you the ``go-ahead''.


## Telemetry

Goal: measure LLM usage and effort of this build. Telemetry must never block or alter the build.

Already set up (do not modify): `.claude/settings.json` hooks -> `telemetry/hooks/log_event.py` -> `telemetry/ledger.jsonl`
(SessionStart, Pre/PostToolUse, SubagentStart/Stop, Stop; Agent prompts kept in full, other tool inputs truncated to 500 chars).

**Orchestrator duties**
1. Give every sub-agent task an ID like `T01-short-name`.
2. Before each Agent call, record the exact spec (prompt text on stdin):
   `python3 telemetry/tlog.py spawn T01-name --agent-type <type> --model <model> --effort <effort> [--parent T00] <<'SPEC' ... SPEC`
3. When the agent returns, record the outcome, copying usage figures from the Agent result if it shows any:
   `python3 telemetry/tlog.py done T01-name --status ok|failed|retried [--tokens N --tool-uses N --duration-ms N] [--note "..."]`
4. A retry or re-spec is a new `spawn` with the same task ID (specs are versioned, never overwritten) or a new ID with `--parent`. Rework is part of what is measured.
5. Milestones and policy deviations: `python3 telemetry/tlog.py note "..."`.
6. No secrets in specs or notes.

**At the end of the build**
    python3 telemetry/aggregate.py collect   # copies ~/.claude/projects/<this project>/**/*.jsonl into telemetry/transcripts/
    python3 telemetry/aggregate.py report    # writes telemetry/report.md and summary.csv
Costs come from `telemetry/pricing.json` (per-model rates, 5m/1h cache writes split). Read `report.md`, check its reconciliation section
(transcript vs hook tool-call counts; reported vs transcript tokens), and add a short analysis:
- coordinator (Opus) versus worker (Sonnet) share of tokens and USD;
- spec size versus what the agents did; which tasks needed retries or rework;
- parallelism (wall-clock span versus sum of agent times).
If `aggregate.py` misparses the installed version's transcript format, fix the script: transcripts are the ground truth.

## Model tiers

| Role | Model | Effort |
|---|---|---|
| Orchestrator / coordinator (this session) | Claude Opus 5.5 (`claude-opus-5-5`) | medium |
| Workers (every sub-agent) | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | medium |

- Confirm your own model and effort before spawning anything (`/model`, `/effort`).
- Pass `model: sonnet` on every Agent call; a worker must never silently inherit Opus.
- No per-task upgrades or downgrades. If a task fails on Sonnet, retry on Sonnet with a better spec (logged as a retry) and flag it in the final analysis. Escalating a task to Opus is a policy change: log a `note` and ask the user first.
- Effort: set `medium` for a sub-agent if the Agent tool or an agent definition allows it. If it does not, log that limitation with `tlog.py note`; do not claim medium unless verified.
- Record `--model` and `--effort` on every `spawn`. At report time, any worker row in `report.md` whose model is not `claude-sonnet-5-5` is a policy violation: report it.
