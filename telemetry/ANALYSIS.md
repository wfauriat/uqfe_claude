## Analysis (coordinator, written after the final `aggregate.py report`)

Figures as of the final regeneration (21:25 UTC). The coordinator session keeps accruing tokens until it ends; rerun `aggregate.py collect && aggregate.py report` for later totals.

Scope: one coordinator session (Claude Opus 5.5, effort medium) and 18 Sonnet 5.5 sub-agents
(medium effort, set through the Agent tool's `effort` parameter, recorded on every `spawn`, and VERIFIED in the transcripts: every API request of all 18 workers and of the coordinator carries `"effort":"medium"`). One
earlier, unrelated Sonnet session in the same project directory (16:44–16:54 UTC, before the go-ahead) is
excluded; see "Excluded sessions". Ledger timestamps are UTC; some note texts quote local time (UTC+1).

### Coordinator vs workers
| role | model | agents | output tokens | all tokens | USD | share |
|---|---|---|---|---|---|---|
| coordinator | claude-opus-5-5 | 1 | 213,114 (18.0 %) | 49.4 M (32.3 %) | 16.92 | 36.9 % |
| workers | claude-sonnet-5-5 | 18 | 973,318 (82.0 %) | 103.5 M (67.7 %) | 28.91 | 63.1 % |
| total | | 19 | 1,186,432 | 152.9 M | 45.83 | |
- The coordinator produced ~18 % of output tokens but ~37 % of the cost. Its cost is
  mostly cache reads of a long, growing context (Opus rates, 1 h cache writes). The workers' cost is spread
  over many short contexts (5 min cache writes).
- Policy: every worker row is `claude-sonnet-5-5` (no violation); the coordinator is `claude-opus-5-5`.
  No task was escalated to Opus.

### Spec size vs what the agents did
- Specs are compact and uniform: 5.5–8.3 k characters each (task text plus a shared preamble, and for
  G4/WP5 a shared context block). The Agent prompt itself was a 1-line pointer to the logged spec file, so
  the recorded spec is exactly what each worker read. T00, the 0.8 k-character web check, is the
  exception.
- Effort is not proportional to spec size. Output tokens range 14 k–117 k and tool calls 7–131 for specs of
  similar length. The heavy tail is the compute-bound tasks: T07 (2D-2 on level 2), T09 (steady study),
  T10 (onset map) and T11 (periodic study). Most of their tool calls are polling of background runs, and
  their wall time is solver time, not reasoning. The pure-code tasks (T01–T06, T08, T12–T16) finished in
  3–22 min.

### Retries and rework
- No worker failed and none was respawned (`spawns` = 1 for every task except the re-specs below).
- Re-specs recorded as versioned spawns:
  - T11: v2 compute dial-down, v3 level-0-only, v4 stop at 160 runs plus trimmed analysis. All three were
    user-driven scope changes.
  - T10: v2 added the steady-overlap estimate; v3 stopped the level-1 check and the long validation run.
- Rework caused by defects:
  - T09 found a real solver bug: the `ufe.dfg.steady` cache key was missing `U_max`. It silently
    corrupted 11 of 568 sensitivity rows. T09 re-ran them, and the coordinator fixed the key and added a
    regression test.
  - The coordinator fixed a min-angle bug in T01's quality metric.
  - T09 killed and relaunched its coverage stage after the BLAS-thread oversubscription.
- Process rework from resource incidents: the CPU oversubscription and the memory squeeze (T10
  stability workers, fixed with `maxtasksperchild=1`) cost re-launches and slow-downs, but no results.
- Open quality debt at report time: per-step history stored in unsteady `info` (~1 MB JSON per Study run); level-1 Re_c checked at 8/83 points; 32-point periodic test set; wide binomial CIs on calibration coverage (10–24 truths); stretch goals U-h/U-i and parametric derivatives not done.

### Parallelism
- Build span 4.15 h (includes the post-build reporting phase); sum of sub-agent wall time 12.2 h; sub-agents active (union) 3.82 h.
  Concurrency: max 7, mean 3.20 while any sub-agent was active.
- Waves:
  - G1: 5 workers in parallel, all done in ~5 min.
  - G2: 2 in parallel.
  - G3/G4: overlapping T09, T10 and T11, with G4 started early at the user's request.
  - WP5: 4 GUI workers in parallel on frozen interface stubs, integrated without API mismatches.
- The wall clock is set by solver compute, not by agent reasoning:
  - DFG 2D-2 level-2 runs took 36–49 min each.
  - The steady study pipeline ran ~45 min.
  - The onset map and the periodic study ran > 2 h on a machine with 10 physical cores.
- The binding constraints were CPU and RAM on the shared machine. Agent concurrency was not; it was
  deliberately capped once the machine saturated.

### Reconciliation
- Tool calls: the transcripts carry 1043 tool_use blocks (deduplicated by id) and the
  PostToolUse hooks logged 989.
  - Per agent, the transcript count is the ledger-reported count + 1, because `SubagentHandback` is not
    counted in the Agent result.
  - The hook count is lower for long-running agents. The tool calls without a PostToolUse event are
    `SubagentHandback` and long-running/background `Bash`/`Monitor` calls.
- Tokens: the `subagent_tokens` copied from Agent results into the ledger are not cumulative usage. They
  track the size of the sub-agent's final context: e.g. T09 reported 266 k against 23 M total
  (mostly cache reads) and 117 k output in its transcript. The transcript figures are used for cost.
- Parser fixes made to `aggregate.py` (transcripts are ground truth):
  1. One API message is written as several transcript lines; tool_use blocks are now counted on every
     line, deduplicated by id. The coordinator was undercounted at 106 vs 126.
  2. Sessions without a build SessionStart hook are excluded and listed separately.
  3. Added: task mapping, coordinator/worker split, policy check, parallelism metrics, per-agent
     reconciliation.

### Spec size (with re-specs)
Re-specs add little text but are where rework shows:
- T10: 7.0 k chars + 0.8 k in 2 re-specs.
- T11: 8.1 k + 1.9 k in 3 re-specs.
- T17: 7.7 k + 3.1 k in 1 re-spec (the snapshot-animation feature).

The scope changes came from the user (compute dial-downs, GUI work package, animation), not from
worker failures.

### Timeline and scope
- G0 17:16 UTC; G1 passed 17:28; G2 passed 19:05; G3 passed ~19:36; G4 passed 21:07 UTC.
- The WP5 workbench GUI (user-requested, outside SPEC §9) ran 20:05–21:18 UTC in parallel with G4.
- About a quarter of the coordinator's tokens went to monitoring and user status checks. These include
  resource triage (CPU oversubscription, a memory squeeze, two never-ending watcher loops left by
  workers), not only orchestration proper.
- The coordinator's context grew over 4 h, and cache reads of that context dominate its cost.

### CPU time
See the "CPU time" section, produced by `telemetry/cpu_usage.py`:
- About 46 logical-CPU-hours of machine time, against 46 USD of LLM usage.
- Recorded solver campaigns: 26 core-hours, 13 of them in the periodic study's level-0 training set.
- Machine-side compute, not tokens, set the wall clock from G3 onward.

### Takeaways
1. Frozen interfaces written by the coordinator before each parallel wave (Mesh/Model contracts,
   DFGConfig, workbench stubs) allowed 4–5 workers per wave with zero merge conflicts and no API-mismatch
   rework.
2. The one real correctness bug (a cache key) was caught by a downstream worker through a science-level
   check: a Sobol index looked wrong. It was not caught by unit tests. The dimensional-analysis check
   and known-answer tests paid off.
3. On a single workstation (≈ 46 CPU-hours used in 4.1 h on 10 physical cores), the CPU/RAM budget across concurrent compute-heavy workers needs explicit
   policing: single-thread BLAS, per-worker process caps, `maxtasksperchild`. Agent concurrency was not the
   bottleneck.
