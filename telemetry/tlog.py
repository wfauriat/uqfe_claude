#!/usr/bin/env python3
"""Orchestrator ledger helper.
  spawn: echo "<spec text>" | tlog.py spawn T01-schema --agent-type general-purpose --model sonnet [--parent T00] [--effort medium]
         (saves stdin to telemetry/specs/<task>.md, appends a 'spawn' line)
  done:  tlog.py done T01-schema --status ok|failed|retried [--tokens N --tool-uses N --duration-ms N] [--note ...]
         (copy the usage figures from the Agent result when it provides them)
  note:  tlog.py note "free text"
"""
import argparse, json, os, sys, datetime
ROOT = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("kind", choices=["spawn", "done", "note"])
p.add_argument("task", nargs="?")
p.add_argument("--agent-type"); p.add_argument("--model"); p.add_argument("--effort"); p.add_argument("--parent")
p.add_argument("--status"); p.add_argument("--tokens", type=int); p.add_argument("--tool-uses", type=int)
p.add_argument("--duration-ms", type=int); p.add_argument("--note")
a = p.parse_args()
rec = {"ts": datetime.datetime.now(datetime.timezone.utc).isoformat(), "src": "orchestrator", "event": a.kind}
if a.kind == "note":
    rec["note"] = a.task
else:
    rec["task_id"] = a.task
    for k in ("agent_type", "model", "effort", "parent", "status", "tokens", "tool_uses", "duration_ms", "note"):
        v = getattr(a, k)
        if v is not None: rec[k] = v
    if a.kind == "spawn":
        spec = sys.stdin.read()
        sp = os.path.join(ROOT, "specs", f"{a.task}.md")
        n = 1
        while os.path.exists(sp):  # retries never overwrite earlier specs
            n += 1; sp = os.path.join(ROOT, "specs", f"{a.task}.v{n}.md")
        open(sp, "w").write(spec)
        rec["spec_file"] = os.path.relpath(sp, os.path.dirname(ROOT)); rec["spec_chars"] = len(spec)
with open(os.path.join(ROOT, "ledger.jsonl"), "a") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
