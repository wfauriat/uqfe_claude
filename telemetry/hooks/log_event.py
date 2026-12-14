#!/usr/bin/env python3
"""Hook logger: appends one JSON line per hook event to telemetry/ledger.jsonl.
Never fails the session: all errors are swallowed."""
import json, os, sys, datetime, time

MAX = 500  # truncate long strings (tool inputs/outputs) to keep the ledger small and avoid leaking content

def trunc(v, full_keys=()):
    if isinstance(v, str):
        return v if len(v) <= MAX else v[:MAX] + f"...[+{len(v)-MAX} chars]"
    if isinstance(v, dict):
        return {k: (x if k in full_keys else trunc(x)) for k, x in v.items()}
    if isinstance(v, list):
        return [trunc(x) for x in v[:20]]
    return v

try:
    d = json.load(sys.stdin)
    root = os.environ.get("CLAUDE_PROJECT_DIR") or d.get("cwd") or "."
    ev = d.get("hook_event_name")
    rec = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mono": time.time(),
        "src": "hook",
        "event": ev,
        "session_id": d.get("session_id"),
        "agent_id": d.get("agent_id"),
        "agent_type": d.get("agent_type"),
        "tool": d.get("tool_name"),
        "tool_use_id": d.get("tool_use_id"),
        "transcript_path": d.get("transcript_path"),
        "agent_transcript_path": d.get("agent_transcript_path"),
    }
    ti = d.get("tool_input")
    if ti is not None:
        # keep the full sub-agent prompt (the "spec") for Agent/Task calls
        rec["tool_input"] = trunc(ti, full_keys=("prompt",) if d.get("tool_name") in ("Agent", "Task") else ())
    if ev == "PostToolUse" and d.get("tool_response") is not None:
        r = d["tool_response"]
        rec["tool_response"] = trunc(r) if not isinstance(r, str) else trunc(r)
    rec = {k: v for k, v in rec.items() if v is not None}
    path = os.path.join(root, "telemetry", "ledger.jsonl")
    with open(path, "a") as f:  # single small write: effectively atomic with O_APPEND
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
except Exception:
    pass
sys.exit(0)
