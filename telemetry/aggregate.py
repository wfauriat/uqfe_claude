#!/usr/bin/env python3
"""Telemetry aggregation.
  aggregate.py collect   copy this project's Claude Code transcripts into telemetry/transcripts/
  aggregate.py report    build telemetry/summary.csv and telemetry/report.md
Handles both layouts: sub-agents in separate files (<session>/subagents/agent-*.jsonl)
and sub-agent messages inline in the session file (isSidechain / agentId fields)."""
import sys, os, re, json, glob, csv, shutil, collections
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(ROOT)
TR = os.path.join(ROOT, "transcripts")

def collect():
    slug = re.sub(r"[^A-Za-z0-9]", "-", PROJ)
    src = os.path.expanduser(f"~/.claude/projects/{slug}")
    if not os.path.isdir(src):
        sys.exit(f"no transcript dir: {src}")
    n = 0
    for f in glob.glob(src + "/**/*.jsonl", recursive=True):
        dst = os.path.join(TR, os.path.relpath(f, src))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(f, dst); n += 1
    print(f"copied {n} transcript files from {src}")

def pt(s):
    try: return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception: return None

def load_jsonl(p):
    out = []
    for line in open(p, errors="replace"):
        try: out.append(json.loads(line))
        except Exception: pass
    return out

def agent_key(path, e):
    m = re.search(r"agent-([^/]+)\.jsonl$", path)
    if m: return "agent:" + m.group(1)
    if e.get("isSidechain") and e.get("agentId"): return "agent:" + e["agentId"]
    return "main:" + os.path.basename(path).replace(".jsonl", "")[:8]

def blank():
    return dict(msgs={}, tools=collections.Counter(), tool_ids=set(), first=None, last=None, model=None, prompt=None, session=None)

def analyse():
    A = collections.defaultdict(blank)
    for path in glob.glob(TR + "/**/*.jsonl", recursive=True):
        for e in load_jsonl(path):
            k = agent_key(path, e); a = A[k]
            t = pt(e.get("timestamp", "")) 
            if t:
                a["first"] = min(a["first"], t) if a["first"] else t
                a["last"] = max(a["last"], t) if a["last"] else t
            m = e.get("message") or {}
            if e.get("type") == "user" and a["prompt"] is None and k.startswith("agent:"):
                c = m.get("content")
                a["prompt"] = c if isinstance(c, str) else json.dumps(c)[:2000]
            a["session"] = a["session"] or e.get("sessionId")
            if e.get("type") == "assistant":
                # FIX (coordinator, G4): one API message is written as several transcript lines (one
                # per content block) sharing message.id; count tool_use blocks on every line, once per id.
                for b in m.get("content") or []:
                    if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id") not in a["tool_ids"]:
                        a["tool_ids"].add(b.get("id")); a["tools"][b.get("name")] += 1
            if e.get("type") == "assistant" and m.get("usage"):
                mid = m.get("id") or e.get("uuid")
                u = m["usage"]; prev = a["msgs"].get(mid)
                if prev is None or u.get("output_tokens", 0) >= prev[0].get("output_tokens", 0):
                    a["msgs"][mid] = (u, m.get("model"), m.get("content"))
    rows = []
    for k, a in A.items():
        tot = collections.Counter(); usd = 0.0
        for u, model, content in a["msgs"].values():
            tot["in"] += u.get("input_tokens", 0); tot["out"] += u.get("output_tokens", 0)
            tot["cr"] += u.get("cache_read_input_tokens", 0); tot["cw"] += u.get("cache_creation_input_tokens", 0)
            cc = u.get("cache_creation") or {}
            w1 = cc.get("ephemeral_1h_input_tokens", 0)
            w5 = cc.get("ephemeral_5m_input_tokens", u.get("cache_creation_input_tokens", 0) - w1)  # no breakdown -> assume 5m
            tot["cw5"] += w5; tot["cw1"] += w1
            a["model"] = model or a["model"]
            usd += msg_cost(model or "", u.get("input_tokens", 0), u.get("output_tokens", 0), u.get("cache_read_input_tokens", 0), w5, w1)
        wall = (a["last"] - a["first"]).total_seconds() if a["first"] and a["last"] else 0
        rows.append(dict(agent=k, model=a["model"] or "", turns=len(a["msgs"]), wall_s=round(wall, 1),
                         input=tot["in"], output=tot["out"], cache_read=tot["cr"], cache_write=tot["cw"], cw5=tot["cw5"], cw1=tot["cw1"], cost_usd=round(usd, 4),
                         tool_calls=sum(a["tools"].values()), tools=dict(a["tools"]), start=a["first"], end=a["last"], session=a["session"],
                         prompt=(a["prompt"] or "")[:200]))
    return rows

def ledger():
    p = os.path.join(ROOT, "ledger.jsonl"); L = load_jsonl(p) if os.path.exists(p) else []
    tasks = collections.defaultdict(dict)
    for e in L:
        if e.get("src") == "orchestrator" and e.get("task_id"):
            t = tasks[e["task_id"]]
            if e["event"] == "spawn": t.setdefault("spawns", 0); t["spawns"] += 1; t.update(spec=e.get("spec_file"), model=e.get("model"), t0=e["ts"], parent=e.get("parent"))
            if e["event"] == "done": t.update(status=e.get("status"), reported_tokens=e.get("tokens"), reported_tools=e.get("tool_uses"), reported_ms=e.get("duration_ms"), t1=e["ts"])
    hooks = collections.Counter(e.get("event") for e in L if e.get("src") == "hook")
    tool_hook = collections.Counter(e.get("tool") for e in L if e.get("event") == "PostToolUse")
    return tasks, hooks, tool_hook, L

PR = json.load(open(os.path.join(ROOT, "pricing.json")))

def msg_cost(model, inp, out, cr, w5, w1):
    keys = sorted((k for k in PR if not k.startswith("_") and k != "default" and k in model), key=len, reverse=True)
    p = PR[keys[0]] if keys else PR["default"]
    lc = p.get("long_context")
    if lc and inp + cr + w5 + w1 > lc["threshold_prompt_tokens"]:
        p = {**p, **lc}  # per-request pricing tier (Haiku 5.5: prompt > 100K)
    return (inp*p["input"] + out*p["output"] + cr*p["cache_read"] + w5*p["cache_write_5m"] + w1*p["cache_write_1h"]) / 1e6

def _task_of(r, tasks):
    """Map a sub-agent transcript to its ledger task id (prompt names it, or spec text matches)."""
    m = re.search(r"You are task (T\d+[\w-]*)", r["prompt"] or "")
    if m: return m.group(1).rstrip(".")
    for k, tk in tasks.items():
        sf = tk.get("spec") and os.path.join(PROJ, tk["spec"])
        if sf and os.path.exists(sf) and (r["prompt"] or "")[:150] and (r["prompt"] or "")[:150] in open(sf).read():
            return k
    return ""

def _concurrency(iv):
    """Union length, max and time-averaged concurrency of [start, end] intervals."""
    ev = sorted([(s, 1) for s, e in iv] + [(e, -1) for s, e in iv])
    cur = mx = 0; last = None; union = area = 0.0
    for x, d in ev:
        if last is not None and cur > 0:
            dt = (x - last).total_seconds(); union += dt; area += cur * dt
        cur += d; mx = max(mx, cur); last = x
    return union, mx, (area / union if union else 0.0)

def report():
    rows = analyse(); tasks, hooks, tool_hook, L = ledger()
    # FIX (coordinator, G4): only sessions of this build (SessionStart hook in the ledger) are counted;
    # other sessions found in the project transcript dir are listed separately and excluded.
    build_sessions = {e.get("session_id") for e in L if e.get("src") == "hook" and e.get("event") == "SessionStart"}
    def in_build(r):
        if not build_sessions: return True
        sid = r.get("session") or ""
        return sid in build_sessions or any(r["agent"].endswith(s[:8]) for s in build_sessions)
    excluded = [r for r in rows if not in_build(r)]
    rows = [r for r in rows if in_build(r)]
    for r in rows: r["task"] = _task_of(r, tasks) if r["agent"].startswith("agent:") else "(coordinator)"
    with open(os.path.join(ROOT, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f); cols = ["agent","task","model","turns","wall_s","input","output","cache_read","cache_write_5m","cache_write_1h","tool_calls","cost_usd","start","end"]
        w.writerow(cols); [w.writerow([r["cw5"] if c=="cache_write_5m" else r["cw1"] if c=="cache_write_1h" else r[c] for c in cols]) for r in rows]
    S = lambda c, rr=rows: sum(r[c] for r in rr)
    main = [r for r in rows if r["agent"].startswith("main:")]; sub = [r for r in rows if r["agent"].startswith("agent:")]
    span = ""; span_s = 0.0
    if rows:
        s = min(r["start"] for r in rows if r["start"]); e = max(r["end"] for r in rows if r["end"])
        span_s = (e - s).total_seconds()
        span = f"{span_s:.0f}s ({s:%Y-%m-%d %H:%M:%S} to {e:%H:%M:%S} UTC)"
    tot_tok = lambda rr: sum(r["input"] + r["output"] + r["cache_read"] + r["cache_write"] for r in rr)
    o = ["# Build telemetry report", "", f"- Build wall-clock span: {span}",
         f"- Agents (transcripts): {len(main)} main, {len(sub)} sub-agent" + (f" ({len(excluded)} non-build session(s) excluded, see below)" if excluded else ""),
         f"- Sum of agent wall-clock: {S('wall_s'):.0f}s (vs span: parallelism indicator)",
         f"- Tokens: input {S('input'):,} | output {S('output'):,} | cache read {S('cache_read'):,} | cache write 5m {S('cw5'):,} / 1h {S('cw1'):,}",
         f"- Orchestrator (main) tokens in/out: {sum(r['input'] for r in main):,} / {sum(r['output'] for r in main):,}",
         f"- Sub-agent tokens in/out: {sum(r['input'] for r in sub):,} / {sum(r['output'] for r in sub):,}",
         f"- Tool calls: {S('tool_calls')} | est. cost USD: {sum(r['cost_usd'] for r in rows):.2f} (0 if pricing.json is unfilled)",
         f"- Hook events logged: {dict(hooks)}", ""]
    # coordinator vs workers
    o += ["## Coordinator vs workers", "", "| role | model(s) | agents | output tokens | all tokens (in+out+cache r/w) | USD | share of USD |", "|---|---|---|---|---|---|---|"]
    usd_all = sum(r["cost_usd"] for r in rows) or 1.0
    for name, rr in (("coordinator", main), ("workers", sub)):
        o.append(f"| {name} | {', '.join(sorted({r['model'] for r in rr}))} | {len(rr)} | {S('output', rr):,} | {tot_tok(rr):,} | {sum(r['cost_usd'] for r in rr):.2f} | {100*sum(r['cost_usd'] for r in rr)/usd_all:.1f} % |")
    viol = [r for r in sub if "sonnet-5-5" not in (r["model"] or "")]
    o += ["", f"- Policy check (workers must be claude-sonnet-5-5): {'no violation' if not viol else 'VIOLATIONS: ' + ', '.join(r['agent'] + ' ' + r['model'] for r in viol)}"]
    cviol = [r for r in main if "opus-5-5" not in (r["model"] or "")]
    o += [f"- Coordinator model check (claude-opus-5-5): {'ok' if not cviol else 'MISMATCH: ' + ', '.join(r['agent'] + ' ' + r['model'] for r in cviol)}", ""]
    # parallelism
    iv = [(r["start"], r["end"]) for r in sub if r["start"] and r["end"]]
    union, mx, avg = _concurrency(iv) if iv else (0, 0, 0)
    o += ["## Parallelism", "", f"- Span {span_s:.0f}s; sum of sub-agent wall {S('wall_s', sub):.0f}s; sub-agents active (union) {union:.0f}s;",
          f"  max concurrent sub-agents {mx}; mean concurrency while any active {avg:.2f}; sum/span = {S('wall_s', sub)/span_s if span_s else 0:.2f}.", ""]
    o += ["## Per agent", "", "| agent | task | model | turns | wall s | in | out | cache r | cache w 5m | cache w 1h | USD | tools | first prompt |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["start"].timestamp() if r["start"] else 0):
        o.append(f"| {r['agent']} | {r['task']} | {r['model']} | {r['turns']} | {r['wall_s']} | {r['input']:,} | {r['output']:,} | {r['cache_read']:,} | {r['cw5']:,} | {r['cw1']:,} | {r['cost_usd']:.4f} | {r['tool_calls']} {r['tools']} | {r['prompt'][:80].replace('|','/').replace(chr(10),' ')} |")
    o += ["", "## Tasks (orchestrator ledger)", "", "| task | spawns | status | model | spec | spec chars | reported tokens | reported tools | reported s |", "|---|---|---|---|---|---|---|---|---|"]
    # FIX (coordinator): re-specs are versioned spawns of the same task; report first + total spec size.
    spec_v = collections.defaultdict(list)
    for e in L:
        if e.get("src") == "orchestrator" and e.get("event") == "spawn": spec_v[e["task_id"]].append(e.get("spec_chars") or 0)
    spec_chars = {k: (f"{v[0]}" if len(v) == 1 else f"{v[0]} (+{sum(v[1:])} in {len(v)-1} re-spec)") for k, v in spec_v.items()}
    for k, tk in tasks.items():
        o.append(f"| {k} | {tk.get('spawns')} | {tk.get('status')} | {tk.get('model')} | {tk.get('spec')} | {spec_chars.get(k)} | {tk.get('reported_tokens')} | {tk.get('reported_tools')} | {(tk.get('reported_ms') or 0)/1000:.0f} |")
    # reconciliation
    hook_by_agent = collections.Counter((e.get("agent_id") or "main") for e in L if e.get("src") == "hook" and e.get("event") == "PostToolUse" and (e.get("session_id") in build_sessions or not build_sessions))
    o += ["", "## Reconciliation", "",
          f"- Tool calls (build sessions): transcripts {S('tool_calls')} vs PostToolUse hooks {sum(hook_by_agent.values())}.",
          "- Per agent: transcript tool_use blocks (deduplicated by id) vs PostToolUse hooks; reported = figures copied from the Agent result into the ledger (`subagent_tokens` there is the sub-agent's own token count as reported by the harness, compared with transcript output and total tokens).", "",
          "| agent | task | transcript tools | hook tools | reported tools | transcript out | transcript total tok | reported tokens |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["start"].timestamp() if r["start"] else 0):
        aid = r["agent"].split(":", 1)[1]
        hk = hook_by_agent.get("main", 0) if r["agent"].startswith("main:") else hook_by_agent.get(aid, 0)
        tk = tasks.get(r["task"], {})
        o.append(f"| {r['agent']} | {r['task']} | {r['tool_calls']} | {hk} | {tk.get('reported_tools', '')} | {r['output']:,} | {r['input']+r['output']+r['cache_read']+r['cache_write']:,} | {tk.get('reported_tokens', '')} |")
    if excluded:
        o += ["", "## Excluded sessions (not part of this build)", ""]
        for r in excluded:
            o.append(f"- {r['agent']} model {r['model']}, {r['start']:%H:%M}–{r['end']:%H:%M} UTC, {r['turns']} turns, USD {r['cost_usd']:.2f}: no SessionStart hook of the build; excluded from totals.")
    # Coordinator-written sections (kept in separate files so the report regenerates in one command):
    # CPU.md from telemetry/cpu_usage.py, ANALYSIS.md written after reading this report.
    for extra in ("CPU.md", "ANALYSIS.md"):
        fp = os.path.join(ROOT, extra)
        if os.path.exists(fp):
            o += ["", open(fp).read().rstrip()]
    open(os.path.join(ROOT, "report.md"), "w").write("\n".join(o) + "\n")
    print("wrote telemetry/report.md and summary.csv")

if __name__ == "__main__":
    {"collect": collect, "report": report}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
