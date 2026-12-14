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
    return dict(msgs={}, tools=collections.Counter(), first=None, last=None, model=None, prompt=None)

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
            for b in content or []:
                if isinstance(b, dict) and b.get("type") == "tool_use": a["tools"][b.get("name")] += 1
        wall = (a["last"] - a["first"]).total_seconds() if a["first"] and a["last"] else 0
        rows.append(dict(agent=k, model=a["model"] or "", turns=len(a["msgs"]), wall_s=round(wall, 1),
                         input=tot["in"], output=tot["out"], cache_read=tot["cr"], cache_write=tot["cw"], cw5=tot["cw5"], cw1=tot["cw1"], cost_usd=round(usd, 4),
                         tool_calls=sum(a["tools"].values()), tools=dict(a["tools"]), start=a["first"], end=a["last"],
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

def report():
    rows = analyse(); tasks, hooks, tool_hook, L = ledger()
    with open(os.path.join(ROOT, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f); cols = ["agent","model","turns","wall_s","input","output","cache_read","cache_write_5m","cache_write_1h","tool_calls","cost_usd","start","end"]
        w.writerow(cols); [w.writerow([r["cw5"] if c=="cache_write_5m" else r["cw1"] if c=="cache_write_1h" else r[c] for c in cols]) for r in rows]
    S = lambda c: sum(r[c] for r in rows)
    main = [r for r in rows if r["agent"].startswith("main:")]; sub = [r for r in rows if r["agent"].startswith("agent:")]
    span = ""
    if rows:
        s = min(r["start"] for r in rows if r["start"]); e = max(r["end"] for r in rows if r["end"])
        span = f"{(e-s).total_seconds():.0f}s ({s:%Y-%m-%d %H:%M:%S} to {e:%H:%M:%S} UTC)"
    o = ["# Build telemetry report", "", f"- Build wall-clock span: {span}",
         f"- Agents (transcripts): {len(main)} main, {len(sub)} sub-agent",
         f"- Sum of agent wall-clock: {S('wall_s'):.0f}s (vs span: parallelism indicator)",
         f"- Tokens: input {S('input'):,} | output {S('output'):,} | cache read {S('cache_read'):,} | cache write 5m {S('cw5'):,} / 1h {S('cw1'):,}",
         f"- Orchestrator (main) tokens in/out: {sum(r['input'] for r in main):,} / {sum(r['output'] for r in main):,}",
         f"- Sub-agent tokens in/out: {sum(r['input'] for r in sub):,} / {sum(r['output'] for r in sub):,}",
         f"- Tool calls: {S('tool_calls')} | est. cost USD: {sum(r['cost_usd'] for r in rows):.2f} (0 if pricing.json is unfilled)",
         f"- Hook events logged: {dict(hooks)}", "",
         "## Per agent", "", "| agent | model | turns | wall s | in | out | cache r | cache w 5m | cache w 1h | USD | tools | first prompt |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["start"] or datetime.min.replace(tzinfo=None) if False else r["agent"]):
        o.append(f"| {r['agent']} | {r['model']} | {r['turns']} | {r['wall_s']} | {r['input']:,} | {r['output']:,} | {r['cache_read']:,} | {r['cw5']:,} | {r['cw1']:,} | {r['cost_usd']:.4f} | {r['tool_calls']} {r['tools']} | {r['prompt'][:80].replace('|','/').replace(chr(10),' ')} |")
    o += ["", "## Tasks (orchestrator ledger)", "", "| task | spawns | status | spec | reported tokens | reported tools | reported s |", "|---|---|---|---|---|---|---|"]
    for k, t in tasks.items():
        o.append(f"| {k} | {t.get('spawns')} | {t.get('status')} | {t.get('spec')} | {t.get('reported_tokens')} | {t.get('reported_tools')} | {(t.get('reported_ms') or 0)/1000:.0f} |")
    o += ["", "## Reconciliation", "", f"- Tool calls: transcripts {S('tool_calls')} vs PostToolUse hooks {sum(tool_hook.values())} (differences are normal if transcripts are incomplete or hooks missed sub-agent calls; investigate large gaps)",
          "- Orchestrator-reported task tokens are sub-agent totals as given in Agent results; compare with per-agent transcript totals above."]
    open(os.path.join(ROOT, "report.md"), "w").write("\n".join(o) + "\n")
    print("wrote telemetry/report.md and summary.csv")

if __name__ == "__main__":
    {"collect": collect, "report": report}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
