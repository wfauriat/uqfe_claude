#!/usr/bin/env python3
"""Build a self-contained HTML digest of the coordinator session transcript.

  python3 telemetry/digest.py [transcript.jsonl] [out.html]

Default input: the build session (SessionStart hook in ledger.jsonl) under telemetry/transcripts/
(run `aggregate.py collect` first). Output: telemetry/digest.html (no external assets).
Shown: user prompts, assistant text, tool calls + results (folded), agent hand-backs and background
notifications (folded), timestamps and elapsed times. Hidden: thinking blocks, harness bookkeeping
records, <system-reminder> blocks; e-mail addresses are redacted.
"""

import glob
import json
import os
import re
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
SYSREM = re.compile(r"<system-reminder[^>]*>.*?</system-reminder[^>]*>", re.S)
MAX_RESULT = 4000
MAX_INPUT = 6000


def clean(s: str) -> str:
    return EMAIL.sub("[email redacted]", SYSREM.sub("", s or "")).strip()


def build_session() -> str:
    led = os.path.join(ROOT, "ledger.jsonl")
    sid = None
    for line in open(led):
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("src") == "hook" and e.get("event") == "SessionStart":
            sid = e.get("session_id")
    cands = glob.glob(os.path.join(ROOT, "transcripts", f"{sid}.jsonl")) if sid else []
    if not cands:
        sys.exit("build transcript not found; run telemetry/aggregate.py collect first")
    return cands[0]


def classify_user_text(s: str) -> str:
    if "<agent-message" in s or "[Subagent hand-back]" in s:
        return "handback"
    if "<task-notification" in s:
        return "notification"
    if "<command-name>" in s or "<local-command" in s:
        return "command"
    return "user"


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    out = []
    for b in content or []:
        if isinstance(b, dict) and b.get("type") == "text":
            out.append(b.get("text", ""))
        elif isinstance(b, str):
            out.append(b)
    return "\n".join(out)


def result_text(content) -> str:
    if isinstance(content, str):
        return content
    out = []
    for b in content or []:
        if isinstance(b, dict):
            if b.get("type") == "text":
                out.append(b.get("text", ""))
            elif b.get("type") == "image":
                out.append("[image]")
    return "\n".join(out)


def tool_summary(name: str, inp: dict) -> str:
    if name == "Bash":
        return inp.get("description") or inp.get("command", "")[:120]
    if name in ("Read", "Write", "Edit"):
        return inp.get("file_path", "")
    if name == "Agent":
        return inp.get("description", "")
    if name == "SendMessage":
        return f"to {inp.get('to', '')}: {inp.get('summary', '')}"
    return ", ".join(f"{k}={str(v)[:40]}" for k, v in list(inp.items())[:3])


def _flatten(o) -> str:
    """All string leaves of a JSON record, concatenated."""
    if isinstance(o, str):
        return o
    if isinstance(o, dict):
        return "\n".join(_flatten(v) for v in o.values())
    if isinstance(o, list):
        return "\n".join(_flatten(v) for v in o)
    return ""


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else build_session()
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "digest.html")
    events, by_tool, seen, seen_text = [], {}, set(), set()
    for line in open(src, errors="replace"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        t, ts = e.get("type"), e.get("timestamp")
        m = e.get("message") or {}
        if t == "user" and not e.get("isMeta"):
            c = m.get("content")
            if isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c):
                for b in c:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        ev = by_tool.get(b.get("tool_use_id"))
                        if ev is not None:
                            r = clean(result_text(b.get("content")))
                            ev["result"] = r[:MAX_RESULT] + ("\n… [truncated]" if len(r) > MAX_RESULT else "")
                            ev["error"] = bool(b.get("is_error"))
                            ev["t_end"] = ts
                continue
            s = clean(text_of(c))
            if s and s[:200] not in seen_text:
                seen_text.add(s[:200])
                events.append({"kind": classify_user_text(s), "ts": ts, "text": s})
        elif t == "attachment" and (e.get("attachment") or {}).get("type") == "queued_command":
            # Agent hand-backs, background notifications and prompts typed while busy are delivered
            # as queued commands (attachment records), not as user messages.
            s = clean(str((e.get("attachment") or {}).get("prompt", "")))
            if s and s[:200] not in seen_text:
                seen_text.add(s[:200])
                events.append({"kind": classify_user_text(s), "ts": ts, "text": s})
        elif t == "assistant":
            for b in m.get("content") or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text" and b.get("text", "").strip():
                    key = (m.get("id"), b["text"][:80])
                    if key in seen:
                        continue
                    seen.add(key)
                    events.append({"kind": "assistant", "ts": ts, "text": clean(b["text"])})
                elif b.get("type") == "tool_use" and b.get("id") not in by_tool:
                    inp = b.get("input") or {}
                    raw = json.dumps(inp, indent=1, ensure_ascii=False)
                    ev = {"kind": "tool", "ts": ts, "name": b.get("name"),
                          "summary": clean(tool_summary(b.get("name", ""), inp)),
                          "input": clean(raw[:MAX_INPUT] + ("\n… [truncated]" if len(raw) > MAX_INPUT else "")),
                          "result": "", "error": False, "t_end": None}
                    by_tool[b.get("id")] = ev
                    events.append(ev)
    # Hand-backs and notifications delivered mid-turn are embedded in <system-reminder> blocks of
    # tool results; recover them from the raw records (deduplicated by sender + body).
    blk = re.compile(r"(<agent-message from=\"([^\"]+)\">.*?</agent-message>|<task-notification>.*?</task-notification>)", re.S)
    have = {(ev.get("text") or "")[:300] for ev in events}
    for line in open(src, errors="replace"):
        if "<agent-message" not in line and "<task-notification" not in line:
            continue
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("type") in ("api-request-blob", "queue-operation"):
            continue
        for m in blk.finditer(_flatten(e)):
            s = EMAIL.sub("[email redacted]", m.group(1)).strip()
            key = s[:300]
            if key in have:
                continue
            have.add(key)
            events.append({"kind": classify_user_text(s), "ts": e.get("timestamp"), "text": s})
    events.sort(key=lambda x: x["ts"] or "")
    stats = {"source": os.path.basename(src), "n_user": sum(ev["kind"] == "user" for ev in events),
             "n_assistant": sum(ev["kind"] == "assistant" for ev in events),
             "n_tool": sum(ev["kind"] == "tool" for ev in events),
             "n_handback": sum(ev["kind"] == "handback" for ev in events),
             "n_notification": sum(ev["kind"] == "notification" for ev in events),
             "start": events[0]["ts"] if events else "", "end": events[-1]["ts"] if events else "",
             "generated": datetime.now().isoformat(timespec="seconds")}
    agents = []
    sp = os.path.join(ROOT, "summary.csv")
    if os.path.exists(sp):
        import csv
        for r in csv.DictReader(open(sp)):
            agents.append({k: r.get(k, "") for k in ("task", "model", "wall_s", "output", "tool_calls", "cost_usd", "start")})
    data = json.dumps({"events": events, "stats": stats, "agents": agents}, ensure_ascii=False)
    data = data.replace("</", "<\\/")
    open(out, "w").write(TEMPLATE.replace("/*DATA*/", data))
    print(f"wrote {out}: {len(events)} events ({stats['n_user']} user, {stats['n_assistant']} assistant, "
          f"{stats['n_tool']} tool calls)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Session digest — uqfe build</title>
<style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--line:#e3e2dc;--user:#1f5fbf;--asst:#2e7d4f;--tool:#7a5a00;--hb:#7b3fa0;--note:#8a8a84;--err:#b3261e;--card:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#e9e8e3;--mut:#9b9a94;--line:#2c2c2a;--card:#1f1f1d;--user:#7fb0ff;--asst:#7fd19f;--tool:#e2b84b;--hb:#c79be6;--note:#8f8e88;--err:#ff8a80}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 20px}
h1{font-size:17px;margin:0 0 4px}.stats{color:var(--mut);font-size:12.5px}
.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-top:8px;font-size:13px}
.controls input[type=search]{padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);min-width:220px}
button{font:inherit;padding:3px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
main{max-width:1100px;margin:0 auto;padding:12px 20px 60px}
.ev{display:grid;grid-template-columns:120px 1fr;gap:12px;padding:6px 0;border-bottom:1px solid var(--line)}
.time{color:var(--mut);font-size:12px;font-variant-numeric:tabular-nums;text-align:right;padding-top:2px}
.time .gap{display:block;font-size:11px}.time .gap.big{color:var(--err)}
.tag{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;margin-right:6px}
.user .tag{color:var(--user)}.assistant .tag{color:var(--asst)}.tool .tag{color:var(--tool)}.handback .tag{color:var(--hb)}.notification .tag,.command .tag{color:var(--note)}
.user .body{border-left:3px solid var(--user);padding-left:10px;font-weight:500}
details>summary{cursor:pointer;list-style:none}details>summary::-webkit-details-marker{display:none}
details>summary::before{content:"▸ ";color:var(--mut)}details[open]>summary::before{content:"▾ "}
pre{white-space:pre-wrap;word-break:break-word;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px;margin:6px 0;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;max-height:420px;overflow:auto}
.txt{white-space:pre-wrap;word-break:break-word}.err{color:var(--err)}.dur{color:var(--mut);font-size:12px;margin-left:6px}
.turn{margin-top:18px;padding:4px 8px;background:var(--card);border:1px solid var(--line);border-radius:6px;font-size:12px;color:var(--mut)}
table{border-collapse:collapse;font-size:12.5px;margin:6px 0 4px}td,th{border-bottom:1px solid var(--line);padding:3px 8px;text-align:right}td:first-child,th:first-child{text-align:left}
.hide{display:none}mark{background:#ffe58a;color:#000}
</style></head><body>
<header><h1>Session digest — coordinator transcript</h1><div class="stats" id="stats"></div>
<div class="controls">
<label><input type="checkbox" id="f-assistant" checked> assistant</label>
<label><input type="checkbox" id="f-tool" checked> tool calls</label>
<label><input type="checkbox" id="f-handback" checked> agent hand-backs</label>
<label><input type="checkbox" id="f-notification"> notifications</label>
<label><input type="checkbox" id="f-command"> commands</label>
<input type="search" id="q" placeholder="search…">
<button id="expand">expand all</button><button id="collapse">collapse all</button>
<details id="agentsbox"><summary>sub-agents</summary><div id="agents"></div></details>
</div></header>
<main id="log"></main>
<script id="data" type="application/json">/*DATA*/</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const $=s=>document.querySelector(s), esc=s=>(s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const T=s=>s?new Date(s):null, fmtT=d=>d?d.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',second:'2-digit'}):'';
const fmtD=ms=>{if(ms==null||isNaN(ms))return'';const s=Math.round(ms/1000);if(s<60)return s+'s';const m=Math.floor(s/60);if(m<60)return m+'m'+String(s%60).padStart(2,'0')+'s';return Math.floor(m/60)+'h'+String(m%60).padStart(2,'0')+'m'};
const S=D.stats,t0=T(S.start),t1=T(S.end);
$('#stats').textContent=`${S.source} · ${fmtT(t0)} → ${fmtT(t1)} (${fmtD(t1-t0)}) · ${S.n_user} user prompts · ${S.n_assistant} assistant messages · ${S.n_tool} tool calls · ${S.n_handback} agent hand-backs · ${S.n_notification} notifications · generated ${S.generated}`;
if(D.agents.length){let h='<table><tr><th>task</th><th>model</th><th>wall</th><th>output tok</th><th>tools</th><th>USD</th><th>start</th></tr>';
for(const a of D.agents)h+=`<tr><td>${esc(a.task)}</td><td>${esc(a.model)}</td><td>${fmtD(1000*+a.wall_s)}</td><td>${(+a.output).toLocaleString()}</td><td>${a.tool_calls}</td><td>${(+a.cost_usd).toFixed(2)}</td><td>${fmtT(T(a.start))}</td></tr>`;
$('#agents').innerHTML=h+'</table>'}
const log=$('#log');let prev=null,turn=0,turnStart=null;
const userIdx=D.events.map((e,i)=>e.kind==='user'?i:-1).filter(i=>i>=0);
D.events.forEach((e,i)=>{
 const t=T(e.ts);
 if(e.kind==='user'){turn++;const nxt=userIdx.find(j=>j>i);const end=nxt!=null?T(D.events[nxt].ts):t1;
  const d=document.createElement('div');d.className='turn';d.textContent=`Turn ${turn} · ${fmtT(t)} · until next prompt ${fmtD(end-t)}`;log.appendChild(d)}
 const gap=prev&&t?t-prev:null;prev=t||prev;
 const row=document.createElement('div');row.className='ev '+e.kind;row.dataset.kind=e.kind;
 const tm=`<div class="time">${fmtT(t)}${gap!=null?`<span class="gap ${gap>300000?'big':''}">+${fmtD(gap)}</span>`:''}</div>`;
 let body='';
 if(e.kind==='user')body=`<div class="body"><span class="tag">user</span><div class="txt">${esc(e.text)}</div></div>`;
 else if(e.kind==='assistant'){const first=e.text.split('\n')[0].slice(0,160);
  body=e.text.length>200?`<details><summary><span class="tag">assistant</span>${esc(first)}</summary><div class="txt">${esc(e.text)}</div></details>`:`<div><span class="tag">assistant</span><span class="txt">${esc(e.text)}</span></div>`}
 else if(e.kind==='tool'){const dur=e.t_end&&t?fmtD(T(e.t_end)-t):'';
  body=`<details><summary><span class="tag">${esc(e.name)}</span>${esc(e.summary)}<span class="dur">${dur}</span>${e.error?' <span class="err">error</span>':''}</summary><pre>${esc(e.input)}</pre>${e.result?`<pre class="${e.error?'err':''}">${esc(e.result)}</pre>`:''}</details>`}
 else{const lab={handback:'agent hand-back',notification:'notification',command:'command'}[e.kind];
  const m=e.text.match(/T\d\d[\w-]*/);const first=(m?m[0]+' · ':'')+e.text.replace(/<[^>]+>/g,' ').replace(/\s+/g,' ').trim().slice(0,140);
  body=`<details><summary><span class="tag">${lab}</span>${esc(first)}</summary><pre>${esc(e.text)}</pre></details>`}
 row.innerHTML=tm+'<div>'+body+'</div>';row.dataset.text=(e.text||'')+' '+(e.summary||'')+' '+(e.input||'')+' '+(e.result||'');log.appendChild(row)});
function apply(){const q=$('#q').value.toLowerCase();
 document.querySelectorAll('.ev').forEach(r=>{const k=r.dataset.kind;const on=k==='user'||$('#f-'+k)?.checked;
  const hit=!q||r.dataset.text.toLowerCase().includes(q);r.classList.toggle('hide',!(on&&hit));
  if(q&&hit)r.querySelectorAll('details').forEach(d=>d.open=true)})}
['assistant','tool','handback','notification','command'].forEach(k=>$('#f-'+k).addEventListener('change',apply));
$('#q').addEventListener('input',()=>{clearTimeout(window._t);window._t=setTimeout(apply,200)});
$('#expand').onclick=()=>document.querySelectorAll('main details').forEach(d=>{if(!d.closest('.hide'))d.open=true});
$('#collapse').onclick=()=>document.querySelectorAll('main details').forEach(d=>d.open=false);
apply();
</script></body></html>
"""

if __name__ == "__main__":
    main()
