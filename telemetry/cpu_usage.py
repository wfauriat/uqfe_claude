#!/usr/bin/env python3
"""CPU-time accounting of the build (machine-side compute, as opposed to LLM tokens).

  python3 telemetry/cpu_usage.py      -> telemetry/cpu.json and telemetry/CPU.md

Three independent estimates, because Linux keeps no per-build CPU account by default:
  A. Machine-wide busy CPU time since boot (/proc/stat), minus an idle-desktop baseline measured
     now (upper bound for the build: includes desktop, IDE, the excluded pre-build session).
  B. CPU time of the Claude Code process and its reaped descendants (/proc/<pid>/stat utime, stime,
     cutime, cstime): every Bash command, test run and foreground script. Lower bound: background
     jobs started with nohup/& whose shell exited were re-parented and are not counted.
  C. Itemised solver runs from run metadata (per-run wall time of Study runs, DFG verification runs,
     onset map/validation): core-seconds occupied, with one BLAS thread per run. Under
     oversubscription the wall time exceeds the CPU time, so this measures core occupancy.
The "solver core-occupancy timeline" bins C over 30-min windows using each run file's mtime as its
end time (start = end - wall).
"""

import collections
import glob
import json
import os
import subprocess
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(ROOT)
HZ = os.sysconf("SC_CLK_TCK")


def proc_stat():
    f = open("/proc/stat").read().split("\n")
    cpu = [int(x) for x in f[0].split()[1:]]
    btime = int(next(line for line in f if line.startswith("btime")).split()[1])
    busy = cpu[0] + cpu[1] + cpu[2] + cpu[5] + cpu[6] + cpu[7]
    return busy / HZ, (cpu[3] + cpu[4]) / HZ, btime


def baseline(seconds=10.0):
    b0, _, _ = proc_stat()
    time.sleep(seconds)
    b1, _, _ = proc_stat()
    return (b1 - b0) / seconds  # busy cores while no build job runs


def claude_tree():
    out = {}
    pids = subprocess.run(["pgrep", "-x", "claude"], capture_output=True, text=True).stdout.split()
    for pid in pids:
        try:
            s = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        ut, st, cut, cst, start = (int(s[i]) for i in (11, 12, 13, 14, 19))
        out[pid] = {"self_s": (ut + st) / HZ, "children_s": (cut + cst) / HZ, "start_after_boot_s": start / HZ}
    return out


def wall_of(d):
    if isinstance(d, dict):
        if isinstance(d.get("wall_time"), (int, float)):
            return d["wall_time"]
        info = d.get("info")
        if isinstance(info, dict) and isinstance(info.get("wall_time"), (int, float)):
            return info["wall_time"]
    return None


def solver_runs():
    groups = collections.defaultdict(lambda: [0, 0.0])
    intervals = []
    for f in glob.glob(os.path.join(PROJ, "runs", "**", "*.json"), recursive=True):
        try:
            w = wall_of(json.load(open(f)))
        except Exception:
            continue
        if w is None:
            continue
        rel = os.path.relpath(f, os.path.join(PROJ, "runs")).split(os.sep)
        key = "/".join(rel[:2]) if len(rel) > 2 else rel[0]
        groups["study runs: " + key][0] += 1
        groups["study runs: " + key][1] += w
        end = os.path.getmtime(f)
        intervals.append((end - w, end))
    for f in glob.glob(os.path.join(PROJ, "docs/verification/dfg_2d2_runs/*.json")):
        try:
            w = wall_of(json.load(open(f)))
        except Exception:
            continue
        if w:
            groups["DFG 2D-2 verification runs"][0] += 1
            groups["DFG 2D-2 verification runs"][1] += w
    for f in glob.glob(os.path.join(PROJ, "docs/results/onset/*.jsonl")):
        for line in open(f):
            try:
                w = wall_of(json.loads(line))
            except Exception:
                continue
            if w:
                k = "onset " + os.path.basename(f).replace(".jsonl", "")
                groups[k][0] += 1
                groups[k][1] += w
    return groups, intervals


def timeline(intervals, t0, t1, step=1800):
    bins = []
    t = t0 - (t0 % step)
    while t < t1:
        occ = sum(max(0.0, min(e, t + step) - max(s, t)) for s, e in intervals) / step
        bins.append((t, occ))
        t += step
    return bins


def main():
    busy, idle, btime = proc_stat()
    now = time.time()
    base = baseline()
    tree = claude_tree()
    groups, intervals = solver_runs()
    led = [json.loads(x) for x in open(os.path.join(ROOT, "ledger.jsonl")) if x.strip()]
    ts = [datetime.fromisoformat(e["ts"]).timestamp() for e in led if e.get("ts")]
    starts = [datetime.fromisoformat(e["ts"]).timestamp() for e in led
              if e.get("src") == "hook" and e.get("event") == "SessionStart"]
    b_start = min(starts) if starts else (min(ts) if ts else btime)
    b_end = max(ts) if ts else now
    since_boot = now - btime
    base_cpu = base * since_boot
    solver_total = sum(w for _, w in groups.values())
    res = {
        "machine": {"logical_cpus": os.cpu_count(), "boot_unix": btime, "now_unix": now,
                    "since_boot_h": since_boot / 3600, "busy_cpu_h": busy / 3600,
                    "idle_cpu_h": idle / 3600, "baseline_busy_cores_now": base,
                    "baseline_cpu_h_since_boot": base_cpu / 3600,
                    "build_attributable_upper_cpu_h": (busy - base_cpu) / 3600},
        "build_window": {"start_unix": b_start, "end_unix": b_end, "hours": (b_end - b_start) / 3600},
        "claude_process_tree": {k: {kk: (vv / 3600 if kk.endswith("_s") and kk != "start_after_boot_s" else vv)
                                    for kk, vv in v.items()} for k, v in tree.items()},
        "solver_runs_core_h": {k: {"runs": n, "core_h": w / 3600} for k, (n, w) in sorted(groups.items())},
        "solver_runs_total_core_h": solver_total / 3600,
        "timeline_30min": [(datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M"), round(o, 2))
                           for t, o in timeline(intervals, b_start, b_end)],
    }
    json.dump(res, open(os.path.join(ROOT, "cpu.json"), "w"), indent=1)
    m, w = res["machine"], res["build_window"]
    lines = ["## CPU time (machine-side compute)", "",
             f"Machine: {m['logical_cpus']} logical CPUs (10 physical cores), 16 GB RAM. "
             f"Build window (ledger): {w['hours']:.2f} h, i.e. {w['hours'] * m['logical_cpus']:.0f} "
             f"logical-CPU-hours available ({w['hours'] * 10:.0f} physical-core-hours).", "",
             "| estimate | CPU-hours | what it is |", "|---|---|---|",
             f"| A. machine busy since boot | {m['busy_cpu_h']:.1f} | all processes since boot ({m['since_boot_h']:.2f} h ago, ~33 min before the build), incl. desktop/IDE |",
             f"| A′. A minus idle baseline | {m['build_attributable_upper_cpu_h']:.1f} | baseline {m['baseline_busy_cores_now']:.2f} busy cores measured now × time since boot; upper bound for the build |"]
    for pid, v in res["claude_process_tree"].items():
        lines.append(f"| B. Claude Code process + reaped children (pid {pid}) | {v['self_s'] + v['children_s']:.1f} | "
                     f"{v['self_s']:.2f} h the CLI itself + {v['children_s']:.1f} h foreground commands/tests/scripts; lower bound (nohup'd background jobs not counted) |")
    lines.append(f"| C. solver runs (itemised, wall × 1 thread) | {res['solver_runs_total_core_h']:.1f} | core-occupancy of recorded solver runs (below) |")
    lines += ["", "Itemised solver runs (C):", "", "| group | runs | core-hours |", "|---|---|---|"]
    for k, v in res["solver_runs_core_h"].items():
        lines.append(f"| {k} | {v['runs']} | {v['core_h']:.2f} |")
    lines += ["", "Solver core-occupancy timeline from C (mean busy cores per 30 min, UTC):", "",
              "| " + " | ".join(t for t, _ in res["timeline_30min"]) + " |",
              "|" + "---|" * len(res["timeline_30min"]),
              "| " + " | ".join(f"{o:.1f}" for _, o in res["timeline_30min"]) + " |", "",
              f"Reading: estimate A′ gives about {m['build_attributable_upper_cpu_h']:.0f} logical-CPU-hours over the "
              f"{w['hours']:.1f} h build window, i.e. on average {m['build_attributable_upper_cpu_h'] / w['hours']:.1f} busy "
              f"logical CPUs out of {m['logical_cpus']} (the machine has 10 physical cores). The load was very uneven: "
              "G0–G2 were mostly agent reasoning and short tests, while the G3/G4 campaigns kept 9–12 solver processes "
              "busy for about 1.5 h (timeline), on top of surrogate fitting, samplers and tests in parent processes. "
              f"The recorded solver runs (C, {res['solver_runs_total_core_h']:.0f} core-hours) are dominated by the "
              "periodic-regime study (level-0 training set plus level-1 truths). In that phase CPU and RAM were the "
              "binding constraints, not LLM throughput: load reached ~31 on 20 logical CPUs, memory fell to 1.5 GB, "
              "and the user-approved cuts (level-1 verification pairs, test-set size, onset level-1 checks) traded "
              "CPU-hours for wall-clock time. C is wall-based, so in oversubscribed periods it overstates the CPU each "
              "run actually received, and it omits work outside recorded runs (fits, MCMC, tests, the steady study's "
              "early discarded passes, T10's stopped map pool).", ""]
    open(os.path.join(ROOT, "CPU.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
