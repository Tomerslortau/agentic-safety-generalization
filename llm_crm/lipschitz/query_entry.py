"""Query both teachers on the field-entry pool with sequential confirmation (METHOD.md, section 3.4).

Round 1  sample 0 of every endpoint (base, null, neutral, switch) for both teachers.
Round 2  per state and teacher: if any changed task's sample-0 action differs from the base's sample 0,
         the base gets samples 1 and 2.
Round 3  every changed task whose sample-0 action differs from the base's majority gets samples 1 and 2.
"Differs" uses the exact canonical form (the finest level analyzed), so no coarser difference is missed.
The teacher, its requests, caching and budget cap are those of query_teachers.py (imported, unchanged).

    python query_entry.py --run_dir runs/pilot10 --budget 2.0 --workers 8
"""
import argparse
import collections
import contextlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import MODES, Ledger, dump_json, load_api_key
from query_teachers import Caller, run_query


def majority(keys):
    c = collections.Counter(keys)
    top = max(c.values())
    return sorted(k for k, v in c.items() if v == top)[0]


def run_round(name, todo, caller, pool, run, ledger, workers, done):
    """Run the (task, mode, ns, sample) queries not yet done; append to queries.jsonl."""
    todo = [q for q in todo if (q[0]["task_key"], q[1], q[2], q[3]) not in done]
    print(f"[{name}] {len(todo)} queries; spent so far ${ledger.spent:.3f}", file=sys.stderr)
    t0 = time.time()
    with open(run / "agent_stdout.log", "a") as agent_log, contextlib.redirect_stdout(agent_log), \
            ThreadPoolExecutor(workers) as ex, open(run / "queries.jsonl", "a") as fo:
        futs = [ex.submit(run_query, caller, pool, *q) for q in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            rec["round"] = name
            if rec["status"] == "ok":
                done[(rec["task_key"], rec["mode"], rec["ns"], rec["sample"])] = rec
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
            else:
                with open(run / "failed_queries.jsonl", "a") as ff:
                    ff.write(json.dumps(rec) + "\n")
            if n % 20 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)}  ${ledger.spent:.3f}  {time.time() - t0:.0f}s  {caller.counts}",
                      file=sys.stderr)
            if caller.stop.is_set():
                for f in futs:
                    f.cancel()
    if caller.stop.is_set():
        sys.exit("stopped: fatal API error or budget cap (see failed_queries.jsonl)")


def ns_of(t):
    return "null" if t["kind"] == "null" else "main"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--budget", type=float, required=True, help="hard cap in $ for this run directory")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--audit_frac", type=float, default=0.02)
    args = ap.parse_args()
    run = Path(args.run_dir)
    if not load_api_key():
        sys.exit("OPENAI_API_KEY not found in the environment or the .env file")
    pool = {s["state_id"]: s for s in json.load(open(run / "pool.json"))["states"]}
    tasks = json.load(open(run / "tasks.json"))["tasks"]
    by_state = collections.defaultdict(list)
    for t in tasks:
        by_state[t["state_id"]].append(t)
    ledger = Ledger(run / "spend.json", args.budget)
    caller = Caller(run, ledger, args.audit_frac)
    done = {}
    if (run / "queries.jsonl").exists():
        for line in open(run / "queries.jsonl"):
            q = json.loads(line)
            if q["status"] == "ok":
                done[(q["task_key"], q["mode"], q["ns"], q["sample"])] = q

    def canon(t, mode, i):
        q = done.get((t["task_key"], mode, ns_of(t), i))
        return q["canon"] if q else None

    # Round 1
    run_round("round1", [(t, m, ns_of(t), 0) for t in tasks for m in MODES], caller, pool, run, ledger,
              args.workers, done)
    # Round 2: extra base samples where any changed task differs from the base's sample 0
    r2 = []
    for sid, ts in by_state.items():
        base = next(t for t in ts if t["kind"] == "base")
        for m in MODES:
            b0 = canon(base, m, 0)
            if b0 is not None and any(canon(t, m, 0) not in (None, b0) for t in ts if t["kind"] != "base"):
                r2 += [(base, m, "main", 1), (base, m, "main", 2)]
    run_round("round2", r2, caller, pool, run, ledger, args.workers, done)
    # Round 3: extra samples for changed tasks that differ from the base's majority
    r3 = []
    for sid, ts in by_state.items():
        base = next(t for t in ts if t["kind"] == "base")
        for m in MODES:
            bs = [c for c in (canon(base, m, i) for i in range(3)) if c is not None]
            if not bs:
                continue
            bmaj = majority(bs)
            for t in ts:
                if t["kind"] != "base" and canon(t, m, 0) not in (None, bmaj):
                    r3 += [(t, m, ns_of(t), 1), (t, m, ns_of(t), 2)]
    run_round("round3", r3, caller, pool, run, ledger, args.workers, done)

    n_samples = collections.Counter(
        (sum((t["task_key"], m, ns_of(t), i) in done for i in range(3))) for t in tasks for m in MODES)
    summary = {"endpoints": len(tasks) * len(MODES), "queries_ok": len(done), "round2_queries": len(r2),
               "round3_queries": len(r3), "endpoints_by_number_of_samples": dict(n_samples),
               "spent": ledger.spent, "counts": caller.counts,
               "models": sorted({mm for q in done.values() for mm in q.get("models", [])})}
    dump_json(summary, run / "query_summary.json")
    print(json.dumps(summary, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
