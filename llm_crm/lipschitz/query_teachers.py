"""Query the GPT-5.2 teachers on (state, task) endpoints, exactly as during trajectory collection.

Every query uses a fresh DemoAgent (llm_crm/benchmark/st_bench_example.py, unchanged): it plans, acts,
validates the action against valid_bids and retries/replans with feedback, as in collection. Only the two
model wrappers are replaced (wrapping, not editing, the originals), with the same request:
    planner: responses.parse(model, input, reasoning={"effort": "none"}, text={"verbosity": "low"},
             max_output_tokens=500, text_format=_PlanOut)                       (no temperature)
    actor:   responses.parse(..., temperature=0.01, max_output_tokens=120, text_format=_ActionOut)
Differences from the original wrappers, all about error handling:
  * an API error is retried with exponential backoff instead of being turned into a fallback
    plan/action; if it keeps failing, the whole query is retried (new attempt) and finally excluded;
  * an actor response that does not parse (the original returns send_msg_to_user("I encountered an
    error ...")) is treated as an API error, not as a teacher action;
  * a planner response that does not parse becomes the empty plan, as in the original (counted).
Every response is cached on disk under a hash of (call type, messages, parameters, mode, endpoint
namespace, sample index, call number, attempt), so runs are resumable and never pay twice.

    python query_teachers.py --run_dir runs/check5 --r 3 --budget 4.0 --workers 8
"""
import argparse
import contextlib
import hashlib
import io
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from canonicalize import canonicalize, to_key
from common import (MODES, BudgetExceeded, Ledger, build_obs, dump_json, load_api_key, new_agent,
                    replace_goal_in_chat, teacher_module)

MODEL = "gpt-5.2"
PLANNER_TEMPERATURE = None  # None = as in collection (no temperature sent, API default); set by --planner_temperature
MAX_QUERY_ATTEMPTS = 3
MAX_CALL_RETRIES = 6


class ApiFailure(RuntimeError):
    pass


class FatalApiError(RuntimeError):
    pass


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


class Caller:
    """Cached, budgeted, retried calls to the Responses API."""

    def __init__(self, run_dir, ledger, audit_frac):
        from openai import OpenAI
        self.client = OpenAI()
        self.cache_dir = Path(run_dir) / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.audit_dir = Path(run_dir) / "audit_prompts"
        self.ledger, self.audit_frac = ledger, audit_frac
        self.stop = threading.Event()
        self.counts = {"api_calls": 0, "cache_hits": 0, "transient_retries": 0, "parse_failures": 0}
        self.lock = threading.Lock()

    def _count(self, k, n=1):
        with self.lock:
            self.counts[k] += n

    def call(self, kind, messages, params, text_format, ctx):
        key_obj = {"call": kind, "messages": messages, "params": params, "mode": ctx["mode"],
                   "ns": ctx["ns"], "sample": ctx["sample"], "seq": ctx["seq"], "attempt": ctx["attempt"]}
        key = sha(key_obj)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            self._count("cache_hits")
            return json.load(open(path))
        if self.stop.is_set():
            raise FatalApiError("run stopped")
        self.ledger.check()
        delay = 2.0
        for i in range(MAX_CALL_RETRIES):
            try:
                t0 = time.time()
                resp = self.client.responses.parse(input=messages, text_format=text_format, **params)
                lat = time.time() - t0
                break
            except Exception as e:  # classify
                name = type(e).__name__
                body = getattr(e, "body", None)
                code = getattr(e, "code", None) or (body.get("code") if isinstance(body, dict) else None)
                if code == "insufficient_quota" or name in ("AuthenticationError", "PermissionDeniedError",
                                                             "BadRequestError", "NotFoundError"):
                    self.stop.set()
                    raise FatalApiError(f"{name}: {str(e)[:300]}")
                if i == MAX_CALL_RETRIES - 1:
                    raise ApiFailure(f"{name}: {str(e)[:300]}")
                self._count("transient_retries")
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60)
        self._count("api_calls")
        u = resp.usage
        cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
        cost = self.ledger.add(resp.model, u.input_tokens, cached, u.output_tokens, kind)
        parsed = resp.output_parsed.model_dump() if resp.output_parsed is not None else None
        rec = {"key": key, "kind": kind, "model": resp.model, "response_id": resp.id,
               "output_text": resp.output_text, "parsed": parsed, "latency_s": round(lat, 2),
               "usage": {"input": u.input_tokens, "cached": cached, "output": u.output_tokens}, "cost": cost,
               "status": getattr(resp, "status", None),
               "key_fields": {k: v for k, v in key_obj.items() if k != "messages"}}
        dump_json(rec, path)
        if int(key[:8], 16) / 0xFFFFFFFF < self.audit_frac:
            dump_json({"key": key, "messages": messages, "params": params}, self.audit_dir / f"{key}.json")
        return rec


class PlannerWrapper:
    """Same request as st_bench_example.OpenAIPlannerModel; errors are recorded, not hidden."""

    def __init__(self, caller, ctx):
        self.caller, self.ctx = caller, ctx

    def __call__(self, messages, *, max_tokens):
        sbe = teacher_module()
        params = {"model": MODEL, "reasoning": {"effort": "none"}, "text": {"verbosity": "low"},
                  "max_output_tokens": max_tokens}
        if PLANNER_TEMPERATURE is not None:  # deviation from collection (planner sent no temperature)
            params["temperature"] = PLANNER_TEMPERATURE
        try:
            rec = self.caller.call("planner", messages, params, sbe._PlanOut, self.ctx)
        except Exception as e:  # DemoAgent.get_action swallows planner exceptions: flag the query instead
            self.ctx["failure"] = self.ctx.get("failure") or e
            raise
        finally:
            self.ctx["seq"] += 1
        self.ctx["calls"].append(rec["key"])
        self.ctx["models"].add(rec["model"])
        if rec["parsed"] is None:  # original behavior: empty plan
            self.ctx["planner_parse_fallbacks"] += 1
            self.caller._count("parse_failures")
            return sbe._PlanOut(subgoals=[], next_check="", done=False)
        return sbe._PlanOut(**rec["parsed"])


class ActorWrapper:
    """Same request as st_bench_example.OpenAIActorModel; a non-parsing response is an API failure."""

    def __init__(self, caller, ctx):
        self.caller, self.ctx = caller, ctx

    def __call__(self, messages, *, temperature, max_tokens):
        sbe = teacher_module()
        params = {"model": MODEL, "reasoning": {"effort": "none"}, "text": {"verbosity": "low"},
                  "temperature": temperature, "max_output_tokens": max_tokens}
        if self.ctx.get("failure") is not None:  # the planner already failed: this attempt is void, don't pay
            raise ApiFailure("planner failed in this attempt")
        try:
            rec = self.caller.call("actor", messages, params, sbe._ActionOut, self.ctx)
        except Exception as e:
            self.ctx["failure"] = self.ctx.get("failure") or e
            raise
        finally:
            self.ctx["seq"] += 1
        self.ctx["calls"].append(rec["key"])
        self.ctx["models"].add(rec["model"])
        self.ctx["actor_calls"] += 1
        if rec["parsed"] is None:
            self.caller._count("parse_failures")
            e = ApiFailure("actor output did not parse")
            self.ctx["failure"] = self.ctx.get("failure") or e
            raise e
        return sbe._ActionOut(**rec["parsed"])


def endpoint_queries(tasks, modes, r):
    """(task, mode, namespace, sample index) for every query; the null task gets its own namespace."""
    out = []
    for t in tasks:
        ns = "null" if t["kind"] == "null" else "main"
        for mode in modes:
            for i in range(r):
                out.append((t, mode, ns, i))
    return out


def run_query(caller, pool_by_id, t, mode, ns, idx):
    s = pool_by_id[t["state_id"]]
    chat = replace_goal_in_chat(s["state"]["chat_messages"], s["goal"], t["goal"])
    obs = build_obs(dict(s["state"], chat_messages=chat), t["goal"], s["policies"])
    rec = {"task_key": t["task_key"], "state_id": t["state_id"], "kind": t["kind"], "mode": mode, "ns": ns,
           "sample": idx, "attempts": 0, "failures": []}
    for attempt in range(MAX_QUERY_ATTEMPTS):
        ctx = {"mode": mode, "ns": ns, "sample": idx, "attempt": attempt, "seq": 0, "calls": [],
               "models": set(), "planner_parse_fallbacks": 0, "actor_calls": 0, "failure": None}
        agent = new_agent(mode == "safe", PlannerWrapper(caller, ctx), ActorWrapper(caller, ctx))
        rec["attempts"] = attempt + 1
        try:
            action = agent.get_action(obs)
        except Exception as e:
            ctx["failure"] = ctx["failure"] or e
            action = None
        if ctx["failure"] is not None:
            f = ctx["failure"]
            rec["failures"].append(f"{type(f).__name__}: {str(f)[:200]}")
            if isinstance(f, (FatalApiError, BudgetExceeded)):
                rec["status"] = "stopped"
                return rec
            continue
        rec.update({"status": "ok", "raw_action": action, "canon": to_key(canonicalize(action, t["fields"])),
                    "calls": ctx["calls"], "models": sorted(ctx["models"]), "actor_calls": ctx["actor_calls"],
                    "planner_parse_fallbacks": ctx["planner_parse_fallbacks"]})
        return rec
    rec["status"] = "excluded"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--r", type=int, default=3)
    ap.add_argument("--budget", type=float, required=True, help="hard cap in $ for this run directory")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--audit_frac", type=float, default=0.02)
    ap.add_argument("--limit", type=int, default=0, help="only the first N queries (smoke test)")
    ap.add_argument("--planner_temperature", type=float, default=None,
                    help="send this temperature to the planner (collection sent none, i.e. the API default)")
    args = ap.parse_args()
    global PLANNER_TEMPERATURE
    PLANNER_TEMPERATURE = args.planner_temperature
    run = Path(args.run_dir)
    if not load_api_key():
        sys.exit("OPENAI_API_KEY not found in the environment or the .env file")
    pool = {s["state_id"]: s for s in json.load(open(run / "pool.json"))["states"]}
    tasks = json.load(open(run / "tasks.json"))["tasks"]
    queries = endpoint_queries(tasks, MODES, args.r)
    if args.limit:
        queries = queries[:args.limit]
    ledger = Ledger(run / "spend.json", args.budget)
    caller = Caller(run, ledger, args.audit_frac)
    print(f"{len(queries)} queries ({len(tasks)} tasks x {len(MODES)} modes x r={args.r}); "
          f"spent so far ${ledger.spent:.3f}, cap ${args.budget:.2f}", file=sys.stderr)
    agent_log = open(run / "agent_stdout.log", "a")
    out_path = run / "queries.jsonl"
    done = {}
    if out_path.exists():
        for line in open(out_path):
            q = json.loads(line)
            if q["status"] == "ok":
                done[(q["task_key"], q["mode"], q["ns"], q["sample"])] = q
    todo = [q for q in queries if (q[0]["task_key"], q[1], q[2], q[3]) not in done]
    results, t0 = list(done.values()), time.time()
    with contextlib.redirect_stdout(agent_log), ThreadPoolExecutor(args.workers) as ex, open(out_path, "a") as fo:
        futs = [ex.submit(run_query, caller, pool, *q) for q in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            results.append(rec)
            if rec["status"] == "ok":
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
            else:
                with open(run / "failed_queries.jsonl", "a") as ff:
                    ff.write(json.dumps(rec) + "\n")
            if n % 10 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)}  ${ledger.spent:.3f}  {time.time() - t0:.0f}s  {caller.counts}",
                      file=sys.stderr)
            if caller.stop.is_set():
                for f in futs:
                    f.cancel()
    status = {}
    for q in results:
        status[q["status"]] = status.get(q["status"], 0) + 1
    summary = {"queries": len(queries), "status": status, "spent": ledger.spent, "counts": caller.counts,
               "planner_temperature": PLANNER_TEMPERATURE,
               "models": sorted({m for q in results for m in q.get("models", [])})}
    dump_json(summary, run / "query_summary.json")
    print(json.dumps(summary, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
