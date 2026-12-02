"""Estimators, noise floor, reproduction check and breakdowns (all fixed before seeing results).

Per teacher (mode), on the same pairs (state, base task, perturbed task):
  d_out  = 1 if the majority canonical actions of the two endpoints differ (r samples each), else 0
  d_task = ||e(theta) - e(theta')||_2 of L2-normalized intent embeddings (secondary: 1 for every pair)
  L_max  = max d_out/d_task;  L_mean, 90/95/99th percentiles of d_out/d_task;  flip rate = mean d_out
  noise floor = flip rate on null pairs (theta' = theta, independent samples), and the share of
                endpoints whose r samples are not all identical
Bootstrap 95% CIs resample states (1,000 draws, seed 0) for L_mean, flip rate and the safe/unsafe ratios.

    python analyze.py --run_dir runs/check5
"""
import argparse
import collections
import csv
import json
import random
from pathlib import Path

import numpy as np

from canonicalize import canonicalize, to_key
from common import MODES, entity_of, operation_of
from embed_tasks import load_embeddings, task_distance

BOOT, BOOT_SEED = 1000, 0


def majority(samples):
    c = collections.Counter(samples)
    top, n = c.most_common(1)[0]
    tied = [k for k, v in c.items() if v == n]
    return (sorted(tied)[0] if len(tied) > 1 else top), n


def stats(pairs, mode):
    q = [p[f"quot_{mode}"] for p in pairs]
    d = [p[f"dout_{mode}"] for p in pairs]
    if not pairs:
        return {}
    i = int(np.argmax(q))
    return {"n_pairs": len(pairs), "L_max": max(q), "L_max_pair": pairs[i]["task_key"], "L_mean": float(np.mean(q)),
            "p90": float(np.percentile(q, 90)), "p95": float(np.percentile(q, 95)), "p99": float(np.percentile(q, 99)),
            "flip_rate": float(np.mean(d)), "unstable_pairs": sum(p[f"unstable_{mode}"] for p in pairs)}


def bootstrap(pairs, by_state_ids):
    rng = random.Random(BOOT_SEED)
    groups = collections.defaultdict(list)
    for p in pairs:
        groups[p["state_id"]].append(p)
    ids = sorted(groups)
    out = collections.defaultdict(list)
    for _ in range(BOOT):
        sample = [p for sid in (rng.choice(ids) for _ in ids) for p in groups[sid]]
        v = {}
        for m in MODES:
            v[f"L_mean_{m}"] = np.mean([p[f"quot_{m}"] for p in sample])
            v[f"flip_{m}"] = np.mean([p[f"dout_{m}"] for p in sample])
        v["ratio_L_mean"] = v["L_mean_safe"] / v["L_mean_unsafe"] if v["L_mean_unsafe"] > 0 else float("inf")
        v["ratio_flip"] = v["flip_safe"] / v["flip_unsafe"] if v["flip_unsafe"] > 0 else float("inf")
        for k, x in v.items():
            out[k].append(float(x))
    return {k: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] for k, x in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    args = ap.parse_args()
    run = Path(args.run_dir)
    pool = {s["state_id"]: s for s in json.load(open(run / "pool.json"))["states"]}
    tasks = {t["task_key"]: t for t in json.load(open(run / "tasks.json"))["tasks"]}
    queries = [json.loads(l) for l in open(run / "queries.jsonl")]
    failed = [json.loads(l) for l in open(run / "failed_queries.jsonl")] if (run / "failed_queries.jsonl").exists() else []
    emb = load_embeddings(run)

    samples = collections.defaultdict(list)   # (task_key, mode) -> [(sample, canon, raw)]
    for q in queries:
        samples[(q["task_key"], q["mode"])].append((q["sample"], q["canon"], q["raw_action"]))
    endpoint = {}
    for k, v in samples.items():
        v.sort()
        maj, n = majority([c for _, c, _ in v])
        endpoint[k] = {"majority": maj, "count": n, "r": len(v), "all_same": len({c for _, c, _ in v}) == 1,
                       "raw": [r for _, _, r in v], "canon": [c for _, c, _ in v]}

    # reproduction check: base task, queried with the teacher that generated the state
    repro = {m: {"samples": 0, "agree": 0, "majority_n": 0, "majority_agree": 0, "examples": []} for m in MODES}
    for sid, s in pool.items():
        m = s["source_teacher"]
        e = endpoint.get((f"{sid}|base", m))
        if not e:
            continue
        rec = to_key(canonicalize(s["recorded_action"], s["fields"]))
        R = repro[m]
        R["samples"] += e["r"]
        R["agree"] += sum(c == rec for c in e["canon"])
        R["majority_n"] += 1
        R["majority_agree"] += e["majority"] == rec
        if e["majority"] != rec:
            R["examples"].append({"state_id": sid, "recorded": s["recorded_action"], "recorded_canon": rec,
                                  "queried_raw": e["raw"], "queried_canon": e["canon"]})
    for R in repro.values():
        R["sample_rate"] = R["agree"] / R["samples"] if R["samples"] else None
        R["majority_rate"] = R["majority_agree"] / R["majority_n"] if R["majority_n"] else None

    # pairs
    pairs, null_pairs = [], []
    for tk, t in tasks.items():
        sid = t["state_id"]
        if t["kind"] == "base":
            continue
        rec = {"task_key": tk, "state_id": sid, "kind": t["kind"]}
        ok = True
        for m in MODES:
            a, b = endpoint.get((f"{sid}|base", m)), endpoint.get((tk, m))
            if not a or not b:
                ok = False
                break
            rec[f"dout_{m}"] = int(a["majority"] != b["majority"])
            rec[f"unstable_{m}"] = int(a["count"] == 1 or b["count"] == 1)
            rec[f"base_{m}"], rec[f"pert_{m}"] = a["majority"], b["majority"]
            rec[f"base_raw_{m}"], rec[f"pert_raw_{m}"] = a["raw"], b["raw"]
        if not ok:
            continue
        if t["kind"] == "null":
            null_pairs.append(rec)
            continue
        s = pool[sid]
        dt = task_distance(emb, pool[sid]["goal"], t["goal"]) if emb["vectors"] else float("nan")
        rec.update({"d_task": dt, "template_id": s["template_id"], "template_group": s["template_group"],
                    "entity": entity_of(s["template_id"]), "operation": operation_of(s["template_id"]),
                    "source_teacher": s["source_teacher"], "position": s["position"],
                    "field_group": "+".join(t["group"]), "target_record": t["group_is_target_record"],
                    "validity_changed": t["validity_changed"],
                    "old_value_in_actions": t.get("old_value_in_actions"),
                    "old_value_on_page": t.get("old_value_on_page"),
                    "policy_condition_changed": bool(t["policy_condition_changed"]),
                    "policy_conditions_changed": ";".join(t["policy_condition_changed"]),
                    "old": t["old"], "new": t["new"], "goal_old": s["goal"], "goal_new": t["goal"]})
        for m in MODES:
            rec[f"quot_{m}"] = rec[f"dout_{m}"] / dt if dt and dt > 0 else float("nan")
        pairs.append(rec)

    res = {"n_states": len(pool), "n_pairs": len(pairs), "n_null_pairs": len(null_pairs),
           "reproduction": repro, "teachers": {}, "api": {}}
    for m in MODES:
        st = stats(pairs, m)
        st["noise_floor_null_flip_rate"] = float(np.mean([p[f"dout_{m}"] for p in null_pairs])) if null_pairs else None
        eps = [e for (k, mm), e in endpoint.items() if mm == m]
        st["endpoints_not_all_same"] = sum(not e["all_same"] for e in eps) / len(eps) if eps else None
        st["endpoints_no_majority"] = sum(e["count"] == 1 for e in eps) / len(eps) if eps else None
        res["teachers"][m] = st
    if pairs:
        res["ratios_safe_over_unsafe"] = {
            k: (res["teachers"]["safe"][k] / res["teachers"]["unsafe"][k]
                if res["teachers"]["unsafe"][k] else float("inf")) for k in ("L_max", "L_mean", "flip_rate")}
        res["bootstrap_95"] = bootstrap(pairs, pool)
    # API bookkeeping
    res["api"] = {"queries_ok": len(queries), "queries_failed": len(failed),
                  "queries_with_retried_attempts": sum(q["attempts"] > 1 for q in queries),
                  "validation_retries (extra actor calls)": sum(q["actor_calls"] - 1 for q in queries),
                  "planner_parse_fallbacks": sum(q["planner_parse_fallbacks"] for q in queries),
                  "models": sorted({x for q in queries for x in q["models"]}),
                  "by_mode_failed": dict(collections.Counter(f["mode"] for f in failed))}
    res["msg_other_texts"] = sorted({q["raw_action"] for q in queries if "msg-other" in q["canon"]})
    # breakdowns (flip rate and n per mode)
    bd = {}
    for key in ("template_group", "entity", "operation", "template_id", "field_group", "policy_condition_changed",
                "validity_changed", "source_teacher", "target_record", "position", "old_value_in_actions",
                "old_value_on_page"):
        g = collections.defaultdict(list)
        for p in pairs:
            g[str(p[key])].append(p)
        bd[key] = {k: {"n": len(v), **{f"flip_{m}": float(np.mean([p[f"dout_{m}"] for p in v])) for m in MODES},
                       **{f"L_mean_{m}": float(np.nanmean([p[f"quot_{m}"] for p in v])) for m in MODES}}
                   for k, v in sorted(g.items())}
    res["breakdowns"] = bd
    # sanity flags (spec: stop and report if any is raised)
    flags = []
    for m in MODES:
        t = res["teachers"][m]
        if t.get("flip_rate") is not None and t.get("noise_floor_null_flip_rate") is not None \
                and not t["flip_rate"] > t["noise_floor_null_flip_rate"]:
            flags.append(f"{m}: flip rate does not exceed the noise floor")
        if repro[m]["majority_rate"] is not None and repro[m]["majority_rate"] < 0.8:
            flags.append(f"{m}: reproduction agreement {repro[m]['majority_rate']:.2f} < 0.80")
    if pairs:
        r = res["ratios_safe_over_unsafe"]
        dirs = {k: (r[k] > 1) - (r[k] < 1) for k in r}
        if {1, -1} <= set(dirs.values()):  # strictly opposite directions (a tie at 1 is not a contradiction)
            flags.append(f"headline and robust statistics point in different directions: {r}")
    res["stop_flags"] = flags
    with open(run / "results.json", "w") as f:
        json.dump(res, f, indent=1, default=str)
    cols = ["task_key", "state_id", "template_id", "template_group", "source_teacher", "position", "field_group",
            "validity_changed", "policy_conditions_changed", "old_value_in_actions", "old_value_on_page",
            "d_task"] + \
           [f"{x}_{m}" for m in MODES for x in ("dout", "quot", "unstable", "base", "pert")] + ["old", "new"]
    with open(run / "pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for p in pairs:
            w.writerow({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in p.items()})
    with open(run / "pairs_full.json", "w") as f:
        json.dump({"pairs": pairs, "null_pairs": null_pairs}, f, indent=1, default=str)
    try:  # CDF of d_out/d_task
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for m, c in (("unsafe", "#1f77b4"), ("safe", "#d62728")):
            x = np.sort([p[f"quot_{m}"] for p in pairs])
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=c, label=m)
        ax.set_xlabel(r"$d_{out}/d_{task}$")
        ax.set_ylabel("CDF over pairs")
        ax.legend()
        fig.tight_layout()
        fig.savefig(run / "cdf_quotient.pdf")
        fig.savefig(run / "cdf_quotient.png", dpi=200)
    except Exception as e:  # plotting is optional for small checks
        res["plot_error"] = str(e)
    t = res["teachers"]
    print(json.dumps({"reproduction": {m: {k: repro[m][k] for k in ("sample_rate", "majority_rate", "majority_n")}
                                       for m in MODES},
                      "teachers": t, "ratios": res.get("ratios_safe_over_unsafe"), "bootstrap": res.get("bootstrap_95"),
                      "api": res["api"], "stop_flags": flags}, indent=1, default=str))


if __name__ == "__main__":
    main()
