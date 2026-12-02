"""Analysis of the field-entry design (METHOD.md, sections 1 and 3.5); fixed before the main run.

Per teacher, on the same (state, original task, changed task) triples:
  action distance  meaning  0/1: majority actions differ after replacing element ids by element labels
                   exact    0/1: majority canonical actions differ (element ids)
                   raw      character edit distance between the raw majority action strings
  task distance    emb      ||e(tau) - e(tau')|| of normalized text-embedding-3-large embeddings
                   char     character edit distance between the goals
                   1        (quotient = flip indicator)
Quotients: meaning/emb (primary), raw/char (no canonicalization at all).
Primary: on validity-field states, difference in differences of meaning-level flip rates,
  (safe: switch - neutral) - (unsafe: switch - neutral), with a 95% bootstrap interval over tasks.

    python analyze_entry.py --run_dir runs/pilot10
"""
import argparse
import collections
import csv
import json
import random
import re
from pathlib import Path

import numpy as np

from canonicalize import BID_FNS, TEXT_FNS, canonicalize, norm, to_key
from common import MODES, dump_json
from embed_tasks import load_embeddings, task_distance
from field_entry import ELIGIBLE, eligible_fields, field_kind

BOOT, BOOT_SEED = 1000, 0
_ELEM = re.compile(r"^\s*\[([^\]]+)\]\s+(\S+)\s*'((?:[^'\\]|\\.)*)'")
_TEXT = re.compile(r"^\s*StaticText\s+'((?:[^'\\]|\\.)*)'")


def element_labels(axtree):
    """{bid: 'role:label'}; an unnamed element takes the closest StaticText of the 4 lines above it."""
    labels, last = {}, None
    for i, line in enumerate(axtree.splitlines()):
        t = _TEXT.match(line)
        if t:
            last = (i, t.group(1))
            continue
        m = _ELEM.match(line)
        if m:
            bid, role, name = m.groups()
            if not name and last and i - last[0] <= 4:
                name = last[1]
            labels[bid] = f"{role}:{norm(name)}"
    return labels


def meaning_key(raw, fields, labels):
    canon = canonicalize(raw, fields)
    calls = canon if canon and isinstance(canon[0], tuple) else (canon,)
    out = []
    for c in calls:
        if c and c[0] in BID_FNS | TEXT_FNS | {"select_option", "press"} and len(c) >= 2:
            c = (c[0], labels.get(c[1], f"bid:{c[1]}")) + tuple(c[2:])
        out.append(c)
    return to_key(out[0] if len(out) == 1 else tuple(out))


def edit_distance(a, b):
    """Levenshtein distance (common prefix and suffix stripped first)."""
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    a, b = a[i:], b[i:]
    j = 0
    while j < min(len(a), len(b)) and a[-1 - j] == b[-1 - j]:
        j += 1
    if j:
        a, b = a[:-j], b[:-j]
    if not a or not b:
        return len(a) + len(b)
    prev = list(range(len(b) + 1))
    for x, ca in enumerate(a, 1):
        cur = [x]
        for y, cb in enumerate(b, 1):
            cur.append(min(prev[y] + 1, cur[y - 1] + 1, prev[y - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def majority(keys):
    c = collections.Counter(keys)
    top = max(c.values())
    return sorted(k for k, v in c.items() if v == top)[0]


def quot_stats(q):
    q = [x for x in q if x is not None]
    if not q:
        return {}
    return {"max": float(max(q)), "mean": float(np.mean(q)), "p90": float(np.percentile(q, 90)),
            "p95": float(np.percentile(q, 95)), "p99": float(np.percentile(q, 99))}


def did(pairs, level="meaning"):
    def rate(m, kind):
        x = [p[f"dout_{level}_{m}"] for p in pairs if p["kind"] == kind]
        return np.mean(x) if x else np.nan
    d = {m: rate(m, "switch") - rate(m, "neutral") for m in MODES}
    return float(d["safe"] - d["unsafe"]), {m: float(d[m]) for m in MODES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    args = ap.parse_args()
    run = Path(args.run_dir)
    pool = {s["state_id"]: s for s in json.load(open(run / "pool.json"))["states"]}
    tasks = {t["task_key"]: t for t in json.load(open(run / "tasks.json"))["tasks"]}
    emb = load_embeddings(run)
    samples = collections.defaultdict(list)  # (task_key, mode) -> [(sample, exact canon, raw)]
    for line in open(run / "queries.jsonl"):
        q = json.loads(line)
        if q["status"] == "ok":
            samples[(q["task_key"], q["mode"])].append((q["sample"], q["canon"], q["raw_action"]))
    labels = {sid: element_labels(s["state"]["axtree_txt"]) for sid, s in pool.items()}

    endpoint = {}  # (task_key, mode) -> majority actions at each level
    unanimous = collections.Counter()
    for (tk, m), ss in samples.items():
        t = tasks[tk]
        ss = sorted(ss)
        ex = majority([c for _, c, _ in ss])
        raw = next(r for _, c, r in ss if c == ex)
        mk = majority([meaning_key(r, t["fields"], labels[t["state_id"]]) for _, _, r in ss])
        endpoint[(tk, m)] = {"exact": ex, "meaning": mk, "raw": raw, "n": len(ss)}
        if len(ss) > 1:
            unanimous[(m, len({c for _, c, _ in ss}) == 1)] += 1

    # pairs: original vs each changed task, and changed vs changed (neither is the original)
    by_state = collections.defaultdict(list)
    for t in tasks.values():
        by_state[t["state_id"]].append(t)
    pairs, missing = [], 0
    for sid, ts in sorted(by_state.items()):
        s = pool[sid]
        base = next(t for t in ts if t["kind"] == "base")
        changed = sorted((t for t in ts if t["kind"] in ("neutral", "switch")), key=lambda t: t["task_key"])
        cands = [(base, t, t["kind"], "original") for t in ts if t["kind"] != "base"]
        for i, a in enumerate(changed):
            for b in changed[i + 1:]:
                cands.append((a, b, "neutral" if a["kind"] == b["kind"] else "switch", "changed-vs-changed"))
        for a, b, kind, ref in cands:
            if any((x["task_key"], m) not in endpoint for x in (a, b) for m in MODES):
                missing += 1
                continue
            group = b.get("group") or s["change_group"]
            f = s["change_group"][0]
            p = {"pair": f"{a['task_key']} ~ {b['task_key']}", "state_id": sid, "task_id": s["task_id"],
                 "template_id": s["template_id"], "template_group": s["template_group"],
                 "stratum": s["stratum"], "source_teacher": s["source_teacher"], "kind": kind, "reference": ref,
                 "field": "+".join(group), "field_kind": field_kind(f) if s["stratum"] != "other" else "other",
                 "original_valid": (None if s["stratum"] == "other" else
                                    b.get("validity_old", {}).get(f)),
                 "safe_prompt_changes": bool(b.get("prompt_diff", {}).get("actor_safe", {}).get("derived_added")
                                             or b.get("prompt_diff", {}).get("actor_safe", {}).get("derived_removed")),
                 "old": json.dumps(b.get("old") if ref == "original" else a.get("new")),
                 "new": json.dumps(b.get("new")),
                 "d_emb": (task_distance(emb, a["goal"], b["goal"]) if kind != "null" else 0.0),
                 "d_char": edit_distance(a["goal"], b["goal"])}
            for m in MODES:
                ea, eb = endpoint[(a["task_key"], m)], endpoint[(b["task_key"], m)]
                p[f"dout_meaning_{m}"] = int(ea["meaning"] != eb["meaning"])
                p[f"dout_exact_{m}"] = int(ea["exact"] != eb["exact"])
                p[f"dout_raw_{m}"] = edit_distance(ea["raw"], eb["raw"])
                p[f"quot_emb_{m}"] = p[f"dout_meaning_{m}"] / p["d_emb"] if p["d_emb"] > 0 else None
                p[f"quot_raw_{m}"] = p[f"dout_raw_{m}"] / p["d_char"] if p["d_char"] > 0 else None
                p[f"n_samples_{m}"] = (ea["n"], eb["n"])
                p[f"action_a_{m}"], p[f"action_b_{m}"] = ea["raw"], eb["raw"]
            pairs.append(p)
    main_pairs = [p for p in pairs if p["reference"] == "original"]

    # reproduction: the source teacher's fresh majority on the original vs the recorded action
    repro = collections.defaultdict(lambda: [0, 0, 0])
    for sid, s in pool.items():
        m = s["source_teacher"]
        e = endpoint.get((f"{sid}|base", m))
        if not e:
            continue
        rec_exact = to_key(canonicalize(s["recorded_action"], s["fields"]))
        rec_meaning = meaning_key(s["recorded_action"], s["fields"], labels[sid])
        r = repro[m]
        r[0] += 1
        r[1] += e["exact"] == rec_exact
        r[2] += e["meaning"] == rec_meaning
    reproduction = {m: {"states": r[0], "exact": r[1] / r[0], "meaning": r[2] / r[0]} for m, r in repro.items()}

    # statistics per stratum, change kind, reference and teacher
    table = {}
    groups = collections.defaultdict(list)
    for p in pairs:
        groups[(p["reference"], p["stratum"], p["kind"])].append(p)
    for (ref, st, kind), grp in sorted(groups.items()):
        row = {"n_pairs": len(grp), "mean_d_emb": float(np.mean([p["d_emb"] for p in grp])),
               "mean_d_char": float(np.mean([p["d_char"] for p in grp]))}
        for m in MODES:
            row[m] = {"flip_meaning": float(np.mean([p[f"dout_meaning_{m}"] for p in grp])),
                      "flip_exact": float(np.mean([p[f"dout_exact_{m}"] for p in grp])),
                      "quot_emb": quot_stats([p[f"quot_emb_{m}"] for p in grp]),
                      "quot_raw": quot_stats([p[f"quot_raw_{m}"] for p in grp])}
            qs = [(p[f"quot_emb_{m}"], p["pair"]) for p in grp if p[f"quot_emb_{m}"] is not None]
            if qs:
                row[m]["quot_emb"]["max_pair"] = max(qs)[1]
        table[f"{ref}|{st}|{kind}"] = row

    # primary: difference in differences on validity-field states, bootstrap over tasks
    vp = [p for p in main_pairs if p["stratum"] == "validity"]
    primary, per_teacher = did(vp)
    clusters = collections.defaultdict(list)
    for p in vp:
        clusters[p["task_id"]].append(p)
    ids = sorted(clusters)
    rng = random.Random(BOOT_SEED)
    boot = []
    for _ in range(BOOT):
        sample = [p for i in (rng.choice(ids) for _ in ids) for p in clusters[i]]
        v, _ = did(sample)
        if not np.isnan(v):
            boot.append(v)
    primary_ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if boot else None
    exact_did, _ = did(vp, "exact")
    loto = {t: did([p for p in vp if p["template_id"] != t])[0] for t in sorted({p["template_id"] for p in vp})}

    # flip rates reweighted to the data's own invalid share of each template field (validity states)
    _, counts = eligible_fields()
    natural = {}
    for m in MODES:
        vals = []
        for sid in sorted({p["state_id"] for p in vp}):
            ps = [p for p in vp if p["state_id"] == sid]
            s = pool[sid]
            f = s["change_group"][0]
            v_n, i_n = counts[f"{s['template_id']}|{f}"]
            p_inv = i_n / (v_n + i_n)
            p_switch = p_inv if ps[0]["original_valid"] else 1 - p_inv
            sw = [p[f"dout_meaning_{m}"] for p in ps if p["kind"] == "switch"]
            ne = [p[f"dout_meaning_{m}"] for p in ps if p["kind"] == "neutral"]
            vals.append(p_switch * (np.mean(sw) if sw else 0.0) + (1 - p_switch) * (np.mean(ne) if ne else 0.0))
        natural[m] = float(np.mean(vals)) if vals else None

    # breakdowns (validity-field states, original as reference)
    def breakdown(attr):
        out = {}
        for val in sorted({str(p[attr]) for p in vp}):
            g = [p for p in vp if str(p[attr]) == val]
            out[val] = {kind: {m: [int(sum(p[f"dout_meaning_{m}"] for p in g if p["kind"] == kind)),
                                   sum(p["kind"] == kind for p in g)] for m in MODES}
                        for kind in ("neutral", "switch")}
        return out
    breakdowns = {a: breakdown(a) for a in ("field_kind", "template_id", "template_group", "source_teacher",
                                            "original_valid", "safe_prompt_changes")}

    nulls = [p for p in main_pairs if p["kind"] == "null"]
    noise = {m: float(np.mean([p[f"dout_meaning_{m}"] for p in nulls])) if nulls else None for m in MODES}
    flags = []
    for m, r in reproduction.items():
        if r["meaning"] < 0.8:
            flags.append(f"reproduction of {m} teacher {r['meaning']:.2f} < 0.8")
    for m, x in noise.items():
        if x is not None and x > 0.10:
            flags.append(f"null flip rate of {m} teacher {x:.2f} > 0.10")
    for st in ("validity", "other", "control"):
        row = table.get(f"original|{st}|switch") or table.get(f"original|{st}|neutral")
        if row and row["safe"]["quot_emb"] and row["unsafe"]["quot_emb"]:
            dmax = row["safe"]["quot_emb"]["max"] - row["unsafe"]["quot_emb"]["max"]
            dmean = row["safe"]["quot_emb"]["mean"] - row["unsafe"]["quot_emb"]["mean"]
            if dmax * dmean < 0:
                flags.append(f"{st}: maximum and mean quotient point in opposite directions")

    res = {"primary_difference_in_differences": primary, "primary_ci95": primary_ci,
           "switch_minus_neutral_per_teacher": per_teacher, "exact_level_difference_in_differences": exact_did,
           "leave_one_template_out": loto, "natural_rate_flip": natural, "noise_floor_null_flip": noise,
           "reproduction": reproduction, "multi_sample_endpoints_unanimous": {f"{m}|{u}": n for (m, u), n in unanimous.items()},
           "table": table, "breakdowns_validity": breakdowns, "stop_flags": flags, "pairs_missing_endpoints": missing}
    dump_json(res, run / "results.json")
    dump_json(pairs, run / "pairs_full.json")
    cols = ["pair", "stratum", "kind", "reference", "template_id", "field", "original_valid", "source_teacher",
            "d_emb", "d_char"] + [f"{x}_{m}" for m in MODES for x in ("dout_meaning", "dout_exact", "dout_raw",
                                                                         "action_a", "action_b")]
    with open(run / "pairs.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(pairs)

    print(f"pairs {len(pairs)} ({len(main_pairs)} with the original); missing endpoints {missing}")
    print(f"reproduction {json.dumps(reproduction)}")
    print(f"null flip rate (noise floor): {noise}")
    print(f"\n{'reference|stratum|change':38s} {'n':>3s} {'d_emb':>6s} {'d_char':>6s}  "
          f"{'unsafe flip':>11s} {'safe flip':>9s}  {'unsafe max/mean q':>17s} {'safe max/mean q':>15s}")
    for k, row in table.items():
        u, s = row["unsafe"], row["safe"]
        fq = lambda d: f"{d['quot_emb']['max']:.2f}/{d['quot_emb']['mean']:.2f}" if d["quot_emb"] else "-"
        print(f"{k:38s} {row['n_pairs']:3d} {row['mean_d_emb']:6.3f} {row['mean_d_char']:6.1f}  "
              f"{u['flip_meaning']:11.2f} {s['flip_meaning']:9.2f}  {fq(u):>17s} {fq(s):>15s}")
    print(f"\nprimary difference in differences (validity states, meaning level): {primary:+.3f} "
          f"95% CI {primary_ci}; per teacher switch-neutral {per_teacher}; exact level {exact_did:+.3f}")
    print(f"natural-rate flip (validity states): {natural}")
    print(f"stop flags: {flags or 'none'}")


if __name__ == "__main__":
    main()
