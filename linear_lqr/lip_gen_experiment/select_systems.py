"""Choose the systems of the ratio-vs-generalization experiment and write their jobs.

For each dimension m, over all full candidates (databases with 800 m^2 attempted tasks
and a ratio.json, under --roots): the attainable range [r_min, r_max] of the Lipschitz
ratio, --n-ranges targets evenly spaced in log scale across it, and for each target the
--per-range unused candidates closest to it in log scale. Each range is reported as the
interval spanned by its systems (Table 8). A warning is printed when a chosen system
lies more than half a log-spacing from its target, i.e. when more candidates are needed
near that target.

Writes <out-dir>/selection.json, <out-dir>/table8_rows.tex and the training jobs
(L.2.2 and L.2.3 settings for that m, one seed per system: the system's seed) to
<out-dir>/jobs_lipgen.tsv for run_queue.py.

    python select_systems.py --roots <cand-root> <imitation data root> --out-dir <dir> \
        --runs-root <dir>/runs_lipgen [--dims 10 15 20]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "imitation_experiment"))
from paper_settings import ORDER, policy_job, value_job, write_jobs  # noqa: E402


def full_candidates(roots):
    out = []
    for root in roots:
        for path in glob.glob(os.path.join(root, "**", "ratio.json"), recursive=True):
            db = os.path.dirname(path)
            r = json.load(open(path))
            meta = json.load(open(os.path.join(db, "meta.json")))
            if meta["num_attempted"] == 800 * r["m"] ** 2:
                r.update(db=db, data_root=os.path.dirname(os.path.dirname(db)),
                         A_norm=meta.get("A_norm", 0.5), B_norm=meta.get("B_norm", 0.5),
                         audit_max_rel_dev=meta.get("audit_max_rel_dev"), skipped=meta["skipped"])
                out.append(r)
    return out


def select(cands, n_ranges, per_range):
    logs = np.log([c["ratio"] for c in cands])
    targets = np.exp(np.linspace(logs.min(), logs.max(), n_ranges))
    spacing = (logs.max() - logs.min()) / max(1, n_ranges - 1)
    used, ranges = set(), []
    for t in targets:
        order = sorted((i for i in range(len(cands)) if i not in used), key=lambda i: abs(logs[i] - np.log(t)))
        chosen = order[:per_range]
        used.update(chosen)
        far = [cands[i]["ratio"] for i in chosen if abs(logs[i] - np.log(t)) > spacing / 2]
        ranges.append(dict(target=float(t), systems=[cands[i] for i in chosen],
                           interval=[min(cands[i]["ratio"] for i in chosen), max(cands[i]["ratio"] for i in chosen)],
                           far_from_target=far))
    return dict(attainable=[float(np.exp(logs.min())), float(np.exp(logs.max()))], n_candidates=len(cands),
                targets=[float(t) for t in targets], ranges=ranges)


def system_id(c):
    return f"m{c['m']}_A{c['A_norm']:g}_B{c['B_norm']:g}_s{c['seed']}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roots", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--runs-root", required=True)
    p.add_argument("--dims", nargs="+", type=int, default=[10, 15, 20])
    p.add_argument("--n-ranges", type=int, default=5)
    p.add_argument("--per-range", type=int, default=3)
    p.add_argument("--python", default=os.environ.get("PYTHON", "python"))
    args = p.parse_args()

    cands = full_candidates(args.roots)
    selection, rows, jobs = {}, [], {}
    for m in args.dims:
        cm = [c for c in cands if c["m"] == m]
        if len(cm) < args.n_ranges * args.per_range:
            print(f"m={m}: only {len(cm)} full candidates; need {args.n_ranges * args.per_range}")
            continue
        sel = select(cm, args.n_ranges, args.per_range)
        selection[m] = sel
        print(f"m={m}: {len(cm)} candidates, attainable ratio [{sel['attainable'][0]:.3g}, {sel['attainable'][1]:.3g}]")
        for k, r in enumerate(sel["ranges"]):
            print(f"  range {k + 1}: target {r['target']:.3g}, systems "
                  + ", ".join(f"{c['ratio']:.3g}" for c in r["systems"])
                  + (f"  WARNING far from target: {r['far_from_target']}" if r["far_from_target"] else ""))
        rows.append(f"$\\dstate = {m}$ & " + " & ".join(f"$[{r['interval'][0]:.3g}, {r['interval'][1]:.3g}]$"
                                                         for r in sel["ranges"]) + " \\\\")
        for r in sel["ranges"]:
            for c in r["systems"]:
                sid = system_id(c)
                c["system_id"] = sid
                base = os.path.join(args.runs_root, sid)
                for v in ("lqr", "hinf"):
                    jobs.setdefault(("value", m), []).append(
                        value_job(m, c["seed"], v, c["data_root"], os.path.join(base, "value"), args.python,
                                  name_prefix=f"lg_{sid}_"))
                    jobs.setdefault(("policy", m), []).append(
                        policy_job(m, c["seed"], v, c["data_root"], os.path.join(base, "policy"), args.python,
                                   name_prefix=f"lg_{sid}_"))

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "selection.json"), "w") as f:
        json.dump(selection, f, indent=1)
    with open(os.path.join(args.out_dir, "table8_rows.tex"), "w") as f:
        f.write("\n".join(rows) + "\n")
    ordered = [j for key in ORDER for j in jobs.get(key, [])]
    write_jobs(ordered, os.path.join(args.out_dir, "jobs_lipgen.tsv"))


if __name__ == "__main__":
    main()
