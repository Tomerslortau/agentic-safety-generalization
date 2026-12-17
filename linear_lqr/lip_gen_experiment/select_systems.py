"""Collect the systems of the ratio-vs-generalization experiment and write their jobs.

The systems come in bins, one per setting of (||A||_2, ||B||_2), the same settings for
every dimension m, with several seeds (systems) per bin. --spec lists them, one line
"m A B seed" per system, as for candidates.py spec. Each system's database
<data-root>/A<a>_B<b>/seed_<s>/n<m> (candidates.py) must hold its ratio.json (ratio.py).
The Lipschitz ratio of a system is ratio.json's ratio: L_safe / L_unsafe, each the maximum
over all pairs of the system's 800 m^2 tasks.

Writes <out-dir>/selection.json (per m, the bins in increasing order of the geometric
mean of their ratios), <out-dir>/table8_rows.tex (per m, the interval spanned by the
ratios of each bin's systems) and the training jobs (L.2.2 and L.2.3 settings for that m,
one seed per system: the system's seed) to <out-dir>/jobs_lipgen.tsv for run_queue.py.
Runs go to <runs-root>/A<a>_B<b>/{value,policy}/n<m>_s<seed>_<variant>/.

    python select_systems.py --spec spec.txt --data-root <root> --out-dir <dir> --runs-root <dir>/runs
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "imitation_experiment"))
from candidates import db_root  # noqa: E402
from paper_settings import ORDER, policy_job, value_job, write_jobs  # noqa: E402


def read_spec(path):
    with open(path) as f:
        return [(int(m), float(a), float(b), int(s)) for m, a, b, s in
                (line.split() for line in f if line.strip() and not line.startswith("#"))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--runs-root", required=True)
    p.add_argument("--ratio-root", help="read ratio.json from here (ratio.py --out-root) instead of the databases")
    p.add_argument("--python", default=os.environ.get("PYTHON", "python"))
    args = p.parse_args()

    bins = {}
    for m, a, b, s in read_spec(args.spec):
        data_root = db_root(args.data_root, a, b)
        db = os.path.join(data_root, f"seed_{s}", f"n{m}")
        rdir = os.path.join(args.ratio_root, os.path.relpath(db, args.data_root)) if args.ratio_root else db
        r = json.load(open(os.path.join(rdir, "ratio.json")))
        meta = json.load(open(os.path.join(db, "meta.json")))
        assert meta["num_attempted"] == 800 * m ** 2, f"{db}: not a full database"
        bins.setdefault(m, {}).setdefault((a, b), []).append(dict(
            system_id=os.path.basename(data_root), seed=s, A_norm=a, B_norm=b, db=db, data_root=data_root,
            ratio=r["ratio"], L_safe=r["L_safe"], L_unsafe=r["L_unsafe"], skipped=meta["skipped"]))

    selection, rows, jobs = {}, [], {}
    for m in sorted(bins):
        ranges = []
        for (a, b), systems in bins[m].items():
            ratios = [c["ratio"] for c in systems]
            ranges.append(dict(A_norm=a, B_norm=b, target=float(np.exp(np.mean(np.log(ratios)))),
                               interval=[min(ratios), max(ratios)], systems=systems))
        ranges.sort(key=lambda r: r["target"])
        all_ratios = [c["ratio"] for r in ranges for c in r["systems"]]
        selection[m] = dict(attainable=[min(all_ratios), max(all_ratios)], n_candidates=len(all_ratios),
                            ranges=ranges)
        print(f"m={m}: " + "; ".join(f"(||A||={r['A_norm']:g}, ||B||={r['B_norm']:g}) "
                                    + ", ".join(f"{c['ratio']:.3g}" for c in r["systems"]) for r in ranges))
        rows.append(f"$\\dstate = {m}$ & " + " & ".join(f"$[{r['interval'][0]:.3g}, {r['interval'][1]:.3g}]$"
                                                         for r in ranges) + " \\\\")
        for r in ranges:
            for c in r["systems"]:
                base = os.path.join(args.runs_root, c["system_id"])
                for v in ("lqr", "hinf"):
                    jobs.setdefault(("value", m), []).append(
                        value_job(m, c["seed"], v, c["data_root"], os.path.join(base, "value"), args.python,
                                  name_prefix=f"{c['system_id']}_"))
                    jobs.setdefault(("policy", m), []).append(
                        policy_job(m, c["seed"], v, c["data_root"], os.path.join(base, "policy"), args.python,
                                   name_prefix=f"{c['system_id']}_"))

    os.makedirs(args.out_dir, exist_ok=True)
    public = {m: dict(sel, ranges=[dict(r, systems=[{k: v for k, v in c.items() if k not in ("db", "data_root")}
                                                     for c in r["systems"]]) for r in sel["ranges"]])
              for m, sel in selection.items()}  # no machine-specific paths in the output
    with open(os.path.join(args.out_dir, "selection.json"), "w") as f:
        json.dump(public, f, indent=1)
    with open(os.path.join(args.out_dir, "table8_rows.tex"), "w") as f:
        f.write("\n".join(rows) + "\n")
    write_jobs([j for key in ORDER for j in jobs.get(key, [])], os.path.join(args.out_dir, "jobs_lipgen.tsv"))


if __name__ == "__main__":
    main()
