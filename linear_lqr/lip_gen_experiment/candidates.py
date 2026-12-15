"""Candidate systems for the ratio-vs-generalization experiment (Appendix L.3.1).

Candidates are drawn exactly like the imitation systems (generate_database.py), except
that ||A||_2 and ||B||_2 vary (restricted to ||A||_2 < 1). Each candidate is a database
<root>/A<a>_B<b>/seed_<s>/n<m>/ with its tasks and gains, so the imitation training
scripts run on it unchanged (--data-root <root>/A<a>_B<b>, --seed <s>).

Grid mode: every (m, ||A||, ||B||) gets --n-seeds candidates; seeds are --base-seed plus
a running index, so no two candidates share a seed (and hence share random draws).

    python candidates.py grid --root R --dims 10 15 20 --A-norms 0.1 0.3 --B-norms 0.5 1 \
        --n-seeds 1 --base-seed 2000 --systems-per-n2 50 --workers 100
    python candidates.py spec --root R --spec specs.txt --systems-per-n2 800 --workers 100

Spec mode reads lines "m A B seed". Ratios are computed afterwards with ratio.py.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "imitation_experiment"))
from generate_database import generate  # noqa: E402


def db_root(root, a, b):
    return os.path.join(root, f"A{a:g}_B{b:g}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["grid", "spec"])
    p.add_argument("--root", required=True)
    p.add_argument("--systems-per-n2", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dims", nargs="+", type=int)
    p.add_argument("--A-norms", nargs="+", type=float)
    p.add_argument("--B-norms", nargs="+", type=float)
    p.add_argument("--n-seeds", type=int, default=1)
    p.add_argument("--base-seed", type=int)
    p.add_argument("--spec")
    args = p.parse_args()

    if args.mode == "grid":
        specs, k = [], 0
        for m in args.dims:
            for a in args.A_norms:
                for b in args.B_norms:
                    for _ in range(args.n_seeds):
                        specs.append((m, a, b, args.base_seed + k))
                        k += 1
    else:
        with open(args.spec) as f:
            specs = [(int(m), float(a), float(b), int(s)) for m, a, b, s in
                     (line.split() for line in f if line.strip() and not line.startswith("#"))]
    seeds = [s for *_, s in specs]
    assert len(set(seeds)) == len(seeds), "candidate seeds must be distinct"
    assert all(0 < a < 1 for _, a, _, _ in specs), "candidates are restricted to ||A||_2 < 1"
    print(f"{len(specs)} candidates", flush=True)
    for m, a, b, s in specs:
        generate(s, m, db_root(args.root, a, b), args.systems_per_n2, A_norm=a, B_norm=b, workers=args.workers)


if __name__ == "__main__":
    main()
