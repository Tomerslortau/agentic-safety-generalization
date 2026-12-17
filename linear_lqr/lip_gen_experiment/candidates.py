"""Systems of the ratio-vs-generalization experiment (Appendix L.3).

Each system is drawn exactly like the imitation systems (generate_database.py), with
||A||_2 and ||B||_2 set per bin (restricted to ||A||_2 < 1). Each system is a database
<root>/A<a>_B<b>/seed_<s>/n<m>/ with its tasks and gains, so the imitation training
scripts run on it unchanged (--data-root <root>/A<a>_B<b>, --seed <s>). With
||A||_2 = ||B||_2 = 0.5 and the imitation seeds, the databases are those of Appendix L.2.

    python candidates.py spec --root R --spec spec.txt --systems-per-n2 800 --workers 100

The spec file has one line "m A B seed" per system (lip_gen_config.py writes it). Ratios
are computed afterwards with ratio.py.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "imitation_experiment"))
from generate_database import generate  # noqa: E402


def db_root(root, a, b):
    return os.path.join(root, f"A{a:g}_B{b:g}")


def read_spec(path):
    with open(path) as f:
        return [(int(m), float(a), float(b), int(s)) for m, a, b, s in
                (line.split() for line in f if line.strip() and not line.startswith("#"))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["spec"])
    p.add_argument("--root", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--systems-per-n2", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()

    specs = read_spec(args.spec)
    keys = [(m, a, b, s) for m, a, b, s in specs]
    assert len(set(keys)) == len(keys), "duplicate systems in the spec"
    by_dim = [(m, s) for m, _, _, s in specs]
    assert len(set(by_dim)) == len(by_dim), "systems of the same dimension must have distinct seeds"
    assert all(0 < a < 1 for _, a, _, _ in specs), "systems are restricted to ||A||_2 < 1"
    print(f"{len(specs)} systems", flush=True)
    for m, a, b, s in specs:
        generate(s, m, db_root(args.root, a, b), args.systems_per_n2, A_norm=a, B_norm=b, workers=args.workers)


if __name__ == "__main__":
    main()
