"""Aggregate the ratio-vs-generalization runs into Figures 2, 5, 6 (Appendix L.3.2).

For each selected system and each regime, the generalization gap of a student is
L(Theta_test) - L(Theta_train) (errors x 1e4): test - train in the infinite sample
limit, and unseen tasks - held-out states of training tasks in the finite sample
regime. The plotted quantity is the safe gap minus the unsafe gap. Per bin of systems
(select_systems.py): marker at exp(mean log difference) over the bin's systems, error bar
exp(mean +- std of the log difference), horizontal position the geometric mean of their
Lipschitz ratios. A non-positive difference cannot be put in log scale; it is reported,
and the bin's marker is left out.

Writes <out-dir>/lip_gen_n=<m>.{pdf,png} and <out-dir>/lip_gen_numbers.json.

    python aggregate.py --selection <dir>/selection.json --runs-root <dir>/runs --out-dir <dir>
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

SCALE = 1e4
REGIMES = (("value", "Infinite Sample", "test", "train"), ("policy", "Finite Sample", "crosstask", "intask"))


def load_final(path):
    with open(path) as f:
        return json.load(f)["final"]


def gaps(runs_root, sid, m, seed):
    out = {}
    for regime, _, unseen, seen in REGIMES:
        g = {}
        for v in ("lqr", "hinf"):
            sub = f"n{m}_s{seed}_{v}"
            final = load_final(os.path.join(runs_root, sid, regime, sub, "result.json"))
            g[v] = SCALE * (final[unseen] - final[seen])
        out[regime] = dict(gap_safe=g["hinf"], gap_unsafe=g["lqr"], diff=g["hinf"] - g["lqr"])
    return out


def plot(m, points, out_dir):
    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.7), sharey=True)
    for ax, (regime, title, _, _) in zip(axes, REGIMES):
        pts = [p for p in points if p[regime]["center"] is not None]
        x = [p["x"] for p in pts]
        y = [p[regime]["center"] for p in pts]
        lo = [p[regime]["center"] - p[regime]["low"] for p in pts]
        hi = [p[regime]["high"] - p[regime]["center"] for p in pts]
        ax.errorbar(x, y, yerr=[lo, hi], color="tab:blue", lw=2.5, marker="o", ms=8, mfc="white", mew=2,
                    capsize=4, elinewidth=1.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        # The ratios may span less than two decades: label 1-2-5 ticks only, so labels never overlap.
        lo, hi = min(p["x"] for p in points), max(p["x"] for p in points)
        ticks = [t * 10.0 ** k for k in range(-1, 4) for t in (1, 2, 5) if lo / 1.3 <= t * 10.0 ** k <= hi * 1.3]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title)
        ax.set_xlabel(r"Lip($K_{\mathrm{safe}}$) / Lip($K_{\mathrm{unsafe}}$)")
        ax.grid(True, which="major", alpha=0.4)
    axes[0].set_ylabel(r"Gap$_{\mathrm{safe}}$ $-$ Gap$_{\mathrm{unsafe}}$")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"lip_gen_n={m}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selection", required=True)
    p.add_argument("--runs-root", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    selection = json.load(open(args.selection))
    os.makedirs(args.out_dir, exist_ok=True)

    numbers = {}
    for m_key, sel in selection.items():
        m = int(m_key)
        points = []
        for r in sel["ranges"]:
            systems = []
            for c in r["systems"]:
                systems.append(dict(system_id=c["system_id"], ratio=c["ratio"], seed=c["seed"],
                                    **gaps(args.runs_root, c["system_id"], m, c["seed"])))
            point = dict(target=r["target"], interval=r["interval"], systems=systems,
                         x=float(np.exp(np.mean(np.log([s["ratio"] for s in systems])))))
            for regime, *_ in REGIMES:
                d = np.array([s[regime]["diff"] for s in systems])
                if np.all(d > 0):
                    mu, sd = np.log(d).mean(), np.log(d).std()
                    point[regime] = dict(center=float(np.exp(mu)), low=float(np.exp(mu - sd)),
                                         high=float(np.exp(mu + sd)), n_nonpositive=0)
                else:
                    point[regime] = dict(center=None, low=None, high=None, n_nonpositive=int((d <= 0).sum()))
                    print(f"m={m} range target {r['target']:.3g} {regime}: {int((d <= 0).sum())} non-positive "
                          f"gap differences {d.tolist()}")
            points.append(point)
        plot(m, points, args.out_dir)
        numbers[m] = points
        for pt in points:
            print(f"m={m} x={pt['x']:.3g}: " + "  ".join(
                f"{reg}={pt[reg]['center']:.4g}" if pt[reg]["center"] else f"{reg}=n/a" for reg, *_ in REGIMES))
    with open(os.path.join(args.out_dir, "lip_gen_numbers.json"), "w") as f:
        json.dump(numbers, f, indent=1)


if __name__ == "__main__":
    main()
