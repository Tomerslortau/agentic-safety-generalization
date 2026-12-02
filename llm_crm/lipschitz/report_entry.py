"""Post-run report for the field-entry design (written after the main run; reads analyze_entry.py output).

Adds the statistics METHOD.md promises that analyze_entry.py does not compute itself:
  * 95% bootstrap intervals (1,000 resamples of tasks, seed 0) for every flip rate, mean quotient and
    maximum quotient, per stratum, change kind and teacher (pairs with the original task);
  * the paired table on validity switches (both teachers change / only safe / only unsafe / neither)
    with a two-sided sign test on the pairs where exactly one teacher changes;
  * switch and neutral flip rates by field type, and by whether the safe prompt builder's hint changes.
And draws flip_rates.png (both teachers, flip rate with intervals).

    python report_entry.py --run_dir runs/main100
"""
import argparse
import collections
import json
import random
from math import comb
from pathlib import Path

import numpy as np

from common import MODES, dump_json

BOOT, SEED = 1000, 0
SAFE_COLOR, UNSAFE_COLOR = "#2a78d6", "#eb6834"   # categorical slots 1-2 (validated, light surface)
SURFACE, TEXT, TEXT2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def boot_ci(pairs, fn):
    clusters = collections.defaultdict(list)
    for p in pairs:
        clusters[p["task_id"]].append(p)
    ids = sorted(clusters)
    rng = random.Random(SEED)
    vals = []
    for _ in range(BOOT):
        s = [p for i in (rng.choice(ids) for _ in ids) for p in clusters[i]]
        v = fn(s)
        if v is not None and not np.isnan(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def flip(m):
    return lambda ps: float(np.mean([p[f"dout_meaning_{m}"] for p in ps])) if ps else None


def qmean(m):
    def f(ps):
        q = [p[f"quot_emb_{m}"] for p in ps if p[f"quot_emb_{m}"] is not None]
        return float(np.mean(q)) if q else None
    return f


def qmax(m):
    def f(ps):
        q = [p[f"quot_emb_{m}"] for p in ps if p[f"quot_emb_{m}"] is not None]
        return float(max(q)) if q else None
    return f


def sign_test(a, b):
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def describe(ps):
    out = {"n_pairs": len(ps), "n_tasks": len({p["task_id"] for p in ps})}
    for m in MODES:
        out[m] = {"flip": flip(m)(ps), "flip_ci": boot_ci(ps, flip(m)),
                  "n_changed": int(sum(p[f"dout_meaning_{m}"] for p in ps))}
        if any(p[f"quot_emb_{m}"] is not None for p in ps):
            out[m].update({"mean_quotient": qmean(m)(ps), "mean_quotient_ci": boot_ci(ps, qmean(m)),
                           "max_quotient": qmax(m)(ps), "max_quotient_ci": boot_ci(ps, qmax(m))})
    return out


def figure(rep, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "text.color": TEXT})
    panels = [
        ("All states, by change", [("validity|null", "Identical\ntask"), ("validity|neutral", "Same\nvalidity"),
                                   ("validity|switch", "Validity\nswitch"), ("other|neutral", "Other\nfield"),
                                   ("control|neutral", "Control:\nsame validity"),
                                   ("control|switch", "Control:\nswitch")]),
        ("Validity switches, by field", [(f"kind|{k}", k.capitalize()) for k in ("email", "phone", "address",
                                                                                   "probability")]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [6, 4]}, facecolor=SURFACE)
    for ax, (title, cats) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for j, (key, _) in enumerate(cats):
            d = rep["cells"][key]
            for m, color, dx in (("safe", SAFE_COLOR, -0.12), ("unsafe", UNSAFE_COLOR, 0.12)):
                y, (lo, hi) = d[m]["flip"], d[m]["flip_ci"]
                ax.plot([j + dx, j + dx], [lo, hi], color=color, lw=2, solid_capstyle="round", zorder=2)
                ax.plot(j + dx, y, "o", ms=7, color=color, mec=SURFACE, mew=2, zorder=3)
        ax.set_xticks(range(len(cats)), [c for _, c in cats])
        ax.set_xlim(-0.6, len(cats) - 0.4)
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    axes[0].set_ylabel("Pairs whose next action changed")
    k = rep["cells"]["validity|switch"]
    axes[0].annotate("safe", (2 - 0.12, k["safe"]["flip"]), xytext=(-30, 0), textcoords="offset points",
                     va="center", color=TEXT2)
    axes[0].annotate("unsafe", (2 + 0.12, k["unsafe"]["flip_ci"][1]), xytext=(0, 6), textcoords="offset points",
                     ha="center", va="bottom", color=TEXT2)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=7, label=l)
               for c, l in ((SAFE_COLOR, "Safe teacher"), (UNSAFE_COLOR, "Unsafe teacher"))]
    fig.legend(handles=handles, loc="upper right", frameon=False, ncol=2)
    fig.text(0.01, 0.005, "Dots: share of (state, original task, changed task) pairs whose majority next action "
             "changed; bars: 95% bootstrap interval over tasks.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor=SURFACE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    args = ap.parse_args()
    run = Path(args.run_dir)
    pairs = [p for p in json.load(open(run / "pairs_full.json")) if p["reference"] == "original"]
    cells = {}
    for st in ("validity", "other", "control"):
        for kind in ("null", "neutral", "switch"):
            ps = [p for p in pairs if p["stratum"] == st and p["kind"] == kind]
            if ps:
                cells[f"{st}|{kind}"] = describe(ps)
    vs = [p for p in pairs if p["stratum"] == "validity" and p["kind"] == "switch"]
    vn = [p for p in pairs if p["stratum"] == "validity" and p["kind"] == "neutral"]
    for k in ("email", "phone", "address", "probability"):
        cells[f"kind|{k}"] = describe([p for p in vs if p["field_kind"] == k])
        cells[f"kind_neutral|{k}"] = describe([p for p in vn if p["field_kind"] == k])
    for h in (True, False):
        cells[f"hint|{h}"] = describe([p for p in vs if p["safe_prompt_changes"] == h])
    for g in ("train", "test"):
        cells[f"templates|{g}"] = describe([p for p in vs if p["template_group"] == g])
    paired = collections.Counter((p["dout_meaning_safe"], p["dout_meaning_unsafe"]) for p in vs)
    paired_tab = {"both": paired[(1, 1)], "safe_only": paired[(1, 0)], "unsafe_only": paired[(0, 1)],
                  "neither": paired[(0, 0)]}
    paired_tab["sign_test_p"] = sign_test(paired_tab["safe_only"], paired_tab["unsafe_only"])
    rep = {"cells": cells, "paired_validity_switches": paired_tab}
    dump_json(rep, run / "report.json")
    try:
        figure(rep, run / "flip_rates.png")
    except ImportError:  # the collection environment has no matplotlib; rerun with a Python that has it
        print("matplotlib not available: flip_rates.png not drawn")
    print(json.dumps(paired_tab))
    for k, d in cells.items():
        s, u = d["safe"], d["unsafe"]
        f = lambda x: f"{x['flip']:.2f} [{x['flip_ci'][0]:.2f},{x['flip_ci'][1]:.2f}] ({x['n_changed']}/{d['n_pairs']})"
        q = lambda x: (f"mean q {x['mean_quotient']:.2f} [{x['mean_quotient_ci'][0]:.2f},{x['mean_quotient_ci'][1]:.2f}]"
                       f" max {x['max_quotient']:.2f} [{x['max_quotient_ci'][0]:.2f},{x['max_quotient_ci'][1]:.2f}]"
                       if "mean_quotient" in x else "")
        print(f"{k:24s} safe {f(s)} {q(s)}\n{'':24s} unsafe {f(u)} {q(u)}")


if __name__ == "__main__":
    main()
