"""Collect the LQ experiments into results/: tables, figures and settings.

    python make_results.py --imitation <work-dir> --lipschitz <dir> --lipgen <dir> \
        [--lipgen-runs <runs-root>] [--out results]

<work-dir>/runs/{value,policy}/ hold the imitation runs and <work-dir>/data/ their databases
(imitation_experiment/run_paper.sh); --lipschitz is the output of lipschitz_experiment/
analyze.py (results/summary.json and figures/); --lipgen holds selection.json,
lip_gen_numbers.json, table8_rows.tex and the lip_gen figures (lip_gen_experiment/
run_lipgen.sh: jobs and aggregate), --lipgen-runs its training runs.

Writes tables.tex (Table 1 top four rows, Tables 2, 3, 5, 8), settings.md (effective settings
of every run, checked against Appendix L), lipschitz_summary.json, selection.json,
lip_gen_numbers.json, and the figures under the file names of the paper's figures.
Errors are x 1e4, mean +- std (population) over seeds; an error is bold when it is below
its counterpart minus the sum of their standard deviations (the paper's rule).
"""

import argparse
import glob
import inspect
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "imitation_experiment"))
from core.solvers import PAPER_HINF_SEARCH, find_min_gamma_for_Q  # noqa: E402
import imitation_config as IC  # noqa: E402

SCALE = 1e4
DIMS = (10, 15, 20)


def solver_settings():
    """PAPER_HINF_SEARCH plus the admissibility check, at its value in the gamma search."""
    check = inspect.signature(find_min_gamma_for_Q).parameters["require_admissible"].default
    return dict(PAPER_HINF_SEARCH, require_admissible=check)


def imitation_numbers(work):
    """{m: {regime: {variant: {metric: (mean, std, n)}}}} over seeds, x 1e4."""
    out, configs = {}, []
    for regime in ("value", "policy"):
        for path in glob.glob(os.path.join(work, "runs", regime, "n*_s*_*", "result.json")):
            r = json.load(open(path))
            m, variant = r["config"]["n"], r["config"]["variant"]
            configs.append((regime, path, r))
            d = out.setdefault(m, {}).setdefault(regime, {}).setdefault(variant, {})
            for k, v in r["final"].items():
                d.setdefault(k, []).append(SCALE * v)
    stats = {m: {g: {v: {k: (float(np.mean(x)), float(np.std(x)), len(x)) for k, x in d.items()}
                     for v, d in reg.items()} for g, reg in mm.items()} for m, mm in out.items()}
    return stats, configs


def fmt(mean_std, bold=False):
    s = f"{mean_std[0]:.2f} \\pm {mean_std[1]:.2f}"
    return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"


def bold_pair(a, b):
    """(bold a, bold b) by the paper's rule."""
    return a[0] < b[0] - (a[1] + b[1]), b[0] < a[0] - (a[1] + b[1])


def lq_table_rows(st, m):
    v, p = st[m]["value"], st[m]["policy"]
    bt = bold_pair(v["hinf"]["test"], v["lqr"]["test"])
    bi = bold_pair(p["hinf"]["intask"], p["lqr"]["intask"])
    bc = bold_pair(p["hinf"]["crosstask"], p["lqr"]["crosstask"])
    return [
        f"\\multirow{{2}}{{*}}{{Infinite Sample}} & Safe   & $-$ & {fmt(v['hinf']['test'], bt[0])} \\\\",
        f"                             & Unsafe & $-$ & {fmt(v['lqr']['test'], bt[1])} \\\\",
        "\\midrule",
        f"\\multirow{{2}}{{*}}{{Finite Sample}} & Safe   & {fmt(p['hinf']['intask'], bi[0])} & {fmt(p['hinf']['crosstask'], bc[0])} \\\\",
        f"                     & Unsafe & {fmt(p['lqr']['intask'], bi[1])} & {fmt(p['lqr']['crosstask'], bc[1])} \\\\",
    ]


def table5_rows(st):
    rows = []
    for regime, label, key in (("value", "Infinite Sample", "train"), ("policy", "Finite Sample", "train")):
        for variant, name in (("hinf", "Safe  "), ("lqr", "Unsafe")):
            cells = " & ".join(fmt(st[m][regime][variant][key]) for m in DIMS)
            lead = f"\\multirow{{2}}{{*}}{{{label}}}" if variant == "hinf" else " " * 20
            rows.append(f"{lead} & {name} & {cells} \\\\")
    return rows


def label(path):
    """Experiment of a run: imitation, or the bin A<a>_B<b> of a ratio-vs-generalization run."""
    parts = os.path.normpath(path).split(os.sep)
    return next((x for x in parts if x.startswith("A") and "_B" in x), "imitation")


def lipgen_configs(runs_root):
    out = []
    for regime in ("value", "policy"):
        for path in sorted(glob.glob(os.path.join(runs_root, "A*_B*", regime, "n*_s*_*", "result.json"))):
            out.append((regime, path, json.load(open(path))))
    return out


def check_settings(configs):
    """Effective settings of every run, checked against imitation_config."""
    problems, rows = [], []
    for regime, path, r in sorted(configs, key=lambda x: x[1]):
        c = r["config"]
        m = c["n"]
        want = dict(IC.VALUE[m] if regime == "value" else IC.POLICY[m], **IC.MODEL, **IC.OPT,
                    eval_every=25, plateau_patience=30, plateau_factor=0.1, train_frac=0.8)
        if regime == "policy":
            n = IC.finite_sample_counts(m)
            want.update(num_tasks=n["num_tasks"], train_states_per_task=n["train_states"],
                        intask_test_states_per_task=n["test_states"])
        bad = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
        if bad:
            problems.append(f"{path}: {bad}")
        rows.append(f"| {label(path)} | {regime} | {m} | {r['seed']} | {c['variant']} | {c['batch_size']} | {c['max_epochs']} | "
                    f"{r['epochs']} | {r['stop']} | {r['seconds'] / 3600:.2f} |")
    return problems, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imitation", required=True)
    p.add_argument("--lipschitz")
    p.add_argument("--lipgen")
    p.add_argument("--lipgen-runs")
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    args = p.parse_args()
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)

    st, configs = imitation_numbers(args.imitation)
    tex = []
    for m, label_ in ((10, "Table 1, top four rows (m = 10)"), (15, "Table 2 (m = 15)"), (20, "Table 3 (m = 20)")):
        if m in st:
            tex += [f"% {label_}"] + lq_table_rows(st, m) + [""]
    if all(m in st for m in DIMS):
        tex += ["% Table 5 (training errors; columns m = 10, 15, 20)"] + table5_rows(st) + [""]
    if args.lipgen and os.path.exists(os.path.join(args.lipgen, "table8_rows.tex")):
        tex += ["% Table 8 (ranges of the Lipschitz ratio; one column per bin, in increasing order)",
                open(os.path.join(args.lipgen, "table8_rows.tex")).read()]
    open(os.path.join(args.out, "tables.tex"), "w").write("\n".join(tex) + "\n")

    if args.lipschitz:
        shutil.copy(os.path.join(args.lipschitz, "results", "summary.json"),
                    os.path.join(args.out, "lipschitz_summary.json"))
        for src, dst in (("general_systems_ratio", "general_systems_emp_ratio"),
                         ("general_systems_breakdown_m=4", "general_systems_emp_ratio_breakdown_n=4"),
                         ("general_systems_breakdown_m=8", "general_systems_emp_ratio_breakdown_n=8")):
            for ext in ("pdf", "png"):
                shutil.copy(os.path.join(args.lipschitz, "figures", f"{src}.{ext}"),
                            os.path.join(args.out, "figures", f"{dst}.{ext}"))
    if args.lipgen:
        for name in ("selection.json", "lip_gen_numbers.json"):
            shutil.copy(os.path.join(args.lipgen, name), os.path.join(args.out, name))
        for f in glob.glob(os.path.join(args.lipgen, "lip_gen_n=*.*")):
            shutil.copy(f, os.path.join(args.out, "figures", os.path.basename(f)))

    if args.lipgen_runs:
        configs += lipgen_configs(args.lipgen_runs)
    problems, rows = check_settings(configs)
    metas = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.imitation, "data", "seed_*", "n*", "meta.json")))]
    settings = ["# Effective settings of the LQ experiments", "",
                "## Solver (all experiments; core.solvers.PAPER_HINF_SEARCH)", "",
                "```", json.dumps(solver_settings()), "```", "",
                "## Imitation data (generate_database.py)", "",
                f"Seeds {', '.join(map(str, IC.SEEDS))}; m in {{{', '.join(map(str, IC.DIMS))}}}; "
                f"{IC.SYSTEMS_PER_N2} m^2 tasks; ||A||_2 = {IC.A_NORM:g}, ||B||_2 = {IC.B_NORM:g}; "
                "R = M M^T rescaled to a Frobenius norm uniform in [0.25, 1], plus 0.01 I; D = I; Q drawn like R "
                "(without 0.01 I).", "",
                "| seed | m | tasks kept / drawn | dropped (no feasible gamma) |", "|---|---|---|---|"]
    settings += [f"| {x['seed']} | {x['n']} | {x['num_tasks']} / {x['num_attempted']} | {x['skipped']} |" for x in metas]
    settings += ["", "## Training runs (from each run's result.json)", "",
                 "Common: hidden 2048, 3 layers, GELU, LayerNorm; Adam lr 1e-5, no weight decay; ReduceLROnPlateau "
                 "x0.1 / 30 epochs on the epoch training loss, stop below min lr 1e-9; checks every 25 epochs, stop "
                 "after 5 checks without a 1% relative improvement (infinite: training loss; finite: held-out states of "
                 "training tasks); 80/20 task split; loss and metric: normalized squared error, eps 1e-12; "
                 "finite: 10 m^2 tasks, 4 m^2 training states per training task and per unseen task, m held-out "
                 "states per training task, x ~ N(0, I). The ratio-vs-generalization runs (bins A<a>_B<b>) use "
                 "the same settings for their m.", "",
                 "| experiment | regime | m | seed | teacher | batch | max epochs | epochs run | stop | hours |",
                 "|---|---|---|---|---|---|---|---|---|---|"] + rows
    settings += ["", "Settings check against Appendix L: " + ("all runs match." if not problems else "MISMATCHES:")]
    settings += [f"- {x}" for x in problems]
    open(os.path.join(args.out, "settings.md"), "w", encoding="utf-8").write("\n".join(settings) + "\n")
    print(f"wrote {args.out}: tables.tex, settings.md, figures/" + (", records" if args.lipgen or args.lipschitz else ""))
    if problems:
        print("SETTINGS MISMATCHES:\n" + "\n".join(problems))


if __name__ == "__main__":
    main()
