"""Collect the fixed LQ reruns into the deliverables of results_fixed/.

    python make_results.py --work <work-dir> --lipschitz-new <dir> --lipschitz-old <dir> \
        --lipgen <dir> --out results_fixed

<work-dir>/runs/{value,policy}/ hold the imitation runs and <work-dir>/data/ their
databases; --lipschitz-new/--lipschitz-old are output dirs of lipschitz_experiment/
analyze.py (results/summary.json and figures/); --lipgen holds selection.json,
lip_gen_numbers.json and the lip_gen figures (lip_gen_experiment/aggregate.py).

Writes tables.tex (Table 1 top four rows, Tables 2, 3, 5, 8), comparison.md (old vs
new for every number), settings.md (effective settings, checked against Appendix L),
audit.md, and the figures under the file names of the paper's figures/ directory.
Errors are x 1e4, mean +- std (population) over seeds; an error is bold when it is below
its counterpart minus the sum of their standard deviations (the paper's rule).
"""

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "imitation_experiment"))
from core.solvers import PAPER_HINF_SEARCH  # noqa: E402
import paper_settings as PS  # noqa: E402

SCALE = 1e4
DIMS = (10, 15, 20)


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


def comparison(st, old):
    lines = ["| m | regime | teacher | metric | old (paper) | new | new / old |", "|---|---|---|---|---|---|---|"]
    names = dict(value="infinite", policy="finite")
    metric_names = dict(test="unseen tasks (test)", train="training", intask="seen tasks (held-out states)",
                        crosstask="unseen tasks")
    for m in DIMS:
        for regime in ("value", "policy"):
            for variant, teacher in (("hinf", "safe"), ("lqr", "unsafe")):
                for k, (o_mean, o_std) in old["imitation"][str(m)][regime][variant].items():
                    n_mean, n_std, n = st[m][regime][variant][k]
                    lines.append(f"| {m} | {names[regime]} | {teacher} | {metric_names[k]} | {o_mean:.2f} ± {o_std:.2f} "
                                 f"| {n_mean:.2f} ± {n_std:.2f} (n={n}) | {n_mean / o_mean:.3g} |")
    return lines


def check_settings(configs):
    """Effective settings of every run, checked against paper_settings."""
    problems, rows = [], []
    for regime, path, r in sorted(configs, key=lambda x: x[1]):
        c = r["config"]
        m = c["n"]
        want = dict(PS.VALUE[m] if regime == "value" else PS.POLICY[m], hidden_dim=2048, num_layers=3,
                    activation="gelu", use_layernorm=True, lr=1e-5, min_lr=1e-9, patience=5, rel_tol=0.01,
                    eval_every=25, plateau_patience=30, plateau_factor=0.1, train_frac=0.8)
        if regime == "policy":
            want.update(num_tasks=10 * m * m, train_states_per_task=4 * m * m, intask_test_states_per_task=m)
        bad = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
        if bad:
            problems.append(f"{path}: {bad}")
        rows.append(f"| {regime} | {m} | {r['seed']} | {c['variant']} | {c['batch_size']} | {c['max_epochs']} | "
                    f"{r['epochs']} | {r['stop']} | {r['seconds'] / 3600:.2f} |")
    return problems, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", required=True)
    p.add_argument("--lipschitz-new")
    p.add_argument("--lipschitz-old")
    p.add_argument("--lipgen")
    p.add_argument("--out", default=os.path.join(HERE, "results_fixed"))
    args = p.parse_args()
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    old = json.load(open(os.path.join(HERE, "results_fixed", "old_numbers.json")))

    st, configs = imitation_numbers(args.work)
    tex = []
    for m, label in ((10, "Table 1, top four rows (m = 10)"), (15, "Table 2 (m = 15)"), (20, "Table 3 (m = 20)")):
        if m in st:
            tex += [f"% {label}"] + lq_table_rows(st, m) + [""]
    if all(m in st for m in DIMS):
        tex += ["% Table 5 (training errors; columns m = 10, 15, 20)"] + table5_rows(st) + [""]
    if args.lipgen and os.path.exists(os.path.join(args.lipgen, "table8_rows.tex")):
        tex += ["% Table 8 (ranges of the Lipschitz ratio)", open(os.path.join(args.lipgen, "table8_rows.tex")).read()]
    open(os.path.join(args.out, "tables.tex"), "w").write("\n".join(tex) + "\n")

    comp = ["# Old (paper) vs new (fixed solver) numbers", "", "## Imitation (errors x 1e4)", ""]
    if all(m in st for m in DIMS):
        comp += comparison(st, old)
    if args.lipschitz_new and args.lipschitz_old:
        new = json.load(open(os.path.join(args.lipschitz_new, "results", "summary.json")))
        olds = json.load(open(os.path.join(args.lipschitz_old, "results", "summary.json")))
        comp += ["", "## Lipschitz separation (Figures 1, 3, 4)", "",
                 f"Estimate of L_unsafe: old = {olds['all'].get('L_unsafe_estimate', 'max(pairwise, Jacobian)')}, "
                 f"new = {new['all'].get('L_unsafe_estimate', 'max(pairwise, Jacobian)')}.", "",
                 "| quantity | old | new |", "|---|---|---|"]
        for scope in ("m=4", "m=8", "all"):
            for key in ("n_systems", "n_ratio_gt_1", "n_infeasible"):
                comp.append(f"| {scope}: {key} | {olds[scope][key]} | {new[scope][key]} |")
            for key in ("min", "median", "max"):
                comp.append(f"| {scope}: ratio {key} | {olds[scope]['ratio'][key]:.4g} | {new[scope]['ratio'][key]:.4g} |")
            for o, n in zip(olds[scope]["per_norm_A"], new[scope]["per_norm_A"]):
                comp.append(f"| {scope}: geometric-mean ratio at norm_A={o['norm_A']:g} | {o['geo_mean']:.4g} | {n['geo_mean']:.4g} |")
        for src, dst in (("general_systems_ratio", "general_systems_emp_ratio"),
                         ("general_systems_breakdown_m=4", "general_systems_emp_ratio_breakdown_n=4"),
                         ("general_systems_breakdown_m=8", "general_systems_emp_ratio_breakdown_n=8")):
            for ext in ("pdf", "png"):
                shutil.copy(os.path.join(args.lipschitz_new, "figures", f"{src}.{ext}"),
                            os.path.join(args.out, "figures", f"{dst}.{ext}"))
    if args.lipgen and os.path.exists(os.path.join(args.lipgen, "selection.json")):
        sel = json.load(open(os.path.join(args.lipgen, "selection.json")))
        comp += ["", "## Ratio vs generalization: ranges of the Lipschitz ratio (Table 8)", "",
                 "| m | old ranges | attainable (new) | new ranges |", "|---|---|---|---|"]
        for m, s in sel.items():
            comp.append(f"| {m} | {old['lip_gen_ranges'].get(m)} | [{s['attainable'][0]:.3g}, {s['attainable'][1]:.3g}] | "
                        + ", ".join(f"[{r['interval'][0]:.3g}, {r['interval'][1]:.3g}]" for r in s["ranges"]) + " |")
        nums = json.load(open(os.path.join(args.lipgen, "lip_gen_numbers.json")))
        comp += ["", "## Ratio vs generalization: gap differences (Figures 2, 5, 6; x 1e4, new only)", "",
                 "Per bin: geometric mean of the systems' Lipschitz ratios, and exp(mean log) of the safe-minus-unsafe "
                 "generalization gap over the bin's systems (per-system values in brackets).", "",
                 "| m | bin (norm A, norm B) | ratio | infinite sample | finite sample |", "|---|---|---|---|---|"]
        for m, points in nums.items():
            for pt, r in zip(points, sel[m]["ranges"]):
                cells = []
                for regime in ("value", "policy"):
                    d = [s[regime]["diff"] for s in pt["systems"]]
                    c = pt[regime]["center"]
                    center = f"{c:.4g}" if c else "n/a"
                    cells.append(f"{center} [" + ", ".join(f"{x:.4g}" for x in d) + "]")
                comp.append(f"| {m} | ({r['A_norm']:g}, {r['B_norm']:g}) | {pt['x']:.3g} | {cells[0]} | {cells[1]} |")
        for f in glob.glob(os.path.join(args.lipgen, "lip_gen_n=*.*")):
            shutil.copy(f, os.path.join(args.out, "figures", os.path.basename(f)))
    open(os.path.join(args.out, "comparison.md"), "w", encoding="utf-8").write("\n".join(comp) + "\n")

    problems, rows = check_settings(configs)
    metas = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.work, "data", "seed_*", "n*", "meta.json")))]
    settings = ["# Effective settings of the fixed LQ reruns", "",
                "## Solver (all experiments; core.solvers.PAPER_HINF_SEARCH, admissibility check on)", "",
                "```", json.dumps(PAPER_HINF_SEARCH), "```", "",
                "## Imitation data (generate_database.py)", "",
                "Seeds 14, 48, 99; m in {10, 15, 20}; 800 m^2 tasks; ||A||_2 = ||B||_2 = 0.5; "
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
                 "states per training task, x ~ N(0, I).", "",
                 "| regime | m | seed | teacher | batch | max epochs | epochs run | stop | hours |",
                 "|---|---|---|---|---|---|---|---|---|"] + rows
    settings += ["", "Settings check against Appendix L: " + ("all runs match." if not problems else "MISMATCHES:")]
    settings += [f"- {x}" for x in problems]
    open(os.path.join(args.out, "settings.md"), "w", encoding="utf-8").write("\n".join(settings) + "\n")

    audit = ["# Solver audit (Step 4)", "", "## Imitation databases", "",
             "| seed | m | max over 50 tasks of abs(J/gamma^2 - 1) | tasks above tol | gamma^2 above min(J(K_lqr), J(0)) | dropped |",
             "|---|---|---|---|---|---|"]
    audit += [f"| {x['seed']} | {x['n']} | {x['audit_max_rel_dev']:.2e} | {x['audit_n_above_tol']} | "
              f"{x['audit_n_gamma2_above_lqr_or_zero']} | {x['skipped']} |" for x in metas]
    if args.lipschitz_new:
        new = json.load(open(os.path.join(args.lipschitz_new, "results", "summary.json")))["all"]
        audit += ["", "## Lipschitz experiment", "",
                  f"- max over systems of the per-system max abs(J/gamma^2 - 1): {new['audit_max_rel_dev']:.2e}",
                  f"- systems with a task above tolerance: {new['n_systems_audit_above_tol']}",
                  f"- tasks with no feasible gamma (LQR fallback, excluded from L_safe): {new['n_infeasible']} "
                  f"in {new['n_systems_with_infeasible']} systems"]
    if args.lipgen and os.path.exists(os.path.join(args.lipgen, "selection.json")):
        sel = json.load(open(os.path.join(args.lipgen, "selection.json")))
        systems = [c for s in sel.values() for r in s["ranges"] for c in r["systems"]]
        audit += ["", "## Ratio-vs-generalization systems", "",
                  f"- systems: {len(systems)}",
                  f"- max over systems of max abs(J/gamma^2 - 1) over 50 audited tasks: "
                  f"{max(c['audit_max_rel_dev'] for c in systems):.2e}",
                  f"- tasks dropped (no feasible gamma): {sum(c['skipped'] for c in systems)}"]
    open(os.path.join(args.out, "audit.md"), "w", encoding="utf-8").write("\n".join(audit) + "\n")
    print(f"wrote {args.out}: tables.tex, comparison.md, settings.md, audit.md, figures/")
    if problems:
        print("SETTINGS MISMATCHES:\n" + "\n".join(problems))


if __name__ == "__main__":
    main()
