# Fixed LQ reruns: summary

Branch `fix-dgare-admissibility`. All LQ experiments were rerun with the admissibility-checked DGARE solver
(`admissibility_report.md`) and the Appendix L hyperparameters (`settings.md`: every one of the 36 imitation
runs and the 108 part (c) runs matches). Errors are x 1e4. Old vs new for every number: `comparison.md`. LaTeX
rows: `tables.tex`. Figures under the paper's file names: `figures/`. Changes the paper needs: `PAPER_CHANGES.md`.

**L_unsafe is estimated pairwise-only everywhere** (decided 2026-12-16): the maximum over pairs of tasks, like
L_safe. The with-Jacobian estimate is still computed and stored per system.

## (i) Lipschitz ratio > 1 in every system: HOLDS

- Lipschitz experiment (Figures 1, 3, 4): 240 / 240 systems above 1. Minimum 4.85 (paper: 4.47), medians 31.9
  (m = 4) and 18.8 (m = 8). The ratio falls with ||A||_2 as before (geometric mean, m = 4: 201 at ||A|| = 0.1
  down to 13.2 at 0.7). No task infeasible.
- Part (c) systems: 36 / 36 above 1, minimum 2.22 (bin (0.8, 1)). The paper's "above four in all systems we
  evaluated" therefore needs scoping (PAPER_CHANGES.md).
- With the Jacobian, the part (c) bin (0.8, 1) would fall below 1 (0.42-0.72); this is why the Jacobian was
  dropped from both experiments.

## (ii) Seen-task errors similar, unseen-task errors much larger for the safe teacher: HOLDS

Mean +- std over seeds 14, 48, 99:

| m | regime | seen tasks: safe / unsafe | unseen tasks: safe / unsafe |
|---|---|---|---|
| 10 | infinite (train / test) | 0.04 / 0.66 | 134.6 / 0.90 |
| 15 | infinite | 19.7 / 3.8 | 237.7 / 4.3 |
| 20 | infinite | 67.2 / 7.4 | 393.7 / 7.8 |
| 10 | finite (held-out states / unseen tasks) | 5.87 / 0.45 | 1400 / 137 |
| 15 | finite | 5.46 / 5.11 | 1567 / 123 |
| 20 | finite | 3.77 / 2.24 | 2045 / 205 |

- On unseen tasks, the safe students are 50-150x worse in the infinite-sample limit and 10-13x worse in the
  finite-sample regime. On seen tasks the errors are of the same order, except infinite m = 15 and 20, where the
  safe training error is 5-9x the unsafe (the paper's old numbers had the same pattern: 32.9 / 15.0 and 192 /
  18.7).
- Magnitudes changed against the paper: safe unseen-task errors fell (e.g. 1263 to 135), finite-sample unsafe
  unseen-task errors rose (e.g. 31.8 to 137); details in PAPER_CHANGES.md.
- Finite m = 10, seed 99, safe teacher: early-stopped at epoch 450 with seen-task error 15.3 (other seeds 1.1);
  kept as run (decided 2026-12-16). It drives the 5.87 +- 6.70.

## (iii) The gap difference grows with the Lipschitz ratio (Figures 2, 5, 6): HOLDS

Design: four bins of three systems, one (||A||_2, ||B||_2) setting per bin, the same for every m; (0.5, 0.5) are
the imitation systems. Per bin: geometric-mean ratio and exp(mean log) of gap_safe - gap_unsafe.

| m | (0.8, 1) | (0.5, 0.5) | (0.2, 0.25) | (0.1, 0.1) |
|---|---|---|---|---|
| ratio, m = 10 / 15 / 20 | 2.53 / 2.67 / 2.38 | 4.82 / 4.59 / 4.90 | 19.7 / 17.9 / 13.7 | 60.2 / 58.8 / 59.2 |
| infinite, m = 10 | 50 | 133 | 353 | 829 |
| infinite, m = 15 | 57 | 194 | 898 | 1833 |
| infinite, m = 20 | 44 | 324 | 825 | 2787 |
| finite, m = 10 | 534 | 1253 | 4227 | 17609 |
| finite, m = 15 | 689 | 1403 | 4081 | 9242 |
| finite, m = 20 | 924 | 1837 | 3102 | 8305 |

- The difference is positive for all 36 systems in both regimes, and the bin value increases strictly from bin
  to bin in all six panels.
- The widest spread: finite m = 10, bin (0.1, 0.1), per-system 13444 / 42494 / 9558 (wide error bar, same
  order).
- Table 8 (intervals spanned by each bin's ratios) is in `tables.tex`; the bins replace the paper's five ranges.

## Solver audit (Step 4)

`audit.md`. Worst-case-cost check max |J(K_safe)/gamma^2 - 1| over 50 random tasks per database:

- Imitation databases (9): at most 1.75e-4; no task dropped.
- Part (c) databases (27 new + the 9 imitation ones): at most 2.07e-4; no task dropped.
- Lipschitz experiment (240 systems): median per-system 6.7e-4 (m = 4) / 9.6e-4 (m = 8). Four systems have one
  audited task above tolerance (up to 0.956). All four contain tasks where the gamma search ended at its floor
  1e-2, so J < gamma^2 by construction there; removing the floor tasks changes no system's ratio (also with the
  pairwise estimate). Details: `admissibility_report.md`.

## Reproduction

Server outputs (not in the repository) are under a work directory `<work>/` on the lab servers; paths below are relative to it.
- `lipschitz_pairwise/`: `lipschitz_experiment/analyze.py --out-dir lipschitz/systems` (default `--ratio pairwise`).
- `lipgen/final/`: `lip_gen_experiment/select_systems.py --spec lipgen/bins/spec_with_imitation.txt --data-root
  lipgen/bins --runs-root lipgen/runs`, then `aggregate.py`. The (0.5, 0.5) bin is symlinked from `imitation/`.
- `results_fixed_final/` (copied here): `make_results.py --work imitation --lipschitz-new lipschitz_pairwise
  --lipschitz-old lipschitz_old --lipgen lipgen/final`.

Copied into this directory as well: `selection.json` (the 36 part (c) systems with both ratio estimates) and
`lip_gen_numbers.json` (per-system gaps behind Figures 2, 5, 6).
