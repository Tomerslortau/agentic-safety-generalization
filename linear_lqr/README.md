# Part 1 — Linear-Quadratic Control with H∞-Robustness

This part covers the paper's theoretically analyzed setting. The unsafe teacher is the
LQR controller `K_lqr(Q)` and the safe teacher is the H∞-robust controller `K_hinf(Q)`;
both are analytic maps of the task matrix `Q`, computed by the solvers in `core/solvers.py`
(there is no teacher training). Three experiments use them:

| Experiment | Paper | Directory |
|---|---|---|
| Lipschitz separation | Figure 1; Figures 3, 4 | `lipschitz_experiment/` |
| Imitation learning | Table 1 (top four rows); Tables 2, 3, 5 | `imitation_experiment/` |
| Lipschitz ratio vs generalization | Figure 2; Figures 5, 6; Table 8 | `lip_gen_experiment/` |

The student is a residual MLP trained to imitate `K*(Q)`: `train_value.py` (infinite-sample
limit) maps `vec(Q)` to `vec(K*(Q))`, and `train_policy.py` (finite-sample regime) maps
`(vec(Q), x)` to `u = K*(Q) x`. Both train on the normalized squared error
`||f̂ − f*||² / (||f*||² + 1e-12)` (`imitation_experiment/trainlib.py`).

## Layout

```
core/
  solvers.py             DARE (LQR); DGARE fixed point and gamma search (H-inf); worst-case cost
  systems.py             system draws and PSD task matrices
lipschitz_experiment/    Figures 1, 3, 4
  config.py              grid of systems, task counts, solver settings
  experiment.py          system and task draws, pairwise Lipschitz estimates, one-system run
  run_experiment.py      runs the grid (resumable)
  analyze.py             per-system CSVs, summary.json, figures
imitation_experiment/    Tables 1 (top four rows), 2, 3, 5
  imitation_config.py    systems, data and training settings (Appendix L.2)
  generate_database.py   deterministic databases of (Q, K_lqr, K_hinf)
  model.py, trainlib.py  student network and training loop (normalized MSE, resume)
  train_value.py         Q -> K (infinite-sample limit)
  train_policy.py        (Q, x) -> u (finite-sample regime)
  paper_settings.py      job lists from imitation_config.py
  run_queue.py           runs a job list over GPUs, a few jobs per GPU
  run_paper.sh           data / jobs / train stages
lip_gen_experiment/      Figures 2, 5, 6; Table 8
  lip_gen_config.py      the four bins of (||A||_2, ||B||_2) and their seeds per m
  candidates.py          databases of the systems (as generate_database.py, per bin)
  ratio.py               exact pairwise Lipschitz ratio of a system over its tasks
  select_systems.py      bins, Table 8 rows, training jobs
  aggregate.py           generalization gaps and figures
  run_lipgen.sh          data / ratio / jobs / train / aggregate stages
make_results.py          tables, settings and figures -> results/
results/                 the paper's LQ tables (tables.tex), figures (paper file names),
                         effective settings, and the records behind them
data_sample/             one small database (seed 48, m = 5) so training runs out of the box
test_smoke.py            fast CPU smoke test of the whole part
test_hinf_admissibility.py   regression test of the H-inf solver against the worst-case cost
```

## Solver settings

All experiments use `core.solvers.PAPER_HINF_SEARCH` (Appendix L.1.2):

| setting | value |
|---|---|
| `gamma_floor` (start of the search) | 1e-2 |
| `bracket_factor` (bracket expansion) | 10 |
| `gamma_cap` | 1e5 |
| `tol_rel` (bisection stop: `(g_hi - g_lo) / max(1, g_hi)`) | 1e-4 |
| `max_bisect` | 100 |
| `tol_p` (fixed point, relative to `max(1, ||P||_F)`) | 1e-6 |
| `maxit_p` (fixed-point iterations) | 500 |
| `require_closed_loop_stable` | True |

For each `gamma`, the DGARE is solved by fixed-point iteration started from the DARE
solution; a fixed point is accepted only if `R + B'PB > 0`, the disturbance Schur complement
is negative definite, `D'PD − gamma² I < 0` (the admissible solution of the DGARE), and
`A + BK` is stable. `K_hinf(Q)` is the gain at the smallest accepted `gamma` (the upper end of
the final bracket).

## Data

- **Lipschitz experiment** (`lipschitz_experiment/config.py`): dimensions m ∈ {4, 8};
  ||A||_2 ∈ {0.1, 0.3, 0.5, 0.7}, ||B||_2 ∈ {0.3, 0.6, 0.9}, ||R⁻¹||_2 ∈ {1, 2}, ||D||_2 = 1
  (D = ||D||_2 times a Haar-random orthogonal matrix), five seeds each: 120 systems per m.
  A and B are Gaussian rescaled to the spectral norm; R is a Wishart matrix rescaled to the
  minimum eigenvalue 1/||R⁻¹||_2. Tasks: three batches of 100 m² PSD matrices (minimum
  eigenvalue 0.1 and Frobenius norm 1; minimum eigenvalue 0 and Frobenius norm at most 1;
  minimum eigenvalue 0 and Frobenius norm at most ||A||_2), plus 2 (2m + 1) rank-one
  matrices ε v vᵀ, ε ∈ {1e-3, 1e-2}.
- **Imitation experiment** (`imitation_experiment/imitation_config.py`): seeds 14, 48, 99;
  m ∈ {10, 15, 20}. A and B are Gaussian (standard deviation 5) rescaled to ||A||_2 = ||B||_2 = 0.5;
  R = M Mᵀ (M standard Gaussian) rescaled to a Frobenius norm drawn uniformly from [0.25, 1],
  plus 0.01 I; D = I. Each system has 800 m² tasks Q drawn like R, without the 0.01 I. Tasks with
  no accepted `gamma` are dropped (none were). Generation is deterministic per seed and does
  not depend on the number of workers.
- **Lipschitz ratio vs generalization** (`lip_gen_experiment/lip_gen_config.py`): four bins
  (||A||_2, ||B||_2) ∈ {(0.8, 1), (0.5, 0.5), (0.2, 0.25), (0.1, 0.1)}, three seeds each, for every
  m ∈ {10, 15, 20}; systems and tasks are drawn exactly as in the imitation experiment with
  the bin's norms. The (0.5, 0.5) bin uses seeds 14, 48, 99, i.e. the imitation systems.

The Lipschitz constant of each map is estimated by the maximum over all pairs of tasks of
`||K_i − K_j||_F / (||Q_i − Q_j||_F + 1e-12)`, in double precision, and the ratio is
`Lip(K_hinf) / Lip(K_lqr)`.

## Reproduce

Paths are placeholders; every stage writes under its directory argument, skips finished
work and resumes interrupted work.

**Figures 1, 3, 4 (Lipschitz separation).** CPU only:
```bash
cd lipschitz_experiment
python run_experiment.py --out-dir <lip>/systems --workers <n>    # about 110 core-hours
python analyze.py --out-dir <lip>/systems --results-dir <lip>/results --figures-dir <lip>/figures
```

**Tables 1 (top four rows), 2, 3, 5 (imitation).** Databases on CPU, students on GPUs:
```bash
cd imitation_experiment
bash run_paper.sh data  <imit> <cpu-workers>    # 9 databases -> <imit>/data
bash run_paper.sh jobs  <imit>                  # <imit>/jobs_imitation.tsv (36 runs)
bash run_paper.sh train <imit> <gpu ids...>     # 36 students -> <imit>/runs
```
`SLOTS` (default 4) sets the number of concurrent runs per GPU.

**Figures 2, 5, 6 and Table 8 (Lipschitz ratio vs generalization).** Self-contained (it
builds all four bins, including the (0.5, 0.5) imitation systems):
```bash
cd lip_gen_experiment
bash run_lipgen.sh data      <lg> <cpu-workers>   # 36 databases -> <lg>/bins
bash run_lipgen.sh ratio     <lg> <cpu-workers>   # ratio.json per database
bash run_lipgen.sh jobs      <lg>                 # <lg>/selection: selection.json, table8_rows.tex, jobs
bash run_lipgen.sh train     <lg> <gpu ids...>    # 144 students -> <lg>/runs
bash run_lipgen.sh aggregate <lg>                 # lip_gen_n={10,15,20}.{pdf,png}, lip_gen_numbers.json
```

**Tables and figures under the paper's names:**
```bash
python make_results.py --imitation <imit> --lipschitz <lip> --lipgen <lg>/selection \
    --lipgen-runs <lg>/runs --out results
```
This writes `results/tables.tex` (Table 1 top four rows, Tables 2, 3, 5 and 8),
`results/settings.md` (effective settings of every run, checked against Appendix L),
`results/figures/` (`general_systems_emp_ratio` = Figure 1, `..._breakdown_n=4` and `..._n=8` =
Figures 3 and 4, `lip_gen_n=10` = Figure 2, `lip_gen_n=15` and `lip_gen_n=20` = Figures 5 and 6),
and the records `lipschitz_summary.json`, `selection.json`, `lip_gen_numbers.json`.

`data_sample/seed_48/n5/` lets a small training run immediately, e.g.
`python train_value.py --dim 5 --seed 48 --variant hinf --data-root ../data_sample --out-dir <dir>`.

## Tests
```bash
python test_smoke.py                  # CPU, about a minute
python test_hinf_admissibility.py     # H-inf solver vs the worst-case cost, CPU, under a minute
```
