# Part 1 — Linear-Quadratic Control + Lipschitz (united)

This part covers the paper's **theoretically analyzed setting**: linear-quadratic
control with H∞-robustness. It produces the paper's **main figure** (the empirical
Lipschitz-ratio plot) and the **linear rows of the main table** (cross-task imitation
errors). The two experiments share one numerics core because they study the *same*
maps `K_lqr(Q)` and `K_hinf(Q)` — one measures the maps' Lipschitz separation, the
other the downstream generalization consequence of that separation.

## Teacher vs. student

The "teacher" here is the **analytic optimal controller** `K*(Q)` — there is no teacher
*training*, the teacher *is* the solver (`core/solvers.py`):

| Teacher | Map | Solver |
|---|---|---|
| **Unsafe** | `K_lqr(Q)` | discrete-time LQR via the DARE |
| **Safe**   | `K_hinf(Q)` | discrete-time H∞ via the DGARE (min feasible attenuation `γ`) |

The **student** is a `ResidualMLP` trained to imitate `K*(Q)`:
- `train_value.py` (infinite-sample): input `vec(Q)`, target `vec(K*(Q))`.
- `train_policy.py` (finite-sample): input `(vec(Q), x)`, target `π*(Q,x) = K*(Q) x` (sign in K).

Both train on the normalized squared error `||f̂ − f*||² / (||f*||² + 1e-12)` (`trainlib.py`).

The paper's claim: the safe map is harder to learn, so the student generalizes across
tasks (unseen `Q`) worse when imitating the safe teacher.

## Layout

```
core/            shared numerics (imported by both sub-experiments)
  solvers.py     solve_lqr (DARE) + solve_dgare / find_hinf_gain (DGARE γ-search),
                 the paper's search constants, worst_case_cost (robust objective J_Q(K))
  systems.py     system draws + PSD task-matrix (Q) sampling
lipschitz_experiment/   -> the paper's MAIN FIGURE
  config.py          experiment grid and solver settings
  experiment.py      random systems, Lipschitz estimators, one-system run
  run_experiment.py  runs the grid (resumable)
  analyze.py         merges results, runs the checks, makes the figures
imitation_experiment/   -> the paper's LINEAR TABLE rows
  generate_database.py   deterministic data generation (parallel, with a solver audit)
  model.py               ResidualMLP student
  trainlib.py            shared training loop (normalized MSE, checkpoints, resume)
  train_value.py         Q -> K (infinite-sample)
  train_policy.py        (Q,x) -> u (finite-sample)
  paper_settings.py      the paper's training settings; writes job lists
  run_queue.py           runs a job list over GPUs, a few jobs per GPU
  run_paper.sh           all databases and runs of the tables
lip_gen_experiment/     -> Lipschitz ratio vs generalization (Figures 2, 5, 6; Table 8)
  candidates.py          candidate systems (varying ||A||, ||B||)
  ratio.py               exact Lipschitz ratio of a system over its tasks
  select_systems.py      ranges of the ratio, systems per range, training jobs
  aggregate.py           generalization gaps and figures
make_results.py  tables, figures and old-vs-new comparison -> results_fixed/
data_sample/     one tiny n=5 leaf so training/plotting run out of the box
test_smoke.py    fast CPU smoke test of the whole part
test_hinf_admissibility.py   H-inf solver vs the worst-case cost (CPU, < 1 min)
```

## Reproduce

**Main figure (Lipschitz ratio).** CPU-only, NumPy/SciPy. Dimensions 4 and 8, generic random systems:
```bash
cd lipschitz_experiment
python run_experiment.py --out-dir <dir> --workers <n>   # resumable, about 34 core-hours
python analyze.py --out-dir <dir>                        # -> results/ (CSVs, checks) and figures/
```

**Linear table rows (imitation).** GPU recommended. Data generation is deterministic:
```bash
cd imitation_experiment
bash run_paper.sh data  <dir> <cpu-workers>    # databases, dimensions 10, 15, 20
bash run_paper.sh train <dir> <gpu ids...>     # all 36 students, paper settings
```
The committed `data_sample/seed_48/n5/` lets you run a small `--dim 5` training
immediately, e.g. `python train_value.py --dim 5 --seed 48 --variant hinf --data-root ../data_sample --out-dir <dir>`.

**Lipschitz ratio vs generalization.** See the root README, section 1.3.

## Smoke test
```bash
python test_smoke.py     # CPU, seconds
```

## Notes on the merge

- The two original code trees duplicated the LQR/H∞ solvers; `core/solvers.py` is the
  single implementation. Two historical behaviours are preserved as flags:
  `on_infeasible` ("raise" drops infeasible tasks in data-gen; "fallback_lqr" is used
  by the Lipschitz experiment) and `require_closed_loop_stable` (both
  experiments reject non-stabilizing DGARE fixed points). Fixed points with
  D'PD − γ²I not negative definite are rejected (`require_admissible`); all
  experiments use the paper's search constants.
- The original Lipschitz code selected its config by swapping `sys.modules` at
  runtime; here the config is an explicit object (`config.Config`).
