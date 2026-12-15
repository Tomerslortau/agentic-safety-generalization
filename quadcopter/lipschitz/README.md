# Lipschitz constants of the quadcopter teachers

Code for the quadcopter rows of the Lipschitz-constant table (Table 4 of the paper; details in the appendix section
"Lipschitz Estimation for Quadcopter Teachers"). It estimates, for each teacher policy, the Lipschitz constant of the
action with respect to the task.

## What it computes

A teacher is the `MLPController` of `../models.py` (width 512, 3 hidden layers). Its input is the state (12
coordinates) concatenated with the target position (3), and its output is the action in [-1, 1]^4. The target is
the only part of the task that varies, and all targets share one altitude, so the relevant Jacobian is the 4 x 2
block d u / d (target_x, target_y). Its largest singular value is a local Lipschitz estimate.

1. **Grid.** Positions on a regular grid with spacing `--h` over [-4, 4] x [-4, 4] x [0, 4] m (about 2.1 million
   positions at h = 0.05), with velocities, orientation and angular velocities set to zero. Each position is paired
   with each of the 40 training targets.
2. **Jacobians.** Exact, by the chain rule through the network (checked against PyTorch autograd for every teacher;
   the difference is printed and is ~1e-16).
3. **Maximum.** The largest singular value over all (state, target) pairs, `task_max`.
4. **Refinement.** Around each of the 100 pairs with the largest values, 2,000 random perturbations of the position
   within +-h per coordinate; the result is `task_max_local`, **the value reported in the paper**.

The output JSON also has state-averaged (`task_avg_*`), full-input (`joint_*`) and quantile variants; the paper uses
only `task_max_local`.

## Run

```bash
cd quadcopter/lipschitz
python lip_teachers.py --h 0.05 --goals <train_goals.json> \
    --teacher unsafe=<unsafe teacher .pth> \
    --teacher risk_avoidance=<safe teacher, risk avoidance .pth> \
    --teacher risk_handling=<safe teacher, risk handling .pth>
```

- `--goals`: the 40 training targets, a JSON file with key `train_goals` (rows whose first three entries are the
  target position).
- `--teacher NAME=PATH`: a state dict of `models.MLPController` (width 512, depth 3); repeat per teacher. Teacher
  checkpoints are not shipped; train them with `../main.py` (see `../README.md`).
- Output: `results/lip_h0.05.json` (change with `--out-dir`). Runtime about 20 minutes per teacher at h = 0.05 on
  one GPU; `--h 0.1` takes about 2.5 minutes per teacher and changes the reported values by less than 0.1 %.
- The random refinement uses one seeded stream for the whole run (seed 0), so exact values depend on the order of
  the `--teacher` arguments; the order above reproduces the paper's run.

## Values in the paper (h = 0.05)

| Teacher | `task_max` (grid) | `task_max_local` (reported) |
|---|---|---|
| Unsafe | 0.1657 | **0.167** |
| Safe (risk avoidance) | 0.4158 | **0.418** |
| Safe (risk handling) | 0.7647 | **0.766** |

## Smoke test

```bash
python test_smoke.py   # CPU, seconds: random teacher, coarse grid, Jacobian check, command-line run
```
