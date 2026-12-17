# Effective settings of the fixed LQ reruns

## Solver (all experiments; core.solvers.PAPER_HINF_SEARCH, admissibility check on)

```
{"gamma_floor": 0.01, "gamma_cap": 100000.0, "bracket_factor": 10.0, "tol_rel": 0.0001, "max_bisect": 100, "tol_p": 1e-06, "maxit_p": 500, "require_closed_loop_stable": true}
```

## Imitation data (generate_database.py)

Seeds 14, 48, 99; m in {10, 15, 20}; 800 m^2 tasks; ||A||_2 = ||B||_2 = 0.5; R = M M^T rescaled to a Frobenius norm uniform in [0.25, 1], plus 0.01 I; D = I; Q drawn like R (without 0.01 I).

| seed | m | tasks kept / drawn | dropped (no feasible gamma) |
|---|---|---|---|
| 14 | 10 | 80000 / 80000 | 0 |
| 14 | 15 | 180000 / 180000 | 0 |
| 14 | 20 | 320000 / 320000 | 0 |
| 48 | 10 | 80000 / 80000 | 0 |
| 48 | 15 | 180000 / 180000 | 0 |
| 48 | 20 | 320000 / 320000 | 0 |
| 99 | 10 | 80000 / 80000 | 0 |
| 99 | 15 | 180000 / 180000 | 0 |
| 99 | 20 | 320000 / 320000 | 0 |

## Training runs (from each run's result.json)

Common: hidden 2048, 3 layers, GELU, LayerNorm; Adam lr 1e-5, no weight decay; ReduceLROnPlateau x0.1 / 30 epochs on the epoch training loss, stop below min lr 1e-9; checks every 25 epochs, stop after 5 checks without a 1% relative improvement (infinite: training loss; finite: held-out states of training tasks); 80/20 task split; loss and metric: normalized squared error, eps 1e-12; finite: 10 m^2 tasks, 4 m^2 training states per training task and per unseen task, m held-out states per training task, x ~ N(0, I).

| regime | m | seed | teacher | batch | max epochs | epochs run | stop | hours |
|---|---|---|---|---|---|---|---|---|
| policy | 10 | 14 | hinf | 256 | 2000 | 2000 | max_epochs | 4.73 |
| policy | 10 | 14 | lqr | 256 | 2000 | 2000 | max_epochs | 4.78 |
| policy | 10 | 48 | hinf | 256 | 2000 | 2000 | max_epochs | 5.21 |
| policy | 10 | 48 | lqr | 256 | 2000 | 2000 | max_epochs | 5.29 |
| policy | 10 | 99 | hinf | 256 | 2000 | 450 | intask plateaued | 1.16 |
| policy | 10 | 99 | lqr | 256 | 2000 | 2000 | max_epochs | 5.66 |
| policy | 15 | 14 | hinf | 1024 | 500 | 450 | intask plateaued | 3.11 |
| policy | 15 | 14 | lqr | 1024 | 500 | 500 | max_epochs | 3.01 |
| policy | 15 | 48 | hinf | 1024 | 500 | 500 | max_epochs | 2.87 |
| policy | 15 | 48 | lqr | 1024 | 500 | 500 | max_epochs | 3.10 |
| policy | 15 | 99 | hinf | 1024 | 500 | 500 | max_epochs | 2.69 |
| policy | 15 | 99 | lqr | 1024 | 500 | 500 | intask plateaued | 1.80 |
| policy | 20 | 14 | hinf | 1024 | 500 | 500 | max_epochs | 10.41 |
| policy | 20 | 14 | lqr | 1024 | 500 | 500 | max_epochs | 10.26 |
| policy | 20 | 48 | hinf | 1024 | 500 | 500 | max_epochs | 10.31 |
| policy | 20 | 48 | lqr | 1024 | 500 | 500 | max_epochs | 11.21 |
| policy | 20 | 99 | hinf | 1024 | 500 | 500 | max_epochs | 10.72 |
| policy | 20 | 99 | lqr | 1024 | 500 | 500 | max_epochs | 9.90 |
| value | 10 | 14 | hinf | 256 | 10000 | 10000 | max_epochs | 5.74 |
| value | 10 | 14 | lqr | 256 | 10000 | 2900 | train plateaued | 1.48 |
| value | 10 | 48 | hinf | 256 | 10000 | 10000 | max_epochs | 5.58 |
| value | 10 | 48 | lqr | 256 | 10000 | 2550 | train plateaued | 1.25 |
| value | 10 | 99 | hinf | 256 | 10000 | 10000 | max_epochs | 5.49 |
| value | 10 | 99 | lqr | 256 | 10000 | 3275 | train plateaued | 1.52 |
| value | 15 | 14 | hinf | 1024 | 6000 | 3800 | train plateaued | 2.56 |
| value | 15 | 14 | lqr | 1024 | 6000 | 1600 | train plateaued | 1.38 |
| value | 15 | 48 | hinf | 1024 | 6000 | 5125 | train plateaued | 4.11 |
| value | 15 | 48 | lqr | 1024 | 6000 | 2950 | train plateaued | 2.56 |
| value | 15 | 99 | hinf | 1024 | 6000 | 2675 | train plateaued | 1.67 |
| value | 15 | 99 | lqr | 1024 | 6000 | 3275 | train plateaued | 2.16 |
| value | 20 | 14 | hinf | 1024 | 4000 | 3575 | train plateaued | 5.17 |
| value | 20 | 14 | lqr | 1024 | 4000 | 1600 | train plateaued | 1.82 |
| value | 20 | 48 | hinf | 1024 | 4000 | 3725 | train plateaued | 4.23 |
| value | 20 | 48 | lqr | 1024 | 4000 | 3025 | train plateaued | 3.76 |
| value | 20 | 99 | hinf | 1024 | 4000 | 4000 | max_epochs | 5.05 |
| value | 20 | 99 | lqr | 1024 | 4000 | 3050 | train plateaued | 3.52 |

Settings check against Appendix L: all runs match.
