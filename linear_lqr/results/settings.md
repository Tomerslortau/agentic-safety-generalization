# Effective settings of the LQ experiments

## Solver (all experiments; core.solvers.PAPER_HINF_SEARCH)

```
{"gamma_floor": 0.01, "gamma_cap": 100000.0, "bracket_factor": 10.0, "tol_rel": 0.0001, "max_bisect": 100, "tol_p": 1e-06, "maxit_p": 500, "require_closed_loop_stable": true, "require_admissible": true}
```

## Imitation data (generate_database.py)

Seeds 14, 48, 99; m in {10, 15, 20}; 800 m^2 tasks; ||A||_2 = 0.5, ||B||_2 = 0.5; R = M M^T rescaled to a Frobenius norm uniform in [0.25, 1], plus 0.01 I; D = I; Q drawn like R (without 0.01 I).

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

Common: hidden 2048, 3 layers, GELU, LayerNorm; Adam lr 1e-5, no weight decay; ReduceLROnPlateau x0.1 / 30 epochs on the epoch training loss, stop below min lr 1e-9; checks every 25 epochs, stop after 5 checks without a 1% relative improvement (infinite: training loss; finite: held-out states of training tasks); 80/20 task split; loss and metric: normalized squared error, eps 1e-12; finite: 10 m^2 tasks, 4 m^2 training states per training task and per unseen task, m held-out states per training task, x ~ N(0, I). The ratio-vs-generalization runs (bins A<a>_B<b>) use the same settings for their m.

| experiment | regime | m | seed | teacher | batch | max epochs | epochs run | stop | hours |
|---|---|---|---|---|---|---|---|---|---|
| imitation | policy | 10 | 14 | hinf | 256 | 2000 | 2000 | max_epochs | 4.73 |
| imitation | policy | 10 | 14 | lqr | 256 | 2000 | 2000 | max_epochs | 4.78 |
| imitation | policy | 10 | 48 | hinf | 256 | 2000 | 2000 | max_epochs | 5.21 |
| imitation | policy | 10 | 48 | lqr | 256 | 2000 | 2000 | max_epochs | 5.29 |
| imitation | policy | 10 | 99 | hinf | 256 | 2000 | 450 | intask plateaued | 1.16 |
| imitation | policy | 10 | 99 | lqr | 256 | 2000 | 2000 | max_epochs | 5.66 |
| imitation | policy | 15 | 14 | hinf | 1024 | 500 | 450 | intask plateaued | 3.11 |
| imitation | policy | 15 | 14 | lqr | 1024 | 500 | 500 | max_epochs | 3.01 |
| imitation | policy | 15 | 48 | hinf | 1024 | 500 | 500 | max_epochs | 2.87 |
| imitation | policy | 15 | 48 | lqr | 1024 | 500 | 500 | max_epochs | 3.10 |
| imitation | policy | 15 | 99 | hinf | 1024 | 500 | 500 | max_epochs | 2.69 |
| imitation | policy | 15 | 99 | lqr | 1024 | 500 | 500 | intask plateaued | 1.80 |
| imitation | policy | 20 | 14 | hinf | 1024 | 500 | 500 | max_epochs | 10.41 |
| imitation | policy | 20 | 14 | lqr | 1024 | 500 | 500 | max_epochs | 10.26 |
| imitation | policy | 20 | 48 | hinf | 1024 | 500 | 500 | max_epochs | 10.31 |
| imitation | policy | 20 | 48 | lqr | 1024 | 500 | 500 | max_epochs | 11.21 |
| imitation | policy | 20 | 99 | hinf | 1024 | 500 | 500 | max_epochs | 10.72 |
| imitation | policy | 20 | 99 | lqr | 1024 | 500 | 500 | max_epochs | 9.90 |
| imitation | value | 10 | 14 | hinf | 256 | 10000 | 10000 | max_epochs | 5.74 |
| imitation | value | 10 | 14 | lqr | 256 | 10000 | 2900 | train plateaued | 1.48 |
| imitation | value | 10 | 48 | hinf | 256 | 10000 | 10000 | max_epochs | 5.58 |
| imitation | value | 10 | 48 | lqr | 256 | 10000 | 2550 | train plateaued | 1.25 |
| imitation | value | 10 | 99 | hinf | 256 | 10000 | 10000 | max_epochs | 5.49 |
| imitation | value | 10 | 99 | lqr | 256 | 10000 | 3275 | train plateaued | 1.52 |
| imitation | value | 15 | 14 | hinf | 1024 | 6000 | 3800 | train plateaued | 2.56 |
| imitation | value | 15 | 14 | lqr | 1024 | 6000 | 1600 | train plateaued | 1.38 |
| imitation | value | 15 | 48 | hinf | 1024 | 6000 | 5125 | train plateaued | 4.11 |
| imitation | value | 15 | 48 | lqr | 1024 | 6000 | 2950 | train plateaued | 2.56 |
| imitation | value | 15 | 99 | hinf | 1024 | 6000 | 2675 | train plateaued | 1.67 |
| imitation | value | 15 | 99 | lqr | 1024 | 6000 | 3275 | train plateaued | 2.16 |
| imitation | value | 20 | 14 | hinf | 1024 | 4000 | 3575 | train plateaued | 5.17 |
| imitation | value | 20 | 14 | lqr | 1024 | 4000 | 1600 | train plateaued | 1.82 |
| imitation | value | 20 | 48 | hinf | 1024 | 4000 | 3725 | train plateaued | 4.23 |
| imitation | value | 20 | 48 | lqr | 1024 | 4000 | 3025 | train plateaued | 3.76 |
| imitation | value | 20 | 99 | hinf | 1024 | 4000 | 4000 | max_epochs | 5.05 |
| imitation | value | 20 | 99 | lqr | 1024 | 4000 | 3050 | train plateaued | 3.52 |
| A0.1_B0.1 | policy | 10 | 3006 | hinf | 256 | 2000 | 1900 | intask plateaued | 4.10 |
| A0.1_B0.1 | policy | 10 | 3006 | lqr | 256 | 2000 | 2000 | max_epochs | 4.17 |
| A0.1_B0.1 | policy | 10 | 3007 | hinf | 256 | 2000 | 2000 | max_epochs | 4.38 |
| A0.1_B0.1 | policy | 10 | 3007 | lqr | 256 | 2000 | 275 | intask plateaued | 0.60 |
| A0.1_B0.1 | policy | 10 | 3008 | hinf | 256 | 2000 | 700 | intask plateaued | 1.50 |
| A0.1_B0.1 | policy | 10 | 3008 | lqr | 256 | 2000 | 2000 | max_epochs | 4.47 |
| A0.1_B0.1 | policy | 15 | 3015 | hinf | 1024 | 500 | 500 | max_epochs | 3.02 |
| A0.1_B0.1 | policy | 15 | 3015 | lqr | 1024 | 500 | 500 | max_epochs | 3.14 |
| A0.1_B0.1 | policy | 15 | 3016 | hinf | 1024 | 500 | 500 | max_epochs | 3.11 |
| A0.1_B0.1 | policy | 15 | 3016 | lqr | 1024 | 500 | 500 | max_epochs | 2.61 |
| A0.1_B0.1 | policy | 15 | 3017 | hinf | 1024 | 500 | 500 | max_epochs | 3.07 |
| A0.1_B0.1 | policy | 15 | 3017 | lqr | 1024 | 500 | 500 | max_epochs | 2.85 |
| A0.1_B0.1 | policy | 20 | 3024 | hinf | 1024 | 500 | 500 | max_epochs | 10.85 |
| A0.1_B0.1 | policy | 20 | 3024 | lqr | 1024 | 500 | 375 | intask plateaued | 8.17 |
| A0.1_B0.1 | policy | 20 | 3025 | hinf | 1024 | 500 | 500 | max_epochs | 10.80 |
| A0.1_B0.1 | policy | 20 | 3025 | lqr | 1024 | 500 | 425 | intask plateaued | 9.50 |
| A0.1_B0.1 | policy | 20 | 3026 | hinf | 1024 | 500 | 500 | max_epochs | 7.79 |
| A0.1_B0.1 | policy | 20 | 3026 | lqr | 1024 | 500 | 300 | intask plateaued | 2.54 |
| A0.1_B0.1 | value | 10 | 3006 | hinf | 256 | 10000 | 10000 | max_epochs | 5.30 |
| A0.1_B0.1 | value | 10 | 3006 | lqr | 256 | 10000 | 975 | train plateaued | 0.50 |
| A0.1_B0.1 | value | 10 | 3007 | hinf | 256 | 10000 | 10000 | max_epochs | 5.21 |
| A0.1_B0.1 | value | 10 | 3007 | lqr | 256 | 10000 | 3525 | train plateaued | 1.78 |
| A0.1_B0.1 | value | 10 | 3008 | hinf | 256 | 10000 | 10000 | max_epochs | 5.13 |
| A0.1_B0.1 | value | 10 | 3008 | lqr | 256 | 10000 | 1075 | train plateaued | 0.50 |
| A0.1_B0.1 | value | 15 | 3015 | hinf | 1024 | 6000 | 6000 | max_epochs | 4.15 |
| A0.1_B0.1 | value | 15 | 3015 | lqr | 1024 | 6000 | 2375 | train plateaued | 1.79 |
| A0.1_B0.1 | value | 15 | 3016 | hinf | 1024 | 6000 | 6000 | max_epochs | 3.85 |
| A0.1_B0.1 | value | 15 | 3016 | lqr | 1024 | 6000 | 2125 | train plateaued | 1.42 |
| A0.1_B0.1 | value | 15 | 3017 | hinf | 1024 | 6000 | 6000 | max_epochs | 3.79 |
| A0.1_B0.1 | value | 15 | 3017 | lqr | 1024 | 6000 | 2275 | train plateaued | 1.55 |
| A0.1_B0.1 | value | 20 | 3024 | hinf | 1024 | 4000 | 4000 | max_epochs | 2.43 |
| A0.1_B0.1 | value | 20 | 3024 | lqr | 1024 | 4000 | 1175 | train plateaued | 0.51 |
| A0.1_B0.1 | value | 20 | 3025 | hinf | 1024 | 4000 | 4000 | max_epochs | 5.13 |
| A0.1_B0.1 | value | 20 | 3025 | lqr | 1024 | 4000 | 1475 | train plateaued | 1.22 |
| A0.1_B0.1 | value | 20 | 3026 | hinf | 1024 | 4000 | 4000 | max_epochs | 4.57 |
| A0.1_B0.1 | value | 20 | 3026 | lqr | 1024 | 4000 | 1200 | train plateaued | 0.86 |
| A0.2_B0.25 | policy | 10 | 3003 | hinf | 256 | 2000 | 2000 | max_epochs | 4.45 |
| A0.2_B0.25 | policy | 10 | 3003 | lqr | 256 | 2000 | 2000 | max_epochs | 4.31 |
| A0.2_B0.25 | policy | 10 | 3004 | hinf | 256 | 2000 | 2000 | max_epochs | 4.48 |
| A0.2_B0.25 | policy | 10 | 3004 | lqr | 256 | 2000 | 2000 | max_epochs | 4.42 |
| A0.2_B0.25 | policy | 10 | 3005 | hinf | 256 | 2000 | 2000 | max_epochs | 4.48 |
| A0.2_B0.25 | policy | 10 | 3005 | lqr | 256 | 2000 | 2000 | max_epochs | 4.45 |
| A0.2_B0.25 | policy | 15 | 3012 | hinf | 1024 | 500 | 500 | max_epochs | 3.57 |
| A0.2_B0.25 | policy | 15 | 3012 | lqr | 1024 | 500 | 500 | max_epochs | 3.54 |
| A0.2_B0.25 | policy | 15 | 3013 | hinf | 1024 | 500 | 500 | max_epochs | 3.46 |
| A0.2_B0.25 | policy | 15 | 3013 | lqr | 1024 | 500 | 500 | max_epochs | 3.52 |
| A0.2_B0.25 | policy | 15 | 3014 | hinf | 1024 | 500 | 500 | max_epochs | 3.38 |
| A0.2_B0.25 | policy | 15 | 3014 | lqr | 1024 | 500 | 500 | max_epochs | 3.09 |
| A0.2_B0.25 | policy | 20 | 3021 | hinf | 1024 | 500 | 500 | max_epochs | 10.85 |
| A0.2_B0.25 | policy | 20 | 3021 | lqr | 1024 | 500 | 500 | max_epochs | 10.28 |
| A0.2_B0.25 | policy | 20 | 3022 | hinf | 1024 | 500 | 500 | max_epochs | 11.26 |
| A0.2_B0.25 | policy | 20 | 3022 | lqr | 1024 | 500 | 500 | max_epochs | 11.22 |
| A0.2_B0.25 | policy | 20 | 3023 | hinf | 1024 | 500 | 500 | max_epochs | 11.14 |
| A0.2_B0.25 | policy | 20 | 3023 | lqr | 1024 | 500 | 500 | max_epochs | 11.09 |
| A0.2_B0.25 | value | 10 | 3003 | hinf | 256 | 10000 | 10000 | max_epochs | 5.15 |
| A0.2_B0.25 | value | 10 | 3003 | lqr | 256 | 10000 | 1150 | train plateaued | 0.57 |
| A0.2_B0.25 | value | 10 | 3004 | hinf | 256 | 10000 | 10000 | max_epochs | 5.31 |
| A0.2_B0.25 | value | 10 | 3004 | lqr | 256 | 10000 | 1100 | train plateaued | 0.58 |
| A0.2_B0.25 | value | 10 | 3005 | hinf | 256 | 10000 | 10000 | max_epochs | 5.30 |
| A0.2_B0.25 | value | 10 | 3005 | lqr | 256 | 10000 | 1300 | train plateaued | 0.66 |
| A0.2_B0.25 | value | 15 | 3012 | hinf | 1024 | 6000 | 6000 | max_epochs | 3.51 |
| A0.2_B0.25 | value | 15 | 3012 | lqr | 1024 | 6000 | 3025 | train plateaued | 1.88 |
| A0.2_B0.25 | value | 15 | 3013 | hinf | 1024 | 6000 | 6000 | max_epochs | 3.43 |
| A0.2_B0.25 | value | 15 | 3013 | lqr | 1024 | 6000 | 2550 | train plateaued | 1.61 |
| A0.2_B0.25 | value | 15 | 3014 | hinf | 1024 | 6000 | 6000 | max_epochs | 4.01 |
| A0.2_B0.25 | value | 15 | 3014 | lqr | 1024 | 6000 | 2300 | train plateaued | 1.64 |
| A0.2_B0.25 | value | 20 | 3021 | hinf | 1024 | 4000 | 4000 | max_epochs | 2.46 |
| A0.2_B0.25 | value | 20 | 3021 | lqr | 1024 | 4000 | 2275 | train plateaued | 0.97 |
| A0.2_B0.25 | value | 20 | 3022 | hinf | 1024 | 4000 | 4000 | max_epochs | 2.48 |
| A0.2_B0.25 | value | 20 | 3022 | lqr | 1024 | 4000 | 3000 | train plateaued | 1.21 |
| A0.2_B0.25 | value | 20 | 3023 | hinf | 1024 | 4000 | 3925 | train plateaued | 2.43 |
| A0.2_B0.25 | value | 20 | 3023 | lqr | 1024 | 4000 | 2200 | train plateaued | 0.92 |
| A0.5_B0.5 | policy | 10 | 14 | hinf | 256 | 2000 | 2000 | max_epochs | 4.73 |
| A0.5_B0.5 | policy | 10 | 14 | lqr | 256 | 2000 | 2000 | max_epochs | 4.78 |
| A0.5_B0.5 | policy | 10 | 48 | hinf | 256 | 2000 | 2000 | max_epochs | 5.21 |
| A0.5_B0.5 | policy | 10 | 48 | lqr | 256 | 2000 | 2000 | max_epochs | 5.29 |
| A0.5_B0.5 | policy | 10 | 99 | hinf | 256 | 2000 | 450 | intask plateaued | 1.16 |
| A0.5_B0.5 | policy | 10 | 99 | lqr | 256 | 2000 | 2000 | max_epochs | 5.66 |
| A0.5_B0.5 | policy | 15 | 14 | hinf | 1024 | 500 | 450 | intask plateaued | 3.11 |
| A0.5_B0.5 | policy | 15 | 14 | lqr | 1024 | 500 | 500 | max_epochs | 3.01 |
| A0.5_B0.5 | policy | 15 | 48 | hinf | 1024 | 500 | 500 | max_epochs | 2.87 |
| A0.5_B0.5 | policy | 15 | 48 | lqr | 1024 | 500 | 500 | max_epochs | 3.10 |
| A0.5_B0.5 | policy | 15 | 99 | hinf | 1024 | 500 | 500 | max_epochs | 2.69 |
| A0.5_B0.5 | policy | 15 | 99 | lqr | 1024 | 500 | 500 | intask plateaued | 1.80 |
| A0.5_B0.5 | policy | 20 | 14 | hinf | 1024 | 500 | 500 | max_epochs | 10.41 |
| A0.5_B0.5 | policy | 20 | 14 | lqr | 1024 | 500 | 500 | max_epochs | 10.26 |
| A0.5_B0.5 | policy | 20 | 48 | hinf | 1024 | 500 | 500 | max_epochs | 10.31 |
| A0.5_B0.5 | policy | 20 | 48 | lqr | 1024 | 500 | 500 | max_epochs | 11.21 |
| A0.5_B0.5 | policy | 20 | 99 | hinf | 1024 | 500 | 500 | max_epochs | 10.72 |
| A0.5_B0.5 | policy | 20 | 99 | lqr | 1024 | 500 | 500 | max_epochs | 9.90 |
| A0.5_B0.5 | value | 10 | 14 | hinf | 256 | 10000 | 10000 | max_epochs | 5.74 |
| A0.5_B0.5 | value | 10 | 14 | lqr | 256 | 10000 | 2900 | train plateaued | 1.48 |
| A0.5_B0.5 | value | 10 | 48 | hinf | 256 | 10000 | 10000 | max_epochs | 5.58 |
| A0.5_B0.5 | value | 10 | 48 | lqr | 256 | 10000 | 2550 | train plateaued | 1.25 |
| A0.5_B0.5 | value | 10 | 99 | hinf | 256 | 10000 | 10000 | max_epochs | 5.49 |
| A0.5_B0.5 | value | 10 | 99 | lqr | 256 | 10000 | 3275 | train plateaued | 1.52 |
| A0.5_B0.5 | value | 15 | 14 | hinf | 1024 | 6000 | 3800 | train plateaued | 2.56 |
| A0.5_B0.5 | value | 15 | 14 | lqr | 1024 | 6000 | 1600 | train plateaued | 1.38 |
| A0.5_B0.5 | value | 15 | 48 | hinf | 1024 | 6000 | 5125 | train plateaued | 4.11 |
| A0.5_B0.5 | value | 15 | 48 | lqr | 1024 | 6000 | 2950 | train plateaued | 2.56 |
| A0.5_B0.5 | value | 15 | 99 | hinf | 1024 | 6000 | 2675 | train plateaued | 1.67 |
| A0.5_B0.5 | value | 15 | 99 | lqr | 1024 | 6000 | 3275 | train plateaued | 2.16 |
| A0.5_B0.5 | value | 20 | 14 | hinf | 1024 | 4000 | 3575 | train plateaued | 5.17 |
| A0.5_B0.5 | value | 20 | 14 | lqr | 1024 | 4000 | 1600 | train plateaued | 1.82 |
| A0.5_B0.5 | value | 20 | 48 | hinf | 1024 | 4000 | 3725 | train plateaued | 4.23 |
| A0.5_B0.5 | value | 20 | 48 | lqr | 1024 | 4000 | 3025 | train plateaued | 3.76 |
| A0.5_B0.5 | value | 20 | 99 | hinf | 1024 | 4000 | 4000 | max_epochs | 5.05 |
| A0.5_B0.5 | value | 20 | 99 | lqr | 1024 | 4000 | 3050 | train plateaued | 3.52 |
| A0.8_B1 | policy | 10 | 3000 | hinf | 256 | 2000 | 2000 | max_epochs | 4.67 |
| A0.8_B1 | policy | 10 | 3000 | lqr | 256 | 2000 | 2000 | max_epochs | 4.93 |
| A0.8_B1 | policy | 10 | 3001 | hinf | 256 | 2000 | 2000 | max_epochs | 4.75 |
| A0.8_B1 | policy | 10 | 3001 | lqr | 256 | 2000 | 2000 | max_epochs | 4.59 |
| A0.8_B1 | policy | 10 | 3002 | hinf | 256 | 2000 | 2000 | max_epochs | 4.72 |
| A0.8_B1 | policy | 10 | 3002 | lqr | 256 | 2000 | 350 | intask plateaued | 0.82 |
| A0.8_B1 | policy | 15 | 3009 | hinf | 1024 | 500 | 500 | max_epochs | 3.55 |
| A0.8_B1 | policy | 15 | 3009 | lqr | 1024 | 500 | 500 | max_epochs | 3.55 |
| A0.8_B1 | policy | 15 | 3010 | hinf | 1024 | 500 | 500 | max_epochs | 3.46 |
| A0.8_B1 | policy | 15 | 3010 | lqr | 1024 | 500 | 500 | max_epochs | 3.52 |
| A0.8_B1 | policy | 15 | 3011 | hinf | 1024 | 500 | 500 | max_epochs | 3.42 |
| A0.8_B1 | policy | 15 | 3011 | lqr | 1024 | 500 | 400 | intask plateaued | 2.75 |
| A0.8_B1 | policy | 20 | 3018 | hinf | 1024 | 500 | 500 | max_epochs | 11.25 |
| A0.8_B1 | policy | 20 | 3018 | lqr | 1024 | 500 | 500 | max_epochs | 11.27 |
| A0.8_B1 | policy | 20 | 3019 | hinf | 1024 | 500 | 500 | max_epochs | 11.18 |
| A0.8_B1 | policy | 20 | 3019 | lqr | 1024 | 500 | 500 | max_epochs | 11.09 |
| A0.8_B1 | policy | 20 | 3020 | hinf | 1024 | 500 | 500 | max_epochs | 10.90 |
| A0.8_B1 | policy | 20 | 3020 | lqr | 1024 | 500 | 500 | max_epochs | 9.43 |
| A0.8_B1 | value | 10 | 3000 | hinf | 256 | 10000 | 6550 | train plateaued | 3.41 |
| A0.8_B1 | value | 10 | 3000 | lqr | 256 | 10000 | 1375 | train plateaued | 0.71 |
| A0.8_B1 | value | 10 | 3001 | hinf | 256 | 10000 | 6325 | train plateaued | 3.10 |
| A0.8_B1 | value | 10 | 3001 | lqr | 256 | 10000 | 2125 | train plateaued | 1.06 |
| A0.8_B1 | value | 10 | 3002 | hinf | 256 | 10000 | 10000 | max_epochs | 5.27 |
| A0.8_B1 | value | 10 | 3002 | lqr | 256 | 10000 | 1450 | train plateaued | 0.72 |
| A0.8_B1 | value | 15 | 3009 | hinf | 1024 | 6000 | 3775 | train plateaued | 2.64 |
| A0.8_B1 | value | 15 | 3009 | lqr | 1024 | 6000 | 1875 | train plateaued | 1.14 |
| A0.8_B1 | value | 15 | 3010 | hinf | 1024 | 6000 | 3700 | train plateaued | 2.42 |
| A0.8_B1 | value | 15 | 3010 | lqr | 1024 | 6000 | 2350 | train plateaued | 1.47 |
| A0.8_B1 | value | 15 | 3011 | hinf | 1024 | 6000 | 3750 | train plateaued | 2.31 |
| A0.8_B1 | value | 15 | 3011 | lqr | 1024 | 6000 | 2900 | train plateaued | 1.87 |
| A0.8_B1 | value | 20 | 3018 | hinf | 1024 | 4000 | 3625 | train plateaued | 4.36 |
| A0.8_B1 | value | 20 | 3018 | lqr | 1024 | 4000 | 1750 | train plateaued | 1.10 |
| A0.8_B1 | value | 20 | 3019 | hinf | 1024 | 4000 | 4000 | max_epochs | 2.52 |
| A0.8_B1 | value | 20 | 3019 | lqr | 1024 | 4000 | 3450 | train plateaued | 1.43 |
| A0.8_B1 | value | 20 | 3020 | hinf | 1024 | 4000 | 4000 | max_epochs | 2.55 |
| A0.8_B1 | value | 20 | 3020 | lqr | 1024 | 4000 | 3100 | train plateaued | 1.29 |

Settings check against Appendix L: all runs match.
