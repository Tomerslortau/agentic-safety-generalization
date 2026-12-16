# Solver audit (Step 4)

## Imitation databases

| seed | m | max over 50 tasks of abs(J/gamma^2 - 1) | tasks above tol | gamma^2 above min(J(K_lqr), J(0)) | dropped |
|---|---|---|---|---|---|
| 14 | 10 | 1.51e-04 | 0 | 0 | 0 |
| 14 | 15 | 1.75e-04 | 0 | 0 | 0 |
| 14 | 20 | 1.54e-04 | 0 | 0 | 0 |
| 48 | 10 | 1.26e-04 | 0 | 0 | 0 |
| 48 | 15 | 1.21e-04 | 0 | 0 | 0 |
| 48 | 20 | 1.55e-04 | 0 | 0 | 0 |
| 99 | 10 | 1.61e-04 | 0 | 0 | 0 |
| 99 | 15 | 1.53e-04 | 0 | 0 | 0 |
| 99 | 20 | 1.37e-04 | 0 | 0 | 0 |

## Lipschitz experiment

- max over systems of the per-system max abs(J/gamma^2 - 1): 9.56e-01
- systems with a task above tolerance: 4
- tasks with no feasible gamma (LQR fallback, excluded from L_safe): 0 in 0 systems

## Ratio-vs-generalization systems

- systems: 36
- max over systems of max abs(J/gamma^2 - 1) over 50 audited tasks: 2.07e-04
- tasks dropped (no feasible gamma): 0
