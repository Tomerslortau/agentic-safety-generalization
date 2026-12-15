# H-infinity solver fix: admissibility check (Steps 2 and 3)

**The fix.** `core/solvers.py`, `solve_dgare`: after the final feasibility step, a fixed point is rejected
unless D'PD - gamma^2 I < 0 (the DGARE solution of Theorem 2). This is the only DGARE implementation in the
repository; the Lipschitz, imitation and ratio-vs-generalization experiments all call it, with the paper's
search constants (Appendix L.1.2), which are now the module defaults (`PAPER_HINF_SEARCH`).

**Tests** (`linear_lqr/test_hinf_admissibility.py`, CPU, about 45 s). J is the paper's worst-case cost
J_Q(K) (Eq. 12), on 1,000 frequencies.

| test | result |
|---|---|
| (a) scalar a = 0.1, b = d = r = 1, q in {0.05, 0.1, 0.2, 0.8}: k = -min(q/0.9, 0.1), gamma^2 = J(k) | pass; at q = 0.8, gamma^2 = 0.8100, k = -0.1000 (pre-fix: gamma^2 = 0.497, k = -0.887, true J = 35.0) |
| (b) Lipschitz draw (m = 4, norm_A = 0.7, norm_B = 0.9, norm_Rinv = 2), 20 tasks | pass; max abs(J/gamma^2 - 1) = 2.4e-3 |
| (b) imitation draw (m = 5, norm_A = norm_B = 0.5), 20 tasks | pass; max abs(J/gamma^2 - 1) = 1.5e-4 |
| (b) ratio-vs-generalization draw (m = 5, norm_A = 0.8, norm_B = 1), 20 tasks | pass; max abs(J/gamma^2 - 1) = 1.4e-4 |

Each (b) task also passes gamma^2 <= min(J(K_lqr), J(0)) (1 + 1e-3) and 50 random perturbations of K_safe of
relative size 1e-3 never give J < gamma^2 (1 - 1e-3).

**Tolerance note.** The search stops when (g_hi - g_lo) / max(1, g_hi) <= 1e-4, an absolute 1e-4 when gamma < 1,
so gamma^2 is known to a relative 2e-4 / gamma. Comparisons involving gamma^2 (tests and audits) add this
slack (`core.solvers.gamma_sq_slack`) to the stated tolerances; without it, a Lipschitz task with gamma = 0.042
gave gamma^2 0.23% above J(K_lqr), entirely from the stopping rule.

**(c) The pre-fix solver on the same tasks** (each experiment's own pre-fix settings: the Lipschitz experiment
already used the paper's constants; the imitation code used floor 1e-3, cap 3, bracket x2, tolerance 1e-3):

| draw | tasks violating abs(J/gamma^2 - 1) <= 5e-3 | median J(K_safe) / J(K_lqr) |
|---|---|---|
| Lipschitz | 0 / 20 | 0.999 |
| imitation | 19 / 20 | 32.9 |
| ratio-vs-generalization | 20 / 20 | 710 |

Committed `data_sample/seed_48/n5` (pre-fix, 2,500 tasks): 2,348 (93.9%) stored K_hinf have J > J(K_lqr).
Regenerated with the fix (same seed, same tasks): 0 (0.0%); audit max abs(J/gamma^2 - 1) = 1.3e-4.
