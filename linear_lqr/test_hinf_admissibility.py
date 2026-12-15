"""CPU test of the H-infinity solver's admissibility check (< 1 min).

The DGARE has several solutions; Theorem 2's robust controller comes from the one
with D'PD - gamma^2 I < 0. Without that check the gamma bisection accepts
non-admissible fixed points below the true optimum and returns "safe" gains whose
worst-case cost J_Q(K) (the paper's robust objective, Eq. 12) is far above gamma^2.

(a) scalar closed form;  (b) random systems from each experiment's draw;
(c) a report (no assertions) of how the pre-fix solver did on the same tasks and on
    the committed data_sample/.

The search returns gamma within (g_hi - g_lo) / max(1, g_hi) <= 1e-4 of the optimum, an
absolute 1e-4 when gamma < 1; comparisons involving gamma^2 therefore allow the extra
relative slack core.solvers.gamma_sq_slack(gamma) on top of the stated tolerances.

Run:  python test_hinf_admissibility.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'imitation_experiment'))
sys.path.insert(0, os.path.join(HERE, 'lipschitz_experiment'))

from core.solvers import compute_K_hinf, gamma_sq_slack, solve_lqr, worst_case_cost  # noqa: E402
from core.systems import make_random_psd  # noqa: E402
from generate_database import draw_system as draw_imitation_system  # noqa: E402

N_TASKS = 20
N_PERTURB = 50
J_TOL = 5e-3
# Pre-fix solvers, for the report (c): the Lipschitz experiment already used the paper's
# constants; the imitation code used its own (floor 1e-3, cap 3, bracket x2, tol 1e-3).
OLD_LIPSCHITZ = dict(require_admissible=False)
OLD_IMITATION = dict(gamma_floor=1e-3, gamma_cap=3.0, bracket_factor=2.0, tol_rel=1e-3, max_bisect=30,
                     tol_p=1e-10, maxit_p=500, require_closed_loop_stable=True, require_admissible=False)


def scalar_closed_form():
    """(a) a = 0.1, b = d = r = 1: k_safe = -min(q / 0.9, 0.1), gamma^2 = J(k_safe)."""
    a, one = np.array([[0.1]]), np.eye(1)
    for q in (0.05, 0.1, 0.2, 0.8):
        Q = q * one
        K, gamma = compute_K_hinf(a, one, one, Q, one)
        k_exact = -min(q / 0.9, 0.1)
        J_exact = worst_case_cost(a, one, one, Q, one, np.array([[k_exact]]))
        assert abs(K[0, 0] - k_exact) <= 2e-3, (q, K[0, 0], k_exact)
        assert abs(gamma ** 2 / J_exact - 1) <= 1e-3, (q, gamma ** 2, J_exact)
        assert abs(worst_case_cost(a, one, one, Q, one, K) / gamma ** 2 - 1) <= 1e-3
    K, gamma = compute_K_hinf(a, one, one, 0.8 * one, one)
    print(f"PASS (a) scalar closed form; q=0.8: gamma^2={gamma ** 2:.4f}, k={K[0, 0]:.4f}")


def experiment_draws():
    """Yield (name, A, B, D, R, Qs, old_solver_kwargs) for each experiment's system/task draw."""
    import config as lip_config
    from experiment import build_jobs, draw_valid
    cfg = lip_config.Config(dims=[4], norm_A=[0.7], norm_B=[0.9], norm_Rinv=[2.0], n_seeds=1,
                            tasks_per_batch=10)
    (A, B, D, R), Qs, *_ = draw_valid(build_jobs(cfg)[0], cfg)
    rng = np.random.RandomState(0)
    yield ("lipschitz (m=4, |A|=0.7, |B|=0.9)", A, B, D, R, Qs[rng.choice(len(Qs), N_TASKS, False)],
           OLD_LIPSCHITZ)
    for name, m, a_norm, b_norm in (("imitation (m=5, |A|=|B|=0.5)", 5, 0.5, 0.5),
                                    ("ratio-vs-generalization (m=5, |A|=0.8, |B|=1)", 5, 0.8, 1.0)):
        A, B, D, R, rng = draw_imitation_system(48, m, a_norm, b_norm)
        yield name, A, B, D, R, np.array([make_random_psd(m, rng) for _ in range(N_TASKS)]), OLD_IMITATION


def check_draws():
    """(b) J(K_safe) = gamma^2, gamma^2 <= min(J(K_lqr), J(0)), K_safe locally optimal; (c) old solver."""
    rng = np.random.RandomState(1)
    for name, A, B, D, R, Qs, old_kwargs in experiment_draws():
        worst_dev = 0.0
        old_bad, old_ratio = 0, []
        for Q in Qs:
            P, K_lqr = solve_lqr(A, B, Q, R)
            K, gamma = compute_K_hinf(A, B, D, Q, R, P_lqr=P, K_lqr=K_lqr, on_infeasible="raise")
            g2 = gamma ** 2
            slack = gamma_sq_slack(gamma)  # precision of gamma^2 allowed by the search tolerance
            J = worst_case_cost(A, B, D, Q, R, K)
            J_lqr = worst_case_cost(A, B, D, Q, R, K_lqr)
            J_zero = worst_case_cost(A, B, D, Q, R, np.zeros_like(K))
            worst_dev = max(worst_dev, abs(J / g2 - 1))
            assert abs(J / g2 - 1) <= J_TOL + slack, (name, J, g2)
            assert g2 <= min(J_lqr, J_zero) * (1 + 1e-3 + slack), (name, g2, J_lqr, J_zero)
            for _ in range(N_PERTURB):
                dK = rng.normal(size=K.shape)
                dK *= 1e-3 * np.linalg.norm(K) / np.linalg.norm(dK)
                assert worst_case_cost(A, B, D, Q, R, K + dK, n_freq=300) >= g2 * (1 - 1e-3 - slack), name
            K_old, gamma_old = compute_K_hinf(A, B, D, Q, R, P_lqr=P, K_lqr=K_lqr,
                                              on_infeasible="fallback_lqr", **old_kwargs)
            J_old = worst_case_cost(A, B, D, Q, R, K_old)
            old_bad += not np.isfinite(gamma_old) or abs(J_old / gamma_old ** 2 - 1) > J_TOL
            old_ratio.append(J_old / J_lqr)
        print(f"PASS (b) {name}: {len(Qs)} tasks, max |J/gamma^2-1| = {worst_dev:.1e}")
        print(f"     (c) old solver on the same tasks: {old_bad}/{len(Qs)} violate |J/gamma^2-1| <= "
              f"{J_TOL:g}; median J(K_safe)/J(K_lqr) = {np.median(old_ratio):.3g}")


def report_data_sample(path=os.path.join(HERE, 'data_sample', 'seed_48', 'n5')):
    """(c) share of stored K_hinf in data_sample/ whose worst-case cost exceeds that of K_lqr."""
    if not os.path.exists(os.path.join(path, 'tasks.npz')):
        print("SKIP (c) data_sample: not found")
        return
    sysm, tasks = np.load(os.path.join(path, 'system.npz')), np.load(os.path.join(path, 'tasks.npz'))
    A, B, D, R = sysm['A'], sysm['B'], sysm['D'], sysm['R']
    n = A.shape[0]
    worse = 0
    for Q, K_lqr, K_hinf in zip(tasks['Q'], tasks['K_lqr'], tasks['K_hinf']):
        Q = Q.reshape(n, n)
        worse += worst_case_cost(A, B, D, Q, R, K_hinf, 200) > worst_case_cost(A, B, D, Q, R, K_lqr, 200)
    print(f"     (c) data_sample: {worse}/{len(tasks['Q'])} ({100 * worse / len(tasks['Q']):.1f}%) stored "
          f"K_hinf have J > J(K_lqr)")
    return worse


if __name__ == '__main__':
    scalar_closed_form()
    check_draws()
    report_data_sample()
    print("All admissibility tests passed.")
