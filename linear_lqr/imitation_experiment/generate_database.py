"""Generate the hierarchical database of LQR / H-infinity gains.

For each (seed, dimension) pair, draw a fixed system (A, B rescaled to spectral
norms ``--A-norm`` / ``--B-norm``, 0.5 by default; R = M Mᵀ rescaled to a Frobenius
norm in [0.25, 1], plus 0.01 I; D = I), then draw ``systems_per_n2 * n^2`` PSD task
matrices Q (drawn like R, without the 0.01 I) and solve for K_lqr(Q) and K_hinf(Q)
with the paper's gamma search (core.solvers defaults). Tasks with no feasible
H-infinity controller are dropped.

Deterministic per seed: all random draws happen first, in a fixed order, and the
tasks are then solved in parallel (``--workers``), so the output does not depend on
the number of workers.

Writes <data-root>/seed_<S>/n<N>/{system.npz, tasks.npz, meta.json}; meta.json is
written last and marks the directory as complete (existing complete directories are
skipped, so always point --data-root at a new directory for a new run). meta.json
also holds an audit of the H-infinity gains: on 50 random tasks, the worst-case cost
J_Q(K_hinf) of the paper's robust objective is compared with gamma^2, with the cost
of K_lqr and with that of K = 0.
"""

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.solvers import compute_K_hinf, solve_lqr, worst_case_cost
from core.systems import make_random_matrix, make_random_psd

AUDIT_TASKS = 50
AUDIT_TOL = 5e-3        # |J(K_hinf) / gamma^2 - 1| above this is flagged
AUDIT_SEED_OFFSET = 1_000_003


def draw_system(seed, n, A_norm=0.5, B_norm=0.5, sigma=5.0):
    """Return (A, B, D, R, rng); rng continues with the task draws."""
    rng = np.random.RandomState(seed)
    A = make_random_matrix(n, n, A_norm, rng, sigma)
    B = make_random_matrix(n, n, B_norm, rng, sigma)
    R = make_random_psd(n, rng)
    R += 0.01 * np.eye(n)
    D = np.eye(n)
    return A, B, D, R, rng


def _solve_chunk(args):
    A, B, D, R, Qs = args
    out = []
    for Q in Qs:
        try:
            P, K_lqr = solve_lqr(A, B, Q, R)
            K_hinf, gamma = compute_K_hinf(A, B, D, Q, R, P_lqr=P, K_lqr=K_lqr,
                                           on_infeasible="raise")
        except (ValueError, np.linalg.LinAlgError):
            out.append(None)
            continue
        out.append((K_lqr, K_hinf, gamma))
    return out


def audit(A, B, D, R, Qs, K_lqrs, K_hinfs, gammas, seed, n_tasks=AUDIT_TASKS):
    """Worst-case-cost audit of the H-infinity gains on random tasks."""
    rng = np.random.RandomState(seed + AUDIT_SEED_OFFSET)
    idx = rng.choice(len(Qs), size=min(n_tasks, len(Qs)), replace=False)
    dev, above_lqr_or_zero = [], 0
    for i in idx:
        Q = Qs[i]
        g2 = gammas[i] ** 2
        J_safe = worst_case_cost(A, B, D, Q, R, K_hinfs[i])
        dev.append(abs(J_safe / g2 - 1.0))
        J_lqr = worst_case_cost(A, B, D, Q, R, K_lqrs[i])
        J_zero = worst_case_cost(A, B, D, Q, R, np.zeros_like(K_lqrs[i]))
        above_lqr_or_zero += g2 > min(J_lqr, J_zero) * (1 + 1e-3)
    dev = np.array(dev)
    return dict(audit_tasks=int(len(idx)), audit_max_rel_dev=float(dev.max()),
                audit_median_rel_dev=float(np.median(dev)),
                audit_n_above_tol=int((dev > AUDIT_TOL).sum()),
                audit_n_gamma2_above_lqr_or_zero=int(above_lqr_or_zero),
                audit_tol=AUDIT_TOL)


def generate(seed, n, data_root, systems_per_n2=800, A_norm=0.5, B_norm=0.5, sigma=5.0,
             workers=1, chunk=200):
    """Generate and save gains for one (seed, dimension) pair."""
    data_dir = os.path.join(data_root, f'seed_{seed}', f'n{n}')
    meta_path = os.path.join(data_dir, 'meta.json')
    tag = f"[seed={seed} n={n} A={A_norm:g} B={B_norm:g}]"
    if os.path.exists(meta_path):
        print(f"{tag} Already exists at {data_dir}, skipping.", flush=True)
        return
    os.makedirs(data_dir, exist_ok=True)

    num_tasks = systems_per_n2 * n * n
    A, B, D, R, rng = draw_system(seed, n, A_norm, B_norm, sigma)
    Qs_all = [make_random_psd(n, rng) for _ in range(num_tasks)]

    print(f"{tag} Solving {num_tasks} tasks with {workers} worker(s)...", flush=True)
    t0 = time.time()
    chunks = [(A, B, D, R, Qs_all[i:i + chunk]) for i in range(0, num_tasks, chunk)]
    results = []
    log_every = max(1, len(chunks) // 20)
    if workers > 1:
        with mp.Pool(workers) as pool:
            for k, res in enumerate(pool.imap(_solve_chunk, chunks), 1):
                results.extend(res)
                if k % log_every == 0:
                    print(f"{tag} {len(results)}/{num_tasks} | {time.time() - t0:.0f}s", flush=True)
    else:
        for k, c in enumerate(chunks, 1):
            results.extend(_solve_chunk(c))
            if k % log_every == 0:
                print(f"{tag} {len(results)}/{num_tasks} | {time.time() - t0:.0f}s", flush=True)

    keep = [i for i, r in enumerate(results) if r is not None]
    Qs = np.array([Qs_all[i] for i in keep])
    K_lqrs = np.array([results[i][0] for i in keep])
    K_hinfs = np.array([results[i][1] for i in keep])
    gammas = np.array([results[i][2] for i in keep])
    elapsed = time.time() - t0
    skipped = num_tasks - len(keep)
    print(f"{tag} Done: {len(keep)} feasible / {num_tasks}, skipped {skipped}, {elapsed:.1f}s",
          flush=True)

    meta = {'seed': seed, 'n': n, 'A_norm': A_norm, 'B_norm': B_norm,
            'num_tasks': len(keep), 'num_attempted': num_tasks, 'skipped': skipped,
            'elapsed_s': round(elapsed, 1)}
    meta.update(audit(A, B, D, R, Qs, K_lqrs, K_hinfs, gammas, seed))
    if meta['audit_n_above_tol'] or meta['audit_n_gamma2_above_lqr_or_zero']:
        print(f"{tag} AUDIT FLAG: {meta}", flush=True)

    np.savez(os.path.join(data_dir, 'system.npz'), A=A, B=B, R=R, D=D)
    tmp = os.path.join(data_dir, 'tasks.tmp.npz')
    np.savez(tmp, Q=Qs.reshape(len(Qs), -1), K_lqr=K_lqrs, K_hinf=K_hinfs, gamma=gammas)
    os.replace(tmp, os.path.join(data_dir, 'tasks.npz'))
    with open(meta_path + '.tmp', 'w') as f:
        json.dump(meta, f, indent=2)
    os.replace(meta_path + '.tmp', meta_path)
    print(f"{tag} Saved to {data_dir} | audit max |J/gamma^2-1| = {meta['audit_max_rel_dev']:.2e}",
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[14, 48, 99])
    parser.add_argument('--dimensions', nargs='+', type=int, default=[10, 15, 20])
    parser.add_argument('--data-root', type=str, default='data')
    parser.add_argument('--systems-per-n2', type=int, default=800)
    parser.add_argument('--A-norm', type=float, default=0.5)
    parser.add_argument('--B-norm', type=float, default=0.5)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()

    for seed in args.seeds:
        for n in args.dimensions:
            generate(seed, n, args.data_root, args.systems_per_n2, args.A_norm, args.B_norm,
                     workers=args.workers)
