"""Lipschitz ratio of a database's system, over all of its tasks (Appendix L.3).

For a database written by generate_database.py (all tasks there have a feasible
K_hinf, so both estimates use the same tasks):

    L_safe   = max_{i<j} ||K_hinf_i - K_hinf_j||_F / (||Q_i - Q_j||_F + eps)
    L_unsafe = max_{i<j} ||K_lqr_i  - K_lqr_j||_F  / (||Q_i - Q_j||_F + eps)
    ratio    = L_safe / L_unsafe,   eps = 1e-12, all in double precision.

The maxima run over blocks of tasks in parallel; distances come from Gram matrices in
double precision, and the best pairs of every block are then recomputed from explicit
differences, which gives the reported (exact) maxima.

Writes ratio.json next to the database's meta.json, or under --out-root with the
database's path relative to its --root (skipped if present).

    python ratio.py --root <dir with seed_*/n*/ databases, searched recursively> --workers 100
"""

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import glob
import json
import multiprocessing as mp
import time

import numpy as np

EPS = 1e-12
BLOCK = 4000
TOP = 8          # best pairs per block pair kept for the exact recomputation

_G = {}          # arrays shared with forked workers


def _block_pairs(n):
    starts = list(range(0, n, BLOCK))
    return [(a, b) for i, a in enumerate(starts) for b in starts[i:]]


def _sqdist(X, Y, nx, ny):
    D = nx[:, None] + ny[None, :] - 2.0 * (X @ Y.T)
    return np.maximum(D, 0.0)


def _best_in_block(args):
    a, b = args
    Q, K, nQ, nK = _G["Q"], _G["K"], _G["nQ"], _G["nK"]
    ia, ib = slice(a, min(a + BLOCK, len(Q))), slice(b, min(b + BLOCK, len(Q)))
    r = np.sqrt(_sqdist(K[ia], K[ib], nK[ia], nK[ib])) / (np.sqrt(_sqdist(Q[ia], Q[ib], nQ[ia], nQ[ib])) + EPS)
    if a == b:
        r = np.triu(r, k=1)
    flat = np.argpartition(r.ravel(), -TOP)[-TOP:]
    i, j = np.unravel_index(flat, r.shape)
    return [(a + ii, b + jj) for ii, jj in zip(i, j) if a + ii != b + jj]


def _map(fn, items, workers):
    """Map over a pool forked now, so that workers see the current _G (serial without fork)."""
    if workers <= 1 or "fork" not in mp.get_all_start_methods():
        return [fn(x) for x in items]
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(fn, items)


def pairwise_max(Q, K, workers):
    """Exact max_{i<j} ||K_i - K_j|| / (||Q_i - Q_j|| + eps) and the arg-max pair."""
    _G.update(Q=Q, K=K, nQ=(Q * Q).sum(1), nK=(K * K).sum(1))
    pairs = [p for best in _map(_best_in_block, _block_pairs(len(Q)), workers) for p in best]
    i, j = np.array(pairs).T
    exact = np.linalg.norm(K[i] - K[j], axis=1) / (np.linalg.norm(Q[i] - Q[j], axis=1) + EPS)
    k = int(np.argmax(exact))
    return float(exact[k]), (int(i[k]), int(j[k]))


def ratio_for(db, out_path, workers):
    t0 = time.time()
    tasks = np.load(os.path.join(db, "tasks.npz"))
    Q = tasks["Q"].reshape(len(tasks["Q"]), -1).astype(np.float64)
    K_safe = tasks["K_hinf"].reshape(len(Q), -1)
    K_unsafe = tasks["K_lqr"].reshape(len(Q), -1)
    m = int(round(np.sqrt(Q.shape[1])))
    L_safe, pair_safe = pairwise_max(Q, K_safe, workers)
    L_unsafe, pair_unsafe = pairwise_max(Q, K_unsafe, workers)
    with open(os.path.join(db, "meta.json")) as f:
        meta = json.load(f)
    out = dict(m=m, seed=meta["seed"], A_norm=meta.get("A_norm"), B_norm=meta.get("B_norm"),
               n_tasks=len(Q), L_safe=L_safe, L_unsafe=L_unsafe, ratio=L_safe / L_unsafe,
               argmax_pair_safe=pair_safe, argmax_pair_unsafe=pair_unsafe, seconds=time.time() - t0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(out_path + ".tmp", out_path)
    return out


def databases(root):
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(root, "**", "meta.json"), recursive=True))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", nargs="+", required=True)
    p.add_argument("--out-root", help="write <out-root>/<database path relative to its root>/ratio.json")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    todo = []
    for root in args.root:
        for db in databases(root):
            base = os.path.join(args.out_root, os.path.relpath(db, root)) if args.out_root else db
            if not os.path.exists(os.path.join(base, "ratio.json")):
                todo.append((db, os.path.join(base, "ratio.json")))
    print(f"{len(todo)} databases without ratio.json", flush=True)
    for db, out_path in todo:
        r = ratio_for(db, out_path, args.workers)
        print(f"{db}: m={r['m']} n={r['n_tasks']} ratio={r['ratio']:.6g} (L_safe={r['L_safe']:.6g}, "
              f"L_unsafe={r['L_unsafe']:.6g}) {r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
