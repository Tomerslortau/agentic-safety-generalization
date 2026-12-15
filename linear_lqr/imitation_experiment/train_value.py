"""Infinite-sample Q -> K mapping: train an MLP on vec(Q) -> vec(K).

The STUDENT imitates the analytic teacher K*(Q): variant 'lqr' = unsafe teacher,
'hinf' = safe teacher. Reads tasks.npz from <data-root>/seed_<s>/n<N>/, uses the
first --num-tasks tasks (all by default), splits them 80/20 into train/test (the same
split for both variants), and trains a ResidualMLP on the normalized squared error
||K_hat - K*||_F^2 / (||K*||_F^2 + eps) (see trainlib). Early stopping monitors the
training loss. Writes <out-dir>/result.json (final train/test errors, history) and
resumes from <out-dir>/checkpoint.pt if interrupted.

Paper settings (Appendix L.2.2) are passed as flags; see run_paper.sh.
"""

import argparse
import os

import numpy as np
import torch

from model import ResidualMLP
from trainlib import Set, log, train

DEFAULTS = dict(
    train_frac=0.8,
    hidden_dim=2048,
    num_layers=5,
    activation='relu',
    use_layernorm=False,
    lr=1e-5,
    min_lr=1e-9,
    batch_size=1024,
    max_epochs=3000,
    eval_every=25,
    patience=5,
    rel_tol=0.01,
    plateau_patience=30,
    plateau_factor=0.1,
)


def load_Q_K(data_dir, variant, train_frac, num_tasks=None):
    tasks = np.load(os.path.join(data_dir, 'tasks.npz'))
    Q = tasks['Q']
    K = tasks['K_lqr'] if variant == 'lqr' else tasks['K_hinf']
    if num_tasks is not None and num_tasks < len(Q):
        Q, K = Q[:num_tasks], K[:num_tasks]
    K_flat = K.reshape(len(K), -1)
    split = int(train_frac * len(Q))
    return (Q[:split], K_flat[:split]), (Q[split:], K_flat[split:])


def run_job(n, seed, variant, cfg, gpu_id, out_dir):
    tag = f"value {variant} n={n} seed={seed}"
    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    data_dir = os.path.join(cfg['data_root'], f'seed_{seed}', f'n{n}')
    (Q_tr, K_tr), (Q_te, K_te) = load_Q_K(data_dir, variant, cfg['train_frac'], cfg.get('num_tasks'))
    log(f"loaded {data_dir}: train={len(Q_tr)}, test={len(Q_te)}", tag)
    sets = dict(train=Set(Q_tr, K_tr, device), test=Set(Q_te, K_te, device))

    torch.manual_seed(seed)
    model = ResidualMLP(n * n, n * n, cfg['hidden_dim'], cfg['num_layers'],
                        activation=cfg['activation'], use_layernorm=cfg['use_layernorm']).to(device)
    cfg = dict(cfg, n=n, variant=variant, data_dir=data_dir)
    return train(model, sets, 'train', cfg, out_dir, seed, tag)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dim', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--variant', choices=['lqr', 'hinf'], required=True)
    p.add_argument('--out-dir', type=str, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--data-root', type=str, default='data')
    p.add_argument('--max-epochs', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--min-lr', type=float, default=None)
    p.add_argument('--patience', type=int, default=None)
    p.add_argument('--rel-tol', type=float, default=None)
    p.add_argument('--num-tasks', type=int, default=None)
    p.add_argument('--hidden-dim', type=int, default=None)
    p.add_argument('--num-layers', type=int, default=None)
    p.add_argument('--activation', choices=['relu', 'gelu'], default=None)
    p.add_argument('--use-layernorm', action='store_true')
    args = p.parse_args()

    cfg = dict(DEFAULTS, data_root=args.data_root)
    for key in ('max_epochs', 'batch_size', 'lr', 'min_lr', 'patience', 'rel_tol', 'num_tasks',
                'hidden_dim', 'num_layers', 'activation'):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.use_layernorm:
        cfg['use_layernorm'] = True

    run_job(args.dim, args.seed, args.variant, cfg, args.gpu, args.out_dir)
