"""Finite-sample (Q, x) -> u = K*(Q) x policy imitation: LQR vs H-infinity.

The STUDENT (ResidualMLP) imitates the analytic teacher policy pi*(Q, x) = K*(Q) x
(sign baked into K), variant 'lqr' = unsafe teacher, 'hinf' = safe teacher. Uses the
first --num-tasks tasks of <data-root>/seed_<s>/n<N>/, split 80/20 into training and
unseen tasks (the same split and the same states for both variants). States
x ~ N(0, I) are drawn per task from a generator seeded by (seed, set, task index):

    train     --train-states states on each training task
    intask    --test-states held-out states on each training task
    crosstask --train-states states on each unseen task

Trains on the normalized squared error ||pi_hat - pi*||^2 / (||pi*||^2 + eps) per
(Q, x) sample (see trainlib); early stopping monitors the held-out states of the
training tasks ('intask'). Writes <out-dir>/n<N>_s<seed>_<variant>/result.json and
resumes from the checkpoint there if interrupted.

Paper settings (Appendix L.2.3) are passed as flags, one dimension per invocation;
see run_paper.sh.
"""

import argparse
import os

import numpy as np
import torch

from model import ResidualMLP
from trainlib import Set, log, train

DEFAULTS = dict(
    train_frac=0.8,
    train_states_per_task=5,
    intask_test_states_per_task=2,
    data_root='data',
    hidden_dim=2048,
    num_layers=5,
    activation='relu',
    use_layernorm=False,
    lr=1e-5,
    min_lr=1e-7,
    batch_size=1024,
    max_epochs=3000,
    eval_every=25,
    patience=5,
    rel_tol=0.01,
    plateau_patience=30,
    plateau_factor=0.1,
)

SET_OFFSETS = dict(train=0, intask=1_000_000, crosstask=2_000_000)


def load_dataset(data_dir, n, train_states, intask_test_states, train_frac, state_seed=0, num_tasks=None):
    """Return {set: (Qtab, tid, x, u_lqr, u_hinf)} for 'train', 'intask' and 'crosstask'.

    Qtab holds each task's vec(Q) once; tid maps every sample to its row of Qtab."""
    tasks = np.load(os.path.join(data_dir, 'tasks.npz'))
    Q_all, K_lqr_all, K_hinf_all = tasks['Q'], tasks['K_lqr'], tasks['K_hinf']
    total = len(Q_all) if num_tasks is None else min(num_tasks, len(Q_all))
    split = int(train_frac * total)
    task_sets = dict(train=(np.arange(split), train_states),
                     intask=(np.arange(split), intask_test_states),
                     crosstask=(np.arange(split, total), train_states))

    out = {}
    for name, (idx, num_states) in task_sets.items():
        xs, ul, uh, tid = [], [], [], []
        for row, i in enumerate(idx):
            rng = np.random.RandomState(state_seed + SET_OFFSETS[name] + int(i))
            states = rng.normal(0, 1, (num_states, n))
            xs.append(states)
            ul.append(states @ K_lqr_all[i].T)
            uh.append(states @ K_hinf_all[i].T)
            tid.append(np.full(num_states, row))
        out[name] = (Q_all[idx], np.concatenate(tid), np.concatenate(xs),
                     np.concatenate(ul), np.concatenate(uh))
    return out


def run_job(n, seed, variant, cfg, gpu_id, out_dir):
    tag = f"policy {variant} n={n} seed={seed}"
    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    data_dir = os.path.join(cfg['data_root'], f'seed_{seed}', f'n{n}')
    data = load_dataset(data_dir, n, cfg['train_states_per_task'], cfg['intask_test_states_per_task'],
                        cfg['train_frac'], state_seed=seed, num_tasks=cfg.get('num_tasks'))
    u = 3 if variant == 'lqr' else 4
    sets = {name: Set(d[2], d[u], device, Qtab=d[0], tid=d[1]) for name, d in data.items()}
    log(f"loaded {data_dir}: " + ", ".join(f"{k}={s.n}" for k, s in sets.items()), tag)

    torch.manual_seed(seed)
    model = ResidualMLP(n * n + n, n, cfg['hidden_dim'], cfg['num_layers'],
                        activation=cfg['activation'], use_layernorm=cfg['use_layernorm']).to(device)
    cfg = dict(cfg, n=n, variant=variant, data_dir=data_dir)
    return train(model, sets, 'intask', cfg, os.path.join(out_dir, f'n{n}_s{seed}_{variant}'), seed, tag)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dimensions', nargs='+', type=int, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--variants', nargs='+', choices=['lqr', 'hinf'], default=['lqr', 'hinf'])
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--data-root', type=str, default=None)
    parser.add_argument('--max-epochs', type=int, default=None)
    parser.add_argument('--num-tasks', type=int, default=None)
    parser.add_argument('--train-states', type=int, default=None)
    parser.add_argument('--test-states', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--min-lr', type=float, default=None)
    parser.add_argument('--rel-tol', type=float, default=None)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--hidden-dim', type=int, default=None)
    parser.add_argument('--num-layers', type=int, default=None)
    parser.add_argument('--activation', choices=['relu', 'gelu'], default=None)
    parser.add_argument('--use-layernorm', action='store_true')
    args = parser.parse_args()

    cfg = dict(DEFAULTS)
    flags = dict(data_root='data_root', max_epochs='max_epochs', num_tasks='num_tasks',
                 train_states='train_states_per_task', test_states='intask_test_states_per_task',
                 lr='lr', min_lr='min_lr', rel_tol='rel_tol', patience='patience', batch_size='batch_size',
                 hidden_dim='hidden_dim', num_layers='num_layers', activation='activation')
    for arg, key in flags.items():
        if getattr(args, arg) is not None:
            cfg[key] = getattr(args, arg)
    if args.use_layernorm:
        cfg['use_layernorm'] = True

    for n in args.dimensions:
        for seed in args.seeds:
            for variant in args.variants:
                run_job(n, seed, variant, cfg, args.gpu, args.out_dir)
