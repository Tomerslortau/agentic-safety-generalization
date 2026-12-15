"""Lipschitz constants of the quadcopter teachers with respect to the task (Table 4 of the paper, quadcopter rows).

A teacher is the MLPController of ../models.py (width 512, 3 hidden layers): input [state (12), target xyz (3)],
output u in [-1, 1]^4. The task is the target position; all targets share one altitude, so the task Jacobian is the
4 x 2 block d u / d (target_x, target_y).

Grid: states with position (x, y, z) on a regular grid over [-4, 4] x [-4, 4] x [0, 4] m with spacing h, all other
state coordinates (velocities, orientation, angular velocities) zero; every grid state is paired with every training
target. Jacobians are exact (closed-form chain rule, checked against autograd).

Measures per teacher (sigma_max = largest singular value):
  task_max        max over (state, target) of sigma_max(d u / d (target_x, target_y))
  task_max_local  task_max refined by a local random search: around each of the --topk largest grid points,
                  --local-samples random position perturbations within +-h per coordinate
                  -> THE VALUE REPORTED IN THE PAPER (with --h 0.05)
  task_avg_*      per target, sqrt(lambda_max(mean over states of Jg^T Jg)) (state-averaged variant)
  joint_*         sigma_max of the full 4 x 15 Jacobian (all inputs)
  task/joint p99, p50, mean over the grid

Usage (paper):
  python lip_teachers.py --h 0.05 --goals <train_goals.json> \
      --teacher unsafe=<unsafe.pth> --teacher risk_avoidance=<safe.pth> --teacher risk_handling=<safe_rh.pth>
Writes <--out-dir>/lip_h<h>.json. About 20 min per teacher at h = 0.05 on one GPU (84 M points).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.func import jacrev, vmap

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from models import MLPController  # noqa: E402


def load(path, dev, width=512, depth=3):
    m = MLPController(input_dim=15, hidden_size=width, output_dim=4, num_hidden_layers=depth).to(dev).double()
    m.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    m.eval()
    return m


def load_goals(path, dev):
    """Training targets: a JSON file with key 'train_goals' (rows whose first 3 entries are the target xyz),
    or a plain JSON list of such rows."""
    d = json.load(open(path))
    rows = d['train_goals'] if isinstance(d, dict) else d
    return torch.tensor(rows, dtype=torch.float64)[:, :3].to(dev)


def jac_fn(model):
    """Exact Jacobian d u / d input, (N, 15) -> (N, 4, 15), by the chain rule through the ReLU-residual net."""
    W = [l.weight for l in model.hidden_layers]
    b = [l.bias for l in model.hidden_layers]
    Wo, bo = model.out_layer.weight, model.out_layer.bias

    @torch.no_grad()
    def f(z):
        D = []
        x = z
        for i in range(len(W)):
            pre = x @ W[i].T + b[i]
            D.append((pre > 0).to(z.dtype))
            x = torch.relu(pre) + x if i > 0 else torch.relu(pre)
        u = torch.tanh(x @ Wo.T + bo)
        A = (1 - u ** 2)[:, :, None] * Wo[None]            # (N, 4, width)
        for i in range(len(W) - 1, 0, -1):                 # residual layers: d h_i / d h_(i-1) = D_i W_i + I
            A = A + (A * D[i][:, None, :]) @ W[i]
        return (A * D[0][:, None, :]) @ W[0]                # (N, 4, 15)
    return f


def check_jac(model, jf, dev):
    """Max abs difference between the closed-form and the autograd Jacobian on random inputs."""
    z = torch.randn(64, 15, dtype=torch.float64, device=dev) * 2
    Jr = vmap(jacrev(lambda v: model(v.unsqueeze(0)).squeeze(0)))(z)
    return (jf(z) - Jr).abs().max().item()


def sig_task_joint(J):
    s_task = torch.linalg.svdvals(J[:, :, 12:14])[:, 0]
    s_joint = torch.linalg.svdvals(J)[:, 0]
    return s_task, s_joint


def lipschitz(model, goals, h, dev, chunk=1000, topk=100, local_samples=2000):
    """All measures for one teacher (see the module docstring)."""
    G = goals.shape[0]
    xs = torch.linspace(-4, 4, int(round(8 / h)) + 1, dtype=torch.float64)
    zs = torch.linspace(0, 4, int(round(4 / h)) + 1, dtype=torch.float64)
    P = torch.cartesian_prod(xs, xs, zs).to(dev)   # (S, 3) positions
    S = P.shape[0]
    jf = jac_fn(model)
    top_vals, top_pts = [], []                          # running top-k (task measure)
    M = torch.zeros(G, 2, 2, dtype=torch.float64, device=dev)  # sum over states of Jg^T Jg, per target
    hist_task, hist_joint = [], []
    jmax = 0.0
    for i in range(0, S, chunk):
        p = P[i:i + chunk]
        n = p.shape[0]
        st = torch.zeros(n, G, 12, dtype=torch.float64, device=dev)
        st[:, :, :3] = p[:, None, :]
        inp = torch.cat([st, goals[None].expand(n, G, 3)], dim=-1).reshape(-1, 15)
        J = jf(inp)                                       # (n * G, 4, 15)
        st_, sj = sig_task_joint(J)
        Jg = J[:, :, 12:14].reshape(n, G, 4, 2)
        M += torch.einsum('ngoa,ngob->gab', Jg, Jg)
        hist_task.append(st_.float().cpu()); hist_joint.append(sj.float().cpu())
        jmax = max(jmax, sj.max().item())
        v, idx = torch.topk(st_, min(topk, st_.numel()))
        top_vals.append(v); top_pts.append(inp[idx])
        if len(top_vals) > 20:
            vv, pp = torch.cat(top_vals), torch.cat(top_pts)
            k = torch.topk(vv, min(topk, vv.numel())).indices
            top_vals, top_pts = [vv[k]], [pp[k]]
    vv, pp = torch.cat(top_vals), torch.cat(top_pts)
    k = torch.topk(vv, min(topk, vv.numel())).indices
    vv, pp = vv[k], pp[k]
    ht, hj = torch.cat(hist_task).numpy(), torch.cat(hist_joint).numpy()
    task_avg = torch.sqrt(torch.linalg.eigvalsh(M / S)[:, -1])

    # local random search around the top-k grid points: perturb the position (x, y, z) within +-h, keep the target
    ref = vv[0].item()
    for j in range(pp.shape[0]):
        q = pp[j].repeat(local_samples, 1)
        q[:, :3] += (torch.rand(local_samples, 3, dtype=torch.float64, device=dev) * 2 - 1) * h
        q[:, 0:2].clamp_(-4, 4); q[:, 2].clamp_(0, 4)
        s_loc, _ = sig_task_joint(jf(q))
        ref = max(ref, s_loc.max().item())
    argp = pp[0].cpu().numpy()
    return dict(task_max=vv[0].item(), task_max_local=ref, task_p99=float(np.quantile(ht, 0.99)),
                task_p50=float(np.quantile(ht, 0.5)), task_mean=float(ht.mean()),
                task_avg_max=task_avg.max().item(), task_avg_mean=task_avg.mean().item(),
                joint_max=jmax, joint_p99=float(np.quantile(hj, 0.99)), joint_p50=float(np.quantile(hj, 0.5)),
                argmax_pos=argp[:3].tolist(), argmax_goal=argp[12:15].tolist()), S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--teacher', action='append', required=True, metavar='NAME=PATH',
                    help='teacher checkpoint (state dict of models.MLPController); repeat for each teacher')
    ap.add_argument('--goals', required=True, help="JSON with the training targets (key 'train_goals')")
    ap.add_argument('--h', type=float, default=0.05, help='grid spacing in m (paper: 0.05)')
    ap.add_argument('--width', type=int, default=512)
    ap.add_argument('--depth', type=int, default=3)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--chunk', type=int, default=1000, help='grid states per batch (x number of targets)')
    ap.add_argument('--topk', type=int, default=100)
    ap.add_argument('--local-samples', type=int, default=2000)
    ap.add_argument('--out-dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(0)  # one stream for the whole run: the local search of teacher k depends on the teachers before it
    teachers = [t.split('=', 1) for t in a.teacher]
    goals = load_goals(a.goals, dev)

    out = dict(h=a.h, n_goals=goals.shape[0], teachers={})
    for name, path in teachers:
        t0 = time.time()
        model = load(path, dev, a.width, a.depth)
        print(f'  {name}: closed-form vs autograd Jacobian max abs diff = '
              f'{check_jac(model, jac_fn(model), dev):.2e}', flush=True)
        res, S = lipschitz(model, goals, a.h, dev, a.chunk, a.topk, a.local_samples)
        res['seconds'] = time.time() - t0
        out['n_states'] = S
        out['teachers'][name] = res
        print(f"{name:24s} task max={res['task_max']:.4g} (local {res['task_max_local']:.4g}) "
              f"p99={res['task_p99']:.4g} p50={res['task_p50']:.4g} | task_avg max={res['task_avg_max']:.4g} "
              f"| joint max={res['joint_max']:.4g} p99={res['joint_p99']:.4g} | {res['seconds']:.0f}s", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f'lip_h{a.h:g}.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
