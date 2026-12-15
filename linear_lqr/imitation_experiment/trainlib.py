"""Shared student-training loop for the linear-quadratic imitation experiments.

Loss and metric: the normalized squared error ||f_hat - f*||^2 / (||f*||^2 + eps) per
sample (a task Q in the infinite-sample regime, a (Q, x) pair in the finite-sample one),
averaged over samples; eps = 1e-12. Training, early stopping, the learning-rate
schedule and the reported errors all use it (reported errors are the plain mean; tables
multiply by 1e4).

Schedule (Appendix L.2): Adam, ReduceLROnPlateau(factor 0.1, patience 30 epochs) on the
epoch's training loss; every ``eval_every`` epochs all sets are evaluated, and training
stops when the monitored set's loss has not improved by more than ``rel_tol``
(relative) for ``patience`` checks, or when the learning rate drops below ``min_lr``.

Data stay on the device and batches are formed by indexing (a set can also store each
task's Q once plus a per-sample task index, to avoid repeating Q for every state).
Shuffling uses a torch generator seeded by the run seed. A checkpoint with model,
optimizer, scheduler, generator and early-stopping state is written at every check, so
an interrupted run resumes exactly; a finished run writes result.json and is skipped.
"""

import json
import os
import time

import numpy as np
import torch

EPS = 1e-12


def log(msg, tag=""):
    print(f"[{tag}] {msg}" if tag else msg, flush=True)


def normalized_sq_error(pred, target, eps=EPS):
    """Per-sample ||pred - target||^2 / (||target||^2 + eps)."""
    return ((pred - target) ** 2).sum(dim=1) / ((target ** 2).sum(dim=1) + eps)


class Set:
    """Samples on the device: inputs are X[i], or cat(Qtab[tid[i]], X[i]) if Qtab is given."""

    def __init__(self, X, Y, device, Qtab=None, tid=None):
        f = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)
        self.X, self.Y = f(X), f(Y)
        self.Qtab = None if Qtab is None else f(Qtab)
        self.tid = None if tid is None else torch.as_tensor(tid, dtype=torch.long, device=device)
        self.n = len(self.Y)

    def batch(self, idx):
        x = self.X[idx]
        if self.Qtab is not None:
            x = torch.cat([self.Qtab[self.tid[idx]], x], dim=1)
        return x, self.Y[idx]


@torch.no_grad()
def evaluate(model, s, batch_size):
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=s.Y.device)
    for b in range(0, s.n, batch_size):
        idx = torch.arange(b, min(b + batch_size, s.n), device=s.Y.device)
        x, y = s.batch(idx)
        total += normalized_sq_error(model(x), y).double().sum()
    return float(total / s.n)


def _atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(model, sets, monitor, cfg, out_dir, seed, tag=""):
    """Train ``model`` on sets['train']; return the result dict (also saved to out_dir)."""
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "result.json")
    ckpt_path = os.path.join(out_dir, "checkpoint.pt")
    if os.path.exists(result_path):
        log(f"already finished: {result_path}", tag)
        with open(result_path) as f:
            return json.load(f)

    device = sets["train"].Y.device
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=cfg["plateau_factor"], patience=cfg["plateau_patience"])
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    state = dict(epoch=0, best=float("inf"), stale=0, history=[], stop="max_epochs", seconds=0.0)

    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        gen.set_state(ck["generator"].cpu())
        state = ck["state"]
        log(f"resumed from epoch {state['epoch']}" + (" (already stopped)" if state.get("finished") else ""), tag)

    tr = sets["train"]
    bs = cfg["batch_size"]
    log(f"training: {', '.join(f'{k}={s.n}' for k, s in sets.items())} samples, bs={bs}, "
        f"lr={cfg['lr']:.1e}, max_epochs={cfg['max_epochs']}, monitor={monitor}", tag)
    t0 = time.time() - state["seconds"]
    epoch = state["epoch"]
    stopped = False
    start = cfg["max_epochs"] + 1 if state.get("finished") else state["epoch"] + 1
    for epoch in range(start, cfg["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(tr.n, generator=gen, device=device)
        total = torch.zeros((), device=device)
        for b in range(0, tr.n, bs):
            idx = perm[b:b + bs]
            x, y = tr.batch(idx)
            loss = normalized_sq_error(model(x), y).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        epoch_loss = float(total / tr.n)
        scheduler.step(epoch_loss)

        if epoch % cfg["eval_every"] == 0:
            losses = {k: evaluate(model, s, bs) for k, s in sets.items()}
            lr_now = optimizer.param_groups[0]["lr"]
            state["history"].append(dict(epoch=epoch, lr=lr_now, epoch_train_loss=epoch_loss, **losses))
            log(f"epoch {epoch}/{cfg['max_epochs']} | " + " ".join(f"{k}={v:.4e}" for k, v in losses.items())
                + f" | best_{monitor}={state['best']:.4e} | lr={lr_now:.1e} | stale={state['stale']}/{cfg['patience']}",
                tag)
            if losses[monitor] < state["best"] * (1 - cfg["rel_tol"]):
                state["best"], state["stale"] = losses[monitor], 0
            else:
                state["stale"] += 1
            if state["stale"] >= cfg["patience"]:
                state["stop"] = f"{monitor} plateaued"
                stopped = True
            elif lr_now < cfg["min_lr"]:
                state["stop"] = "lr below min_lr"
                stopped = True
            state["epoch"], state["seconds"], state["finished"] = epoch, time.time() - t0, stopped
            _atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                              scheduler=scheduler.state_dict(), generator=gen.get_state(), state=state),
                         ckpt_path)
            if stopped:
                log(f"early stop at epoch {epoch} ({state['stop']})", tag)
                break

    epoch = max(epoch, state["epoch"])
    final = {k: evaluate(model, s, bs) for k, s in sets.items()}
    result = dict(final=final, epochs=epoch, stop=state["stop"], seconds=time.time() - t0,
                  history=state["history"], config={k: v for k, v in cfg.items()}, seed=seed)
    torch.save(model.state_dict(), os.path.join(out_dir, "weights_final.pt"))
    with open(result_path + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(result_path + ".tmp", result_path)
    log("Done. " + " ".join(f"{k}={v:.6e}" for k, v in final.items()), tag)
    return result
