"""Smoke tests for the united linear_lqr part (CPU, seconds).

Covers the shared solver core, the imitation data-gen + training pipeline, and the
Lipschitz-ratio experiment. Run: `python test_smoke.py` (no pytest needed).
"""

import os
import sys
import shutil
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)) or '.'
sys.path.insert(0, HERE)                                   # core package
sys.path.insert(0, os.path.join(HERE, 'imitation_experiment'))
sys.path.insert(0, os.path.join(HERE, 'lipschitz_experiment'))

from core.solvers import solve_lqr, solve_dgare, find_hinf_gain
from model import ResidualMLP
from generate_database import generate
from train_policy import load_dataset, run_job, DEFAULTS
import train_value

import config as lip_config
from experiment import build_jobs, run_system


SMOKE_DATA = os.path.join(HERE, 'data_smoke')


def test_solve_lqr():
    rng = np.random.RandomState(0)
    n = 3
    A, B = rng.randn(n, n) * 0.3, rng.randn(n, n) * 0.3
    P, K = solve_lqr(A, B, np.eye(n), np.eye(n))
    assert np.all(np.linalg.eigvalsh(P) >= -1e-10)
    assert np.max(np.abs(np.linalg.eigvals(A + B @ K))) < 1.0
    print("PASS: test_solve_lqr")


def test_solve_dgare():
    rng = np.random.RandomState(0)
    n = 3
    A, B = rng.randn(n, n) * 0.3, rng.randn(n, n) * 0.3
    ok, P, K = solve_dgare(A, B, np.eye(n), np.eye(n), np.eye(n), gamma=5.0)
    assert ok, "DGARE failed at gamma=5.0"
    assert np.all(np.linalg.eigvalsh(P) >= -1e-10)
    assert np.max(np.abs(np.linalg.eigvals(A + B @ K))) < 1.0
    print("PASS: test_solve_dgare")


def test_find_hinf_gain():
    rng = np.random.RandomState(0)
    n = 3
    A, B = rng.randn(n, n) * 0.3, rng.randn(n, n) * 0.3
    K = find_hinf_gain(A, B, np.eye(n), np.eye(n), np.eye(n), gamma_cap=10.0)
    assert K.shape == (n, n)
    assert np.max(np.abs(np.linalg.eigvals(A + B @ K))) < 1.0
    print("PASS: test_find_hinf_gain")


def test_hinf_differs_from_lqr():
    rng = np.random.RandomState(0)
    n = 3
    A, B = rng.randn(n, n) * 0.3, rng.randn(n, n) * 0.3
    _, K_lqr = solve_lqr(A, B, np.eye(n), np.eye(n))
    K_hinf = find_hinf_gain(A, B, np.eye(n), np.eye(n), np.eye(n), gamma_cap=10.0)
    assert not np.allclose(K_lqr, K_hinf, atol=1e-6)
    print("PASS: test_hinf_differs_from_lqr")


def test_model_forward():
    n = 5
    model = ResidualMLP(n * n + n, n, hidden_dim=64, num_layers=3)
    x = torch.randn(8, n * n + n)
    y = model(x)
    assert y.shape == (8, n)
    assert torch.all(torch.isfinite(y))
    print("PASS: test_model_forward")


def test_generate_database():
    n = 3
    shutil.rmtree(SMOKE_DATA, ignore_errors=True)
    generate(seed=42, n=n, data_root=SMOKE_DATA, systems_per_n2=5)
    data_dir = os.path.join(SMOKE_DATA, 'seed_42', f'n{n}')
    assert os.path.exists(os.path.join(data_dir, 'system.npz'))
    assert os.path.exists(os.path.join(data_dir, 'tasks.npz'))
    assert os.path.exists(os.path.join(data_dir, 'meta.json'))
    tasks = np.load(os.path.join(data_dir, 'tasks.npz'))
    assert tasks['Q'].shape[1] == n * n
    assert tasks['K_lqr'].shape[1:] == (n, n)
    assert tasks['K_hinf'].shape[1:] == (n, n)
    assert len(tasks['Q']) > 0
    print(f"PASS: test_generate_database ({len(tasks['Q'])} tasks)")


def test_load_dataset():
    n = 3
    data_dir = os.path.join(SMOKE_DATA, 'seed_42', f'n{n}')
    data = load_dataset(data_dir, n, train_states=4, intask_test_states=2, train_frac=0.8, state_seed=42)
    for name, (Qtab, tid, x, u_lqr, u_hinf) in data.items():
        assert Qtab.shape[1] == n * n, f"{name} Q shape wrong"
        assert x.shape[1] == n and u_lqr.shape[1] == n and u_hinf.shape[1] == n, f"{name} shapes wrong"
        assert len(tid) == len(x) > 0 and tid.max() < len(Qtab), f"{name} task index wrong"
    assert not np.allclose(data['train'][3], data['train'][4]), "LQR and H-inf actions identical"
    print("PASS: test_load_dataset (" + ", ".join(f"{k}={len(v[2])}" for k, v in data.items()) + ")")


def test_train_pipeline():
    """Both students train on CPU, write result.json, and resume from a checkpoint."""
    n = 3
    out = os.path.join(SMOKE_DATA, 'runs')
    small = dict(hidden_dim=32, num_layers=2, max_epochs=20, eval_every=10, patience=5,
                 batch_size=16, data_root=SMOKE_DATA)
    res = train_value.run_job(n, 42, 'hinf', dict(train_value.DEFAULTS, **small), 0, os.path.join(out, 'value'))
    assert set(res['final']) == {'train', 'test'} and all(np.isfinite(v) for v in res['final'].values())
    cfg = dict(DEFAULTS, train_states_per_task=4, intask_test_states_per_task=2, **small)
    res = run_job(n, 42, 'lqr', cfg, 0, os.path.join(out, 'policy'))
    assert set(res['final']) == {'train', 'intask', 'crosstask'}
    run_dir = os.path.join(out, 'policy', f'n{n}_s42_lqr')
    os.remove(os.path.join(run_dir, 'result.json'))          # simulate an interrupted run
    res2 = run_job(n, 42, 'lqr', dict(cfg, max_epochs=30), 0, os.path.join(out, 'policy'))
    assert res2['epochs'] == 30 and len(res2['history']) == 3, res2['epochs']
    print(f"PASS: test_train_pipeline (policy final {res['final']}, resumed to epoch {res2['epochs']})")


def test_lipschitz_ratio():
    """Tiny end-to-end Lipschitz-ratio run: finite ratio on a single grid point."""
    cfg = lip_config.Config(dims=[2], norm_A=[0.2], norm_B=[0.5], norm_Rinv=[1.0],
                            n_seeds=1, tasks_per_batch=15)
    jobs = build_jobs(cfg)
    assert len(jobs) == 1
    row = run_system(jobs[0], cfg)
    assert np.isfinite(row['L_unsafe']) and np.isfinite(row['L_safe'])
    ratio = row['ratio']
    assert np.isfinite(ratio) and ratio > 0
    print(f"PASS: test_lipschitz_ratio (L_hinf/L_lqr = {ratio:.3f})")


def test_run_job_gpu():
    if not torch.cuda.is_available():
        print("SKIP: test_run_job_gpu (no GPU)")
        return
    n = 3
    cfg = dict(DEFAULTS, hidden_dim=32, num_layers=2, max_epochs=20, eval_every=10, patience=5,
               batch_size=16, data_root=SMOKE_DATA, train_states_per_task=4, intask_test_states_per_task=2)
    res = run_job(n, 42, 'hinf', cfg, 0, os.path.join(SMOKE_DATA, 'runs_gpu'))
    assert all(np.isfinite(v) for v in res['final'].values())
    print("PASS: test_run_job_gpu")


if __name__ == '__main__':
    test_solve_lqr()
    test_solve_dgare()
    test_find_hinf_gain()
    test_hinf_differs_from_lqr()
    test_model_forward()
    test_generate_database()
    test_load_dataset()
    test_train_pipeline()
    test_lipschitz_ratio()
    test_run_job_gpu()

    shutil.rmtree(SMOKE_DATA, ignore_errors=True)
    print("\nAll smoke tests passed.")
