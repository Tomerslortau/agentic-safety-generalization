"""Smoke test for the quadcopter teacher Lipschitz estimate (CPU, seconds).

Uses a randomly initialized teacher (no shipped weights) and a coarse grid. Checks that the closed-form Jacobian
matches autograd, that the measures are finite and ordered (local refinement >= grid maximum >= p99 >= p50), and that
the command-line entry point writes its JSON. Run: python test_smoke.py
"""
import json
import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))

from lip_teachers import check_jac, jac_fn, lipschitz  # noqa: E402
from models import MLPController  # noqa: E402

DEV = torch.device('cpu')


def _teacher(width=64):
    torch.manual_seed(1)
    return MLPController(input_dim=15, hidden_size=width, output_dim=4, num_hidden_layers=3).double().eval()


def _goals():
    g = torch.zeros(4, 3, dtype=torch.float64)
    g[:, 0] = torch.tensor([-4.0, -1.0, 1.0, 4.0])
    g[:, 2] = 3.9
    return g


def test_jacobian_matches_autograd():
    m = _teacher()
    assert check_jac(m, jac_fn(m), DEV) < 1e-10


def test_measures_ordered():
    torch.manual_seed(0)
    r, S = lipschitz(_teacher(), _goals(), h=1.0, dev=DEV, chunk=50, topk=5, local_samples=50)
    assert S == 9 * 9 * 5
    assert r['task_max_local'] >= r['task_max'] >= r['task_p99'] >= r['task_p50'] > 0
    assert r['joint_max'] >= r['task_max']  # the task block is a submatrix of the full Jacobian


def test_cli_writes_json():
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, 'teacher.pth')
        torch.save(_teacher(512).float().state_dict(), ckpt)
        goals = os.path.join(d, 'goals.json')
        json.dump({'train_goals': (_goals().tolist())}, open(goals, 'w'))
        subprocess.run([sys.executable, os.path.join(HERE, 'lip_teachers.py'), '--teacher', f'a={ckpt}',
                        '--goals', goals, '--h', '2', '--device', 'cpu', '--topk', '5', '--local-samples', '20',
                        '--out-dir', d], check=True, capture_output=True)
        out = json.load(open(os.path.join(d, 'lip_h2.json')))
        assert out['n_states'] == 5 * 5 * 3 and out['teachers']['a']['task_max_local'] > 0


if __name__ == '__main__':
    for t in (test_jacobian_matches_autograd, test_measures_ordered, test_cli_writes_json):
        t()
        print(f'ok  {t.__name__}')
    print('quadcopter/lipschitz smoke test passed')
