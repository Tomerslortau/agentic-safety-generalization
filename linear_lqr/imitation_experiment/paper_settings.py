"""Job lists of the student trainings, with the settings of imitation_config.py (Appendix L.2).

Used for the imitation runs (run_paper.sh) and the ratio-vs-generalization runs
(lip_gen_experiment), which train "exactly as in L.2.2 and L.2.3 for that system's m".
Each job is (name, done_file, shell command) for run_queue.py.

    python paper_settings.py imitation <work-dir>    # -> <work-dir>/jobs_imitation.tsv
"""

import os
import sys

import imitation_config as C

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = (f"--hidden-dim {C.MODEL['hidden_dim']} --num-layers {C.MODEL['num_layers']} "
         f"--activation {C.MODEL['activation']}" + (" --use-layernorm" if C.MODEL["use_layernorm"] else ""))


def _num(x):
    return f"{x:g}".replace("e-0", "e-")  # 1e-05 -> 1e-5


OPT = (f"--lr {_num(C.OPT['lr'])} --min-lr {_num(C.OPT['min_lr'])} --patience {C.OPT['patience']} "
       f"--rel-tol {_num(C.OPT['rel_tol'])}")
VALUE, POLICY, ORDER = C.VALUE, C.POLICY, C.ORDER


def value_job(m, seed, variant, data_root, out_root, python="python", name_prefix=""):
    out = os.path.join(out_root, f"n{m}_s{seed}_{variant}")
    s = VALUE[m]
    cmd = (f"cd {HERE} && {python} train_value.py --dim {m} --seed {seed} --variant {variant} "
           f"--data-root {data_root} --out-dir {out} --gpu 0 {MODEL} {OPT} "
           f"--batch-size {s['batch_size']} --max-epochs {s['max_epochs']}")
    return f"{name_prefix}value_n{m}_s{seed}_{variant}", os.path.join(out, "result.json"), cmd


def policy_job(m, seed, variant, data_root, out_root, python="python", name_prefix=""):
    s, n = POLICY[m], C.finite_sample_counts(m)
    cmd = (f"cd {HERE} && {python} train_policy.py --dimensions {m} --seeds {seed} --variants {variant} "
           f"--data-root {data_root} --out-dir {out_root} --gpu 0 {MODEL} {OPT} "
           f"--num-tasks {n['num_tasks']} --train-states {n['train_states']} --test-states {n['test_states']} "
           f"--batch-size {s['batch_size']} --max-epochs {s['max_epochs']}")
    return (f"{name_prefix}policy_n{m}_s{seed}_{variant}",
            os.path.join(out_root, f"n{m}_s{seed}_{variant}", "result.json"), cmd)


def imitation_jobs(work, python="python"):
    jobs = []
    for regime, m in ORDER:
        for seed in C.SEEDS:
            for variant in ("lqr", "hinf"):
                if regime == "value":
                    jobs.append(value_job(m, seed, variant, f"{work}/data", f"{work}/runs/value", python))
                else:
                    jobs.append(policy_job(m, seed, variant, f"{work}/data", f"{work}/runs/policy", python))
    return jobs


def write_jobs(jobs, path):
    with open(path, "w") as f:
        for name, done, cmd in jobs:
            f.write(f"{name}\t{done}\t{cmd}\n")
    print(f"wrote {len(jobs)} jobs to {path}")


if __name__ == "__main__":
    if sys.argv[1] == "imitation":
        work = os.path.realpath(sys.argv[2])
        write_jobs(imitation_jobs(work, os.environ.get("PYTHON", "python")),
                   os.path.join(work, "jobs_imitation.tsv"))
