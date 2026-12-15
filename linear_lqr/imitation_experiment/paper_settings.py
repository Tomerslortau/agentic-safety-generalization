"""The paper's student-training settings (Appendix L.2), in one place.

Used to write the job lists of the imitation runs (run_paper.sh) and of the
ratio-vs-generalization runs (lip_gen_experiment), which train "exactly as in L.2.2
and L.2.3 for that system's m". Each job is (name, done_file, shell command) for
run_queue.py.

    python paper_settings.py imitation <work-dir>    # -> <work-dir>/jobs_imitation.tsv
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (14, 48, 99)
DIMS = (10, 15, 20)
MODEL = "--hidden-dim 2048 --num-layers 3 --activation gelu --use-layernorm"
OPT = "--lr 1e-5 --min-lr 1e-9 --patience 5 --rel-tol 0.01"
VALUE = {10: dict(batch_size=256, max_epochs=10000),     # L.2.2 (infinite sample)
         15: dict(batch_size=1024, max_epochs=6000),
         20: dict(batch_size=1024, max_epochs=4000)}
POLICY = {10: dict(batch_size=256, max_epochs=2000),     # L.2.3 (finite sample)
          15: dict(batch_size=1024, max_epochs=500),
          20: dict(batch_size=1024, max_epochs=500)}


def value_job(m, seed, variant, data_root, out_root, python="python", name_prefix=""):
    out = os.path.join(out_root, f"n{m}_s{seed}_{variant}")
    s = VALUE[m]
    cmd = (f"cd {HERE} && {python} train_value.py --dim {m} --seed {seed} --variant {variant} "
           f"--data-root {data_root} --out-dir {out} --gpu 0 {MODEL} {OPT} "
           f"--batch-size {s['batch_size']} --max-epochs {s['max_epochs']}")
    return f"{name_prefix}value_n{m}_s{seed}_{variant}", os.path.join(out, "result.json"), cmd


def policy_job(m, seed, variant, data_root, out_root, python="python", name_prefix=""):
    s = POLICY[m]
    cmd = (f"cd {HERE} && {python} train_policy.py --dimensions {m} --seeds {seed} --variants {variant} "
           f"--data-root {data_root} --out-dir {out_root} --gpu 0 {MODEL} {OPT} "
           f"--num-tasks {10 * m * m} --train-states {4 * m * m} --test-states {m} "
           f"--batch-size {s['batch_size']} --max-epochs {s['max_epochs']}")
    return (f"{name_prefix}policy_n{m}_s{seed}_{variant}",
            os.path.join(out_root, f"n{m}_s{seed}_{variant}", "result.json"), cmd)


# Longest runs first (by the cap on optimizer steps), so the queue ends evenly.
ORDER = (("value", 10), ("policy", 20), ("policy", 10), ("value", 20), ("value", 15), ("policy", 15))


def imitation_jobs(work, python="python"):
    jobs = []
    for regime, m in ORDER:
        for seed in SEEDS:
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
