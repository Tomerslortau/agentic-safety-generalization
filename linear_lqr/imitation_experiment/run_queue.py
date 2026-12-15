"""Run a list of training jobs over GPUs, a few at a time per GPU.

Jobs file: one job per line, tab-separated:  name <TAB> done_file <TAB> shell command.
A job whose done_file exists is skipped, so rerunning the queue after an interruption
continues where it stopped (the training scripts resume from their checkpoints).

Jobs start in file order on the GPU with the fewest running jobs (at most --slots per
GPU). The command runs with CUDA_VISIBLE_DEVICES set to that GPU, so it should use
GPU 0; stdout/stderr go to <log-dir>/<name>.log. Before each launch the GPU is checked
for processes of other users; a GPU someone else uses gets no new jobs until it is free,
unless the file <log-dir>/ALLOW_SHARED_GPUS exists (checked at every poll; create it only
with the other user's or the GPU owner's agreement). Status is written to
<log-dir>/queue_status.json. Failed jobs are reported, not retried.
"""

import argparse
import json
import os
import subprocess
import time

ME = os.getuid() if hasattr(os, "getuid") else None


def foreign_gpus():
    """Indices of GPUs running compute processes of other users."""
    try:
        uuids = dict(line.split(", ") for line in subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=60).stdout.strip().splitlines())
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return set()
    busy = set()
    for line in apps:
        uuid, pid = [x.strip() for x in line.split(",")]
        try:
            owner = os.stat(f"/proc/{pid}").st_uid
        except OSError:
            continue
        if owner != ME:
            busy.add(int(uuids[uuid]))
    return busy


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", required=True)
    p.add_argument("--log-dir", required=True)
    p.add_argument("--gpus", nargs="+", type=int, required=True)
    p.add_argument("--slots", type=int, default=4, help="max concurrent jobs per GPU")
    p.add_argument("--threads", type=int, default=2, help="CPU threads per job")
    p.add_argument("--poll", type=float, default=20.0)
    args = p.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    jobs = []
    with open(args.jobs) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                name, done, cmd = line.rstrip("\n").split("\t", 2)
                jobs.append(dict(name=name, done=done, cmd=cmd))
    pending = [j for j in jobs if not os.path.exists(j["done"])]
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} already done, {len(pending)} to run on GPUs "
          f"{args.gpus} x {args.slots}", flush=True)

    running, finished, failed, excluded = {}, [], [], set()
    status_path = os.path.join(args.log_dir, "queue_status.json")
    while pending or running:
        for name, (proc, gpu, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del running[name]
            entry = dict(name=name, gpu=gpu, rc=rc, hours=round((time.time() - t0) / 3600, 3))
            (finished if rc == 0 else failed).append(entry)
            print(f"{time.strftime('%H:%M:%S')} {'done' if rc == 0 else 'FAILED'} {name} (gpu {gpu}, "
                  f"{entry['hours']} h, rc={rc})", flush=True)

        if pending:
            # Re-checked every poll: a freed GPU is used again.
            shared_ok = os.path.exists(os.path.join(args.log_dir, "ALLOW_SHARED_GPUS"))
            busy = set() if shared_ok else foreign_gpus() & set(args.gpus)
            if busy != excluded:
                print(f"{time.strftime('%H:%M:%S')} GPUs in use by others (not given new jobs): {sorted(busy)}",
                      flush=True)
            excluded = busy
            load = {g: sum(1 for (_, gg, _) in running.values() if gg == g) for g in args.gpus if g not in excluded}
            while pending and load and min(load.values()) < args.slots:
                gpu = min(load, key=lambda g: (load[g], g))
                job = pending.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=str(args.threads),
                           MKL_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads))
                log = open(os.path.join(args.log_dir, f"{job['name']}.log"), "a")
                proc = subprocess.Popen(job["cmd"], shell=True, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        executable="/bin/bash")
                running[job["name"]] = (proc, gpu, time.time())
                load[gpu] += 1
                print(f"{time.strftime('%H:%M:%S')} start {job['name']} on gpu {gpu} (pid {proc.pid})", flush=True)

        with open(status_path + ".tmp", "w") as f:
            json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), running=sorted(running),
                           pending=[j["name"] for j in pending], finished=finished, failed=failed,
                           excluded_gpus=sorted(excluded)), f, indent=1)
        os.replace(status_path + ".tmp", status_path)
        if pending or running:
            time.sleep(args.poll)

    print(f"queue finished: {len(finished)} done, {len(failed)} failed", flush=True)
    for e in failed:
        print(f"  FAILED {e['name']} (see {args.log_dir}/{e['name']}.log)", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
