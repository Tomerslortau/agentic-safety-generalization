"""Freeze the design before a main run: SHA-256 of METHOD.md, every script, and the run's pool and tasks.

    python freeze.py --run_dir runs/main
"""
import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

from common import HERE, dump_json


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    args = ap.parse_args()
    run = Path(args.run_dir)
    files = sorted([HERE / "METHOD.md"] + list(HERE.glob("*.py")))
    out = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "files": {p.name: sha256(p) for p in files},
           "run_inputs": {n: sha256(run / n) for n in ("pool.json", "tasks.json") if (run / n).exists()}}
    if (run / "FROZEN.json").exists():
        raise SystemExit(f"{run / 'FROZEN.json'} exists; a frozen design is never overwritten")
    dump_json(out, run / "FROZEN.json")
    print(f"froze {len(files)} files and {len(out['run_inputs'])} run inputs at {out['frozen_at_utc']}")


if __name__ == "__main__":
    main()
