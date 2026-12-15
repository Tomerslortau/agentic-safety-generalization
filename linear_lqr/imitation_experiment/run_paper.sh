#!/bin/bash
# Reproduce the linear-quadratic imitation results of the paper (Table 1, top four rows;
# Tables 2, 3 and 5) with the settings of Appendix L.2 (defined in paper_settings.py).
#
#   bash run_paper.sh data  <work-dir> <cpu-workers>     # 9 databases -> <work-dir>/data
#   bash run_paper.sh jobs  <work-dir>                   # write <work-dir>/jobs_imitation.tsv
#   bash run_paper.sh train <work-dir> <gpu ids...>      # run the 36 trainings over the GPUs
#
# Every output goes under <work-dir>; use a new directory for a new run (finished
# databases and runs in it are skipped, interrupted runs resume). Each run's effective
# settings are stored in its result.json. SLOTS (default 4) = concurrent runs per GPU.
set -euo pipefail

STAGE=$1
WORK=$(realpath -m "$2")
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHON=${PYTHON:-python}

case $STAGE in
  data)
    mkdir -p "$WORK"
    cd "$HERE"
    $PYTHON generate_database.py --seeds 14 48 99 --dimensions 10 15 20 --systems-per-n2 800 \
        --data-root "$WORK/data" --workers "${3:?cpu workers}"
    ;;
  jobs)
    mkdir -p "$WORK"
    $PYTHON "$HERE/paper_settings.py" imitation "$WORK"
    ;;
  train)
    shift 2
    mkdir -p "$WORK"
    # The databases must be complete (meta.json is written last); wait for them if needed.
    for s in 14 48 99; do for m in 10 15 20; do
      until [ -f "$WORK/data/seed_$s/n$m/meta.json" ]; do
        echo "$(date +%H:%M:%S) waiting for database seed_$s/n$m"; sleep 60
      done
    done; done
    $PYTHON "$HERE/paper_settings.py" imitation "$WORK"
    $PYTHON "$HERE/run_queue.py" --jobs "$WORK/jobs_imitation.tsv" --log-dir "$WORK/logs/imitation" \
        --gpus "$@" --slots "${SLOTS:-4}"
    ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
