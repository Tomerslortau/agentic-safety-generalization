#!/bin/bash
# Reproduce the ratio-vs-generalization experiment (Appendix L.3: Figures 2, 5, 6 and Table 8)
# with the systems of lip_gen_config.py and the training settings of Appendix L.2.
#
#   bash run_lipgen.sh data      <work-dir> <cpu-workers>   # 36 databases -> <work-dir>/bins
#   bash run_lipgen.sh ratio     <work-dir> <cpu-workers>   # Lipschitz ratio of each system
#   bash run_lipgen.sh jobs      <work-dir>                 # selection.json, Table 8 rows, jobs
#   bash run_lipgen.sh train     <work-dir> <gpu ids...>    # the 144 trainings
#   bash run_lipgen.sh aggregate <work-dir>                 # Figures 2, 5, 6 -> <work-dir>/selection
#
# Every output goes under <work-dir>; finished databases, ratios and runs are skipped, so an
# interrupted stage can be restarted. SLOTS (default 4) = concurrent runs per GPU.
set -euo pipefail

STAGE=$1
WORK=$(realpath -m "$2")
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHON=${PYTHON:-python}
mkdir -p "$WORK"
cd "$HERE"

case $STAGE in
  data)
    $PYTHON lip_gen_config.py spec "$WORK/spec.txt"
    $PYTHON candidates.py spec --root "$WORK/bins" --spec "$WORK/spec.txt" \
        --systems-per-n2 "$($PYTHON -c 'import lip_gen_config as c; print(c.SYSTEMS_PER_N2)')" \
        --workers "${3:?cpu workers}"
    ;;
  ratio)
    $PYTHON ratio.py --root "$WORK/bins" --workers "${3:?cpu workers}"
    ;;
  jobs)
    $PYTHON lip_gen_config.py spec "$WORK/spec.txt"
    $PYTHON select_systems.py --spec "$WORK/spec.txt" --data-root "$WORK/bins" \
        --out-dir "$WORK/selection" --runs-root "$WORK/runs" --python "$PYTHON"
    ;;
  train)
    shift 2
    $PYTHON "$HERE/../imitation_experiment/run_queue.py" --jobs "$WORK/selection/jobs_lipgen.tsv" \
        --log-dir "$WORK/logs/train" --gpus "$@" --slots "${SLOTS:-4}"
    ;;
  aggregate)
    $PYTHON aggregate.py --selection "$WORK/selection/selection.json" --runs-root "$WORK/runs" \
        --out-dir "$WORK/selection"
    ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
