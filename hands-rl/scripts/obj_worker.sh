#!/usr/bin/env bash
# Object-twirl matrix worker (coin/stick). Usage:
#   obj_worker.sh <task:algo:seed>...   (env: OBJ_PY, OBJ_OUT, OBJ_STEPS, OBJ_ARGS)
# Mirrors matrix_worker.sh claim-lock semantics; adds --heavy --device cuda.
set -u
cd "$(dirname "$0")/.."
PY=${OBJ_PY:-python}
OUT=${OBJ_OUT:-results_objects}
STEPS=${OBJ_STEPS:-200000}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
mkdir -p "$OUT" logs
for spec in "$@"; do
  IFS=: read -r task algo seed <<< "$spec"
  dir="$OUT/${task}_${algo}_s${seed}"
  if [ -f "$dir/eval.json" ]; then echo "[skip-done] $spec"; continue; fi
  if ! mkdir "$dir" 2>/dev/null; then
    if [ -f "$dir/claim" ]; then echo "[skip-claim] $spec"; continue; fi
  fi
  echo "$$" > "$dir/claim" 2>/dev/null || true
  echo "[claim] $(date +%H:%M:%S) $spec"
  PYTHONPATH=. "$PY" scripts/run_matrix.py --task "$task" --algo "$algo" \
    --seed "$seed" --timesteps "$STEPS" --out "$OUT" --eval-episodes 25 \
    $OBJ_ARGS \
    > "logs/obj_${task}_${algo}_s${seed}.log" 2>&1
  echo "[done ] $(date +%H:%M:%S) exit=$? $spec"
  rm -f "$dir/claim"
done
echo "WORKER_DONE $*"
