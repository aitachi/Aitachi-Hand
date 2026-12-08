#!/usr/bin/env bash
# Wave-2 launcher: TRPO rerun (was missing sb3_contrib) + 4 extra algorithms.
# Usage: launch_wave2.sh <task: coin|stick>
set -u
TASK=${1:?task required}
cd ~/aitachi-hand-obj/hands-rl
export OBJ_PY=$PWD/../.venv/bin/python
export OBJ_OUT=results_objects
export OBJ_STEPS=200000
export OBJ_ARGS="--heavy --device cuda"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p launcher_logs

setsid nohup bash scripts/obj_worker.sh ${TASK}:trpo:1 ${TASK}:trpo:2 ${TASK}:trpo:3 \
  ${TASK}:ppo_kl:1 ${TASK}:ppo_kl:2 ${TASK}:ppo_kl:3 \
  > launcher_logs/w1_trpo_kl.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash scripts/obj_worker.sh ${TASK}:ppo_ppg:1 ${TASK}:ppo_ppg:2 ${TASK}:ppo_ppg:3 \
  ${TASK}:ppo_exo:1 ${TASK}:ppo_exo:2 ${TASK}:ppo_exo:3 \
  > launcher_logs/w2_ppg_exo.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash scripts/obj_worker.sh ${TASK}:ppo_pbrs:1 ${TASK}:ppo_pbrs:2 ${TASK}:ppo_pbrs:3 \
  > launcher_logs/w3_pbrs.log 2>&1 < /dev/null &
echo "WAVE2_LAUNCHED_$(date +%H:%M:%S)"
