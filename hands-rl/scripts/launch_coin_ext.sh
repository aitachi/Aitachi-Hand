#!/usr/bin/env bash
# Extended-budget coin study: does 3x budget break the coin-spin barrier?
# TRPO / PPO / PBRS x 3 seeds @ 600k steps (tag ext), split across streams.
set -u
cd ~/aitachi-hand-obj/hands-rl
export OBJ_PY=$PWD/../.venv/bin/python
export OBJ_OUT=results_objects
export OBJ_STEPS=600000
export OBJ_ARGS="--heavy --device cuda --tag ext"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p launcher_logs

setsid nohup bash scripts/obj_worker.sh coin:trpo:1 coin:trpo:2 coin:trpo:3 \
  > launcher_logs/x1_trpo_ext.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash scripts/obj_worker.sh coin:ppo:1 coin:ppo:2 coin:ppo:3 \
  > launcher_logs/x2_ppo_ext.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash scripts/obj_worker.sh coin:ppo_pbrs:1 coin:ppo_pbrs:2 coin:ppo_pbrs:3 \
  > launcher_logs/x3_pbrs_ext.log 2>&1 < /dev/null &
echo "COIN_EXT_LAUNCHED_$(date +%H:%M:%S)"
