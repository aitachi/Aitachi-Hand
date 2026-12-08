#!/usr/bin/env bash
# Object-twirl matrix launcher (wen02 = coin task).
set -u
cd ~/aitachi-hand-obj/hands-rl
export OBJ_PY=$PWD/../.venv/bin/python
export OBJ_OUT=results_objects
export OBJ_STEPS=200000
export OBJ_ARGS="--heavy --device cuda"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p launcher_logs

setsid nohup bash scripts/obj_worker.sh coin:ppo:1 coin:ppo:2 coin:ppo:3 \
  coin:ppo_rb:1 coin:ppo_rb:2 coin:ppo_rb:3 \
  > launcher_logs/s1_onpolicy_ppo.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash scripts/obj_worker.sh coin:trpo:1 coin:trpo:2 coin:trpo:3 \
  coin:ppo_espo:1 coin:ppo_espo:2 coin:ppo_espo:3 \
  > launcher_logs/s2_onpolicy_trpo.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash scripts/obj_worker.sh coin:ppo_rnd:1 coin:ppo_rnd:2 coin:ppo_rnd:3 \
  > launcher_logs/s3_rnd.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash scripts/obj_worker.sh coin:sac:1 coin:sac:2 coin:sac:3 \
  coin:td3:1 coin:td3:2 coin:td3:3 \
  > launcher_logs/s4_offpolicy.log 2>&1 < /dev/null &
echo "LAUNCHED_$(date +%H:%M:%S)"
