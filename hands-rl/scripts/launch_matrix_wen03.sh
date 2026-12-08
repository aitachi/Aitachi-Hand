#!/usr/bin/env bash
# Object-twirl matrix launcher (wen03 = stick task).
set -u
cd ~/aitachi-hand-obj/hands-rl
export OBJ_PY=$PWD/../.venv/bin/python
export OBJ_OUT=results_objects
export OBJ_STEPS=200000
export OBJ_ARGS="--heavy --device cuda"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p launcher_logs

setsid nohup bash scripts/obj_worker.sh stick:ppo:1 stick:ppo:2 stick:ppo:3 \
  stick:ppo_rb:1 stick:ppo_rb:2 stick:ppo_rb:3 \
  > launcher_logs/s1_onpolicy_ppo.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash scripts/obj_worker.sh stick:trpo:1 stick:trpo:2 stick:trpo:3 \
  stick:ppo_espo:1 stick:ppo_espo:2 stick:ppo_espo:3 \
  > launcher_logs/s2_onpolicy_trpo.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash scripts/obj_worker.sh stick:ppo_rnd:1 stick:ppo_rnd:2 stick:ppo_rnd:3 \
  > launcher_logs/s3_rnd.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash scripts/obj_worker.sh stick:sac:1 stick:sac:2 stick:sac:3 \
  stick:td3:1 stick:td3:2 stick:td3:3 \
  > launcher_logs/s4_offpolicy.log 2>&1 < /dev/null &
echo "LAUNCHED_$(date +%H:%M:%S)"
