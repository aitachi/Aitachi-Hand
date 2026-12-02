# Gesture-training budget comparison

Three free-movement TD3 runs and three V → OK → OPEN SAC runs used 500,000 environment steps per training seed. Each reported checkpoint was evaluated on the same 25 episode seeds, 7001–7025. Retained checkpoint budgets are 150,000, 300,000 and 500,000 steps.

| Task and policy | 150,000 | 300,000 | 500,000 | Final model |
| --- | ---: | ---: | ---: | ---: |
| Free movement, TD3 | 25/75 | 25/75 | 25/75 | 25/75 |
| Gesture sequence, SAC | 0/75 | 50/75 | 22/75 | 25/75 |

The TD3 successes came from the same training seed at every budget. Sequence SAC peaked at 300,000 steps in two seeds and improved later in the remaining seed. The final model and the 500,000-step checkpoint were evaluated separately.

[Per-seed results](summary.csv) identify each training seed. The corresponding directory contains the run configuration, training episodes, checkpoint evaluations and final evaluation episodes. [Gesture targets](gesture_targets.json) have the SHA-256 recorded in both the original gesture archive and the six new configurations. The model hash and the software versions are recorded in each configuration.

Use [the gesture runner](../scripts/run_matrix.py) from the repository root. Copy the archived calibration to `assets/gesture_targets.json` and provide the ORCA model using `AHAND_MODEL_ROOT`. Repeat the example for seeds 1, 2 and 3. Use `--task seq --algo sac` for the gesture sequence.

```sh
python hands-rl/scripts/run_matrix.py --task free --algo td3 --seed 1 \
  --timesteps 500000 --checkpoint-every 50000 \
  --eval-checkpoints 150000,300000,500000 --out /path/to/results
```

The TD3 runs used CUDA on an RTX 3070 Laptop GPU. The SAC runs used CPU on a Linux host. In this archive, wall-clock timings apply to the recorded runtime and hardware.
