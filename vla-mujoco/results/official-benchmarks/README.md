# External simulation benchmarks

These evaluations use the benchmark robots and released ACT checkpoints. RoboTwin uses Aloha AgileX and RoboDojo uses ARX X5. The results measure the released policies under the benchmark protocols. Physical Aitachi-Hand trials and robotic-arm integration are outside this evaluation scope.

[Protocol, source revisions and checkpoint hashes](protocol.json) · [RoboDojo checkpoint hashes](robodojo-act-sha256.json) · [Per-group results](summary.csv) · [Raw result checksums](SHA256SUMS)

## Results / 结果

All 575 planned episodes across 11 groups completed and passed the episode-count and score checks.

| Benchmark | Task and evaluation condition | Successes / episodes |
| --- | --- | ---: |
| RoboTwin | `pick_dual_bottles`, standard scenes | 31/100 |
| RoboTwin | `pick_dual_bottles`, domain-randomized scenes | 1/100 |
| RoboDojo | `push_T`, three seeds | 0/75 |
| RoboDojo | `insert_tubes`, three seeds | 0/150 |
| RoboDojo | `plug_in_charger`, three seeds | 0/150 |

The three `insert_tubes` groups each received a mean native score of 0.8 out of 100, while every trial fell short of task success. The other RoboDojo groups received a score of zero. The scope is the released ACT policies on these selected tasks and runtime configurations.

## RoboTwin 2.0

`pick_dual_bottles` uses 100 test episodes in each of `demo_clean` and `demo_randomized`. Both use the ACT checkpoint trained on 50 demonstrations from `demo_clean`. The launcher seed is 0 and the official evaluator chooses test episodes from candidate seed 100000 onward. The archive records the accepted seed and cumulative success count for every episode.

From the pinned RoboTwin checkout, install the simulator and benchmark assets, then enter `policy/ACT`. Stage the checkpoint and statistics at `act_ckpt/act-pick_dual_bottles/demo_clean-50/`. Run one command per condition.

```sh
bash eval.sh pick_dual_bottles demo_clean demo_clean 50 0 0
bash eval.sh pick_dual_bottles demo_randomized demo_clean 50 0 0
```

## RoboDojo

The benchmark uses the `arx_x5` robot and joint-action ACT checkpoints. Match the checkpoint seed to the evaluation layout seed for seeds 0, 1 and 2.

| Task | Layouts per seed | Total |
| --- | ---: | ---: |
| `push_T` | 25 | 75 |
| `insert_tubes` | 50 | 150 |
| `plug_in_charger` | 50 | 150 |

Use the pinned [RoboDojo evaluator](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921) and [XPolicyLab ACT implementation](https://github.com/XPolicyLab/XPolicyLab/tree/5d0be1499634d3176258c8f2e31f5fe816497b0a). Set `CHECKPOINT` to the local alias for the corresponding released weights and statistics.

```sh
bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/ACT \
  --policy-env RoboDojo --eval-env RoboDojo --task push_T \
  --ckpt "$CHECKPOINT" --env-cfg arx_x5 --action-type joint \
  --seed 0 --eval-num 25
```

Run `python vla-mujoco/results/official-benchmarks/verify_results.py` from the Aitachi-Hands root to reconstruct the summary from the RoboTwin episode logs and RoboDojo per-layout JSON. The verifier checks the reported denominators, ordered RoboTwin seeds, unique RoboDojo layout IDs and agreement between episode and aggregate metrics.

## Runtime details

Both RoboTwin conditions used the same RTX 4090 D host, model, policy and simulator. The runtime used Python 3.11, PyTorch 2.7 with CUDA 12.8, SAPIEN 3.0.0b1, MPlib 0.2.1 and cuRobo 0.7.8. The randomized evaluation used the complete official unseen background set. A four-episode RTX 2080 Ti run yielded its device to another workload and remained a diagnostic.

RoboDojo `push_T` used native Windows Isaac Sim 5.1.0 with D3D12 on an RTX 3070 Laptop GPU and CPU ACT inference. The evaluator and actor use isolated dependencies and UTF-8 logging. The small XPolicyLab device change routes the model to the configured CPU. `plug_in_charger` and `insert_tubes` used native Linux Isaac Sim 5.1.0 and GPU ACT inference on an RTX 4090 D. The three insert groups started with the same GPU configuration after the timing pilot. CPU insert pilot results and one-episode startup checks are outside the formal episode counts.

Isaac reported nested-rigid-body diagnostics in the official charger socket asset. The asset, score function and layout bytes were kept fixed. The result archive retains each counted layout and its native evaluator score.
