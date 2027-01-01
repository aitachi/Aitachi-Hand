## Full-budget training produced fragile locomotion

![Ant training histories and paired contact ablations](antfresh.png)

The three fits took 940 seconds in total, excluding evaluation. The GPU handled the networks while the serial environment wrapper limited utilization. Training curves show stochastic episode returns. Diamonds on the right are means over deterministic matched evaluation starts.

| Seed | Full return | Masked return | Full length | Masked length |
|---|---:|---:|---:|---:|
| 48210 | 17.81 | 56.58 | 18.69 | 85.34 |
| 48211 | 93.52 | 28.65 | 152.81 | 24.44 |
| 48212 | 15.10 | 18.30 | 49.16 | 19.22 |

Only five of 96 full-input episodes reached step 1,000. The matched mask effect averaged −7.63 return, despite positive median paired differences for each motor. On seed 48211, four paired losses exceeded 480. The action sensitivity was similar across motors (.245–.252 RMS), while mean return changes ranged from −64.87 to +38.78. This post hoc observation is sensitive to rare long episodes.

A full interaction budget did not yield consistently strong locomotion. No seed was discarded. Short-task results therefore concern sensing on these fragile controllers, not strong standard Ant performance.

---

## Ant transfer under one-step delay

In the short task, 20,160 calibration and 33,600 test trajectories support a paired comparison over three new motor seeds. We reused the source ranking, one-step delay and two independent test streams. All six two-sided t intervals include zero (Bonferroni family .05, df=2).

| J30 minus control | Mean [interval] | Lower decile [interval] |
|---|---:|---:|
| H30 | .00100 [−.00621, .00822] | −.00039 [−.06455, .06378] |
| Uniform | .00083 [−.02958, .03123] | .01067 [−.02346, .04479] |
| Variance only | .00668 [−.04391, .05727] | .02307 [−.02208, .06822] |

Against uniform, all three lower-decile differences were positive. Dropping any one motor gives a tail difference between .00767 and .01296. The mean changes sign when a motor is dropped. Against H30, removing one motor gives tail changes between −.00455 and .00531. Only ten of 168 recommendations changed relative to H30, with five improving and five worsening the sum of endpoints. Six of ten changes had the same direction on both test streams.

### Interpretation

The positive direction against uniform did not establish a separate benefit of jackknife variance. The deployment contract changes both velocity access and contact input. Its effect cannot be attributed to contact removal alone. The next controlled test should train for the intended information set, retaining a full-input baseline and separating stochastic dropout from deterministic masking. Checkpoint selection must remain independent of the held-out calibration study.
