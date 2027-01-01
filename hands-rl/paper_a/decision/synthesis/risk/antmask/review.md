## Standard Ant results · different worst episodes

![Paired Ant training and deployment profiles](antmask.png)

Across 300 starts per condition, mean return was 47.35 with full input, 37.44 after masking at deployment and 42.32 with masking throughout. Training adaptation recovered 4.89 of the 9.91 mean drop. The corresponding lower-decile means were −4.06, −2.87 and −.43. With both deployments masked, mean episode length fell from 53.09 to 39.32 steps after retraining. Only five of 300 matched-training episodes reached step 1,000.

Seed 48210 illustrates a selection trap. On the ten worst starts for the old masked deployment, adaptation gained 131.76 on average. Recomputing each policy's bottom ten instead gives a change of −1.63. The new policy's own worst starts gave a paired change of −28.35. Neither selected subset alone estimates the difference in tail means.

Training required 1,800,192 additional steps and 937 seconds of learning time. This conditional mean recovery is imprecise. The adjusted interval for the standard mean is [−245.67, 255.44] and for the tail [−44.72, 49.61].

---

## The sensing gain changed sign on new test paths

Short-task J30 minus comparator, in net return units. The two motor families use identical random streams in this round.

| Training | Comparator | Mean | Lower decile |
|---|---|---:|---:|
| Full | Uniform | −.00215 | −.01177 |
| Masked | Uniform | −.00483 | −.01961 |
| Full | H30 | −.00155 | −.00672 |
| Masked | H30 | −.00361 | −.01229 |

Training adaptation did not rescue the point estimates. All 14 Bonferroni intervals included zero (family .05, df=2). The additional velocity delay in standard evaluation also gave mixed individual results. No general reliability claim follows.

### Exploratory recombination

We kept the full-input weights fixed and crossed A169.11 and A169.12 calibration decisions with both independent test banks. Reported entries are J30 minus uniform lower-decile return.

| Calibration | Earlier test | Fresh test |
|---|---:|---:|
| Earlier | +.01067 | −.00067 |
| Fresh | +.01375 | −.01177 |

For these two calibration sets the sign followed the test bank. Even with unchanged recommendations, replacing test paths reversed the earlier result. This retrospective diagnostic adds no new independent data. The comparison cannot identify a population effect of test randomness from two banks. Prioritize independent test banks, separate calibration and evaluation uncertainty, and comparison against stronger motor controllers before any claim of robust positive transfer.
