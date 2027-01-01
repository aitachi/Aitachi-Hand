## Sparse changes and an adverse tail response

![EVSI minus uniform by cell and allocation histogram](allocation.png)

Six cells had positive point changes on both endpoints. Hopper PPO lost on both. Walker2d TD3 lost mean and gained tail. Ant PPO gained .00316 mean and lost .04036 in the tail. All 18 paired intervals contained zero (Bonferroni family .05, df=2). Cell-level results are descriptive.

Despite a highly polarized allocation, the final choice changed in only 113 of 1,140 block–motor–count comparisons. Of these, 51 improved test utility and 62 worsened it. These observations share motors and test paths. They are not independent training runs.

### What failed on Ant PPO?

Of 168 comparisons, 81 stopped after 20 pairs and 80 received 60. Relative to uniform allocation their respective contributions to the overall tail change were −.01906 and −.02131. Intermediate allocations did not change any decisions here. The loss occurred at both ends of the budget range. This is an accounting decomposition after selection. It does not establish that giving a comparison more samples causes harm.

---

## A better surrogate optimum need not improve decisions

The following descriptive averages give one vote per block, motor and eligible count. Hindsight shortfall is the better test utility minus the chosen test utility. It uses noisy test estimates and can overstate population regret. Costs are paired paths per count on average.

| Allocation | Pairs | Disagreements | Shortfall | Triple price |
|---|---:|---:|---:|---:|
| EVSI | 40 | 170 | .02714 | .02727 |
| Uniform | 40 | 159 | .02535 | .02553 |
| Variance only | 40 | 164 | .02408 | .02440 |
| Source disagreement | 40 | 183 | .02934 | .02941 |
| No tail variance | 40 | 170 | .02821 | .02829 |
| Pilot only | 20 | 205 | .03300 | .03281 |
| Full bank | 60 | 163 | .02551 | .02565 |

EVSI gained .00179 in mean but lost .00359 in the lower decile relative to uniform. Variance allocation made more disagreements than uniform but had a smaller average shortfall. These rankings were not tested for superiority. The full bank result is a finite-sample observation, not evidence against the value of additional observations.

### Numerical checks and next experiment

The fitted allocation objective exceeded that of sequential greedy allocation by more than 1e−10 in 17 of 108 motor-block combinations. The largest difference was .00498 in summed surrogate units. Numerical quadrature and a second optimization implementation checked the formula and objective. This does not validate the normal model. A useful next comparison is a variance floor with a minimum tail sample requirement, tested against both uniform and variance allocation on fresh streams. The use of only two pilot tail observations is a plausible failure mode, not an established explanation.
