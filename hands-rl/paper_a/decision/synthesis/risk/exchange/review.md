## Stable source signs can fail on the target

Of 126 stage counts across nine cells, 95 had a finite crossing. Of these, 15 retained their sign under every single-table deletion. None of 41 crossings in [0.5,2] was stable. This sensitivity concerns the same stage pair, without reselecting a crossing.

![Source disagreements under transfer](exchange.png)

S marks deletion stability. Grey indicates no finite crossing. Colors count disagreements with the better test sum of mean and lower-decile utility among three target motors. The comparison uses fresh trajectories but reuses motors and source tables.

| Rule | Disagreements / 285 | Average hindsight shortfall |
|---|---:|---:|
| Source A | 143 | .12607 |
| Local B | 38 | .01239 |
| Hybrid H | 56 | .03186 |

Among 20 overrides of B, 19 changed a test-preferred choice to the other option and one did the reverse. These are dependent contrasts over counts and motors. Hindsight shortfall uses the noisy better test option and can overstate population regret. The source rule also lacks target calibration, so the more informative comparison is H against B on the same data.

---

## The local override failed its primary test

The table reports hybrid minus local after averaging first across nominal and double-price endpoints, then across eligible counts within each motor. Both arms observe the same calibration paths. No new actor was trained.

| Cell | Mean | Lower decile |
|---|---:|---:|
| Hopper PPO | −.00137 | −.00030 |
| Walker2d PPO | −.00064 | −.00069 |
| Walker2d SAC | −.02827 | −.04706 |
| Walker2d TD3 | −.01992 | −.02772 |
| Ant PPO | −.01316 | −.01593 |

Hopper SAC, Hopper TD3, Ant SAC and Ant TD3 were ties. All 18 paired intervals included zero (Bonferroni family .05, df=2). Exact ties do not establish population equivalence. The triple-price diagnostic yielded 145, 38 and 56 disagreements for A, B and H. Repricing the same paths adds no independent observations.

### Interpretation

Deletion stability addresses variability within a fixed pool. It places no bound on the shift to a new target. For example, six unit source gains pass every deletion check even if the target gain is negative. Under stochastic purchases, shifting one measurement from early to late may have opposite effects on different controllers despite equal costs. Exact cost coupling removes one confounder while leaving this dependence intact.

[Chen et al., August 25, 2026 preprint](https://arxiv.org/abs/2608.24146) optimize collection policies for robust evaluation. Here we only change the rule for selecting a schedule. Next compare local calibration at several sample budgets with a source-informed allocation of calibration samples, keeping total simulator cost identical. A policy that uses disagreement to request evidence should be evaluated separately from one that overrides local evidence.
