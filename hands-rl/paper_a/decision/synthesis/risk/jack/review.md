## Improved directions, uncertain effects

![Pilot variance diagnostics and J30 differences](jack.png)

Seven cells improved both point estimates versus uniform. Hopper TD3 made identical choices. Walker2d PPO gained tail at a mean cost. J30 improved both endpoints in five cells against variance allocation but only three against H20. None of 54 Bonferroni paired intervals excluded zero (family .05, df=2). Three motor pairs per cell remain a major limitation.

Across 285 motor–exchange combinations, the average sample variance of calibration gaps from four pilots was .1610. H and J predicted .1165 and .2048. Their mean absolute discrepancies were .1034 and .1287. Four repeats give a noisy reference. The closed form is exact for deletion, yet we have no evidence that it improves variance estimation here.

### Concentration

Averaging nine cells equally, J30 gained .000482 mean and .002957 tail over uniform. Excluding Ant PPO in a post hoc sensitivity check leaves +.000304 and +.000445. Against H20, the average tail difference changes from +.000242 to −.000635 after this exclusion.

---

## What changed in the decisions?

| Method | Test disagreements | Shortfall | Triple-price shortfall |
|---|---:|---:|---:|
| J30 | 165 | .01913 | .01923 |
| Uniform | 177 | .02337 | .02328 |
| Variance only | 185 | .02401 | .02396 |
| H20 | 170 | .01986 | .01999 |
| J20 | 177 | .02142 | .02141 |
| H30 | 169 | .02032 | .02042 |

These descriptive summaries weight each of 1,140 block–motor–exchange decisions equally. Shortfall is the better observed test utility minus the chosen test utility. It is sensitive to test noise. Compared with uniform, J30 changed 1,058 allocations but only 52 decisions, improving 32 and worsening 20. Compared with H30, switching to the jackknife changed only 20 decisions, with 12 gains and eight losses. The apparent improvement depends on the allocation floor.

### The earlier Ant failure persists on replay

For Ant PPO, J30 versus uniform gained .02306 in the lower decile on the fresh bank. The adjusted interval was [−.57509, .62120]. A retrospective replay on A169.8 recovered .02247 of H20's .04036 deficit but still lost .01790 against uniform. The older results motivated the design and cannot serve as independent confirmation.

This study generated 136,800 calibration and 171,000 test trajectories. Calibration blocks share test paths. Direct deletion, independent budget optimization and order accounting were checked. The priority for replication is more independent controllers and fresh calibration streams, with a comparison of J30 and H30 that fixes the minimum as well as total cost.
