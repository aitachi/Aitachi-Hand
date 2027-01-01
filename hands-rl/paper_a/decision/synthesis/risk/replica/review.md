## The jackknife advantage did not replicate at a fixed floor

![Seed-level differences under plain and weighted training](replica.png)

Each line connects two motors trained with the same seed. Effects are changes in net return relative to H30. Against this matched control, J30 lost .000068 in mean and .000103 in lower-decile return. The plain variant changed by −.000009 and +.000021 respectively. The weighted variant changed by −.000127 and −.000228. There is no reliable evidence of an interaction.

### Why did the changes stay small?

Let D be the difference of binary recommendations, and G the measured return difference between exchange and original for one endpoint. Under paired evaluation,

```
E[DG] = Pr(D ≠ 0) E[DG | D ≠ 0].
```

Out of 1,344 block–motor–count cases, 321 allocations changed but only 32 recommendations changed. Conditional on a switch, mean and tail differences averaged −.00286 and −.00435. The switch rate was just 2.38%. Using the sum of endpoints, 12 changes helped and 20 hurt. The two independent test streams agreed in direction on 24 of those 32 changes. Cases share controllers and paths. The conditional effects are descriptive.

---

## Controller-level uncertainty

All changes are J30 minus comparator. The interaction is the weighted minus plain change relative to H30. Values and simultaneous intervals are in thousandths of a net return unit.

| Contrast | Mean [interval] | Lower decile [interval] |
|---|---:|---:|
| H30 | −.068 [−.438, .302] | −.103 [−.749, .542] |
| Uniform | .146 [−.513, .804] | .289 [−.661, 1.239] |
| Variance only | .106 [−.499, .710] | 1.489 [−2.969, 5.947] |
| Interaction | −.117 [−.600, .365] | −.249 [−.962, .464] |

Paired t intervals use 11 degrees of freedom with Bonferroni family .05. All eight include zero. Exhaustive sign flips over 4,096 assignments give unadjusted two-sided probabilities of .551 and .607 against H30, assuming symmetric seed differences. No equivalence margin was specified.

### Implications for the paper

An estimator can change the allocation without changing the final policy. When switches are sparse, gains depend on accurately identifying the few cases where extra samples matter. Positive estimates against uniform do not establish a benefit of the variance correction. The earlier nine-cell study and this one have different motors, tasks and test streams. Their raw results should remain separate.

We verified equal fees, all consumed prefixes, historical training metadata and paired motor identities. An alternate linear-layer replay of one exchange per motor agreed within 1.1 × 10⁻⁶ on physical utility. It shares MuJoCo physics. Replication beyond Hopper PPO still requires further independent motor seeds. Prioritize Ant PPO, where the earlier tail sign changed across streams.
