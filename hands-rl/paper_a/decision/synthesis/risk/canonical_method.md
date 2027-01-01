## A169.6 · When risk adjustment leaves decisions unchanged

We exclude the target system from the sensor tables. For each optimizer we average the six tables from the other two systems. The 27 motor controllers are reused from A169.1. Target data select the number of promoted stages, so this is transfer with calibration. Each family offers 16 counts, from zero to all 15 useful stages. We compare transferred risk and mean rankings with chronological and midpoint-first orders.

### A boundary for fixed-count decisions

Write the score of stage i as bᵢ + w dᵢ. Here b is mean benefit less average price, d is tail benefit less average hinge charge, and w=1 gives the tested risk ranking. Let S contain the k highest b values. For strict initial ranks the first possible exchange occurs at

```
w* = min (bᵢ − bⱼ)/(dⱼ − dᵢ)
     over i in S, j outside S with dⱼ > dᵢ.
```

An empty minimum is infinite. Below this boundary all selected stages still outrank all excluded stages by pairwise comparison. Above it at least one pair reverses. Equality requires tie handling. In a post hoc check, 69 of 126 interior count choices had w* above one. No equality at one occurred. This describes fixed scores, not the Bellman-optimal controller.

### Coupling and cost

We encode the entire schedule by its high-probability stages. Identical codes share one simulation, including at selection. All schedules share stage-indexed quotes and coins. This avoids the duplicate-policy noise seen in A169.5. [Sakib, September 21, 2026 preprint](https://arxiv.org/abs/2609.24144) studies event pairing in language agents. [Muni et al., ICML, July 2026](https://proceedings.mlr.press/v306/muni26a.html) study static CVaR Bellman operators. Our diagnostic concerns action equivalence after ranking.
