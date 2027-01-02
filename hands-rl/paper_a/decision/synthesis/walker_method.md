## 14  Walker2d with a right to wait or decline

Hopper raises a concern about ranking actions by imitation error. A171.2 replaces that score with the paired terminal return difference in Walker2d. We permit at most one measurement. The motor has eight free positions and no horizontal root position. It uses a ridge estimate of nine clipped velocities from two frames and the previous action. A receipt supplies either current velocity or, after one stage, a previous velocity to a second regressor. The custom horizon, physical utility and frozen feedback follow Section 6.

### One common history before stopping

On every start simulate refusal and all eligible single purchase times using common initial states and shocks. Until the gate stops, its observed history Hₜ agrees with the untreated trajectory. Let Uₜ and U∞ be physical episode returns when stopping at t and never stopping. For price c and a fixed lower quantile q, define

```
Fq(x) = .75x − 2.5 max(q−x,0)
Yₜ = Fq(Uₜ − c) − Fq(U∞)
Vₜ = max{ E[Yₜ | Hₜ], E[Vₜ₊₁ | Hₜ] },   Vterminal = 0.
```

Taking conditional expectations preserves the same subtracted baseline under either decision. Backward induction therefore solves the stopping problem at fixed q with complete histories. We fix q at each source motor’s untreated training decile. This maximizes neither the test decile nor the full joint objective over q and policy. A second purchase would invalidate the common untreated prefix for that later decision.

Fit the difference between stopping now and the realized gain of the fitted continuation. A ridge regression with intercept gives fitted values p and diagonal leverage h. Excluding a response at fixed preprocessing yields (pᵢ−hᵢyᵢ)/(1−hᵢ). We apply this to update training actions backward. This removes direct self-influence within a regression only. It cannot remove recursive dependence or ensure stable extrapolation. We compare greedy stopping, uncorrected recursion, mean-only recursion, refusal and two fixed grids.

[Leave-one-out Monte Carlo regression](https://arxiv.org/abs/1810.02071) predates this application. [Kang and Yun’s December 2026 preprint](https://arxiv.org/abs/2612.14359) also studies counterfactual sensing credit in cooperative tasks. Here the diagnostic is selection under common observer rights and a true refusal option.
