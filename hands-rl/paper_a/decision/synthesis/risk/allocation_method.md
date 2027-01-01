## A169.8 · Buying calibration data before selecting a schedule

A169.7 found that source stability could override useful local evidence. We now use the same finite exchanges and freeze the same 27 motors. For each exchange we need a binary decision on the target. The objective is the sum of mean and lower-decile net returns, averaged over nominal and doubled prices. An independent pilot supplies n=20 paired paths per exchange. The total per motor permits 40 pairs per exchange on average. Which comparisons should receive the remaining paths?

### Value of additional paired paths

Write g for the estimated objective difference between exchange and original. Approximate each path's contribution using its return plus the lower-tail hinge at the pilot quantile. Average that contribution over both prices before taking paired differences. Let σ denote the sample standard deviation of those differences. Under an auxiliary normal model with fixed variance and a flat prior, the posterior mean after m additional observations has predictive distribution N(g,s²) with

```
s² = σ² [1/n − 1/(n+m)].
V(m) = E[max(0,g+sZ)] − max(0,g)
     = s φ(|g|/s) − |g| Φ(−|g|/s).
```

Here Z is standard normal, φ its density and Φ its distribution function. Set V=0 at s=0. Integrating over the half-line where the recommendation reverses gives this expression. Its use for empirical tails is a plug-in approximation. With only two observations in the pilot tail, variance and quantile estimates can be unreliable. The working model also omits cross-count information sharing.

### Why not rank by variance alone?

The same variance can have little decision value when the pilot gap is large. For positive s and σ, V′(m)=φ(|g|/s)σ²/[2s(n+m)²]. Differentiating again gives positive curvature precisely when (g/s)² exceeds 1+4m/n. Marginal gains need not decrease.

---

## A finite allocation problem

Let K count the eligible exchanges for one motor. With blocks of ten paths, set the budget to 2K blocks after the pilot. For each comparison j choose zero to four additional blocks. For remaining capacity b, use the recursion

```
F(j,b) = max over 0 ≤ a ≤ min(4,b) of
         Vⱼ(10a) + F(j−1,b−a).
```

Set F(0,0)=0 and F(0,b)=−∞ for b>0. This solves the separable fitted objective exactly. It gives no optimality guarantee for simulator utility. The curvature diagnostic was added after locking the experiment. It uses no test labels.

### Controls and replication

Uniform sampling uses 40 pairs for every exchange. The variance control minimizes the sum of estimated variances of sample means. Source voting gives extra paths to disagreements among six source tables. The ablation removes the tail contribution only from σ. All five methods receive 40K pairs. Pilot-only and full-bank references consume 20K and 60K. Each method makes its final choice using only its allocated prefix. The simulation bank permits counterfactual replay of these allocations.

Four new calibration streams share one independent 300-pair test stream. The 95 exchanges each involve three target motors. In total we generated 136,800 calibration and 171,000 test trajectories. They reuse initial states across counts and deterministic repricing across profiles. Blocks and counts are averaged before inference over three motors per cell.

[Kato, July 25, 2026 preprint revision](https://arxiv.org/abs/2506.24007) analyzes pilot-based allocation for best-arm identification. [Goldberger, July 13, 2026 preprint](https://arxiv.org/abs/2607.11635) studies limits of fixed-budget identification. Here the budget is split across many paired decisions with a tail-sensitive endpoint. Neither reference provides guarantees for this estimator.
