## 2  What does a measurement buy?

At stage t the agent sees a quote c before choosing a binary request. A delivered velocity changes a fixed motor action. Write the total loss L as physical loss plus paid fees and define the worst fraction β = .10. We minimize

```
J(π) = min over η of E[Φη(L)] + λη
Φη(z) = (1−λ)z + (λ/β) max(z−η,0).
```

At a fixed η, an augmented Bellman recursion on sufficient history h and accumulated loss z has terminal value Φη(z) and update Vₜ(h,z) = minₐ E[Vₜ₊₁(h′,z+ℓₜ) | h,z,a]. In a restricted policy class, minimization stage by stage may be infeasible. We use this recursion to define a rollout target for the current continuation policy. We never apply a fresh tail operator at each step.

### A stage-specific rule with a verifiable error bound

Force no purchase and purchase at one stage on identical random draws. Let X₀ and X₁ include all losses except this stage’s fee. Assume the current price is independent of these potential outcomes, and later decisions ignore that price and the realized invoice. On live paths the advantage of buying at c is

```
G(c) = E[Φη(X₀) − Φη(X₁ + c)].
G(c) − G(d) = (1−λ)(d−c)
            + (λ/β) ∫[c,d] Pr(X₁ > η−s) ds,   c ≤ d.
```

The identity follows by integrating the positive part pathwise, including threshold atoms. For λ < 1 the decreasing curve has slope magnitude between m = 1−λ and M = m+λ/β. Its clipped zero gives an optimal single-stage threshold with other stages fixed. A fee can push an initially benign outcome into the tail.

If a decreasing estimate has uniform error ε, its clipped threshold is within ε/m. With conditional price density at most ρ, decisions can disagree only on an interval of this length. Inside it |G| ≤ ε, hence one-stage excess transformed loss is at most ρε²/m. This also handles boundary optima. For an unnormalized live indicator of probability p, both slope bounds scale by p. If p is zero the stage is immaterial. No simultaneous policy improvement or finite-sample coverage follows from this local bound.

---

## 3  Learning from two continuations

An observed delivery may be confounded with the states in which a sensor is useful. A169 randomized deliveries and used inverse probabilities to estimate the price-free advantage, then estimated the charge curve using delivered paths. Here we can intervene on the simulator. Each pair shares initial state, future quotes and exogenous draws. Only the current purchase is forced. Reconstruct the factual branch by applying the current gate to the actual quote. This supplies the next batch’s quantile estimate without a third rollout.

### Should the algorithm average thresholds or advantages?

For each stage use the sample mean of the paired transformed loss differences on a fixed price grid. Dead paths contribute zero. Let H be the curve from the current batch, P the clipped zero of a linearly interpolated curve and α the update weight.

```
Curve update    G ← (1−α)G + αH      then θ ← P(G)
Root update     θ ← (1−α)θ + αP(H)
```

A distinction survives infinite repetitions of noisy batches. Suppose H(c) equals Z−c with Z equiprobable ±δ, 0 < δ below the price cap. The population zero is 0. Averaging projected roots yields δ/2. Under a uniform quote on [0,b] with b ≥ δ this latter rule incurs δ²/(8b) extra expected loss. This is an example of clipping bias, not a guarantee that smoothing a drifting curve is better.

For nonnegative averaging weights summing to one, error against the current true curve is bounded by the weighted average of past estimation errors plus the weighted distances of past true curves to the current one. This follows by adding and subtracting each past target. A longer window can therefore worsen adaptation. Interpolation on a grid of width Δ adds at most λΔ/(4β) error to a noiseless curve, because a unit hinge has maximum chord gap Δ/4.

### Restrictions

The loss quantile moves with the policy. Training uses a lagged estimate and simultaneously changes all stages. A time-only gate marginalizes over histories and gives up exact Bellman optimality. Reset access is an extra training privilege even when the number of physical steps is matched. A cheaper variance estimate alone cannot establish improved decisions.
