## 8  Does a local safeguard protect mean return?

For a live stage and bin, let θ₀ be the best response under mean loss with a fixed continuation. Clip the risk-sensitive threshold to [θ₀−δ, θ₀+δ]. For the true conditional mean curve G₀(c) = b−c, a uniform price of width w and a neutral root within the price support, the local excess loss is at most δ²/(2w). Integrate distance from the zero over the interval of disagreeing prices. The bound also holds if b lies outside the support and projection is centered at the unconstrained root, or if the price support remains outside the disagreement interval.

We set δ = √(2 × .09 × .0025 / 16) ≈ .00530. The algorithm uses a fitted neutral curve under the same behavior as the risk curve. The calculation motivates the scale. It does not sum to a guarantee for the learned policy. In particular the neutral trajectory distribution changes when other stages change. Rounding, moving quantiles, pseudo-pairs and finite data can shift the fitted anchor.

![Projected policy minus three alternatives](projection.png)

In A170.6 we require a mean lower bound above −.0025 and a positive tail lower bound against neutral, adjusting 24 contrasts over 60 new draws per cell. Both Pendulum cells pass. Neither CartPole cell passes. In delayed CartPole projection gains .00284 in mean vs λ=.25 but sacrifices .04220 in tail. Against λ=.08 its tail falls .01180. We reject a universal projection rule.

The first implementation held the hinge location fixed and was excluded. The corrected update reproduced the previous risk and neutral training traces and 120 threshold sets exactly on a shared CartPole block before the independent run. Both failed executions in this project remain archived for audit.

---

## 9  Gravity shift and domain-specific tails

A170.7 freezes the A170.5 policies and their validation choices. We replace only gravity in the simulator and draw fresh trajectories at nominal prices. These are within-task dynamics shifts. The same trained policies enter more than one test. Of 32 simultaneous intervals, all eight means versus the fine grid favor the learner, as do six of eight tail intervals. At .8 gravity on immediate Pendulum only 3 of 60 paired lower-decile differences favor the learner.

| Pendulum, immediate | Mean gap | Lower-decile gap |
|---|---:|---:|
| .8 gravity vs fine grid | +.01304 | −.00927 |
| Simultaneous lower limit | +.01063 | −.01293 |
| Simultaneous upper limit | +.01544 | −.00561 |
| 1.2 gravity vs fine grid | +.02734 | +.07938 |

### Which tail is being optimized?

For a mixture of domains, optimizing a common hinge threshold differs from optimizing one per domain. Write Fᵈ(η) for the conditional CVaR objective of loss. Then min over η of Σ pᵈ Fᵈ(η) ≥ Σ pᵈ min over ηᵈ of Fᵈ(ηᵈ). This follows by evaluating each term at the shared minimizer. The inequality concerns the objective at a fixed policy and need not rank trained policies. The mixture can put almost all its tail mass on the harder domain.

A170.8 trains on balanced gravity .7 and 1.3, using separate training quantiles with a single shared deployed gate. The candidate has no domain label at execution. Use 60 fresh training draws, the same validation criterion across methods, and 32 simultaneous contrasts.

| Gravity | Mean vs pooled | Tail vs pooled | Mean vs nominal fit | Tail vs nominal fit |
|---|---:|---:|---:|---:|
| .75 | +.01764 | +.03849 | −.01133 | −.01359 |
| .80 | +.01686 | +.03316 | −.01564 | −.02337 |
| 1.00 | +.01278 | +.01208 | −.02596 | −.02228 |
| 1.20 | +.00423 | −.00794 | −.01373 | +.00748 |

The nominal fit wins on mean throughout. At .8 the separate-quantile method also loses .01029 in the tail to the mixed grid. Improving over pooled training does not repair the initial failure.

---

## 10  An observer changes the question

Suppose the paid signal is measurable from free history before it is needed, and the motor can accept a substitute. A policy can simulate the reading, copy its internal decision and subsequent motor action, and save the nonnegative fee. If payment has no other causal effect, induction using common disturbances gives identical physical trajectories. The new policy weakly improves all monotone return objectives. Strict improvement in the lower decile requires improvement on relevant bad outcomes. This argument fails when the motor interface disallows imputation.

### Constructive check for the two integrators

Pendulum uses a semi-implicit update. After the first step the current velocity is the angle difference divided by .05. CartPole updates positions using the previous velocities, so position differences divided by .02 recover those previous velocities. Apply the acceleration equation with the previous command and angle to obtain current velocities. With one-step latency, buffer the reconstructed sample exactly as a paid sample. At the first decision pay for the missing initial velocity.

A170.9 compares this construction against paying every step on 147,456 matched starts at three gravity levels, under three profiles and both delays. Maximum absolute physical loss discrepancy is below 1.34 × 10⁻¹⁵. Zero paths differ in action by more than 10⁻¹⁰. Independent observer-only position noise with standard deviation .001 changes actions on 117,979 starts. The motor still sees accurate positions.

### Against the trained gate

A170.10 uses 1,440,000 new matched starts with the 60 selected angle policies in each cell. Entries below are observer gains over the restricted learner. All 16 lower limits exceed zero, including the noisy observer. This comparison changes imputation rights.

| Task | Delay | Ideal mean | Ideal tail | Noisy mean | Noisy tail |
|---|---:|---:|---:|---:|---:|
| Pendulum | 0 | .22067 | .23393 | .22042 | .23366 |
| Pendulum | 1 | .19517 | .16823 | .19495 | .16821 |
| CartPole | 0 | .33720 | .47644 | .33662 | .47728 |
| CartPole | 1 | .32401 | .53518 | .32150 | .53080 |

Exact positions, a matching transition law, known previous control and a substitute input are essential assumptions. We cannot infer that purchasing is necessary for an unrestricted agent from the restricted comparison.

---

## 11  What does an unpredictable reading buy?

We now give both policies the same memory, equations and actuation rights. After integration, add independent Gaussian noise with standard deviation σ to angular velocity before the next decision. The change cannot be inferred from positions already observed. With this timing the observer’s pre-measurement error equals the newest innovation. The simulator checks the identity on live paths. Both policies pay initially. The refresh policy pays on all remaining stages whose readings can arrive before the horizon ends.

![Refresh minus observer with new velocity innovations](unseen.png)

A170.11 uses 30 independent evaluation blocks of 1,000 matched starts per cell and adjusts 40 contrasts. At σ=.60 rad/s, immediate Pendulum gains .56759 mean and 3.04541 in the lower decile. Immediate CartPole loses .14616 mean [−.17607, −.11626] but gains .58871 in the lower decile [.49147, .68595]. At σ=1.20 with delay, CartPole loses .08318 in mean and .10798 in the lower decile.

These are fixed-policy Monte Carlo intervals. The spread concerns simulation sampling, not trained-model uncertainty. The perturbation is artificial. Even in this construction the benefit of refreshing varies by delay and endpoint. These results supply no optimal cutoff for σ and do not imply that an adaptive policy trained on the original tasks would recover the gains.
