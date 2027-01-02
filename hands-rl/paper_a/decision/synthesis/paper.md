# When Does Reinforcement Learning Overpay for Information?

## Decision-aware measurement under uncertain dynamics

**Research manuscript · A171 · Simulation study**

### Abstract

A measurement is valuable only relative to what a controller can infer for free. We learn when to pay for velocity and test whether free observations can replace it.

We estimate a price-dependent action advantage by forcing both decisions on matched simulator draws. A terminal hinge accounts for fees that move trajectories into the worst decile. We average the advantage curves before solving for the purchase threshold. A local error bound connects estimation accuracy to excess loss. On two short stabilizers, at two delivery delays and 60 independent training draws per cell, the angle-aware version improves both mean and worst-decile net return over a calibrated cutoff grid. All 16 lower-decile comparisons with four references pass simultaneous inference. The grid comparison costs more in fees, and the improvement over risk-neutral learning can reverse in the mean.

Two challenges limit this result. Lower gravity reverses one tail gain. More fundamentally, in noiseless simulation an observer can recover velocity after one paid reading. With that extra privilege a simple controller beats the learned gate on both endpoints. Adding an unpredictable innovation restores a reason to measure but yields opposite mean and tail preferences in CartPole. An auxiliary locomotion study separates calibration uncertainty from evaluation variability across PPO, SAC and TD3 motors.

### 1  Questions and scope

For net return R = −L − C with physical loss L and bill C, define overpayment relative to a reference as a higher expected bill and lower expected net return. We test how much protection risk weighting supplies against strong alternatives.

We separate learning (Sections 2–5), evaluation (6–7), and interface tests (8–19). On frozen Ant motors, local calibration improves both online endpoints over source transfer in three of four cells but fails to repay its cost over 200 starts. Holding tail membership fixed reverses six of twelve estimated signs. With three other PPO motors, reserving confirmation samples reduces orders, yet no adjusted comparison establishes an improvement over free refusal.

---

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

---

## 4  Experimental design and sequential development

The primary training tasks are short paid-velocity variants using the transition equations of Pendulum and CartPole. The motor is fixed. Each 16-stage episode starts near upright. Pendulum torque is −6 times angle minus twice delivered angular velocity, clipped to ±2. CartPole applies the sign of angle plus feedback from cart position and delivered velocities. A missing velocity contributes zero. After failure CartPole charges unit loss per remaining stage. A one-stage delay means the motor receives the previous sample. The request is charged immediately. These tasks differ from standard Gymnasium scoreboards.

### Learning and validation

Each candidate gets 147 batches of 256 trajectories, counting both forced branches and padded slots, or 602,112 slots. Allocate eight pairs per stage per batch. Train on independent uniform quotes from .01 to .20. The smoothed quantile uses weight 1/min(batch,10). The threshold grid runs from 0 to .60 at .005 spacing. Each method selects between two settings using mean plus half lower-decile return on 2,000 new nominal paths. Window options are 8 and 24. Fine search compares 16 time cutoffs by 16 price caps with 147 starts per schedule. Its two objectives are mean and mean plus half lower-decile return.

The main endpoints average three profile-specific means or worst-decile means on 2,000 fresh matched starts each. Profiles use nominal quotes [.01,.10], doubled quotes, or 1.6 times initial velocities. The two primary price ranges are inside training support. Triple prices remain diagnostic. Within each round we adjust two-sided paired t intervals across the prespecified contrasts using Bonferroni at family level .05. The independent units are training draws, not trajectories. Test streams and option selection vary with each draw. There is no correction across the adaptive research program.

### Development results

A170.3 used time and price only. Relative to averaging projected roots, smoothing gains first improved the worst decile by .00425 and .03213 across 30 draws per task. The Pendulum mean difference was unresolved. A170.4 added free absolute angle. The three bins use cut points .06/.16 radians on Pendulum and .02/.04 on CartPole. Add two pooled pseudo-pairs per eight pairs to every bin before smoothing. Relative to time only, tail gains were .00680 and .02798. Neither mean passed. An initial A170.4 run reused training seeds across batches. All its results were excluded before reseeding. The replacement checks 147 distinct collection summaries per block.

---

## 5  Does the tail improvement survive replication?

A170.5 retrained from scratch at known delays of zero and one on each task. Two blocks of 30 fresh draws per cell compare the same angle-aware curve update with four references. Both the grid and the learned policies are calibrated at the target delay. All comparisons include fees.

![Matched latency contrasts with simultaneous intervals](replication.png)

The angle-aware policy improved the lower decile in all 16 contrasts after adjustment. The four mean and four tail differences against the fine grid were positive. Their mean gains ranged from .02378 to .05786, with additional charges of .01232 to .03554. It bought better outcomes at a higher fee. Against equal-access averaging of noisy roots, the two Pendulum mean estimates were small and negative, with intervals spanning zero.

With delayed CartPole, risk weighting relative to the same angle method at λ = 0 cost .00604 mean return [−.00839, −.00370] for a tail improvement of .04139 [.03147, .05131]. These data contradict simultaneous superiority. Training for immediate delivery then transferring to delayed CartPole gave −.55548 compared with −.50046 when fitted to the lag. This last comparison is descriptive across independent training blocks. It cannot identify the effect of an unobserved lag change.

---

## 6  How stable is a calibrated policy comparison?

A different experiment asks how often uncertainty about a calibration algorithm comes from its interaction with evaluation trajectories. On Hopper, Walker2d and Ant we freeze three motors each for PPO, SAC and TD3. A custom 16-step reward combines clipped forward speed, a survival penalty, actuation effort and an invoice. Velocity arrives a step late, with absent velocity replaced by the training mean. Ant contact inputs are zero. These are short sensing experiments, not benchmark locomotion scores.

### An independent calibration axis

For each eligible purchase count, the two candidates exchange the priority of one pair of stages, computed from the two other tasks. High and low priority buy with probabilities .9 and .1. Transpose both the random quote and order coin on the swapped pair. Counts and bills now agree path by path. The construction requires exchangeable quotes and a gate independent of their values. It does not apply to the price-dependent policies in Sections 3–5.

Each calibration stream selects a schedule by mean plus worst-decile return across two prices. Uniform uses 40 paired paths per count. J30 uses a 20-pair pilot and jackknife variability to allocate 30–60 total pairs per count at average 40 by dynamic programming. H30 changes only the variability estimate. A variance-only allocation is also retained. We simulate both candidates independently of selection.

### Variance decomposition

Let Dᵢ be a vector of signed differences between the calibration decisions of two methods. Gⱼ records test endpoint gaps for the same M motor–count indices. Each cell Yᵢⱼ = DᵢᵀGⱼ/M. Within each axis the draws are iid and the two axes independent. Dependence among coordinates is unrestricted. With μ and Σ denoting means and covariances,

```
a = μGᵀ ΣD μG / M²     b = μDᵀ ΣG μD / M²
h = tr(ΣD ΣG) / M²
Var(mean over C × T) = a/C + b/T + h/(CT).
```

Expand each factor into its mean and centered deviation. Conditioning on either axis shows the two linear and one bilinear term are pairwise uncorrelated. Only an identical row and column contribute to the residual covariance. For C = T = n, crossing removes h(1/n − 1/n²) versus a diagonal with the same physics. This is a specialization of product-form Monte Carlo. The estimand uses a finite test-block tail, which can be biased for population CVaR.

---

## 7  What should an extra simulation buy?

With cost c per calibration block, t per test block and budget B, let x = cC/B. Substitution into the variance gives A/x + F/(1−x), with A = ac/B + hct/B² and F = bt/B + hct/B². When both are positive the minimizing share is √A/(√A+√F), by differentiation. We enumerate exact feasible integer allocations. This optimum needs unknown population moments.

![Interaction and out-of-stream allocation tests](axes.png)

### A170.1 and A170.2

For three additional Ant PPO motors, twelve new calibration blocks of 60 pairs crossed with twelve independent 200-pair tests gave J30 minus uniform tail +.00285. There were 77 positive and 67 negative cells. Two-way bootstrap limits were −.00622 to +.01257. The six-comparison training-seed interval was −.00852 to +.01422. The empirical row, column and interaction shares were 40.2%, 2.8% and 57.0%. The corrected column component was negative, illustrating small-sample uncertainty.

Across the original nine motor cells we estimated the components from eight historical calibration and four historical test blocks per cell. With c = 60, t = 120 and B = 480, choose (2,3), (4,2) or (6,1) before fresh simulation. Evaluate against each new six-by-four empirical product law. This is a diagnostic under sampling with replacement. It does not repay the pilot expense.

Relative to (4,2), predicted allocation increased tail variance by 8.50% on average, with four improvements, two ties and three losses. The interaction changed no primary recommendation. In contrast, crossing the first four blocks reduced estimated variance by 24.82% relative to a diagonal. This is a precision gain for the contrast. Neither calculation changes deployed actions.

---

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

---

## 12  A budget test with a shared observer

A171.1 takes the preceding counterexample into Hopper-v5 physics. The frozen motor sees five free positions, omitting horizontal root position. We learn a ridge predictor of six clipped velocities from current and previous positions, their differences, previous command and a first-stage flag. A second predictor may also use a paid velocity from one stage earlier. Immediate delivery reveals velocity directly. Every schedule has these same rights. At each new stage we optionally perturb three leg velocities after integration with independent Gaussian noise of standard deviation .20 rad/s. Rewards follow Section 6. This 16-step protocol differs from the standard benchmark.

### What is a remaining reading worth?

Let a(q,v) be the fixed motor, v the true clipped velocity, and u and w the free and paid estimates. Predict the reduction in squared motor error

```
Z = ‖a(q,u) − a(q,v)‖² − ‖a(q,w) − a(q,v)‖².
```

For a lag, evaluate this label at the next teacher step, but predict it from pre-order features only. Fit by ridge with feature magnitudes and stage indicators. The ablation substitutes squared velocity error. For k remaining readings and stage-specific score distribution Sₜ, set Wₜ(0)=0 and

```
Wₜ(k) = E max{ Wₜ₊₁(k), Sₜ + Wₜ₊₁(k−1) }.
```

Force an order if all remaining eligible slots are needed. Otherwise buy when the predicted gain exceeds the continuation difference. This recursion is exact for independent exogenous scores and additive rewards. Real purchases change future states, and action fidelity is a surrogate. If the approximated difference between ordering and waiting is uniformly within ε of the true optimal action gap on a sufficient history including the quota, a wrong choice loses at most ε in one-step optimal value. Telescoping over the horizon gives at most 16ε expected loss. We have no estimate of this ε or corresponding tail certificate.

Nine source policies span PPO, SAC and TD3. Per motor use 320 training starts for imputation, 120 for action labels and 100 for grid validation per condition. The teacher randomly uses full or zero velocity. Fit each condition separately. Baselines additionally evaluate 16 schedules per validation start. Twelve previously archived PPO motors are excluded from all fitting and selection. They have appeared in earlier work. No motor is retrained.

---

## 13  Does timing beat the right to decline?

The held-out evaluation uses 300 common starts per motor in each cell. We select the best of eight fixed four-order schedules and separately the best of eight evenly spaced counts by validation mean plus lower-decile return. We also compare the velocity score recursion and the four largest mean action-score stages. Nominal price is .055. The four-order bill is .22. The flexible grid chose zero in every condition.

![Action-aware scheduling and the refusal option on held-out Hopper motors](hopper_budget.png)

All 24 intervals against the three matched-quota references span zero. All eight against flexible counts favor the reference after Bonferroni adjustment over 32 paired comparisons. Against refreshing at every eligible stage, the adaptive rule gains .606 to .664 in mean. Against the flexible grid it loses .222 to .232. After removing the bill the latter mean differences range from −.0118 to −.0023, with adjusted intervals crossing zero.

For a fixed count k and price c, a return endpoint that shifts with deterministic cash satisfies ΔR(c) = ΔR(0) − kc against no purchase. This applies to the mean and worst-decile mean separately. Repricing to .165 reduces both contrasts by exactly .44 for four orders and leaves equal-count contrasts unchanged. This identity need not hold after retraining or for state-dependent invoices.

The same offline estimator is available to all, including the zero-cost gate. Calibration is shared and not free. Replacing withheld velocities with a sentinel left 28,800 held-out replay trajectories unchanged. Historical controllers, one observer fit per condition, short horizons and a surrogate action score limit generalization. This study cannot establish that velocity is unnecessary.

Related scheduling work includes [Bellinger et al., 2023 workshop code](https://github.com/cbellinger27/Learning-when-to-observe) and [Kang and Yun, 9 December 2026 preprint](https://arxiv.org/abs/2612.14359) on cooperative sensing. Our test isolates an abstention option under common imputation rights.

---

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

---

## 15  The purchase rule did not transfer

Nine DVA motors supplied calibration paths. For each of nine distinct earlier motors, exclude every source with the same training seed. Each fold uses two seeds from each of PPO, SAC and TD3. Use 240 randomized teacher starts per source to learn the observer. In each delay condition, use 120 starts per included motor for paired labels and 60 for selection. All learned rules choose between two ridge penalties using mean plus lower-decile return. The full grid selects a stage or refusal on those same starts. No target outcomes enter selection.

![Walker2d conditional net returns by reference and delivery condition](walker_stop.png)

At .055, with 400 new starts per motor and condition, immediate delivery beats greedy but one-step delay reverses the sign. The clean immediate mean differences are +.0417 for PPO, −.0152 for SAC and +.5539 for TD3. Only four individual motors improve, with three ties. Intervals use 20,000 paired resamples within each fixed motor with Bonferroni adjustment over 24 contrasts. They exclude uncertainty about learning new motors or fitting new observers.

Both endpoints favor the full grid and refusal throughout. The rule buys on 95.4% to 99.3% of starts. In the clean immediate cell only 527 of 3,482 orders repay their price on matched paths. Source validation gives +.12006 over refusal but the target gives −.05892. This descriptive gap confounds model transfer with validation selection. At .005, refitting on the same bank still loses to refusal on every mean.

Shock conditions add independent N(0,.40²) impulses to six joint velocities after each integration before the next decision. The result concerns the one-order interface. New motion policies were not trained.

---

## 16  How much is local calibration worth?

The Walker2d rule often purchased despite the right to refuse. A171.3 keeps the score in Section 14 and asks whether tuning the decision threshold on a new motor repays its own bill. Ant uses 13 free positions without horizontal root translations. Contact inputs are fixed at zero. An observer predicts 14 velocities from consecutive frames and the previous action. A single order replaces the estimate immediately or informs a predictor one stage later. Receipts expire after use. We use the 16-stage score in Section 6, with optional independent Gaussian shocks of standard deviation .40 on eight hinge rates before stages 1–15.

### Selection and the cost of changing the tail

Let X be net return without an order and G the matched gain of a rule. For integrable returns define C as the lower tenth mean. The risk envelope gives

```
C(X) = min E[wX]  over  0 ≤ w ≤ 10, E[w] = 1.
C(G) ≤ C(X+G) − C(X) ≤ E[wₓ G],  wₓ minimizes E[wX].
```

The first inequality minimizes the two terms separately. The second evaluates the new policy at the old minimizer. With Y = X+G and lower quantile q of Y, the overstatement equals E[(wₓ−wᵧ)(Y−q)] since both weights integrate to one. Only changes in tail membership matter away from ties. For groups of mass .1, .1 and .8 take X = (0,1,10) and G = (2,−3,0). The old tail suggests +2, yet its replacement gives −2. We therefore rerank complete returns for each candidate, maximizing the smaller of mean and tail improvement over refusal. Refusal wins ties at zero. This is finite selection over policies proposed by a surrogate Bellman recursion. It does not solve dynamic CVaR control.

### A testable deployment boundary

For m = 16 or 15 eligible times, compare m first-crossing thresholds plus refusal with m fixed times plus refusal. Thresholds are zero and the m−1 interior quantiles at multiples of 1/m of the maximum predicted advantage per source path. Both menus use the same 60 local calibration starts with all counterfactual orders. Against a rule with no local cost, let d be the smaller online endpoint gain. Charging c for each order shifts both gains by exactly −60mc/V at deployment volume V. Strict joint benefit requires d > 0 and V > 60mc/d. The charge cancels against an equally billed grid. This boundary holds for a fixed rule and an additive, uniformly amortized bill. It excludes compute and source data costs.

---

## 17  Calibration rarely pays for itself on Ant

We fit on six of nine DVA motors per fold, excluding the target seed across PPO, SAC and TD3. Per included motor we use 160 teacher starts, 80 paired starts to fit the score and 40 to choose the source threshold. Nine other archived motors supplied 60 local starts each per lag, then 200 new starts per condition. The gate orders at the first strict crossing. The grid chooses one purchase time or refusal. We froze all choices before testing. Bars are paired percentile intervals from 20,000 within-motor resamples, Bonferroni adjusted over 24 comparisons. They condition on the fitted policies.

![Conditional mean and tail gains with and without amortized calibration fees](ant_bill.png)

At price .055 the local rule buys on 21–43% of starts. Against source transfer both online point estimates rise in three cells. The estimated volumes needed to recover local bills are 1,393 starts for immediate delivery with shocks, 926 for clean delayed delivery and 2,131 for delayed delivery with shocks. In the remaining cell both online gains are negative. These are point estimates, without uncertainty guarantees.

All eight billed contrasts against refusal have negative upper limits. All eight grid intervals include zero. Even without the local bill, mean return trails refusal in every cell. Reselecting both menus at .005 and .165 preserves that last result. Local selection beats shuffled labels on both endpoints in three cells but loses on both with clean immediate delivery. Dropping odd stages from the grid does not change either delayed result.

**Tail substitution.** Holding each reference's tail fixed flips six of twelve online point estimates. For clean immediate delivery against the grid, 32.2% of tail starts change. The apparent +.351 becomes −.201. The identity in Section 16 accounts for the entire .552 gap. This diagnostic uses the same paths as the primary test.

---

## 18  Which calibration risks reach deployment?

Suppose a laboratory draws a calibration sample P, chooses a sensing rule and uses it for 200 starts. Let B(P) count calibration orders, N count online orders, and U denote physical return. A randomly selected deployment episode has score Y = U − cZ with Z = N + B(P)/200. Conditional risk answers a question about a particular calibration. A user assigned a system before calibration faces the mixture.

### Two orders of aggregation

For a fixed motor, write hₚ(q) = q − 10 E[(q−Y)₊ | P=p]. The best q is a conditional lower decile. Let q* be a lower decile of the mixture. The gap between averaging the conditional tails and taking the tail after mixing is

```
E[max hₚ(q)] − max E[hₚ(q)] = E[max hₚ(q) − hₚ(q*)] ≥ 0.
```

Equality requires a shared maximizing threshold almost surely. Two equally likely calibrations giving constant returns 0 and 2 have average conditional tail 1 and mixture tail 0. This elementary identity distinguishes the estimands. We use the same test starts for each panel so that random resets alone cannot create a gap for a constant policy and invoice.

### A two-stage test

Three archived PPO motors trained for 600,064 steps each were absent from Section 17. They are fragile in standard Ant (Study A169.11). We freeze both the motors and the A171.3 observer and score. For each motor and delay, draw 24 clean panels. At stages 0, 4, 8 and 12, simulate four orders separately on ten starts. These 40 labels suffice to compare refusal, four static times and four first-crossing rules on this grid. Nominate the rule with the largest smaller gain in mean and lower tenth against refusal. Retain a nonzero nominee only if both gains are strictly positive on 20 fresh starts. Bill all actual confirmation orders, including failures.

One comparator spends 60 readings on 15 starts at all four times. Another uses the same two-stage rule with static times only. Both allow refusal. We also compare never measuring. A pilot tail uses only one observation, which can make both nomination and confirmation unstable.

---

## 19  Confirmation mostly suppresses orders

Confirmation retained 6 of 35 immediate nominees and 7 of 35 delayed nominees. At price .055 the mean rose by .0101 to .0417 versus the single batch, while the clean delayed tail fell by .0199. Across the two delays and two shock settings, no primary interval was strictly positive. Three mean intervals against refusal were strictly negative.

![Confirmation net of calibration and online charges versus three alternatives](panel_gain.png)

Each motor contributes 24 calibration samples crossed with 200 evaluation starts per condition. We independently resample both axes with replacement, sharing indices across methods. Bars show 10,000-draw percentile intervals with a Bonferroni adjustment over 24 contrasts. These are approximate, conditional on the three motors. Dense pilot selection costs 160 or 150 readings. Against refusal with clean immediate delivery, its average conditional tail advantage of +.00751 becomes −.00191 after mixing.

### Post-test diagnostics

Hold the .055 decisions fixed. Against refusal, joint improvement requires both mean and lower-tail gains to exceed zero. For confirmation each decreases with c since Z ≥ .2. The tail is a minimum of affine functions of c by Section 16. Solving for the first zero and checking its active tail weights gives a price ceiling of .00878 for clean immediate delivery. In the other cells at least one physical gain is nonpositive at zero price.

Randomly keeping the same number of nominees per motor with identical calibration bills narrows confirmation's mean advantage to .00047–.00205. The tail difference changes sign across cells. This comparison isolates which nominations survive, conditional on their number. It does not fix the online order rate.

---

## 20  Interpretation and relation to prior work

Active sensing with paid observations and a state estimator predates this study [1]. Delayed consequences have a formal treatment in active measuring [2]. Our delivery lag differs from a generic delayed negative effect. Rollout action comparisons [3], static CVaR Bellman methods [4] and product-form estimators [5] are established. Recent work on tail-influence sampling [6] addresses evaluation of a fixed policy. Our distinction is the surrounding calibration decision, which may itself change when the simulated paths change.

Cooperative agents already separate actions and sensing [9]. Resource-constrained arm selection [10] and selection under drift [11] address different sampling models. Our calibration draws are stationary. Better calibration precision need not improve decisions. An observer can erase a reason to buy. Under innovations, receipt can help physical control yet fail to recover the bill. Our identities apply standard risk formulas to these comparisons. They do not establish a new general RL algorithm.

### Reproducibility and limitations

Plans were recorded locally, not externally preregistered. The accompanying report includes plans, outcomes, corrections, contrasts and exclusions. Crossed bootstrap intervals are descriptive [7]. Following the caution of [8], we distinguish streams, training draws and matched starts. In the main training studies draws are vectorized random slices. All methods share the simulator within a comparison. Two stabilizers and three motors per original locomotion cell limit inference. A171 tests transfer on Hopper, Walker2d and Ant. No hardware or cross-engine claim is made.

Further confirmation requires an untouched task with latent process noise, a matched recurrent baseline, new controllers and independent calibration repeats.

### Selected references

1. [Active Measure Reinforcement Learning for Observation Cost Minimization](https://arxiv.org/abs/2005.12697)
2. [Gao et al. Active Measuring in Reinforcement Learning With Delayed Negative Effects. AISTATS 2026](https://proceedings.mlr.press/v300/gao26d.html)
3. [Rollout Sampling Approximate Policy Iteration](https://arxiv.org/abs/0805.2027)
4. [Reward Redistribution for CVaR MDPs using a Bellman Operator on L-infinity. ICML 2026](https://proceedings.mlr.press/v306/muni26a.html)
5. [Kuntz et al. Product-form estimators. Statistics and Computing](https://doi.org/10.1007/s11222-021-10069-9)
6. [Tail-Influence Sampling for CVaR Policy Evaluation. Preprint, 2026](https://arxiv.org/abs/2609.38096)
7. [Owen. The pigeonhole bootstrap. Annals of Applied Statistics](https://doi.org/10.1214/07-AOAS122)
8. [Agarwal et al. Deep Reinforcement Learning at the Edge of the Statistical Precipice. NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)
9. [Kang and Yun. Adaptive Sensing for Cooperative Multi-Agent Reinforcement Learning. Preprint, December 2026](https://arxiv.org/abs/2612.14359)
10. [Li and Cheung. Best Arm Identification with Resource Constraints. AISTATS 2024](https://proceedings.mlr.press/v238/li24c.html)
11. [Baby et al. Fixed-Budget Target-Time Best-Arm Identification in Temporally Evolving Bandits. arXiv, December 2026](https://arxiv.org/abs/2612.45596)
