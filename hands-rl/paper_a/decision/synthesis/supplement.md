# When Does Reinforcement Learning Overpay for Information?

## Decision-Aware Policy Optimization under Uncertain Dynamics

**Research manuscript · A169 · nineteen sequential simulation studies**

### Abstract

A sensor can improve physical control while reducing net return. We test how much of this gap is attributable to optimization, how a controller can learn when to buy a reading and how reference policies behave outside the training price range. We separate the effect of a known fee in an action-value critic from a randomized estimate of a delivered reading's benefit.

In fractional disturbance cancellation, increasing update density helped SAC, whereas the tested temperature contrast did not establish higher spending. Explicit fee subtraction aided one TD3 comparison but did not close the gap to a simple rule. On two paid-velocity stabilizers, a delivery-based actor penalty repeatedly beat standard SAC but lost to different elementary schedules. A stage-specific price threshold learned from randomized receipts improved mean net return over a budget-matched time and price search on both systems. The improvement depended on the extension of the comparator beyond training prices. On Pendulum, one observationally equivalent continuation accounted for about 78% of the apparent gain. The remaining differences were positive on both systems, but lower-decile returns were worse.

Across nine locomotion comparisons, no hybrid established a joint mean and tail win. With fixed grid support, one of four stabilizer settings passed both endpoints against both controls, at higher spending. After capping futile final purchases, transferred timing lost on both endpoints to two tuned rules on all 12 held-out Hopper PPO motors. The variance correction showed no reliable gain at a matched floor. An Ant PPO tail gain reversed on fresh test paths with unchanged calibration decisions.

### Contribution and limits

We link three questions formerly studied separately: the effective lifetime of a reading, its influence on learning, and the interpretation of comparator-dependent gains. The main result is a testable distinction between learning a useful value of information and beating a particular reference. We distinguish threshold learning from neural sensor training. All results are from simulation. This is a working paper without external replication or peer review.

---

## What would count as overpayment?

An agent pays a fee C and incurs a non-fee loss L. Define J = −E[L+C] and use a fixed reference r with the same action privileges. Extra spending ΔC = E[Cπ−Cr] buys a non-fee gain G = E[Lr−Lπ]. The net shortfall O = ΔC−G = Jr−Jπ is an accounting identity. We call a policy an overpayer relative to r if both ΔC and O are positive. If G is negative the policy also controls worse. This diagnostic depends on the chosen reference and its tuning budget. It is not a new information-theoretic quantity.

### Three empirical questions

1. Does entropy cause excessive buying, or do sparse gradient updates leave an undertrained comparator?
2. Does learning the full action value waste capacity on a known fee, and can a decision penalty close the gap to a simple rule?
3. If the controller receives a sensor reading only after a randomized purchase, can observed delivery identify where that reading is worth its price?

### Earlier evidence and scope

The earlier A157 policy saved 82.72% of readings relative to a fixed early purchase but beat a matched greedy comparator in only 6 of 30 draws. In A159, adding refusal to the comparator reduced the mean advantage to .000341 with a negative adjusted lower bound. A161 found a tracking gain without ever selecting the proposed critic. These checks motivated a separation between algorithm changes and selection budgets. Their outcomes are not pooled with the new draws.

Related work addresses [costly observations](https://arxiv.org/abs/2005.12697), [active measuring](https://arxiv.org/abs/2303.08271) and [residual control](https://arxiv.org/abs/1812.03201). Our empirical question concerns the gap between within-optimizer gains and performance against a simpler purchasing rule. We claim neither priority for active sensing nor a general solution of a partially observed control problem.

---

## Two mechanisms behind the same bill

### A boundary effect in a one-stage model

For x′ = ax + σ(z − uy), suppose z and y are zero-mean, unit-variance, correlated innovations with correlation ρ, and u lies in [0,1]. Ignoring clipping, the expected loss E[x′² + cu] is a constant plus σ²(u−m)², where m = ρ − c/(2σ²). The risk-neutral optimum is m clipped to [0,1]. This is a one-stage model of effort in a fixed feedback law.

**Proposition.** If σ > 0 and m ≤ 0, the entropy-regularized optimum over continuous densities has expected spending strictly increasing with positive temperature α for c > 0. When m ≥ 1 it decreases for c > 0.

**Argument.** Write f(u) = σ²(u−m)². The minimizer of E[f] − αH is proportional to exp(−f/α), by nonnegativity of KL divergence from that density. Differentiating the normalized integral on the compact interval yields

```
d Eα[cu] / dα = c Covα(u, f(u)) / α².
```

For independent U,V, twice the covariance is E[(U−V)(f(U)−f(V))]. The sign is strict by monotonicity on the interval and positive density. In the first case every positive temperature incurs a strictly positive expected loss gap to zero effort. In the second, the unconstrained condition may be physically unattainable for positive prices and correlation bounded by one. It describes the general quadratic boundary.

### Why extrapolation is dangerous

The theorem concerns samples from a Gibbs density. A trained SAC network need not represent this density. Our main evaluations execute the squashed location without exploration. Distribution shift, long-horizon effects, clipping, and optimizer error separate the two estimands. A change in deterministic test spending is not a direct test of the proposition.

---

## Estimating control benefit without paying twice

### Known fee subtraction

For off-policy methods with scalar squashed action a, let u = (1+a)/2. Compare a net critic with Qθ(s,a) = Fθ(s,a) − c(s)u. Use Qθ everywhere, including the actor gradient and target bootstrap. The observed reward already includes the realized fee. In the temporal-difference residual the immediate fee cancels exactly against the subtraction on the prediction side. The continuation still contains future fees. At fixed state, ∂Q/∂a = ∂F/∂a − c/2. No fee is deducted twice. This changes the parameterization and gradient inductive bias, not the underlying objective.

### Learning from actual receipt

In a separate setting let p be the purchase probability and D a Bernoulli draw made after p. Let Y be discounted loss to go excluding the current fee but including later purchases. Conditional on the recorded history and p, let B = E[Y | D=0] − E[Y | D=1]. The assignment coin is independent of potential trajectories given this history. Therefore

```
E[(p−D)Y | history,p] = p(1−p) B.
```

Expanding the two outcomes proves the identity. We regress this score onto ten visible features φ by solving (Σ p(1−p) φφᵀ + 4I)β = Σ φ(p−D)Y. Use live rows with .05 < p < .95. Smooth batch coefficients with weight .1 after initialization. Fit on current rollouts and freeze the estimate during actor updates.

The auxiliary objective subtracts λ times the mean of pθ clip(φᵀβ−c, −.3, .3), where pθ uses the deterministic actor output. We compare λ = 0, .25 and 1. The fee is subtracted from estimated benefit, not from the logged reward again. This penalty changes the gradient. It is a biased surrogate. Previous orders enter future observations, so the receipt contrast need not equal the full derivative with respect to p. This distinction limits any policy-improvement claim. See also [residualized effect estimation](https://arxiv.org/abs/1712.04912).

---

## Effort control: the cost of too few updates

In the four-stage A165 environment, a fractional reading offsets a disturbance through a fixed feedback law. Nominal volatility is .12+.48|v| and conditional signal correlation is .2+.8w. The simulator also tests abrupt volatility, degraded signals, reversed warnings, delayed effort, higher persistence and asymmetric inventory cost. These are seven regimes of one model. A previously tested rule clips .5|v|w to [0,1].

### R1 · Temperature and update density

Train 160 SAC networks with an actor penalty fixed at .5 and learning rate .002. Use ten paired draws at each of eight temperatures for each density. The two budgets share initial weights, environment paths and the first four update draws per collection. Scores use 2,000 deterministic-policy episodes per condition. Raising temperature from .005 to .04 changed fees by +.00383 [−.06267, .07033] at four updates and −.07592 [−.30134, .14951] at twelve. Neither supports a universal increase.

![Temperature and deployment price](temperature.png)

At α=.04, raising critic updates from 588 to 1,764 per fit gained .15104 [.06006, .24203] across ten pairs. The density-by-temperature interval included zero. All sixteen neural sample means were below the fixed rule. Price was varied only at deployment in the right panel. The lowest two prices extrapolate beyond the training range. More updates cost more compute.

---

## Separating the fee in twin critics

### R2 · Factorial replication with fresh draws

For each of SAC and TD3, cross fee separation with a local actor penalty. All cells use twelve critic updates per batch and 20 paired draws. Two learning rates (.0007, .002) per cell compete on nominal validation. The rule chooses k in {.5,1} for clip(k|v|w,0,1). Validate each candidate on 3,000 paths and test on 3,000 new paths per regime. The actor penalty follows A166: fit a quadratic in effort, gate positive curvature above .01 and penalize estimated regret with weight .5 divided by one plus recent error.

| Change in mean net return | SAC | TD3 |
|---|---|---|
| Separate fee vs plain | .00434 [−.00802, .01671] | .02769 [−.00117, .05655] |
| Add separation to penalty | .00241 [−.00696, .01178] | .02244 [.00500, .03988] |
| Both vs rule | −.11155 [−.12992, −.09318] | −.11334 [−.13569, −.09099] |

### Decomposition

Both combined variants lost to the rule in every paired average. SAC spent .24805 more to save .13650 in non-fee cost. TD3 spent .23487 more to save .12153. Their worst-decile returns were descriptively better by .17502 and .09018. Optimizing net return and protecting the lower tail can select different policies.

This is evidence of overpayment relative to a particular rule. Fee separation helps TD3 under one configuration. We did not establish a difference between optimizer effects merely because only one interval excluded zero. PPO uses a state-value baseline; this action-value substitution was not applied to it.

---

## Moving to a sensor that can actually be withheld

R3 and R4 use the equations of Gymnasium Pendulum-v1 and CartPole-v1. We changed the starts, feedback, costs and horizon to study measurement. These results do not report the original benchmark scores. A fresh policy is trained on each system. No weights transfer between systems.

### Observation contract

Before ordering, the network sees four times cart position and its magnitude (zero for Pendulum), three times pole angle and its magnitude, previous order probability, current price and remaining horizon fraction. It sees no velocities or current receipt. A fresh independent coin grants the fixed controller current velocity with probability p. It pays the fee only upon delivery. The order affects future decisions through the recorded probability. Past receipts are not explicitly stored.

The horizon is 16. Angles and velocities start uniformly on symmetric intervals. Pendulum uses radii .3 and 1. Command torque is clipped to ±2 from −6θ−2Dω. Loss is wrapped angle squared plus .1ω² and .001 torque squared before transition. Cart starts with position, speed and angle radii .05 and angular speed radius .65. Choose right when θ+.22Dω+.015x+.025Dv>0. Post-step loss is 8θ²+.02ω²+.02x². Subsequent failed slots cost one, with no fee. These slots count toward the fixed budget.

Price is uniform on [.01,.10]. Test regimes are nominal, double price and 1.6 times the initial angular speed range. The common controller has no learned motor action. Gymnasium 1.4.0 one-step comparisons against 2,000 states per system bounded observed CUDA errors by 3.0×10⁻⁶ and 2.0×10⁻⁷. This checks transitions and the Pendulum base cost, not the value of the new objective.

---

## Receipt-based learning: a stronger reference changes the result

### R3 · Screening across optimizers

In each system, independently train 20 paired draws with two learning rates per method. Compare the full delivery penalty to the same unregularized optimizer, an exact duplicate control, a quarter-strength penalty and a constant selected from never or always. The duplicate reproduces the reference within numerical tolerance. Each option gets 2,000 validation paths and each setting 2,000 test paths. The following entries are paired mean differences with simultaneous intervals for the 12 contrasts.

| Task and optimizer | Full minus ordinary | Full minus constant |
|---|---|---|
| Pendulum PPO | .093 [.066,.120] | .633 [.591,.674] |
| Pendulum SAC | .344 [.254,.433] | .395 [.293,.498] |
| Pendulum TD3 | .256 [.107,.404] | −.057 [−.343,.229] |
| CartPole PPO | .00155 [−.00023,.00333] | .206 [.201,.210] |
| CartPole SAC | .098 [.081,.115] | .081 [.063,.098] |
| CartPole TD3 | .067 [.032,.102] | .014 [−.023,.051] |

### R4 · Replication on new SAC draws

SAC passed both original contrasts in both systems. Repeat with 30 fresh paired draws per system. A sham arm substitutes an independent coin in the score while retaining real delivery and billing. A cost-only arm sets estimated benefit to zero. Early rules buy for four or eight steps. Price rules buy below .035 or .065. All families have two validation candidates.

The full actor beat standard SAC by .3641 [.2874,.4408] and .0983 [.0877,.1090] respectively. It also beat sham and cost-only variants. However, Pendulum lost .4276 to early buying and CartPole lost .0926 to price gating. Both losses occurred in all 30 pairs. The empirical case for the receipt score survives this check. A general claim of schedule superiority does not.

---

## Learning a reservation price

In R5–R7 the controller buys a reading if c is below its estimated benefit. T uses only the stage to estimate benefit. TS also uses a constant, scaled absolute angle, its square, scaled absolute cart position and their product. Prices are observed before buying. No previous order probabilities are inputs to these policies. The continuation depends on delivery, subsequent observations and the stage, with no shared budget.

### Identification and a price-error bound

Take a fixed continuation and a pre-price history h. Assume current price is independent of the latent state and future innovations conditional on h and affects dynamics only through receipt. Write B(h) for expected discounted loss saved by receiving the reading, excluding its current fee. Comparing the two actions gives a threshold B. For an estimate b, excess loss conditional on h is

```
R(h) = ∫ between b and B |c − B| f(c | h) dc
     ≤ M(h) (b − B)² / 2,     if f(c | h) ≤ M(h).
```

Integrate the distance over the interval of disagreement, intersected with price support. The inequality becomes equality for a uniform price density with both thresholds inside support. This is a one-decision comparison holding future behavior fixed. A global bound would need errors against optimal continuation values at histories visited by the learned policy. Our estimates are policy-dependent.

### Estimation

On 147 batches of 256 episodes per option, explore by flipping the proposed purchase with probability .15 or .30. With equal overlap p(1−p) for either proposal, regress (p−D)(Y−b₀)/[p(1−p)] onto features, separately at each stage. Y includes the remaining undiscounted loss but excludes the current fee. The baseline b₀ is the opposite half-batch mean at the same stage. Fit live slots by ridge with penalty 3. Average coefficients with gain 1/min(batch number,24). The time-only estimator is a scalar per stage. These are fitted policy updates using rollout feedback. Neither unbiased estimation of the optimal threshold nor monotone improvement follows.

---

## Which state variables are worth using?

### R5 · Time versus state

Train T and TS on 30 fresh paired draws per task. Retain the two R4 full SAC candidates per draw with frozen weights and reselect on new validation paths. Include the earlier two time and two price options. Equal validation count does not imply new SAC training. The TS alternative beat frozen SAC by .3986 on Pendulum and .1605 on CartPole. Relative to T, TS lost .04608 [−.06345,−.02870] on Pendulum and gained .00598 [.00454,.00741] on CartPole.

The T policy beat the previously stronger rule by .01106 [.00319,.01894] on Pendulum and .06136 [.05949,.06323] on CartPole. Its Pendulum tail declined .10016. These results motivated a stronger reference.

### R6 · Spending the full budget on rule search

Search 16 stopping times crossed with eight equally spaced price caps ending at .10. Each candidate gets 294 episodes. The 128 candidates consume 602,112 simulation slots per option, matching each threshold learner. Independent search options optimize either mean return or mean plus .1 lower-decile return; validation selects between them. Grid candidates share paths within an option. There are 30 new paired draws per system.

T beat the selected grid by .06141 [.05391,.06891] on Pendulum and .00768 [.00580,.00956] on CartPole. TS minus T again changed sign across tasks. A post hoc audit revealed that every selected Pendulum gate reached the training ceiling. Extending only that gate to accept any price shrank the first gain to .01049 on the same paths. No CartPole winner used this cap. This diagnostic motivated an independent confirmation.

### What is identified?

For any two policies equal on the support of every training price history, induction over transitions gives identical distributions of observed training trajectories. At a shifted price outside support their actions may differ. No statistic of those training paths distinguishes these extensions without assumptions. The choice matters even for fully specified deterministic schedules.

---

## R7 · An independent check of rule continuation

Draw 30 fresh paired replicas per system. Train once with prices uniform on [.01,.10] and once on [.01,.20], sharing the underlying uniforms. Double the grid spacing in the broad condition to cover its new support. Validation remains nominal. An extended rule accepts all prices before its stopping time when its learned price cap hits the training maximum. Otherwise it is identical to the finite rule.

![Differences in net return](support.png)

| T minus extended rule | Nominal training | Broad training |
|---|---|---|
| Pendulum | .01426 [.00832,.02020] | .01991 [.01187,.02796] |
| CartPole | .00685 [.00504,.00867] | .02498 [.02242,.02754] |

The extension gained .05158 [.04950,.05366] in Pendulum. It changed nothing in CartPole because no selected nominal gate hit the ceiling. The zero effect there is a mechanical tie. For Pendulum, .05158 of the original .06583 difference (78.3%) arose from this choice. The ratio is descriptive. Under broad training the finite and extended comparators coincide on the primary test range.

The change in the T advantage was .00566 [−.00220,.01351] and .01813 [.01542,.02084]. Expanding price support also changes search resolution. On CartPole the broader T policy itself lost .00371 and the extended rule lost .02184. The relative gain should not be attributed to better absolute control.

---

## Net return, fees and risk must be read together

![Finite and extended schedules](prices.png)

Under nominal training, relative to the extended comparator, T saved .01478 in fees on Pendulum and .02150 on CartPole. Mean net gains were smaller than savings, so non-fee losses increased by approximately .00052 and .01464. Both lower-decile differences were negative (−.09914 and −.01376). Broad training gave respective tail differences of −.01805 and −.02966. These tail estimates are descriptive. No safety or noninferiority guarantee follows.

### Where the conclusion stops

Triple prices are exploratory and excluded from the primary average. The four-stage effort task and the two stabilization tasks have different objectives. No pooled raw score across systems is meaningful. Receipt estimates depend on random assignment and sufficient overlap. Hard gating and short horizons can mask delayed losses. Our controllers expose velocity only to a fixed feedback law. We have not trained end-to-end locomotion, transferred the policy without retraining or demonstrated sim-to-real performance.

Future comparisons should preserve grid resolution as support expands, evaluate richer schedules with the same simulator budget, vary sensor latency and reliability separately, and predefine a lower-tail margin. The ORCA contact work remains an independent line of investigation.

---

## Experimental record and related work

Every round has its own local plan, training code hash and review. Later rounds use earlier findings to refine hypotheses. The plans were not externally registered. Two-sided paired Student intervals protect family error .05 by Bonferroni within each round (6, 6, 12, 10, 10, 6 and 8 tests). There is no global adjustment for adaptive research over seven rounds. Training draws within a vectorized run have different initial slices with shared randomness across comparisons. Common test paths reduce variance. Episodes, task settings and hyperparameter candidates are not training replicas.

Networks have two 32-unit SiLU layers. [PPO](https://arxiv.org/abs/1707.06347) uses three passes, clip .2 and GAE .95. [SAC](https://proceedings.mlr.press/v80/haarnoja18b.html) uses learned scale and fixed temperature within a cell. [TD3](https://proceedings.mlr.press/v80/fujimoto18a.html) delays actor updates by two. Neural discount is .97; evaluation is undiscounted. Each neural fit receives 147 batches of 4,096 slots. R3–R4 use four off-policy updates per batch. Use mean plus .1 mean of the worst decile on validation except where explicitly fixed. Cost and tail summaries average regime-specific values.

### Scope relative to recent work

[Active measuring with delayed negative effects](https://arxiv.org/abs/2510.14315) considers consequences of measurements on future outcomes. The [April 2026 preprint on intermittent information](https://arxiv.org/abs/2604.13255) addresses dynamic regret under limited updates. [A December 2026 Sensors study](https://doi.org/10.3390/s26247806) separates sensor requests from reconstruction quality. Our focus is the price support of reference rules and the gap between delivery, control and net utility. We do not establish novelty by the size of the evaluation.

See [Agarwal et al.](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html) for uncertainty in RL evaluation. Reproduction instructions, data tables, all exclusions and held-out comparisons accompany the manuscript in the synthesis directory.

---

## A169 · Pricing a measurement in the loss tail

An increase in average return need not protect bad trajectories. For episode loss L and tail mass β=.10, use the upper tail of losses, equivalently the negative lower tail of returns. Our objective mixes mean loss and static CVaR with weight λ.

```
Jλ(π) = minη E[(1−λ)L + λ{η + (L−η)₊ / β}].
Φη(z) = (1−λ)z + λ(z−η)₊ / β.
```

### A finite-horizon Bellman identity

For fixed η, let z track cumulative undiscounted loss and h the observation history. Put V_H(h,z)=0 and write ℓ for the next loss, including billed delivery. Then

```
V_t(h,z) = min_a E[ Φη(z+ℓ) − Φη(z)
                    + V_{t+1}(h′,z+ℓ) | h,z,a ].
```

Summing increments recovers Φη(L)−Φη(0). For a controller observing the augmented history the initial objective adds back Φη(0)+λη before minimization over η. Under partial observability the recursion requires a sufficient history or belief. Static CVaR is not obtained by applying a new CVaR to every one-step target. In particular, this identity is not a guarantee about an unaugmented neural critic.

### Relation to recent work

[Muni et al., ICML 2026](https://proceedings.mlr.press/v306/muni26a.html) develop a dense, contractive operator for static CVaR. [Predictive CVaR Q-learning, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a42c1a3dfbd802c699ab04322249b495-Abstract-Conference.html) derives a predictive tail recursion. Our finite-horizon telescoping argument is elementary. We use it to isolate how paying for a reading moves an episode across a loss threshold. We do not reproduce either paper's optimality guarantees.

---

## The fee can move a path into the tail

Let X₀ and X₁ denote total losses under no receipt and receipt, removing only the current fee. Both include the past and later charges. Hold future behavior and η fixed. The current quote c is independent of potential losses before the order. Define B = E[X₀−X₁], A = E[(X₀−η)₊−(X₁−η)₊]/β. The savings from delivery are

```
Gλ(c) = (1−λ)(B−c) + λ(A−Kη(c))
Kη(c) = E[(X₁+c−η)₊−(X₁−η)₊]/β
      = ∫₀ᶜ Pr(X₁ > η−s) ds / β.
```

The last equality integrates a hinge derivative, including mass at the boundary via one-sided derivatives. K is convex, nondecreasing and 1/β-Lipschitz. The risk charge includes paths newly crossing η, which a fixed surcharge based on initial tail membership misses. For λ<1 the gain decreases at least as fast as 1−λ. If gain estimates are uniformly accurate to ε, any clipped zero-crossing threshold differs from the true threshold by at most ε/(1−λ) on a shared price interval. This follows by comparing the sign at points farther than that distance. We have not certified ε for the fitted policies.

### Estimation and limitations

We estimate B and A using (p−D)/[p(1−p)] times centered outcomes with delivery probability p and indicator D. Estimate K from delivered trajectories weighted by D/p on 55 equally spaced prices from 0 to .54. Linear interpolation of an exact convex curve overestimates it; population interpolation error is at most .01/(4β) by the hinge form. This bound does not cover sampling error. Use the first 4,096 paths of the last 80 collections for η and centering, then 16,384 for effects. Coefficients pool stages separately over a changing training policy. The deployment rule is a surrogate, not a solution of the augmented Bellman equation.

---

## Three MuJoCo locomotion systems

We use Gymnasium 1.2.3 and MuJoCo 3.3.7 models for Hopper-v5, Walker2d-v5 and Ant-v5. Twenty-seven fixed motor controllers come from A159, one per system, algorithm and seed (38100–38102). We train 27 new sensor policies. The motor weights do not change. No transfer of actors across systems is tested.

### Information and action contract

A purchase reveals current velocities to the motor network, otherwise their normalized values are zero. Ant contact inputs are fixed at physical zero. Positions are always available. The measurement network receives the first two position features after removing root translations, their vector norm and mean absolute value, squared first coordinate, price and remaining horizon fraction. It does not see velocity. The actor issues effort u in [0,1] with receipt probability .1+.8u. A receipt, not a request, triggers the fee. Prices are uniform on [.01,.18] during training.

Each decision advances four physics frames on Hopper and Walker2d, five on Ant. All 16 decisions advance physics even in unhealthy states. Utility is a quarter of forward speed clipped to [−4,4], less .01 times mean squared motor action, .5 per unhealthy state and the realized fee. Thus this short sensor benchmark differs from the standard return and termination rules. It does not measure learned gait quality. We verified 270 one-step transitions against the corresponding Gymnasium systems from matched states and actions.

### Collection

Each fresh sensor actor gets 602,112 decisions (147 batches of 256 trajectories), with three matched draws per system and algorithm. The actor and critic networks use two 32-unit SiLU layers. Learning rate is .002. PPO uses 441 full-batch passes. SAC has 588 actor updates; TD3 has 294. Standard neural learners optimize discounted reward (.97). A separate stage calibration uses complete undiscounted episodes. This is a deployment test on the same trained actors, not a separate risk-sensitive motor optimizer.

---

## What the risk comparison holds fixed

At each stage, mix 25% neural effort and 75% binary recommendation before the common probability map. The mean recommendation uses B>c. The risk recommendation uses positive G with λ=.5 and β=.1. Both use the same historical training paths, with stage-specific but state-marginal estimates. Quantile and threshold do not adapt during testing. No policy receives a free current velocity. We retain the original actor as a descriptive check.

### Comparators and uncertainty

For each trained pair, a rule family chooses never, always, first eight decisions or price below .095 on 200 nominal validation paths. Selection maximizes the average of the mean and the lower-decile mean. The rule receives additional validation choices. Fixed rule recommendations are subject to the same probability map. Draw 400 common episodes each at original, double and triple price, report mean and the average of the lowest 40 returns separately in each regime, then average these numbers. The resulting tail statistic differs from the CVaR of the pooled mixture.

Two-sided paired t intervals use three draws per cell and a Bonferroni family of 36 contrasts. A cell wins only if both endpoints improve over both the mean hybrid and the selected rule. Episode-level resampling cannot manufacture new training seeds. With two degrees of freedom the intervals are extremely sensitive to the assumptions. A directional count is not a claim of statistical superiority.

### Why price shift matters

A training-time cap and an unlimited purchase rule can be observationally identical up to the training ceiling. We keep fee inputs untruncated during deployment. The later grid experiment also decouples grid design from price support. This diagnostic differs from [Shen et al., ICML 2026](https://proceedings.mlr.press/v306/shen26m.html), which addresses out-of-distribution action evaluation in offline learning. The [December 2026 GIRO preprint](https://arxiv.org/abs/2612.31814) studies uncertainty in learned transitions. Our price shifts leave simulator equations fixed.

---

## Locomotion results · a mixed tail response

![Paired return changes in nine cells](locomotion.png)

Each bar is a point estimate across three paired fits. Against the mean hybrid, both endpoints rose for Hopper PPO, Hopper TD3 and Walker2d PPO. Both fell for Hopper SAC, Walker2d SAC and Walker2d TD3. In Ant the tail improved at a mean cost for all three algorithms. Against the selected rule, Ant TD3 gained .0186 mean but lost .0861 in the tail.

### What the intervals allow

None of 36 adjusted lower bounds exceeded zero. For Hopper PPO the apparent mean advantage of .1001 over the mean hybrid came from just one positive pair and the simultaneous interval was [−2.659, 2.859]. Its tail advantage was positive for all three pairs, yet the interval was [−5.816, 6.276]. The 16,257,024 training steps increase exposure within runs. They cannot resolve between-controller uncertainty.

These results motivate a separate high-replication experiment on smaller systems. It isolates a stage estimator and a comparator design choice. It does not validate transfer of the trained neural policies.

---

## Separating grid resolution from price exposure

We returned to the two modified paid-velocity systems with 30 new draws per system and paired training prices [.01,.10] and [.01,.20]. A fixed grid always had the same maximum .20. We crossed 16 time cutoffs with 8 or 16 positive gates, using 294 or 147 episodes per schedule. A finer grid therefore trades precision for coverage. Two searches ranked schedules by mean or mean plus half the lower-decile return. Extending the highest gate to infinity must leave primary predictions unchanged. We checked this identity before interpreting triple-price results.

### Policy update

At each stage choose delivery with probability ε or 1−ε according to the threshold, ε in {.15,.30}. Estimate a separate threshold for each λ in {0,.10,.25,.50}. Remove the immediate fee, subtract a past-loss hinge from the tail term and center outcomes with the other half batch. Divide weighted sums by the live count plus three. Invert the empirical charge with nine bisections on [0,.6]. Average thresholds with step 1/min(batch,24) and past empirical loss quantiles with step 1/min(batch,10), indexing from one. A moving quantile and changing future policy can bias the fitted crossing.

Each of 960 threshold fits uses 602,112 slots including absorbing steps. Per draw each family selects between two options by mean plus half the lower-decile return on 2,000 nominal validation paths. Use 2,000 fresh common paths per regime. Average endpoints equally over nominal, double-price and faster starts. Triple price and one-step stale velocities are separate diagnostics. Compare λ=.25 to zero and to the fine grid using 16 Bonferroni-adjusted paired t intervals, 29 degrees of freedom. Test weights were fixed before training.

---

## Conditional gains and a failed generalization

![Mean and lower-decile changes with simultaneous intervals](charge.png)

Differences favor λ=.25 to the right of zero. Only narrow-price CartPole passed all four contrasts. Versus zero weight its mean rose .00518 [.00281,.00755] and its lower decile rose .10065 [.08866,.11264]. Against the fine grid the changes were .01395 [.00965,.01825] and .06255 [.03743,.08767]. The fee rose from .12656 to .19125 against zero weight. Positive net returns relative to a comparator need not imply lower spending.

With broader training, CartPole gained .02326 in the tail but lost .02701 on average against zero weight. Under one-step stale readings in the narrow setting, the mean contrast was −.00757 despite a .11170 tail gain. The latter contrast is descriptive and uses different evaluation paths from nominal.

Pendulum lost on both endpoints against both references in both settings. In narrow training, fees rose from .42408 to .94734 versus zero weight. The .52326 increase exceeded the .49666 drop in net mean. This accounting identifies excess spending relative to physical benefit, without identifying the estimator error responsible.

---

## What changed when the benchmark changed?

For agent A and grid G let D = A − G in each regime. The change in advantage when widening training support is ΔD = ΔA − ΔG. The decomposition below fixes the fine grid and uses the average over the three primary profiles. Values are rounded after differencing.

| System and endpoint | Δ agent | Δ grid | Δ advantage |
|---|---:|---:|---:|
| Pendulum mean | −.0073 | +.0451 | −.0524 |
| Pendulum tail | −.0069 | +.3340 | −.3409 |
| CartPole mean | −.0359 | −.0335 | −.0024 |
| CartPole tail | −.0195 | +.0147 | −.0341 |

In Pendulum, the large change in relative tail performance is mostly a grid effect even with a fixed price ceiling. By comparison, replacing the narrow coarse grid with the fine grid changed its mean from −1.66058 to −1.65478. Matched simulator slots do not match the variance of schedule selection. Neither decomposition identifies a unique causal mechanism.

### Implications for the combined paper

The evidence supports reporting the information contract, extrapolation rule, cost and tail together. A uniform risk penalty has no demonstrated cross-task advantage. The Bellman identity explains how a fee can change tail membership, but the experiments learn pooled time thresholds, omit cumulative loss at deployment and do not optimize the full belief state. There is no finite-sample safety guarantee.

A decisive replication should freeze the continuation policy during calibration, separate quantile drift from threshold error, match spending, include a never-buy option in both grids and jointly train long-horizon motor and measurement policies. Power the replication from independent controller draws and reserve unseen dynamics for confirmation.

---

## A169.3 · Can timing help at exactly matched expenditure?

Recent peer-reviewed work studies delayed adverse effects of measuring [Gao et al., AISTATS, May 2026](https://proceedings.mlr.press/v300/gao26d.html) and model-based policies for random observation delays [Karamzade et al., L4DC, June 2026](https://proceedings.mlr.press/v331/karamzade26a.html). We isolate the effect of reordering purchases. We assume known fixed latency and do not estimate a latent dynamics model.

### Coupling argument

Remove the state-dependent neural component in all arms. At stage j the A169.1 risk table maps quote C to a delivery probability pⱼ(C) of .1 or .9. For independent uniform coins U, let Dⱼ = 1[Uⱼ < pⱼ(Cⱼ)]. Rotate the schedule and its paired quote and coin by k positions. Using i = (j−k) mod 16 gives

```
D′ⱼ = 1[Uᵢ < pᵢ(Cᵢ)] = Dᵢ
Σⱼ C′ⱼ D′ⱼ = Σᵢ Cᵢ Dᵢ.
```

Validation picks k independently of the test stream. Exchangeability preserves the quote and coin law. Every paired difference in mean net return is therefore a physical utility difference. Lower-tail memberships can still change across policies, so the same cancellation need not hold for the difference of tail means. The coupling fails for endogenous prices, early stopping or purchases conditioned on physical history.

### Sensor delay

Each purchase costs its current price. At one-step delay the motor uses current positions and the previous reading if available. The first decision has no reading and a final order is wasted. For fixed continuation and nonnegative fees a terminal order has no physical benefit, so an unrestricted optimal policy would minimize its probability. Rotation alone cannot generally eliminate this waste.

---

## Phase correction under one-step delay

For each frozen controller and latency, maximize mean plus bottom-decile mean on 100 nominal episodes per offset. Compare the chosen offset with the original and a uniformly random offset on 400 new paths at each of two prices (nominal and doubled). Average regime-specific endpoints. Each dot represents a controller and diamonds show three-controller averages.

![Selected versus original under delay](phase.png)

Both point estimates improved in nine of nine cells against random timing but only six against the original schedule. Hopper SAC and Ant PPO lost on both against the original. Ant SAC lost .0271 mean while gaining .2290 in the tail. All three Ant TD3 controllers selected offset 15, equivalent to advancing one step with wraparound. Mean contrasts were −.0572, +.1950 and +.4965. One controller also lost .2069 in the tail.

No lower bound among 18 simultaneous paired t intervals exceeded zero (family .05, df=2). Selection uses extra validation simulations. Across 216,000 validation and test trajectories, paired counts agreed exactly and bills differed by at most 4.77e−7. A separate queue replay matched both nominal latency conditions. This is a timing diagnostic on reused controllers. It does not establish an improvement in the learning algorithms.

---

## A169.4 · The purchase deadline

Suppose a paid reading ordered at stage t arrives after d decisions, with t+d ≥ H. Suppose it cannot affect actions or physical outcomes before termination and has no residual value. Couple two policies using the same uniform coin and all earlier actions. Let one replace the last purchase probability p by the admissible floor p₀. For nonnegative price c, the paired return increment is

```
R′ − R = c 1{p₀ ≤ U < p} ≥ 0.
E[R′ − R | c,p] = c(p−p₀).
```

Both expected return and lower-tail mean are monotone under this ordering. Equivalently, the terminal Bellman continuation is independent of the receipt and the hinge-adjusted loss is nondecreasing in the bill. This proves weak dominance for a known deadline only. Same-step utility, carryover to another episode or a terminal estimation bonus can invalidate the coupling.

### Why test transfer separately?

[Laouar et al., April 1, 2026 preprint](https://arxiv.org/abs/2604.01434) use information value to economize on planning branches. [Zaccaria et al., October 15, 2026 preprint](https://arxiv.org/abs/2610.21548) analyze constrained partially observed learning with finite memory. Our calculation concerns a paid physical observation with fixed latency. It supplies no general learning guarantee.

We average the three Hopper PPO risk tables before transfer to 12 different archived DVA motors (38110–38121). These were held out from A169.1–3, but used in earlier work. No neural weights change. For each motor choose separately among 16 table rotations, 16 prefix lengths or 16 price ceilings by mean plus lower-decile return on 100 common nominal paths per option. Each family caps the terminal probability at .1. Search slots match. Prior learning costs and realized bills differ.

---

## A deadline correction does not rescue transfer

Test each frozen option on 500 common paths per motor and price. Average the nominal and double-price statistics equally. Tail denotes the average of the worst 50 returns per profile. All values below refer to the same one-step delay.

| Schedule | Mean | Tail | Bill | Orders |
|---|---:|---:|---:|---:|
| Selected rotation | .4822 | −.3668 | .5612 | 6.59 |
| Selected prefix | .8931 | .3704 | .5686 | 4.01 |
| Selected price ceiling | .7970 | .0367 | .4208 | 3.82 |
| Unshifted | .4363 | −.4128 | .5914 | 6.92 |
| Advance by one | .4463 | −.4055 | .5683 | 6.62 |
| Rotation without terminal cap | .4505 | −.4024 | .5929 | 7.00 |

The cap removed 5,814 orders over 18,000 paired paths including triple price, leaving every physical return unchanged. Its primary mean gain of .0317 equals its fee saving. Yet all 12 motors lost to each tuned control on both primary endpoints. The rotation minus prefix mean was −.4110 [−.6347, −.1872] and tail −.7372 [−1.4476, −.0267]. Against the ceiling these were −.3148 [−.4632, −.1664] and −.4035 [−.7018, −.1052]. Intervals use paired t statistics with 11 degrees of freedom and Bonferroni family .05. The two-sided exact sign test gives 2/4096 per endpoint under independent fair signs.

The prefix earned .4184 more physical utility at .0074 extra cost. Triple-price net means also favored the prefix (.3154) over rotation (−.0255). Eight motors selected a zero-length prefix, retaining the .1 floor. A mismatch in purchase volume is plausible. The next test should vary volume independently of timing and include rejection of the pooled prior. These results concern one archived motor family and a short custom horizon.

---

## A169.5 · Transferring an ordering instead of a schedule

For a nominal price C let sⱼ = E[Bⱼ + Aⱼ − C − Kⱼ(C)] using the pooled A169.4 table. For the 15 useful stages, choose the k largest scores. This solves the linear surrogate max Σ xⱼsⱼ with binary x and Σ xⱼ = k, by exchanging any lower-scoring inclusion with a higher-scoring exclusion. It need not solve the Bellman recursion. Earlier readings affect later states and the return quantile.

### Testing the surrogate

Use .9 probability for promoted stages and .1 elsewhere. The expected order count is 1.6 + .8k. The early prefix promotes the first k stages. Couple iid quotes and coins by priority position so that both schedules at equal k have exactly the same orders in total and the same total bill. For either endpoint F and independently tuned counts r and p,

```
F(rank,r) − F(prefix,p)
= [F(rank,r) − F(prefix,r)] + [F(prefix,r) − F(prefix,p)].
```

The alternative path changes volume along the ranking first. Different timing effects imply interaction. Neither decomposition attributes the full difference from the price-dependent rotation to volume alone.

### Scope of prior rejection

[Yan et al., February 5, 2026 preprint](https://arxiv.org/abs/2602.05776) adapt transitions across domains. [Galesloot et al., May 11, 2026 preprint](https://arxiv.org/abs/2605.10293) study shielding for offline improvement. Here a separate validation screen can reject an entire transferred schedule. It provides no probability guarantee. We reuse 12 motors but draw fresh trajectories. All four families receive 16 choices with 100 nominal paths each. The screen uses 400 additional paths at each of two prices per candidate and motor.

---

## Volume control helps against a weak comparator

Average nominal and doubled-price endpoints equally, with 500 test paths per profile and motor. Triple prices are diagnostic. Each row shows the ranked schedule minus a comparator with simultaneous paired t intervals (12 motors, 11 df, Bonferroni family .05 over eight contrasts).

| Comparator | Mean change [interval] | Tail change [interval] |
|---|---|---|
| Cyclic rotation | .431 [.176, .686] | .744 [−.060, 1.548] |
| Tuned prefix | .025 [−.030, .079] | .023 [−.060, .106] |
| Price ceiling | .140 [−.113, .394] | .409 [−.349, 1.166] |
| Prefix at ranked k | .102 [−.110, .314] | .136 [−.131, .403] |

No joint win. Ranking buys 3.52 readings versus 6.60 for rotation and 3.79 for prefix. At the ranked k, timing contributes +.102 mean and changing volume along the prefix contributes −.077. At the prefix k the timing contrast is −.010. At fixed k=6 the exploratory mean contrast is +.244. The sign depends on the chosen volume.

### When a screen accepts the same policy

The screen required strictly better mean and tail at both prices. Three motors passed, but one used k=0 for both families. Eight of twelve selected pairs had identical probability maps. Permuting iid coins preserves the law while producing finite paired differences even for identical maps. A post hoc identity check sets those differences to zero. Only two distinct switches remain, contributing +.023 mean and +.028 tail averaged over all twelve motors. The analogous price screen had raw changes of +.003 and +.001. Neither is a confirmed improvement.

The next independent comparison should collapse duplicate policies before selection, preserve shared coins on identical actions and test the ordering on other motor families.

---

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

---

## Transfer across locomotion systems

Each distinct option uses 80 nominal paths per motor. Selection maximizes mean plus lower-decile return. Test on 500 new paths per distinct schedule. Reprice the same paths because purchase decisions and physical dynamics ignore fees. The mean is affine in the price multiplier. The empirical lower-decile mean is concave as the minimum over subset means of 50 paths. Neither fact guarantees a constant ordering across tariffs.

| Risk minus tuned prefix | Mean | Lower decile |
|---|---:|---:|
| Hopper PPO | −.0610 | −.0739 |
| Hopper SAC | +.0284 | +.0061 |
| Hopper TD3 | +.1419 | +.1026 |
| Walker2d PPO | +.0332 | −.0240 |
| Walker2d SAC | −.0350 | −.1608 |
| Walker2d TD3 | −.0103 | −.0842 |
| Ant PPO | +.2041 | +.3283 |
| Ant SAC | +.2341 | −.0113 |
| Ant TD3 | +.1208 | +.0455 |

Equal averages over nominal and doubled prices show four joint directional gains and three joint declines. None of 18 Bonferroni paired intervals excluded zero (family .05, df=2). Against the mean ranking, 19 of 27 selected schedules were identical. Four cells tied throughout, three lost on both endpoints and two traded mean for tail. No cell improved both. All Ant TD3 risk schedules selected zero promoted stages, so their gain over prefix cannot demonstrate useful ordering.

We counted 102,480 validation and 81,000 test trajectories, excluding 9,000 batch padding slots. A direct triple-price replay of the selected risk arm agreed within 2e−7. Next, isolate decisions near the crossing on independent controllers, with a fixed calibration budget and uncertainty estimates for the score gaps.

---

## A169.7 · Does a stable ranking predict a useful exchange?

At each finite first crossing from A169.6, take only the two schedules adjacent to the crossing. Replace leaving stage i with entering stage j. This is one swap even if several exchanges would occur before weight one. For source table r let gᵣ = bᵣⱼ + dᵣⱼ − bᵣᵢ − dᵣᵢ. The source rule A makes the exchange when its six-table average g is positive.

### Sensitivity to a missing source

For n tables, deleting r moves g by (g−gᵣ)/(n−1). For g ≠ 0 all deletion means retain its strict sign precisely when

```
n |g| > maxᵣ sign(g) gᵣ.
```

This is an algebraic test of a fixed pair, with no probabilistic coverage. Even unanimous sources can have the wrong target sign if the motor responds differently to delayed readings. A local rule B chooses the higher sum of mean and lower-decile return on 100 nominal validation paths. The hybrid H follows A on deletion-stable pairs and B elsewhere. Unlike checkpoint selection in [Echevarrieta et al., November 25, 2026 preprint revision](https://arxiv.org/abs/2610.34501), this compares two frozen observation schedules.

### Paired experiment

Transpose only the two quotes and coins corresponding to the swapped stages. The iid stream retains its law and total orders and fees match exactly. Every other stage uses identical randomness. All 27 target motors and source tables are reused. A new test set of 300 paths per schedule is repriced at double and triple cost. Only nominal and double prices enter the primary average. This experiment isolates timing at fixed volume. It does not evaluate the choice of volume.

---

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

---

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

---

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

---

## A169.9 · A boundary correction for pilot variance

With 20 pilot paths only two returns determine the lower decile. A169.8 used a hinge at the second order statistic to allocate samples. Its strict deficit then depends on at most one return. We examine a delete-one alternative without changing the empirical policy objective.

### Exact centered pseudovalues

For n divisible by ten, write k=n/10 and let r₍ₗ₎ denote sorted returns. Let T be their mean plus the mean of the bottom k. After deleting a return, the lower tail covers k−0.1 observations. Give weight .9 to the last included order statistic. For pseudovalue Pᵢ=nT−(n−1)T₋ᵢ define

```
c = 0.1 r₍ₖ₎ + 0.9 r₍ₖ₊₁₎
zᵢ = rᵢ + 10 min(0, rᵢ − c)
Pᵢ − average(P) = zᵢ − average(z).
```

Deleting outside the bottom k leaves the tail numerator equal to its original sum less 0.1 r₍ₖ₎. Deleting inside instead removes rᵢ and adds 0.9 r₍ₖ₊₁₎. The numerator difference is c−rᵢ. Multiplying by (n−1)/(k−0.1)=10 and centering gives the identity, including ties. The sample variance of z divided by n is thus the delete-one variance estimate. For paired schedules and two tariffs, take the paired differences and average over tariffs before computing variance.

This concerns the variance proxy, not bias correction of the empirical tail. [Pérez Mendoza and Godin, October 24, 2026 preprint](https://arxiv.org/abs/2610.27214) model extreme losses using a tail distribution. Here no extrapolation beyond the sample is attempted.

---

## A spacing bound and a factorial test

Let H be the original contribution with hinge at r₍ₖ₎, and let J use c. For a single schedule at one price, the uncentered change is bounded by nine times the gap between r₍ₖ₊₁₎ and r₍ₖ₎ and affects at most k entries. Centering is an orthogonal projection. The reverse triangle inequality therefore gives

```
|sd(J) − sd(H)| ≤ 9 (r₍ₖ₊₁₎ − r₍ₖ₎) √[k/(n−1)].
```

For paired effects, sum the bounds over the two schedules and average over the tariffs. The correction vanishes at a tied boundary. Its effect on paired variance need not be positive because the covariance also changes. Direct deletion checked the identity and bound on 5,000 paired arrays, including rounded values, constants and identical schedules.

### What is held fixed?

A fresh simulation bank uses 27 frozen motors, 95 stage exchanges, four pilot streams and one independent test stream. The pilot remains 20 pairs. H20 and J20 allow a final allocation of 20 to 60 pairs. H30 and J30 raise the minimum to 30. The minimum raises the smallest final tail count to three but leaves pilot precision unchanged. The A169.8 normal objective and dynamic program are unchanged apart from the allowed allocations and the variance input.

Uniform and variance-only controls use the same budget of 40 pairs on average within each motor. All policies choose using empirical means and lower deciles from their allocated prefixes. For each of nine cells compare J30 against uniform, variance-only and H20. Average nominal and doubled-price effects over counts and calibration blocks within motor before inference. Triple price is diagnostic. No trajectories from A169.8 are used for this comparison.

---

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

---

## A169.10 · Does the variance correction replicate?

The apparent advantage of J30 in A169.9 combined a change in pilot variance estimation with a higher minimum. To isolate the variance input, we compare J30 with H30. Both require 30 to 60 paired paths per stage count and exactly 40 on average within each motor. We also retain uniform and variance-only controls.

### Matched controllers

We use archived DVA Hopper PPO training seeds 38110–38121, disjoint from the three used for Hopper in A169.9. These checkpoints had prior research uses. Each seed supplies a plain motor and a motor trained with a reweighted critic loss. The latter normalizes weights proportional to 1 + .35 z exp(1−z), where z is absolute error divided by its batch average. We verify 600,064 historical steps per motor and 7,032 loss-adapter calls in each weighted run. No weights are updated here.

We reuse 14 first exchanges from Walker2d and Ant source tables. Every pair has equal measured costs on each path. Both motor variants see the same new initial conditions, coins and prices. Four calibration blocks of 60 pairs and two independent test streams of 200 pairs per count yield 161,280 calibration and 268,800 test trajectories. Repricing adds no independent trajectories. Average profile-specific lower deciles separately for each test stream.

### Replication unit

A seed is one cluster. Average the two variants within seed and use the paired difference of effects to examine interaction. Never count 24 motors or 1,344 calibration choices as independent training seeds. [Li et al., October 6, 2026 preprint](https://arxiv.org/abs/2610.09218) use staged evaluation during algorithm search. Our rule is fixed before replication. [Sakib, September 21, 2026 preprint](https://arxiv.org/abs/2609.24144) studies noise pairing in language agents. Here we pair simulator randomness to isolate decision differences.

---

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

---

## A169.11 · Independent Ant PPO training

We train three standard Ant-v5 controllers from scratch on seeds 48210–48212. Stable-Baselines3 PPO collects 16 environments × 128 steps per batch, with two 128-unit hidden layers, minibatches of 512, six epochs, target KL .03, and observation and reward normalization. Each fit takes 293 whole batches (600,064 steps). MuJoCo runs on the CPU and PyTorch runs the policy on an RTX 3070 Laptop GPU. We use final weights without checkpoint selection.

### Two different evaluation contracts

First evaluate 32 fresh matched starts per motor under standard termination, rewards and time limit. Test the full 105-dimensional observation and an ablation setting all 78 external contact-force entries to physical zero before normalization. Both retain current velocity. For the full trajectory also recompute the deterministic action at each visited observation after this ablation, without applying it. Report the root mean square action change with equal episode weight.

Then freeze each network for the 16-step paid-velocity problem. As in A169.1, contact inputs remain at physical zero. A delivered velocity is delayed one decision. A missing reading is replaced by its training mean. The short task has its own clipped utility. Contact masking is a diagnostic of an input change, not a correction factor for the short task.

[Vogt-Lowell et al., March 23, 2026 preprint revision](https://arxiv.org/abs/2603.04648) study persistent sensor failures using temporal policies. Our experiment holds the feed-forward policy fixed at deployment. The contact ablation does not simulate stochastic drift.

---

## How local action sensitivity relates to return

Let π use all observations and π₀ mask measured contact forces. Define a finite-horizon action value under continuation π₀ with remaining time included in the state and zero value after termination. With the same start distribution and undiscounted returns, a telescoping identity gives

```
J(π) − J(π₀) =
Σₜ Eπ [ Qₜ⁰(sₜ,π(sₜ)) − Qₜ⁰(sₜ,π₀(sₜ)) ].
```

The second term equals the masked value at the current state. The first equals expected immediate reward plus the next masked value. Taking expectations along the full controller cancels successive values. Thus an action perturbation can change return in either direction, depending on which actions have positive advantage. Small root mean square action changes alone cannot certify small performance loss without a regularity bound on the action values. We do not estimate those counterfactual values or claim a new performance-difference theorem.

### Independent calibration replication

Use the 14 first-exchange pairs transferred from Hopper and Walker2d, with the same six calibration methods as A169.9. Each motor receives four calibration streams and two independent test streams. Compute the mean and worst-decile mean separately per price and test stream. Average over nominal and doubled tariffs, streams, blocks and counts before paired inference across the three motors. Triple-price stress reuses trajectories. Primary comparisons are J30 against H30, uniform and variance-only. Require positive lower bounds on both endpoints against all three. No end-to-end optimization of sensing and motor actions is tested.

---

## Full-budget training produced fragile locomotion

![Ant training histories and paired contact ablations](antfresh.png)

The three fits took 940 seconds in total, excluding evaluation. The GPU handled the networks while the serial environment wrapper limited utilization. Training curves show stochastic episode returns. Diamonds on the right are means over deterministic matched evaluation starts.

| Seed | Full return | Masked return | Full length | Masked length |
|---|---:|---:|---:|---:|
| 48210 | 17.81 | 56.58 | 18.69 | 85.34 |
| 48211 | 93.52 | 28.65 | 152.81 | 24.44 |
| 48212 | 15.10 | 18.30 | 49.16 | 19.22 |

Only five of 96 full-input episodes reached step 1,000. The matched mask effect averaged −7.63 return, despite positive median paired differences for each motor. On seed 48211, four paired losses exceeded 480. The action sensitivity was similar across motors (.245–.252 RMS), while mean return changes ranged from −64.87 to +38.78. This post hoc observation is sensitive to rare long episodes.

A full interaction budget did not yield consistently strong locomotion. No seed was discarded. Short-task results therefore concern sensing on these fragile controllers, not strong standard Ant performance.

---

## Ant transfer under one-step delay

In the short task, 20,160 calibration and 33,600 test trajectories support a paired comparison over three new motor seeds. We reused the source ranking, one-step delay and two independent test streams. All six two-sided t intervals include zero (Bonferroni family .05, df=2).

| J30 minus control | Mean [interval] | Lower decile [interval] |
|---|---:|---:|
| H30 | .00100 [−.00621, .00822] | −.00039 [−.06455, .06378] |
| Uniform | .00083 [−.02958, .03123] | .01067 [−.02346, .04479] |
| Variance only | .00668 [−.04391, .05727] | .02307 [−.02208, .06822] |

Against uniform, all three lower-decile differences were positive. Dropping any one motor gives a tail difference between .00767 and .01296. The mean changes sign when a motor is dropped. Against H30, removing one motor gives tail changes between −.00455 and .00531. Only ten of 168 recommendations changed relative to H30, with five improving and five worsening the sum of endpoints. Six of ten changes had the same direction on both test streams.

### Interpretation

The positive direction against uniform did not establish a separate benefit of jackknife variance. The deployment contract changes both velocity access and contact input. Its effect cannot be attributed to contact removal alone. The next controlled test should train for the intended information set, retaining a full-input baseline and separating stochastic dropout from deterministic masking. Checkpoint selection must remain independent of the held-out calibration study.

---

## A169.12 · Training for missing contact inputs

The preceding evaluation removed 78 contact-force entries from an Ant policy trained with full observations. This changed both the information available and its match to training. We now train three additional PPO controllers with these entries fixed at physical zero before normalization, preserving all 105 dimensions, rewards and action permissions. Contact forces still affect physics and reward. The fixed mask applies to both actor and critic. A constant zero feature contributes no first-layer weight gradient. Training can therefore change the optimization path as well as deployment sensitivity.

### Comparisons

For seeds 48210–48212 we reuse A169.11 full-input final networks and train a paired masked network for 600,064 steps each using the same PPO settings. Every evaluation uses new starts. Full/full denotes original training and test input. Full/masked tests those same weights without contact readings. Masked/masked evaluates training adapted to that deployment. We also stress both masked deployments with a one-step delay on velocity, replacing the first reading with its training mean. All conditions use standard rewards and termination on 100 paired starts per seed.

[Gymnasium's Ant specification](https://gymnasium.farama.org/environments/mujoco/ant/) describes the contact observation and reward. [Stahlhofen et al., September 14, 2026 preprint](https://arxiv.org/abs/2609.15297) study adversarial missing features. [Liu et al., September 27, 2026 preprint revision](https://arxiv.org/abs/2603.18257) study intervention-based feature selection. We impose one known mask. The experiment cannot establish that contacts are irrelevant.

---

## Separating deployment loss from training adaptation

Let R_ab be return with training input a and test input b, using F for full and M for masked. Let T denote mean return or the lower-decile mean. At identical start distributions,

```
T(R_MM) − T(R_FF)
= [T(R_FM) − T(R_FF)] + [T(R_MM) − T(R_FM)].
```

The first bracket changes the test input only. The second changes training at the same deployment input. This arithmetic decomposition applies to separate tail functionals. Taking the worst tenth of paired differences estimates a different quantity.

For a finite sample, average the paired change over the new policy's bottom set to obtain a lower bound on the difference of lower-tail means. The average over the old policy's bottom set is an upper bound. Each bottom set minimizes the subset mean of its own outcomes, which gives both inequalities. Hence evaluating only the worst episodes of the original policy can overstate improvement.

### Does training alter the allocation effect?

On the 16-step paid task keep contacts masked and the delivery delay fixed. For calibration control C, compute the interaction

```
[J30 − C] under masked training − [J30 − C] under full training.
```

Use H30 and uniform as C. The 14 first exchanges, four calibration streams and two test streams are paired across training conditions. Each schedule pair pays identical fees with equal counts. We use the A169.11 estimator on 40,320 new calibration and 67,200 new test trajectories. Three training seeds remain the units of inference. The two standard contrasts and twelve sensing contrasts form one family of 14 paired intervals.

---

## Standard Ant results · different worst episodes

![Paired Ant training and deployment profiles](antmask.png)

Across 300 starts per condition, mean return was 47.35 with full input, 37.44 after masking at deployment and 42.32 with masking throughout. Training adaptation recovered 4.89 of the 9.91 mean drop. The corresponding lower-decile means were −4.06, −2.87 and −.43. With both deployments masked, mean episode length fell from 53.09 to 39.32 steps after retraining. Only five of 300 matched-training episodes reached step 1,000.

Seed 48210 illustrates a selection trap. On the ten worst starts for the old masked deployment, adaptation gained 131.76 on average. Recomputing each policy's bottom ten instead gives a change of −1.63. The new policy's own worst starts gave a paired change of −28.35. Neither selected subset alone estimates the difference in tail means.

Training required 1,800,192 additional steps and 937 seconds of learning time. This conditional mean recovery is imprecise. The adjusted interval for the standard mean is [−245.67, 255.44] and for the tail [−44.72, 49.61].

---

## The sensing gain changed sign on new test paths

Short-task J30 minus comparator, in net return units. The two motor families use identical random streams in this round.

| Training | Comparator | Mean | Lower decile |
|---|---|---:|---:|
| Full | Uniform | −.00215 | −.01177 |
| Masked | Uniform | −.00483 | −.01961 |
| Full | H30 | −.00155 | −.00672 |
| Masked | H30 | −.00361 | −.01229 |

Training adaptation did not rescue the point estimates. All 14 Bonferroni intervals included zero (family .05, df=2). The additional velocity delay in standard evaluation also gave mixed individual results. No general reliability claim follows.

### Exploratory recombination

We kept the full-input weights fixed and crossed A169.11 and A169.12 calibration decisions with both independent test banks. Reported entries are J30 minus uniform lower-decile return.

| Calibration | Earlier test | Fresh test |
|---|---:|---:|
| Earlier | +.01067 | −.00067 |
| Fresh | +.01375 | −.01177 |

For these two calibration sets the sign followed the test bank. Even with unchanged recommendations, replacing test paths reversed the earlier result. This retrospective diagnostic adds no new independent data. The comparison cannot identify a population effect of test randomness from two banks. Prioritize independent test banks, separate calibration and evaluation uncertainty, and comparison against stronger motor controllers before any claim of robust positive transfer.
