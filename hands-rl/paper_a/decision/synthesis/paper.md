# When Does Reinforcement Learning Overpay for Information?

## Decision-Aware Policy Optimization under Uncertain Dynamics

**Research manuscript · A168 · seven sequential simulation studies**

### Abstract

A sensor can improve physical control while reducing net return. We test how much of this gap is attributable to optimization, how a controller can learn when to buy a reading and how reference policies behave outside the training price range. We separate the effect of a known fee in an action-value critic from a randomized estimate of a delivered reading's benefit.

In fractional disturbance cancellation, increasing update density helped SAC, whereas the tested temperature contrast did not establish higher spending. Explicit fee subtraction aided one TD3 comparison but did not close the gap to a simple rule. On two paid-velocity stabilizers, a delivery-based actor penalty repeatedly beat standard SAC but lost to different elementary schedules. A stage-specific price threshold learned from randomized receipts improved mean net return over a budget-matched time and price search on both systems. The improvement depended on the extension of the comparator beyond training prices. On Pendulum, one observationally equivalent continuation accounted for about 78% of the apparent gain. The remaining differences were positive on both systems, but lower-decile returns were worse.

### Contribution and limits

We link three questions formerly studied separately: the effective lifetime of a reading, its influence on learning, and the interpretation of comparator-dependent gains. The main result is a testable distinction between learning a useful value of information and beating a particular reference. The final threshold policies use stage-wise regression, not neural SAC. All results are from simulation. This is a working paper without external replication or peer review.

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
