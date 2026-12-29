# When accurate ranking leads to too few measurements in robotic control

> Paper A  /  Sequential study A147  /  Research manuscript and reproducibility report

## Abstract

An actuator controller can order a precise offset measurement after observing a cheap pilot. When the packet arrives late, can a learned rule decide which requests to skip? We estimate the conditional improvement in terminal tracking from paired simulator interventions. The predictor combines a two-mode disturbance posterior with a linearization of an identified feedback system. We train clipped PPO controllers and review 20 successive predictor designs on four scalar plants. We then freeze the query rule and evaluate 24 fresh seed blocks on the original plants and three withheld dynamics.

On the withheld plants the rule gains 0.1576 points over unconditional purchasing and 0.0814 points over random purchases at equal volume. Yet a rule that buys every usable packet scores 0.0424 points more (95% interval 0.0343 to 0.0506). The average packet skipped before expiry was worth 2.04 points at a price of one. The model had predicted only 0.63. An exact decomposition separates the benefit of ranking requests from the penalty for selecting the wrong quantity. The latter dominates on a compliant joint with stops. A follow-up MuJoCo rail study also shows losses with stops.

At a four-point price the aggregate ordering reverses, but the stopped joint still favors buying all usable packets. The evidence supports a cost-dependent failure mechanism. It does not establish general superiority over a simple latency-aware rule.

## Why this test

Our earlier five-algorithm study found little independent benefit from timing a second reading once task selection was controlled. That experiment used structured vector offsets. Here we isolate a single purchase opportunity, vary delivery time independently of the initial condition and hold processing fixed across the two purchase arms. Earlier and current scores use different utility functions. They cannot be compared as before-and-after success rates.

---

# 1  Costly information under a deadline

[Active Measure Reinforcement Learning](https://arxiv.org/abs/2005.12697) studies the trade-off between observations and their cost. [Act-Then-Measure](https://arxiv.org/abs/2303.08271) separates control and measurement under partial observability. [Robust Active Measuring](https://arxiv.org/abs/2312.11227) considers uncertainty about the model. [Gao et al.](https://proceedings.mlr.press/v300/gao26d.html) study measurement with delayed negative effects. Our delay is physical delivery time. The costs here are nominal and the measurement does not itself disturb the plant.

The study is narrower than a general partially observable controller. It fixes the motor policy at evaluation, limits the information action to one binary query and assumes a known delay. The question is whether a gain estimate learned under one set of dynamics can govern purchase volume under another. We compare counterfactual purchasing rules under identical actuator limits. We do not benchmark full implementations of the above algorithms.

## Estimand

Let H denote the history available before ordering, including the delivery delay d. Let Y₁ and Y₀ be terminal utilities under purchase and bypass. The conditional gain is g(H) = E[Y₁ − Y₀ | H]. A packet costs c even if it arrives after the last command. For a binary query q(H), the objective in utility units is

> J(q) = E[Y₀ + q(H) (g(H) − c)].

The population decision buys when g(H) exceeds c. If d is at least the remaining horizon, the two control paths agree and g is exactly zero. A deadline-aware reference e buys whenever delivery can affect at least one action. We call this the expiry rule. With five equally frequent delays and one unusable delay, it gains exactly 100 c / 5 points over buying unconditionally. This accounting effect alone can exceed the full measured gain of a learned rule.

Our internal design named always, never and matched random as primary controls. We added expiry to the final lock after examining development behavior. We report both comparisons even though they lead to different conclusions. There was no external preregistration.

---

# 2  Separating ranking and volume

Let G = Y₁ − Y₀, and let Z denote a plant, trained policy and delay stratum. Write p = E[q | Z] and μ = E[G | Z]. Assume the query never purchases an expired packet. A randomized rule r permutes the observed query labels within each stratum. Its realized count is identical under any permutation. Its value below is averaged over permutations.

## Proposition 1

> J(q) − J(e) = E[Cov(q,G | Z)] + E[(e−p)(c−μ)].

The first term is the advantage over matched random allocation. The second is the advantage of that randomized volume over expiry. Either sign is possible for the sum even with positive covariance.

Proof. Subtract the expiry payoff from the learned payoff and condition on Z. Since e is fixed within Z, expand E[qG | Z] into pμ plus its covariance term. Collect the remaining terms. The same algebra holds for empirical means with divisor equal to the stratum size. Under permutation each start receives a purchase with probability p. This proves the first-term interpretation without Monte Carlo sampling.

## Corollary and error bound

For S = {e = 1, q = 0}, the difference also equals Pr(S) times (c − E[G | S]). Thus, if the skipped subset is nonempty, the rule beats expiry exactly when the mean value of its skipped packets is below their price. This statement concerns the policy-specific subset. Changing c also changes that subset.

Let q̂ threshold an estimate ĝ at c, with the expiry override. Compared with the optimal conditional action, regret is the expectation of |g−c| on disagreements. Each disagreement implies |g−c| ≤ |ĝ−g|. If the error is uniformly bounded by ε on usable histories, regret is at most ε times the probability that |g−c| ≤ ε on those histories. The experiment does not certify such an ε. Small global error need not protect the skipped tail.

These identities are elementary. Their purpose is to make a ranking claim falsifiable separately from a deployment claim.

---

# 3  Motor policies and physical interventions

Seven normalized, one-axis servo models evolve for 32 actions. Let x be position error and v velocity. With step size 0.08, we update velocity first using a clipped motor input u and acceleration

> [3u − d v − g sin(x) − s x − k x³ − f tanh(8v) − L(x−clip(x,±0.38))] / m.

Velocity is limited to ±4 and position to ±3. Each reset multiplies nominal mass or inertia by a uniform factor between 0.8 and 1.2. The labels below describe scalar force laws. The winch proxy contains nonlinear stiffness and friction, without rope geometry. The arm proxy has gravity and a randomized payload inertia.

| Plant | m | d | g | s | k | f | L |
|---|---:|---:|---:|---:|---:|---:|---:|
| Slide | 1 | .55 | 0 | 0 | 0 | .06 | 0 |
| Pendulum | .85 | .17 | 2.5 | 0 | 0 | 0 | 0 |
| Elastic | 1.2 | .34 | 0 | 1.3 | .55 | 0 | 0 |
| Rotor | .68 | .15 | 0 | 0 | 0 | .32 | 0 |
| Payload | 1.6 | .21 | 1 | 0 | 0 | .05 | 0 |
| Stop | .95 | .28 | 0 | .85 | .12 | 0 | 30 |
| Winch | 1.08 | .44 | 0 | .16 | 1.1 | .27 | 0 |

The first four plants supply fitting and development data. The last three receive no query labels for fitting. A separate motor controller is trained on each plant. Only the query model transfers.

We use [clipped PPO](https://arxiv.org/abs/1707.06347) with Gaussian exploration SD 0.23 about tanh(wᵀφ), where φ contains x, v, x|x| and v|v|. A linear critic on absolute features and an intercept estimates discounted return. The per-step objective penalizes squared position, velocity and sampled action with weights 1, 0.12 and 0.015. Discount is 0.95. Each of 32 outer iterations uses 256 episodes and four full-batch Adam steps at 0.035. Ratio clipping is 0.8 to 1.2. No measurement label enters PPO.

---

# 4  From sensor readings to a gain estimate

At reset, position and velocity are uniform on [−1,1] and [−0.5,0.5]. During the first 16 actions an offset A is uniform on [−0.32,0.32]. A common reading m observes A with noise SD 0.05. The first correction is m. In the second half the offset B retains the sign relation to A with probability 0.55 and reverses otherwise, plus Gaussian noise SD 0.07, clipped to ±0.4.

All rules receive the same pilot z = B + noise of SD 0.18. The fallback is clip(0.55z, ±0.4). A precision measurement of B with noise SD 0.045 is sampled now and delivered after 0, 4, 8, 12 or 16 actions. The paid arm switches to that reading on arrival. Both arms use the same fallback while waiting. The stale comparator instead uses clipped m until delivery. The final motor command is clipped to ±1 after disturbance and compensation. Common telemetry costs cancel in the comparison.

The predictor estimates B by quadrature on 32 midpoints for A and both signs r. The weight of each pair is proportional to

> Pr(r) exp{−½ [(m−A)² / 0.05² + (z−rA)² / (0.18²+0.07²)]}.

Each component mean blends rA and z using the standard Gaussian update and clips the result to ±0.4. We retain the unclipped conditional variance within each component. This approximation ignores boundary mass. Let b be posterior mean minus fallback and V be posterior variance.

## Local dynamics

From the 16 observed pre-query transitions, regress velocity increments divided by 0.08 on centered motor output, position and velocity with ridge 0.003. Centering removes a constant input bias in the unsaturated linear case. Joint feedback can make these regressors nearly collinear. Saturation, contact and nonlinear friction violate the local approximation. Coefficients are bounded before propagation. Inputs include the motor weights but no task ID, simulator constants, offset labels or future outcomes.

---

# 5  Propagating the effect of delay

Let F be the nominal terminal state, R its first-order sensitivity to a constant uncompensated offset over the whole second window, and D the sensitivity over just the portion after delivery. At each step linearize the inferred closed-loop velocity update around the nominal feedback trajectory. Starting both sensitivities at zero, propagate the same state Jacobian. Inject the estimated input coefficient for R at every step, and for D only at or after arrival.

Under a linear perturbation, bypass ends at F + Rδ and purchase at F + (R−D)δ − Dη. Here δ is the fallback residual and η the independent measurement error. For inner product defined by W = diag(1, 0.18), subtract the expected purchased quadratic loss from the bypass loss.

> 2 ⟨F,D⟩ b + (2 ⟨R,D⟩ − ⟨D,D⟩)(V+b²) − ⟨D,D⟩ Var(η).

These terms describe interaction with residual motion, the effect of waiting before correction and the penalty for measurement noise. They vanish at expiry. Clipping and nonlinear dynamics make the expression approximate.

## Learning the utility contrast

Our actual utility is exp[−(x²+0.18v²)/0.06]. The binary secondary endpoint requires x²+0.18v² below 0.04. Neither is the PPO training objective. Fit separate ridge coefficients for the four actionable delays to paired utility differences. Features include the three terms above, posterior excess risk, interactions with position, velocity, feedback output, policy slopes and identified input gain. The coefficient penalty is one. The fifth delay is structurally zero.

The final design obtains out-of-fold predictions from three splits of motor-policy rows within each source, keeping each trajectory and all its branches together. It refits on all rows with weights 1 + 4 exp(−|ĝ−0.01|/0.01). This emphasizes observations near the nominal purchase threshold. At other prices only the decision threshold changes. A fitted score may fall outside the feasible utility range. It is not a calibrated probability.

The gating problem is a terminal information decision learned from both counterfactual arms in simulation. Real online logs ordinarily contain just one of those outcomes.

---

# 6  Twenty reviewed training rounds

The design was modified after inspecting each preceding development result. Each round trained 48 motor policies from scratch and fitted one query rule. We deliberately reused the same controller random stream and varied fitting starts. These executions are not independent training replications. A separate development batch contains 12 policy rows per plant. Row-level development intervals are descriptive. We retained every configuration, weight vector, grouped score table and review, including reversals.

![Development trajectory](rounds.png)

Figure 1. Both panels use the same development trajectories. A gain against the matched budget can coexist with a loss against expiry. The very small positive increments after round 13 should be interpreted on the scale of the upper panel.

Rounds 1–5 moved from an age-blind score to an exact expiry override and delay-specific slopes. Rounds 6–10 introduced posterior risk and controller interactions. From round 11 onward additional telemetry is recorded. All common state fields, policy weights and outcomes agree exactly on the replayed development data. Rounds 12–15 tested propagation and posterior quadrature. Rounds 16–20 tested regularization, leave-one-plant-out ensembles and threshold weighting.

Round 20 scored 94.897455, compared with 94.897397 for round 15. The decision followed the specified numerical ordering. This tiny margin gives no evidence of a reliable advantage. Neither configuration was selected using the final panels.

---

# 7  Independent replication and transfer

We trained 168 new motor policies across seven plants and 24 seeds (5101–5124). Each seed contains one policy per plant, each evaluated on 192 paired starts at five delays. The resulting 161,280 context-delay pairs per condition share trajectories and are not independent samples. We average within seed over starts, ages and plants, then use two-sided paired Student intervals with 23 degrees of freedom. Inference is conditional on the selected plants, fitted query model and development history.

| Controller for information | Familiar score | New score |
|---|---:|---:|
| Old reading while waiting | 88.133 | 85.404 |
| Never buy, pilot fallback | 90.995 | 87.649 |
| Always buy, pilot fallback | 94.680 | 92.092 |
| Matched random allocation | 94.843 | 92.169 |
| Learned decision | 94.888 | 92.250 |
| Buy every usable packet | 94.881 | 92.292 |

Table 1. Scores equal 100 times the difference between terminal utility and fees. At c = 0.01 the learned rule buys on 75.92% of new contexts. On the new plants, 98.086% of its episodes meet the terminal tolerance versus 98.135% under always buying. The binary endpoint has little room to improve.

| New plants, learned minus reference | Gain | 95% interval |
|---|---:|---:|
| Always | +0.1576 | +0.1494 to +0.1657 |
| Never | +4.6012 | +4.4082 to +4.7942 |
| Matched random | +0.0814 | +0.0755 to +0.0874 |
| Expiry | −0.0424 | −0.0506 to −0.0343 |

The three initial directional requirements are met jointly. The additional expiry comparison changes the practical interpretation. Excluding expired packets altogether, learned allocation loses 0.0531 points to buying every remaining packet. Under independent uniform offsets and twice the precision noise SD, the deficit versus expiry is 0.0587 points overall. The joint shift does not identify the effect of each component separately.

---

# 8  Where transfer breaks

![Delay response](latency.png)

Figure 2. New plants, nominal regime. The stale arm keeps using the previous offset until delivery. The right panel changes the reference while preserving the learned controller.

The pilot fallback is responsible for most of the apparent improvement relative to stale compensation. At 12 actions of delay, the rule buys on 81.37% of starts, gains 0.2864 points over volume-matched allocation, and loses 0.1948 points to expiry. At 16 actions all purchased packets are unusable. Rejecting them saves the full one-point fee.

| Stratum | Targeting | Volume | Net vs expiry |
|---|---:|---:|---:|
| Familiar plants | +0.0450 | −0.0372 | +0.0078 |
| New plants | +0.0814 | −0.1239 | −0.0424 |
| Payload | +0.0876 | −0.0828 | +0.0049 |
| Compliant stop | +0.1380 | −0.2730 | −0.1350 |
| Winch | +0.0187 | −0.0159 | +0.0028 |

Table 2. Rounding may affect sums. On the familiar plants, usable but skipped packets are 3.22% of all opportunities. Their mean predicted and realized gains are 0.762 and 0.758 points. On the new plants these become 0.631 and 2.042. For the stopped joint the model predicts 0.550 against a realized 3.165. The mean dropped packet is more valuable than its fee. Ranking remains informative while the predicted scale fails.

---

# 9  Prices and matched ablations

![Ranking and volume](mechanism.png)

Figure 3. Left, nominal one-point price with conditional targeting and purchase volume. The two rail conditions are follow-up checks. Right, 24-seed intervals for the three new plants. The map is frozen across prices.

At c = 0.02 the average deficit is 0.0291 points. At 0.04 the learned score is 90.209 against 89.892 for expiry, a gain of 0.3167 (0.2802 to 0.3533). The stopped joint still loses 0.4233 points. A price sweep over seven selected values is exploratory. There is no universal crossing price implied by two observations.

## Same-data refits

To avoid attributing differences in fitting starts to architecture, refit the ablations on round 20's original training records. The following are full minus reduced scores on new plants at the primary price. Negative values favor removal.

| Removed or replaced component | Difference | 95% interval |
|---|---:|---:|
| Residual-motion interactions | −0.0158 | −0.0212 to −0.0104 |
| Quadrature replaced by Gaussian approximation | +0.0061 | +0.0011 to +0.0111 |
| Propagated terms | −0.0039 | −0.0093 to +0.0015 |
| Boundary weighting | −0.0055 | −0.0083 to −0.0026 |
| Cross-fitting of boundary weights | +0.0001 | −0.0005 to +0.0007 |

The simpler delay-specific round 5 design also scores 0.0399 more than the full rule. These secondary intervals have no family-wise adjustment. We retain the locked model for all headline results.

---

# 10  Contact and controller scale checks

## MuJoCo transfer

After observing failure at the compliant stop, we transferred the same 24 stop controllers and frozen gate to a MuJoCo 3.17.0 slider. A drive with gear 3 commands a 0.95 mass with spring 0.85 and damping 0.28. We use eight 0.01-second integration steps per action. A paired intervention adds fixed collision blocks at ±0.48, giving nominal contact at ±0.38. The same 64 fresh starts per controller and sensor draws are used in both worlds. Pre-query contact was detected at sampled action boundaries in 207 of 1,536 blocked runs.

| Learned vs expiry | Price 1 point | Price 4 points |
|---|---:|---:|
| Free slider | +0.0265 | +0.0829 |
| Blocked slider | −0.1019 | −0.2370 |

At one point, the blocked interval is −0.1487 to −0.0551 and the free interval is −0.0689 to +0.1219. These intervals compare each world with expiry. The paired change from adding blocks is −0.1284 points (−0.2242 to −0.0326) in learned-minus-expiry performance. A rail changes the distribution of states and the validity of the local response fit. It is not an independent replication of all seven training systems. Extreme gain forecasts outside feasible bounds were observed on the free rail.

## Scaling the frozen-controller test

We kept the information weights fixed and trained additional motor policies in three GPU shards. With 512 parallel environments per policy and 32 outer iterations, all three shards lose 0.038 to 0.042 points against expiry at c = 0.01. With 4,096 environments and 128 iterations the loss grows to 0.120–0.131 points. At c = 0.04 the latter regime gains 1.86–1.87 points over expiry, but only 0.059–0.069 over never buying.

These are separate training regimes with both batch size and duration changed. Parallel controller rows share a random stream per shard. We neither merge them with the 24 independent seeds nor attribute differences to GPU hardware. High utilization is an engineering measurement and has no bearing on statistical power.

---

# 11  Limitations and implications

## Main result

The query predictor can identify relatively valuable starts while ordering too few packets to justify deployment. A matched-count improvement establishes one component of value. The second component compares that purchase volume with an implementable reference. Here the reference is known because the observation deadline has a simple physical interpretation.

Before using a learned threshold, we recommend estimating the realized gain of the rejected subset from independent paired simulations or randomized purchases, then reporting both terms in the decomposition. Such a diagnostic needs data and can itself be expensive. No field savings or verified safety guarantees follow from this study.

## Boundaries of the evidence

All plants use one controlled coordinate. We test transfer of the information rule, not zero-shot motor control. The timing grid is known and the true offset is fixed within each window. The simulator supplies counterfactual outcomes. Pilot cost is common. The telemetry used for local identification is noise-free. Neither sensor scheduling under uncertain delivery times nor multiaxis contact has been validated. The controller is a small parametric feedback law trained with PPO. Other RL algorithms in the preceding study have not been retrained under this protocol.

The independent evaluation has 24 seed blocks but only three new force laws. New laboratories, hardware, unseen families, uncertainty calibration and external active-measurement baselines are needed for a stronger generalization claim. A contact-aware model selected after seeing these results would require another independent test.

## Artifact trail

The initial internal protocol is recorded at 37546d2. The final selection and validation design are recorded at 14a3a29. The repository includes compact simulator records, motor and gate weights, per-round reviews, grouped outcomes, exact random-allocation expectations, paired contrasts and the rendering scripts. The independent panel is reproduced by holdout.py. The additional throughput records and the MuJoCo rail checks are explicitly exploratory.

> Paper A  /  A147  /  Simulation study. This manuscript is not peer reviewed.
