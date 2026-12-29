# When better forecasts still undervalue sensing during contact

## A paired study of delayed actuator measurements under changing dynamics

Research draft A148  /  Simulation only  /  29 December 2026

A controller may need to decide whether to buy a more precise actuator reading before a contact transition. The economic value of that decision depends on the downstream controller and the time left to act. We ask whether a transferred gain predictor can identify readings worth skipping and whether its forecasts are accurate on those very decisions.

We trained five families of feedback policies on normalized mechanical drives. After 20 individually reviewed training rounds, we froze a sensing rule and evaluated it on three held-out mechanical configurations with 24 training seeds. Each state supplied paired continuations with identical control authority. The rule purchased 70.29% of timely readings. Relative to buying every usable reading, it gained 0.061 points on a 100-point scale (95% interval 0.027 to 0.095), while terminal success fell by 0.117 percentage points.

## The main discrepancy

On skipped opportunities following contact, the mean predicted benefit was −2.346 points. The observed benefit was +0.885. The rule improved aggregate squared error over a previous predictor yet underestimated benefits more severely on this subset. A future change in mechanics left little margin for savings. In a secondary MuJoCo experiment, adding stops reduced the advantage by 0.325 points.

> A positive net return can coexist with a wrong sign for the value of the omitted measurements. Evaluation should expose both quantities.

The results concern one optional measurement per episode. They do not establish gains for continuous resensing, manipulation hardware or arbitrary control policies.

---

# 1   What can a skipped reading cost?

Let H contain the observed prefix, current state, controller coefficients and known delivery delay. Holding the motor policy fixed, let Y₁ and Y₀ denote terminal utility with and without the precision reading. Define G = Y₁ − Y₀ and g(H) = E[G | H]. The action q is one for purchase and zero for skipping. The price c is expressed in utility units.

> J(q) = E[Y₀ + q(G − c)]     and     q* = 1{g(H) > c}.

This follows by maximizing the conditional expectation of two actions. It is a one-decision Bellman comparison. The estimator uses paired rollouts to learn the difference directly. It never observes G at deployment.

## A diagnostic for selective underestimation

Write S = 1 − q, p = E[S], and f for the predicted gain. For p > 0, define the predicted spare margin M = E[c − f | S = 1] and residual B = E[G − f | S = 1]. Subtracting the full-purchase value yields

> J(q) − J(1) = p E[c − G | S = 1] = p (M − B).

At p = 0 the difference is zero and both conditional means are undefined. Given positive coverage, underprediction reverses the expected saving exactly when B exceeds M. For q = 1{f > c}, disagreements with q* imply |g − c| ≤ |g − f|. Thus

> J(q*) − J(q) ≤ E[ |g − f| 1{q ≠ q*} ].

These elementary identities motivate conditional diagnostics. A small overall prediction loss alone does not certify a positive margin on selected cases. Even paired simulation supplies noisy realizations of g. Choosing retrospectively from realized G would give an infeasible benchmark.

---

# 2   Contact and hidden changes

Each drive has position x, velocity v, mass M, damping D, linear and cubic stiffness k and h, clearance b, contact stiffness L and negative-side multiplier r. Positive parts are denoted by [·]₊. At each 0.08 step we update velocity first and then position.

> F = L([x − b]₊ − r[−b − x]₊)

> M a = 3 clip(u, −1, 1) − Dv − kx − hx³ − F

Position and velocity start uniformly within ±0.9 and ±1 and are limited to ±3 and ±4. Mass and clearance receive independent uniform multipliers in [0.8, 1.2] and [0.82, 1.18]. A switch occurs at zero-based step 11, step 18 or never with equal probability. At a switch, clearance falls to 74%, contact stiffness rises to 140%, and mass and damping change by plant.

| Split | Drive | M | b | L | r | Mass ratio | Added D |
|---|---|---|---|---|---|---|---|
| Fit | Soft | 1.00 | .56 | 9 | 1 | 1.35 | .30 |
| Fit | Spring | 1.20 | .45 | 16 | .8 | .75 | .10 |
| Fit | Jaw | .80 | .34 | 28 | 1 | 1.65 | .50 |
| Fit | Rail | 1.10 | .29 | 34 | .5 | .68 | .70 |
| Tune | Brake | .92 | .48 | 21 | .6 | 1.60 | .80 |
| Tune | Buffer | 1.25 | .32 | 38 | 1 | .60 | .35 |
| Test | Hard | .96 | .25 | 52 | 1 | 1.70 | .40 |
| Test | Asymmetric | .77 | .36 | 41 | .08 | .72 | 1.20 |
| Test | Payload | 1.52 | .42 | 24 | .45 | 2.00 | .05 |

Actual prefix contact means any nonzero F in the first 16 actions. Contact depends on the trajectory. An early switch may leave observable evidence. The late switch has not happened when the sensing decision is made. Neither event label enters the predictor.

---

# 3   What the controller knows

During the first 16 actions a constant offset A is uniform within ±0.32. A reading m = A + ε with noise SD 0.05 compensates this offset. The gate records position, velocity, nominal command, finite-difference acceleration and contact load with noise SD 0.08. At the branch, the actuator offset becomes B = clip(σA + η, ±0.4), with a 45% sign reversal probability and noise SD 0.07. This change is distinct from the mechanical switch.

All arms receive a cheap reading z = B + noise of SD 0.18. The pilot correction is P = clip(0.55z, ±0.4). The paid reading is a single clipped sample of B with noise SD 0.045. All noise here is Gaussian. Both branches use P until the delivery time. The paid branch then uses the precision sample, while the other keeps P. Both apply the same feedback law and command bounds.

> E = x² + 0.18v²     Y = exp(−E / 0.06)     success = 1{E < 0.04}

## Timing and utility

A remaining horizon of 16 actions permits delays of 0, 4, 8 and 12. Delivery after 16 actions cannot affect the state. We assert identical outcomes there and exclude those pairs from savings. A separate stale comparator uses clipped m until delivery. The primary price is 0.01 or one point. Pilot acquisition is common. Latency acts through the simulated trajectory. There is no extra charge for training, inference or sensor installation.

Within each controller and delay, let ρ be its purchase fraction. Uniformly reallocating purchases without replacement has expected reward E[Y₀ + ρ(G − c)] in that cell. The advantage over this reference equals the cell covariance of q and G. The rest of the contrast to full purchase is the effect of volume. Post hoc contact subsets do not have separately matched volumes.

---

# 4   A controller-dependent gain estimate

## Prior mismatch

Ignoring truncation and approximating the uncertainty around m as Gaussian yields a two-component surrogate. Let τ = 0.05² + 0.07², R = 0.18² and K = τ/(τ + R). The likelihood ratio between a preserved and reversed sign gives an approximate conditional mean sign s.

> s = tanh(mz/(τ + R) + 0.5 log(0.55/0.45))

> μ = Kz + (1 − K)ms     V = KR + (1 − K)²m²(1 − s²)

The within-component variance is KR. The remaining term reflects sign ambiguity. Use 30[V + (μ − P)² − 0.045²] as a scaled proxy for reducible squared offset error. It ignores saturation and the nonlinear utility. A motor that already corrects errors quickly may gain little from improved sensing.

## Mechanical response and calibration

We regress acceleration on centered position, velocity and command with a 0.02 ridge penalty. Residuals, recent changes, signed loads, saturation, motor slopes and risk interactions supplement the pilot features. A unit-penalty ridge regression with a nearly unpenalized intercept estimates paired gains at each delay.

Three folds keep every start and delay from one controller together. We group out-of-fold scores by delay and negative first motor coefficient, with cuts at 0.75 and 2.5. Within each group we sort scores, compute mean gain in equal-count bins and fit a nondecreasing sequence by least squares. Linear interpolation at the full-fit score uses constant endpoints. The final forecast averages the eight-bin and twelve-bin estimates.

> Buy when the forecast exceeds the price. This is a point decision without a calibrated confidence guarantee.

Monotonicity inside source groups does not ensure calibration under changed mechanics. The prior uses known noise scales and sign frequencies, a potential advantage over deployment with uncertain sensors.

---

# 5   Motor training and selection

The common deterministic command is tanh(w · φ) with φ = (x, v, x|x|, v|v|) and initialization (−0.48, −0.46, 0, 0). Motor training uses clean actuation on each controller’s own mechanical configuration. The discounted stage reward is −x² − 0.12v² − 0.015u² after stepping with bounded actuation. Discount is 0.95. Sensing is fitted separately on noisy paired trajectories.

| Family | Update used in this experiment |
|---|---|
| PPO | Four passes, likelihood ratio clipped to [0.8, 1.2] |
| A2C | One synchronous advantage step per rollout |
| TRPO | Four-dimensional Fisher solve, damping 0.02, KL cap 0.01 |
| SAC | Squashed Gaussian, twin Q, entropy weight 0.025 |
| TD3 | Smoothed target, twin Q, delayed actor every other update |

On-policy methods use Gaussian exploration with SD 0.23, a fitted value baseline and standardized Monte Carlo advantages. TRPO accepts a positive surrogate improvement within the KL limit or leaves weights unchanged. Off-policy training uses 16 replay updates per epoch at batch size 16,384. Each controller receives 24 epochs of 32 actions across 12,288 parallel starts, or 9,437,184 transitions.

## Scope of the comparison

These are compact feedback implementations with a stabilizing initial policy. Environment steps are matched. Optimizer steps, computation and convergence are not matched. The comparison asks whether one acquisition policy transfers across the resulting motor families. It cannot rank the general capabilities of the five algorithms.

For each new design we trained 60 fresh parameter rows, three per source plant and family. Each row generated 96 starts with paired outcomes. Decisions were reviewed on a common panel of 120 separately trained controllers and 192 starts each. This isolates development comparisons from the final mechanical configurations.

---

# 6   Sequential development and verification

![Development history](rounds.png)

Figure 1. Each point uses a new training seed. The shared validation panel makes the curve a record of selection, not a set of independent replications.

We started with absolute signals and introduced controller slopes, load summaries and a sign-mixture model. Later trials considered disagreement across source plants, economic thresholds, local dynamics, saturation, source-specific vetoes and forecast calibration. Rounds 9–15 output shifted decision scores. Comparing their squared errors with genuine gain forecasts would be misleading.

The protocol selected the highest unrounded validation net. Round 20 scored 88.520420 against 88.520237 for round 19. This margin is too small to attribute improvement to bin averaging. We locked the selected weights before testing. A scoring dimension error in round 6 was corrected using its original training data. A missing test file was regenerated with the same seed.

## Inference unit

Seeds 6401–6424 each contribute 15 newly trained motors, 192 starts per motor and four timely delays per start. The primary result uses a paired t interval on 24 seed means. No delay or start counts as an independent training replicate. The test conditions on a single frozen gate and fixed task set. It does not integrate over retraining the entire selection pipeline. Subgroup intervals are exploratory without multiplicity adjustment.

---

# 7   Positive net return with lower success

| Strategy | Net points | Difference from full purchase |
|---|---|---|
| Buy every timely packet | 89.4483 | 0 |
| Keep pilot | 86.8686 | −2.5797 |
| Use stale estimate while waiting | 86.8365 | −2.6119 |
| Uniform allocation at matched volume | 89.1539 | −0.2945 |
| Previous A147 on these trajectories | 89.4073 | −0.0411 |
| Locked A148 | 89.5092 | +0.0609 |

The primary difference was +0.0609 [0.0266, 0.0951]. The advantage over matched random purchase was +0.3554 [0.3213, 0.3894]. Cutting volume at random would have lost 0.2945 points. Targeted selection recovers that loss with little remaining surplus. The gain over the previous rule was +0.1019 [0.0757, 0.1281]. This comparison holds the evaluated trajectories fixed, although the earlier rule was trained on different data.

## Where the saving goes

Of 276,480 usable opportunities the gate skipped 82,145. Avoiding the price saved 0.2971 points per opportunity, while foregone terminal utility cost 0.2362. Success fell from 94.6148% to 94.4976%, a paired difference of −0.1172 percentage points [−0.1656, −0.0688]. A requirement to preserve success exactly would rule out this policy.

> At one point per packet, the skipped set could absorb only about 0.205 points of additional mean value before the saving disappeared.

An economic advantage on this score is not a safety result. A different loss near the success threshold or a different price can reverse the decision. Deployment would require a declared limit on failures, an independent check of that limit and a fallback when conditions change.

---

# 8   Opposing effects across motor policies

![Transfer by motor and configuration](transfer.png)

Figure 2. Net points relative to buying every usable reading. The same gate and price apply to every controller.

| Motor | Purchased | Net difference | 95% interval | Actual gain on skips |
|---|---|---|---|---|
| PPO | 90.18% | −0.158 | [−0.194, −0.121] | +2.605 |
| SAC | 81.51% | +0.287 | [+0.193, +0.382] | −0.555 |
| TD3 | 70.57% | +0.346 | [+0.217, +0.475] | −0.176 |
| TRPO | 19.21% | −0.009 | [−0.062, +0.044] | +1.011 |
| A2C | 89.97% | −0.162 | [−0.201, −0.124] | +2.620 |

On hard stops, PPO, A2C and TRPO lose 0.497, 0.491 and 0.730 points respectively. SAC and TD3 gain 0.895 and 1.106. On payload, TD3 instead loses 0.343. The positive pooled estimate depends on the mixture of policies and plants. Buying more frequently cannot by itself certify that the remaining skipped packets are dispensable.

A precise offset estimate can lower terminal utility when the pilot error partially compensates imperfect feedback. The study does not identify that mechanism separately from actuator saturation and finite-horizon dynamics.

---

# 9   The failure hidden by mean squared error

![Calibration on skipped cases](bias.png)

Figure 3. Predictions compared on the same opportunities skipped by the frozen rule. The reference set is selected by A148, not independently by each estimator.

| Predictor | Overall MSE | Mean on skips | Mean on contact skips |
|---|---|---|---|
| Previous A147 | 0.008716 | +0.111 | +0.907 |
| Raw current ridge | 0.008009 | −2.810 | −3.468 |
| Calibrated A148 | 0.007302 | −1.780 | −2.346 |
| Realized gain | — | +0.795 | +0.885 |

MSE uses squared utility units. Conditional means are points. On the 61,786 skipped contact observations, mean residual by seed is +3.234 [3.069, 3.399]. The pooled mean differs slightly from the equal-seed estimate. The previous method has a smaller signed error here despite larger global MSE. Cancellation can also produce small signed errors.

Under contact, the forecast margin of 3.346 points shrinks to a realized margin of only 0.115. The net advantage over full purchase is +0.039 [−0.007, +0.086]. For contact-free prefixes it is +0.104 [+0.080, +0.127]. These are observational strata. Conditioning on contact selects different initial states and controllers.

## Does timing change the residual?

In an exploratory paired seed comparison following contact, late versus early switches increased realized gain on skips by 0.412 points while forecasts fell by 0.439. The residual increased by 0.851 [0.505, 1.197]. Against static dynamics it increased by only 0.139 [−0.161, 0.439]. These conditional sets need not contain the same states. The evidence supports a timing contrast, not a general causal claim that switches amplify underestimation.

---

# 10   Timing, price and omitted features

![Switch timing and price sensitivity](price.png)

Figure 4. The cost sweep changes the threshold on a fixed forecast. Intervals are marginal. Prices are expressed in points in the text.

With a switch before the decision the advantage is +0.114 [0.060, 0.169]. With a future switch the estimate is +0.010 [−0.043, 0.063]. On the latter skips, the forecast is −1.926 and the observed gain +0.967. A static plant yields +0.059 [0.022, 0.096]. A future event cannot be detected from its effects before it occurs. It can only be incorporated through a predictive distribution or a later decision.

At prices of 0.2 and 0.5 points, the rule loses 0.025 and 0.031 points respectively. At two points it gains 0.404. The economics of the sensor matter.

| Full minus refitted alternative | Net points | 95% interval |
|---|---|---|
| Without monotone calibration | −0.0083 | [−0.0179, +0.0013] |
| Without local response block | −0.0178 | [−0.0239, −0.0116] |
| Without smooth strength features | −0.0268 | [−0.0394, −0.0143] |
| Without risk and related blocks | +0.0668 | [+0.0394, +0.0941] |
| First design | +0.0847 | [+0.0536, +0.1158] |

All alternatives use round 20 fitting data. The composite removal cannot isolate the prior. A simpler model can score better. None of these post-lock comparisons changed the deployed rule.

---

# 11   Transfer to a second simulator

We copied the 120 hard-stop controllers into a MuJoCo slide joint with mass 0.95, stiffness 0.85, gear three, damping 0.28 and a change to 1.4 at the scheduled switch. Each action lasts eight 0.01 substeps. Each configuration uses 48 starts per controller. The free and blocked runs share initial draws, noise and event schedules. Adding opposing rigid stops at a clearance of 0.38 changes the available motion. Only 1,816 of 5,760 blocked starts touch a stop during the prefix.

| Intervention | Net gain over full purchase | 95% interval |
|---|---|---|
| Free slide | +0.839 | [+0.677, +1.002] |
| Stops present | +0.515 | [+0.385, +0.644] |
| Paired change | −0.325 | [−0.414, −0.235] |

The intervention measures the effect of installing stops, including trajectories that never touch them. It differs from conditioning on realized contact. The average remains positive, but TRPO loses about 0.735 points with stops. Weak transferred motors can leave little value for further sensing. The experiment changes mechanics and solver together and does not identify a pure simulator effect.

## Compute sensitivity

Two further jobs prolonged motor training to 96 epochs with replay batches of 32,768. The frozen gate gained 0.088 and 0.063 points on these jobs. Different widths and replication counts preclude a hardware comparison. With only two new streams these are descriptive checks.

Hardware sampling every 200 ms gave mean utilization of 65.1% on a laptop RTX 3070 and 97.6% on an RTX 3090 for the longer jobs. Concurrent jobs can observe the same device activity. These numbers do not measure the fraction of peak floating-point throughput.

---

# 12   Interpretation and reproducibility

The strongest evidence concerns a mismatch between average forecast accuracy and the value of skipped measurements. It does not show that monotone recalibration causes an economic gain. No improvement over full purchase was established specifically on contact or late-switch subsets. The systems are one-dimensional, with a single actuator, known sensor model and simulated counterfactual outcomes.

## Relation to prior work

[Act-Then-Measure](https://arxiv.org/abs/2303.08271) and [Robust Active Measuring](https://arxiv.org/abs/2312.11227) address decisions over costly observations. We evaluate one sensing action under fixed continuation controllers. [Causal isotonic calibration](https://arxiv.org/abs/2302.14011) studies calibration of heterogeneous effects. Our direct paired labels and binned interpolation do not inherit guarantees for observational data. Our motor implementations draw on [actor-critic methods](https://proceedings.mlr.press/v48/mniha16.html), [PPO](https://arxiv.org/abs/1707.06347), [TRPO](https://proceedings.mlr.press/v37/schulman15.html), [SAC](https://proceedings.mlr.press/v80/haarnoja18b.html) and [TD3](https://proceedings.mlr.press/v80/fujimoto18a.html).

## What would falsify the next hypothesis?

A future study should learn the residual on out-of-fold proposed skips. Skip only if a conservative upper estimate of conditional gain falls below price. Evaluate it at matched purchase volume against the present policy and random allocation. A second decision after an observed change would need a separately priced sensing action. Reserve new plants and new full-pipeline seeds before tuning. Reject the modification if it buys almost everything or fails to preserve success under a prespecified tolerance.

## Audit trail

The [study directory](https://github.com/aitachi/Aitachi-Hand/tree/main/hands-rl/paper_a/contact_value) includes the internal protocol (ec5fc58), selected weights and lock (97bdebe), individual reviews, training curves, paired outcomes, seed contrasts and checksums. The previous rule is archived alongside it. The internal lock records chronology and does not constitute external preregistration. Hardware experiments, independent laboratory replication and a comprehensive novelty review remain outstanding.
