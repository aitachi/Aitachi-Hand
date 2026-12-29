# When is a robot safe to skip a measurement?

## Conditional utility and success screening under changing contact dynamics

Research draft A149   /   Simulation   /   29 December 2026

A profitable sensing rule can still turn successful episodes into failures. We study this distinction using a precision measurement of actuator bias, five motor-policy families and nonlinear drives with abrupt changes in contact mechanics. A closed-loop Gaussian response model proposes contexts for sharing data. Within each context we screen empirical upper estimates of measurement utility and success advantage separately.

Twenty sequential training and review cycles selected a rule before testing 24 new training seeds. On 552,960 paired opportunities, it skipped 19.55% of readings. Relative to full purchase, net utility improved by 0.234 points on a 100-point scale and success increased by 0.139 percentage points. The pooled advantage concealed declines for PPO, A2C and changes that occurred after the decision.

A two-link MuJoCo arm showed a positive pooled effect but lower net utility than the previous estimator. In a separate ORCA manipulation audit, every omitted packet on the primary held-out panel occurred on a failed trajectory. Moving the decision earlier did little to resolve this problem.

> The frozen rule passed the aggregate comparison and failed the prespecified family-level success requirement.

Our main finding is a discrepancy between profitable selection, calibrated conditional prediction and preservation of individual successes. A post hoc restriction incurred no observed losses in a fresh-start diagnostic but saved only 0.159% of readings. Neither that observation nor the estimated upper scores provide a safety guarantee.

---

# 1   A decision with two costs

A motor trained to stabilize a mechanical system can compensate an actuator offset using a cheap signal. A second, more precise packet may arrive too late to help. It can also remove an error that happened to assist the motor. We study the decision to skip one usable packet, with both the terminal objective and a binary success criterion held fixed.

For observed context H let G = Y₁ − Y₀ be the utility added by the packet and D = S₁ − S₀ the corresponding change in binary success. Subscripts denote purchase and omission. For a decision a(H) equal to one on omission, subtracting full purchase gives

> ΔJ = E[a(c − G)]     and     ΔS = −E[aD].

We seek high E[a] at price c = 0.01 subject to ΔJ ≥ 0 and ΔS ≥ 0. The constraints differ because an improvement in continuous utility need not move a state across the success threshold. For any set of skips we also report both discordant counts, including cases rescued by omission.

## A sufficient condition and its failure mode

Partition contexts into observed cells C. Suppose a is constant within each cell. If U and W simultaneously upper-bound the conditional means of G and D in every selected cell, the rule a = 1{U < c, W ≤ 0} satisfies both constraints by taking conditional expectations. With p equal to the skip fraction, for p > 0,

> ΔJ ≥ E[a(c − U)] − p E[(E[G | C] − U)₊ | a = 1].

The analogous inequality for ΔS replaces c by zero, G by D and U by W. The bounds follow from splitting each error into positive and negative parts. They expose the effect of undercoverage on selected cells. The premise is a population property. A fitted standard error does not establish that premise.

---

# 2   Closed-loop propagation of sensor error

For 16 actions the drive carries offset A sampled uniformly within ±0.32. The controller subtracts m = A + noise with SD 0.05. At the sensing decision, B becomes a clipped, noisy copy of A with a 45% sign reversal, innovation SD 0.07 and limits ±0.4. The pilot P clips 0.55z to these limits, where z observes B with noise SD 0.18. The optional packet clips a fresh observation with noise SD 0.045. The pilot is identical in both arms during the wait.

For the proposal model only, ignore clipping and set τ = 0.05² + 0.07², R = 0.18² and K = τ/(τ + R). The two sign hypotheses give the approximate first two moments

> s = tanh(mz/(τ + R) + ½ log(0.55/0.45))

> μ = Kz + (1 − K)ms     V = KR + (1 − K)²m²(1 − s²).

A two-state linearization around the target approximates the future position and velocity. With feedback coefficients w₀ and w₁, nominal stiffness 0.7, damping 0.4, mass M and compensation residual e, the update is

> v′ = v + 0.08 [(3w₀ − 0.7)x + (3w₁ − 0.4)v + 3e] / M

> x′ = x + 0.08v′.

Propagate the state without forcing to obtain h. Let T be the terminal response to unit error throughout and P(d) the response to unit error beginning at delivery. If b indicates purchase, let r = T − bP(d). Terminal mean and covariance are approximated by

> h + r(μ − P)     and     Vrrᵀ + b × 0.045² P(d)P(d)ᵀ.

The actual simulator retains nonlinear feedback, changing inertia, clipping and compliant contacts. None of the scheduled events are supplied to this approximation.

---

# 3   Integrating utility and screening cells

For terminal state X, define Q = diag(1, 0.18), E = XᵀQX, Y = exp(−E/0.06) and S = 1{E < 0.04}. For a Gaussian approximation, write u and L for the mean and covariance of Q raised to power ½ times X. Completing the square gives

> F(u,L) = det(I + L/0.03)^(−½) exp[−uᵀ(I + L/0.03)⁻¹u / 0.06].

This integral differs from applying the exponential to mean energy. Let f(M) be the difference between the two integrated utilities. The selected model combines the responses at M = 0.8 and M = 1.5 using their mean plus 0.05 times their absolute difference.

## How observations become a decision

Split this score at −0.04, −0.015, −0.005, 0, 0.005, 0.008, 0.012 and 0.022. Stratify by delivery delay and controller family, sharing data across families only below −0.005. In each cell of n paired continuations compute the sample mean m and the larger of the following uncertainty estimates for each target separately.

> e₁ = population SD of the cell observations / √n

> e₂ = 0.5 √[J/(J − 1) Σj (Σi in j (targetᵢ − m))²] / n

Here J counts represented source plants. Buy by default below two sources or 25 observations. Otherwise use U = mean G + 1.1 max(e₁,e₂) and W = mean D + 1.65 max(e₁,e₂). Only skip when both tests pass.

These multipliers were tuned. They have no nominal confidence level. In particular, observing no discordant successes gives zero sample dispersion even in a small cell. The estimate can miss rare harm.

---

# 4   Experimental controls

The drive integrates velocity then position at 0.08 intervals with command bounded by one. Forces comprise a gain-three actuator, viscous damping, linear and cubic springs, and unilateral compliant stops with unequal side stiffness. At step 11, 18 or never, with equal probability, clearance shrinks by 26%, contact stiffness rises by 40%, and damping and inertia change. Initial mass and clearance vary by ±20% and ±18%. A prefix contact requires nonzero simulated contact force, not a scheduled change.

A learned motor maps (x, v, x|x|, v|v|) to one bounded command through a tanh. The motor starts from stabilizing weights (−0.48, −0.46, 0, 0). Training uses clean actuation with a discounted penalty on position, speed and action. Policy fitting is separate from the purchase decision. Both continuations have the same controller, pilot signal, command limits and horizon. Delivery at 0, 4, 8 or 12 of 16 remaining actions is usable. At 16 the two outcomes must coincide and are excluded.

| Motor | Compact update | Key setting |
|---|---|---|
| PPO | Clipped likelihood ratio | Four passes, clip 0.2 |
| A2C | Synchronous advantage | One actor step |
| TRPO | Empirical Fisher solve | KL cap 0.01 |
| SAC | Squashed Gaussian with twin Q | Entropy weight 0.025 |
| TD3 | Smoothed target with twin Q | Alternate actor steps |

Each fresh policy receives 24 epochs of 32 steps over 6,144 parallel starts, totaling 4,718,592 transitions. Off-policy replay uses 16 updates per epoch with batches of 16,384. Exploration and optimizer steps differ. The experiment compares the sensing rule across motor families, without claiming a ranking of standard benchmarks. The drive definitions and motor updates are inherited from A148.

---

# 5   Selection and independence

![Development rounds](rounds.png)

Figure 1. The bar colors identify constraint failures and the selected fit. Consecutive differences also reflect changing training seeds.

Each round trained 40 policies, two per source drive and family on four drives. We obtained paired continuations from 384 starts per policy. Every fit was scored and reviewed before the next design. A fixed validation set of 120 earlier policies on two other drives provided 92,160 comparisons. This shared panel served selection only.

The protocol required nonnegative mean utility and success differences overall and within each family on development data. Among qualifying fits we maximized skipped volume. Round 15 skipped 24.06%, with a net gain of 0.531 points. Round 20 skipped 22.96%. We froze round 15 before opening the transfer evaluation.

## Confirmatory scope

Three test configurations have a hard stop, asymmetric compliance and a heavy payload. They were known from earlier work, with new training and rollout draws here. Seeds 8401–8424 each contribute 15 controllers, 384 paired starts per controller and four actionable delays. Intervals use 24 paired seed means with Student t quantiles. We condition on the selected rule. We do not count all branches as independent replicates. Exploratory subgroup intervals are unadjusted.

---

# 6   Where the saving comes from

![Independent servo results](servo.png)

Figure 2. Changes from full purchase with 95% paired intervals. Success is a difference in percentage points. Late denotes an unobserved future mechanical change.

Across all timely opportunities, 108,081 packets were skipped. Net value rose from 89.5375 to 89.7712, a gain of 0.2337 [0.2155, 0.2519]. Success rose from 94.8638% to 95.0031%, a difference of 0.1393 [0.1028, 0.1757] percentage points. There were 1,283 lost and 2,053 recovered successes. Two of 24 seed blocks had a negative success difference.

A uniform random allocation matched to each controller and delay would have scored 0.3018 points below the new rule. This comparison uses expected random allocation, without simulation noise from another permutation.

On these same starts the A148 predictor gained 0.0655 points over full purchase but lost 0.0774 percentage points of success. The new rule gained 0.1682 [0.1471, 0.1893] points over A148. The two rules were fitted on different data and use different signals, including the motor family available here.

---

# 7   Why the primary safety test failed

| Motor | Skipped | Net points | Success change (pp) | Lost | Recovered |
|---|---|---|---|---|---|
| PPO | 6.24% | +0.0065 | −0.0199 | 26 | 4 |
| A2C | 3.29% | +0.0149 | −0.0298 | 54 | 21 |
| TRPO | 62.56% | +0.2782 | −0.0045 | 5 | 0 |
| SAC | 12.90% | +0.4179 | +0.4105 | 635 | 1,089 |
| TD3 | 12.75% | +0.4511 | +0.3400 | 563 | 939 |

In the main sample the PPO net contrast rose from −0.1403 points for A148 to +0.0065 [0.0002, 0.0128]. A2C rose from −0.1473 to +0.0149 [0.0032, 0.0265]. These are small gains. On additional starts for the same motors, the PPO advantage changed sign in one panel. A robust reversal of its economic deficit remains unconfirmed.

The prespecified requirement was a nonnegative lower interval endpoint for success overall and for both PPO and A2C. PPO produced [−0.0331, −0.0067] and A2C [−0.0498, −0.0098] percentage points. Both failed. The pooled increase is driven by SAC and TD3 and should not be used to authorize deployment.

## Scheduled changes

Following observed contact, success rose by 0.156 [0.102, 0.210] percentage points. When the mechanical switch occurred after sensing, it fell by 0.1385 [−0.2050, −0.0721] despite a positive net gain of 0.144 points. Contact status and event timing intersect. An earlier contact may be observed without conveying evidence of a later independent switch.

---

# 8   Empirical upper estimates miss the target

![Upper scores on omitted measurements](bias.png)

Figure 3. All three quantities use the same skipped opportunities within each group. An observed mean above the upper score is evidence against reliable conditional coverage.

On the selected set, predicted mean gain was −1.287 points, with an upper score of −1.064. Realized gain was −0.196. Averaging the excess over the upper score within each seed gave +0.866 [0.769, 0.963] points. In the contact and late-switch subsets the excesses were +1.177 [1.045, 1.309] and +1.396 [1.206, 1.587].

The previous estimator underestimated contact gains by 3.342 points on its own skips and the current one by 1.456 on its own skips. The apparent improvement is partly selection. On the current contact skips the old estimator has a seed-mean residual of 1.383 points versus 1.451 for the new estimator. These results provide no evidence of a general calibration fix.

> The rule can earn a positive return whenever skipped readings are worth less than price, even with severe underestimation. Success requires a second check.

---

# 9   What changed the outcome?

The following alternatives refit the table on the identical round 15 sample. All use the frozen evaluation trajectories. Net and success entries are differences from purchasing every timely reading.

| Design | Skipped | Net points | Success change (pp) |
|---|---|---|---|
| Full model | 19.55% | +0.2337 | +0.1393 |
| Means without margins | 23.08% | +0.2346 | +0.0647 |
| No shared negative cells | 16.79% | +0.1825 | +0.1179 |
| Utility at mean energy | 17.00% | +0.1756 | +0.0942 |
| One nominal mass | 19.19% | +0.2234 | +0.1326 |
| No source error term | 19.93% | +0.2325 | +0.1315 |
| No success test | 22.06% | +0.2366 | +0.0734 |
| Offset risk and state bins | 20.23% | −0.0450 | −0.1624 |

Replacing the Gaussian integral with the exponential of mean energy cost 0.0581 [0.0476, 0.0686] points. Suppressing cross-family sharing cost 0.0512 [0.0419, 0.0605]. The no-margin variant uses empirical means including cells with fewer than two source plants if the sample threshold passes. It is not a clean test of margin size alone.

Removing the success screen raised buying savings but reduced the success advantage by 0.0658 [0.0448, 0.0868] percentage points. The estimated net difference of −0.0029 [−0.0115, 0.0056] for the full model versus this variant was inconclusive. The screen changes the tradeoff without certifying safety. The risk-only replacement changes bin boundaries and feature construction jointly.

---

# 10   Transfer to a two-link robot

![Two-joint arm](arm.png)

Figure 4. Both joints contribute to the terminal criterion. Only the shoulder receives an optional precision measurement.

We copied the hard-stop controllers to a horizontal MuJoCo arm with two revolute joints, coupled inertia, joint limits and link lengths 0.65 and 0.55. The elbow used the same fixed feedback in both continuations. Shoulder damping could change from 0.35 to 1.5. Each action lasted eight 0.01 substeps. A common set of 48 starts per seed across five motor types generated 23,040 actionable comparisons. The acquisition rule had no arm calibration.

The gate skipped 14.90%, gaining 0.570 [0.455, 0.685] points and 0.660 [0.428, 0.891] percentage points of success versus full purchase. It lost 32 successes and recovered 184. Absolute success remained low, rising from 52.29% to 52.95%.

The previous A148 rule scored 0.220 [0.120, 0.320] points higher than A149. The ranking therefore reversed across tasks. Joint limit force sampled at action boundaries is a proxy for constraint activation. This experiment does not validate free-space reaching, dexterous manipulation or hardware transfer.

---

# 11   ORCA and the missing opportunity

We used the ORCA v2 MuJoCo hand with a fixed wrist and three active digits, six friction combinations and 28 mm caps. A precision packet reveals the initial friction pair. Before control step two both branches use the nominal hint. Steps two through nine use either the packet or a common prior of 1.2 and 0.003 m. On half of starts the material changes at step five. The same frozen controller and contact safeguards apply in each branch.

The hand uses different observations and outcomes. We refit cell means by profile and spin error on policies 11, 22 and 33. At least eight samples were required. We transferred the two multipliers, with binary success as utility. This is a procedure transfer. Policies 44, 55 and 66 were reserved. Strict success requires an airborne 360–370° rotation, finger work and alternation, at least two supporting fingers, bounded force, low slip and final speed, and the full trajectory.

| Profile | Trials | Reached decision | Skips | All successful | Adaptive successful |
|---|---|---|---|---|---|
| Round | 72 | 72 | 0 | 38 | 38 |
| Oval | 72 | 14 | 13 | 0 | 0 |
| Hexagonal | 72 | 0 | 0 | 0 | 0 |
| Total | 216 | 86 | 13 | 38 | 38 |

All 13 skipped measurements occurred on failed oval trials. Never buying achieved 41 successes. Counting early terminations as saved purchases would inflate coverage. In a post hoc first-action experiment, calibration policies 77 and 88 and test policies 99 and 110 used round, mildly elliptical and hexagonal profiles. The rule skipped 48 of 72 and succeeded 14 times versus 13 for full purchase. Only one skip ended successfully. No useful transfer to hexagonal manipulation was demonstrated.

---

# 12   How much safety did vetoes buy?

After seeing the primary failure, we ran two diagnostics on fresh starts using the same 360 motors. Each diagnostic used 768 starts per motor and four delays, giving 1,105,920 opportunities. These are exploratory and share policy uncertainty with the main panel.

## Reject historically unsafe contexts

We split the original omissions by family, delay, energy at 0.003 and 0.03, and whether both |m| < 0.09 and |z| < 0.16. Keep only cells with no historical losses and at least 32 examples for every switch category, whose mean gain plus one standard error lies below price in every category. Event labels are used in offline screening only. This reuses the primary panel for calibration and consumes its independence for this diagnostic.

The veto saved 12.292% of readings. Eleven successes were lost and none recovered. Eight losses involved PPO and three TRPO. A2C, SAC and TD3 bought every reading. No observed harm on calibration data did not transfer.

## Near-target restriction

A second diagnostic restricted frozen skips to delay 12, |m| < 0.05, |z| < 0.09 and current energy below 0.001. Only 1,754 readings were omitted, or 0.159%. No paired success changed. The net advantage was +0.00116 points. SAC and TD3 made no omissions. PPO and A2C saved 0.175% and 0.106% respectively.

> Zero observed discordance is not a population guarantee. A zero-width paired interval here is an artifact of a constant observed difference.

This narrow restriction almost abandons the economic objective. It illustrates why both coverage and harm must be reported and why an untouched replication would be needed before adopting a new intervention.

---

# 13   Scope and reproducibility

## Relationship to prior work

[Act-Then-Measure](https://arxiv.org/abs/2303.08271) separates control from costly observation decisions. [Robust Active Measuring](https://arxiv.org/abs/2312.11227) considers uncertainty in the decision model. Here the motor is fixed at query time, and matched simulated branches directly reveal downstream utility and success differences. We make no claim that separating actions, integrating Gaussian responses or using standard errors is new.

The relevant empirical contribution is the joint audit of economic benefit, conditional forecast errors, lost successes and eligibility. Motor training draws on [PPO](https://arxiv.org/abs/1707.06347), [actor-critic methods](https://proceedings.mlr.press/v48/mniha16.html), [TRPO](https://proceedings.mlr.press/v37/schulman15.html), [SAC](https://proceedings.mlr.press/v80/haarnoja18b.html) and [TD3](https://proceedings.mlr.press/v80/fujimoto18a.html).

## Audit and limits

The [repository](https://github.com/aitachi/Aitachi-Hand/tree/main/hands-rl/paper_a/bound) contains the internal protocol 81c33f8, selection lock 0ca3c07, reviews, motor learning curves, outputs and executable analyses. This internal chronology is not an external preregistration. ORCA branches were generated before selection and scored after freezing. Later diagnostics are explicitly separated.

The 20 fits and 24 validation blocks used 5,473,566,720 environment transitions on a laptop RTX 3070. Device utilization averaged 49.5% across fits and 88.7% across validation jobs. Concurrent jobs can report overlapping activity. A speedup over other hardware was not measured.

The small number of source laws, known noise scales, simulated counterfactuals and legal access to policy identifiers limit generality. An independent study should repeat selection on new mechanisms, budget calibration trajectories, and evaluate rare losses under a declared tolerance with fresh policy seeds. A deployable safety guarantee and hardware validation remain open.
