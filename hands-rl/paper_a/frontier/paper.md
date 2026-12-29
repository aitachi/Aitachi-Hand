# When is one measurement enough?

## Joint timing and order budgets for delayed robotic sensing

Paper A   /   Study A152   /   Simulation manuscript

A robot can decide both when to measure and whether the expected improvement justifies another purchase. We study this distinction by training budget-conditioned acquisition policies, comparing them on paired physical histories and allowing deployment only when simultaneous bounds support success preservation, positive savings, nonnegative net utility and a limit on upper-tail loss.

Across five motor families and three held-out contact tasks, a calibrated choice among four timing policies qualified 13 of 40 groups, compared with six for a single default policy under the earlier screen. Mean readings fell by 3.106% against early-only. Mean success increased by 0.153 percentage points. Most of the eligibility improvement came from the policy menu. At full sample size the sharper paired test added no groups once the menu was available.

## A qualified transfer result

At eight actions of delay, suppressing second purchases passed both load groups for SAC and TD3 with fallback where needed. Against an unrestricted budget, success decreased in both families. Against early-only, success increased while saving readings. PPO, A2C and TRPO did not qualify. The baseline is therefore central to interpreting transfer.

A separate hand experiment reduced excessive forces from 36 of 72 starts to one, but no hexagonal cap met all rotation criteria. The evidence is limited to simulation, the specified distribution and fixed controller population. This is a research draft without external registration, independent laboratory replication or peer review.

---

# 01   A counterfactual about purchase timing

A second sensor request can correct a stale reading. It can also arrive too late for the motor to use it. Removing that second request after training and learning how to spend a single request are different interventions. The first holds the decision to buy early fixed. The second can change the decision itself.

## Prior work and question

[Act-Then-Measure](https://arxiv.org/abs/2303.08271) studies information acquisition in partially observed control. [Risk-constrained reinforcement learning](https://arxiv.org/abs/1512.01629) motivates controlling loss tails. [Learn then Test](https://arxiv.org/abs/2110.01052) motivates separating fitting from risk calibration. We reuse established ideas from dynamic programming and paired binomial inference.

Our earlier experiment found that suppressing repeat purchases helped a SAC controller satisfy a cost screen at eight actions of delivery delay. That result was exploratory. Here we compare four timing policies across five motor families and ask how much apparent conservatism comes from the test, how much from the candidate set and how much from genuine losses.

## Three ways the hypothesis can fail

A cap can save money while leaving the robot less successful. A sharper statistical test cannot reverse an unfavorable population difference. A controller can improve the mean on one contact task while a different load distribution breaks its assumptions. We therefore distinguish measured outcomes from certified deployment, and report zero-use fallback explicitly.

---

# 02   Action rights and physical model

## Controlled drive

A nonlinear spring with unilateral asymmetric walls evolves for 32 actions. For a motor command u, residual bias b, mass m, damping d, stiffness k, cubic term h and contact force F, the integration before state clipping is

> v' = v + 0.08 [3 clip(u+b, −1, 1) − d v − k x − h x³ − F] / m
> x' = x + 0.08 v'

Initial mass and wall clearance vary by ±20% and ±18%. A mechanical change at action 11 or 18, or no change, is selected uniformly. It modifies mass and damping, reduces clearance by 26% and raises wall stiffness by 40%. The motor uses a linear map on x, v, x|x| and v|v| followed by tanh.

An offset A drawn uniformly on [−0.32,0.32] is corrected with Gaussian noise of SD 0.05. At 16 the offset changes to A with a possible sign flip (probability 0.45) plus noise of SD 0.07. Law 1 adds noise of SD 0.14 at a late mechanical change. Law 0 omits this addition. Offsets and paid corrections are clipped at ±0.4.

## Shared observations

All controllers use the same free pilot with noise SD 0.18 and correction factor 0.55. They may pay 0.01 for a reading with noise SD 0.045 at 16 and at 20. A reading samples the current bias and replaces the correction after 0, 4, 8 or 12 actions. A late order arriving at the horizon is excluded. The reference buys only at 16. Neither the future change nor the law is a policy input.

---

# 03   Joint timing and count decisions

## A finite-horizon optimum

Let H be the observed history, including outstanding orders, delivery times and the remaining budget b. At either opportunity i choose a in {0,1}, with a ≤ b and arrival before the horizon. Let c denote the price, and let Y be the terminal score. Define the terminal continuation as expected Y given the final history. The recursion is

> Q_i(H,b,a) = −ca + E[V(next history, b−a) | H,a]
> V_i(H,b) = max over feasible a of Q_i(H,b,a).

At the second decision, buy exactly when the conditional terminal-score advantage exceeds c, breaking ties by skipping. At the first, compare expected continuation values under different histories and remaining budgets. Backward induction proves optimality for the known distribution, given the fixed motor and the specified action rights. Choosing b in advance with an additional reservation price amounts to maximizing initial expected value minus that price over feasible budgets.

## Why suppressing repeats can lose value

Under a cap of one, early purchase removes the late option. With two permissions, early purchase retains it. For a simple example, take c = 0.01 and terminal scores of 0.40, 0.65, 0.60 and 0.75 for no purchase, late only, early only and both. The unrestricted optimum buys twice for 0.73. Blocking its second order gives 0.59. Reoptimizing under the cap gives 0.64.

The exact optimum cannot decrease with more permissions because the feasible set grows. An empirical advantage for a learned restricted policy may reflect approximation, different penalties or transfer error. It does not prove that extra permissions destroy information value.

---

# 04   Risk-aware training

## From optimal recursion to a fitted policy

Terminal energy E = x² + 0.18v² gives score Y = exp(−E/0.06) and success S = 1[E < 0.04]. Net reward J subtracts the purchase costs from Y. Relative to early-only, let H be a lost success, L the positive part of the reference score minus Y and Δ the paired change.

We expand all four paths under shared physical disturbances. The order probabilities at 16 and 20 determine the exact path weights under the fitted stochastic policy. The second decision conditions on the first order, current motion and residual changes between adjacent two-action windows. Prior to delivery, the simulator checks that both histories have the same physical observations.

Two networks use 11 and 23 inputs, one hidden layer of width 128 with SiLU and 40 outputs for family, delay and budget. Each minibatch independently assigns a budget of one or two. For one, the late order probability is set to zero after an early purchase. The loss uses expected path utility and entropy regularization.

> ΔY + 0.0105 × savings + 0.26 ΔS − 0.055 H
> − ν max(L−0.05,0)/0.02

Fit 15 used Adam at 0.009 for 360 updates of 131,072 sampled starts of the training population, with entropy coefficient 0.0012. Each group multiplier starts at 0.007 and is projected to [0,0.12] after adding 0.001 times the excess of the fixed-threshold tail surrogate over 0.15. Evaluation retains the actual price of 0.01. This is approximate policy optimization. The finite-horizon proof does not establish convergence of the networks.

---

# 05   Where paired calibration helps

## Proposition 1   A sign test on disagreeing outcomes

Within a fixed cell and law, let R denote rescue and H harm. The mean success difference equals Pr(R)−Pr(H). Conditional on observing m discordant episodes among n independent draws, the rescue count is binomial with m trials and parameter p = Pr(R | R or H). Thus

> ΔS = Pr(R or H) × (2p−1).

With an exact one-sided lower confidence limit pL > 1/2 the sign is positive. When m = 0 we set the lower limit to zero. An observed absence of discordances alone does not certify equality. The same argument applies to savings using zero orders versus two. Both analyses use the same paired outcomes without assuming independence within an episode.

## Combining evidence

Let C(k,n) denote the ε quantile of Beta(k,n−k+1) for positive k and zero otherwise. The earlier marginal lower bound is C(R,n) + C(n−H,n) − 1, with letters denoting counts here. On the simultaneous coverage event both bounds are valid. If pL > 1/2, a lower bound on the magnitude is also available.

> ΔS ≥ C(R,n) × (2pL−1)

This follows from Pr(R or H) ≥ Pr(R). The corresponding bound on savings uses zero orders. The method is useful when the directions of discordance differ strongly. It is powerless at a ceiling with no discordance. No margin for deterioration is introduced.

---

# 06   Net gain and tail limits

For a bounded variable of range width D and sample variance V, define h = log(2/ε). We use the one-sided empirical Bernstein radius from [Maurer and Pontil, Theorem 4](https://arxiv.org/pdf/0907.3740).

> r(n) = sqrt(2 V h/n) + 7 D h/[3(n−1)]

For net gain X = ΔJ use D = 2.02. The direct lower bound is the sample mean minus r. When the schedule is identical to the reference, paired gain is exactly zero. Let M indicate a changed schedule. With at least two changed paths and a nonnegative conditional lower bound, we can also use

> E[X] ≥ C(count M,n) × lower(E[X | M]).

Conditional on count, the selected observations follow the conditional law. Take the larger valid lower bound. A negative conditional lower bound cannot be multiplied by a lower probability bound in this way.

## Tail loss under fallback

For t in {0, 0.02, 0.05, 0.10}, obtain upper bounds U(t) on the mean of max(L−t,0) using width 1−t. Select the entire policy with probability q before the first purchase, using early-only otherwise. Its excess expectation scales by q because fallback loss is zero. Its 98% CVaR is bounded by

> min over t of [ t + q U(t)/0.02 ].

This follows from the variational definition of upper-tail CVaR. The empirical risk calculation integrates probability mass at each candidate loss and the remaining mass at zero. Scaling the loss itself by q would give an incorrect tail estimate.

---

# 07   Simultaneous selection

## Proposition 2   Best certified pure candidate with fallback

There are four candidate policies. Flexible permits both orders. Suppress maps a double purchase to early-only. Single is trained with one permission. Defer uses the Single network with its early logit threshold raised from zero to one. The second logit threshold in fit 15 is 0.35.

A cell is defined by family, known delay and whether the noisy prefix peak load exceeds 0.4. For each law, require a nonnegative success sign, positive expected savings and nonnegative lower net gain G. Disqualify candidates failing either law. For each remaining candidate the largest certified use is

> q = min(1, min over laws max over t of 0.02(0.15−t)/U(t)).

For each t the feasible use probabilities form an interval starting at zero. Union over thresholds and intersection across laws give the formula. Each mean difference scales with q. Select the largest positive q times the smaller G across laws, or the reference if none exists. This maximizes that conservative objective over the specified finite menu plus fallback.

## Error accounting

Per cell, law and candidate we use four marginal binomial endpoints, two conditional sign endpoints, two net bounds, one schedule-change probability and four excess bounds. Set ε = 0.05/(40 × 2 × 4 × 13). A union bound gives simultaneous coverage of at least 95% over calibration. Selection on that event does not require independent candidates. This covers the two laws separately. Different minimizing thresholds need not protect arbitrary mixtures or new motor populations.

---

# 08   Secondary optimization over schedules

## Can two individually unsuitable policies work together?

The primary rule chooses one policy plus the reference. An exploratory extension allows a distribution w across all four policies. Draw once before the first purchase and assign the remaining probability to the reference. Within a cell write S, C and G for vectors of simultaneous lower bounds on success change, savings and net gain. We include the magnitude bounds in Section 5. All entries may vary by law.

For each pair of thresholds, one per law, solve a linear program that maximizes a common guaranteed gain z over w ≥ 0 with sum w ≤ 1 and the following inequalities for both laws.

> S · w ≥ 0      C · w ≥ 0.000001      G · w ≥ z
> U(t) · w ≤ 0.02 (0.15−t)

If there is no positive feasible solution we use early-only. The small positive savings floor represents a stricter test than zero. Numerical feasibility is checked on the returned weights.

## Why enumeration suffices

For each law, the tail condition is a union over four half-spaces because the excess bound is linear in w for a fixed threshold. Intersecting the two unions yields the union of 16 polyhedra. Solving each linear program and taking the best feasible solution is optimal for these finite bounds, up to numerical tolerances. One threshold must serve every policy within a law. Averaging policy-specific CVaRs would not supply the required guarantee.

This secondary rule uses no new endpoint. Its feasibility follows on the original simultaneous event, although its empirical performance was outside the primary selection plan.

---

# 09   What was trained and when

![Twenty reviews](choices.png)

Figure 1. Each fit used new acquisition weights and trajectories. The orange point was frozen before validation. The tail panel is a development diagnostic.

Protocol cfd2173 specified twenty individual fits. Each used a distinct cohort of 40 previously trained motors on four contact plants. In total 11,468,800 fresh starts were expanded into four paths each. The two shared development tasks used 120 motors and 192 starts per motor, law and delay. Each run was scored and reviewed before the next was started.

The default rule uses Flexible at zero and four actions, Single at eight and twelve. All four delays needed positive net gain and savings and nonnegative success difference after pooling laws on development. Among qualifying networks, the largest mean gain selected fit 15 at 0.991 points. Commit f3d3a68 fixed the weights and menu. Development fits are not independent confirmations.

Twenty-four new seeds trained five compact motor families on three held plants. Each of the 360 motors used 24 epochs of 6,144 trajectories of 32 actions. The 1,698,693,120 motor steps evaluate acquisition on fresh controllers. Shared motor structure and initialization preclude a ranking of standard RL packages.

---

# 10   Validation and controls

## Independent streams

The calibration simulator sampled uniformly from the frozen library with replacement. For each of four delays and two laws, 64 batches of 65,536 episodes provided 33,554,432 starts. Each candidate uses the same random starts and physical branches. Counts and first and second moments are archived by batch. A half-sample analysis uses the first 32 batches. The full sample alone determines the reported primary deployment rule.

Independent evaluation uses 512 starts per motor, delay and law, totaling 1,474,560 starts. The reference buys at step 16. Net points equal 100 times J. A positive saving means fewer readings. We integrate over fallback draws exactly, including partial boundary mass in empirical CVaR.

## Comparisons

Legacy uses the earlier marginal test on the new default rule, with 720 endpoints. It has its own 95% statement. Fixed applies paired tests to that same default using the larger budget of 4,160 endpoints. Menu uses marginal tests on all candidates at this same per-endpoint error level. Adding conditional signs and then conditional gain isolates statistical refinements. Binary requires full use, without partial deployment. The previous network is also evaluated on exactly matched physical outcomes, separate from the Legacy test.

Paired intervals use means over 24 motor-seed blocks and a t critical value. They describe the realized mask and library, excluding selection and recalibration uncertainty. Holm adjustment covers 30 exploratory contrasts at delay eight across two cap interventions, five families and three outcomes. This does not adjust the other comparisons. The group-level calibration statement is separate from the evaluation intervals.

---

# 11   A power calculation before interpreting uptake

![Exact sign power](power.png)

Figure 2. Exact multinomial calculation for the success endpoint alone. Lines connect evaluated rescue shares. The total number of episodes in each illustrative cell is 200,000.

Conditional on m discordances, the rescue count follows a binomial law. For each m we find the smallest count passing each test. We sum the corresponding binomial upper tails against the binomial distribution of m. The omitted upper mass is below 0.00000000001. This calculation does not simulate an additional robotic experiment.

## Example with rare discordances

For discordance probability 0.001 and rescue share 0.70, the marginal test passes with probability 38.21% at the same endpoint error level used in the paired family. The paired union passes with probability 92.87%. The less heavily adjusted Legacy test passes with probability 61.55%.

At rescue share 0.60 the paired probability falls to 7.10%. At the zero-difference boundary it is approximately 0.0000087. High average success need not imply power to detect a small improvement. A power increase on the success endpoint can also leave deployment unchanged when the cost or net endpoint blocks the same policy.

---

# 12   Which change actually improved coverage?

![Screening comparison](coverage.png)

Figure 3. Eligible cells and expected savings. All rows evaluate the same independent test starts. Fixed uses only the default policy with the paired bounds. Menu uses marginal bounds with the same endpoint budget as Joint.

| Rule | Half sample | Full sample | Net Δ | Saved % | Success Δ pp |
|---|---|---|---|---|---|
| Legacy | 5 | 6 | 0.088 | 0.959 | 0.083 |
| Fixed | 7 | 7 | 0.091 | 1.074 | 0.085 |
| Menu | 12 | 13 | 0.176 | 3.106 | 0.153 |
| Menu plus sign | 13 | 13 | 0.176 | 3.106 | 0.153 |
| Binary | 7 | 8 | 0.079 | 1.309 | 0.068 |
| Joint | 13 | 13 | 0.176 | 3.106 | 0.153 |

Joint used the candidate on 23.72% of episodes in expectation. Success increased from 94.887% to 95.040%, a change of 0.153 [0.141, 0.165] pp. Savings were 3.106% [2.993, 3.220]. The paired gain over Legacy was 0.088 [0.084, 0.092] points.

At full sample size the additional sign and conditional gain checks did not improve the menu result. The secondary linear programs also selected no multi-policy mixtures. These negative ablations limit the claim of statistical novelty.

---

# 13   Does the SAC finding transfer?

![Eight-action transfer](transfer.png)

Figure 4. Unscreened effects against early-only at eight actions of delay. Error bars summarize motor seed variation. Table entries below use the deployed rule.

| Family | Active load groups | Net Δ | Saved % | Success Δ pp |
|---|---|---|---|---|
| PPO | 0/2 | 0 | 0 | 0 |
| A2C | 0/2 | 0 | 0 | 0 |
| TRPO | 0/2 | 0 | 0 | 0 |
| SAC | 2/2 | 0.421 | 7.855 | +0.427 |
| TD3 | 2/2 | 0.314 | 9.444 | +0.295 |

Both qualifying families selected Suppress. TD3 used it on 74.82% of high-load cases and all low-load cases. SAC used it in both groups without thinning.

Compared with Flexible directly, Suppress lost 0.115 pp for SAC and 0.161 pp for TD3. Single lost 0.136 and 0.275 pp respectively. All four losses survive Holm adjustment at 0.05. Spending less helps satisfy the cost constraint but sacrifices some successes available with extra readings.

---

# 14   Diagnosing the rejected families

## A ceiling and genuine adverse outcomes

At delay eight, under law 0, low-load PPO recorded no harm or rescue with Suppress and skipped no purchases. High-load PPO lost 23 successes and recovered three. A2C under high load lost 678 and recovered 117. High-load TRPO lost 158 and recovered 22. These are calibration counts for one policy, not combined totals across candidates.

Unscreened Single saved 3.41%, 2.76% and 71.54% for PPO, A2C and TRPO respectively. Their pooled success differences at this delay were −0.024, −0.060 and −0.038 pp. Increasing sample size will not make an adverse population effect acceptable. Each of these families fell back at all delays.

## Matched training and order controls

| Unscreened policy | Net Δ | Saved % | Success Δ pp | CVaR points |
|---|---|---|---|---|
| Previous network | 0.565 | 13.915 | 0.302 | 12.784 |
| Default | 0.539 | 19.844 | 0.307 | 12.516 |
| No delay heads | 0.463 | 21.392 | 0.296 | 12.537 |
| No tail penalty | 0.555 | 20.370 | 0.300 | 13.738 |
| No success terms | 0.536 | 20.701 | 0.283 | 12.777 |
| No innovations | 0.335 | 11.809 | 0.158 | 13.535 |
| No price in training | 0.323 | −26.209 | 0.331 | 11.621 |

Each refit reuses the same initialization and starts. Removing the delay heads also reduces effective output capacity. A retrospective permutation within seed, family, load, delay and law preserves all schedule counts. At eight actions the default policy gained 0.494 and 0.483 points over these permutations under laws 0 and 1.

---

# 15   Across plants and actuators

## Plant-specific estimates after screening

| Held plant | Net Δ | Saved % | Success Δ pp |
|---|---|---|---|
| Hard wall | 0.380 | 5.262 | +0.445 |
| Asymmetric wall | 0.107 | 1.749 | +0.013 |
| Payload | 0.041 | 2.308 | +0.002 |

These differences are empirical. Plant identity is absent from the calibration partition. The guarantee does not apply conditionally to each plant. Across plants at delay twelve only low-load SAC qualified, with a preference for Defer. Overall savings at this delay were 0.234% and success increased 0.004 pp. Most cases used early-only.

## Transfer without recalibration

A two-joint MuJoCo simulation used 120 hard-plant motors for the shoulder and fixed feedback on the other joint. A switch increased damping. Terminal energy included both joints. We applied the unscreened default to 5,760 paired starts per delay.

| Delay | Net Δ | Saved % | Success Δ pp | Tail points |
|---|---|---|---|---|
| 0 | 3.020 | 46.424 | +2.778 | 15.441 |
| 4 | 1.774 | 46.007 | +1.476 | 10.931 |
| 8 | 0.757 | 48.646 | +0.573 | 9.498 |
| 12 | 0.314 | 46.962 | +0.017 | 6.436 |

Prompt-delivery tail loss exceeded the 15-point budget. At delay twelve the baseline succeeded on 50.729% of starts and the change interval [−0.104, 0.139] pp included zero. No conditional risk claim transfers to this arm.

---

# 16   Contact constraints on a fixed-wrist hand

A separate 28 mm hexagonal cap study used the original ORCA thumb, index and middle fingers. The base controller tracks mesh gaps, preloads the supporting pair 20 steps before release and corrects center drift. The neural acquisition policy from the drive was not applied to the hand. We tested whether a predictive command filter could retain support without violating the original force criterion.

## Predictive correction

Copy the MuJoCo state and advance one step under a proposed joint command. Aggregate normal forces by finger. Where the maximum exceeds the trigger, evaluate radial relief commands through a damped Jacobian. In the support variant, also try to restore a second contact when the second largest force falls below 0.03 N during rotation. Candidate displacements scale with predicted overload or deficit. The physical rollout receives only the selected joint command. The cap state, wrist, contact geometry, friction and force threshold remain unchanged.

The selection score penalizes force above 5.85 N, excess above the soft trigger and a second-contact deficit. A finite command set can miss a feasible command. The clone assumes access to exact simulated state and contact dynamics. It provides no guarantee under model error or hardware latency.

## Strict endpoint

A passing run must complete 4,060 steps, rotate 360–370 degrees, clear the tray after lift, maintain at least two contacts, show work and at least 19 exchanges per digit, stay below 6 N and meet the original orientation, motion and stopping criteria. Support duration ends at the first frame during active rotation with fewer than two forces above 0.001 N, or the end of the rotation window.

---

# 17   Interpreting the hand results

![Hand comparison](hand.png)

Figure 4. Same 72 starts per controller across three policy seeds and six material pairs. Original denotes the previous center-feedback controller. Limit combines smoothing and force correction. Support adds a second-contact response. Stroke increases travel.

Compared with the original controller, Support increased average uninterrupted support from 229.0 to 304.4 steps and reduced force violations from 36 to one. The support difference was positive on 53 of 72 starts. Mean changes by seed were +138.6, +40.1 and +47.4 steps. Median support rose from 142 to 317.5 steps.

The best final angle was 201.12 degrees. Only seven Support runs completed the full time window. None passed the strict task. Increasing stroke reduced the best angle to 118.51 degrees and eliminated full-window runs. A gain in support duration is insufficient to establish viable repeated finger exchange.

## A timing defect in the force guard

The remaining peak of 7.21 N occurred at step 61. The guard previously began at 65. Enabling it from the start reduced the peak on this replay to 4.99 N while preserving 318 steps of support. Final spin fell from 71.84 to 65.69 degrees. The replay is diagnostic and excluded from independent confirmation.

---

# 18   Remaining uncertainties and replication

## A fresh check of the early guard

On 72 additional paired starts, both versions of the support filter had zero overloads, a maximum of 5.253 N and identical mean uninterrupted support of 263.6 steps. Both failed the strict rotation task on every start. The original spike was reproducible and corrected in replay. The fresh sample supplied no additional evidence for a reduction in overload frequency from advancing the guard. The force problem and the missing rotation must remain separate endpoints.

## Interpretation

The useful result is the ability to choose among purchase schedules under a verified cost and risk budget. Paired signs improve power in a specified sparse-discordance model. In the full contact experiment, the extra candidate schedules account for most of the change in eligibility. At eight actions, transfer from SAC to TD3 is supported only against early-only and with partial fallback. Results do not justify a universal single-purchase rule.

## Limits

Calibration uses simulated paired outcomes and does not price the compute required to obtain them. A reassessment is necessary under new controller libraries, sensor drift, correlated delays, physical contact errors or different costs. No hardware state estimator is provided. An independent replication should vary motor architecture and calibrate on a separate physical apparatus with observable interventions.

## Archive

The repository directory hands-rl/paper_a/frontier contains the prospective plan, lock, individual reviews, motor fits, paired paths, sufficient statistics, power calculation, optimization code and analysis instructions. The supplementary hand test and linear allocation are exploratory. No automated review loop is required to reproduce the analysis.
