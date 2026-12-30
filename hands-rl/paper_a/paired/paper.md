# Learning when to pay for sensing

## Feedback, measurement schedules and policy-gradient baselines in simulation

A controller can buy fewer sensor readings because it learned when to ask, because feedback replaced a reading, or because screening favors particular states. We isolate these explanations in finite-horizon simulated control. A separate experiment changes how three motor algorithms learn, holding the measurement schedule fixed.

A policy with access to causal feedback qualified in 21 of 40 prespecified cells across five controller families. The previous menu qualified in 13. Changing the statistical test alone added zero cells. After fallback, expected success increased from 94.861% to 95.071% and additional readings fell by 17.806%. The raw policy lowered PPO and TRPO success. Qualification is local to a frozen library.

![Comparisons](comparison.png)

Figure 1. Left, four known delays crossed with two initial load strata. Right, a separate on-policy experiment. Intervals are nominal paired t intervals over 12 training replicates. Different axes and experimental units preclude combining these effects.

The primary learning comparison was inconclusive. Integrating the finite action distribution gained 0.0084 points over one sampled action, with a 95% interval spanning zero. In exploratory motor retraining, a simple pooled ridge baseline improved the terminal scores of compact PPO and A2C implementations. Cross-fitting added no reliable benefit. These findings motivate a simulation replication across stronger critics and new task families.

---

# 1   Which decision is being optimized?

A 32-step drive has unknown mass, damping, nonlinear stiffness and unilateral contact. The plant can change at step 11 or 18 or stay fixed. The actuator bias can reverse and can change again at 18. Initial calibration and a noisy pilot are available to every method. Additional independent readouts cost 0.01 each. The reference buys once at step 16. Delay d is known and takes values 0, 4, 8 or 12. A second opportunity occurs at step 20.

> E = x² + 0.18 v².   Y = exp(−E / 0.06).   S = 1{E < 0.04}.   U = Y − 0.01 N.

Let h contain only available history, including pending deliveries. A payment updates the delivery queue, not the observation until arrival. With remaining budget b, a constrained backward recursion for any fixed scalar terminal payoff F is

> V(t,h,b) = max over a ≤ b, f of E[V(t+1,H',b−a) | h,a,f] − c a.
> V(T,h,b) = E[F | h].   a is binary.   f chooses the feedback mode at step 20.

The second order is masked if it arrives at or beyond T. Outside the two opportunities the control rule is fixed. At 16 the value of ordering includes the option of acting on the residual at 20. A one-step estimate that ignores this option need not be optimal. For example, a perfect reading with cost 0.01 that prevents loss 0.02 is profitable in isolation. If free feedback before any consequential action would already prevent that loss, its incremental value is −0.01.

The recursion describes an oracle over conditional distributions. We optimize a restricted neural policy on simulated branches. Neither global optimality nor a general solution for history-dependent risk follows. We charge incremental orders only. Pilot acquisition, velocity observations, load sensing and computation remain outside U.

---

# 2   Feedback changes the action set

The frozen motor maps (x, v, x|x|, v|v|) to a bounded action through a linear map and tanh. Command clipping, saturation and contact make direct inversion unreliable. For the four transitions before step 20, we construct a proxy from velocity increments, current state, noisy wall force L and the issued motor command u.

> r(j) = [(v'−v)/0.08 + 0.4 v + 0.7 x + L] / 3 − u.
> B = clip(q + 0.75 mean(r18,r19) + 0.25 mean(r16,r17), −0.4, 0.4).

Here q was the available correction during those transitions. When enabled, the later correction is 0.15 times the currently delivered estimate plus 0.85 B. This rule allows the delivered estimate to change later while B stays fixed. The proxy coefficients are nominal. Mass and friction are never supplied to the actor. Velocity and contact information are assumed timely even when purchased readings are delayed. This assumption favors substitution.

The first head emits an early order probability. The second emits four probabilities conditional on the first choice and the observed prefix. A path index 4a + 2b + f encodes the two orders and feedback flag. Two SiLU networks use 11 and 23 inputs, 96 hidden units and separate family-delay outputs. No future outcome enters these inputs. For positive delays we verify identical second-stage features across first choices before exposing the order flag. At zero delay the two trajectories can differ.

Matched interventions force an early order while retaining the learned feedback decision, remove repeats, or disable feedback. Retraining with no feedback action or masked innovation features checks adaptation. Masking removes explicit innovation summaries only. Other state features remain informative. Removing feedback after training can create off-policy states, so we report its refit separately.

---

# 3   An estimator test with equal branch access

For simulated start ξ, let Pθ(k|ξ) factor into the early and conditional late probabilities. The simulator realizes both possible prefixes and every continuation, sharing the initial conditions. Training uses differences from path 4. Positive ΔS is a rescue and negative ΔS is a newly lost success.

> G = ΔY + 0.007(1−N) + 0.2 ΔS − 0.1 max(−ΔS,0) − 0.55 max(−ΔY−0.04,0).
> J = Eξ [Σₖ Pθ(k|ξ) Gₖ + 0.002 H(Pθ)].   Evaluation uses price 0.01.

Conditional on a complete tree, summing P times G and differentiating gives the conditional mean of the sampled score G times the gradient of log P. The law of total covariance subtracts the expected conditional covariance of that score when summing exactly. With m independent draws the removable term is divided by m. The statement applies before gradient clipping and Adam. It predicts neither a better greedy policy nor better return at a fixed training time.

For the selected configuration, 40 frozen motors × 768 starts × eight delay-law settings give 245,760 trees per fit. All variants generate eight branches, including redundant terminal branches. Each uses 208 updates of 65,536 sampled trees, Adam at 0.012 and global gradient norm clipping at 1. Entropy is integrated in every arm. Path sampling uses one or eight draws with replacement. The early reference return is available to all arms.

The estimators share simulated data, initialization and minibatch streams within each triplet. Full integration reads every branch reward. Sampled gradients gather selected rewards. This tests estimator choice with an existing simulator archive. It does not compare against spending the same number of simulator transitions on independent single-path episodes.

---

# 4   Protocol and scope of inference

Protocol e180aa4 preceded optimization. Each of 20 development fits used a new motor cohort, simulated starts and acquisition weights. We recorded metrics and a review before starting the next. Training used plants 0–3, selection used plants 4–5. The ranking counted PPO, A2C and TRPO families with nonnegative success change, positive utility change and positive savings, breaking ties by their mean utility change and then earliest fit.

Round 17 was frozen at 15665d1. Round 20 repeated its settings and reduced the three-family development gain from 2.32 to 2.27 points. The rounds are adaptive exploration. They are not independent evidence for a treatment effect.

The evaluation library contains 24 motor replicates per family and plant on hard contact, asymmetric contact and changing payload (6–8). Earlier work used these plant families. New random streams cannot remove that exposure. The panel crosses 360 motors, 512 starts and eight settings, or 1,474,560 paired starts. Calibration draws motors uniformly with replacement on a separate stream of 33,554,432 starts. Old path scores match the four unblended branches exactly.

A separate learning replication uses 12 new acquisition seeds and reuses 12 training cohorts across matched triplets. Each model sees a common test panel of 92,160 starts per regime on its host. Stress tests multiply initial mass by 1.25 and damping by 0.65 and raise pilot noise SD from 0.18 to 0.26. Devices and software differ across the two blocks of six. Pairing is within device.

We report nominal paired t intervals over replicate differences and exhaustive two-sided sign flips under sign symmetry. Shared evaluation data make these conditional comparisons. Secondary contrasts are exploratory, with no claim of simultaneous coverage outside the designated screen.

---

# 5   Which changes survive a joint screen?

Each cell fixes a motor family, delay and prefix load stratum (peak noisy load above 0.4 or its complement). Both bias laws must pass separately. Candidate policies are flexible, capped after the early order, capped with feedback forced on, and zero purchases with feedback. Each candidate can be mixed with the reference by an independent coin of probability q.

> D = max(Yref − Ypolicy, 0).   CVaR₀.₉₈(D) = inf over z of z + E[(D−z)₊]/0.02.

Fallback has zero incremental loss. For nonnegative z the mixture excess expectation is exactly q times the candidate excess. At each z in {0, 0.02, 0.05, 0.10}, use upper bound U(z) on that expectation before mixing. The largest allowed q is the smaller of 1 and the maximum over z of 0.02(0.15−z)/U(z). Take the smaller cap across laws. This is a sufficient restriction for the finite grid. It controls loss relative to the reference, not absolute physical safety.

The rule also requires nonnegative success difference, positive saving and positive lower net gain at deployment. On discordant success pairs the sign of the mean difference equals the sign of the rescue fraction minus one half, provided discordance has positive probability. Skip versus repeat admits the same identity. We use one-sided binomial bounds and empirical Bernstein bounds for bounded means, including an alternative gain bound conditional on a changed path. The full screen allocates 0.05/4160 per endpoint within one menu (80 strata × 4 plans × 13 bounds). Each menu comparison is separate.

Selection maximizes the worst-law lower gain times q. A cell with no certified option falls back exactly. Assumptions include independent draws from the specified frozen mixture and correct simulation laws. Coverage does not extend to new motors, all adaptive studies together, or physical devices.

---

# 6   Candidate policies versus inference

| Candidate set | Test | PPO | A2C | TRPO | SAC | TD3 | Total |
|---|---|---|---|---|---|---|---|
| Previous | Marginal | 0 | 0 | 0 | 7 | 6 | 13 |
| Previous | Joint | 0 | 0 | 0 | 7 | 6 | 13 |
| Feedback | Marginal | 1 | 4 | 0 | 8 | 8 | 21 |
| Feedback | Joint | 1 | 4 | 0 | 8 | 8 | 21 |
| Feedback vs learned early | Joint | 2 | 3 | 0 | 6 | 7 | 18 |

Each family has eight cells. Matched data and endpoint budgets identify a difference of eight cells when replacing the menu. The paired test adds no cells at this sample size. The menu changes training, features of the decision and available corrections together. No single component can claim all eight.

PPO passes only at delay 12 with low prefix load. A2C passes low load at delays 0, 8 and 12 plus high load at 12. The latter uses q = 0.259. No PPO or A2C stratum qualifies at delay 4. The stronger reference fixes one early purchase and lets the network decide whether to apply feedback. The gain over that reference addresses the scheduling question more directly.

| Screened policy | Early success | Screened | Change (pp) | Orders saved |
|---|---|---|---|---|
| PPO | 99.656% | 99.674% | +0.018 | 9.78% |
| A2C | 99.070% | 99.192% | +0.123 | 26.52% |
| TRPO | 99.970% | 99.970% | 0.000 | 0.00% |
| SAC | 88.307% | 88.707% | +0.399 | 27.94% |
| TD3 | 87.301% | 87.812% | +0.512 | 24.80% |

Table values average expected mixture outcomes on the independent panel, including fallback cells. Across 24 motor blocks, the nominal 95% interval for success change is [0.191, 0.229] percentage points and for order savings [17.71%, 17.90%]. Blocks share the fitted screen. These intervals describe variation within the panel.

---

# 7   The cost of allowing a second reading

| Intervention | Success | Net points | Orders saved | Repeat |
|---|---|---|---|---|
| One early order | 94.861% | 0.000 | 0.00% | 0.00% |
| Early plus fixed blend | 94.845% | 1.402 | 0.00% | 0.00% |
| Early plus learned blend | 95.187% | 1.731 | 0.00% | 0.00% |
| No orders plus blend | 94.761% | 1.976 | 100.00% | 0.00% |
| Flexible | 95.422% | 2.455 | 70.08% | 3.20% |
| Suppress repeats | 95.411% | 2.480 | 73.28% | 0.00% |
| Refit with one-order cap | 95.406% | 2.467 | 73.26% | 0.00% |
| Refit without blend | 95.226% | 0.569 | 4.48% | 12.71% |
| Refit with masked cues | 94.856% | 2.051 | 78.00% | 0.46% |
| Previous screened | 95.023% | 0.176 | 3.09% | 0.20% |
| New screened | 95.071% | 0.824 | 17.81% | 0.06% |

Net points equal 100 times mean utility change. Keeping the early schedule while learning feedback accounts for 1.731 of the 2.455 raw points along this intervention path. Enabling flexible timing and count adds 0.724. Reversing the intervention order can change these attributions.

Suppressing repeats gains 0.025 utility points at a cost of 0.011 success points. Removing feedback from a frozen flexible policy gives −0.777 utility points, versus +0.569 after refitting. Raw savings alone obscure harm. TRPO loses 0.180 success points and PPO loses 0.296. On calibration starts, the flexible TRPO policy rescues 628 cases and harms 13,041. A near-perfect reference leaves little room for rescues. Increasing statistical power alone cannot reverse this observed imbalance.

---

# 8   Does exact integration improve learning?

| Regime | Draws | Exact | Sampled | Difference | 95% interval | p |
|---|---|---|---|---|---|---|
| Standard | 1 | 2.484 | 2.476 | +0.0084 | [−0.0031, 0.0199] | 0.134 |
| Standard | 8 | 2.484 | 2.480 | +0.0039 | [−0.0066, 0.0142] | 0.478 |
| Shift | 1 | 1.895 | 1.884 | +0.0116 | [−0.0184, 0.0416] | 0.418 |
| Shift | 8 | 1.895 | 1.892 | +0.0034 | [−0.0091, 0.0160] | 0.555 |

Values are mean utility gains in points over early-only, evaluated before screening. Exact integration won eight of twelve standard pairs against a single draw and six against eight draws. All four intervals include zero. Absence of a detected advantage cannot establish equivalence. We did not prespecify a smallest useful effect or an equivalence margin.

The selected configuration was tuned using the integrated estimator. An equally tuned sampled estimator might do better. The gradient replication equalizes updates and stored simulations. A one-trajectory online learner could allocate its simulator budget differently. Entropy is computed on the complete tree even in the sampled arms.

## Two-joint transfer

Without fitting new weights, we moved to a two-joint MuJoCo arm with a damping switch. A fixed auxiliary controller stabilizes joint two. The motor comes from plant 6. We reuse 24 motor replicates, five families, four delays and 48 starts for 23,040 paired cases, reusing start streams across families and delays. Both joints enter terminal energy.

Early-only succeeds on 50.05%, early plus learned feedback on 52.01%, flexible on 52.57% and capped on 52.55%. Flexible saves 67.11% of additional orders. The 2.53-point total increase shrinks to 0.57 points over learned early feedback. No certificate transfers. Absolute performance remains low.

---

# 9   Changing how the motor learns

This exploratory study holds the early measurement schedule fixed. Each implementation trains a separate four-parameter Gaussian actor on each target plant with 12 replicate rows per plant. Each row receives 96 updates of 128 trajectories of length 32. The discount is 0.95. PPO clips the probability ratio to [0.8, 1.2] for four passes. A2C uses one actor update. TRPO solves the damped empirical Fisher system and backtracks under a 0.01 KL limit.

The reference critic fits discounted returns by Adam on absolute state features and a constant. Instead, solve ridge regression on current returns. Split trajectories, keeping all their time points together. A cross-fitted baseline uses the opposite half, a same-fold baseline its own half, and a pooled baseline both halves.

> β = (XᵀX + λI)⁻¹XᵀG.   A = G − Xβ.   λ = 1 per half, 2 pooled.

All variants normalize advantages per actor and use common random draws. The Adam critic is still updated for parity even when its prediction is discarded. The comparison changes update freshness and regularization along with the solver. Rows are batched independent random streams within a seeded run, not twelve separate hardware launches. Four variants × three methods × three plants × twelve rows yield 432 motor fits.

| Gain in terminal score | Cross | Same fold | Pooled | Pooled 95% interval |
|---|---|---|---|---|
| PPO | +0.410 | +0.392 | +0.408 | [0.175, 0.640] |
| A2C | +0.557 | +0.651 | +0.619 | [0.419, 0.819] |
| TRPO | +0.146 | +0.048 | +0.068 | [−0.127, 0.264] |

Pooled success changes are +0.052, +0.125 and −0.023 percentage points. Cross-fitting versus pooled yields +0.002, −0.062 and +0.078 score points. A2C favors pooling. Terminal scores are averaged over four delays, three plants and 2,048 evaluation starts per plant and delay, under the shock-enabled law. These training-specific results do not explain the frozen-library certificates.

---

# 10   Dexterous manipulation as a failure test

A separate MuJoCo study asks whether greater tangential travel can retain grip during exchange. The original ORCA fingertips manipulate a hexagonal cap with fixed wrist and arm. The reference combines geometric preload, command smoothing and a one-step simulation clone to reduce overload. The intervention maps a phase-dependent tangential offset through a regularized fingertip Jacobian inverse. A third arm adds projected position and velocity damping.

We screened four settings on four starts. The 1 mm peak-to-peak ramp once reached about 181 degrees. Validation paired three archived motor seeds, six material settings and two starts, including a material change on the odd start index. All three methods used identical initializations and the original success checker.

| Controller | Pass | Mean angle | Best | Median support steps | Peak ≥ 6 N |
|---|---|---|---|---|---|
| Reference | 0/36 | 59.0° | 192.6° | 236 | 0 |
| Tangential | 0/36 | 46.2° | 112.5° | 153.5 | 1 |
| Plus damping | 0/36 | 39.2° | 98.1° | 142 | 0 |

Support duration counts steps from the rotation phase until fewer than two fingertip loads exceed the diagnostic threshold. No method maintained the required pair throughout. The damped variant avoids measured overload in this panel but loses support sooner. The data reject promoting either intervention. These paired variants share starts. Treating all 108 records as independent Bernoulli trials would inflate precision.

The hand uses its own controller. Its state, sensors and horizon differ from the drive. The acquisition policy was not transferred to the fingers. This failure identifies a control bottleneck and contributes no positive evidence for generality. A meaningful follow-up would represent remaining friction-cone margin for each prospective support pair and defer release until predicted wrench feasibility persists through the corner.

---

# 11   Interpretation and replication priorities

## What the experiments support

The enlarged menu and fallback improve incremental order efficiency on a specified simulator mixture. Feedback has a substantial independent effect. The finite action expectation is tractable here but its estimator advantage remains unresolved. A compact least-squares critic warrants further study on PPO and A2C. We found no universal motor improvement.

## What a stronger claim requires

Test the same solver against refreshed Adam, GAE, nonlinear critics and matched wall time. Train all variants end to end on held-out task families with an external evaluator. Randomize contact sensing quality, estimator bias and independent delays. Charge observation and calibration costs. Report learning curves, time to threshold, interquartile means and task-level uncertainty. Set noninferiority margins and power before evaluation. A new contact benchmark should vary whether measurements can still change feasible actions.

The analysis targets simulation-based reinforcement learning. Physical validation becomes necessary for claims about physical deployment. The immediate limitations are methodological novelty, reused task families, weak baselines and external validity within simulation.

## Prior work and boundaries

[Ciosek and Whiteson, Expected Policy Gradients](https://www.jmlr.org/papers/v21/18-012.html) and [On Many-Actions Policy Gradient](https://proceedings.mlr.press/v202/nauman23a.html) establish relevant action-integration and sampling precedents. [A K-fold Method for Baseline Estimation](https://arxiv.org/abs/1701.00867) precedes the split critic. [Act-Then-Measure](https://arxiv.org/abs/2303.08271) studies costly observations. [Agarwal et al., Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf) motivates evaluation across runs and tasks.

The companion repository contains the protocol, selected configuration, twenty reviews, training traces, paired outcomes, statistical decisions and failure records. All claims here are limited to simulated interventions. This manuscript has not undergone peer review.
