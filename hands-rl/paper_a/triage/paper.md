# When sensors arrive late

## Joint control of success, acquisition cost and tail loss in robotic active measurement

Paper A  /  A151  /  A paired simulation study

A sensor request can have positive net value while reducing the probability of completing a task. We test a delay-aware acquisition policy against one early purchase, then restrict how often each controller may use it. A finite-sample screen combines paired binomial bounds, empirical variance bounds and a closed-form limit on randomized deployment.

Across five motor families, 24 fresh motor seeds and three held-out contact tasks, the unscreened policy saved 14.067% of readings and improved success by 0.309 percentage points. At the longest delay the mean net score improved but success fell by 0.033 percentage points. Only three of 40 groups qualified for positive use under the joint screen. The resulting average saving was 0.283%.

## A testable distinction

The opportunity to delay the first purchase can remain useful when buying twice is too expensive. In a separate exploratory calibration for SAC at eight actions of delay, forbidding a second purchase qualified both load groups under two disturbance laws. Independent episodes showed 6.75–7.02% savings with improved success. The primary analysis is unchanged.

Transfer to a two-joint arm reproduced the tension between net score and success. A separate fixed-wrist hand experiment showed that maintaining support longer can increase force violations. No tested hexagonal cap completed the strict rotation task.

## Evidence status

Simulation only. The reported guarantees are conditional on the fixed controller library, observation process, grouping and disturbance laws. No external registration, hardware validation or peer review has occurred.

---

# 01   The decision hidden by a mean score

An actuator that changes under load can invalidate a measurement before it arrives. Buying again is useful only when the correction still has time to act. Reducing the number of measurements can improve a priced score while allowing severe losses among previously successful starts. A decision rule therefore needs a definition of harm, a budget and a feasible fallback.

## Position relative to earlier work

[Act-Then-Measure](https://arxiv.org/abs/2303.08271) studies active measurement under partial observability. [Risk-constrained RL with percentile criteria](https://arxiv.org/abs/1512.01629) studies policies sensitive to the tail of a loss distribution. [Risk-controlling prediction sets](https://arxiv.org/abs/2101.02703) illustrate the use of separate calibration to control population risk. We use a simulator that can evaluate all purchase paths under common disturbances. This identifies paired losses directly, subject to the simulator coupling.

Our question is operational. After training a candidate, how often may the robot use it in a given load group while preserving success, saving readings, improving or preserving net utility and limiting the worst two percent of paired terminal losses? We derive a closed-form rule within a one-dimensional class of mixtures. The statistical tools are established. The contribution evaluated here is their combination with an explicit delay decision and a paired robotic benchmark.

## Falsification criteria

A positive net score accompanied by lower success fails the deployment rule. Positive pooled results cannot replace a failed group certificate. A group assigned the reference with probability one contributes zero change. An equal-count permutation tests whether state-dependent decisions add value beyond the schedule frequencies alone.

---

# 02   Delayed purchase paths

## Normalized contact model

Let x and v denote position and velocity. Over 32 actions the plant integrates a damped nonlinear spring with asymmetric unilateral contact force F. With mass m, damping d, stiffness k, cubic coefficient h and residual actuator offset b, before state clipping,

> v' = v + 0.08 [3 clip(u+b, −1, 1) − d v − k x − h x³ − F] / m
> x' = x + 0.08 v'

Each episode starts with randomized mass and clearance. With equal probabilities the system switches at 11, at 18 or never. A switch changes inertia and damping, shrinks clearance to 74% and raises contact stiffness by 40%. The motor maps x, v, x|x| and v|v| through a linear combination and tanh.

The prefix actuator offset A is uniform on [−0.32,0.32] and compensated with noise SD 0.05. At 16, B equals A with sign flipped with probability 0.45, plus Gaussian noise SD 0.07. Under law 1, a switch at 18 adds Gaussian offset noise SD 0.14. Law 0 keeps B. Offsets are clipped to ±0.4. The policy never receives the law or future event label.

## What arrives and when

All schedules receive a pilot with noise SD 0.18 and clipped correction 0.55 times that pilot. Optional purchases sample the current offset at 16 and 20 with noise SD 0.045. A reading replaces the correction after a known delay of 0, 4, 8 or 12 actions. At delay 12 the second purchase is disabled because it would arrive at the horizon. The early-only reference has the same delay.

---

# 03   Delay-aware acquisition

Each purchase costs 0.01. Write a and b for the purchase bits at actions 16 and 20, respectively. The score and binary outcome use the same terminal state.

> E = x² + 0.18v²     Y = exp(−E / 0.06)     S = 1[E < 0.04]
> J = Y − 0.01(a+b)     L = max(0, Y(reference) − Y)

We simulate four paths per start. The first network sees 11 prefix and pilot features. The second sees those features, 11 motion and residual features and the decision to place the first order. Residual features compare the first two and last two transitions after action 16, with load noise SD 0.08. For delayed delivery the two branches have identical pre-delivery observations apart from order history. Each network has a shared SiLU layer and 20 outputs indexed by controller family and delay.

## Training objective

We average over the four paths using the product of the first action probability and branch-specific second probability. With Δ denoting a paired difference against early-only, we maximize

> E[ΔJ + λ ΔS − ν max(L−η,0) / 0.02] + γ Entropy(paths).

Fit 10 uses η = 0.04, λ = 0.25, γ = 0.001 and initial ν = 0.007. For each delay and family the projected multiplier moves by 0.001 times the fixed-threshold tail surrogate minus 0.15, clipped to [0,0.12]. Adam uses 480 updates, batch size 131,072, width 96, step size 0.007 and gradient norm limit 1. Logits above zero trigger orders. The trained risk surrogate is a heuristic. All deployment constraints are evaluated on the deterministic candidate with new data.

---

# 04   Joint calibration

## Fixed target population

After freezing the policy and motor library, draw a motor uniformly with replacement, then independently sample an episode. At each known delay form ten cells by controller family and peak absolute noisy prefix load above 0.4. This observable proxy need not imply true contact. Handle the two disturbance laws separately but deploy one rule across both.

Let H denote a lost success, R a rescue, Z zero purchases and T two purchases. Conditional on the cell size, event counts have binomial marginals. For each law and cell form one-sided exact Clopper–Pearson limits.

> B = lower(R) − upper(H)     C = lower(Z) − upper(T)

B bounds the success change from below and C bounds expected read savings from below. Pairing removes concordant outcomes. For net gain X = ΔJ and excess losses W(t) = max(0, L−t), use a radius based on unbiased sample variance V, range width D and h = log(2/ε).

> r = sqrt(2 V h / n) + 7 D h / [3(n−1)]

The lower net bound G is mean X minus r with D = 2.02. The upper excess bound U(t) is mean W(t) plus r with D = 1−t. We apply [Maurer and Pontil, Theorem 4](https://arxiv.org/pdf/0907.3740) after rescaling and reversing the sign for the lower limit.

## Simultaneous event

Use t in {0, 0.02, 0.05, 0.10}. Four probability endpoints, one net endpoint and four excess endpoints per cell and law give 720 endpoints. Set ε = 0.05/720. A union bound gives simultaneous coverage of at least 95%. This argument requires independent draws within the calibration law and valid conditional sampling. The implementation stops if a cell has fewer than two draws.

---

# 05   How much of the policy can be used?

## Proposition   Largest certified use within the mixture class

In each cell draw an independent coin after observing the prefix and before deciding at 16. With probability q use the entire candidate and otherwise the reference. For each law require B ≥ 0, C > 0 and G ≥ 0 to allow positive q. If any check fails set q = 0. With tail budget A = 0.15 and mass α = 0.02, otherwise choose

> q = min(1, min over laws of max over t of α(A−t)/U(t)).

Every accepted cell has nonnegative expected success and net differences, positive expected savings and CVaR at most A under each specified law on the simultaneous calibration event. At q = 0 all paired differences and the loss vanish.

## Proof

The three mean differences scale linearly with q by independence of the coin within the cell. The deployed loss has reference mass at zero. For every nonnegative t, the expected excess loss equals q times its candidate value. The upper-tail CVaR definition as an infimum over thresholds is therefore bounded above by

> min over t of [ t + q U(t)/α ].

Each threshold certifies an interval of q starting at zero. Their union gives the maximum in the formula. Intersecting the two law-specific intervals gives the minimum. The simultaneous event permits data-dependent selection of t and q. This maximizes use within the stated sufficient conditions and finite grid only.

## Limits of the claim

Bounds concern population means and loss tails within fixed cells. They do not protect every episode or unknown motor. A separate threshold may minimize the bound in each law. Without a common threshold the same CVaR guarantee need not hold under arbitrary mixtures or aggregation across groups.

---

# 06   Selection before validation

![Development outcomes](choices.png)

Figure 1. Each point is a new acquisition fit. The highlighted fit was frozen before training validation motors. The dotted line marks the development tail target. Development data were reused for selection.

## Independent restarts and shared development data

Twenty individually reviewed fits used 40 previously trained motors each on four drive tasks. Across fits 13,434,880 new initial states were expanded into paired paths. Each round used a new cohort, simulator stream and initialization. The shared development panel used 120 motors on two other tasks and 128 starts per motor per delay and law. Each written review preceded the next fit.

Protocol ded158e selected the largest mean development gain subject to nonnegative success differences and positive savings at all four delays after pooling the laws. Fit 10 yielded 1.042 points. Lock 1d63efb records hashes. The development constraints differ from the stricter deployment screen.

## Transfer rather than algorithm ranking

The new validation library uses seeds 9101–9124 across hard contact, asymmetric contact and payload changes. Each seed trains PPO, A2C, TRPO, SAC and TD3 motors on each plant. These are compact implementations with a common stabilizing initialization. The experiment measures acquisition on those motors, not comparative performance of standard benchmark packages.

---

# 07   Test protocol and estimands

Each of the 360 newly trained motors used 24 epochs of 6,144 trajectories of 32 actions, totaling 1,698,693,120 motor steps. Acquisition learning used separate frozen motors. The transfer library fixes the population for statistical calibration.

## Two streams after the lock

Calibration drew 32 batches of 65,536 independent episodes for each delay and law, 16,777,216 in total. The archive contains counts, sums and squared sums by cell. Evaluation used 512 new starts per motor, delay and law, giving 1,474,560 starts and four continuations per start. Uniform weights across laws and delays summarize this test design.

We integrate over the deployment coin analytically. A candidate trajectory with loss L contributes mass q to L and 1−q to zero. Sorting positive losses by magnitude and integrating the upper 2% with a fractional boundary gives empirical CVaR. Multiplying loss by q before sorting would underestimate the risk.

## Uncertainty and controls

Reported paired 95% t intervals use 24 seed-block means. They describe the realized library and mask. The shared mask couples blocks. These intervals exclude refitting and recalibration uncertainty. Secondary comparisons are unadjusted. Only the simultaneous calibration event supports the formal population statement.

The previous frozen gate is evaluated on the same action trees. Matched refits use identical training starts and initialization. We separately remove delay-specific output selection, training price, residual features, tail penalty and success weighting. Removing delay selection leaves the expiration mask in force. It also reduces the number of distinct output heads in use.

---

# 08   Net gain can conceal lost successes

![Paired delay curves](time.png)

Figure 2. Changes against an early order at the same delay. Bars show descriptive 95% seed intervals. Curves are offset horizontally for visibility.

| Delay | Previous net | New net | New success Δ pp | New savings % |
|---|---|---|---|---|
| 0 | +1.177 | +1.202 | +0.662 | 12.328 |
| 4 | +0.356 | +0.668 | +0.439 | 11.428 |
| 8 | −0.469 | +0.288 | +0.167 | 6.042 |
| 12 | −0.250 | +0.105 | −0.033 | 26.472 |

These are unscreened results. Net units equal 100 times J. At eight actions, mean net gain was 0.288 [0.273, 0.302]. At twelve, gain was 0.105 [0.095, 0.114] while success changed by −0.033 [−0.053, −0.013] pp.

At delay twelve, subtracting the saving contribution of 0.265 points leaves a continuous terminal-score difference of −0.160 points. The apparent gain depends on charging for measurements. No repeat reading can arrive in time at that delay.

---

# 09   The cost of simultaneous protection

![Deployment probabilities](cells.png)

Figure 3. Low and high are noisy load groups. A zero means the policy takes the early-only reference. The disturbance law is hidden from the screen.

| Rule | Use % | Net Δ | Success Δ pp | Saved % | Tail points |
|---|---|---|---|---|---|
| Raw | 100.000 | 0.566 | 0.309 | 14.067 | 12.638 |
| Mean checks only | 8.257 | 0.103 | 0.092 | 0.767 | 4.287 |
| Binary joint gate | 1.759 | 0.023 | 0.013 | 0.105 | 0.510 |
| Randomized joint gate | 3.825 | 0.049 | 0.039 | 0.283 | 1.669 |

At zero delay low-load SAC qualifies. At four actions the high-load SAC and TD3 tail bounds without mixing reach 23.97 and 34.90 points. Randomizing at 38.86% and 24.81% limits their bounds to 15. The remaining groups revert to the reference.

The joint gate improved mean success from 94.599% to 94.638% with a paired difference of 0.039 [0.034, 0.044] pp. Its gain was 0.049 [0.047, 0.051] points. It gave up most savings. Pooled empirical tail loss cannot establish group safety.

---

# 10   Which decisions matter?

## Matched training ablations

| Acquisition model | Net Δ | Success Δ pp | Saved % | Tail points |
|---|---|---|---|---|
| Full candidate | 0.566 | 0.309 | 14.067 | 12.638 |
| Shared delay head | 0.474 | 0.301 | 7.701 | 12.776 |
| No tail penalty | 0.579 | 0.302 | 16.990 | 13.760 |
| No success term | 0.570 | 0.295 | 15.653 | 12.757 |
| No price in training | 0.189 | 0.346 | −45.988 | 12.394 |
| No innovation features | 0.330 | 0.168 | 7.569 | 13.557 |
| Suppress repeats at test | 0.422 | 0.218 | 23.404 | 12.118 |

Delay-specific heads gained 0.091 [0.086, 0.097] points over shared outputs. The corresponding success difference of 0.008 pp had an interval crossing zero. The tail penalty cost 0.014 mean points and reduced tail loss by 1.122 points. Each ablation has a single matched training fit. Seed intervals describe evaluation variability.

## Retrospective equal-count comparison

Within each motor seed, delay, law, family and load group, average over all permutations of the four schedule assignments. This preserves purchase counts and timing frequencies exactly while breaking their association with individual episodes. Relative to this control the unscreened gain ranges from 1.699 to 1.983 points at delay zero, and 0.092 to 0.095 at twelve. At twelve the gate still loses successes against early-only. Matching learned schedule counts is a diagnostic, not a deployable policy.

---

# 11   Independent follow-up on long delays

## Why SAC was selected after the primary result

At eight actions SAC passed the success check but spent too much. At twelve the low-load net lower limit was just below zero. We therefore restricted a separate study to this family, without changing the frozen network. At eight we tested the original decision and a rule mapping only the double purchase to early-only. At twelve we retested the original gate. This preserves the possibility of deferring the first purchase.

Fresh calibration used 8,388,608 episodes across two delays and two laws. With 12 model–law–load cells, the new family uses 108 one-sided endpoints at 0.05/108. It requires full deployment or fallback. The primary and follow-up 95% events are separate. No combined 95% claim is made.

| Delay | Law | Eligible load | Success Δ pp | Net Δ | Saved % |
|---|---|---|---|---|---|
| 8 | 0 | Both, no repeat | +0.367 | 0.374 | 7.023 |
| 8 | 1 | Both, no repeat | +0.612 | 0.468 | 6.751 |
| 12 | 0 | Low only | +0.012 | 0.014 | 0.669 |
| 12 | 1 | Low only | +0.013 | 0.013 | 0.662 |

An independent 147,456 starts per delay and law evaluate each rule including fallback. At eight, the maximum certified tail bound for the no-repeat variant was 12.34 points. At twelve, high load failed the success bound under law 0. This targeted follow-up uses the same motor library and a smaller multiplicity burden. It cannot establish that more data alone repaired the gate.

---

# 12   Transfer across dynamics

## The calibration population matters

The primary joint rule saved 0.942% on hard contact and 0.162% on the payload task, but used 0.255% more readings on asymmetric contact. Plant identity is absent from the partition. This demonstrates why a guarantee within controller and load groups does not extend to every plant. PPO, A2C and TRPO always reverted to early-only. Their unchanged performance gives no evidence of positive certified benefit.

## A coupled arm in MuJoCo

We evaluated the unscreened gate with the 120 hard-plant motors on a two-joint system. The shoulder uses the transferred motor, while the second joint uses fixed feedback. A switch raises shoulder damping. Terminal energy includes both joints. We used the same 5,760 initial cases per delay with shared sensor noise within each paired comparison.

| Delay | Reference % | Success Δ pp | Net Δ | Saved % | Tail points |
|---|---|---|---|---|---|
| 0 | 54.757 | +2.500 | 2.895 | 39.375 | 16.174 |
| 4 | 54.479 | +1.424 | 1.649 | 44.323 | 13.353 |
| 8 | 54.288 | +0.677 | 0.748 | 29.271 | 5.677 |
| 12 | 53.420 | −0.035 | 0.317 | 46.823 | 6.406 |

The final success interval [−0.123, 0.054] pp includes zero. At prompt delivery the observed tail exceeds the target. Absolute success remains modest. We did not calibrate this environment and do not transfer the joint certificate.

---

# 13   Supporting a hexagonal cap

## Mechanical experiment independent of the learned gate

The original ORCA fingers grasp a 28 mm cap with the wrist fixed. A change in surface normal near a vertex can unload a supporting finger before its replacement is ready. We use predicted release phase and contact feedback to test this mechanism. This controller has access to simulated geometry and forces. It does not use the drive network.

Every three steps, a separate kinematic state evaluates signed mesh distance at the proposed finger pose. A damped Jacobian maps radial errors to joint increments. We use the minimum three-step average force of the supporting pair as a reserve. A 20-step lookahead selects a finger near release. With reserve below 0.22 N, the soft variant interpolates between grip and release. The full and mild variants add projected center and velocity correction with gains 0.35 and 0.15. The limit variant adds unloading above 2.2 N.

## Endpoints

Support duration is the number of rotation steps before the first frame with fewer than two contacts above 0.001 N, truncated at the end of active rotation. Final spin includes braking. A force event is a peak of at least 6 N. The strict score requires 4,060 steps, 360–370 degrees, at least 19 exchanges per digit, sufficient work, continuous support, no tray return, upright motion and a stable stop. Spin alone cannot pass.

Pilot, transfer, unloading and smoothing panels informed a five-way comparison on 72 fresh starts per variant. Three frozen hand policy seeds, six material settings and four initial perturbations form the panel. Repeated starts across variants count once. No hand result is part of the statistical guarantee.

---

# 14   Longer support can cost too much force

![Hand outcomes](hand.png)

Figure 4. Five controllers on the same 72 starts. The gap controller tracks mesh distance. Soft adds preloading and conditional release. Full and mild add center feedback. Limit uses the mild gain and an unloading term.

| Controller | Mean support | Mean spin (deg) | At least 6 N | Strict pass |
|---|---|---|---|---|
| Gap | 186.3 | 13.33 | 2 | 0 |
| Soft | 193.8 | 19.33 | 20 | 0 |
| Full | 195.5 | 36.84 | 38 | 0 |
| Mild | 211.6 | 24.34 | 32 | 0 |
| Limit | 215.3 | 24.57 | 30 | 0 |

The longest mean support came with 28 extra force violations. Full centering yielded the largest mean spin. No variant achieved the task.

In a further 36-start matched test, reducing the pinch multiplier to 0.4 and narrowing the release window lowered violations from 13 to 11 but also reduced mean final rotation from 32.24 to 23.16 degrees. Mean pre-brake rotation fell from 31.77 to 22.73 degrees. These results argue against using longer support as the sole training objective.

---

# 15   Limits and reproducibility

## What can be claimed

A delay-aware gate improved average priced utility at both long delays relative to an early reading. That improvement was insufficient to establish success preservation at the longest delay. Finite-sample screening identified a small deployment region. Partial deployment recovered some value relative to a binary gate. The separate SAC experiment suggests a distinction between choosing the first measurement time and deciding to pay twice.

## What is still missing

The calibration procedure needs paired potential outcomes. A physical system cannot usually be reset to precisely the same history. Simulator error, correlated delays and nonstationary contacts would invalidate the fixed-population argument. Calibration cost is reported as episode count and excluded from the per-episode read price. A useful next comparison would amortize it over a declared deployment horizon.

Alternative motor architectures, independent calibration libraries and a prospective replication of the no-repeat result remain necessary. The ORCA trials motivate optimizing force and contact viability together before learning a new measurement rule. No evidence here validates hardware deployment or establishes publication quality.

## Reproduction record

The directory hands-rl/paper_a/triage contains the protocol, hashes, round-specific reviews, saved networks, fresh motors, matched action outcomes, calibration sufficient statistics and plotting code. Run the analysis commands in the accompanying README to regenerate the tables and figures. All acquisition and hand experiments are simulations. The manuscript is a research draft.
