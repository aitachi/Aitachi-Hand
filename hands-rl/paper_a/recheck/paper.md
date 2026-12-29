# When does a robot benefit from measuring again?

## Paired risk bounds for active sensing after a mechanical change

Paper A  /  Simulation study  /  A150

A measurement may become obsolete before the next control decision. We test whether a robot can revisit that decision without reducing its probability of success relative to one early reading. A two-stage policy learns from paired simulator branches. A separate finite-sample screen falls back to the reference in groups with insufficient evidence.

Across 24 fresh motor seeds, five controller families and three held-out drive tasks, the screened policy improved success from 94.130% to 95.110% while using 5.634% fewer paid readings. The success difference was +0.980 percentage points (paired 95% interval 0.918 to 1.043). Both PPO and A2C improved under prompt delivery in the specified disturbance model.

## Which part of the gain requires a second purchase?

On the unscreened policy, suppressing only repeat purchases cost 0.370 net points when late mechanical changes could alter actuator bias. With the extra bias change removed, the estimated effect was near zero. Delayed delivery could reverse the net gain. A tail penalty reduced severe losses but missed its target.

A secondary construction bounds both success and expected read savings for a continuum of mixtures of two specified laws. Its domain depends on the controller and delivery delay. Transfer to a two-joint simulation was positive. Hexagonal caps failed before a second observation became available.

## Scope

The evidence concerns standardized simulated disturbances and a fixed motor library. It includes no physical trials. The statistical statement concerns conditional group averages. Individual failures remain possible.

---

# 01   The decision and the evidence gap

## Three distinct questions

Can the robot defer its first paid observation? Can it repair a stale correction after paying once? Can it demonstrate that the resulting policy preserves success in a target population? Comparing a learned gate with one fixed schedule conflates these questions.

[Act-Then-Measure](https://arxiv.org/abs/2303.08271) and [Robust Active Measuring](https://arxiv.org/abs/2312.11227) motivate separating information acquisition from control under model uncertainty. [Percentile risk criteria](https://arxiv.org/abs/1512.01629) and [Constrained Policy Optimization](https://arxiv.org/abs/1705.10528) motivate explicit risk objectives. These ideas predate this experiment. Here we combine a paired intervention on repeat purchases with calibration of the deployed decision.

## A decision at each of two times

Let H be the observable history, a in {0,1} a purchase, and V the optimal continuation value for fixed motor commands and beliefs. At the last opportunity the expected improvement is

> D(H) = E[Y(1) − Y(0) | H] − c.

At the first opportunity the relevant contrast is E[V(H next, 1) − V(H next, 0) | H] − c, with a separate continuation history under each action. A fresh reading can replace an earlier correction. An early payment can also be redundant when a change is likely. Neither decision has access to the future switch.

The simulator evaluates all four paths under shared disturbances. This gives a training signal for the restricted sensing policy. Real deployments would require identified dynamics or randomized observations with overlap to estimate missing counterfactuals.

---

# 02   Matched contact dynamics

## Normalized drive

Each episode lasts 32 actions of length 0.08. With penetration force F, spring coefficients s and k, mass m, damping d, commanded input u and residual bias b, the update before speed and position clipping is

> v' = v + 0.08 [3 clip(u + b, −1, 1) − d v − s x − k x³ − F] / m
> x' = x + 0.08 v'

The asymmetric wall force is proportional to positive penetration on each side, with a side-specific multiplier. Starting mass varies by ±20% and clearance by ±18%. A uniformly drawn event has no switch, a switch at 11 or one at 18. A switch changes mass and damping, multiplies clearance by 0.74 and wall stiffness by 1.4. See servo.py in contact_value for the nine plant parameter sets.

An initial offset A uniform on [−0.32, 0.32] is corrected with a noisy estimate (SD 0.05). At 16 the offset becomes B, a sign reversal of A with probability 0.45, plus Gaussian noise of SD 0.07. At 18 the primary law adds noise of SD 0.14 to B only for the late switch. The comparison law retains B. Offsets and paid corrections are clipped to ±0.4.

## Shared resources

Every policy receives a pilot z with noise SD 0.18 and can use the clipped correction 0.55z. Paid readings at 16 and 20 have SD 0.045. The latest delivered reading replaces the correction. Motor weights, input limits and observation noise are matched across schedules. The reference buys at 16 only.

---

# 03   Learning when to revisit

## Information available at deployment

The first network uses 11 features from the pilot, prefix and current motion. At the second decision we augment this vector with 11 features computed along the selected branch. For measured contact load f and nominal motor command u, the innovation proxy is based on

> r = [(Δv / 0.08) + 0.4v + 0.7x + f] / 3 − u.

Changes between the first two and last two residuals, motion, current correction and their interactions can signal stale information. Load noise has SD 0.08. Saturation and unmodeled inertia can also generate residuals. The proxy cannot uniquely identify an actuator change. Hidden event labels and unpurchased observations are excluded from the deployed inputs.

## Objective over paired action paths

Let a and b denote purchase bits at 16 and 20. The first probability p and the branch-specific second probability q(a) give path weight w.

> w(a,b) = Bernoulli(a | p) × Bernoulli(b | q(a))
> E = x² + 0.18v²     Y = exp(−E / 0.06)     S = 1[E < 0.04]
> J = Y − 0.01(a+b)     ΔJ = J − J(reference)

We differentiate the weighted sum over four simulated paths. No sampled policy-gradient estimate of the purchase bits is required. Each network has a 64-unit SiLU layer and five family outputs. The frozen deterministic policy thresholds the first logit at zero and the second at 0.5. Sensitivity to this discretization is a reason to calibrate after fitting.

---

# 04   Tail control during training

## A constraint on the distribution of paired losses

A policy can increase average success while harming episodes already solved. For loss L = max(0, Y(reference) − Y), let T be the average loss in the worst 2% under the stochastic path weights. With a separate threshold η per motor family, minimize the following expression over η to obtain upper-tail CVaR.

> T(η) = η + E[max(L − η, 0)] / 0.02

For each family the desired inequalities are E[ΔS] ≥ 0 and T ≤ 0.15. We ascend the entropy-regularized Lagrangian with nonnegative multipliers λ and ν.

> E[ΔJ] + λ E[ΔS] − ν (T − 0.15) + 0.0015 Entropy(w)

Adam uses a learning rate of 0.007 for 240 updates with gradient norm capped at one. Starting from λ = 0.04 and ν = 0.003 we project λ − 0.5 E[ΔS] to [0,5] and ν + 0.003 (T − 0.15) to [0,0.5]. Starting at 0.02, η moves by 0.003 times (Pr[L > η] / 0.02 − 1) and is clipped to [0,1].

## What this objective can establish

The multipliers encourage feasibility during training. Finite updates, family imbalance, deterministic deployment and distribution shift all limit transfer of the constraint. We therefore report test tail losses directly. The separate binomial screen below covers a binary success difference. Its proof supplies no CVaR guarantee. The descriptive worst 5% column in outcomes.csv uses a different tail fraction from the training diagnostic in external.csv.

---

# 05   A finite-group safety statement

## Proposition 1   Paired success protection

Fix the trained motor library, candidate, reference, simulator law and partition before calibration. Partition episodes by motor family and whether peak absolute noisy prefix load exceeds 0.4. This is a contact proxy. Let H denote reference success followed by candidate failure, R the reverse discordance. In each cell g,

> ΔS(g) = Pr(R | g) − Pr(H | g).

Sample motors uniformly with replacement and independently generate episodes. Conditional on cell size n, each discordance count has a binomial marginal. Use exact one-sided Clopper–Pearson limits with error ε = 0.05 / 20 for each of ten upper harm and ten lower rescue limits. For k events the lower endpoint is the ε quantile of Beta(k, n−k+1) when k > 0, otherwise zero. The upper endpoint equals one minus the lower endpoint for n−k. Empty cells fall back.

> B(g) = lower(R | g) − upper(H | g)

Deploy the candidate on cells with B ≥ 0 and take the reference elsewhere. With probability at least 0.95 over calibration, every deployed cell has nonnegative population success difference.

## Proof and limitations

By binomial inversion each endpoint fails with probability at most ε conditional on size, hence also marginally. A union bound covers all 20 endpoints simultaneously. On this event each accepted difference exceeds or equals its bound. Rejected cells have zero difference by construction. Selection among cells cannot invalidate this simultaneous event. No independence between H and R is needed. See [exact binomial intervals](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html).

Protection applies to the population mixture within each cell. Individual episodes can be harmed. A new controller library or timing law requires new evidence.

---

# 06   Development and independent tests

![Twenty fitting decisions](development.png)

Figure 1. The shared development panel supports selection only. Each new fit followed a written review of the preceding fit.

Twenty fits used distinct cohorts of 40 existing motors on four training plants and 12,615,680 new initial conditions in total. Each fit trained new acquisition networks. The two development plants used 120 motors and 122,880 starts. Among policies with positive net gain, nonnegative success change and fewer reads overall and for both PPO and A2C, fit 11 had the highest overall net gain. Protocol 15b1153 and lock b99a88e precede the new test fits.

## Independent motor training

We then trained 360 new motors on the hard, asymmetric and payload plants. Each of 24 seeds covers all five families and three plants. Each motor used 24 updates of 6,144 trajectories of 32 actions. These compact implementations share a stabilizing initialization and a tanh policy over x, v, x|x| and v|v|. Results describe acquisition on these controllers. They cannot rank standard RL packages.

After 3,145,728 separate calibration episodes, each main panel used 1,024 starts per motor. Paired 95% t intervals summarize variation across 24 seed means for the realized mask. A shared calibration step couples the blocks. These intervals are descriptive and omit refitting and calibration uncertainty.

---

# 07   Prompt delivery under joint changes

![Paired results by controller](main.png)

Figure 2. Changes relative to paying once at action 16. Net points are 100 times J. Success differences are percentage points (pp).

| Family | Success Δ (pp) | Reads per 100 | Lost | Rescued |
|---|---|---|---|---|
| PPO | +0.161 | 83.401 | 41 | 160 |
| A2C | +0.392 | 94.642 | 66 | 355 |
| TRPO | 0.000 | 100.000 | 0 | 0 |
| SAC | +1.857 | 100.214 | 411 | 1,780 |
| TD3 | +2.492 | 93.570 | 689 | 2,526 |
| All | +0.980 | 94.366 | 1,207 | 4,821 |

The screened policy improved net score from 88.857 to 90.438, a gain of 1.581 [1.528, 1.634]. The PPO success interval was [0.121, 0.202] pp and A2C [0.315, 0.469] pp. SAC spent slightly more. TRPO always used the fallback. Late switches required 102.519 reads per 100 with +1.831 pp success.

---

# 08   Where the screen intervenes

![Simultaneous lower limits](bounds.png)

Figure 3. Calibration by observable load and controller. The two TRPO groups lacked evidence for deployment. They account for one fifth of the test panel.

## Why there are still losses

The four PPO and A2C cells passed. For PPO the lower bounds on net success were +0.063 and +0.145 pp at low and high load. The A2C bounds were +0.212 and +0.442 pp. These are lower bounds on a difference of two risks. They allow one recovered episode to offset a loss elsewhere in the same group. In safety-critical use, a separate absolute limit on harm may be necessary.

On the main test the unscreened policy used 83.389 readings per 100 and gained 1.742 points. The screen raised consumption to 94.366 and reduced the gain to 1.581. It removed ten harms and thirteen rescues. A failed calibration test is inconclusive about the true sign of the difference.

Without the extra actuator shock, the same mask gained 0.520 points [0.481, 0.559] and 0.439 pp [0.390, 0.489], saving 8.069% of reads. PPO alone changed by +0.003 pp [−0.024, 0.030]. The original guarantee does not extend to this comparison law.

---

# 09   Is a second reading necessary?

## Matched ablations before calibration

| Schedule or refit | Net Δ | Success Δ (pp) | Reads per 100 |
|---|---|---|---|
| No paid reading | −3.262 | −1.862 | 0.00 |
| Always early | 0.000 | 0.000 | 100.00 |
| Always late | +1.171 | +0.520 | 100.00 |
| Always twice | +0.433 | +0.560 | 200.00 |
| Block every late purchase | −0.991 | −0.215 | 29.83 |
| Block only repeat purchases | +1.372 | +0.659 | 69.92 |
| Refit without innovations | +1.236 | +0.640 | 108.06 |
| Refit without success dual | +1.743 | +0.982 | 83.36 |
| Refit without tail penalty | +1.797 | +1.013 | 80.04 |
| Refit without either | +1.797 | +1.013 | 80.04 |
| Full candidate | +1.742 | +0.981 | 83.39 |

Suppressing only the second purchase on paths taking both preserves deferred first purchases. The repeat contribution was +0.370 points [0.351, 0.389] and +0.322 pp. With no extra actuator shock the net contrast was −0.004 points and its interval included zero. The screened rule bought twice on 13.323% of starts and deferred its only purchase on 31.541%.

## Price of tail control

The four refits reuse training starts and initialization. Adding the tail penalty reduced harms from 1,503 to 1,217 and worst-2% mean loss from 18.665 to 17.076 points, costing 0.055 mean points. Even after screening, 17.006 exceeded the 15-point target. The success dual alone had little effect. These matched refits give no between-fit uncertainty for the ablation effects.

---

# 10   Delivery time changes the decision

![Same delays on comparison arms](delays.png)

Figure 4. Frozen unscreened decisions with equal delivery delays across paired paths. Each point uses 138,240 starts. A late reading arriving after the horizon is suppressed.

| Delay in actions | Joint Δ net | Joint Δ pp | Fixed bias Δ net | Fixed bias Δ pp |
|---|---|---|---|---|
| 0 | +1.762 | +0.937 | +0.579 | +0.417 |
| 4 | +0.842 | +0.666 | −0.112 | +0.236 |
| 8 | −0.201 | +0.281 | −0.744 | 0.000 |
| 12 | −0.212 | −0.247 | −0.278 | −0.197 |

At delay eight under joint change, the terminal success threshold hides deterioration in the smooth score. At delay twelve even the success contrast reverses. The fixed gate has little time to exploit a correction and may order information that is stale upon arrival.

## Practical restriction

The primary screen is valid at prompt delivery only. A controller with a known delay can calibrate a separate fallback. A variable delay correlated with contact needs a new model of delivery and calibration of the resulting policy.

---

# 11   Joint limits for success and cost

## Exploratory extension   A separate calibration family

The primary screen controls success alone. Against exactly one paid reading, expected saving equals the probability of zero purchases minus the probability of buying twice. Let Z and T denote these events. Use a second set of 25,165,824 calibration episodes, crossing the two laws and four known delays.

> B = lower(R) − upper(H)     C = lower(Z) − upper(T)

Allocate 0.05 / 320 per endpoint for four endpoints in each of 80 cells. The same union argument gives at least 95% simultaneous coverage for this family. This is separate from the primary 95% statement. Require B ≥ 0 and C > 0 under both laws at the declared delay. Otherwise pay once at 16. Strict savings apply only in accepted cells.

| Delay | Accepted / 10 | Law | Success Δ pp | Saved % | Net Δ |
|---|---|---|---|---|---|
| 0 | 3 | Joint | +0.556 | 2.287 | +0.615 |
| 0 | 3 | Fixed bias | +0.293 | 3.047 | +0.290 |
| 4 | 1 | Joint | +0.046 | 0.268 | +0.055 |
| 8 | 1 | Joint | +0.024 | 0.268 | −0.025 |
| 12 | 0 | Joint | 0.000 | 0.000 | 0.000 |

Only low-load SAC and both TD3 cells survive at zero delay. Neither PPO nor A2C qualifies uniformly over both laws. Savings count reads and exclude the expense of simulator calibration. A guarantee on continuous net utility would require another endpoint. This extension reuses the delay test panels and was devised after inspection.

---

# 12   A range of valid disturbance mixtures

## Proposition 2   An interval from two endpoint laws

Suppose a simulator independently selects the joint law with probability θ and otherwise keeps the post-16 bias fixed. The laws induce the same distribution of the prefix group G. Thus Pr(joint | G) = θ. On the simultaneous event from Section 11, linearity gives, for each cell at a specified delay,

> B(θ) = (1−θ) B(fixed) + θ B(joint)
> C(θ) = (1−θ) C(fixed) + θ C(joint).

These are lower bounds on the two mixture differences for all θ at once. Intersect the two nonnegative half-intervals with [0,1]. This costs no additional endpoints. For strict savings exclude roots of C. If the laws shift the prefix frequencies, one needs cell-specific mixture weights instead.

| Prompt group | Lower θ | Upper θ | At θ = 0.5 |
|---|---|---|---|
| PPO low | 0.05951 | 1 | pass |
| PPO high | 0.28887 | 1 | pass |
| A2C low | 0.01989 | 1 | pass |
| A2C high | 0 | 0.85316 | pass |

At θ = 0.5 seven cells qualify. On a fresh 368,640-start mixture panel, success improved by 0.477 pp [0.424, 0.530] and reads fell 7.909%. PPO gained 0.053 pp while saving 18.883%. A2C gained 0.203 pp while saving 7.547%.

The interval [0.29, 0.85] is inside all four displayed ranges. θ describes the law selected before an episode, not the frequency of mechanical switches. No estimate for a real system is available. Unknown θ outside justified limits warrants fallback.

---

# 13   Transfer to a coupled arm and ORCA

## A continuous shoulder signal

We applied the frozen gate to a two-joint MuJoCo arm using shoulder observations and 120 motors from the hard plant. The terminal energy sums both joints. Across 5,760 starts the candidate improved success from 51.458% to 53.663%, a difference of 2.205 pp [1.709, 2.701]. It gained 2.813 points and saved 31.91% of readings. The low absolute success and shared motor library constrain the interpretation. No binomial screen transfers to this arm.

## A separate mechanical test of when a revisit can help

For a fixed-wrist ORCA hand manipulating a 28 mm cap, a delayed measurement has value only if the grasp survives. The hand uses an independent heuristic. We do not apply the drive network or its guarantee. A known contour changes the desired radial support at angle φ relative to the cap. For an ellipse of axis ratio ρ and a regular hexagon of circumradius r,

> h(φ) = r sqrt(cos² φ + ρ² sin² φ)
> h(φ) = r cos(wrap(φ, −π/6, π/6))

A damped Jacobian inverse maps radial corrections to the original thumb, index and middle fingers. For ρ = 0.96 the design adds 0.13 mm closure and 0.15 mm clearance compensation, modifies lift and travel during exchanges and carries corrections into braking. Geometry is supplied by the simulator.

On alternating replicates material changes at cycle five. At six, a normalized spin discrepancy above 0.35 in magnitude or minimum load feature below 0.3 triggers a refreshed material hint. This timing cannot repair an earlier loss of support.

---

# 14   Failure before a measurement

![Hand mechanics](hand.png)

Figure 5. Three policy seeds × six material pairs × two starts. Each variant uses the same 36 cases per shape. The 324 executions contain 108 distinct starts.

| Shape | Original | Geometry | Geometry + recheck | Rechecks |
|---|---|---|---|---|
| Ellipse 0.99 | 1/36 | 15/36 | 15/36 | 22 |
| Ellipse 0.96 | 0/36 | 13/36 | 14/36 | 22 |
| Hexagon | 0/36 | 0/36 | 0/36 | 0 |

The strict score requires 4,060 steps, 360–370 degrees, sustained support, no tray return after lift, three contributing fingers, repeated exchanges, force limits and a stable stop. Removing brake compensation, trajectory drift correction or outline compensation from the 0.96 geometry variant yielded 4, 8 and 0 successes respectively. One additional success across 44 new readings is weak evidence for sensing.

The hexagonal variants never reached the revisit. A separate 48-case gap diagnostic achieved at most 79.58 degrees and exceeded force limits 20 times. Another 72 center-feedback tests also failed. These exploratory searches cannot be pooled as independent replications.

---

# 15   Interpretation and replication

## What survived the controls

Under prompt delivery a second opportunity can improve success and reduce the number of readings on average. The value attributable to a repeat purchase depends on whether the actuator correction becomes stale. Simultaneous bounds identify regimes in which two resources can be protected together. Outside those regimes the fallback is expensive but explicit.

## What remains unresolved

The original PPO and A2C problem was measured in a different timing regime. These results support a qualified remedy. At long delays even the sign of the pooled effect changes. The training objective missed its tail target. The geometry study does not establish a reliable solution for noncircular caps. More powerful sensing alone cannot help after a grasp has already failed.

The next discriminating tests are a prospective delay-conditioned policy against a tuned deterministic residual threshold at equal read counts, repeated independent calibration libraries and a contact planner that acquires support before a vertex transition. Hardware measurements are needed to bound the mixture weights, sensor latency and acquisition cost. No claim of hardware safety or journal readiness follows from the simulation.

## Replication record

The repository directory hands-rl/paper_a/recheck includes the protocol, lock, individual reviews, training curves, motor weights, paired outcomes, calibration counts, figures and verification code. The accompanying README explains how to regenerate tables from saved data and identifies full-simulation dependencies. Intervals outside the simultaneous calibration procedures are exploratory. The twenty development fits share a selection panel and are never counted as twenty independent confirmations.

Simulation manuscript. No external registration, independent laboratory replication or peer review.
