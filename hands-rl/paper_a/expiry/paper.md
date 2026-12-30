# Does forecasting measurement expiry improve control?

### A paired test of continuation value under delayed sensing and changing actuator bias

**Abstract.** An early sensor reading may arrive after the dynamics have changed. We distinguish the ability to predict that event from the value of acting on it. A two-output ridge estimator predicts bias shocks and reading validity. A two-stage fitted policy discounts a continuation correction using both predictions and suppresses it when split estimates disagree. We compare it to a myopic rule with identical observations, downstream estimator, calibration data and search budget.

> In 30 independent paired fits on three held-out drive models, joint scheduling used 17.28 orders per 100 episodes versus 17.54 for greedy. Its mean net difference was −0.00053 points. The success and tail criteria passed, but superiority failed.

A separate diagnostic supplied both policies with disturbance scales. Validity Brier loss fell by 0.00412, while a change in control return remained unresolved. A short-horizon extension trained new motor parameters in Walker2d, Hopper, Ant, FetchReach and a hex-cap ORCA simulation. Under leave-task-out sensing transfer, Walker improved against greedy and a tuned static schedule. Hopper and Ant beat greedy in the mean but lost to static. Fetch transfer was negative. No ORCA rotation succeeded.

### Scope

We test sensing policies in simulation with a fixed price. The primary comparison holds motors fixed to isolate information decisions. The extensions refit motors and treat the resulting four matched schedules as a small offline decision problem. They use short rollouts and overlapping folds. They are exploratory, with no independent cross-family significance claim.

**Units.** Net differences and CVaR use 100 times native normalized units. Eligibility differences use percentage points. Reads are per 100 contexts. A point on one external task has no common physical interpretation with a point on another.

---

## 1　Two predictions before a reading expires

A normalized drive first runs for 16 steps. At step 16 it receives a free noisy pilot. Paid orders at steps 16 and 20 observe the bias with Gaussian noise of scale 0.045, clipped to ±0.4. Orders cost 0.01 each. Delay is known and takes values 0, 4, 8 or 12. Free feedback remains available. After step 20 the fixed controller combines 85% feedback estimate with 15% sensor correction. The terminal score is exp(−E/0.06), where E=x²+0.18v² at step 32. Success requires E<0.04.

The motor follows saturating feedback with nonlinear springs and unilateral contact. A mechanical change occurs at 11, 18 or never, with equal probability. The observation includes a new synthetic warning Z uniform on [0,1]. The bias-shock indicator J at 18 follows

```
Pr(J=1 | Z, M) = 0.05 + 0.60 Z + 0.25 M
M = 1{mechanical change at 18}
b′ = clip(b + J σ ε, −0.4, 0.4),   ε ~ N(0,1).
```

The warning is observable before the decision. Neither M nor the realized J is a policy input. Simulated warning quality is an assumption. Predicting J differs from predicting the mechanical switch itself.

### A horizon-specific definition of expiry

Let R be the potential early reading. Define L=1{|R−b′|<0.08}. We fit h(X)≈E[J|X] and s(X)≈E[L|X] by ridge regression on pre-order features, Z, their squares and an intercept, with penalty 10. Predictions are clipped to [0,1]. Both planners receive h, s and h(1−s). The product is a heuristic interaction. It is not a calibrated joint probability.

This measures validity across one possible shock. It cannot recover a continuous lifetime distribution. The simulator supplies counterfactual labels during training even if no order is placed. Deployment from selectively observed logs would require separate identification assumptions.

---

## 2　Decision rule and a testable limitation

Let W be quality plus w times success minus τ times positive shortfall below 0.35. For early action e, the late rule πₑ orders if predicted paired gain Gₑ=Wₑ₁−Wₑ₀ exceeds calibration price p and the order can arrive. Two folds score late choices on trajectories excluded from the corresponding late fit. Fit ridge heads for

```
B = E[W10 − W00 | X] − p
C = E[π₁(G₁−p) − π₀(G₀−p) | X].
```

Greedy buys early if estimated B is positive. Let D be the difference of two half-sample continuation estimates. The frozen rule uses the following correction, with d the known delay.

```
U = clip(sign(Ĉ) max(0, |Ĉ| − 0.25|D|), −p, p)
K = 1{0<d<12} 1{|U|>0.1|D|} [1−h(1−s)] U
joint early action = 1{ B̂ + K > 0 }.
```

The late estimator is identical for matched configurations. Validation can select different configurations for the two policies. Split disagreement is a sensitivity check with no finite-sample coverage guarantee. The final selector separately enforces empirical risk constraints. It does not solve the general constrained MDP.

### Proposition　When calibration cannot change a decision

Hold the fitted heads, price and late rule fixed. For two probability pairs, the change in K is at most p times the sum of the absolute changes in h and s. This follows by expanding h(1−s)−h′(1−s′), applying the triangle inequality and using |U|≤p. Hence a larger original absolute decision margin guarantees the same early decision. Also |B̂|>p excludes disagreement with matched greedy. These are deterministic bounds.

For true early advantage A under a common late rule, changing an early binary decision changes expected value by E[(a′−a)A]. Thus improved prediction loss alone gives no positive lower bound on improvement. This bound concerns frozen heads. The recalibration diagnostic refits the heads and can change validation choices too.

---

## 3　Protocol, risk and reproducibility

**Primary population.** The nine drive plants follow the prior simulation family. IDs 0–3 train the sensing model, 4–5 calibrate and 6–8 test hard contact, asymmetric contact and payload. Three motor variants per plant were drawn from the existing bank by index modulo three. Held-out plant IDs refer to sensing fits. The bank has prior exposure to the evaluation dynamics. The test changes mass by ×1.22, damping by ×0.75, doubles feedback noise, adds velocity noise of 0.004 and increases shock scale from 0.14 to 0.24.

**Development.** Twenty sequential rounds used three new seeds per round. Each produced a record before the next configuration was chosen. Rounds 1–7 pooled delay choices. Round 8 introduced separate calibration by delay. Round 11 introduced an extra disagreement threshold, and round 13 introduced probability attenuation. Rounds 19 and 20 repeated round 14. Neither replication produced a positive mean net advantage. The final specification was retained without selecting a favorable new seed.

**Matched search.** Each arm considers two bases (squares with or without signed curvature), two shortfall weights (0, 2), three success weights (0, 0.25, 1) and four prices (0.002, 0.006, 0.01, 0.02), plus early fallback. Each delay chooses the highest net validation score among candidates with success at least early minus 0.005 and worst-decile mean loss at most early plus 0.005. Search counts and information are equal. Arithmetic costs differ.

**Confirmation.** Thirty seeds each contribute 49,152 training, 24,576 validation and 73,728 evaluation contexts. All four schedules share disturbances. The family of three one-sided paired t bounds uses α=0.05/3 and 29 degrees of freedom. Superiority requires positive net lower bound and both risk margins. This is an approximate seed-level inference conditional on this bank. Local locking is documented in lock.json. There was no external preregistration.

A local replay covered all 30 fits. Twenty of the same seeds also ran on two remote GPUs. The maximum absolute discrepancy in joint minus greedy net score was 0.000042 points. Replicas do not increase the sample size.

---

## 4　Primary result and delay ablations

| Arm | Net ↑ | Success % | Reads | CVaR ↓ |
|---|---:|---:|---:|---:|
| Skip |83.32838|88.4784|0|76.8024|
| Early |82.65073|88.6290|100|76.5308|
| Late |82.65787|88.6378|100|76.5211|
| Both |81.85423|88.7289|200|76.3728|
| Matched greedy |83.42060|88.7027|17.54|76.3941|
| Joint |83.42007|88.7008|17.28|76.3971|
| Joint allowing zero-delay correction |83.41148|88.6963|16.52|76.4006|
| Joint without probability discount |83.41912|88.7005|17.41|76.3959|

The net lower bound was −0.001352 points. The success lower bound was −0.004023 percentage points and the CVaR upper bound +0.006407 points. Both risk bounds met the 0.5-point margins. Joint won 6 of 30 comparisons on net score. The data do not establish superiority or exact equivalence.

| Delay | Joint − greedy net | Δ success | Δ reads |
|---|---:|---:|---:|
| 0 |0|0|0|
| 4 |−0.001934|−0.00778|−0.8610|
| 8 |−0.000193|≈0|−0.1525|
| 12 |0|0|0|

The endpoint ties are structural. Enabling the continuation correction at zero delay lowered net score by 0.03437 within that stratum. Turning it off prevents that loss by construction. At delay 12 the late read would arrive after the last usable action.

The full rule gained 0.00095 overall versus removing only the probability discount, with exploratory lower bound −0.00055. Greedy with the raw warning scored 83.41970 and greedy without it scored 83.41935. The warning improved prediction more visibly than return. These secondary contrasts were not included in the primary family.

---

## 5　Can better expiry estimates rescue performance?

In primary evaluation, the shock and validity predictors had Brier losses 0.21585 and 0.21936 versus 0.24557 and 0.23112 for constants estimated on training cases. This comparison does not establish well-calibrated probabilities.

A fresh 30-stream audit at reduced evaluation width included 1,105,920 contexts. Mean shock probability was 0.4319 versus 0.4333 observed. Mean predicted validity was 0.7158 versus 0.6517 observed, an overestimate of 6.41 percentage points. The absolute bin gaps weighted by counts across ten bins within each stream were 0.0069 and 0.0641. The same audit verified pending-read identity, horizon expiry, blindness to altered outcome labels and identical endpoint actions.

### Diagnostic with additional scale information

Ignoring saturation, conditional on J the reading error has variance 0.045²+Jσ². Define

```
g(σ) = erf[0.08 / √(2(0.045² + σ²))]
s*   = (1−h)g(0) + h g(σ).
```

We supplied both policies the correct scale for each split in a separate 30-seed comparison. Saturation near the limits makes this approximation imperfect. This is an informed sensitivity analysis and does not assume an agent can infer σ without measurement.

| Prediction | Mean validity | Observed | Brier ↓ | Joint net |
|---|---:|---:|---:|---:|
| Learned |0.7160|0.6520|0.21920|83.40345|
| Scale-informed |0.6364|0.6520|0.21509|83.40304|

Paired changes with pointwise 95% t intervals were −0.00412 [−0.00431, −0.00392] for Brier loss and −0.00041 [−0.00097, +0.00015] for joint net score. With scale information, joint minus greedy remained −0.00059 [−0.00127, +0.00010]. A smaller prediction error did not yield a detectable control advantage. This post hoc diagnostic motivates estimating errors near the decision boundary directly.

---

## 6　Independent motor fitting and transfer

We trained linear tanh motors by antithetic return-based parameter search in Gymnasium Walker2d-v5, Hopper-v5, Ant-v5 and FetchReachDense-v4. Ten seeds per task used 28 updates of five paired directions, up to 64 steps per training episode. Direction scale was 0.05 and the normalized update coefficient 0.018. The first actuator receives an injected bias that can reverse after one step. The free pilot is noisy. Paid observations reveal bias at steps 0 and 2 with delay 0 or 2. This accelerated timing probe is not a full benchmark training run.

| Task | Training steps | Test contexts | Outcome |
|---|---:|---:|---|
| Walker2d |155,072|2,560|32-step survival|
| Hopper |127,338|2,560|32-step survival|
| Ant |178,136|2,560|32-step survival|
| FetchReach |140,000|2,560|final reach flag|
| ORCA hex |204,800|360|strict rotation|

The locomotion indicator counts reaching step 32, including termination on that step. It measures neither walking quality nor 1,000-step survival. Returns are divided by 100 for locomotion and 10 for Fetch. The external validity target is absence of a switch. A supplied switch probability acts as a synthetic warning. Both policies see identical information.

**ORCA repair.** The first 10 residual fits used 153,600 steps. All 720 evaluation branches reached only one high-level callback. No deferred order could be tested. We excluded those records and trained ten new 10×4 joint residual matrices around an existing controller. Eight updates with two paired directions used angle offsets driven by material hints and phase. Orders at ticks 60 and 180 straddled a possible material switch at 120. Delay was 0 or 40 ticks. All branches reached both opportunities. No branch completed the strict hex-cap task. Spin divided by 360 is a diagnostic return only.

For motor i, offsets 1 and 2 modulo ten provide validation, offsets 3–9 provide training. Local fits use the target family. Transfer excludes the target from both fitting and selection. Motor i is evaluated on its own task. This transfers sensing decisions, not the motor. Task counts differ and pooled fitting is episode-weighted.

---

## 7　Where the comparator changes the conclusion

Differences are joint minus comparator in task-specific points. Static selects the best fixed schedule per delay on validation net score. It has no risk constraint and supplies a separate utility benchmark. Greedy and joint share the risk screen. Fold overlaps preclude treating these ten contrasts as independent significance tests.

| Task | Local vs greedy | Transfer vs greedy | Transfer vs static | Wins vs greedy |
|---|---:|---:|---:|---:|
| Walker2d |+0.0646|+0.0329|+0.4732|9/10|
| Hopper |+0.0496|+0.0442|−0.1180|10/10|
| Ant |+0.0535|+0.0757|−0.0365|7/10|
| FetchReach |+0.1975|−0.0475|−3.6470|9/10|
| ORCA hex |0|0|+1.0141|0/10|

**Walker.** The transferred policy saved 3.44 orders per hundred contexts versus greedy. The local and transferred mean improvements are consistent in this short probe. Their relevance to full-horizon PPO remains unknown.

**Fetch.** Nine positive contrasts conceal one loss of 0.6967 points. The largest win was 0.0476. Transferred reach frequency was 32.81% compared with 41.56% for local fitting. The transferred method also fell far behind always buying the late read. Negative transfer therefore persists.

**ORCA.** The policy ordered no reads. Static transfer spent money and obtained negligible spin differences. A positive net comparison here reflects avoided charges despite universal failure. No evidence supports a manipulation gain.

### Fold audit

In the first external analysis, latency alternated with index parity, exactly matching the two nuisance folds. Each model was evaluated on a latency block absent from its training data. The resulting all-tie comparison is invalid. We retained it as invalid_fold_diagnostic.csv. Stable sorting by latency before forming alternating folds restores both delays to each half. Assertions also check the paired observation prefixes. Primary drive data were already stored in contiguous latency blocks. The repaired external analysis remains exploratory.

---

## 8　Interpretation and limits

Information age, prediction quality and decision quality answer different questions. Earlier work relates feedback-control value to estimation discrepancy and age [1]. Active measuring has been studied via the act-then-measure heuristic [2]. Tail-sensitive optimization has a substantial prior literature [3]. Our work evaluates a particular capped continuation rule against a matched myopic alternative. It does not reproduce the full planners in these papers.

The strongest result is a controlled dissociation. The scale-informed correction changed prediction error much more clearly than paid control performance. One explanation is that few corrections cross a consequential action boundary. Another is that the fixed feedback blend already substitutes for most information. Neither explanation is isolated by the present comparison. The deterministic margin bound suggests a next experiment that intervenes on correction size while measuring realized regret on changed actions.

### Threats to interpretation

- The primary simulator exposes an engineered warning, observations from a known motor bank and all four schedule outcomes. A field deployment may supply none of these. The warning and shock model changed relative to A156, so cross-study score differences cannot identify the algorithm effect.
- Training uses in-sample probability features for training cases. The continuation folds protect only the late decision stage. No proof of independent nuisance estimates or conditional risk coverage is implied.
- Equal search counts do not account for engineering effort, hardware or elapsed training cost. Different return scalings change the effective price across tasks. The external comparison uses synthetic actuator shifts and short horizons. No hardware claims are made.
- Robust generalization would require fresh non-overlapping seeds, longer independent motor training, additional contact geometries and strong belief-state or recurrent planners. A zero-delay tie is a safeguard. The present data do not establish an algorithmic advantage across tasks.

### References

[1] [Relation between Value and Age of Information in Feedback Control](https://arxiv.org/abs/2403.11926).

[2] [Act-Then-Measure: Reinforcement Learning for Partially Observable Environments with Active Measuring](https://arxiv.org/abs/2303.08271).

[3] [Risk-Sensitive and Robust Decision-Making: A CVaR Optimization Approach](https://papers.nips.cc/paper_files/paper/2015/file/64223ccf70bbb65a3a4aceac37e21016-Paper.pdf).
