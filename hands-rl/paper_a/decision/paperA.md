# The value of sensing under calibration drift

**Paper A · A165–A167 · From delayed orders to learned sensing effort**

**New result.** In 30 paired fits per optimizer and learning rate, the combined intervention improved mean and lower-decile returns over matched PPO, SAC and TD3 baselines. All three trailed nominal model control. See pages 9–13. In A167, adding a signal offset to SAC still left a .24184 deficit to the signal rule. On degraded signals, both fee and non-fee losses increased (Paper B, pp. 15–16).

## Abstract

An observation may be worth delaying and still be too expensive to purchase. An earlier simulator study isolated this distinction under shocks and noisy warnings. We synthesize five follow-ups that vary the reliability of a warning, the age of calibration data and the information available after a measurement. We then ask whether a decision-oriented learner produces a reliable improvement in a second paid-sensing model.

The late-minus-early contrast turned positive before the late purchase paid for itself. Updating calibration helped on average when warning reliability rose or fell, assuming access to contemporary paired outcomes. A pilot limited to single observed outcomes incurred a loss. In a separate precision-control model, the proposed selector gained 0.00036 over prediction-based tuning but used more measurements and trailed a tuned fixed critic by 0.00176. The direction of the gain is sensitive to calibration privileges and reference policies.

Under exogenous variance reduction we derive the value of a delayed order. Forecasting delivery conditions improves mean return over three simple rules at three delays. A calibration gate loses to routine recalibration on average across five scales.

## Scope

[Act-Then-Measure](https://arxiv.org/abs/2303.08271) studies deliberate information gathering in partially observed control. We focus on decomposing a decision into purchase, timing and renewal under specified simulation costs. This paper combines historical results with one slice of A160. The two environments share a question but not identical state variables or rewards. Their sample counts and effect sizes are kept separate.

---

## Timing, purchase and warning quality

Let G denote late purchase return minus skipping after the fee. A timing comparison between late and early cancels the fee. It cannot identify the sign of G. In the zero-delay A159 follow-up, the late-minus-early contrast was −0.162 at shock 0.21 and +0.028 at 0.28. At the latter setting late still lost 0.271 relative to skipping. Eighty fresh evaluation blocks shared the same frozen controllers. Source files are in [Audit 01](https://github.com/aitachi/Aitachi-Hand/tree/main/hands-rl/paper_a/dva/audit01).

The displayed warning equals the original with probability r. Otherwise an independent uniform draw replaces it. Both sources exceed the high threshold with probability one quarter. Therefore

```
E[G | displayed high] = r E[G | original high] + (1−r) E[G].
```

At shock 0.35, the two endpoints were +0.11441 and −0.15581. This implies a descriptive break-even fraction near 0.577. It is a property of this replacement mechanism. The independent five-level sweep in Audit 02 had negative mean high-group gain at 0.50 and positive mean gain at 0.75. No exact threshold is inferred for other warning distributions.

A third audit crossed source and target reliability. Equal-budget matched calibration improved upon stale linear calibration by 0.00954 for declines and 0.00728 for increases. Four of twenty changes lost value. Contemporary paired labels were available in simulation. Assuming their availability at deployment would overstate what the controller can learn.

---

## Information visible to the learner

In [Audit 04](https://github.com/aitachi/Aitachi-Hand/tree/main/hands-rl/paper_a/dva/audit04) high warnings were randomized to a purchase or a skip during a 1,152-case pilot. Both greedy rules paid for exactly the same actions. One estimated the contrast between observed groups. The other diagnostic could also see the outcome of the action not taken. Their difference in full return was −0.00609 [−0.00782, −0.00436] for observed minus privileged. Under that design the observed greedy rule lost to skipping, including when measured only on deployment.

In [Audit 05](https://github.com/aitachi/Aitachi-Hand/tree/main/hands-rl/paper_a/dva/audit05), cross-fitted prognostic adjustment reduced pilot contrast MSE by 67.2%. Mean policy return relative to raw greedy rose only 0.00048 [−0.00090, +0.00185]. Of 800 decisions, 514 remained identical. Of the changes, 156 improved realized test value and 130 worsened it. Five reliability levels shared trajectories in each of 160 independent blocks.

For a pilot of length m and deployment of length n, with common pilot scores, gate change A−B and realized test gain D from always following high, the full return difference is n(A−B)D/(n+m). Thus an improved prediction that never changes a gate has no direct return effect. A change in the wrong direction can erase gains from several correct changes. This identity motivates the separate decision study in Paper B. Those experiments change the dynamics, learner and feedback design and are not replications of the numerical pilot effect.

---

## Independent mechanism check · Buying precision

The new environment is a feedback loop with one decision each step. Action +1 pays 0.04 to reduce the standard deviation of the remaining measurement error by a factor of five. With independent standard Gaussian innovations ε and ξ the equations before state clipping are

```
σ(v) = 0.07 + 0.26 |v|
x′ = 0.84 x + σ(v) (1−0.8 buy) ε
v′ = 0.75 v + 0.19 ξ
reward = −(x′)² − 0.04 buy.
```

Immediate expected gain is 0.96 σ(v)² − 0.04 before clipping. This one-step identity does not account for the future impact of current errors. Unlike the historical shock simulator there is no two-slot purchase schedule. The task tests precision choice, not a second replication of timing reversal.

In 96 new fitted-training seeds, 12 stages and 1,024 test rollouts per seed, discounted mean return was −1.44452. The MSE selector scored −1.44488. The paired difference was +0.000361 with descriptive 95% interval [−0.000127, +0.000848]. Average purchase count was 8.871 per episode, 0.022 more than MSE. The task-tuned fixed reference scored −1.44276 using 0.116 more purchases than the proposed selector.

The proposed method therefore cannot claim a joint gain in quality and cost. This analysis reuses the sense task from Paper B and was not a protected individual-task test. Further work needs a second independently implemented timing model with delay, asymmetric noise and limited calibration. The A159 audits, A160 code and all negative outcomes remain in the repository.

---

## Value at delivery · a finite-horizon result

A one-action delay reduced the frozen full-budget selector's mean return from −1.44234 to −1.60887 in A161. We therefore studied an explicit delay model in A162. This separate follow-up is motivated by the loss and uses fresh simulation draws. [LQG control and sensing co-design](https://arxiv.org/abs/1802.08376) provides relevant context for control-dependent sensing costs. Here an order changes one future disturbance variance under a fixed feedback loop. It does not reveal a hidden state or require a general POMDP solution.

Assume unclipped dynamics, independent Gaussian innovations, no capacity constraint and one possible order at each stage. An order at t arrives at t+d. Its fee c is charged at t. Write a = .84, b = .75, H = 12, γ = .97 and σ(v) = .07 + .26|v|. Define L = max(0,H−t−d).

**Proposition.** Relative to never ordering, expected improvement for any nonanticipating policy with binary orders U is

```
J(U) − J(0) = Σₜ γᵗ E[Uₜ Bₜ(vₜ)]
Bₜ(v) = .96 γᵈ E[σ(vₜ₊d)² | vₜ=v] Σₖ₌₀…L₋₁ (γa²)ᵏ − c.
```

An empty sum is zero. Ordering exactly when B is positive is optimal under these assumptions.

**Proof.** The state innovation at delivery is independent of past orders and has zero conditional mean. In the recursion for expected squared state, the cross term vanishes. The order removes a fraction 1−.2² of innovation variance. Each later squared state inherits the reduction with multiplier a². Sum its discounted effects to the terminal stage and subtract the fee. The driver evolves independently of orders. Conditioning at order time gives B, so choices maximize the sum pointwise. This argument fails with clipping, interacting sensors or a shared budget.

---

## Computing the threshold and testing delay

Conditional on current v, the future driver is Gaussian with mean μ = bᵈv and variance q = .19²(1−b²ᵈ)/(1−b²). For q positive,

```
E|V| = √(2q/π) exp(−μ²/(2q)) + μ erf(μ/√(2q))
E[σ(V)²] = .07² + 2(.07)(.26) E|V| + .26²(q+μ²).
```

At d=0 use σ(v)². The conditional second moment increases with |v|, giving a threshold when B changes sign. With no remaining benefit the optimal action is skip. In the clipped simulator we use this rule as an approximation.

![Cost and return as delivery is delayed](lag.png)

A162 used 128 new blocks of 2,048 paired trajectories. Current holds volatility fixed during transit. Deadline orders whenever delivery is possible. Myopic uses the immediate variance saving and respects the deadline. Never places no orders. At delays 1, 3 and 6 the forecast rule surpassed all three prespecified active comparators in mean return. Nine two-sided paired intervals used Bonferroni family error .05. Gains over Current were .00154, .00732 and .00831. At delay one the worst-decile return fell by .03733 against Deadline. Net improvement does not imply safer tails.

In the unclipped numerical check the largest absolute mean discrepancy between predicted and simulated gains was 1.71 standard errors or less across all nondegenerate arms. This is a consistency check, not proof of model validity in a new environment.

---

## When the scale is unknown

The analytic rule depends on the noise scale. A163 multiplied σ by an unknown constant k. We estimated k² using 64 separate calibration paths with no purchases, one transition each, and otherwise identical dynamics. The estimate is the sample mean of squared standardized innovations (x′−.84x)/σ(v). In the absence of clipping, the ratio of expected squared innovations scales by k². Clipping can bias the estimate downward. The controller multiplies the forecast variance saving by the fitted ratio before subtracting price.

| True k | Delay | Change vs stale | Adjusted interval | Order change |
|---|---:|---:|---:|---:|
| .5 | 1 | +.10685 | [.10541, .10830] | −5.60 |
| .5 | 3 | +.13491 | [.13375, .13606] | −5.61 |
| .5 | 6 | +.05683 | [.05634, .05732] | −2.00 |
| 1.5 | 1 | +.11011 | [.10802, .11220] | +4.08 |
| 1.5 | 3 | +.06661 | [.06511, .06811] | +2.61 |
| 1.5 | 6 | +.08924 | [.08698, .09151] | +3.04 |

The six paired contrasts used 128 new blocks, 2,048 test paths per block and family error .05. Pilot simulation steps are reported separately from deployment returns. For low noise and long delay the calibrated policy nearly always skips. For high noise its gain requires more purchases. At k=1 calibration reduced return by .00313 to .00463 across delays. A low-noise, one-step improvement in the mean also reduced worst-decile return by .13414. Only off-nominal means were primary.

---

## Is it worth rejecting recalibration?

A164 tested a new set of 128 calibration and evaluation blocks. Reuse the old scale if the sum of 64 squared standardized residuals lies inside the central 95% of a chi-square distribution with 64 degrees of freedom. Under the unclipped nominal Gaussian model that reference follows from independent standard normal innovations. In the clipped model it is a heuristic. Estimated activation at nominal scale was 6/128.

![Choice of comparator changes the gain](gate.png)

We averaged delays 1, 3 and 6 within each block. The gate beat recalibrating at nominal scale by .00369 [.00260, .00478] and beat stale calibration at four off-nominal scales. All five preselected intervals protected family error .05. The comparator changes across these tests. Against always recalibrating throughout, the equally weighted mean was **−.00106**. At scale 1.25 the gate missed useful changes and lost .00628.

Let p be nominal prevalence, m the nominal gain against recalibrating and n the mean gain across the four remaining scales weighted equally. Expected difference is pm+(1−p)n. The empirical indifference fraction −n/(m−n) was .379. Resampling entire paired blocks 10,000 times gave a descriptive percentile interval [.328,.430]. This post-hoc threshold depends on the mixture and is not a deployment recommendation.

These are known-structure control results. A separate simulator with state-dependent, correlated noise and an unknown transition law is needed to establish generalization. A mean gain under misspecification is insufficient evidence of safety or universal RL improvement.

### Proposed independent test (not yet run)

Use two independent simulators, one with a hidden switching sensor and one with a noisy actuator. Freeze development thresholds before evaluation. Cross delay (0, 1, 3, 6) with abrupt and gradual drift. Charge every calibration transition and compare forecasting, greedy sensing, periodic recalibration and a learned belief policy with the same actions. Require positive paired net return and a prespecified noninferiority bound on lower-decile return.

---

## Learning the value of sensing effort under hidden drift

**A165 · Paper A with decision optimization and a matched-budget audit**

How much of an unreliable reading should a controller buy? A binary order in A162 changed future variance directly. Here a continuous action buys a fraction of a noisy disturbance reading. The feedback law is fixed. Only effort is learned. This separates the cost of allocating information from learning motor dynamics. The learner is given neither simulator coefficients nor a regime label.

### Control model

Each of four stages exposes state x, volatility proxy v, warning w, price c, previous order and absolute x and v. Let z and e be independent standard normals. With independent innovation in v, the nominal mechanism is

```
v' = .70v + .65ξ      σ = .12 + .48|v|      ρ = .2 + .8w
y = ρz + √(1−ρ²)e     u = (1 + tanh h)/2
x' = clip(.65x + σ(z − u y), −4, 4)
loss = (x')² + c u
```

The action is chosen before the reading and does not observe z. A queued order pays now but uses the previous effort on today's signal. A low-quality signal is a separate test. During final training 25% of episodes queue orders. Per step, 20% reverse reliability and a disjoint 20% increase σ by 80%. Both arms see identical external draws. Returns sum four undiscounted negative losses. Training discounts by .97.

### A reference with privileged structure

Without clipping or delay, expected immediate loss conditional on x, v and w equals (.65x)² + σ²(1 − 2ρu + u²) + cu. Thus the one-step minimizer is clip(ρ − c/(2σ²), 0, 1). We compare two price multipliers, .50 and .32 in place of .50, selected on validation. This comparator knows nominal parameters. It is a diagnostic for the value of structural knowledge. Both neural methods must infer effects from experience. No global optimality is assumed under clipping, drift or delay.

---

## From observed losses to actor updates

For each batch, fit the realized next-state square by ridge regression with penalty 12. Features are 1, x², m, w, |v|, u, um, uw, umw, u² and u²m, where m = min(v²,6). Exponentially average coefficients with update fraction .15. Adding the known fee gives a local quadratic q(u) = A + Bu + Cu². Treat these coefficients as constants in policy gradients.

### Two interventions

1. For critic targets and PPO advantages, correct reward by .4 clip(loss − q(u), −4, 4)/(1 + 3E). The prediction uses previous batches. E is a running absolute prediction error with update fraction .1. The correction can introduce bias when the model is wrong.
2. Add an actor loss on the deterministic mean action. After the batch update, where C > .01, form b = clip(−B/(2C), 0, 1). Add .5 clip(q(u) − q(b), 0, 1)/(1 + E). Outside the gate use zero. The actor model includes current data. This is a local surrogate, not a cross-fitted estimate of long-run regret.

### Scope of the bound

For a true conditional stage loss f with uniform approximation error ε on [0,1], f(u) − min f ≤ q(u) − min q + 2ε. Apply the uniform bound once at u and once at the true minimizer. For convex q, the residual is C(u−b)² + (B+2Cb)(u−b), including the boundary term. This identity explains why a state-only intercept cancels. The guarantee concerns the **unclipped** surrogate in a single state. E does not certify ε. Neither clipping the penalty nor using a surrogate under hidden delays guarantees policy improvement.

### Risk

A stage excess penalty was screened and dropped. Validation uses mean return plus .1 times the mean of the lowest decile. The latter is also an independent test endpoint. The final objective has no formal CVaR constraint. Average conditional tails are distinct from the tail of a mixture.

---

## What the experiment can identify

### Selection and budgets

Use two hidden SiLU layers of 32 units, batched independent weights and custom CUDA Adam updates. Each fit receives 147 batches of 1024 four-step episodes (602,112 transitions). PPO uses three full-batch passes, GAE .95, clip .2 and fixed pre-squash standard deviation exp(−.65). SAC uses temperature .04 and learned scale. SAC and TD3 use twin critics, 16 batches of replay, four 2048-sample updates per collection and target mixing .025. TD3 delays actor updates by two. There are 441, 588 and 294 actor updates respectively. Equal interaction budgets do not imply equal computation or convergence.

Both neural arms independently choose between .0007 and .002 learning rates on 4,000 validation episodes per candidate. Evaluation uses 4,000 fresh paired episodes per regime. The baseline uses the same architecture, action, randomization, data budget and validation criterion. It has no learned loss correction or regret penalty. The added regression costs compute. Nineteen development rounds favored the proposed method in search opportunities. Matching final learning-rate grids cannot erase that asymmetry.

### Transfer and inference

The source, abrupt volatility shift, degraded signal, reversal and queued execution tests were seen during development. Two new equations increase persistence to .92 or transform x to clip(.85x+.12−.45σ|z|) before transition and charge .75 times squared negative inventory. They are stress tests in the same simulator. They do not constitute seven independent task families.

Thirty pairs per optimizer share environmental paths and exploration draws within each pair. Validation picks are made separately. Average the seven regime differences within a pair. Use two-sided paired t intervals at family error .05 across nine contrasts. A 20,000-resample percentile bootstrap is descriptive. No test episode is counted as a training seed. The local plan preceded the final run. This was not external preregistration.

---

## Results of the locked simulation comparison

Differences are in undiscounted return units. Positive is better except for fees. Intervals control family error at .05 for nine prespecified comparisons under the paired t assumptions.

| Optimizer | Net gain (interval) | Lower decile gain (interval) | Fee change |
|---|---|---|---|
| PPO | .0275 [.0169, .0381] | .0723 [.0064, .1383] | −.0433 |
| SAC | .1119 [.0765, .1474] | .4012 [.2928, .5096] | −.0492 |
| TD3 | .0649 [.0295, .1002] | .2561 [.1448, .3674] | −.0218 |

![Paired regime results](effort.png)

Net gains occurred in 29, 30 and 28 of 30 pairs. PPO lost .0362 under reliability reversal. The positive lag contrast for PPO was only .0042. The new high-inertia and stock equations showed positive sample means across algorithms. These regime-level findings are descriptive.

### Failure of the stronger comparison

Against the nominal model the gains were −.0389 [−.0446, −.0331] for PPO, −.3244 [−.3627, −.2860] for SAC and −.2746 [−.3216, −.2275] for TD3. No optimizer passed the full rule. A larger within-optimizer improvement does not imply a better policy.

---

## Why simpler controllers still matter

### Additional checks after the lock

On the same paths, select fixed effort from {0, .25} or a rule clip(k |v| w, 0, 1) with k in {.5, 1}. The latter uses two observable signals, without the simulator coefficients. Each family uses two validation choices. These exploratory comparisons were added after seeing the primary results.

| Return | Neural base | Joint | Fixed | Signal rule | Nominal model |
|---|---|---|---|---|---|
| PPO | −2.207 | −2.179 | −2.309 | −2.178 | −2.141 |
| SAC | −2.575 | −2.463 | −2.307 | −2.175 | −2.138 |
| TD3 | −2.474 | −2.409 | −2.306 | −2.171 | −2.135 |

The best neural result approaches a two-signal heuristic. Both off-policy learners trail even the fixed comparison. Their mean spending exceeds .48, versus about .23 for the fixed policy. Limited updates per transition, entropy pressure, imperfect calibration and the mismatch between nominal validation and shifted evaluation remain competing explanations. No causal attribution follows from this table.

### Research implications

A policy can reduce fees and improve its own lower tail while still allocating information poorly. The strongest evidence concerns a combined intervention within particular optimizers. It does not isolate reward correction from actor regularization. A new evaluation should cross both components, update density and initialization from a simple rule, allocate equal development budgets, then test on separate simulators with longer horizons. A safety claim additionally requires an explicit risk constraint and independent stress tests.

### Reproducibility

See the joint directory for the local plan, per-round sources, validation picks, paired metrics, actor weights and checks. Training was local on a laptop RTX 3070 using PyTorch 2.5.1. Paired networks occupy separate slices of a batch with a shared generator seed per algorithm and distinct random draws per slice. These are not 30 separate processes. Only aggregate episode statistics were retained. No robot or MuJoCo transfer is claimed.

**Follow-up A166.** With SAC at one fixed learning rate, the combined policy saved .11693 in non-fee cost against a validation-selected signal rule but spent .35275 more. Under degraded signals both costs rose. This exploratory check uses new paths on the same equations. See Paper B for the four-cell experiment.
