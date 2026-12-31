# The value of sensing under calibration drift

**Paper A · Mechanism study · updated with a separate control environment**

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
