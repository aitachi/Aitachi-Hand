# The value of sensing under calibration drift

**Paper A · Mechanism study · updated with a separate control environment**

## Abstract

An observation may be worth delaying and still be too expensive to purchase. An earlier simulator study isolated this distinction under shocks and noisy warnings. We synthesize five follow-ups that vary the reliability of a warning, the age of calibration data and the information available after a measurement. We then ask whether a decision-oriented learner produces a reliable improvement in a second paid-sensing model.

The late-minus-early contrast turned positive before the late purchase paid for itself. Updating calibration helped on average when warning reliability rose or fell, assuming access to contemporary paired outcomes. A pilot limited to single observed outcomes incurred a loss. In a separate precision-control model, the proposed selector gained 0.00036 over prediction-based tuning but used more measurements and trailed a tuned fixed critic by 0.00176. The direction of the gain is sensitive to calibration privileges and reference policies.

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
