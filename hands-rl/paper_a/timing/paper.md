# When does waiting pay? Measurement substitution after a dynamics switch

### A paired simulation study of paid sensing under delayed feedback

**Abstract.** A second observation can replace an early one, yet a controller must order the first before knowing whether a disturbance will occur. We isolate this timing problem by replaying four sensing schedules with common disturbances and a frozen feedback controller. A fitted two-stage policy backs up the incremental value of a later order. Its comparator estimates the same local contrasts and omits the continuation adjustment. Both choose among 48 settings and an early fallback under empirical success and tail constraints.

> Across 30 independently fitted sensing policies on three held-out plant types, joint scheduling saved 83.31% of orders versus one early read. It lost 0.0128 net points to tuned greedy scheduling. Five of six directional criteria passed. The joint superiority claim failed.

A separate paired factorial study located a reversal in the value of timing. In episodes with a step-18 mechanical transition and noisy feedback, increasing bias-shock scale from zero to 0.24 moved late minus early from −0.238 to +0.274 points. The interaction between orders stayed negative. This combination identifies an opportunity for conditional scheduling without establishing that the learned correction captures it.

### Research questions

1. **Substitution.** Does an early read reduce the average incremental value of a later one? Can the preferred timing reverse while the interaction remains negative?
2. **Control.** Does a fitted continuation term beat a myopic policy with equal information, calibration data and tuning opportunities?
3. **Transfer.** How do delay, bias shocks and degraded feedback affect those comparisons under changed mechanics?

All scores, loss and risk differences below use a 100-point scale. Success differences use percentage points. The experimental unit is an independently sampled fit and evaluation stream conditional on the motor bank. This study makes no hardware or general deep-RL performance claim.

---

## 1　A paired model of information value

Let e,l ∈ {0,1} denote paid orders at steps 16 and 20. Let Yₑₗ be terminal quality under that schedule, S its success indicator and N=e+l. Price c=0.01 per read gives U=Y−cN. The primary risk measure is the mean loss 1−Y in the worst 10% of episodes, computed within each fit. The implementation uses the largest ceil(0.1n) losses.

### A1　Separate timing from substitutability

```
T = E[Y01 − Y10]                  late versus early
I = E[Y11 − Y10 − Y01 + Y00]      interaction
```

Additive charges cancel in both estimands. A negative I means the expected gain of ordering late falls after ordering early. It says nothing about the sign of T. To see this, write the four conditional means as b + ae + dl + iel. Then T=d−a and I=i. Keeping i fixed while exchanging a and d reverses T. This is an elementary factorial identity. The empirical question is whether the two quantities move differently in a physical simulation.

### A3　The continuation correction

For a fixed trained late rule π, define W=Y+wS−τ(0.35−Y)₊ and Lₑ=Wₑ₁−Wₑ₀. Given initial observations X and later history Hₑ, the early advantage for this rule is

```
B(X) = E[W10 − W00 | X] − p
C(X) = E[π(H1)(L1−p) − π(H0)(L0−p) | X]
A(X) = B(X) + C(X).
```

This follows by expanding the two expected returns for e=1 and e=0. Greedy uses B. Joint uses B+C. The fitted price p is a calibration parameter. Evaluation always uses c. I alone cannot recover C because the later decision can depend on its history. Even large schedule interactions need not imply a valuable policy correction.

---

## 2　Estimation, constraints and error

We regress paired late gains separately for both early actions, using ridge regression within a delay-specific feature block. The late rule orders when the estimated gain exceeds p and an order can arrive before termination. Alternating trajectory indices form two folds. A late rule fitted on the opposite fold scores each training observation to form continuation labels. The deployed late rule is refitted on all training trajectories.

```
R(F,y) = (FᵀF + λId)⁻¹ Fᵀy
D = difference of two half-sample continuation predictors
C* = clip(sign(Ĉ) (|Ĉ| − 0.25 |D|)₊, −p, p)
early order = 1{ B̂ + C* > 0 }
```

The folds share nuisance fits. D is a stability heuristic without a coverage guarantee. The price cap can suppress real option value. With a fixed continuation rule and a conditional bound |B̂−B|≤b, |C*−C|≤r, regret from the early sign choice is bounded by (b+r) times the indicator |A|≤b+r. Indeed, a sign error requires |A|≤|A−B̂−C*|≤b+r and costs |A|. In particular |B̂|>p rules out a changed decision from the capped correction. These deterministic facts supply no learned bound on b or r and no guarantee for the refitted late rule.

### Validation problem

Maximize mean U on validation subject to success at least early minus 0.005 and CVaR loss at most early plus 0.005. Both arms include early, four feature/risk combinations, w ∈ {0, 0.25, 1} and p ∈ {0.002, 0.006, 0.01, 0.02}. The feature choices are linear plus squares with λ=10, or with additional clipped signed squares and the same λ. Each is crossed with τ ∈ {0,2}. Intercepts are penalized. The shortfall surrogate differs from CVaR. Validation enforces empirical feasibility only.

The primary comparator has identical action rights and shares the late estimator. Its continuation label is zero. Equal data and search sizes do not equalize arithmetic cost. Development targeted the joint arm. A separately tuned greedy family could be stronger.

---

## 3　Simulation and evaluation protocol

The normalized drive follows semi-implicit updates with step 0.08, velocity clipped to ±4 and position to ±3. Input is a frozen tanh controller over x, v, x|x| and v|v| plus residual bias after compensation. Saturated drive force balances viscous damping, linear and cubic springs, and unilateral contact. A switch at step 11, 18 or never changes mass, damping, clearance and contact stiffness with equal sampling probabilities. See servo.py for the nine parameter tuples.

At step 16 the bias may reverse. A noisy pilot observation supplies free compensation. Purchased reads carry Gaussian noise of scale 0.045 and arrive after 0, 4, 8 or 12 steps. The late history uses feedback innovations and the correction actually available. A second bias perturbation occurs only in step-18 switch episodes. From step 20, the same 85% feedback and 15% sensor blend applies to every schedule. This fixed blend can attenuate differences. For energy E=x²+0.18v² after 32 steps, Y=exp(−E/0.06), S=1{E<0.04}.

### Split and audit

- Training plants 0–3, validation 4–5, evaluation 6–8 (hard, asymmetric, payload). Three existing motor variants per plant, reassigned by index modulo three. The evaluation motors were previously trained on these plant types. Transfer concerns the sensing policy only.
- Twenty sequential development rounds, three fresh fits each. Validation plant types also served development evaluation with independent samples. Round 20 repeated round 19. No development estimates enter primary inference.
- Thirty new seeds, each with 49,152 training, 24,576 validation and 73,728 evaluation episodes. All schedules share disturbances. The 2,211,840 primary episodes are paired contexts. They do not constitute independent training repetitions.
- Evaluation scales mass by 1.22 and damping by 0.75, increases bias-shock scale from 0.14 to 0.24, doubles feedback noise ratio and adds velocity noise of 0.004. Test labels, plant IDs and event times are excluded from action inputs. Controller coefficients and delay are visible.

---

## 4　The strong baseline changes the answer

| Policy | Net ↑ | Success % | Reads / 100 | CVaR ↓ |
|---|---:|---:|---:|---:|
| Skip |83.5110|88.6040|0.00|76.5577|
| Early |82.8423|88.7626|100.00|76.2848|
| Late |82.7944|88.7373|100.00|76.3217|
| Both |81.9945|88.8272|200.00|76.1748|
| Delay-specific static |83.5092|88.6063|0.83|76.5529|
| Development greedy |83.5874|88.8049|16.55|76.1980|
| Constrained greedy |83.5846|88.8128|17.55|76.1786|
| Constrained joint |83.5717|88.8057|16.69|76.1818|

### Locked primary comparisons

For each of two comparators, require positive net difference, success difference above −0.5 and CVaR difference below +0.5. Use one-sided paired t bounds with 29 degrees of freedom at 1−0.05/6. Values are joint minus comparator. The familywise interpretation depends on valid marginal t approximations. No distribution-free conditional guarantee follows.

| Comparator | Net lower | Success lower | CVaR upper | Pass |
|---|---:|---:|---:|---:|
| Early |+0.7246|+0.0324|−0.0875|3/3|
| Constrained greedy |−0.0158|−0.0131|+0.0179|2/3|

The mean difference versus constrained greedy was −0.0128 points. Saving another 0.86 orders per hundred episodes did not offset lost terminal quality. The margins allow a small deterioration. They cannot certify exactly unchanged performance.

### Component checks

With the narrower 12-setting development selector, joint scored 83.5685, its matched greedy 83.5781, unshrunk backup 83.5683 and no downside term 83.5756. Removing downside protection increased tail loss from 76.1730 to 76.2246. These secondary comparisons use a soft validation penalty. Their differences cannot be attributed solely to the final constrained selector.

---

## 5　Delay and cross-plant transfer

| Stratum | Reads / 100 | Success % | Δnet vs greedy | Δnet vs early |
|---|---:|---:|---:|---:|
| 0 steps |39.62|89.264|−0.0394|+0.5780|
| 4 steps |19.97|88.788|−0.0070|+0.6667|
| 8 steps |7.16|88.572|−0.0050|+0.7534|
| 12 steps |0.007|88.599|≈0|+0.9199|

The large saving at long latency reflects low actionability. At delay 12 a late order cannot arrive during the episode. Relative to early, success fell 0.0675 and 0.0425 percentage points at delays 8 and 12. A favorable average hides these declines. Roughly three quarters of the mean net deficit against constrained greedy came from the zero-delay group.

| Plant | Joint net | Success % | Δnet vs greedy |
|---|---:|---:|---:|
| Hard contact |88.3725|93.925|−0.0126|
| Asymmetric contact |76.9706|80.408|−0.0027|
| Payload |85.3721|92.084|−0.0231|

On step-18 transitions, joint scored 82.1420 with 88.051% success versus 84.2882 and 89.184% in other episodes. The corresponding net differences against greedy were −0.0072 and −0.0157. Event groups are post hoc diagnostics and are unavailable at the early decision.

### Interpretation

Cross-fitting addresses a particular source of optimistic backup bias. It does not remove model approximation error or guarantee that the policy selected at validation transfers. The joint correction is a difference of two learned continuation payoffs. A useful late measurement may coexist with a small difference between those payoffs. This explains why timing reversals alone are insufficient evidence for an advantage from recursion. Measuring decision disagreements and independently estimating their conditional regret would directly test that explanation.

---

## 6　A timing reversal under added disturbance

After the primary comparison, we ran a two-by-two diagnostic using 30 new paired streams and 36,864 evaluation contexts per cell per stream. Mass and damping shifts stayed fixed. We varied the scale of the additional bias disturbance and jointly toggled feedback and velocity noise. Zero bias shock leaves the mechanical switch intact. We held the training and validation streams constant across cells.

### Episodes switching mechanically at step 18

| Bias scale | Feedback noise | T | I | Joint − greedy |
|---|---|---:|---:|---:|
| 0 | nominal |−0.232|−0.147|−0.0197|
| 0.24 | nominal |+0.284|−0.091|−0.0051|
| 0 | elevated |−0.238|−0.148|−0.0204|
| 0.24 | elevated |+0.274|−0.094|−0.0058|

Under elevated noise the paired change in T was +0.5116 points (pointwise 95% t interval +0.5037 to +0.5195). The interaction moved +0.0543 (+0.0512 to +0.0574) and stayed negative. At nominal noise the changes were +0.5154 and +0.0555. These exploratory intervals do not adjust for selecting the diagnostic after primary evaluation.

Even in the elevated-noise shock cell, late alone trailed skipping by 0.4674 points within the switch group. Waiting became preferable to ordering early, yet buying routinely remained costly. Across all episodes in the four cells, joint trailed constrained greedy by 0.0117–0.0173 points.

### Implications for information value

The mechanical switch and the additional bias disturbance play different roles. Under this simulator, the early reading can become stale while the later one observes the changed bias. A policy must forecast that risk before the shock, then distinguish actual changes from feedback noise. The factorial intervention identifies the effect of altering the bias distribution within this model. It does not establish the effect of arbitrary dynamics changes or prove a general causal law.

---

## 7　Positioning and limits

Active measurement is an established decision problem. Act-Then-Measure separates control and sensing in a partially observable setting [1]. Here the motor is fixed, paid sensing is noisy and the four potential schedules can be simulated together. Our comparator is an internal myopic regression policy. It is not a reproduction of ATM. CVaR-based decision making also has established theory [2]. We use a finite validation screen on empirical terminal losses. This falls short of solving a general risk-sensitive MDP.

The contribution supported here is a controlled separation of schedule interaction, preferred timing and incremental policy value. The validation screen and capped backup are candidate mechanisms. Neither establishes a generally superior RL algorithm. A paired design and full seed records reduce ambiguity about the size of the negative result [3].

### What would change the conclusion?

1. Freeze a new diagnostic prediction before collecting data. Vary the probability and timing of changes independently of mechanical switching. Test whether the timing reversal survives different motor banks and feedback blends.
2. Compare with a tuned belief-state filter, a delayed-observation planner and a learned recurrent policy at matched sensing and calibration costs. Estimate regret on actions changed by the continuation term.
3. Replicate on distinct task families with newly trained motors. The three plants share equations. No result in this installment transfers automatically to Walker, ORCA or a physical system.
4. Test risk on independent plant families. The present 30 seeds quantify conditional sampling variability, with hardware and seed blocks confounded. Model selection was documented locally before confirmation, without external preregistration.

### References

[1] [Act-Then-Measure: Reinforcement Learning for Partially Observable Environments with Active Measuring](https://arxiv.org/abs/2303.08271), 2023.

[2] [Risk-Sensitive and Robust Decision-Making: A CVaR Optimization Approach](https://papers.nips.cc/paper_files/paper/2015/file/64223ccf70bbb65a3a4aceac37e21016-Paper.pdf), NeurIPS 2015.

[3] [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf), NeurIPS 2021.
