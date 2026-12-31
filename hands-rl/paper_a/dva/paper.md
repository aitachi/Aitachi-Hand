# When to sense and when to abstain in simulated control

**DVA-RL · A159 | Research manuscript · simulation only**

## Abstract

A controller can delay an observation to reduce staleness, at the expense of time left to act. We investigate whether forecasting expiry, emphasizing difficult decisions and rejecting unreliable policies jointly improve a tuned sensing policy. Four switches yield 16 policies on common counterfactual trajectories. Across 60 independent fitting blocks the full policy gains 0.10134 net points over a static schedule but only 0.00034 over guarded greedy. The simultaneous lower bound for the latter is −0.00093. No protected interaction excludes zero. A separate shock sweep identifies a reversal in preferred timing while both observations still have negative mean value relative to skipping.

We also evaluate a bounded critic reweighting rule in PPO, SAC and TD3 on three MuJoCo tasks. A promising Hopper result weakens in 12 new training pairs. Our evidence supports separating purchase, timing and policy acceptance when auditing active sensing. It does not establish a generally superior RL algorithm.

## Questions and scope

1. Can a change in dynamics reverse timing preferences without making a purchase worthwhile?
2. Can combined decision weights and forecasts improve an equally screened competitor?
3. Does critic weighting improve returns when tested independently of sensing?

The first question is exploratory. The second uses a locked comparison family. The third includes an explicitly selected replication. All conclusions concern simulated systems with specified observations and costs.

---

## 1 · Decisions under stale information

Let H denote the observable history including pending observations, their ages and residual budget. A motor policy maps the available information to control. At a sensing opportunity, m is zero or one. For finite horizon, a history-based recursion is

```
Q_t(H,m) = E[r_t + γ V_{t+1}(H′) | H,m] − c m
V_t(H)   = max_m Q_t(H,m)
Δ_t(H)   = Q_t(H,1) − Q_t(H,0).
```

With terminal utility and two opportunities, write Uᵢⱼ for outcomes before cost. Define conditional late advantage Lᵢ = E[Uᵢ₁ − Uᵢ₀ | H₂ⁱ] − c. For a fixed motor, optimal early advantage equals

```
E[U₁₀ − U₀₀ | H₁] − c
 + E[max(0,L₁) − max(0,L₀) | H₁].
```

This follows by comparing the optimal second decision in each branch to skipping there. The conditional expectations integrate different second-stage histories. For terminated branches the extra option has value zero. Estimating continuation by an opposite-fold rule and shrinking it is an approximation.

**Timing and purchase.** Let a and b be expected early-only and late-only gains over skipping, after equal cost. The best single purchase gains (a+b+|b−a|)/2. Hence b−a can change sign while this maximum stays negative. The second difference U₁₁−U₁₀−U₀₁+U₀₀ measures substitution between purchases. Its sign alone cannot determine the best schedule. We report all three quantities.

---

## 2 · Candidate construction

A free warning is available throughout the comparison. Four binary switches in order I, B, R, S modify a fitted policy. Each candidate uses the same price and utility grid. Utility for fitting is W = Y + w success − τ max(0,0.35−Y). Evaluation always uses the actual charge.

- **I.** Predict jump probability h and validity s. Add forecast features and a correction 0.05[1−h(1−s)]C to the early target. C contrasts realized late gains from opposite-fold decisions. This switch bundles features and continuation shrinkage. The warning also enters the forecast basis, so basis duplication can change ridge shrinkage.
- **B.** Emphasize uncertain decisions with exp(−|m|/0.0015) for out-of-fold margin m.
- **R.** Emphasize sign errors in that fit with capped magnitude 0.15 min(|target|/0.01,0.5). Combine enabled weights multiplicatively and normalize before ridge fitting with penalty 10.
- **S.** On separate calibration data accept only if net advantage over tuned static exceeds 1.645 paired standard errors and success and tail satisfy their margins. Otherwise deploy static for that delay.

**Why weighting may fail.** At a history x with positive mean weight, minimizing conditional weighted squared error targets E[L|x] + Cov(weight,L|x)/E[weight|x]. This follows by setting the derivative to zero. A target-dependent regret weight can move the decision boundary even with cross-fitting. A purely history-dependent positive weight leaves the population conditional mean unchanged in an unrestricted class. Neither property guarantees improvement for restricted ridge models.

---

## 3 · Experimental design

Twenty sequential development rounds used three new blocks each. Rounds 17–20 repeated the final configuration. We froze the protocol in lock.json before drawing 60 further blocks. Each contains 49,152 training contexts, 24,576 tuning contexts, 24,576 calibration contexts and 73,728 test contexts. The 4,423,680 paired test contexts share frozen motors. Statistical units are fitting blocks.

Plants 0–3 provide training, 4–5 tuning and independent calibration samples, and 6–8 testing. These are familiar plant families with fresh draws. The test shift includes mass and damping changes, noisier feedback and larger shocks. The simulated bias can jump at step 18 with probability 0.05 + 0.60 Z + 0.25 M for warning Z and a mechanical change indicator M. Measurements at steps 16 and 20 face delays 0, 4, 8 or 12. The first reading is labelled valid if its absolute discrepancy from the later bias is under 0.08. Future labels are withheld at action selection.

Terminal energy is x² + 0.18v². Y = exp(−energy/0.06), success requires energy below 0.04. Net is 100(Y−0.01N) for N purchases. Tail is mean loss 100(1−Y) over the worst rounded-up tenth within each evaluation stratum.

Two bases, two downside settings, three success weights and four prices yield 48 learned settings per arm, plus static options. Selection screens success and tail relative to early-only, allowing 0.5 percentage points and 0.5 loss points. Calibration compares against tuned static. This screening rule has no distribution-free safety guarantee. Synthetic counterfactual training exposes all four outcomes. A single logged trajectory would require additional identification assumptions.

---

## 4 · Matched controls narrow the gain

The full policy scored 83.40869 net points, 88.6825% success, 16.134 purchases per 100 and 76.4316 tail loss. Differences below subtract each comparator from the full policy. Bounds use paired t statistics across 60 blocks, one-sided α = 0.05/12.

| Comparator | Net difference | Lower bound | Wins / 60 |
|---|---:|---:|---:|
| Tuned static | +0.101339 | +0.098487 | 60 |
| Greedy 0000 | +0.004752 | +0.002446 | 46 |
| Guarded greedy 0001 | +0.000341 | −0.000931 | 30 |
| Guarded expiry 1001 | +0.000829 | −0.000166 | 43 |

All eight success and tail inequalities passed. Two of four net superiority inequalities failed. This is insufficient for superiority and does not establish equivalence. The full policy also bought 0.05565 more readings per 100 than guarded greedy. The highest sample mean came from 0011, selected retrospectively.

## What the guard can hide

For candidate j with acceptance Aⱼ and static utility U₀ the deployed utility is U₀ + Aⱼ(Uⱼ−U₀). With common acceptance, the contrast becomes A(U₁−U₂). With different acceptance an additional term (A₁−A₂)(U₂−U₀) enters. Consequently a difference in deployed utility can arise entirely from rejection. Full acceptance was universal at delays 0 and 4 and zero at 8 and 12. We retain pre-guard cells to separate these mechanisms. Calibration observations and simulation work are reported as sample costs and are not monetized in net utility.

---

## 5 · Factorial attribution

Let f(S) denote a block's net score for an enabled subset S. Define the finite difference d(S) as the alternating sum of f(T) over subsets T of S with signs (−1) raised to |S|−|T|. Expansion gives

```
f(all) − Σᵢ f({i}) + 3f(∅) = Σ_{|S|≥2} d(S).
```

Indeed each singleton contributes once to the expansion of f(all), and the constant cancels. The left side is our global excess over adding isolated gains. Cancellation between positive and negative interactions is possible.

![Simultaneous intervals for eight synergy contrasts](interaction.png)

The global contrast is +0.000555 [−0.002011, +0.003122]. The four-way difference is −0.000354 [−0.001235, +0.000528]. All six pairwise contrasts averaged over remaining factors also cross zero. Two-sided intervals protect eight contrasts with Bonferroni correction. This family is separate from the primary endpoint family.

The marginal guard effect (+0.00453) exceeds the exploratory regret effect (+0.00079). Comparing a full guarded method only to an unscreened baseline can overstate the contribution of the learned components. We make no synergy claim.

---

## 6 · A shock sweep separates two thresholds

We varied shock scale across six values and delay across four, using 30 new blocks. This follow-up was motivated by the weak aggregate contribution of expiry. Shading shows pointwise uncertainty. High and low strata use the upper and lower quarters of the warning range.

![Late minus early at two delays](timing.png)

At zero delay the late-minus-early contrast rises from −0.542 at zero shock to −0.145 at 0.21 and +0.046 at 0.28. At 0.28, high warnings favor late by 0.339 while low warnings favor early by 0.270. Yet the average late purchase loses 0.264 relative to skipping and the two-purchase interaction is −0.232. Even in the high stratum late loses 0.048. At 0.35 the high stratum gains about 0.130 by buying late.

The sign change is bracketed on a grid. No exact threshold or transferable cut-off is identified. An informative warning is built into this generator. Section 10 tests independent warnings. Reversed signals and independent task generators remain open.

---

## 7 · Motor-level intervention and transport

We replaced the squared value loss in PPO and the two critic losses in SAC and TD3. For residual e, z = |e| / max(mean |e|, 10⁻⁶). Each squared residual receives detached weight proportional to 1 + 0.35 z exp(1−z), normalized to mean one. The unnormalized factor peaks at 1.35 for z = 1. It limits relative amplification but leaves the squared loss unbounded. Actor objectives retain their standard forms. This surrogate uses residuals, not observed sensing regret.

Walker2d, Hopper and Ant v5 each used three training seeds per algorithm. The new 27 runs collected 16,200,576 transitions. PPO used 600,064 per fit. SAC and TD3 used 600,000 with one gradient step per 16 transitions, a low update ratio. We paired them with archived unweighted motors and evaluated 16 sensing policies on each. These policies reuse motors. There were no 16 independent end-to-end retrainings per motor.

We trained on clean environments and evaluated bias reversals with orders at 0 and 16 under delays 0 and 8. No late fee applies after termination. Other tasks train and calibrate each held-task sensor using distinct cyclic motor seeds. Two panels of 64 contexts per motor change evaluation states, not training seeds.

For eight of nine new task–algorithm cells the full policy tied guarded greedy on both panels. Walker–SAC lost 0.066 and 0.394 points. Only 3/54 motor-delay choices accepted the full candidate on the first panel. Reanalysis of 20 previously evaluated Fetch motors gave 29.96% success under static fallback, with no adaptive gain. These tests cannot establish universal transport or parity with high-update baselines.

---

## 8 · Replicating the selected Hopper result

In the initial screen, clean Hopper–PPO mean return rose from 2,504 to 3,253. Walker–PPO fell from 2,962 to 2,798. We selected Hopper after inspecting nine task–algorithm cells. A second experiment trained both losses from scratch with seeds 38110–38121. Each pair ran on the same host with equal transition budgets. Outcomes average 64 clean evaluations per fit.

![Paired clean return changes](paired.png)

Plain and weighted means were 1,883.94 and 2,043.05. Eight of twelve pairs improved. The mean difference was +159.12 with a paired 95% t interval [−781.17, +1099.41]. Enumerating 4,096 sign patterns gave two-sided p = 0.715 under sign symmetry. Horizon completion averaged 22.66% and 34.51%. The latter is descriptive. We keep these 14,401,536 transitions separate from the pilot.

The effect remains imprecise and highly seed-sensitive. An independent benchmark should lock a meaningful return margin, estimate sample size from between-seed variation, and match optimization work as well as transitions. The current experiment cannot distinguish a useful gain from substantial harm.

---

## 9 · Interpretation and relation to prior work

[Act-Then-Measure](https://arxiv.org/abs/2303.08271) studies costly observations. [Age versus value](https://arxiv.org/abs/2403.11926) motivates separating freshness from decision utility. Our comparison explicitly decomposes a timing contrast, a skip option and substitution within a controlled simulator.

[Classification-based policy iteration](https://ewrl.wordpress.com/wp-content/uploads/2011/12/capi-ewrl2012.pdf) and [action-gap analysis](https://papers.nips.cc/paper_files/paper/2011/file/013d407166ec4fa56eb1e1f8cbe183b9-Paper.pdf) provide context for decision-sensitive learning. Our boundary emphasis and target-dependent weighting need separate analysis. [Baseline bootstrapping](https://proceedings.mlr.press/v97/laroche19a.html) addresses safe improvement. Our empirical rejection screen does not inherit its guarantees.

### Limits on interpretation

The historical sequence involved repeated exploration in related simulators. A locked local file describes the final split and tests but is not an externally registered protocol. Independent blocks establish within-generator precision only. Stronger evidence would require a new generator, matched high-update motor baselines, a prospective replication of both timing and purchase reversals and a test of guard power under known improvements.

### Reproducibility

The A159 directory contains the frozen configuration, development ledger, per-block outcomes, training traces, saved policy parameters and normalization statistics, analysis scripts and the historical file inventory. The historical datasets overlap and are not pooled. Our main result is a limit on attribution under matched controls, with evidence for a conditional timing reversal. General algorithmic superiority remains unresolved.

---

## 10 · Does the warning carry the purchase gain?

We locked six directional predictions before a follow-up with 80 fresh evaluation blocks. Each block reused nine motor and plant combinations with 1,024 draws each. Three shock scales shared initial conditions. At zero delay we replaced the visible warning with an independent uniform draw while preserving latent jumps, potential outcomes and the one-point fee. The intervention changes group membership. It cannot change unconditional contrasts on the same trajectories.

| Contrast in net points | Mean | Simultaneous interval |
|---|---:|---:|
| Late minus early at 0.21 | −0.162 | [−0.176, −0.147] |
| Late minus early at 0.28 | +0.028 | [+0.013, +0.044] |
| Late minus skip at 0.28 | −0.271 | [−0.277, −0.265] |
| High warning purchase at 0.35 | +0.114 | [+0.102, +0.127] |
| Independent high purchase at 0.35 | −0.156 | [−0.167, −0.144] |
| Change in timing gap at 0.28 | +0.624 | [+0.562, +0.687] |

Two-sided block t intervals use Bonferroni family error 0.05. All six predictions passed. The timing gap compares late minus early above 0.75 versus below 0.25. Its change subtracts the independent gap from the original. The gap fell from 0.623 to −0.001. We did not test equivalence.

At 0.35, buying late only above 0.75 yielded +0.0286 per context with the original signal and −0.0389 with independent noise, relative to always skipping. These deployment means are descriptive. The timing reversal replicated on fresh draws, while selective purchase relied on predictive information. This is a frozen-rule diagnostic within the original generator. No new motor was trained.

---

## 11 · The cost of rejecting a useful signal

The visible warning copies the latent uniform signal with probability r, otherwise it is independent uniform noise. Both sources exceed 0.75 with probability 0.25. Conditioning on a high warning therefore leaves the mixing probability unchanged. For late gain G relative to skipping, including the fee,

```
E[G | visible high] = r E[G | latent high] + (1−r) E[G].
```

This identity predicts a linear reliability response without learning. With zero delay and shock 0.35 we sampled 128 independent pairs of calibration and test blocks. Within each pair, five reliability levels shared trajectories. Each rule could buy only above 0.75. Fixed always followed high. Greedy required positive mean high-group gain on calibration data. Guard required that mean to exceed 1.645 standard errors. Linear regressed gain on all displayed warnings and required positive prediction at 0.875, the high-group mean warning. Rules never observed r.

| Reliability | Fixed | Greedy | Guard | Linear |
|---:|---:|---:|---:|---:|
| 0 | −0.03829 | −0.00507 | 0 | −0.00237 |
| 0.25 | −0.02141 | −0.00530 | −0.00011 | −0.00430 |
| 0.50 | −0.00428 | −0.00178 | +0.00005 | −0.00225 |
| 0.75 | +0.01265 | +0.00810 | +0.00140 | +0.00744 |
| 1 | +0.02967 | +0.02287 | +0.00572 | +0.02439 |

Entries average test gain per context over skipping. Each calibrated rule used 1,152 paired simulator outcomes before 9,216 test contexts. Averaging reliability levels equally, linear beat fixed by 0.00891 and guard by 0.00317. Against greedy the difference was 0.00081 [−0.00013, 0.00176] with two-sided Bonferroni intervals across three comparisons. Joint superiority failed. At full reliability guard accepted only 24 of 128 blocks. Calibration and deployment shared reliability. The experiment does not establish robustness to drift or motor improvement.

---

## 12 · Transporting a calibration decision

We crossed five source and five deployment reliabilities on 128 new blocks using Section 11 budgets. The old rule used source calibration only. Its matched counterpart used the same number of paired outcomes under deployment reliability, without access to deployment labels. This is a diagnostic with contemporary calibration available, not an online drift detector.

**Matched minus old linear net points.** Rows give calibration reliability, columns deployment reliability. Positive entries favor replacement. The diagonal is zero by construction.

| Source ↓ | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | −.00327 | −.00106 | .00789 | .02336 |
| 0.25 | .00603 | 0 | −.00049 | .00570 | .01861 |
| 0.5 | .01229 | .00327 | 0 | .00318 | .01312 |
| 0.75 | .02158 | .00849 | .00117 | 0 | .00572 |
| 1 | .02938 | .01321 | .00234 | −.00233 | 0 |

For a block let Aᵢ be the decision to enable high-warning purchases at calibration level i, and Gⱼ the test gain of following high at level j. The recovery is (Aⱼ−Aᵢ)Gⱼ. Summing over all ordered unequal pairs and dividing by K(K−1) yields the sample covariance of A and G across K levels. This identity explains why average recovery can be positive even when replacement hurts in some cells.

Average recovery was +0.00954 [0.00781, 0.01127] for declines and +0.00728 [0.00565, 0.00891] for increases. Matched linear beat skipping by 0.00511 [0.00370, 0.00651] but its difference from matched greedy was 0.00077 [−0.00026, 0.00180]. Intervals protect four paired tests at family error 0.05. Thus calibration transport loss replicated in both directions. Superiority over both controls failed. Calibration labels were free in this simulation.

---

## 13 · Paying for calibration with one outcome per trial

A simulator can score buying and skipping for the same case. A deployed learner usually sees one outcome. We used 160 fresh blocks at shock 0.35 and zero delay. Each block averaged the 20 unequal source–target reliability pairs. The old linear gate used 1,152 historical paired draws. Refresh randomized half the high warnings (rounded down) among 1,152 current pilot contexts to buy late. The remaining 9,216 contexts used the selected gate. Every purchase cost one point. Scores include pilot outcomes. The historical log was a common sunk resource.

Greedy opened when the difference of observed arm means exceeded one point. Guard additionally required a margin of 1.645 standard errors. A privileged diagnostic instead used both potential outcomes on the same high-warning cases. All three shared pilot actions and charges.

| Greedy minus reference | Difference | Simultaneous interval |
|---|---:|---:|
| Old linear gate | +0.00117 | [−0.00037, +0.00270] |
| Always skip | −0.00289 | [−0.00461, −0.00118] |
| Guard | −0.00223 | [−0.00379, −0.00067] |
| Privileged greedy | −0.00609 | [−0.00782, −0.00436] |

Two-sided paired block intervals protect four contrasts at family error 0.05. Practical recovery failed. The pilot averaged 143.41 purchases and −5.53 total points relative to skipping. Deployment alone averaged −0.00266 per context. Removing pilot accounting alone cannot explain the loss.

Let D be test gain from always following high, and A and P the observed and privileged binary gates. The total difference per context equals (8/9)(A−P)D because pilot terms cancel. Thus the information penalty here measures changed decisions, holding charges fixed. It does not establish that every single-outcome estimator must lose. Results concern frozen motors, one pilot budget and one feedback design.

---

## 14 · Lower prediction error without demonstrated policy gain

We kept the paid pilot design of Section 13 and used 160 new blocks. Each block shared 1,152 pilot and 9,216 test cases across five target reliabilities. No historical data were used. We fitted a prognostic model to observed terminal scores, pooling both actions. Two folds by row parity predicted the opposite fold using 11 pre-action features and their squares. Each training fold supplied its own standardization and centered ridge fit with penalty 10.

Among high warnings, subtract the difference in predicted scores between pilot arms from the raw net estimate. The adjusted gate opens for a positive result. Paired potential outcomes define the pilot reference for error scoring only. The estimand is the average gain on the realized high pilot cases. It can differ from the deployment gain.

| Paired contrast | Mean | Simultaneous interval |
|---|---:|---:|
| Raw minus adjusted MSE | 4.64615 | [3.09486, 6.19743] |
| Adjusted minus raw net | +0.00048 | [−0.00090, 0.00185] |
| Adjusted minus guard net | −0.00073 | [−0.00249, 0.00103] |
| Adjusted minus skip net | −0.00146 | [−0.00332, 0.00040] |

Intervals protect four paired tests at family error 0.05. Mean squared error fell from 6.914 to 2.268, a 67.2% reduction. None of the three net superiority tests passed. With common pilot charges, only gate changes affect net differences. Of 800 block-level target decisions, 286 changed. Of these, 156 improved realized test gain and 130 reduced it. These counts share trajectories and are descriptive.

Within the grid, adjusted net trailed raw at the three lowest reliability levels and exceeded it at the other two. A more accurate pilot estimate need not correct the sign of a deployment decision. The data do not establish equivalence, unbiased adjustment under fixed treatment counts, or generality beyond these frozen motors.
