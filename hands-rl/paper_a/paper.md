# When should a controller pay for a measurement?

## A paired test of prior compensation, abstention and sensing across five continuous-control tasks

> Aitachi-Hand   /   Standalone paper A   /   Computational study   /   December 2026

## Abstract

A controller can spend less by measuring selectively and still lose to a policy that always measures. We study this distinction with additive actuator disturbances and a frozen feedback policy. For each unseen task we estimate conditional intervention values on four other tasks, excluding all evaluation actors. At deployment a noisy pilot selects a fixed correction, no correction or one purchased reading. We decompose the expected gain into the value of varying the decision across bins, loss from transferring the decision rule, and pilot and calibration costs.

On five custom tasks with ten full-budget PPO seeds, the rule bought 87.19% of readings. Net score improved by 1.41 percentage points over a uniform subset of the same size, yet fell 0.60 points below always buying. Our primary superiority hypothesis failed. Ten new training seeds reproduced the matched-budget gain (+1.70 points), concentrated in hopping and walking. The rule still trailed buying every time by 0.67 points. With a two-point tolerance, fixed compensation was not equivalent to precise cancellation. A separate three-finger stress test showed that an existing material rule improved cylinder rotation but erased all fixed-pose successes on a mild oval.

![Two paired comparisons](effects.png)

Figure 1. Each dot represents a paired training-seed macro difference. Diamonds show means and horizontal lines show 95% hierarchical bootstrap intervals. The two panels of seeds are analyzed separately. Scores deduct requested measurements and pilot fees.

## Claim boundary

The finding concerns allocation under a given request budget. The pilot observes a synthetic proxy and the decision is taken once before the rollout. We make no claim of an end-to-end active sensing algorithm, transfer to arbitrary environments or real robot performance.

---

# 1. A decision before a rollout

## Related work and scope

[Active Measure Reinforcement Learning](https://arxiv.org/abs/2005.12697) already optimizes return after observation costs. Krale, Simão and Jansen introduce measuring value in [Act-Then-Measure](https://arxiv.org/abs/2303.08271) with sequential control and measurement choices. Our one-shot experiment sacrifices sequential planning to compare allocations against the exact same-demand counterfactual, including noisy and missing measurements. [In-Hand Object Rotation via Rapid Motor Adaptation](https://arxiv.org/abs/2210.04887) demonstrates adaptation on real objects. Neither active measurement nor learning to compensate for disturbances is a novelty claim here. We study a narrower question. Can a table learned from paired interventions on other tasks tell a frozen continuous controller when to ignore an assumed correction, pay for a reading, or use the assumption?

## Decision model

At reset, a scalar pilot Z enters a fixed bin b. The router picks one option a in {P, R, M}. P applies a prior correction, R declines it, and M requests a vector reading. A fixed feedback policy then acts on current observations. Let Y(a) denote binary episode success under option a, including sensor failures. Define q_d(b,a) as its conditional mean in domain d, and u_d(b,a) = q_d(b,a) − c I(a=M). An adaptive policy pays a pilot fee h once. A constant option avoids h. The purchase advantage is

> G_d(b) = q_d(b,M) − max{q_d(b,P), q_d(b,R)} − c.

Pay if G is positive. Otherwise use the higher valued fallback. At ties prefer P, then R. Rejection does not disable the RL policy. This one-decision contextual policy learns from all three paired outcomes in simulation. It assumes access to calibration interventions that may be prohibitively costly or unsafe on hardware. It cannot update its choice within a rollout.

## A transfer certificate for paired contrasts

Let a* maximize target utility and â maximize estimated source utility, both within a bin. Let D(b) be the largest absolute source-to-target change in any pairwise utility difference, including source estimation error. For any bin, target regret is bounded by D(b). If the estimated gap from â to every rival exceeds D(b), the selected option remains optimal.

Proof. Subtract and add the estimated source contrast between a* and â to their target contrast. The source contrast is nonpositive by construction. The remainder is bounded by D(b). Applying the same inequality to every rival proves the gap statement. A common shift in all three success probabilities cancels. A looser bound is twice the maximum per-option prediction error.

> Limitation. D is unknown at deployment. Observed target gaps are retrospective diagnostics. A new task requires a defensible bound on shift before this can certify a choice.

---

# 2. When can adaptation pay?

## A necessary condition and a break-even rule

Let w_b denote deployment bin frequencies. The value of the best informed bin policy over the best constant option, before overhead, is J = sum_b w_b max_a u(b,a) − max_a sum_b w_b u(b,a). It is nonnegative because any constant option is feasible within every bin. Here bins include the target task index. If a common action is optimal in all populated bins, J is zero and even a perfect router loses the pilot fee.

Let L denote weighted target regret of the estimated router against this bin oracle. Let F be the incremental calibration cost in success units amortized across H deployments. Its net advantage over the best constant is exactly

> J − L − h − F/H. A sufficient condition for improvement is J > h + F/H + sum_b w_b D(b).

This identity separates a lack of decision diversity from poor estimation. A positive denominator J − L − h implies a break-even horizon H > F / (J − L − h). If the denominator is nonpositive, longer deployment cannot rescue the policy. These are elementary decision inequalities. We offer no distribution-free guarantee on unseen tasks.

## Estimation under paired sampling

For each target we withhold that task from fitting. Each other task supplies three separately trained PPO actors. Only two small-bias strata are used. Each bin averages paired outcomes from the same starts and disturbance draws, and includes early failures. Each target fit uses 768 contexts, or 2,304 branch rollouts for the three decisions. Training the underlying actors is a separate sunk cost. Calibration prices in amortization.csv are scenarios, not measured currency or time. The analysis charges the router all calibration rollouts against an uncalibrated fixed competitor.

The primary table pools the four source tasks by context. A secondary sensitivity analysis deletes one additional source at a time. An exploratory robust rule minimizes the maximum within-source regret over the four task-specific tables. This protects against arbitrary mixtures of those conditional tables only. If a target differs from their convex hull, this protection need not transfer.

## What matched demand identifies

Within a task and seed let M be the binary request decision, r its mean and B the measured success minus the success of the same fallback on the same episode. The paired advantage over a uniformly selected subset of the same size is exactly mean[(M − r)B], since query fees and pilot costs cancel. This is the empirical covariance with divisor n. For 0 < r < 1 it equals r(1 − r) times the difference between mean B on selected and skipped cases. At r = 0 or 1 it is zero. Thus an allocation gain requires both varying decisions and separation of their benefits. The identity was verified on every task-seed pair.

---

# 3. Test design and validity checks

## Actors, tasks and independent units

We use the [control suite at a4c9d3c](https://github.com/aitachi/Reinforcement-Learning-Policy/tree/a4c9d3c/control). The tasks are obstacle navigation, planar hopping, reach and lift, repeated grasp and placement, and biped walking. These are custom environments. Dense PPO uses the configured training budget rounded up to the next full 16,384-step rollout. SAC, TD3, TRPO and A2C each receive 16,384 steps in a secondary early-training screen. Comparing their rank to full PPO would confound method and training progress.

Seeds 3001–3003 supply calibration only. Test seeds 3101–3110 are shared across tasks and methods. Each actor sees 32 starts in each of four equally weighted strata. Positive or negative per-axis biases have magnitude uniform on [0.06,0.18] or [0.18,0.30]. The pilot equals mean bias plus Gaussian noise of SD 0.14. Its cut points are −0.10, 0 and 0.10. It is a simulated noisy clue about a hidden variable. No outcome or clean parameter enters the router.

## Intervention and timing

For the first 16 actions each option uses the same physical action limits. Delivered action equals policy action plus bias minus correction, clipped to [−1,1]. Corrections are capped at ±0.30. P uses +0.12, R uses zero and M uses the measured vector. The primary sensor adds Gaussian noise of SD 0.06 per axis. Secondary channels use exact cancellation, four steps of delay, 10% packet loss, a +0.06 offset or all four errors together. Missing readings imply zero compensation. The primary price is 0.01 per request and 0.002 per pilot in units of a success. A dropped request is billed.

We compare exact cancellation on actions 1–8 versus 9–16. Both have eight authorized slots. Termination can truncate exposure. An additional duplicate applies the same late sequence as if the exact vector were stored from reset. Equality tests the implementation of that sequence only. It does not identify the pure effect of knowing early. An exact full arm must reproduce the undisturbed reference. The two panels evaluate 50 full-budget PPO actors each. All 13 arms share starts, and future object spawns in repeated grasp are coupled by cycle.

## Reproduction controls

All actors are rescored on one CPU host. Equal inputs initially failed bitwise action checks in a single concatenated batch. We split policy inference into identical 128-row blocks, retaining exact assertions on first actions and duplicate success and duration. Accelerator and software allocation varied during training. This design compares decisions within a frozen actor and cannot isolate training hardware effects.

---

# 4. Allocation versus total demand

## The primary superiority test failed

Before scoring we committed the internal protocol e48d32e. It requires positive net gain against each constant option under an immediate noisy sensor. One-sided paired t tests form an intersection-union test. Its p value is the largest component p value, 0.820. A weaker comparator cannot overturn this result.

| First PPO panel | Net × 100 | Gate minus option | Bootstrap 95% |
|---|---|---|---|
| Always prior | 75.98 | +9.80 | [8.46, 11.06] |
| Always reject | 79.13 | +6.66 | [5.68, 7.68] |
| Always request | 86.39 | −0.60 | [−1.87, 0.60] |
| Random matched | 84.38 | +1.41 | [0.70, 2.13] |
| Router | 85.79 | Reference | — |

Raw success was 86.86% for the router and 87.39% for always requesting. Within each task and training seed the randomized comparator purchases a uniform subset of the same size. Its expected payoff is computed exactly by mixing measured and no-query outcomes at that subset fraction. Both routers use the same calibrated P/R fallback and pay identical fees. This comparator matches demand retrospectively. It is not an online scheduler with a hard cap.

The router chose measurement on 87.19% of contexts, rejection on 12.81% and prior on none. Navigation, grasp and grasp cycle always bought, hence contributed zero to the matched allocation gain. Hopper and Walker contributed task differences of +2.61 and +4.44 points. Their means remain below always measuring. The observed effect concerns two tasks with nontrivial choices.

## Independent replication after the initial result

We froze a follow-up in commit 90b8917 before training seeds 3201–3210. The single directional hypothesis was a gain over uniform allocation at matched demand. The frozen router purchased 87.55%, scored 86.13 versus 84.43 and gained 1.70 points [0.72, 2.50] by hierarchical bootstrap. The one-sided paired t test gave p=0.00247 and exact one-sided sign flipping gave p=0.00586. Again only Hopper and Walker contributed. Always buying scored 86.80. The router difference was −0.67 [−2.15, 0.49]. Calibration stayed fixed. At 192 contexts per fit, diagnostic local and pooled source rules scored 85.42 and 83.77. Both trail always buying even before calibration costs.

## Uncertainty and selection

Following the small-sample concerns of [Agarwal et al.](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html), inference uses ten paired training seeds per panel. The descriptive bootstrap draws seeds and then paired starts within each selected seed, task and disturbance stratum, 10,000 times. It conditions on calibration, task identities and mixture weights. We do not count control arms as independent training runs. The paired t test assumes approximately normal seed means. Sign flipping assumes symmetry. All nonprimary contrasts are diagnostic unless specified in the replication protocol.

---

# 5. Does the prior replace a precise reading?

## Equivalence requires a margin

Before scoring, we fixed a tolerance of ±2 percentage points of raw success, meaning two losses per hundred episodes would matter operationally in this study. This is not a hardware safety tolerance. Two one-sided paired t tests at 0.05 require the 90% interval to lie entirely inside the band. The analysis unit here is a paired training seed averaged equally across tasks and strata, with nine degrees of freedom.

![Prior equivalence and early versus late contrasts](timing.png)

Figure 2. First panel. Each interval is a pointwise 90% paired t interval over ten seeds. Shading marks the equivalence region. Per-task checks are exploratory.

The prior achieved 75.98% and exact cancellation 88.16%. The difference was −12.17 points [−13.60, −10.74]. TOST p exceeded 0.99. The entire interval lies below the prespecified lower limit. The manipulation tasks alone fall inside the band, both near saturation. Hopper and Walker lose 34.06 and 20.23 points. Subgroup success cannot justify a global substitution.

## Equal scheduled slots do not ensure equal exposure

Early exact correction achieved 85.20% versus 83.91% late. The difference was +1.30 points [0.03, 2.56]. Hopper gained 8.98 points, whereas Walker lost 2.42 and navigation lost 1.56. The early and late arms had 1,411 and 1,319 episodes ending before action 16 out of 6,400, respectively. Dropping short episodes would condition on outcomes of the intervention.

A second diagnostic retained the same correction channel in both windows, using the positive prior whenever the exact reading was absent. The early advantage was +4.05 points [1.79, 6.30] in the first panel and +2.09 [−0.12, 4.31] on repeat. With zero fallback the repeat estimate was +1.06 [−0.50, 2.63]. Timing effects depend on what is done while waiting. We found no stable, task-independent early advantage.

---

# 6. Why a cheaper policy can lose

![Cost sweep and regret](costs.png)

Figure 3. First panel, full PPO. Points show the five prespecified prices. Lines connect evaluations and do not imply continuous policy changes.

At price 0.01 the empirical oracle that knows the best option in each target task and bin gains only 0.462 points over the best overall constant. The fitted rule loses 0.865 points to that oracle and pays 0.200 points for the pilot. Thus 0.462 − 0.865 − 0.200 = −0.603 points. The oracle is selected on the evaluation data and overstates achievable headroom. No calibration horizon can pay back this observed deficit. A hypothetical charge of 0.001 per calibration rollout would cost another 0.023 points over 10,000 deployments.

At price 0.02 the rule uses all three actions, keeping the prior 7.34% of the time, rejecting it 41.05% and measuring 51.61%. Net return falls to 79.21% versus 85.39% for always measuring. At price 0.05 it never buys. First-panel empirical mean contrast error D is 14.93 points. No bin passes the conservative gap condition at the primary price. This diagnostic uses target labels and does not deliver a prospective guarantee.

## Sensitivity to probe quality and calibration

| Sensor | Buy % | Router net | Always buy | Random net |
|---|---|---|---|---|
| Exact | 72.09 | 85.59 | 87.16 | 82.67 |
| Noise | 87.19 | 85.79 | 86.39 | 84.38 |
| Delay | 74.00 | 84.45 | 85.91 | 83.47 |
| Loss | 66.81 | 81.26 | 86.17 | 82.26 |
| Drift | 71.81 | 83.80 | 83.77 | 82.49 |
| Combined | 61.13 | 81.58 | 83.03 | 80.85 |

Each channel has its own source table. With loss, targeting underperforms random purchase. Removing another source changes 19.59% of choices on average. The exploratory worst-source regret rule scores 85.92%, still below buying every time.

---

# 7. Transfer to other learning algorithms

## A frozen decision rule on new controllers

| Method | Training budget | Prior | Reject | Always buy | Router | Random |
|---|---|---|---|---|---|---|
| PPO | Full | 75.98 | 79.13 | 86.39 | 85.79 | 84.38 |
| SAC | 16,384 | 34.72 | 36.69 | 40.36 | 40.18 | 38.59 |
| TD3 | 16,384 | 12.42 | 12.48 | 11.72 | 11.65 | 11.65 |
| TRPO | 16,384 | 6.92 | 6.92 | 6.72 | 6.79 | 6.55 |
| A2C | 16,384 | 7.05 | 7.27 | 6.23 | 6.37 | 5.89 |

Net scores are multiplied by 100. Each row averages five tasks with ten training seeds each. Every row uses the same source PPO tables, pilots and demand rate. Identical choices follow mechanically from these inputs. The router cannot adapt to algorithm-specific uncertainty. Differences arise from the resulting controllers and task outcomes.

The gate beats matched random procurement on the SAC screen, but its net score stays below always measuring. For TD3 the two allocations tie. TRPO and A2C perform poorly under all interventions. The low training budget creates floors that limit interpretation. None of the five rows beats its best constant option at the primary price. Historical runs in the parent project include a wider algorithm set, a different intervention and a previously corrected SAC-TR error. We excluded these records from every test here.

## How much transfer actually occurred?

Against the exact matched-demand expectation, Hopper gained 2.61 points initially and 1.42 on replication. Walker gained 4.44 and 7.06. The remaining tasks always requested, forcing their allocation contrast to zero by construction. Walker accounts for most of the second-panel gain. The repeated five-task mean does not imply five positive transfers.

## Under reversal the gate mostly buys information

The prior scores 89.19% on small positive offsets but only 63.19% on small negative ones. On large negative offsets the gate measures 97.94% of episodes and declines correction in the rest. It gains 4.53 net points over matched random allocation in this stratum. It does not establish a reliable detector of wrong priors. At the primary price it never uses the prior, even on positive offsets.

At the same price, removing the rejection option increases first-panel net score from 85.79% to 86.16%. Removing measurement lowers it to 78.68%. Directly correcting by the clipped pilot scores 84.13%. Choosing solely by pilot sign scores 78.43%. The best single source-selected option for each held-out task averages 84.08%. Each comparison reuses the same actors and is descriptive.

---

# 8. A separate manipulation simulation

## Geometry can remove the value of a reading

We tested an existing pose-selection rule in MuJoCo 3.17.0 on a fixed-wrist ORCA hand. This experiment concerns a different intervention from the actuator benchmark. It evaluates the transfer of a material rule, not deployment of the four-bin controller. A 26 mm cap used an analytic cylinder, a 64-sided mesh with a 0.99 axis ratio, or a sharp hexagon. Shape and collision representation therefore vary together. Contact parameters combined sliding coefficients 1.08 and 1.20 with rolling lengths 2.35, 2.55, 2.75 and 3.05 mm.

We scaled the nominal 2.2 g mass and inertia by 0.8 or 1.2, crossed ten archived policies with three fresh starts and executed poses 14 and 0. The network received fixed material hints. The selector uses pose 14 below 2.6 mm and 0 otherwise. The table reuses paired trajectories and counts no extra trials. Strict success requires the original simulator endpoint including 360–370° rotation, completion of 4,060 steps, support and peak force below 6 N.

| Shape | Mass | Pose 14 | Pose 0 | Rule | Rule ≥6 N |
|---|---|---|---|---|---|
| Cylinder | 1.76 g | 59 | 25 | 84 | 42 |
| Cylinder | 2.64 g | 60 | 28 | 88 | 47 |
| Mild oval | 1.76 g | 0 | 21 | 0 | 24 |
| Mild oval | 2.64 g | 0 | 10 | 0 | 30 |
| Hexagon | 1.76 g | 0 | 0 | 0 | 0 |
| Hexagon | 2.64 g | 0 | 0 | 0 | 0 |

Each column uses 240 cases per row. Across both masses the rule succeeds in 172/480 cylinder cases. On the oval it loses all 31 successes available with pose 0. Every hexagon trial loses two-finger support at some point. Absence of overload on hexagons does not imply safe handling. Peak force reaches 21.15 N on the heavier cylinder. No hardware was driven.

## Correction to the initial batch

A cached mesh could be rescaled twice when one worker handled multiple blocks. We excluded the first batch and reran all 2,880 trajectories in fresh processes with pre- and post-scaling mass assertions. Two blocks changed. In particular, the fixed-pose oval count fell from 43 to 31. Only the corrected batch enters the report. The three starts are shared, precluding a claim of 2,880 independent replications.

---

# 9. Interpretation and reproducibility

## A narrower research claim

The measured advantage of targeting depends on the counterfactual. A controller can allocate a limited number of readings better than uniform sampling without improving on unrestricted measurement. Three of five tasks offered no variation in the primary decisions. Saturated tasks, training floors and identical bin choices limit claims about the portability of the pilot. A deployment cost measured in time, energy or safety would require eliciting its exchange rate with a successful episode.

The practical test is whether differences between interventions survive transport. Large task-specific offsets in absolute success may cancel in paired comparisons. This motivates using contrast errors instead of absolute value error. Our observed gap bound was too conservative to certify the primary table. An externally justified uncertainty set and genuinely unseen task families remain open requirements for a prospective transfer guarantee.

## What would challenge this interpretation?

Test with an independently observed pilot, multiple opportunities to query, changing bias within an episode, and a controller that learns the sensing strategy jointly with control. Compare against trained active observation policies under the same information structure and cost model. Use held-out task families, additional independent calibration panels, full training budgets for secondary algorithms, and independently measured actuator and sensor costs. No hardware tests were conducted. This evidence cannot establish a journal ranking.

## Reproduction record

The public package includes the training manifests, numeric actor weights, paired successes and durations, pilot draws, policy decisions by bin, costs, sensitivity checks, and corrected manipulation records. The training code comes from the pinned control repository. All primary and secondary decisions can be recomputed without retraining. The repository README distinguishes environments and replays from algebraic counterfactuals.

Training used CPU and CUDA across heterogeneous installations. An inaccessible worker shard was reproduced on another host using the identical job keys before inclusion. No duplicated policy key contributes to either panel. Seed assignments were shared across tasks and the software build can covary with a task. All control-suite evaluations used one CPU runtime. Exact cancellation is an algebraic check of this simulator and cannot be credited to learned disturbance estimation.

> Internal protocols: e48d32e for the primary analysis and 90b8917 for the independent follow-up. These commits document the order of decisions and do not constitute external preregistration.

## References and artifacts

[Active Measure RL](https://arxiv.org/abs/2005.12697) · [In-hand rotation](https://arxiv.org/abs/2210.04887) · [Few-run uncertainty](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html) · [Contact models](https://arxiv.org/abs/2304.06372) · [Data and scripts](https://github.com/aitachi/Aitachi-Hand/tree/main/hands-rl/paper_a)
