# Can decision-aware critic selection outperform prediction-based tuning?

**Paper B · Research manuscript · simulation · A160–A167**

### Abstract

An estimated action contrast can become more accurate without improving decisions. We examine two responses. First, a projected critic loss suppresses predictable state-only residuals in PPO, SAC and TD3. A 36-fit pilot on Pendulum and Hopper finds mixed effects. Second, a fitted control procedure takes a prediction-selected critic as reference, scores alternative decisions using held-out randomized feedback and restricts replacement when prediction error deteriorates.

Across 96 new training replicates per task, average return on seven development environments differed from validation MSE by −0.000351. A task-tuned fixed critic beat our procedure by 0.004058. On two new environments, our procedure gained 0.000252 against MSE. All of this gain arose on the queue task. Harvest made identical decisions. The procedure did not establish superiority to hard replacement. Two of six protected contrasts support positive effects.

An equal-budget follow-up on eleven tasks isolates the contribution of one candidate. Neither task group shows a clear benefit from replacing that candidate. On tracking, validation improves returns without ever choosing our proposed rule.

In a separate SAC factorial experiment the actor penalty alone gained .10948. Reward correction added .00864. The interaction interval included zero and a simple sensing rule still led on mean return.

**Interpretation.** A prediction check prevented many unsupported changes but often reproduced the baseline. The sensitivity to the comparator and task mix is more reproducible than a general benefit of adaptive selection. We propose a testable estimator and publish failures alongside successes. The fitted procedure was not transplanted into the three neural optimizers.

### Motivation

The earlier A159 paid-pilot experiment reduced contrast MSE by 67.2% through cross-fitting. Net improvement over unadjusted greedy remained uncertain. That result concerns pilot estimation. This paper asks whether changing the critic or selecting its action component improves simulated control. It uses new simulations and makes no hardware claim.

---

## Projection in the deep critic

Let e be the vector of current prediction errors with bootstrapped targets treated as constants. Stack standardized minibatch states and an intercept into X. The pilot changes the squared loss to

```
P = X (XᵀX + 0.05 n I)⁻¹ Xᵀ
L = eᵀ (I − 0.65 P) e / n.
```

By the singular value decomposition all eigenvalues of P lie in [0,1). Hence 0.35 MSE ≤ L ≤ MSE. Holding X fixed, the gradient with respect to predictions is 2(I−0.65P)e/n. The implementation detaches Pe and differentiates a linear surrogate with the same value and first derivative. This does not preserve the Hessian. We tested the first derivative against the explicit matrix form.

A state-only error cancels in action contrasts at a fixed state. Reducing the influence of predictable residual components is therefore plausible. In a replay buffer actions correlate with states, so a state projection can suppress useful action differences as well. A PPO value baseline does not represent an action gap. Its intervention is a separate control for the specificity of the mechanism.

---

## A local decision criterion with one observed action

Let Y be a reward plus discounted common continuation, with two possible actions A ∈ {−1,+1} randomized uniformly. Define g(x) as half the difference between conditional target means. For b estimated outside a validation sample, Z = A(Y−b(X)) satisfies E[Z|X] = g(X). Expanding conditional expectations gives

```
E[h² − 2hZ | X] = (h−g)² − g²
E[−s sign(h) Z | X] = −s |g| + 2s |g| 1{wrong}.
```

Here s is a positive scale computed on training data. For a tie take sign(0)=−1 in deployment. The displayed identity assumes no ties or consistent tie breaking. A convex mixture with coefficient λ thus scores squared contrast error and cost-weighted decision mistakes on comparable scales. This argument holds for a fixed candidate before selection. It says nothing about post-selection unbiasedness.

For two candidates, only sign disagreements contribute to the second loss difference. With common state and innovation, a policy improvement can depend on a small subset of contexts. For any fixed g, expected one-step regret is bounded by twice the square root of expected squared gap error by Cauchy–Schwarz. A tighter upper bound need not improve the realized decision.

---

## What can carry across time?

Let V* denote an optimal finite-horizon value and let Ṽ be the common continuation used to train gap scores. If the next-stage sup norm error is at most ε, the gap error introduced by replacing V* with Ṽ is at most γε, since the gap is half a difference of two expectations.

For the policy induced by h, telescope optimal one-step losses along its own occupancy. Writing dᵗ for this occupancy and μᵗ for the sampling distribution, if the density ratio dᵗ/μᵗ exists and is bounded by Cᵗ then

```
J* − J(h) ≤ 2 Σₜ γᵗ [
  sqrt(Cᵗ E_{μᵗ}[(hₜ − g̃ₜ)²]) + γ εₜ₊₁ ].
```

Indeed, a wrong sign incurs twice the absolute optimal half-gap, which cannot exceed twice the absolute prediction error relative to the optimal half-gap on those cases. Apply the triangle inequality, then change measure in the squared term. Terminal continuation error is zero.

This is a conditional diagnostic bound. Our generative sampler covers the interior of a square. Clipping and closed-loop dynamics may create boundary mass or leave that square, violating coverage. We do not estimate the constants or claim a global guarantee. An estimator may improve on held-out one-step samples yet induce worse future states.

---

## Decision-aware replacement with a prediction check

Use the rich fixed critic at the next stage for a common Bellman target. On one half of the current data, fit three ridge models with identical 16 state features and 16 action interactions. Let h be the vector of half-gap estimates. The baseline j minimizes validation squared prediction error, and b is the state component of the reference-penalty fit. For each candidate k define a validation loss

```
Lₖ = (hₖ² − 2 hₖ Z)/2 − s sign(hₖ) Z/2
Dₖ = Lₖ − Lⱼ
Rₖ = mean(Dₖ) + 0.5 SE(Dₖ).
```

Take the lowest R, retaining j unless its challenger k has R below −10⁻¹⁰. Define B = max(0, −min R). Define the step by

```
β = B / [B + 0.1 mean((hₖ − hⱼ)²) + 10⁻¹⁰].
```

If the paired validation MSE increase of k exceeds twice its estimated standard error, set β to zero. Refit on all samples. Deploy the sign of (1−β)hⱼ + βhₖ. The hard control takes a full step whenever allowed. The unprotected ablation omits the prediction check. A fixed blend averages the MSE winner with the unpenalized mixed-loss winner.

The design couples the movement size to a paired decision score. This is a research proposal. Both selection and screening reuse validation cases. The standard errors are tuning heuristics, not confidence guarantees. Refitting can change the sign pattern used to select the move. The main comparison therefore measures test rollouts, independently of training and validation scores.

---

## Experiment 1 · State projection in deep control

SB3 2.9.2 ran Pendulum-v1 and Hopper-v5 with two 128-unit hidden layers and observation normalization. Each of the six cells used three fresh matched training seeds. PPO collected 600,064 steps per fit in 16 environments with 128-step rollouts and six epochs. SAC and TD3 collected 600,000 steps per fit and updated once per 16 transitions after warm-up. Total collection was 21,600,768 steps. Each fit used 32 evaluation episodes.

![Deep pilot](motors.png)

The projected loss was applied to the PPO value baseline or both off-policy critics. Actor losses retained their standard definitions. Pendulum mean changes were −3.85, −0.61 and −1.36 for PPO, SAC and TD3. Hopper changes were −180.44, +434.00 and +163.66. All six descriptive 95% paired t intervals include zero. For Hopper–SAC one pair gained 1,449 while another lost 259.

Small samples, a low update-to-data ratio and distinct task hosts constrain this pilot. We retain the raw traces and policy weights. Neither a positive Hopper mean nor a larger number of fitted-control seeds resolves the uncertainty in a neural algorithm.

---

## Experiment 2 · Fitted control and frozen comparisons

We use finite-horizon fitted Q iteration with twelve stages, discount 0.97 and binary actions. State components are independent error-function transforms of standard Gaussian draws during training. A generative simulator returns one realized outcome for each randomized query. Evaluation starts from the same sampling law and then follows closed-loop dynamics. All policies share noise streams. Different stage samples are independent.

For each stage, ridge regression uses the state basis in world.py and its interactions with the action sign. The continuation always uses all training data at penalty 0.002. Candidates vary the current half-gap fit. Final penalties are 0.02, 0.00002 and 0.002. A selector fits on half the data, scores on the rest, then refits. The fixed critic uses the full data.

Development included braking, inventory, paid sensing, swing control, heating, switching and a short binary-torque pendulum. The pendulum step matched Gymnasium on 300 sampled inputs, but horizon, initial states and action set differ from the neural benchmark. Two new equations model replenishing biomass and service queues. Each is trained from scratch. This tests transfer of a rule, not zero-shot transfer of learned policies.

R20 uses 8,192 transitions per stage and 1,024 test rollouts per task-seed. There are 96 seeds per task. Multiple readouts on the same transitions, including redundant fixed references, are not independent fits. The primary comparisons use two-sided paired t intervals with family error 0.05 across six contrasts. Our lock file was local. Task means have different scales and equal weights. Individual task contrasts are descriptive.

---

## Results · Fixed tuning is a demanding baseline

![Protected contrasts](primary.png)

| Task set | Comparator | Change | Simultaneous interval |
|---|---|---:|---:|
| Development | Validation MSE | −.000351 | [−.000997, +.000296] |
| Development | Fixed | −.004058 | [−.004727, −.003390] |
| Development | Hard | +.000045 | [−.000069, +.000159] |
| New | Validation MSE | +.000252 | [+.000140, +.000365] |
| New | Fixed | +.000728 | [+.000567, +.000889] |
| New | Hard | −.000021 | [−.000056, +.000013] |

Fixed means a different penalty for each familiar task chosen on R19. For the two new tasks we used the globally best R19 fixed setting. These have different tuning privileges. Fixed is not an oracle reselected from R20.

Across all nine tasks the proposed procedure beat the conventional 0.002 reference by 0.04275 on average but trailed validation MSE by 0.00022. Baseline choice changes the narrative. Positive findings on two pooled new tasks do not establish broadly reliable improvement.

---

## Attribution and failure analysis

![Changes and replacement frequencies](tasks.png)

The unprotected proposal lost 0.367 on the binary pendulum in R17 relative to MSE. All 48 training pairs lost. This task subsequently informed design. The prediction check reduced movement to about 1.04% of seed-stage combinations on that task in R20. Relative to MSE the final gap was still −0.00443. The contrasts involve different rounds and cannot alone establish causality. The matched ablation is available in r20_stats.csv under paired.

On harvest the procedure always kept the MSE coefficients. It trailed the standard 0.002 penalty by 0.02375. On queue it gained 0.000505 over MSE but trailed standard 0.002 by 0.001541. The positive protected contrast on the new pair therefore depends on which frozen comparator was specified.

The strongest rival on a development task can be a static penalty adapted to its geometry. On heating our method gained 0.00145 over validation MSE but lost 0.01872 to a task-tuned fixed penalty. These reversals motivate reporting reference selection and decision movement jointly.

---

## Positioning, limitations and next tests

[Action-gap operators](https://arxiv.org/abs/1512.04860) address imperfect value approximation. [Action-centered contextual bandits](https://pmc.ncbi.nlm.nih.gov/articles/PMC5719505/) and [semiparametric bandits](https://arxiv.org/abs/1803.04204) motivate removing nuisance baselines. [Smart Predict, then Optimize](https://arxiv.org/abs/1710.08005) separates prediction error and decision cost. The component ideas have precedents. We do not claim priority for residualization, shrinkage, or the regret identity.

The proposal to test further is a specific combination of paired directional scoring, a step based on improvement relative to movement and a prediction check. The hard-step comparison has not isolated a gain from shrinkage. A natural next study would randomize the regularization grid on independent task families and separate the candidate selection sample from the check. The decision rule also needs testing inside a continuous-action actor update, where a uniform binary action contrast cannot be assumed.

We follow the emphasis on uncertainty in [Agarwal et al.](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html). The reported intervals condition on the chosen simulators. There are only two new task equations, and no inference over a task population. We did not run a full sweep of high-update neural algorithms. We report no hardware result or journal ranking.

**Reproducibility.** The decision directory includes per-seed returns and traces, solver snapshots, the local lock, development reviews, the six primary contrasts, and scripts for verification. Papers A and C reuse the A160 results for mechanism and audit analyses. They are companion studies without independent replication credit.

---

## Follow-up · separating evaluation access from algorithm choice

The R20 analysis used two styles of fixed tuning. A161 instead gives two selectors equal access to closed-loop calibration trajectories. [Kurenkov and Kolesnikov](https://proceedings.mlr.press/v162/kurenkov22a.html) motivate making policy-selection budgets explicit. [Xie and Jiang](https://proceedings.mlr.press/v139/xie21d.html) discuss model selection with batch value functions. Our test uses a simulator with fresh rollouts and does not implement their offline algorithms.

**Design.** Both selectors fit 6,144 randomized transitions per stage for 12 stages. Their menus contain the same three fixed ridge policies. Slot four is either validation MSE or the A160 veto rule. Each candidate receives 512 validation paths of length 12. Select the largest mean validation return with fixed candidates winning ties. A separate, equally costly reference fits 8,192 transitions per stage without policy validation. Training plus selection costs 98,304 transitions per arm. Computational effort and access type still differ. Validation paths within a menu are coupled by common innovations.

**Evaluation.** Freeze choices before evaluating 2,048 new paths per seed. We used 128 independent replicate indices for each of eleven tasks. The nine earlier tasks are familiar. The two new equations model reference tracking and energy storage. In tracking, the action shifts error while a stochastic target velocity perturbs it. In storage, two bids trade stored energy against exogenous price fluctuations. Both share the binary-action interface and feature family. Their novelty does not make them independent physical engines.

We prespecified three contrasts within each task set. Menu changes one slot. Budget replaces full MSE with the veto menu and also changes validation access. Direct compares full veto against full MSE. Costs exclude the common final evaluation. The new family does not supersede R20.

---

## Follow-up results · attribution under held-out rollouts

![Task-specific sensitivity](menus.png)

| Task set | Contrast | Net change | Simultaneous interval |
|---|---|---:|---:|
| Familiar | Menu | −.000017 | [−.000172, +.000137] |
| Familiar | Budget | +.005529 | [−.002067, +.013125] |
| Familiar | Direct | −.000285 | [−.000685, +.000116] |
| New | Menu | −.000003 | [−.000023, +.000017] |
| New | Budget | +.001444 | [+.001188, +.001700] |
| New | Direct | +.000251 | [+.000186, +.000317] |

Two-sided paired t intervals protect six contrasts at family error .05. No family of contrasts passed in both task sets. In tracking, the budget contrast gained .003386 and the direct contrast gained .000549. In storage both were negative (−.000498 and −.000047). The new-task mean reverses when tracking is removed. The two menus had identical aggregate test return in 100 of 128 new-task pairs.

The veto slot was never selected on tracking, yet the budget comparison improved there. Allocating part of the simulator budget to validation can explain gains even when the proposed selector is unused. This is the clearest counterexample to attributing every gain to the decision score. A claim of a transferable selector would require repeated gains over the matched menu, independent codebases and a broader task sample.

### Proposed independent test (not yet run)

On Walker2d, Hopper and Ant, run a factorial comparison of critic loss and validation allocation within each of PPO, SAC and TD3. Match interaction budgets including tuning and hold out one task family for transfer. Start with 30 paired training seeds per cell, then determine confirmatory sample size using independent pilot variance. Log action changes, selection frequencies, wall time and return curves. Estimate the interaction before attributing gains to the loss.

---

## A166 · Does the SAC actor need reward correction?

The previous sensing experiment combined two interventions. To distinguish them, we reran the same four-stage simulator on fresh training draws. The action buys a fraction u of a noisy reading for a fixed disturbance controller. The observation includes the system state, volatility proxy, warning, price and previous effort. We evaluate net return after fees.

### Mechanism

Fit q(u) = A + Bu + Cu² from logged transitions using ridge regression on state and action features. Let E denote a running mean absolute error. The reward intervention adds .4 clip(loss − q(u), −4, 4)/(1 + 3E) to the training reward using previous coefficients. The actor intervention adds a local regret penalty to the SAC actor loss at the deterministic mean action, using the latest coefficients.

```
b = clip(−B / (2C), 0, 1)  for C > .01
penalty = .5 clip(q(u) − q(b), 0, 1) / (1 + E)
```

Outside the curvature gate the penalty is zero. With an interior minimum the unclipped gap is C(u−b)². At a boundary it also contains (B+2Cb)(u−b). This penalty favors consequential changes in effort. A local quadratic need not capture the delayed value of sensing.

### Matched factorial experiment

Cross both switches at a fixed learning rate .002. Each arm fits the local model to its own experience. The switches govern its use. Ten matched initializations share external noise, initial parameters and replay indices within each block. Each fit gets 602,112 steps and 588 actor updates. Both critics use a shared target with entropy coefficient .04. We use all final actors without validation selection. The earlier two-rate comparison remains separate.

The CPU run used two threads because four GPUs were occupied. This is one vectorized run with distinct draws from generator seed 3166911. All seven regimes are reused. No original policies, trajectories or test outcomes enter the estimates.

---

## The actor term improves SAC on its own

Each actor was evaluated on 4,000 fresh paths per regime. First average seven regime scores within a training draw. Then compute differences between cells. Four two-sided paired t intervals use a Bonferroni family error of .05. The ten training blocks, rather than individual episodes, are the units of analysis.

| Contrast | Return difference | Adjusted interval | Positive pairs |
|---|---:|---:|---:|
| Actor only vs base | +.10948 | [.06385, .15511] | 10/10 |
| Reward only vs base | +.01386 | [.00422, .02350] | 9/10 |
| Both vs actor only | +.00864 | [.00269, .01459] | 9/10 |
| Interaction | −.00522 | [−.01222, .00177] | 3/10 |

The interaction subtracts the reward effect without the actor intervention from the reward effect with it. The combined intervention improved over actor-only training, yet the interval for superadditivity crossed zero. Neither equivalence nor antagonism is established. The actor-only contrast also increased mean lower-decile return by .34728 and reduced spending by .06126 descriptively.

### A failure against a simple policy

On the same paths, a post hoc policy used clip(k |v| w, 0, 1), choosing k from {.5, 1} on validation. Its return was −2.18099 versus −2.41681 for the combined policy. The neural policy reduced mean non-fee cost by .11693 but increased spending by .35275. Under degraded signals it lost .68796 in return, with higher costs in both components. The rule received a validation choice and the neural cells had fixed hyperparameters. This is a diagnostic, outside the four primary tests.

### Interpretation

The clearest improvement within SAC comes from penalizing costly actions. This separate experiment does not rescue the earlier fitted critic selector. All four cells used the same simulator and update density. The data cannot establish a result for another optimizer, a separate physical system or a wider hyperparameter search.

---

## A167 · Does the actor penalty help a signal prior?

A166 found a large fee gap against a rule that uses warning w and volatility proxy v. We now cross a signal-dependent offset with the actor penalty. This changes the factor under test. The reward correction used in A166 is disabled throughout. The four neural arms are plain SAC, penalty only, prior only and both.

### Action parameterization

Set p = clip(.5 |v| w, .03, .97). For offset indicator I and standard Gaussian noise e, let the purchased effort be

```
h = μθ(s) + I atanh(2p−1) + σθ(s)e
u = (1 + tanh h)/2
```

A zero mean residual with noise disabled reproduces the clipped prior. The learned residual may move effort anywhere inside the same interval. The entropy calculation uses the shifted squashed sample. The offset is fixed given the observation, so no new Jacobian factor is required. The A166 actor penalty uses the shifted deterministic action. No hidden dynamics coefficients enter the prior.

### Equal validation count

Use two learning rates per neural cell (.0007 and .002) and two coefficients per rule family (k = .5 or 1 in clip(k |v| w, 0, 1)). Choose the higher mean plus .1 times lower-decile mean on 4,000 nominal validation paths per candidate and draw. The historical choice of offset is a development advantage. Matching the number of validation candidates does not equalize compute.

Twenty fresh paired draws share external noise, initial weights and replay indices within each draw. Each of 160 actors gets 602,112 transitions. Seven previously examined regimes each get 4,000 fresh paths. The six contrasts were fixed locally before training. We average regimes within each draw except for the designated degraded-signal contrast, then use paired t intervals with Bonferroni family error .05. The same equations limit transfer claims.

---

## Positive interaction with a negative policy comparison

| Net contrast | Estimate | Adjusted interval |
|---|---:|---:|
| Penalty vs plain | .10692 | [.05564, .15820] |
| Both vs prior | .15925 | [.11844, .20005] |
| Both vs penalty | .03955 | [−.00188, .08097] |
| Both vs rule | −.24184 | [−.30388, −.17980] |
| Interaction | .05232 | [.01799, .08666] |
| Degraded signal, both vs rule | −.67178 | [−.81433, −.52923] |

The actor penalty benefited the prior condition more than plain SAC. This difference of effects is positive even though adding the prior to an already penalized actor has an uncertain benefit. At the lower fixed learning rate this latter contrast was −.18430, versus +.05136 at the higher rate. These fixed-rate checks are descriptive.

![Training expenditure by cell](priorfees.png)

At rate .002, exploratory fees in the combined arm rose from .209 in the initial batch to .528 in the last. This observation alone does not identify the cause. On test paths the combined arm spent .36239 more than the rule and saved only .12055 in non-fee loss. It lost on all 20 paired averages. In the degraded regime even non-fee loss increased by .29323. The next test should independently vary residual constraints and entropy strength.
