# Which part of an adaptive critic helps?

## Paired evidence on score-weighted baselines, sensing and risk in simulated control

A state baseline can reduce gradient variance, but an improvement over a weak critic does not establish that adapting its update helps. We test a trajectory-split interpolation between a plain ridge predictor and a richer score-weighted fit. We separately study how much a paid measurement contributes once transition feedback is available.

Across 24 paired seed blocks, the combined estimator improves terminal score by 0.219 points over pooled ridge and 0.581 over an Adam critic. Its advantage over always using the enriched predictor is −0.0035 points, with a nominal 95% interval of [−0.0072, 0.0002]. Discounting uncertain updates hurts this configuration. Under a dynamics shift, screening paid readings on a separate calibration set still lowers success. Our evidence supports a useful comparator and a failure analysis. It leaves a general adaptive improvement unresolved.

![Learning and contrasts](curves.png)

Figure 1. Left, mean training reward per step across plants, methods and replicates. Right, differences in terminal score with paired seed intervals. The first two comparisons constitute the primary family. The four remaining contrasts diagnose attribution.

The intended scope is simulated reinforcement learning. A separate neural transfer test and a native robot benchmark probe external validity. Evaluations of observation substitution in Gymnasium and failure timing in ORCA address different mechanisms. We give each its own denominator.

---

# 1   Why forecast the value of a baseline?

Let g = ∇ log π(a | s) for a differentiable policy with support independent of its parameters. Conditional on state, E[g] = 0 under the current policy. For a fixed scalar baseline b(s), the expected score estimator g(G−b) is unchanged. Minimizing the trace of its conditional covariance reduces to minimizing the second moment.

> L(b | s) = E[‖g‖² (G−b)² | s].
> b*(s) = E[‖g‖² G | s] / E[‖g‖² | s], when the denominator is positive.

This identity has a long history. It provides a diagnostic for the mismatch between minimizing prediction error and controlling gradient variance. It does not prove that the resulting optimizer improves return. Temporal covariance, advantage normalization, clipping and natural-gradient preconditioning all matter.

For the compact motors, the mean is tanh(θᵀz), where z contains position, velocity and signed quadratic terms. Actions are Gaussian with fixed standard deviation 0.23 and are clipped by the plant. The score is computed for the sampled pre-clip action. Its squared norm is proportional to

> l = [(a−μ)/0.23]² (1−μ²)² ‖z‖².

Normalize l by its actor-batch mean plus a numerical floor, then cap it at six. The selected fit weights mix 65% of this quantity with 35% uniform weight. The validation weights use 25% and 75%. Clipping and mixing deliberately change the target. A highly saturated controller can otherwise assign very small weight to most actions.

The identity above assumes a fixed baseline independent of the current action. Our final in-batch estimates do not satisfy that assumption exactly. We do not claim unbiased policy gradients, monotone policy improvement or a new variance identity.

---

# 2   A trajectory-level interpolation rule

Use two folds of complete trajectories. Fit b₀ with absolute motor features and an intercept by ordinary ridge regression. For b₁ augment these features with signed state, the position-velocity product, standardized time in [−1,1] and its products with absolute position and velocity. The pooled normal equations use twice the fold regularizer.

> β = (XᵀWX + λI)⁻¹ XᵀWG.

Predict each trajectory with the opposite fold. Write e = G−b₀ and d = b₁−b₀ for these predictions. For trajectory i, average the weighted cross-product over its time steps to obtain uᵢ. Let A denote the mean of w d² over both axes. For B trajectories consider the empirical objective

> F(α) = mean[w(e−αd)²] + 2κα sd(u)/√B + 10⁻⁷α²,   0 ≤ α ≤ L.
> α* = clip((mean(u)−κ sd(u)/√B)/(A+10⁻⁷), 0, L).

Expanding the square yields a strictly convex quadratic with the stated projected solution. Relative to zero, at the unconstrained positive optimum the penalized objective reduction is the squared positive numerator divided by the denominator. At the cap the reduction equals twice the numerator times L minus the denominator times L². Neither calculation bounds held-out policy loss. Fold overlap and data-dependent weighting preclude reading the dispersion subtraction as a confidence bound.

We then refit both predictors on all trajectories, subtract b₀ + α*(b₁−b₀) from returns and normalize advantages per actor. The original critic still receives its Adam updates for parity. The fitted coefficient optimizes a proxy on fold predictions, while deployment uses pooled predictions. This distinction motivates the fixed-coefficient control.

---

# 3   Prospective evaluation

Protocol 63c23fe preceded development fits. Each of 20 separate invocations generated a fresh random stream, fit paired candidate and ridge motors on four development plants with four rows per plant, recorded outcomes, and received a review before the next invocation. Every fit ran 48 updates with 96 trajectories per update. The minimum family mean terminal score gain determined the ranking, followed by overall mean gain. We froze round 16 at e3eee2a.

The winning predictor used fold ridge strength 0.35, maximum coefficient 1.2 and dispersion multiplier 0.5. Its weakest development-family gain was 0.0103 points. Repeating this configuration in round 20 produced a small negative TRPO change. The 20 rounds are development decisions, not confirmatory replicates.

The primary experiment trains 24 paired random seeds on three target plants with hard contact, asymmetric contact and payload change. They are related to earlier studies and have appeared before. Each seed includes PPO, A2C and TRPO trained separately on each target. This evaluates an update rule trained anew, rather than zero-shot motor transfer. Each fit uses 96 updates × 128 trajectories × 32 steps. The discount is 0.95. PPO uses a 0.2 clip and four passes. A2C updates once. TRPO uses a damped Fisher solve and backtracking under a KL limit of 0.01.

The same random starts and exploration noise are reused within each comparison. Seed blocks are batched by device, twelve per host. Evaluation uses 1,024 fresh starts per motor and deterministic actions. The primary score is 100 exp[−(x²+0.18v²)/0.06]. Success requires terminal energy below 0.04. The lower tail averages the bottom 52 starts. Returns, timing, curves and success are secondary.

We average equally across the nine motor-plant combinations within each seed. Paired t intervals are nominal. Two-sided sign flips use 100,000 Monte Carlo draws with a plus-one correction and Holm adjustment over Adam and ridge contrasts. Sign symmetry is an assumption. All other analyses are exploratory.

---

# 4   Strong controls change the interpretation

| Comparator | Difference | Paired 95% interval | Wins / 24 |
|---|---|---|---|
| Adam | +0.5808 | [0.2127, 0.9490] | 24 |
| Pooled ridge | +0.2194 | [0.0934, 0.3454] | 24 |
| Fixed enhanced fit | −0.0035 | [−0.0072, 0.0002] | 7 |
| Interaction only | +0.0008 | [−0.0109, 0.0125] | 17 |
| Uniform weights | +0.0738 | [0.0296, 0.1179] | 22 |
| No dispersion penalty | −0.0160 | [−0.0267, −0.0052] | 5 |

Both primary score contrasts have adjusted p approximately 0.00002. Gains over pooled ridge are 0.212 for PPO, 0.402 for A2C and 0.044 for TRPO. The corresponding family comparisons are descriptive. Lower-tail score improves by 0.745 points overall. Mean success is already 99.974% for ridge and reaches 99.984% with adaptation. The absolute increase is only 0.010 percentage points.

The learned coefficient averages 0.921. The observed difference versus always using the enriched predictor is small and inconclusive. No equivalence margin was specified. Removing the dispersion penalty improves mean score, undermining an argument that uncertainty discounting drives the positive result.

A follow-up exact replay matched the adaptive scores. A null feature and penalty change reproduced pooled ridge. With a fixed enriched coefficient, reducing regularization alone gained 0.094 points. Adding score weights at original regularization gained 0.093. Combining lower regularization and weights with original features gained 0.174. Richer features with lower regularization and uniform weights gained 0.144. These effects interact.

Average training reward per step was −0.09030 for ridge, −0.08976 for adaptive and −0.08973 for fixed. Amortized training seconds per nine-motor seed were 0.117, 0.178 and 0.128 respectively. These are batched measurements with setup and order effects, not latency benchmarks.

---

# 5   Information substitution under delay

Using the newly trained adaptive motors, we compare early sensing at step 16, delayed purchase at 20 and skipping. A free noisy pilot and initial calibration are shared. Four transitions supply velocity innovations and noisy contact forces. An empirical correction blends recent and older innovation means with weights 0.75 and 0.25. From step 20 onward the motor uses 85% of the resulting proxy and 15% of the currently delivered correction. The comparator buys early with identical blending.

Let Y be terminal score divided by 100, S success, N extra purchases and c = 0.01. Training uses F = Y + 0.2 S. For each seed we regress the paired difference between a late order and skipping on causal state features, their squares and known delay. A late order is selected only when predicted benefit exceeds c and arrival precedes termination. Regress the advantage of an early order over this continuation, including the continuation purchase cost, on the early features. This backward construction enforces at most one purchase. It omits potential gains from two readings.

The simulation generates eight paths per start to evaluate matched alternatives. Outcomes train the regressions but the deployed rules use prefix information. No future bias or terminal score is an input. The first-stage regression reuses the second-stage fitting data. Additional streams for calibration and testing remain separate. Per motor and setting, fit on 256 starts, calibrate on 512 and test on 1,024. Each of four delays (0, 4, 8 or 12) crosses two shock laws.

The empirical screen operates per seed, family and delay. It pools laws and plants and accepts only positive net utility change, nonnegative success change, positive order savings and upper 2% relative loss at most 0.15. Relative loss is max(Yearly−Ypolicy,0). Otherwise deploy early with feedback. This is an empirical guard, without a simultaneous coverage guarantee. The earlier fixed-library certificate does not apply to these new motors.

---

# 6   When filtering fails

| Regime | Policy | Utility points | Success pp | Saved | Tail ×100 |
|---|---|---|---|---|---|
| Standard | Adaptive | +0.801 | −0.0099 | 94.24% | 3.685 |
| Standard | Filtered | +0.470 | −0.0019 | 53.94% | 2.124 |
| Standard | Skip | +0.756 | −0.0623 | 100% | 4.588 |
| Standard | Strip feedback | −1.161 | −0.2297 | 94.24% | 22.212 |
| Shift | Adaptive | +0.649 | −0.0626 | 91.75% | 5.807 |
| Shift | Filtered | +0.387 | −0.0255 | 52.58% | 3.338 |
| Shift | Skip | +0.570 | −0.1629 | 100% | 6.854 |

Utility points equal 100 times the change in Y−cN. Tail values are averages of cell-specific tail losses, not a pooled CVaR. The strip intervention replays the same selected schedule while disabling blending. It diagnoses reliance on the feedback channel, not the performance of a refitted unblended controller.

Under the standard law, the nominal seed interval for filtered success change is [−0.0103, 0.0065] percentage points. Raising mass by 25%, reducing damping by 35% and increasing pilot noise from 0.18 to 0.26 moves it to [−0.0340, −0.0171]. A positive net utility does not imply a safe extension to new dynamics. The experiment does not isolate which of the three shifts caused the failure.

The net improvement over skipping in standard conditions is only 0.045 points before screening. Savings concern additional orders. The simulator still provides inexpensive contact and motion observations. Costs for the pilot, physical sensors, calibration trajectories and model computation are not included. Results depend on this availability and the assigned price.

---

# 7   Native robot benchmark

![Native benchmark](grid.png)

Figure 2. One seed, dense reward, five native simulated tasks. The first 19 rows cover 17 methods and two PPO clip sensitivities. Six shared-checkpoint branches follow the line. They are paired derivatives of PPO, not independent algorithms.

The pinned robot repository a4c9d3c includes the corrected SAC-TR actor KL. We exclude archived SAC-TR rows from inference. The 95 non-branch jobs consumed 55,593,350 transitions. SAC, SAC-TR and TD3 used one update per vector step instead of 16. A single seed cannot establish rankings.

---

# 8   Transfer to neural policies

The native PPO, A2C and TRPO implementations have neural value functions. We keep their critic targets and fit a residual to the advantages returned by their native GAE routine. Tanh observations, their squares, normalized rollout position and time interactions predict the residual. Opposite-fold predictions set an interpolation coefficient with penalty 0.5 and cap 1.2. An unweighted pooled fit supplies the correction for policy updates. The time coordinate measures position in the rollout, which can differ from time to episode termination. This is a partial transfer of the rule, without the compact Gaussian score weighting.

Twenty training seeds per method and native task were paired at 65,536 transitions per arm. That is 600 runs. Clean success differences ranged from zero to +2.11 percentage points. None of the fifteen nominal intervals excluded zero. Both grasp tasks had zero success under both arms for all three methods. Four updates cannot adequately evaluate late learning on these tasks.

The follow-up used full native interaction targets, three fresh seeds per method-task pair and two arms (90 runs). Seven cells improved, five tied and three declined. The equal-cell mean was +1.56 percentage points. Hopper TRPO gained 19.27 and Grasp A2C gained 15.10, but Walker lost 14.58 for PPO and 2.60 each for A2C and TRPO. Small samples and floor effects limit inference. This follow-up was motivated by the short-budget outcome.

## Additional simulation environments

Each of twelve Gymnasium environments used 20 seeds, eight generations of mirrored linear policy search and four direction pairs per generation. We capped episodes at 96 steps. Each learned policy was evaluated at three common starts per condition, with sensor delays zero and three, 10% drop probability and Gaussian observation noise of standard deviation 0.035 on bounded features.

The gate extrapolates the last two features and orders if the projected action change exceeds 0.045 or age reaches three steps. We compare against every-step acquisition, periodic acquisition, no subsequent orders and clean inputs. This heuristic differs from the finite-tree regressions. CartPole loses 31 reward units at delay three relative to requesting every step. Humanoid gains 5.93 in its own units. These are exploratory task-specific scores. Earlier termination can mechanically reduce purchases. A separate one-start stress panel varied friction, mass, damping and signed action bias in nine MuJoCo tasks, without retraining or rescaling inertia.

---

# 9   Post-panel risk audit

After examining the first panel, we froze the learned acquisition rules again and simulated independent starts. The additional audit tests the raw learned rule against early sensing with the same feedback. Each cell fixes one algorithm, delay and distribution. The target mixes the 24 trained seeds, three plants and two shock laws with equal weights. There are 4,096 independent starts per stratum and 589,824 starts per cell.

For independent bounded observations X in [0,1] with possibly different means, convexity of the exponential bounds each moment generating function by that of a Bernoulli with the same mean. Concavity of the log of this affine bound permits replacing the means with their average. Chernoff optimization gives a one-sided endpoint by inversion.

> n kl(x̄, p) = log(216/0.05), with binary relative entropy kl.

We bound rescue below, harm above and savings below. Positive and negative utility parts are bounded separately after normalization by 1.01 and 1. For loss D, each of four thresholds z in {0, 0.02, 0.05, 0.10} gives a CVaR upper bound z + (1−z) U(z) / 0.02, where U bounds the mean of max(D−z,0)/(1−z). Taking the minimum is valid under simultaneous coverage. Nine endpoints in each of 24 cells give a union bound of 0.05 conditional on fixed policies and independent simulator draws. Numerical inversion uses bisection.

Across 14,155,776 additional starts, 23 of 24 lower utility bounds were positive. All saving bounds were positive. Even the highest success lower bound was negative (−0.0169 percentage points). None of the 24 cells qualified. This is a different menu and grouping from the previous 21/40 experiment.

The audit is exploratory because its design followed earlier results. It does not cover arbitrary task mixtures, future fitting seeds or the entire adaptive research history. Failure to qualify does not establish harm.

---

# 10   Failure timing and research scope

A separate simulated ORCA test compared a geometric controller against a conditional second reading on a hexagonal cap. Three archived motor seeds, six material settings and two initial indices formed 36 paired cases. Both arms failed all cases. Mean rotation was 14.00 degrees and maximum rotation 36.13 degrees. Seven cases in each arm reached at least 6 N. At most two controller calls occurred before termination. The second reading became available on call seven. Both arms therefore executed the same behavior. This comparison diagnoses unreachable intervention timing. It offers no evidence on the benefit of a reading after a successful exchange.

## Limitations and replication

The main comparison has a near-ceiling success rate and small absolute gains. The score-weighted comparator, lowered regularization and feature changes all merit independent study. A future trial should fix a smallest useful gain over the enriched predictor, power the paired design for that contrast, tune alternative critics equally, and hold out genuinely new task families. Simulation is the target of this study. Physical deployment has not been tested.

[Greensmith et al., Variance Reduction Techniques](https://jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf) discuss optimal baselines. [A K-fold Method for Baseline Estimation](https://arxiv.org/abs/1701.00867) precedes the trajectory split. [Pardo et al., Time Limits in Reinforcement Learning](https://proceedings.mlr.press/v80/pardo18a.html) address time representation. [Act-Then-Measure](https://arxiv.org/abs/2303.08271) considers costly measurements. [Agarwal et al., Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf) motivates reporting uncertainty over tasks and runs.

The repository contains code, configurations, development reviews, raw scores, learning curves, sensor decisions in aggregate and a standalone Chinese research archive. The native benchmark code is pinned to [Reinforcement-Learning-Policy](https://github.com/aitachi/Reinforcement-Learning-Policy/tree/a4c9d3c/control).