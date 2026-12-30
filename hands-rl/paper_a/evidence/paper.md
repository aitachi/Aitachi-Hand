# Does a critic need to adapt?

## Separating influence weighting, regularization and selection in simulated policy gradients

An adaptive critic can outperform an existing baseline merely because the new fit has a better regularization scale. We test this explanation against a frozen enhanced fit and a fixed replica of the selected estimator. Thirty paired training seeds on compact control tasks yield +0.0454 terminal points against the historical fit, but −0.00052 against the matched fit. The latter comparison fails our superiority criterion.

In a separate full-budget neural replication, Walker PPO success rises from 81.25% with native advantages to 87.27% with adaptation. A fixed enhanced residual reaches 88.91%. The paired difference between the adaptive and fixed arms is −1.64 percentage points. The interval is too wide to claim either improvement or equivalence.

![Seed-level differences](pairs.png)

Figure 1. Each dot is a paired difference. Compact score uses a 100-point scale. Walker success is a percentage. Seeds have different roles in the two studies. The Walker architecture was fixed independently before compact policy development.

Our finding is a limit on attribution. Regularization scale and influence weights deserve strong fixed controls. Reduced gradient error alone cannot establish a policy improvement. All experiments are in simulation and the task families have prior exposure.

---

# 1   Score influence and unstable directions

For the likelihood score g and return G, subtracting a state-only baseline independent of the sampled action preserves the expected policy gradient. Minimizing the trace of its conditional covariance gives b*(s) = E[‖g‖² G | s] / E[‖g‖² | s] when the denominator is positive. This identity predates this study. For a Gaussian actor with fixed standard deviation and mean μ = tanh(θᵀz), squared influence is proportional to (a−μ)² (1−μ²)² ‖z‖².

For two trajectory folds, let X include absolute motor features, an intercept, signed position and velocity, their product, normalized time and time interactions. Clip influence after dividing by its batch mean and mix with a constant weight. Fit each fold with ridge strength λ₀ and evaluate both predictions on the same states. For weighted mean M and target y define

> D = M[w(b₁−b₂)²] / (M[wy²] + 10⁻⁷).
> λ = λ₀ [1 + κ min(D,1)].
> β = (Σ XᵀWX + 2λI)⁻¹ Σ XᵀWy.

D measures disagreement in predictions rather than raw coefficient scale. For fixed λ the fitted solution minimizes weighted squared error plus 2λ‖β‖². In an eigenvector of the weighted Gram matrix with eigenvalue s, the fitted-response shrinkage factor is s/(s+2λ). Its derivative is −2s/(s+2λ)². An unstable direction need not be useful to the actor. The formula gives no ordering of policy returns.

The pooled fit uses its own training targets. Score-dependent weights and within-batch advantage normalization prevent an exact unbiasedness claim. The supplementary cross-fitted comparator still shares influence normalization. We isolate complete trajectory folds in the separate gradient diagnostic.

---

# 2   Selection and independent seed streams

Internal plan e274bd6 specified two comparisons. Twenty separate development invocations on four plants each used four replicate rows per plant, new random draws and 48 updates with 96 trajectories. Each recorded a review before the next fit. Round 18 maximized mean terminal gain across PPO, A2C and TRPO. Its development advantage of 0.026 shrank to about 0.018 on an independent round 20 repeat. We froze the configuration at bf593dc before generating confirmation data.

The selected weight is 0.55, influence cap 10, λ₀ = 0.035 and κ = 25. The historical enhanced fit uses weight 0.65, cap 6 and λ₀ = 0.35 with no adaptation. The matched fit changes only κ to zero. Both use the full feature set. The tight comparator therefore controls changes in weight, clipping and floor simultaneously.

We averaged the three methods and three target dynamics equally within each of 30 independent seed streams. Motor fits used 96 updates, 128 trajectories per update and 32 actions per trajectory. Common initial states and exploration noise pair the arms. Evaluation uses 1,024 new starts per motor. The endpoint is 100 exp[−(x² + 0.18v²)/0.06]. The near-saturated success indicator is secondary.

| Adaptive minus | Mean | Median | Trimmed mean | Wins |
|---|---|---|---|---|
| Historical fixed | +0.04539 | +0.01516 | +0.02227 | 26/30 |
| Matched fixed | −0.00052 | −0.00023 | −0.00021 | 12/30 |
| Uniform weights | +0.05222 | +0.01744 | +0.03134 | 30/30 |
| Fixed floor 0.05, old weights | +0.00513 | +0.00264 | +0.00294 | 24/30 |

We used paired percentile bootstrap intervals over seeds, 30,000 draws, and 100,000 two-sided sign flips with a plus-one correction under sign symmetry. Holm adjustment for the first two contrasts gives approximately 2.0 × 10⁻⁵ and 0.131. The 25% trimmed mean drops floor(n/4) observations at either end.

---

# 3   Controls and the gradient ceiling

The historical and matched contrasts have nominal 95% intervals [0.02571, 0.06715] and [−0.00117, 0.00010] points. The second contrast does not support adaptive superiority. Small effect sizes also warrant a practical margin in future work. No margin was selected after inspection.

The factorial panel crosses reduced or enriched features, uniform or 65% score weighting, and fold penalties 0.05 or 0.35. Among these eight cells the enriched weighted low-penalty fit came closest to the selected policy. Lowering the penalty with historical weights closes about 89% of the mean gap to the historical comparator along this intervention path. This is not an additive attribution.

An exploratory standardized fit centered the target, left the intercept unpenalized and chose the pooled penalty by generalized cross-validation over five values. Its score trailed by 1.117 points. An opposite-fold predictor trailed by 0.079. The replay of the selected method matched recorded outcomes. These controls have differing tuning budgets.

## Independent gradient diagnostic

Supplement 1a2deae specified a 5% oracle threshold and at least half recovery by an implementable rule. At PPO updates 0, 47 and 95, we computed four-fold predictions on 128-trajectory batches. A separate 1,024-batch unbaselined estimate served as a noisy reference. We used 128 calibration batches for a scalar coefficient and 256 test batches for evaluation. The oracle optimizes one coefficient on those test gradients over [0,1.2]. This is an optimistic diagnostic.

The first plant yielded 7.48% mean oracle error reduction and 7.30% feasible reduction relative to coefficient one. The oracle hit the upper bound at all three snapshots. A follow-up on all nine known plants and 27 snapshots gave 4.63% oracle and 3.98% feasible reduction. Fixed 1.2 increased mean error by 3.70%. The broader result falls below the threshold. This diagnostic examines interpolation in gradient space, not a proof about dynamic ridge penalties.

---

# 4   Re-examining Walker

The previous three PPO seeds changed by −32.81, −73.44 and +62.50 percentage points. The original neural residual used neither the new influence weights nor the same selection protocol. We cannot attribute a change in sign across experiments to the new estimator alone.

The new native comparison uses the pinned a4c9d3c robot code. Observations are bounded by tanh and augmented with squares, rollout time, time interactions and an intercept. The last Gaussian mean layer supplies an influence proxy proportional to squared pre-squash standardized mean gradients times one plus squared hidden norm. We keep the original critic targets. We correct only the advantage used in the policy update.

With opposite-fold residual prediction d, native advantage A and 64 rollout columns, u averages wAd within each column. The adaptive correction coefficient clips (mean u − 0.5 sd(u)/8)/(mean wd² + 10⁻⁷) to [0,1]. The fold penalty is 0.35 [1 + 100 min(D,1)]. The fixed comparator uses the same weights and features, penalty 0.35 and coefficient one. Time here measures rollout position, not remaining episode length.

The initial three arms comprised 204 full-budget runs and 121,307,136 transitions. Walker PPO uses 20 independent training seeds. Four other PPO tasks plus Walker A2C and TRPO use eight each. Runs share seed and host within each primary block. We synchronize final evaluation randomness and omit intermediate evaluations, which changes the random stream relative to earlier work.

| Walker PPO | Mean success | Difference | Paired 95% interval |
|---|---|---|---|
| Native | 81.25% | Reference | — |
| Fixed | 88.91% | +7.66 pp | [−4.69, 21.41] |
| Adaptive | 87.27% | +6.02 pp | [−6.88, 18.91] |
| Adaptive vs fixed | — | −1.64 pp | [−16.41, 11.25] |

The adaptive versus fixed median is +0.78 points and trimmed mean +2.97. Only ten of twenty seeds improve. Neither primary lower endpoint exceeds zero.

---

# 5   Generalization and component controls

![Walker arms](walker.png)

Figure 2. Dots denote individual clean success rates and bars show means. Repeated values overlap. The three additional arms are exploratory. Their host assignment differs for some seeds.

The penalty-only arm achieved 89.22%. Gate-only and uniform-weight fixed fits both reached 93.75%. Their differences from fixed were +4.84 points with intervals [−5.70, 14.45] and [−0.86, 11.95]. The two higher means represent 12 and 7 positive pairs respectively. Combining the components did not preserve their individual mean improvements. The signs of these effects remain uncertain.

| Task and method | Adaptive minus fixed (pp) | Nominal 95% interval |
|---|---|---|
| Navigation PPO | +1.17 | [−0.98, 3.52] |
| Hopper PPO | −0.59 | [−1.37, 0.00] |
| Grasp PPO | 0.00 | [0.00, 0.00] |
| Grasp cycle PPO | +0.20 | [0.00, 0.59] |
| Walker A2C | −0.20 | [−0.59, 0.00] |
| Walker TRPO | +6.45 | [−8.20, 27.15] |

The five-task equal-weight PPO mean is −0.17 points. Dropping Walker gives +0.20. These are sensitivity summaries, not random-effects inference over a task population. Empirical bootstrap intervals can collapse at a ceiling. Identical observed outcomes do not establish equivalence.

Walker PPO return averages 85.54, 83.16 and 94.54 for native, fixed and adaptive. The success and return rankings differ. Replacing the declared success endpoint with return after inspection would overstate evidence for improvement.

---

# 6   Separate diagnostics on measurement and failure

The measurement appendix uses one previously trained nine-motor bank. It crosses four nominal force-derived noise ratios, three innovation noise levels, four mass multipliers, four delays, three prices and two feedback modes. Within each of 1,152 cells, half the starts select a static schedule and the remainder evaluate it. This isolates substitution by free signals. It does not fit a universal information-value predictor.

With blending and price 0.01, skipping was selected in 48 of 48 settings at a nominal noise ratio of one third and 38 of 48 at ratio four. These ratios refer to the injected force component only. Biased dynamics, saturation and velocity error can dominate apparent precision. A single observation can change an optimal purchase decision only if it changes attainable expected utility after arrival. If a scalar benefit estimate is within ε of its target, a threshold mistake implies |benefit − price| ≤ ε. The resulting one-step regret is at most ε. This elementary bound supplies no empirical error guarantee.

A separate early-versus-skip rule uses distinct fitting, threshold selection, calibration and test streams. Twenty cells cross four delays and five dynamics laws. Nine one-sided binary relative-entropy bounds per cell cover rescue, harm, savings, signed utility components and four excess loss thresholds. Under independent bounded simulator samples in a fixed mixture, the union budget is 0.05. We require nonnegative success change, positive savings and utility, and upper 2% relative tail loss bounded by 0.15. Only normal and reduced-damping cells at zero delay qualify. Test savings are 64.70% and 57.97%. Activation is 2/20. The study reports harm separately, with no extra harm budget selected retrospectively.

For a distinct hexagonal-cap stress test, we moved both the material change and readout opportunity to the first controller call. All 36 requests were reached. Both arms failed all 36 cases. Mean rotation was 11.44 degrees with stale information and 10.52 with refreshed information. This rules out the former unreachable trigger for these trials. It does not establish a solution to support loss.

---

# 7   Interpretation and limits

The most defensible result is an attribution check. A more competitive fixed baseline absorbs the apparent benefit of dynamic regularization. The original negative Walker estimate is unstable, but its reversal in the new three-arm comparison is not statistically conclusive. The selected score-weighted estimator is useful as a benchmark. Its adaptive component has not demonstrated robust superiority.

The evidence is conditional on previously studied simulator families. Seeds are not task repetitions. We have no independent external preregistration, no hierarchical estimate for an unseen task population and no physical deployment claim. The extended gradient diagnostic did not clear the proposed threshold. A broader new-task campaign should compare separately tuned fixed controls, a fixed extrapolation arm and uncertainty-aware updates with equal tuning costs. A minimum practically useful difference and task-level power analysis should precede new confirmatory runs.

## Relationship to earlier research

[Greensmith et al., Variance Reduction Techniques](https://jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf) establish the relevance of optimal baselines. [Tucker et al., The Mirage of Action-Dependent Baselines](https://proceedings.mlr.press/v80/tucker18a.html) motivate strict attribution checks. [K-fold baseline estimation](https://arxiv.org/abs/1701.00867) precedes trajectory splitting. [Time Limits in Reinforcement Learning](https://proceedings.mlr.press/v80/pardo18a.html) distinguishes finite-horizon state from training truncation. [Agarwal et al., evaluation across tasks and runs](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf) inform distributional reporting.

## Availability

The repository contains the two prospective protocols, all twenty development reviews, native run summaries and training traces, compact motor weights, evaluation tables, scripts and the offline Chinese report. The original robot benchmark is pinned at [Reinforcement-Learning-Policy](https://github.com/aitachi/Reinforcement-Learning-Policy/tree/a4c9d3c/control). This manuscript has not undergone peer review.
