# Can decision-weighted regression improve paid sensing?

### Paired action regret, transfer rejection and tests on three continuous-control benchmarks

**Abstract.** A sensing policy can predict disturbances accurately yet order the wrong observation. We train its first decision with weights derived from a held-out decision margin and the loss of taking the opposite action on paired simulation branches. The second decision and validation search are shared with a greedy comparator. On held-out drive models the mean advantage of 0.00207 points missed a simultaneous superiority threshold in 30 paired fits. An additional 60 fits with the same configuration gave +0.00250 points and passed all three criteria. This is a small effect within one model family.

> For FetchReach, transfer rejection improved net score by 1.105 points over the unrestricted greedy policy. It did so by always reverting to the same late measurement chosen by a static baseline.

We separately trained 27 PPO, SAC and TD3 motors on Walker2d, Hopper and Ant for 16.20 million interactions. No task–algorithm combination beat both tuned alternatives in mean score on both evaluation panels. Changing validation accounting for terminated episodes reversed one Walker comparison. The evidence favors testing action weighting and rejection separately. It does not support general superiority.

### Questions

1. Can an outcome-sensitive regression weight improve net value over an equally tuned myopic rule?
2. How much of any difference comes from fitting, and how much from selecting a different candidate on validation data?
3. Does rejecting a transferred policy outperform a simple fixed schedule?
4. Do effects persist under longer horizons and new lower-level motors?

**Scale.** Net and loss differences are in points, multiplying normalized returns by 100. Success differences are percentage points. Read counts are per hundred contexts. We avoid pooling task-specific return scales.

---

## 1　Paired order decisions

At either opportunity an agent can buy one observation. Replay four schedules on common initial states and disturbances. For early decision e and late decision l let Yₑₗ denote quality, Sₑₗ success and N the number of issued orders. Evaluation utility is Y−0.01N. For training define W=Y+wS−τ max(0,0.35−Y). The surrogate price p is selected on validation data.

The shared late model estimates Gₑ=Wₑ₁−Wₑ₀ from history after the early choice. In each parity fold we fit late decisions on the other fold. Given the corresponding rule π, the sample advantage of ordering early uses

```
B = W10 − W00
C = π₁(G₁−p) − π₀(G₀−p)
L = B + αC − p .
```

The myopic comparator fits B. The proposed estimator fits B+αC with row weights. The locked α is zero. Thus the final estimator changes the projection of immediate gains. It retains a late decision but drops the explicit Bellman continuation correction. The difference matters when interpreting the result.

### Influence and regret

For held-out row i, let mᵢ be the opposite-fold unweighted prediction of B minus p. Candidate c indexes twelve success-weight and price combinations within one basis and shortfall setting. For each row we normalize the following weights by their training mean.

```
rᵢ = mean_c [1 + β exp(−|mᵢc|/h)
      + γ 1{mᵢc Lᵢc < 0} min(|Lᵢc|/0.01, K)]
θ = (Xᵀ diag(r) X + 10 Id)⁻¹ Xᵀ diag(r) (B + αC)
```

The frozen parameters are β=1, h=0.0015, γ=0.15 and K=1. The disagreement term measures realized branch regret in a simulator. It can punish an optimal conditional action on a noisy draw. This is a surrogate regression objective, with access to counterfactual training labels, rather than a direct optimizer of expected regret.

---

## 2　What the regression objective can establish

### A margin bound

Let A(X) be the true conditional difference under a common downstream rule, with the evaluation price included. For any estimate f, binary policy regret is E[|A| 1{wrong sign}]. For any positive δ, split the expectation by |A|≤δ. In the small-margin set, loss is at most δ per observation. Outside it, sign error implies |A−f|≥|A|>δ, so |A|≤(A−f)²/δ. Consequently

```
Regret(f) ≤ δ Pr(0<|A|≤δ) + E[(A−f)²] / δ.
```

This elementary inequality explains why large mistaken advantages can matter alongside near-ties. It does not imply that the fitted weights tighten the bound. In particular a price- or success-weighted surrogate can have a different sign from the evaluation advantage.

### When weighting changes the target

For a scalar label L and positive random weight r, minimizing conditional weighted squared loss yields E[rL|X]/E[r|X]. Subtracting E[L|X] gives Cov(r,L|X)/E[r|X]. Boundary weights based only on X and an independent pilot leave the unrestricted conditional target unchanged. Weighting a realized mistake can shift it. The shift can reverse an action if its magnitude exceeds the original margin. Here weights are shared across candidates and nuisance fits can overlap. These identities motivate ablations rather than a consistency guarantee.

### Separating fitting and selection

Let V(a,b) evaluate estimator a using the validation index chosen by b. Indices cover the same fixed schedules and learned candidate grid. For greedy G and weighted W the symmetric fitting contribution is

```
F = [V(W,G)−V(G,G) + V(W,W)−V(G,W)] / 2 .
```

Interchanging the changed coordinate gives selection contribution H. Adding cancels the crossed evaluations and yields F+H=V(W,W)−V(G,G). This is an exact descriptive decomposition. Its terms depend on the shared candidate index convention. They do not identify a mechanism independent of the grid.

---

## 3　Protocol and controls

**Primary simulation.** We reuse the A157 drive. A mechanical switch can change mass, damping and contact. A noisy free pilot and an engineered warning precede paid reads at steps 16 and 20. Delay is 0, 4, 8 or 12. Bias may jump at step 18. Terminal quality is exp[−(x²+0.18v²)/0.06] at 32 steps. Success requires energy below 0.04. Both policies receive the same estimated shock probability and read validity. Forecast features are fitted on training cases, with no test labels. Only the early margin and late rule use the alternating held-out folds.

Plant IDs 0–3 train the sensor policy, 4–5 validate, 6–8 test. There are three previously fitted motor variants per plant. The test multiplies mass by 1.22 and damping by 0.75, raises shock scale from 0.14 to 0.24 and increases feedback noise. Transfer is conditional on the fixed motor bank. Each confirmatory seed uses 49,152 training, 24,576 selection and 73,728 evaluation contexts. Four schedules are paired observations.

**Matched tuning.** Within each delay both arms use two feature bases, two downside weights (0, 2), three success weights (0, 0.25, 1), four surrogate prices (0.002, 0.006, 0.01, 0.02) and four constant schedules. Select highest net validation value subject to success at least early minus 0.005 and empirical worst-decile mean loss at most early plus 0.005. Loss is 1−Y. Static maximizes net over only the four schedules. The weighted arm received additional development effort. The final searches match in size and information, not arithmetic cost.

**Sequence.** Each of twenty development rounds used three new fits. Rounds 18–20 used identical settings with mean differences +0.00213, −0.00111 and −0.00037. The last two did not reproduce the first. We retained the configuration. The local primary lock requires one-sided paired t bounds at α=0.05/3 on net, success and tail, conditional on the three fixed test plants. Another 60 fits were specified after seeing the first 30. We report them separately. There was no external preregistration.

---

## 4　Small gains and a failed primary criterion

| Primary arm | Net | Success % | Reads | Tail loss |
|---|---:|---:|---:|---:|
| Static |83.32208|88.4776|0.00|76.7641|
| Always early |82.64444|88.6212|100|76.4888|
| Greedy |83.41919|88.6971|16.94|76.3560|
| Weighted |83.42126|88.6966|17.00|76.3543|
| Boundary only |83.41902|88.6988|17.30|76.3515|
| Regret only |83.41984|88.6980|17.13|76.3532|
| Weighted plus ¼ backup |83.41796|88.6981|16.93|76.3540|
| Unweighted full backup |83.40920|88.6953|16.37|76.3561|

| Weighted minus greedy | 30 primary | 60 follow-up |
|---|---:|---:|
| Net difference |+0.002073|+0.002503|
| Net lower bound, required >0 |−0.000273|+0.000850|
| Success lower bound, required >−0.5 |−0.004422|−0.001482|
| Tail upper bound, required <0.5 |+0.006092|+0.003328|
| Net wins |19/30|46/60|

The follow-up passed its three tests. It cannot retroactively change the initial decision. In both panels the effect is below 0.003 points on a 100-point scale. The first panel used 0.056 additional reads per hundred versus greedy and the second saved 0.140. The sign of resource savings was unstable.

At zero delay the net contrasts were +0.00675 and +0.00699. At delay 12 both were slightly negative. Unlike the structural tie in A157, the zero-delay rule can change actions. Forecasting full continuation reduced performance in this benchmark. The primary matched comparison therefore supports further work on immediate decision fitting, with weak evidence for a meaningful absolute gain.

---

## 5　How much comes from changing the fit?

We replayed the 30 primary streams with crossed candidate indices on one host. Weighted and greedy schedules differed in 1.66% of contexts. The replayed total was +0.002071 points. Pointwise 95% paired t intervals use the seed as unit. The decomposition was added after observing the comparison.

| Contribution | Mean | Lower | Upper |
|---|---:|---:|---:|
| Fitting |+0.001014|+0.000605|+0.001424|
| Validation choice |+0.001056|−0.001136|+0.003248|
| Total |+0.002071|−0.000074|+0.004215|

The fitting component is more precise than the overall effect. A favorable fitting interval does not validate the complete selection procedure. The two terms are paired and correlated. Dividing by a near-zero total would produce an unstable share.

### A transfer rejection test on FetchReach

We applied the prior short-horizon actuator reversal protocol. Source fitting used seven previous motor seeds per other task and selection used three, across Walker, Hopper, Ant and ORCA. A separate set of ten previous Fetch motors selected a constant fallback by latency. Accept a transfer only if its calibration advantage minus 1.645 standard errors is positive and its worst motor loses at most 0.01 normalized units. This screen reuses the calibration motors for selecting and testing the fallback. It supplies no formal coverage guarantee.

Twenty new linear motors trained by antithetic search for 14,000 steps each were evaluated on 256 matched 32-step contexts per motor. Both adaptive policies were rejected at both latencies.

| Policy | Net | Reached % | Reads |
|---|---:|---:|---:|
| Greedy transfer |−34.054|28.77|100.45|
| Weighted transfer |−34.063|28.79|101.29|
| Fixed late / either fallback |−32.949|29.96|100|

The protected arm gained 1.105 points over unrestricted greedy [0.907, 1.303], but the source-only static selector also chose late. Weighted transfer alone lost 0.00884 points [−0.01460, −0.00308]. The mitigation was entirely achievable without target adaptation.

---

## 6　Full interaction budgets for the lower-level policies

Stable-Baselines3 2.9.2 trained Gaussian PPO, SAC and TD3 policies with two 128-unit hidden layers on Gymnasium Walker2d-v5, Hopper-v5 and Ant-v5. Each combination used seeds 38100–38102. All learned without the injected test bias. Training normalized observations for all algorithms and rewards for PPO. We froze observation statistics at evaluation.

- PPO collected 600,064 transitions per fit with 16 environments, 128-step rollouts, up to six epochs and batch size 512. The reported update counter counts epochs.
- Off-policy fits collected 600,000 transitions each. Each used 4,096 warm-up steps, a 300,000-slot replay buffer, batch 256 and one gradient update per 16 interactions. The logged count was 37,244 updates. TD3 used exploration noise 0.1.
- All 27 fits completed, totaling 16,200,576 interactions. Equal environment steps do not match optimization effort. The off-policy update ratio is one quarter of the earlier reference project’s 0.25. These results cannot rank the algorithms under individually optimized training.

| Mean clean episodic return ± sample SD | PPO | SAC | TD3 |
|---|---:|---:|---:|
| Walker2d |2962 ± 828|367 ± 112|316 ± 186|
| Hopper |2504 ± 536|707 ± 125|304 ± 98|
| Ant |37 ± 40|169 ± 53|777 ± 235|

Each mean summarizes three motors, each tested on 64 clean starts. Ant PPO and several off-policy fits are weak. An original episode-monitoring omission left all 486 intermediate training-return entries missing. We retained step counts and timings, added a monitor for future runs and excluded the missing entries from inference. Final evaluation independently summed environment rewards up to termination or 1,000 steps. No sample-efficiency conclusion follows.

We also reloaded all 27 actor parameter sets and normalization statistics, then evaluated 64 new starts per motor. Repeated evaluation varies the episode stream, with no additional training seeds.

---

## 7　Long-horizon generalization and billing audit

For each target motor the other two tasks supply sensing training and validation using the other two motor seeds in cyclic order. The warning gives a synthetic reversal probability. A first-actuator bias may reverse at step 8. Orders at 0 and 16 report the bias with delay 0 or 8. The sensor model has warning, pilot and scalar observation summaries. Each panel comprises 1,728 paired initial states with clean control and four schedules. Net points equal episodic return divided by ten minus issued orders. Reaching the horizon is a survival proxy. Tail statistics average delay-specific worst deciles and may be negative when normalized returns exceed one.

| Motor | Δ greedy | Δ static | Fresh Δ greedy | Fresh Δ static |
|---|---:|---:|---:|---:|
| Walker PPO |+0.464|−3.296|+2.150|+0.176|
| Walker SAC |−0.628|−1.170|+0.719|+0.208|
| Walker TD3 |0|−1.620|0|−0.290|
| Hopper PPO |+0.080|−4.002|0|−3.957|
| Hopper SAC |+0.115|−1.547|−0.089|−0.757|
| Hopper TD3 |0|−0.142|+0.054|−0.025|
| Ant PPO |0|−0.134|0|−0.163|
| Ant SAC |+0.082|+0.416|+0.098|−2.056|
| Ant TD3 |−0.349|+4.391|−0.195|+0.238|

Fresh evaluation holds source fits and validation indices fixed. Weighted policies beat greedy in four cells in each panel. No cell strictly improved on both comparators in both panels. Three seeds and task reuse across training folds limit interpretation.

### A protocol error with observable consequences

The first analysis removed charges for unissued late reads at test time but charged them on validation episodes ending before that opportunity. We corrected validation to use the same reachable-action accounting. This changed the Walker PPO mean contrast against greedy from −1.643 to +0.464. The validation set there includes Ant motors that often terminate early. The legacy numbers are retained solely for audit. The correction precedes the fresh evaluation. A positive comparison against a single comparator is fragile here.

---

## 8　Relation to prior work and conclusions

The action-gap literature [1] motivates analyzing how value errors translate into decisions. Active measurement work [2] studies how to acquire observations under partial observability. Baseline bootstrapping [3] studies conditions for safe policy improvement. Our calibration fallback has different assumptions and no comparable guarantee. Statistical practice in deep RL [4] motivates treating training seeds separately from evaluation episodes.

### What is supported

1. In a paired drive simulation, weighting immediate gains produced a small positive mean difference in two panels. The initial superiority test failed. The follow-up passed. Crossing candidate indices exposed a less variable fitting effect and an imprecise selection effect.
2. On FetchReach the clearest benefit came from refusing to use the learned policy. The same schedule was recoverable from source data. The experiment does not establish that paid target calibration was necessary.
3. A matched greedy comparison alone missed losses to a fixed schedule. The nine long-horizon cells showed no repeatable dominance over both baselines.

### Open tests

The most informative next trial would freeze an action-gap threshold and a minimum effect size, randomize price and horizon independently, and reserve entirely new plant families. Off-policy motor updates should be varied at fixed interactions and wall time. A direct cost-sensitive classifier, belief-state planner and recurrent sensing agent would broaden the comparator set. Tests should account for the expense of generating all four counterfactual trajectories. Current results support a simulation methods study. They do not establish universal improvement of PPO, SAC or TD3.

### References

[1] [Action-Gap Phenomenon in Reinforcement Learning](https://papers.nips.cc/paper_files/paper/2011/file/013d407166ec4fa56eb1e1f8cbe183b9-Paper.pdf), NeurIPS 2011.

[2] [Act-Then-Measure](https://arxiv.org/abs/2303.08271), 2023.

[3] [Safe Policy Improvement with Baseline Bootstrapping](https://proceedings.mlr.press/v97/laroche19a.html), ICML 2019.

[4] [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf), NeurIPS 2021.
