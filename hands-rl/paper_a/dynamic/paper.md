# The value of a second measurement in continuous control

> Paper A  /  A146  /  Five simulated tasks and five full-budget RL algorithms

## Abstract

Can a controller save sensor calls without losing net performance? We couple potential trajectories for two decisions under persistent or sign-reversing actuator offsets. Policies trained with PPO, SAC, TD3, TRPO and A2C are frozen. A source-only allocator chooses among a signed prior, rejection, measurement and reuse. On ten paired seed blocks it buys 40% fewer vector readings than a raw always-measure baseline but loses 0.057 percentage points of net score (95% interval −0.245 to +0.131). The prespecified superiority test fails.

A second study asks whether the value of sensing varies more across tasks than across episodes. A simple calibration screen disables compensation on two tasks. On the remaining three it buys both vectors and aligns their signs before averaging. This increases mean net score by 0.635 points versus raw measurements. The independently trained PPO panel estimates +0.472 points (−0.097 to +1.041). With stale measurements the gain changes sign on the original PPO actors. Differences from a task-calibrated path selector and a matched random timing control remain uncertain. There is no general advantage established for a learned refresh decision.

## Contribution and scope

We separate three operations often bundled together in active sensing experiments. A controller can select tasks on which an instrument matters, choose when to pay within an episode, or process readings more effectively. We measure each contribution and expose the sensitivity to calibration charges. Only the source-only comparison tests transfer without target examples.

The two studies share simulation infrastructure, development data and benchmark choices. All percentages of net score are success minus nominal fees, multiplied by 100. They are not success probabilities. We use percentage points (pp) for differences.

> Research draft. No robot, independent laboratory or new task family was used. The internal protocol and decision locks are in the accompanying repository.

---

# 1  Two opportunities to buy information

A fixed controller maps its observation to an action vector. A signed actuator offset persists for eight actions. Its magnitude stays fixed for another eight but its sign can reverse. Subsequent actions have no offset. The controller receives its ordinary observations throughout. Only the wrapper chooses a correction. It subtracts a vector capped at ±0.30 on each axis, adds the disturbance and clips to ±1. The underlying policy and action range are identical across interventions.

At actions 1 and 9 a scalar pilot z reports the mean offset with independent Gaussian noise of SD 0.14. A full instrument reports each component with SD 0.06. Each purchase costs c = 0.01 and each pilot h = 0.002 in success units. These prices are hypothetical. The second decision is charged only if the episode survives eight actions. The primary gate always buys the pilot when live. Fixed paths avoid it.

| Code | Information and correction |
|---|---|
| P | No purchase, assume +0.12 on every axis |
| R | Reject the prior and apply zero correction |
| M | Request and use the raw vector |
| D | Request and average each component with the vector mean |
| C | Reuse the first correction, only after M or D |
| F | Request again and average the two raw readings |

Two windows yield 20 feasible fixed paths. XX cancels the disturbance by construction. NN repeats the resulting zero perturbation. They are simulator checks only. Within each actor we couple starts, disturbance samples and sensor noise over all branches. A live prefix must have identical states before second decisions. The learner sees neither future branches nor their labels at inference. It can consume initial action magnitude and, after eight actions, realized state displacement and action magnitude. Reading summaries require a prior purchase.

The balanced design crosses two initial signs, two magnitude bands and persistence versus reversal. Each axis magnitude is uniform within [0.06, 0.18] or [0.18, 0.30], with sign and band common to the vector. Each of eight strata has 16 starts per actor. Thus the experiment encodes substantial structure. It does not test arbitrary drift.

---

# 2  What a value estimate can guarantee

Let H be the observable history before a correction choice, including any paid pilot. Let Y be terminal success, L indicate survival to the second window, b(a) indicate a vector purchase and p the decision to buy a pilot. For a fixed pilot schedule, integrate over readings acquired after choosing an operation. For live histories the last value is

> Q₂(H,a) = E[Y | H, do(a)] − c b(a),     V₂(H) = max over a of Q₂(H,a).

At the first decision the value after paying any initial pilot fee is

> Q₁(H,a) = −c b(a) + E[(1−L) Y + L (V₂(H₂) − h p₂) | H, do(a)].

Before a pilot purchase compare the expected maximized post-pilot value less h with the optimal no-pilot value. Directly comparing max values obtained with and without a reading can overstate its benefit if the processing class also changes. Here the fitted backup evaluates an estimated continuation using paired branch outcomes, so its target may differ from the optimal Q₁.

## A conditional regret bound

For any feasible candidate policy π, define g at a visited history as the largest absolute error of an estimated action contrast relative to the true optimal-continuation contrast, over pairs of available actions. If π maximizes the estimate, its loss against the optimal action at that history is at most g. Indeed the estimated optimal-versus-chosen contrast is nonpositive. Add and subtract it from the true contrast. A uniform absolute action-value error ε therefore suffices for g ≤ 2ε.

Subtract the candidate Bellman recursion from the optimal one, adding and subtracting the optimal continuation after the candidate action. Taking expectations under candidate histories gives regret at most E[g₁ + L g₂]. Extra pilot-choice nodes require their own terms. For a forced schedule there may be an additional gap to the best pilot schedule. The proof assumes the same feasible actions and history definition. It gives no distribution-free guarantee that learned contrasts remain accurate under task shift.

If the predicted net advantage of keeping a prior exceeds a valid contrast error radius, retaining it is safe relative to the named alternative at that history. The sign checks and split-estimator disagreements tested here are heuristic proxies. They do not provide such coverage.

---

# 3  Learning and inference

Source-only fitting uses three complete PPO actors per source task. For each outer target, train on triples of the four other tasks and score the fourth on ten development PPO actors. After each of twenty candidates, retain the highest mean across the four validation tasks. Refit the winner on all four sources and freeze it across algorithms. This excludes target trajectories from fitting and selection within that fold. The benchmark itself was already familiar.

The backup fits a last-window model for each first operation on surviving training branches. The predicted continuation chooses a training outcome and future fees for the first-stage target. Ridge solves regularized least squares. The logistic variant fits success with Newton updates on penalized cross-entropy and estimates fees separately. Damping uses a backtracking line search. Split estimators take pessimistic contrasts. A softmax continuation tests entropy smoothing, and a log reference weight biases action selection toward M. Feature, target and score clipping test sensitivity to large updates. These are allocator variants, not new implementations of the base RL algorithms.

| Target omitted | Selected intervention | Round |
|---|---|---|
| Navigation | Minimum of split-seed estimates | 13 |
| Hopper | Scalar mismatch threshold | 1 |
| Grasp | Ridge with controller features | 3 |
| Grasp cycle | Damped logistic fit | 9 |
| Walker | Scalar mismatch threshold | 1 |

The threshold retains P above +0.14 and rejects it to R for absolute pilot below 0.035, otherwise requesting M. Uncertainty vetoes were candidates, not universally selected. Centering all responses against a common action in the same unconstrained linear regression preserves pairwise predictions by linearity. Rounds 4 and 5 are consequently a useful null check.

## Inference unit

Average over starts, tasks and algorithms within each shared seed. Use ten paired seed contrasts, a one-sided t test for superiority to MM, two-sided 95% t intervals, all 1,024 sign patterns under symmetry and a paired percentile bootstrap. Equivalence requires both one-sided tests at 5% within ±2 points. A broad margin can allow both equivalence and a statistically reliable loss. These intervals condition on the chosen tasks and training data. They do not capture task sampling or selector uncertainty. Other comparisons are descriptive.

---

# 4  Full-budget primary study

We use dense training in the pinned Reinforcement-Learning-Policy control suite. Native target interactions are 400k for Navigation, 600k for Hopper, 500k for Grasp, 800k for Grasp Cycle and 600k for Walker. Complete rollout blocks round upward. Seed IDs 3101–3110 index 250 actors and 145,982,720 interactions. Fifty PPO weights are historical. The other 200 actors are new. Another 50 PPO actors trained from scratch with seeds 3301–3310 supply 29,327,360 additional interactions. Each primary actor contributes 128 starts, giving 32,000 contexts. Replication has 6,400.

| Panel and policy | Success (%) | Requests | Net × 100 |
|---|---:|---:|---:|
| Five methods, prior PP | 55.409 | 0 | 55.409 |
| Reject RR | 56.863 | 0 | 56.863 |
| First reading cached MC | 57.744 | 1 | 56.744 |
| Raw MM | 58.597 | 1.904 | 56.693 |
| Shrink DD | 58.528 | 1.903 | 56.625 |
| Source-only | 58.159 | 1.142 | 56.636 |
| PPO replication, MM | 89.812 | 1.896 | 87.916 |
| PPO replication, DD | 89.969 | 1.897 | 88.072 |
| PPO replication, source-only | 89.016 | 1.169 | 87.467 |

The source-only contrast against MM has one-sided p = 0.745 and sign-flip p = 0.745. Raw success falls 0.438 pp (−0.627 to −0.248). The replication net contrast is −0.449 pp (−1.546 to +0.649). Both net and success pass the specified equivalence test in both panels. Equivalence at this margin is consistent with a real reduction in raw success.

Within each actor and live first-action stratum, replace the selected second operations by their exact permutation expectation. The source rule gains 0.186 pp (0.003 to 0.368) at equal expected cost. Replication gives +0.396 (−0.108 to +0.900). This comparison includes processing choices and cannot isolate purchase timing alone.

---

# 5  Separating sensing from estimation

The best pooled development candidate in the first sweep trails DD by 0.588 pp. Instead of increasing the complexity of the value model, we next ask how much an informed fixed estimator can do. This second family was motivated by development results. Its selection rule was recorded before scoring the primary panel. Its winner was committed before independent PPO scores were opened.

## A model-based comparator

Write a noisy reading as the sum of a common mean component and an orthogonal residual. Let P project onto the vector of ones. Conditional on the sign and band, the variance of each true component is v = 0.12² / 12. For dimension d and independent zero-mean sensor noise with variance w, use P y + α(I−P)y. Expected squared error before clipping is

> w + (d−1) [(1−α)² v + α² w].

Differentiating gives α = v / (v+w) = 0.25 for one reading (V). With known sign relation and two independent readings aligned before averaging, w halves and α becomes 0.40. We estimate the sign relation by multiplying the two observed vector means and taking the sign (T). This plug-in approximation does not inherit the known-sign guarantee. Neither expression optimizes binary control success. Full pooling A sets α to zero.

The cheap alternative S uses the sign of pilot 2 times the first mean to reorient the cached vector. With known magnitude, equal sign probabilities and Gaussian pilot noise, Bayes' rule gives a posterior sign expectation tanh(m z / 0.14²). B uses the noisy first mean m in that expression. When confidence is low, a gate can request a full second reading. It still pays for the pilot.

## Task screen and tuning

On 384 target calibration starts, skip both readings if the three-seed mean net advantage of DD over RR plus one estimated standard error is negative. This is a heuristic sensitivity screen. It chooses RR for Grasp and Grasp Cycle. The other three tasks keep the candidate path. A separate baseline selects the best fixed operation sequence per task on identical calibration contexts. A single global refinement is chosen on PPO development actors. This changes the information budget and must be reported separately from zero-target transfer.

---

# 6  What changed after refinement?

The second study’s development winner was iteration 11, the task screen followed by VT. It has no within-episode choice of purchase time. Its second measurement is automatic on surviving, unscreened tasks. The dynamic candidate uses A then S, refreshing to T below posterior sign reliability 0.875. Four local threshold updates moved 0.50 to 0.75, 0.875, 0.875 and 0.875. We kept the development winner even where another candidate scored higher on a final panel.

![Paired estimates](effects.png)

Figure 1. Ten-seed paired 95% intervals relative to DD. Both panels use the same tasks. Only the right side has target calibration. Task-level intervals are descriptive.

| Policy | Five methods | New PPO | Calls, five methods |
|---|---:|---:|---:|
| Always raw MM | 56.693 | 87.916 | 1.904 |
| Always aligned VT | 56.631 | 88.041 | 1.903 |
| First vector and sign AS | 57.257 | 88.290 | 1.000 |
| Calibrated path selector | 57.249 | 87.860 | 0.780 |
| Screen then VT | 57.328 | 88.388 | 1.103 |
| Screen then dynamic | 57.386 | 88.334 | 0.838 |

Table 1. Net × 100 and full calls per episode. Compared to MM, screen plus VT rescues 722 starts but loses 775 on the primary panel. Success drops 0.166 pp while fees fall 0.800 pp. Replication rescues 141 and loses 162. The raw success loss is 0.328 pp. These are cost savings with a performance trade-off.

---

# 7  Transfer depends on the base controller

![Algorithm and task effects](transfer.png)

Figure 2. Paired net-score differences in points. Positive values favor the proposed rule. Rows are controllers, not independent replications. Cell values near zero can reflect early termination charges.

| Algorithm | Reject RR | MM | Source-only | Screen then VT |
|---|---:|---:|---:|---:|
| PPO | 82.469 | 86.457 | 86.108 | 86.898 |
| SAC | 78.609 | 76.930 | 77.557 | 77.512 |
| TD3 | 19.422 | 17.569 | 17.834 | 18.384 |
| TRPO | 88.281 | 88.472 | 88.614 | 89.272 |
| A2C | 15.531 | 14.040 | 13.068 | 14.575 |

Screening beats MM on average within all five rows but loses to doing nothing in three. In particular, on TD3 and A2C the low scores warrant caution when using a task-level screen. Averaging these methods can reward avoiding fees on already failed runs. The positive effect over MM after omitting any one algorithm ranges from 0.590 to 0.683 pp. This is a sensitivity check on the same data.

The two grasp tasks contribute most of the savings. Relative to MM, changes on Navigation, Hopper, Grasp, Grasp Cycle and Walker are −0.124, +0.312, +1.781, +1.625 and −0.421 pp. Omitting both grasp tasks leaves the mean slightly negative. The historical task suite was not drawn at random. Generalization to a new application is unproven.

---

# 8  Does the timing decision matter?

![Development and replay](iterations.png)

Figure 3. The first sweep uses nested source folds. The second replays the same 20 interventions on two final panels. Selection used development scores only. The curves share underlying trajectories and should not be interpreted as independent trials or increasing RL training budgets.

## Exact decomposition on the five-method panel

The net gain over MM equals the contribution of switching from MM to VT on every task (−0.062 pp) plus replacing VT by RR on the screened tasks (+0.697 pp, 95% interval +0.515 to +0.879). On the independent PPO panel the latter term is +0.347 (+0.103 to +0.591). Sign alignment beats averaging without alignment by 0.509 pp on the main panel, but its advantage over simply using the newest variance-shrunk vector is only 0.078 (−0.089 to +0.245).

Screen then VT exceeds uncalibrated AS by 0.071 pp (−0.228 to +0.370) and the calibrated path selector by 0.079 (−0.303 to +0.462). In replication those differences are +0.099 and +0.529 pp, both intervals including zero. Target calibration has not demonstrated a clear advantage over these alternatives.

## Equal-count timing

Reassign the dynamic candidate's second purchase among live starts of the same actor, holding the initial operation, pilot charge, purchase count and two possible processing choices fixed. The expected gain from targeting is +0.043 pp (−0.110 to +0.195). Replication gives +0.035 (−0.395 to +0.465). Thus the evidence for targeting is weaker than the evidence for task screening. The latter comparison has no timing variation.

---

# 9  Costs and instrument failures

For a frozen rule, the net contrast is the change in success minus pilot charges plus c times full calls saved. Against MM the screen's five-method line is −0.001656 + 0.800344 c. Its estimated crossing is c = 0.00207. In replication it is 0.00410. Relative to RR the screen is favored only below 0.01422 on the five-method panel. These are empirical crossings, not policy-independent thresholds.

Screen calibration on all five tasks requires 1,920 paired starts and two branches per start. DD uses 3,649 readings. At c = 0.01 this costs 36.49 success units. Against MM the estimated online gain amortizes these charges after 5,750 episodes in the primary mix and 7,733 on PPO replication. Charging one further unit per calibration rollout raises the primary estimate to 610,742. Development search, training and equipment costs are excluded. If calibration examples are not reusable, the deployment case weakens.

## Instrument stress on the original PPO actors

| Condition | Source vs MM | Screen vs MM | Screen 95% interval |
|---|---:|---:|---:|
| Double noise SD | +0.424 | +0.817 | −0.392 to +2.025 |
| Offset +0.08 | +1.260 | +0.737 | −0.013 to +1.488 |
| Missing 25% | +0.009 | +0.551 | −0.501 to +1.603 |
| One window stale | −1.590 | −0.778 | −1.927 to +0.371 |

Table 2. Paired changes in net points. Both methods face the same shifted instrument as MM. Missing readings return zero and incur a full charge. Under delay the first reading is zero and the second is the old noisy vector. The pilot is unchanged. No new training seeds are added. The screen stress replay is a post hoc check. Repeated controls, initial observations and policy hashes agree across runs.

With stale readings sign alignment is unreliable. A timestamp and explicit missing-data indicator would permit rejecting invalid updates. These features were unavailable in the specified comparison. Reversing the source-only pilot at nominal price reduces its primary contrast against MM from −0.057 to −1.683 pp. Instrument integrity matters even when the allocator reduces expenditure.

---

# 10  Interpretation and reproducibility

## Relation to prior work

[Active Measure Reinforcement Learning](https://arxiv.org/abs/2005.12697) and [Act-Then-Measure](https://arxiv.org/abs/2303.08271) already study costly observations. We do not claim the value-of-information equation, a Bellman backup or selective measurement as new. The candidate contribution is an auditable decomposition of online allocation, estimator choice and task screening under paired control disturbances.

The base algorithms include [PPO](https://arxiv.org/abs/1707.06347), [SAC](https://proceedings.mlr.press/v80/haarnoja18b.html) and [TD3](https://proceedings.mlr.press/v80/fujimoto18a.html). The allocation sweep borrows ideas from them without equating a clipped contrast with a PPO policy ratio, or a soft backup with an entropy-trained actor. Following the concern about uncertainty in [few-run RL evaluation](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html), all paired seed scores and negative candidates accompany this report.

## Audit trail

The control suite is pinned at [a4c9d3c](https://github.com/aitachi/Reinforcement-Learning-Policy/tree/a4c9d3c8ed2b784c6dc992ba3330f48c22fed5a8/control). Internal commits e5425f9, aaaf174, 0289215 and 91ac930 record the initial protocol, first lock, refinement implementation and second lock. Numeric weights, manifests, compact potential outcomes and analysis code are archived. All paired scoring uses one CPU installation. GPU replay uses 16 updates of 1,024 examples per 64 interactions after warmup. We verified 14,400,960 critic update steps in total. Different training builds and arithmetic paths preclude a bitwise equivalence claim.

## What remains unresolved

Task count is small, signs are shared within vectors, and calibration uses complete simulator counterfactuals unavailable in ordinary deployment. We did not match wall-clock costs across algorithms or perform independent hardware validation. Secondary comparisons are not multiplicity-adjusted. The strongest result depends on a known deployment task and sensor price. Independent task families, real latency traces and prospective validation of uncertainty estimates are needed before recommending a general active-measurement algorithm.
