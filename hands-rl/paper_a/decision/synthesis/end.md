## Receipt-based learning: a stronger reference changes the result

### R3 · Screening across optimizers

In each system, independently train 20 paired draws with two learning rates per method. Compare the full delivery penalty to the same unregularized optimizer, an exact duplicate control, a quarter-strength penalty and a constant selected from never or always. The duplicate reproduces the reference within numerical tolerance. Each option gets 2,000 validation paths and each setting 2,000 test paths. The following entries are paired mean differences with simultaneous intervals for the 12 contrasts.

| Task and optimizer | Full minus ordinary | Full minus constant |
|---|---|---|
| Pendulum PPO | .093 [.066,.120] | .633 [.591,.674] |
| Pendulum SAC | .344 [.254,.433] | .395 [.293,.498] |
| Pendulum TD3 | .256 [.107,.404] | −.057 [−.343,.229] |
| CartPole PPO | .00155 [−.00023,.00333] | .206 [.201,.210] |
| CartPole SAC | .098 [.081,.115] | .081 [.063,.098] |
| CartPole TD3 | .067 [.032,.102] | .014 [−.023,.051] |

### R4 · Replication on new SAC draws

SAC passed both original contrasts in both systems. Repeat with 30 fresh paired draws per system. A sham arm substitutes an independent coin in the score while retaining real delivery and billing. A cost-only arm sets estimated benefit to zero. Early rules buy for four or eight steps. Price rules buy below .035 or .065. All families have two validation candidates.

The full actor beat standard SAC by .3641 [.2874,.4408] and .0983 [.0877,.1090] respectively. It also beat sham and cost-only variants. However, Pendulum lost .4276 to early buying and CartPole lost .0926 to price gating. Both losses occurred in all 30 pairs. The empirical case for the receipt score survives this check. A general claim of schedule superiority does not.

---

## Learning a reservation price

In R5–R7 the controller buys a reading if c is below its estimated benefit. T uses only the stage to estimate benefit. TS also uses a constant, scaled absolute angle, its square, scaled absolute cart position and their product. Prices are observed before buying. No previous order probabilities are inputs to these policies. The continuation depends on delivery, subsequent observations and the stage, with no shared budget.

### Identification and a price-error bound

Take a fixed continuation and a pre-price history h. Assume current price is independent of the latent state and future innovations conditional on h and affects dynamics only through receipt. Write B(h) for expected discounted loss saved by receiving the reading, excluding its current fee. Comparing the two actions gives a threshold B. For an estimate b, excess loss conditional on h is

```
R(h) = ∫ between b and B |c − B| f(c | h) dc
     ≤ M(h) (b − B)² / 2,     if f(c | h) ≤ M(h).
```

Integrate the distance over the interval of disagreement, intersected with price support. The inequality becomes equality for a uniform price density with both thresholds inside support. This is a one-decision comparison holding future behavior fixed. A global bound would need errors against optimal continuation values at histories visited by the learned policy. Our estimates are policy-dependent.

### Estimation

On 147 batches of 256 episodes per option, explore by flipping the proposed purchase with probability .15 or .30. With equal overlap p(1−p) for either proposal, regress (p−D)(Y−b₀)/[p(1−p)] onto features, separately at each stage. Y includes the remaining undiscounted loss but excludes the current fee. The baseline b₀ is the opposite half-batch mean at the same stage. Fit live slots by ridge with penalty 3. Average coefficients with gain 1/min(batch number,24). The time-only estimator is a scalar per stage. These are fitted policy updates using rollout feedback. Neither unbiased estimation of the optimal threshold nor monotone improvement follows.

---

## Which state variables are worth using?

### R5 · Time versus state

Train T and TS on 30 fresh paired draws per task. Retain the two R4 full SAC candidates per draw with frozen weights and reselect on new validation paths. Include the earlier two time and two price options. Equal validation count does not imply new SAC training. The TS alternative beat frozen SAC by .3986 on Pendulum and .1605 on CartPole. Relative to T, TS lost .04608 [−.06345,−.02870] on Pendulum and gained .00598 [.00454,.00741] on CartPole.

The T policy beat the previously stronger rule by .01106 [.00319,.01894] on Pendulum and .06136 [.05949,.06323] on CartPole. Its Pendulum tail declined .10016. These results motivated a stronger reference.

### R6 · Spending the full budget on rule search

Search 16 stopping times crossed with eight equally spaced price caps ending at .10. Each candidate gets 294 episodes. The 128 candidates consume 602,112 simulation slots per option, matching each threshold learner. Independent search options optimize either mean return or mean plus .1 lower-decile return; validation selects between them. Grid candidates share paths within an option. There are 30 new paired draws per system.

T beat the selected grid by .06141 [.05391,.06891] on Pendulum and .00768 [.00580,.00956] on CartPole. TS minus T again changed sign across tasks. A post hoc audit revealed that every selected Pendulum gate reached the training ceiling. Extending only that gate to accept any price shrank the first gain to .01049 on the same paths. No CartPole winner used this cap. This diagnostic motivated an independent confirmation.

### What is identified?

For any two policies equal on the support of every training price history, induction over transitions gives identical distributions of observed training trajectories. At a shifted price outside support their actions may differ. No statistic of those training paths distinguishes these extensions without assumptions. The choice matters even for fully specified deterministic schedules.

---

## R7 · An independent check of rule continuation

Draw 30 fresh paired replicas per system. Train once with prices uniform on [.01,.10] and once on [.01,.20], sharing the underlying uniforms. Double the grid spacing in the broad condition to cover its new support. Validation remains nominal. An extended rule accepts all prices before its stopping time when its learned price cap hits the training maximum. Otherwise it is identical to the finite rule.

![Differences in net return](support.png)

| T minus extended rule | Nominal training | Broad training |
|---|---|---|
| Pendulum | .01426 [.00832,.02020] | .01991 [.01187,.02796] |
| CartPole | .00685 [.00504,.00867] | .02498 [.02242,.02754] |

The extension gained .05158 [.04950,.05366] in Pendulum. It changed nothing in CartPole because no selected nominal gate hit the ceiling. The zero effect there is a mechanical tie. For Pendulum, .05158 of the original .06583 difference (78.3%) arose from this choice. The ratio is descriptive. Under broad training the finite and extended comparators coincide on the primary test range.

The change in the T advantage was .00566 [−.00220,.01351] and .01813 [.01542,.02084]. Expanding price support also changes search resolution. On CartPole the broader T policy itself lost .00371 and the extended rule lost .02184. The relative gain should not be attributed to better absolute control.

---

## Net return, fees and risk must be read together

![Finite and extended schedules](prices.png)

Under nominal training, relative to the extended comparator, T saved .01478 in fees on Pendulum and .02150 on CartPole. Mean net gains were smaller than savings, so non-fee losses increased by approximately .00052 and .01464. Both lower-decile differences were negative (−.09914 and −.01376). Broad training gave respective tail differences of −.01805 and −.02966. These tail estimates are descriptive. No safety or noninferiority guarantee follows.

### Where the conclusion stops

Triple prices are exploratory and excluded from the primary average. The four-stage effort task and the two stabilization tasks have different objectives. No pooled raw score across systems is meaningful. Receipt estimates depend on random assignment and sufficient overlap. Hard gating and short horizons can mask delayed losses. Our controllers expose velocity only to a fixed feedback law. We have not trained end-to-end locomotion, transferred the policy without retraining or demonstrated sim-to-real performance.

Future comparisons should preserve grid resolution as support expands, evaluate richer schedules with the same simulator budget, vary sensor latency and reliability separately, and predefine a lower-tail margin. The ORCA contact work remains an independent line of investigation.

---

## Experimental record and related work

Every round has its own local plan, training code hash and review. Later rounds use earlier findings to refine hypotheses. The plans were not externally registered. Two-sided paired Student intervals protect family error .05 by Bonferroni within each round (6, 6, 12, 10, 10, 6 and 8 tests). There is no global adjustment for adaptive research over seven rounds. Training draws within a vectorized run have different initial slices with shared randomness across comparisons. Common test paths reduce variance. Episodes, task settings and hyperparameter candidates are not training replicas.

Networks have two 32-unit SiLU layers. [PPO](https://arxiv.org/abs/1707.06347) uses three passes, clip .2 and GAE .95. [SAC](https://proceedings.mlr.press/v80/haarnoja18b.html) uses learned scale and fixed temperature within a cell. [TD3](https://proceedings.mlr.press/v80/fujimoto18a.html) delays actor updates by two. Neural discount is .97; evaluation is undiscounted. Each neural fit receives 147 batches of 4,096 slots. R3–R4 use four off-policy updates per batch. Use mean plus .1 mean of the worst decile on validation except where explicitly fixed. Cost and tail summaries average regime-specific values.

### Scope relative to recent work

[Active measuring with delayed negative effects](https://arxiv.org/abs/2510.14315) considers consequences of measurements on future outcomes. The [April 2026 preprint on intermittent information](https://arxiv.org/abs/2604.13255) addresses dynamic regret under limited updates. [A December 2026 Sensors study](https://doi.org/10.3390/s26247806) separates sensor requests from reconstruction quality. Our focus is the price support of reference rules and the gap between delivery, control and net utility. We do not establish novelty by the size of the evaluation.

See [Agarwal et al.](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html) for uncertainty in RL evaluation. Reproduction instructions, data tables, all exclusions and held-out comparisons accompany the manuscript in the synthesis directory.
