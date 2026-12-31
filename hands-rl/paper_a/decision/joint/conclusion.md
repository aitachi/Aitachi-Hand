## Results of the locked simulation comparison

Differences are in undiscounted return units. Positive is better except for fees. Intervals control family error at .05 for nine prespecified comparisons under the paired t assumptions.

| Optimizer | Net gain (interval) | Lower decile gain (interval) | Fee change |
|---|---|---|---|
| PPO | .0275 [.0169, .0381] | .0723 [.0064, .1383] | −.0433 |
| SAC | .1119 [.0765, .1474] | .4012 [.2928, .5096] | −.0492 |
| TD3 | .0649 [.0295, .1002] | .2561 [.1448, .3674] | −.0218 |

![Paired regime results](effort.png)

Net gains occurred in 29, 30 and 28 of 30 pairs. PPO lost .0362 under reliability reversal. The positive lag contrast for PPO was only .0042. The new high-inertia and stock equations showed positive sample means across algorithms. These regime-level findings are descriptive.

### Failure of the stronger comparison

Against the nominal model the gains were −.0389 [−.0446, −.0331] for PPO, −.3244 [−.3627, −.2860] for SAC and −.2746 [−.3216, −.2275] for TD3. No optimizer passed the full rule. A larger within-optimizer improvement does not imply a better policy.

---

## Why simpler controllers still matter

### Additional checks after the lock

On the same paths, select fixed effort from {0, .25} or a rule clip(k |v| w, 0, 1) with k in {.5, 1}. The latter uses two observable signals, without the simulator coefficients. Each family uses two validation choices. These exploratory comparisons were added after seeing the primary results.

| Return | Neural base | Joint | Fixed | Signal rule | Nominal model |
|---|---|---|---|---|---|
| PPO | −2.207 | −2.179 | −2.309 | −2.178 | −2.141 |
| SAC | −2.575 | −2.463 | −2.307 | −2.175 | −2.138 |
| TD3 | −2.474 | −2.409 | −2.306 | −2.171 | −2.135 |

The best neural result approaches a two-signal heuristic. Both off-policy learners trail even the fixed comparison. Their mean spending exceeds .48, versus about .23 for the fixed policy. Limited updates per transition, entropy pressure, imperfect calibration and the mismatch between nominal validation and shifted evaluation remain competing explanations. No causal attribution follows from this table.

### Research implications

A policy can reduce fees and improve its own lower tail while still allocating information poorly. The strongest evidence concerns a combined intervention within particular optimizers. It does not isolate reward correction from actor regularization. A new evaluation should cross both components, update density and initialization from a simple rule, allocate equal development budgets, then test on separate simulators with longer horizons. A safety claim additionally requires an explicit risk constraint and independent stress tests.

### Reproducibility

See the joint directory for the local plan, per-round sources, validation picks, paired metrics, actor weights and checks. Training was local on a laptop RTX 3070 using PyTorch 2.5.1. Paired networks occupy separate slices of a batch with a shared generator seed per algorithm and distinct random draws per slice. These are not 30 separate processes. Only aggregate episode statistics were retained. No robot or MuJoCo transfer is claimed.
