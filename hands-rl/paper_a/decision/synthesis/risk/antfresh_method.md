## A169.11 · Independent Ant PPO training

We train three standard Ant-v5 controllers from scratch on seeds 48210–48212. Stable-Baselines3 PPO collects 16 environments × 128 steps per batch, with two 128-unit hidden layers, minibatches of 512, six epochs, target KL .03, and observation and reward normalization. Each fit takes 293 whole batches (600,064 steps). MuJoCo runs on the CPU and PyTorch runs the policy on an RTX 3070 Laptop GPU. We use final weights without checkpoint selection.

### Two different evaluation contracts

First evaluate 32 fresh matched starts per motor under standard termination, rewards and time limit. Test the full 105-dimensional observation and an ablation setting all 78 external contact-force entries to physical zero before normalization. Both retain current velocity. For the full trajectory also recompute the deterministic action at each visited observation after this ablation, without applying it. Report the root mean square action change with equal episode weight.

Then freeze each network for the 16-step paid-velocity problem. As in A169.1, contact inputs remain at physical zero. A delivered velocity is delayed one decision. A missing reading is replaced by its training mean. The short task has its own clipped utility. Contact masking is a diagnostic of an input change, not a correction factor for the short task.

[Vogt-Lowell et al., March 23, 2026 preprint revision](https://arxiv.org/abs/2603.04648) study persistent sensor failures using temporal policies. Our experiment holds the feed-forward policy fixed at deployment. The contact ablation does not simulate stochastic drift.

---

## How local action sensitivity relates to return

Let π use all observations and π₀ mask measured contact forces. Define a finite-horizon action value under continuation π₀ with remaining time included in the state and zero value after termination. With the same start distribution and undiscounted returns, a telescoping identity gives

```
J(π) − J(π₀) =
Σₜ Eπ [ Qₜ⁰(sₜ,π(sₜ)) − Qₜ⁰(sₜ,π₀(sₜ)) ].
```

The second term equals the masked value at the current state. The first equals expected immediate reward plus the next masked value. Taking expectations along the full controller cancels successive values. Thus an action perturbation can change return in either direction, depending on which actions have positive advantage. Small root mean square action changes alone cannot certify small performance loss without a regularity bound on the action values. We do not estimate those counterfactual values or claim a new performance-difference theorem.

### Independent calibration replication

Use the 14 first-exchange pairs transferred from Hopper and Walker2d, with the same six calibration methods as A169.9. Each motor receives four calibration streams and two independent test streams. Compute the mean and worst-decile mean separately per price and test stream. Average over nominal and doubled tariffs, streams, blocks and counts before paired inference across the three motors. Triple-price stress reuses trajectories. Primary comparisons are J30 against H30, uniform and variance-only. Require positive lower bounds on both endpoints against all three. No end-to-end optimization of sensing and motor actions is tested.
