## A169.10 · Does the variance correction replicate?

The apparent advantage of J30 in A169.9 combined a change in pilot variance estimation with a higher minimum. To isolate the variance input, we compare J30 with H30. Both require 30 to 60 paired paths per stage count and exactly 40 on average within each motor. We also retain uniform and variance-only controls.

### Matched controllers

We use archived DVA Hopper PPO training seeds 38110–38121, disjoint from the three used for Hopper in A169.9. These checkpoints had prior research uses. Each seed supplies a plain motor and a motor trained with a reweighted critic loss. The latter normalizes weights proportional to 1 + .35 z exp(1−z), where z is absolute error divided by its batch average. We verify 600,064 historical steps per motor and 7,032 loss-adapter calls in each weighted run. No weights are updated here.

We reuse 14 first exchanges from Walker2d and Ant source tables. Every pair has equal measured costs on each path. Both motor variants see the same new initial conditions, coins and prices. Four calibration blocks of 60 pairs and two independent test streams of 200 pairs per count yield 161,280 calibration and 268,800 test trajectories. Repricing adds no independent trajectories. Average profile-specific lower deciles separately for each test stream.

### Replication unit

A seed is one cluster. Average the two variants within seed and use the paired difference of effects to examine interaction. Never count 24 motors or 1,344 calibration choices as independent training seeds. [Li et al., October 6, 2026 preprint](https://arxiv.org/abs/2610.09218) use staged evaluation during algorithm search. Our rule is fixed before replication. [Sakib, September 21, 2026 preprint](https://arxiv.org/abs/2609.24144) studies noise pairing in language agents. Here we pair simulator randomness to isolate decision differences.
