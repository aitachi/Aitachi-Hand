## Three MuJoCo locomotion systems

We use Gymnasium 1.2.3 and MuJoCo 3.3.7 models for Hopper-v5, Walker2d-v5 and Ant-v5. Twenty-seven fixed motor controllers come from A159, one per system, algorithm and seed (38100–38102). We train 27 new sensor policies. The motor weights do not change. No transfer of actors across systems is tested.

### Information and action contract

A purchase reveals current velocities to the motor network, otherwise their normalized values are zero. Ant contact inputs are fixed at physical zero. Positions are always available. The measurement network receives the first two position features after removing root translations, their vector norm and mean absolute value, squared first coordinate, price and remaining horizon fraction. It does not see velocity. The actor issues effort u in [0,1] with receipt probability .1+.8u. A receipt, not a request, triggers the fee. Prices are uniform on [.01,.18] during training.

Each decision advances four physics frames on Hopper and Walker2d, five on Ant. All 16 decisions advance physics even in unhealthy states. Utility is a quarter of forward speed clipped to [−4,4], less .01 times mean squared motor action, .5 per unhealthy state and the realized fee. Thus this short sensor benchmark differs from the standard return and termination rules. It does not measure learned gait quality. We verified 270 one-step transitions against the corresponding Gymnasium systems from matched states and actions.

### Collection

Each fresh sensor actor gets 602,112 decisions (147 batches of 256 trajectories), with three matched draws per system and algorithm. The actor and critic networks use two 32-unit SiLU layers. Learning rate is .002. PPO uses 441 full-batch passes. SAC has 588 actor updates; TD3 has 294. Standard neural learners optimize discounted reward (.97). A separate stage calibration uses complete undiscounted episodes. This is a deployment test on the same trained actors, not a separate risk-sensitive motor optimizer.

---

## What the risk comparison holds fixed

At each stage, mix 25% neural effort and 75% binary recommendation before the common probability map. The mean recommendation uses B>c. The risk recommendation uses positive G with λ=.5 and β=.1. Both use the same historical training paths, with stage-specific but state-marginal estimates. Quantile and threshold do not adapt during testing. No policy receives a free current velocity. We retain the original actor as a descriptive check.

### Comparators and uncertainty

For each trained pair, a rule family chooses never, always, first eight decisions or price below .095 on 200 nominal validation paths. Selection maximizes the average of the mean and the lower-decile mean. The rule receives additional validation choices. Fixed rule recommendations are subject to the same probability map. Draw 400 common episodes each at original, double and triple price, report mean and the average of the lowest 40 returns separately in each regime, then average these numbers. The resulting tail statistic differs from the CVaR of the pooled mixture.

Two-sided paired t intervals use three draws per cell and a Bonferroni family of 36 contrasts. A cell wins only if both endpoints improve over both the mean hybrid and the selected rule. Episode-level resampling cannot manufacture new training seeds. With two degrees of freedom the intervals are extremely sensitive to the assumptions. A directional count is not a claim of statistical superiority.

### Why price shift matters

A training-time cap and an unlimited purchase rule can be observationally identical up to the training ceiling. We keep fee inputs untruncated during deployment. The later grid experiment also decouples grid design from price support. This diagnostic differs from [Shen et al., ICML 2026](https://proceedings.mlr.press/v306/shen26m.html), which addresses out-of-distribution action evaluation in offline learning. The [December 2026 GIRO preprint](https://arxiv.org/abs/2612.31814) studies uncertainty in learned transitions. Our price shifts leave simulator equations fixed.
