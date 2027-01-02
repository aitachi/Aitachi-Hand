# When Does Reinforcement Learning Overpay for Information?

## Decision-aware measurement under uncertain dynamics

**Research manuscript · A171 · Simulation study**

### Abstract

A measurement is valuable only relative to what a controller can infer for free. We learn when to pay for velocity and test whether free observations can replace it.

We estimate a price-dependent action advantage by forcing both decisions on matched simulator draws. A terminal hinge accounts for fees that move trajectories into the worst decile. We average the advantage curves before solving for the purchase threshold. A local error bound connects estimation accuracy to excess loss. On two short stabilizers, at two delivery delays and 60 independent training draws per cell, the angle-aware version improves both mean and worst-decile net return over a calibrated cutoff grid. All 16 lower-decile comparisons with four references pass simultaneous inference. The grid comparison costs more in fees, and the improvement over risk-neutral learning can reverse in the mean.

Two challenges limit this result. Lower gravity reverses one tail gain. More fundamentally, in noiseless simulation an observer can recover velocity after one paid reading. With that extra privilege a simple controller beats the learned gate on both endpoints. Adding an unpredictable innovation restores a reason to measure but yields opposite mean and tail preferences in CartPole. An auxiliary locomotion study separates calibration uncertainty from evaluation variability across PPO, SAC and TD3 motors.

### 1  Questions and scope

For net return R = −L − C with physical loss L and bill C, define overpayment relative to a reference as a higher expected bill and lower expected net return. We test how much protection risk weighting supplies against strong alternatives.

We separate learning (Sections 2–5), evaluation (6–7), and interface tests (8–19). On frozen Ant motors, local calibration improves both online endpoints over source transfer in three of four cells but fails to repay its cost over 200 starts. Holding tail membership fixed reverses six of twelve estimated signs. With three other PPO motors, reserving confirmation samples reduces orders, yet no adjusted comparison establishes an improvement over free refusal.
