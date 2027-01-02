# When Does Reinforcement Learning Overpay for Information?

## Decision-aware measurement under uncertain dynamics

**Research manuscript · A170 · Simulation study**

### Abstract

Knowing the value of a reading requires specifying what the controller can infer without buying it. We study two distinct decisions. Within a fixed motor interface we learn when to pay for velocity. Outside that interface we ask how much a controller can reconstruct from free observations.

We estimate a price-dependent action advantage by forcing both decisions on matched simulator draws. A terminal hinge accounts for fees that move trajectories into the worst decile. We average the advantage curves before solving for the purchase threshold. A local error bound connects estimation accuracy to excess loss. On two short stabilizers, at two delivery delays and 60 independent training draws per cell, the angle-aware version improves both mean and worst-decile net return over a calibrated cutoff grid. All 16 lower-decile comparisons with four references pass simultaneous inference. The grid comparison costs more in fees, and the improvement over risk-neutral learning can reverse in the mean.

Two challenges limit this result. Lower gravity reverses one tail gain. More fundamentally, in noiseless simulation an observer can recover velocity after one paid reading. With that extra privilege a simple controller beats the learned gate on both endpoints. Adding an unpredictable innovation restores a reason to measure but yields opposite mean and tail preferences in CartPole. An auxiliary locomotion study separates calibration uncertainty from evaluation variability across PPO, SAC and TD3 motors.

### 1  Questions and scope

For net return R = −L − C with physical loss L and bill C, call a policy an overpayer relative to a specified reference when its expected bill rises and its expected net return falls. A higher bill can instead finance a genuine performance gain. We ask when risk weighting protects bad outcomes, how much of this effect survives strong comparison policies, and when a measurement supplies genuinely new information.

This is a working paper. Sections 2–5 report learning, 6–7 address evaluation, and 8–11 examine failed remedies and the information interface. The companion archive contains the 19 preceding studies. The primary learning experiments use simulator-based policy improvement with fixed motors, with no claim of an optimizer change to all three locomotion algorithms.
