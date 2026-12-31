## Effort control: the cost of too few updates

In the four-stage A165 environment, a fractional reading offsets a disturbance through a fixed feedback law. Nominal volatility is .12+.48|v| and conditional signal correlation is .2+.8w. The simulator also tests abrupt volatility, degraded signals, reversed warnings, delayed effort, higher persistence and asymmetric inventory cost. These are seven regimes of one model. A previously tested rule clips .5|v|w to [0,1].

### R1 · Temperature and update density

Train 160 SAC networks with an actor penalty fixed at .5 and learning rate .002. Use ten paired draws at each of eight temperatures for each density. The two budgets share initial weights, environment paths and the first four update draws per collection. Scores use 2,000 deterministic-policy episodes per condition. Raising temperature from .005 to .04 changed fees by +.00383 [−.06267, .07033] at four updates and −.07592 [−.30134, .14951] at twelve. Neither supports a universal increase.

![Temperature and deployment price](temperature.png)

At α=.04, raising critic updates from 588 to 1,764 per fit gained .15104 [.06006, .24203] across ten pairs. The density-by-temperature interval included zero. All sixteen neural sample means were below the fixed rule. Price was varied only at deployment in the right panel. The lowest two prices extrapolate beyond the training range. More updates cost more compute.

---

## Separating the fee in twin critics

### R2 · Factorial replication with fresh draws

For each of SAC and TD3, cross fee separation with a local actor penalty. All cells use twelve critic updates per batch and 20 paired draws. Two learning rates (.0007, .002) per cell compete on nominal validation. The rule chooses k in {.5,1} for clip(k|v|w,0,1). Validate each candidate on 3,000 paths and test on 3,000 new paths per regime. The actor penalty follows A166: fit a quadratic in effort, gate positive curvature above .01 and penalize estimated regret with weight .5 divided by one plus recent error.

| Change in mean net return | SAC | TD3 |
|---|---|---|
| Separate fee vs plain | .00434 [−.00802, .01671] | .02769 [−.00117, .05655] |
| Add separation to penalty | .00241 [−.00696, .01178] | .02244 [.00500, .03988] |
| Both vs rule | −.11155 [−.12992, −.09318] | −.11334 [−.13569, −.09099] |

### Decomposition

Both combined variants lost to the rule in every paired average. SAC spent .24805 more to save .13650 in non-fee cost. TD3 spent .23487 more to save .12153. Their worst-decile returns were descriptively better by .17502 and .09018. Optimizing net return and protecting the lower tail can select different policies.

This is evidence of overpayment relative to a particular rule. Fee separation helps TD3 under one configuration. We did not establish a difference between optimizer effects merely because only one interval excluded zero. PPO uses a state-value baseline; this action-value substitution was not applied to it.

---

## Moving to a sensor that can actually be withheld

R3 and R4 use the equations of Gymnasium Pendulum-v1 and CartPole-v1. We changed the starts, feedback, costs and horizon to study measurement. These results do not report the original benchmark scores. A fresh policy is trained on each system. No weights transfer between systems.

### Observation contract

Before ordering, the network sees four times cart position and its magnitude (zero for Pendulum), three times pole angle and its magnitude, previous order probability, current price and remaining horizon fraction. It sees no velocities or current receipt. A fresh independent coin grants the fixed controller current velocity with probability p. It pays the fee only upon delivery. The order affects future decisions through the recorded probability. Past receipts are not explicitly stored.

The horizon is 16. Angles and velocities start uniformly on symmetric intervals. Pendulum uses radii .3 and 1. Command torque is clipped to ±2 from −6θ−2Dω. Loss is wrapped angle squared plus .1ω² and .001 torque squared before transition. Cart starts with position, speed and angle radii .05 and angular speed radius .65. Choose right when θ+.22Dω+.015x+.025Dv>0. Post-step loss is 8θ²+.02ω²+.02x². Subsequent failed slots cost one, with no fee. These slots count toward the fixed budget.

Price is uniform on [.01,.10]. Test regimes are nominal, double price and 1.6 times the initial angular speed range. The common controller has no learned motor action. Gymnasium 1.4.0 one-step comparisons against 2,000 states per system bounded observed CUDA errors by 3.0×10⁻⁶ and 2.0×10⁻⁷. This checks transitions and the Pendulum base cost, not the value of the new objective.
