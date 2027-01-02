## 12  A budget test with a shared observer

A171.1 takes the preceding counterexample into Hopper-v5 physics. The frozen motor sees five free positions, omitting horizontal root position. We learn a ridge predictor of six clipped velocities from current and previous positions, their differences, previous command and a first-stage flag. A second predictor may also use a paid velocity from one stage earlier. Immediate delivery reveals velocity directly. Every schedule has these same rights. At each new stage we optionally perturb three leg velocities after integration with independent Gaussian noise of standard deviation .20 rad/s. Rewards follow Section 6. This 16-step protocol differs from the standard benchmark.

### What is a remaining reading worth?

Let a(q,v) be the fixed motor, v the true clipped velocity, and u and w the free and paid estimates. Predict the reduction in squared motor error

```
Z = ‖a(q,u) − a(q,v)‖² − ‖a(q,w) − a(q,v)‖².
```

For a lag, evaluate this label at the next teacher step, but predict it from pre-order features only. Fit by ridge with feature magnitudes and stage indicators. The ablation substitutes squared velocity error. For k remaining readings and stage-specific score distribution Sₜ, set Wₜ(0)=0 and

```
Wₜ(k) = E max{ Wₜ₊₁(k), Sₜ + Wₜ₊₁(k−1) }.
```

Force an order if all remaining eligible slots are needed. Otherwise buy when the predicted gain exceeds the continuation difference. This recursion is exact for independent exogenous scores and additive rewards. Real purchases change future states, and action fidelity is a surrogate. If the approximated difference between ordering and waiting is uniformly within ε of the true optimal action gap on a sufficient history including the quota, a wrong choice loses at most ε in one-step optimal value. Telescoping over the horizon gives at most 16ε expected loss. We have no estimate of this ε or corresponding tail certificate.

Nine source policies span PPO, SAC and TD3. Per motor use 320 training starts for imputation, 120 for action labels and 100 for grid validation per condition. The teacher randomly uses full or zero velocity. Fit each condition separately. Baselines additionally evaluate 16 schedules per validation start. Twelve previously archived PPO motors are excluded from all fitting and selection. They have appeared in earlier work. No motor is retrained.
