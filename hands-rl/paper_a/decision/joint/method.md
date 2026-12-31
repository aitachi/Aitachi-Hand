## Learning the value of sensing effort under hidden drift

**A165 · Paper A with decision optimization and a matched-budget audit**

How much of an unreliable reading should a controller buy? A binary order in A162 changed future variance directly. Here a continuous action buys a fraction of a noisy disturbance reading. The feedback law is fixed. Only effort is learned. This separates the cost of allocating information from learning motor dynamics. The learner is given neither simulator coefficients nor a regime label.

### Control model

Each of four stages exposes state x, volatility proxy v, warning w, price c, previous order and absolute x and v. Let z and e be independent standard normals. With independent innovation in v, the nominal mechanism is

```
v' = .70v + .65ξ      σ = .12 + .48|v|      ρ = .2 + .8w
y = ρz + √(1−ρ²)e     u = (1 + tanh h)/2
x' = clip(.65x + σ(z − u y), −4, 4)
loss = (x')² + c u
```

The action is chosen before the reading and does not observe z. A queued order pays now but uses the previous effort on today's signal. A low-quality signal is a separate test. During final training 25% of episodes queue orders. Per step, 20% reverse reliability and a disjoint 20% increase σ by 80%. Both arms see identical external draws. Returns sum four undiscounted negative losses. Training discounts by .97.

### A reference with privileged structure

Without clipping or delay, expected immediate loss conditional on x, v and w equals (.65x)² + σ²(1 − 2ρu + u²) + cu. Thus the one-step minimizer is clip(ρ − c/(2σ²), 0, 1). We compare two price multipliers, .50 and .32 in place of .50, selected on validation. This comparator knows nominal parameters. It is a diagnostic for the value of structural knowledge. Both neural methods must infer effects from experience. No global optimality is assumed under clipping, drift or delay.

---

## From observed losses to actor updates

For each batch, fit the realized next-state square by ridge regression with penalty 12. Features are 1, x², m, w, |v|, u, um, uw, umw, u² and u²m, where m = min(v²,6). Exponentially average coefficients with update fraction .15. Adding the known fee gives a local quadratic q(u) = A + Bu + Cu². Treat these coefficients as constants in policy gradients.

### Two interventions

1. For critic targets and PPO advantages, correct reward by .4 clip(loss − q(u), −4, 4)/(1 + 3E). The prediction uses previous batches. E is a running absolute prediction error with update fraction .1. The correction can introduce bias when the model is wrong.
2. Add an actor loss on the deterministic mean action. After the batch update, where C > .01, form b = clip(−B/(2C), 0, 1). Add .5 clip(q(u) − q(b), 0, 1)/(1 + E). Outside the gate use zero. The actor model includes current data. This is a local surrogate, not a cross-fitted estimate of long-run regret.

### Scope of the bound

For a true conditional stage loss f with uniform approximation error ε on [0,1], f(u) − min f ≤ q(u) − min q + 2ε. Apply the uniform bound once at u and once at the true minimizer. For convex q, the residual is C(u−b)² + (B+2Cb)(u−b), including the boundary term. This identity explains why a state-only intercept cancels. The guarantee concerns the **unclipped** surrogate in a single state. E does not certify ε. Neither clipping the penalty nor using a surrogate under hidden delays guarantees policy improvement.

### Risk

A stage excess penalty was screened and dropped. Validation uses mean return plus .1 times the mean of the lowest decile. The latter is also an independent test endpoint. The final objective has no formal CVaR constraint. Average conditional tails are distinct from the tail of a mixture.

---

## What the experiment can identify

### Selection and budgets

Use two hidden SiLU layers of 32 units, batched independent weights and custom CUDA Adam updates. Each fit receives 147 batches of 1024 four-step episodes (602,112 transitions). PPO uses three full-batch passes, GAE .95, clip .2 and fixed pre-squash standard deviation exp(−.65). SAC uses temperature .04 and learned scale. SAC and TD3 use twin critics, 16 batches of replay, four 2048-sample updates per collection and target mixing .025. TD3 delays actor updates by two. There are 441, 588 and 294 actor updates respectively. Equal interaction budgets do not imply equal computation or convergence.

Both neural arms independently choose between .0007 and .002 learning rates on 4,000 validation episodes per candidate. Evaluation uses 4,000 fresh paired episodes per regime. The baseline uses the same architecture, action, randomization, data budget and validation criterion. It has no learned loss correction or regret penalty. The added regression costs compute. Nineteen development rounds favored the proposed method in search opportunities. Matching final learning-rate grids cannot erase that asymmetry.

### Transfer and inference

The source, abrupt volatility shift, degraded signal, reversal and queued execution tests were seen during development. Two new equations increase persistence to .92 or transform x to clip(.85x+.12−.45σ|z|) before transition and charge .75 times squared negative inventory. They are stress tests in the same simulator. They do not constitute seven independent task families.

Thirty pairs per optimizer share environmental paths and exploration draws within each pair. Validation picks are made separately. Average the seven regime differences within a pair. Use two-sided paired t intervals at family error .05 across nine contrasts. A 20,000-resample percentile bootstrap is descriptive. No test episode is counted as a training seed. The local plan preceded the final run. This was not external preregistration.
