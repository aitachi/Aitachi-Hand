## A166 · Does the SAC actor need reward correction?

The previous sensing experiment combined two interventions. To distinguish them, we reran the same four-stage simulator on fresh training draws. The action buys a fraction u of a noisy reading for a fixed disturbance controller. The observation includes the system state, volatility proxy, warning, price and previous effort. We evaluate net return after fees.

### Mechanism

Fit q(u) = A + Bu + Cu² from logged transitions using ridge regression on state and action features. Let E denote a running mean absolute error. The reward intervention adds .4 clip(loss − q(u), −4, 4)/(1 + 3E) to the training reward using previous coefficients. The actor intervention adds a local regret penalty to the SAC actor loss at the deterministic mean action, using the latest coefficients.

```
b = clip(−B / (2C), 0, 1)  for C > .01
penalty = .5 clip(q(u) − q(b), 0, 1) / (1 + E)
```

Outside the curvature gate the penalty is zero. With an interior minimum the unclipped gap is C(u−b)². At a boundary it also contains (B+2Cb)(u−b). This penalty favors consequential changes in effort. A local quadratic need not capture the delayed value of sensing.

### Matched factorial experiment

Cross both switches at a fixed learning rate .002. Each arm fits the local model to its own experience. The switches govern its use. Ten matched initializations share external noise, initial parameters and replay indices within each block. Each fit gets 602,112 steps and 588 actor updates. Both critics use a shared target with entropy coefficient .04. We use all final actors without validation selection. The earlier two-rate comparison remains separate.

The CPU run used two threads because four GPUs were occupied. This is one vectorized run with distinct draws from generator seed 3166911. All seven regimes are reused. No original policies, trajectories or test outcomes enter the estimates.
