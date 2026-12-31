## A167 · Does the actor penalty help a signal prior?

A166 found a large fee gap against a rule that uses warning w and volatility proxy v. We now cross a signal-dependent offset with the actor penalty. This changes the factor under test. The reward correction used in A166 is disabled throughout. The four neural arms are plain SAC, penalty only, prior only and both.

### Action parameterization

Set p = clip(.5 |v| w, .03, .97). For offset indicator I and standard Gaussian noise e, let the purchased effort be

```
h = μθ(s) + I atanh(2p−1) + σθ(s)e
u = (1 + tanh h)/2
```

A zero mean residual with noise disabled reproduces the clipped prior. The learned residual may move effort anywhere inside the same interval. The entropy calculation uses the shifted squashed sample. The offset is fixed given the observation, so no new Jacobian factor is required. The A166 actor penalty uses the shifted deterministic action. No hidden dynamics coefficients enter the prior.

### Equal validation count

Use two learning rates per neural cell (.0007 and .002) and two coefficients per rule family (k = .5 or 1 in clip(k |v| w, 0, 1)). Choose the higher mean plus .1 times lower-decile mean on 4,000 nominal validation paths per candidate and draw. The historical choice of offset is a development advantage. Matching the number of validation candidates does not equalize compute.

Twenty fresh paired draws share external noise, initial weights and replay indices within each draw. Each of 160 actors gets 602,112 transitions. Seven previously examined regimes each get 4,000 fresh paths. The six contrasts were fixed locally before training. We average regimes within each draw except for the designated degraded-signal contrast, then use paired t intervals with Bonferroni family error .05. The same equations limit transfer claims.

---

## Positive interaction with a negative policy comparison

| Net contrast | Estimate | Adjusted interval |
|---|---:|---:|
| Penalty vs plain | .10692 | [.05564, .15820] |
| Both vs prior | .15925 | [.11844, .20005] |
| Both vs penalty | .03955 | [−.00188, .08097] |
| Both vs rule | −.24184 | [−.30388, −.17980] |
| Interaction | .05232 | [.01799, .08666] |
| Degraded signal, both vs rule | −.67178 | [−.81433, −.52923] |

The actor penalty benefited the prior condition more than plain SAC. This difference of effects is positive even though adding the prior to an already penalized actor has an uncertain benefit. At the lower fixed learning rate this latter contrast was −.18430, versus +.05136 at the higher rate. These fixed-rate checks are descriptive.

![Training expenditure by cell](priorfees.png)

At rate .002, exploratory fees in the combined arm rose from .209 in the initial batch to .528 in the last. This observation alone does not identify the cause. On test paths the combined arm spent .36239 more than the rule and saved only .12055 in non-fee loss. It lost on all 20 paired averages. In the degraded regime even non-fee loss increased by .29323. The next test should independently vary residual constraints and entropy strength.
