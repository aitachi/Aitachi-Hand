## 16  How much is local calibration worth?

The Walker2d rule often purchased despite the right to refuse. A171.3 keeps the score in Section 14 and asks whether tuning the decision threshold on a new motor repays its own bill. Ant uses 13 free positions without horizontal root translations. Contact inputs are fixed at zero. An observer predicts 14 velocities from consecutive frames and the previous action. A single order replaces the estimate immediately or informs a predictor one stage later. Receipts expire after use. We use the 16-stage score in Section 6, with optional independent Gaussian shocks of standard deviation .40 on eight hinge rates before stages 1–15.

### Selection and the cost of changing the tail

Let X be net return without an order and G the matched gain of a rule. For integrable returns define C as the lower tenth mean. The risk envelope gives

```
C(X) = min E[wX]  over  0 ≤ w ≤ 10, E[w] = 1.
C(G) ≤ C(X+G) − C(X) ≤ E[wₓ G],  wₓ minimizes E[wX].
```

The first inequality minimizes the two terms separately. The second evaluates the new policy at the old minimizer. With Y = X+G and lower quantile q of Y, the overstatement equals E[(wₓ−wᵧ)(Y−q)] since both weights integrate to one. Only changes in tail membership matter away from ties. For groups of mass .1, .1 and .8 take X = (0,1,10) and G = (2,−3,0). The old tail suggests +2, yet its replacement gives −2. We therefore rerank complete returns for each candidate, maximizing the smaller of mean and tail improvement over refusal. Refusal wins ties at zero. This is finite selection over policies proposed by a surrogate Bellman recursion. It does not solve dynamic CVaR control.

### A testable deployment boundary

For m = 16 or 15 eligible times, compare m first-crossing thresholds plus refusal with m fixed times plus refusal. Thresholds are zero and the m−1 interior quantiles at multiples of 1/m of the maximum predicted advantage per source path. Both menus use the same 60 local calibration starts with all counterfactual orders. Against a rule with no local cost, let d be the smaller online endpoint gain. Charging c for each order shifts both gains by exactly −60mc/V at deployment volume V. Strict joint benefit requires d > 0 and V > 60mc/d. The charge cancels against an equally billed grid. This boundary holds for a fixed rule and an additive, uniformly amortized bill. It excludes compute and source data costs.
