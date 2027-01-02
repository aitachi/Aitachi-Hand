## 6  How stable is a calibrated policy comparison?

A different experiment asks how often uncertainty about a calibration algorithm comes from its interaction with evaluation trajectories. On Hopper, Walker2d and Ant we freeze three motors each for PPO, SAC and TD3. A custom 16-step reward combines clipped forward speed, a survival penalty, actuation effort and an invoice. Velocity arrives a step late, with absent velocity replaced by the training mean. Ant contact inputs are zero. These are short sensing experiments, not benchmark locomotion scores.

### An independent calibration axis

For each eligible purchase count, the two candidates exchange the priority of one pair of stages, computed from the two other tasks. High and low priority buy with probabilities .9 and .1. Transpose both the random quote and order coin on the swapped pair. Counts and bills now agree path by path. The construction requires exchangeable quotes and a gate independent of their values. It does not apply to the price-dependent policies in Sections 3–5.

Each calibration stream selects a schedule by mean plus worst-decile return across two prices. Uniform uses 40 paired paths per count. J30 uses a 20-pair pilot and jackknife variability to allocate 30–60 total pairs per count at average 40 by dynamic programming. H30 changes only the variability estimate. A variance-only allocation is also retained. We simulate both candidates independently of selection.

### Variance decomposition

Let Dᵢ be a vector of signed differences between the calibration decisions of two methods. Gⱼ records test endpoint gaps for the same M motor–count indices. Each cell Yᵢⱼ = DᵢᵀGⱼ/M. Within each axis the draws are iid and the two axes independent. Dependence among coordinates is unrestricted. With μ and Σ denoting means and covariances,

```
a = μGᵀ ΣD μG / M²     b = μDᵀ ΣG μD / M²
h = tr(ΣD ΣG) / M²
Var(mean over C × T) = a/C + b/T + h/(CT).
```

Expand each factor into its mean and centered deviation. Conditioning on either axis shows the two linear and one bilinear term are pairwise uncorrelated. Only an identical row and column contribute to the residual covariance. For C = T = n, crossing removes h(1/n − 1/n²) versus a diagonal with the same physics. This is a specialization of product-form Monte Carlo. The estimand uses a finite test-block tail, which can be biased for population CVaR.

---

## 7  What should an extra simulation buy?

With cost c per calibration block, t per test block and budget B, let x = cC/B. Substitution into the variance gives A/x + F/(1−x), with A = ac/B + hct/B² and F = bt/B + hct/B². When both are positive the minimizing share is √A/(√A+√F), by differentiation. We enumerate exact feasible integer allocations. This optimum needs unknown population moments.

![Interaction and out-of-stream allocation tests](axes.png)

### A170.1 and A170.2

For three additional Ant PPO motors, twelve new calibration blocks of 60 pairs crossed with twelve independent 200-pair tests gave J30 minus uniform tail +.00285. There were 77 positive and 67 negative cells. Two-way bootstrap limits were −.00622 to +.01257. The six-comparison training-seed interval was −.00852 to +.01422. The empirical row, column and interaction shares were 40.2%, 2.8% and 57.0%. The corrected column component was negative, illustrating small-sample uncertainty.

Across the original nine motor cells we estimated the components from eight historical calibration and four historical test blocks per cell. With c = 60, t = 120 and B = 480, choose (2,3), (4,2) or (6,1) before fresh simulation. Evaluate against each new six-by-four empirical product law. This is a diagnostic under sampling with replacement. It does not repay the pilot expense.

Relative to (4,2), predicted allocation increased tail variance by 8.50% on average, with four improvements, two ties and three losses. The interaction changed no primary recommendation. In contrast, crossing the first four blocks reduced estimated variance by 24.82% relative to a diagonal. This is a precision gain for the contrast. Neither calculation changes deployed actions.
