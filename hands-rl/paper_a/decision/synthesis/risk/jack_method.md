## A169.9 · A boundary correction for pilot variance

With 20 pilot paths only two returns determine the lower decile. A169.8 used a hinge at the second order statistic to allocate samples. Its strict deficit then depends on at most one return. We examine a delete-one alternative without changing the empirical policy objective.

### Exact centered pseudovalues

For n divisible by ten, write k=n/10 and let r₍ₗ₎ denote sorted returns. Let T be their mean plus the mean of the bottom k. After deleting a return, the lower tail covers k−0.1 observations. Give weight .9 to the last included order statistic. For pseudovalue Pᵢ=nT−(n−1)T₋ᵢ define

```
c = 0.1 r₍ₖ₎ + 0.9 r₍ₖ₊₁₎
zᵢ = rᵢ + 10 min(0, rᵢ − c)
Pᵢ − average(P) = zᵢ − average(z).
```

Deleting outside the bottom k leaves the tail numerator equal to its original sum less 0.1 r₍ₖ₎. Deleting inside instead removes rᵢ and adds 0.9 r₍ₖ₊₁₎. The numerator difference is c−rᵢ. Multiplying by (n−1)/(k−0.1)=10 and centering gives the identity, including ties. The sample variance of z divided by n is thus the delete-one variance estimate. For paired schedules and two tariffs, take the paired differences and average over tariffs before computing variance.

This concerns the variance proxy, not bias correction of the empirical tail. [Pérez Mendoza and Godin, October 24, 2026 preprint](https://arxiv.org/abs/2610.27214) model extreme losses using a tail distribution. Here no extrapolation beyond the sample is attempted.

---

## A spacing bound and a factorial test

Let H be the original contribution with hinge at r₍ₖ₎, and let J use c. For a single schedule at one price, the uncentered change is bounded by nine times the gap between r₍ₖ₊₁₎ and r₍ₖ₎ and affects at most k entries. Centering is an orthogonal projection. The reverse triangle inequality therefore gives

```
|sd(J) − sd(H)| ≤ 9 (r₍ₖ₊₁₎ − r₍ₖ₎) √[k/(n−1)].
```

For paired effects, sum the bounds over the two schedules and average over the tariffs. The correction vanishes at a tied boundary. Its effect on paired variance need not be positive because the covariance also changes. Direct deletion checked the identity and bound on 5,000 paired arrays, including rounded values, constants and identical schedules.

### What is held fixed?

A fresh simulation bank uses 27 frozen motors, 95 stage exchanges, four pilot streams and one independent test stream. The pilot remains 20 pairs. H20 and J20 allow a final allocation of 20 to 60 pairs. H30 and J30 raise the minimum to 30. The minimum raises the smallest final tail count to three but leaves pilot precision unchanged. The A169.8 normal objective and dynamic program are unchanged apart from the allowed allocations and the variance input.

Uniform and variance-only controls use the same budget of 40 pairs on average within each motor. All policies choose using empirical means and lower deciles from their allocated prefixes. For each of nine cells compare J30 against uniform, variance-only and H20. Average nominal and doubled-price effects over counts and calibration blocks within motor before inference. Triple price is diagnostic. No trajectories from A169.8 are used for this comparison.
