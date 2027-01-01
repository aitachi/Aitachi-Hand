## A169.5 · Transferring an ordering instead of a schedule

For a nominal price C let sⱼ = E[Bⱼ + Aⱼ − C − Kⱼ(C)] using the pooled A169.4 table. For the 15 useful stages, choose the k largest scores. This solves the linear surrogate max Σ xⱼsⱼ with binary x and Σ xⱼ = k, by exchanging any lower-scoring inclusion with a higher-scoring exclusion. It need not solve the Bellman recursion. Earlier readings affect later states and the return quantile.

### Testing the surrogate

Use .9 probability for promoted stages and .1 elsewhere. The expected order count is 1.6 + .8k. The early prefix promotes the first k stages. Couple iid quotes and coins by priority position so that both schedules at equal k have exactly the same orders in total and the same total bill. For either endpoint F and independently tuned counts r and p,

```
F(rank,r) − F(prefix,p)
= [F(rank,r) − F(prefix,r)] + [F(prefix,r) − F(prefix,p)].
```

The alternative path changes volume along the ranking first. Different timing effects imply interaction. Neither decomposition attributes the full difference from the price-dependent rotation to volume alone.

### Scope of prior rejection

[Yan et al., February 5, 2026 preprint](https://arxiv.org/abs/2602.05776) adapt transitions across domains. [Galesloot et al., May 11, 2026 preprint](https://arxiv.org/abs/2605.10293) study shielding for offline improvement. Here a separate validation screen can reject an entire transferred schedule. It provides no probability guarantee. We reuse 12 motors but draw fresh trajectories. All four families receive 16 choices with 100 nominal paths each. The screen uses 400 additional paths at each of two prices per candidate and motor.
