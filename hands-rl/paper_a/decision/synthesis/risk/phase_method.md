## A169.3 · Can timing help at exactly matched expenditure?

Recent peer-reviewed work studies delayed adverse effects of measuring [Gao et al., AISTATS, May 2026](https://proceedings.mlr.press/v300/gao26d.html) and model-based policies for random observation delays [Karamzade et al., L4DC, June 2026](https://proceedings.mlr.press/v331/karamzade26a.html). We isolate the effect of reordering purchases. We assume known fixed latency and do not estimate a latent dynamics model.

### Coupling argument

Remove the state-dependent neural component in all arms. At stage j the A169.1 risk table maps quote C to a delivery probability pⱼ(C) of .1 or .9. For independent uniform coins U, let Dⱼ = 1[Uⱼ < pⱼ(Cⱼ)]. Rotate the schedule and its paired quote and coin by k positions. Using i = (j−k) mod 16 gives

```
D′ⱼ = 1[Uᵢ < pᵢ(Cᵢ)] = Dᵢ
Σⱼ C′ⱼ D′ⱼ = Σᵢ Cᵢ Dᵢ.
```

Validation picks k independently of the test stream. Exchangeability preserves the quote and coin law. Every paired difference in mean net return is therefore a physical utility difference. Lower-tail memberships can still change across policies, so the same cancellation need not hold for the difference of tail means. The coupling fails for endogenous prices, early stopping or purchases conditioned on physical history.

### Sensor delay

Each purchase costs its current price. At one-step delay the motor uses current positions and the previous reading if available. The first decision has no reading and a final order is wasted. For fixed continuation and nonnegative fees a terminal order has no physical benefit, so an unrestricted optimal policy would minimize its probability. Rotation alone cannot generally eliminate this waste.
