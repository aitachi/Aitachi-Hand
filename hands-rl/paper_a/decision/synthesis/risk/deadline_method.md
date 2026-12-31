## A169.4 · The purchase deadline

Suppose a paid reading ordered at stage t arrives after d decisions, with t+d ≥ H. Suppose it cannot affect actions or physical outcomes before termination and has no residual value. Couple two policies using the same uniform coin and all earlier actions. Let one replace the last purchase probability p by the admissible floor p₀. For nonnegative price c, the paired return increment is

```
R′ − R = c 1{p₀ ≤ U < p} ≥ 0.
E[R′ − R | c,p] = c(p−p₀).
```

Both expected return and lower-tail mean are monotone under this ordering. Equivalently, the terminal Bellman continuation is independent of the receipt and the hinge-adjusted loss is nondecreasing in the bill. This proves weak dominance for a known deadline only. Same-step utility, carryover to another episode or a terminal estimation bonus can invalidate the coupling.

### Why test transfer separately?

[Laouar et al., April 1, 2026 preprint](https://arxiv.org/abs/2604.01434) use information value to economize on planning branches. [Zaccaria et al., October 15, 2026 preprint](https://arxiv.org/abs/2610.21548) analyze constrained partially observed learning with finite memory. Our calculation concerns a paid physical observation with fixed latency. It supplies no general learning guarantee.

We average the three Hopper PPO risk tables before transfer to 12 different archived DVA motors (38110–38121). These were held out from A169.1–3, but used in earlier work. No neural weights change. For each motor choose separately among 16 table rotations, 16 prefix lengths or 16 price ceilings by mean plus lower-decile return on 100 common nominal paths per option. Each family caps the terminal probability at .1. Search slots match. Prior learning costs and realized bills differ.
