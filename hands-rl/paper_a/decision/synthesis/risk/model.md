## A169 · Pricing a measurement in the loss tail

An increase in average return need not protect bad trajectories. For episode loss L and tail mass β=.10, use the upper tail of losses, equivalently the negative lower tail of returns. Our objective mixes mean loss and static CVaR with weight λ.

```
Jλ(π) = minη E[(1−λ)L + λ{η + (L−η)₊ / β}].
Φη(z) = (1−λ)z + λ(z−η)₊ / β.
```

### A finite-horizon Bellman identity

For fixed η, let z track cumulative undiscounted loss and h the observation history. Put V_H(h,z)=0 and write ℓ for the next loss, including billed delivery. Then

```
V_t(h,z) = min_a E[ Φη(z+ℓ) − Φη(z)
                    + V_{t+1}(h′,z+ℓ) | h,z,a ].
```

Summing increments recovers Φη(L)−Φη(0). For a controller observing the augmented history the initial objective adds back Φη(0)+λη before minimization over η. Under partial observability the recursion requires a sufficient history or belief. Static CVaR is not obtained by applying a new CVaR to every one-step target. In particular, this identity is not a guarantee about an unaugmented neural critic.

### Relation to recent work

[Muni et al., ICML 2026](https://proceedings.mlr.press/v306/muni26a.html) develop a dense, contractive operator for static CVaR. [Predictive CVaR Q-learning, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a42c1a3dfbd802c699ab04322249b495-Abstract-Conference.html) derives a predictive tail recursion. Our finite-horizon telescoping argument is elementary. We use it to isolate how paying for a reading moves an episode across a loss threshold. We do not reproduce either paper's optimality guarantees.

---

## The fee can move a path into the tail

Let X₀ and X₁ denote total losses under no receipt and receipt, removing only the current fee. Both include the past and later charges. Hold future behavior and η fixed. The current quote c is independent of potential losses before the order. Define B = E[X₀−X₁], A = E[(X₀−η)₊−(X₁−η)₊]/β. The savings from delivery are

```
Gλ(c) = (1−λ)(B−c) + λ(A−Kη(c))
Kη(c) = E[(X₁+c−η)₊−(X₁−η)₊]/β
      = ∫₀ᶜ Pr(X₁ > η−s) ds / β.
```

The last equality integrates a hinge derivative, including mass at the boundary via one-sided derivatives. K is convex, nondecreasing and 1/β-Lipschitz. The risk charge includes paths newly crossing η, which a fixed surcharge based on initial tail membership misses. For λ<1 the gain decreases at least as fast as 1−λ. If gain estimates are uniformly accurate to ε, any clipped zero-crossing threshold differs from the true threshold by at most ε/(1−λ) on a shared price interval. This follows by comparing the sign at points farther than that distance. We have not certified ε for the fitted policies.

### Estimation and limitations

We estimate B and A using (p−D)/[p(1−p)] times centered outcomes with delivery probability p and indicator D. Estimate K from delivered trajectories weighted by D/p on 55 equally spaced prices from 0 to .54. Linear interpolation of an exact convex curve overestimates it; population interpolation error is at most .01/(4β) by the hinge form. This bound does not cover sampling error. Use the first 4,096 paths of the last 80 collections for η and centering, then 16,384 for effects. Coefficients pool stages separately over a changing training policy. The deployment rule is a surrogate, not a solution of the augmented Bellman equation.
