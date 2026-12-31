## What would count as overpayment?

An agent pays a fee C and incurs a non-fee loss L. Define J = −E[L+C] and use a fixed reference r with the same action privileges. Extra spending ΔC = E[Cπ−Cr] buys a non-fee gain G = E[Lr−Lπ]. The net shortfall O = ΔC−G = Jr−Jπ is an accounting identity. We call a policy an overpayer relative to r if both ΔC and O are positive. If G is negative the policy also controls worse. This diagnostic depends on the chosen reference and its tuning budget. It is not a new information-theoretic quantity.

### Three empirical questions

1. Does entropy cause excessive buying, or do sparse gradient updates leave an undertrained comparator?
2. Does learning the full action value waste capacity on a known fee, and can a decision penalty close the gap to a simple rule?
3. If the controller receives a sensor reading only after a randomized purchase, can observed delivery identify where that reading is worth its price?

### Earlier evidence and scope

The earlier A157 policy saved 82.72% of readings relative to a fixed early purchase but beat a matched greedy comparator in only 6 of 30 draws. In A159, adding refusal to the comparator reduced the mean advantage to .000341 with a negative adjusted lower bound. A161 found a tracking gain without ever selecting the proposed critic. These checks motivated a separation between algorithm changes and selection budgets. Their outcomes are not pooled with the new draws.

Related work addresses [costly observations](https://arxiv.org/abs/2005.12697), [active measuring](https://arxiv.org/abs/2303.08271) and [residual control](https://arxiv.org/abs/1812.03201). Our empirical question concerns the gap between within-optimizer gains and performance against a simpler purchasing rule. We claim neither priority for active sensing nor a general solution of a partially observed control problem.

---

## Two mechanisms behind the same bill

### A boundary effect in a one-stage model

For x′ = ax + σ(z − uy), suppose z and y are zero-mean, unit-variance, correlated innovations with correlation ρ, and u lies in [0,1]. Ignoring clipping, the expected loss E[x′² + cu] is a constant plus σ²(u−m)², where m = ρ − c/(2σ²). The risk-neutral optimum is m clipped to [0,1]. This is a one-stage model of effort in a fixed feedback law.

**Proposition.** If σ > 0 and m ≤ 0, the entropy-regularized optimum over continuous densities has expected spending strictly increasing with positive temperature α for c > 0. When m ≥ 1 it decreases for c > 0.

**Argument.** Write f(u) = σ²(u−m)². The minimizer of E[f] − αH is proportional to exp(−f/α), by nonnegativity of KL divergence from that density. Differentiating the normalized integral on the compact interval yields

```
d Eα[cu] / dα = c Covα(u, f(u)) / α².
```

For independent U,V, twice the covariance is E[(U−V)(f(U)−f(V))]. The sign is strict by monotonicity on the interval and positive density. In the first case every positive temperature incurs a strictly positive expected loss gap to zero effort. In the second, the unconstrained condition may be physically unattainable for positive prices and correlation bounded by one. It describes the general quadratic boundary.

### Why extrapolation is dangerous

The theorem concerns samples from a Gibbs density. A trained SAC network need not represent this density. Our main evaluations execute the squashed location without exploration. Distribution shift, long-horizon effects, clipping, and optimizer error separate the two estimands. A change in deterministic test spending is not a direct test of the proposition.

---

## Estimating control benefit without paying twice

### Known fee subtraction

For off-policy methods with scalar squashed action a, let u = (1+a)/2. Compare a net critic with Qθ(s,a) = Fθ(s,a) − c(s)u. Use Qθ everywhere, including the actor gradient and target bootstrap. The observed reward already includes the realized fee. In the temporal-difference residual the immediate fee cancels exactly against the subtraction on the prediction side. The continuation still contains future fees. At fixed state, ∂Q/∂a = ∂F/∂a − c/2. No fee is deducted twice. This changes the parameterization and gradient inductive bias, not the underlying objective.

### Learning from actual receipt

In a separate setting let p be the purchase probability and D a Bernoulli draw made after p. Let Y be discounted loss to go excluding the current fee but including later purchases. Conditional on the recorded history and p, let B = E[Y | D=0] − E[Y | D=1]. The assignment coin is independent of potential trajectories given this history. Therefore

```
E[(p−D)Y | history,p] = p(1−p) B.
```

Expanding the two outcomes proves the identity. We regress this score onto ten visible features φ by solving (Σ p(1−p) φφᵀ + 4I)β = Σ φ(p−D)Y. Use live rows with .05 < p < .95. Smooth batch coefficients with weight .1 after initialization. Fit on current rollouts and freeze the estimate during actor updates.

The auxiliary objective subtracts λ times the mean of pθ clip(φᵀβ−c, −.3, .3), where pθ uses the deterministic actor output. We compare λ = 0, .25 and 1. The fee is subtracted from estimated benefit, not from the logged reward again. This penalty changes the gradient. It is a biased surrogate. Previous orders enter future observations, so the receipt contrast need not equal the full derivative with respect to p. This distinction limits any policy-improvement claim. See also [residualized effect estimation](https://arxiv.org/abs/1712.04912).
