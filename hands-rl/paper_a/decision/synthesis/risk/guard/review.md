## A170.6 review | Projection fails as a universal safeguard

The excluded first attempt failed to update the loss quantile. Its outputs in guard_invalid have no role in this analysis. After repair, both λ=.25 and λ=0 exactly reproduced all A170.5 delayed CartPole block-zero thresholds and training traces on matched streams. Eight fresh blocks passed all displacement, seed and deployment checks.

Against neutral, Pendulum passed the mean floor and tail test at both latencies. CartPole failed both screens at both latencies. In delayed CartPole mean improved by .00284 relative to λ=.25, while the lower decile fell .04220. Against λ=.08 the same cell lost .01180 in the tail and did not establish a mean benefit. An exact one-coordinate mean regret bound did not provide the desired joint control. Reject uniform projection and keep λ=.25 as a test candidate for tail gains only. Freeze A170.5 choices for an independent dynamics challenge.
