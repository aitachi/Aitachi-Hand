# When Does Reinforcement Learning Overpay for Information?

## Decision-Aware Policy Optimization under Uncertain Dynamics

**Research manuscript · A169 · nineteen sequential simulation studies**

### Abstract

A sensor can improve physical control while reducing net return. We test how much of this gap is attributable to optimization, how a controller can learn when to buy a reading and how reference policies behave outside the training price range. We separate the effect of a known fee in an action-value critic from a randomized estimate of a delivered reading's benefit.

In fractional disturbance cancellation, increasing update density helped SAC, whereas the tested temperature contrast did not establish higher spending. Explicit fee subtraction aided one TD3 comparison but did not close the gap to a simple rule. On two paid-velocity stabilizers, a delivery-based actor penalty repeatedly beat standard SAC but lost to different elementary schedules. A stage-specific price threshold learned from randomized receipts improved mean net return over a budget-matched time and price search on both systems. The improvement depended on the extension of the comparator beyond training prices. On Pendulum, one observationally equivalent continuation accounted for about 78% of the apparent gain. The remaining differences were positive on both systems, but lower-decile returns were worse.

Across nine locomotion comparisons, no hybrid established a joint mean and tail win. With fixed grid support, one of four stabilizer settings passed both endpoints against both controls, at higher spending. After capping futile final purchases, transferred timing lost on both endpoints to two tuned rules on all 12 held-out Hopper PPO motors. The variance correction showed no reliable gain at a matched floor. An Ant PPO tail gain reversed on fresh test paths with unchanged calibration decisions.

### Contribution and limits

We link three questions formerly studied separately: the effective lifetime of a reading, its influence on learning, and the interpretation of comparator-dependent gains. The main result is a testable distinction between learning a useful value of information and beating a particular reference. We distinguish threshold learning from neural sensor training. All results are from simulation. This is a working paper without external replication or peer review.
