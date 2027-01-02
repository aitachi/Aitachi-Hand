## 20  Interpretation and relation to prior work

Active sensing with paid observations and a state estimator predates this study [1]. Delayed consequences have a formal treatment in active measuring [2]. Our delivery lag differs from a generic delayed negative effect. Rollout action comparisons [3], static CVaR Bellman methods [4] and product-form estimators [5] are established. Recent work on tail-influence sampling [6] addresses evaluation of a fixed policy. Our distinction is the surrounding calibration decision, which may itself change when the simulated paths change.

Cooperative agents already separate actions and sensing [9]. Resource-constrained arm selection [10] and selection under drift [11] address different sampling models. Our calibration draws are stationary. Better calibration precision need not improve decisions. An observer can erase a reason to buy. Under innovations, receipt can help physical control yet fail to recover the bill. Our identities apply standard risk formulas to these comparisons. They do not establish a new general RL algorithm.

### Reproducibility and limitations

Plans were recorded locally, not externally preregistered. The accompanying report includes plans, outcomes, corrections, contrasts and exclusions. Crossed bootstrap intervals are descriptive [7]. Following the caution of [8], we distinguish streams, training draws and matched starts. In the main training studies draws are vectorized random slices. All methods share the simulator within a comparison. Two stabilizers and three motors per original locomotion cell limit inference. A171 tests transfer on Hopper, Walker2d and Ant. No hardware or cross-engine claim is made.

Further confirmation requires an untouched task with latent process noise, a matched recurrent baseline, new controllers and independent calibration repeats.

### Selected references

1. [Active Measure Reinforcement Learning for Observation Cost Minimization](https://arxiv.org/abs/2005.12697)
2. [Gao et al. Active Measuring in Reinforcement Learning With Delayed Negative Effects. AISTATS 2026](https://proceedings.mlr.press/v300/gao26d.html)
3. [Rollout Sampling Approximate Policy Iteration](https://arxiv.org/abs/0805.2027)
4. [Reward Redistribution for CVaR MDPs using a Bellman Operator on L-infinity. ICML 2026](https://proceedings.mlr.press/v306/muni26a.html)
5. [Kuntz et al. Product-form estimators. Statistics and Computing](https://doi.org/10.1007/s11222-021-10069-9)
6. [Tail-Influence Sampling for CVaR Policy Evaluation. Preprint, 2026](https://arxiv.org/abs/2609.38096)
7. [Owen. The pigeonhole bootstrap. Annals of Applied Statistics](https://doi.org/10.1214/07-AOAS122)
8. [Agarwal et al. Deep Reinforcement Learning at the Edge of the Statistical Precipice. NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)
9. [Kang and Yun. Adaptive Sensing for Cooperative Multi-Agent Reinforcement Learning. Preprint, December 2026](https://arxiv.org/abs/2612.14359)
10. [Li and Cheung. Best Arm Identification with Resource Constraints. AISTATS 2024](https://proceedings.mlr.press/v238/li24c.html)
11. [Baby et al. Fixed-Budget Target-Time Best-Arm Identification in Temporally Evolving Bandits. arXiv, December 2026](https://arxiv.org/abs/2612.45596)
