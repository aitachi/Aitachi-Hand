## A169.12 · Training for missing contact inputs

The preceding evaluation removed 78 contact-force entries from an Ant policy trained with full observations. This changed both the information available and its match to training. We now train three additional PPO controllers with these entries fixed at physical zero before normalization, preserving all 105 dimensions, rewards and action permissions. Contact forces still affect physics and reward. The fixed mask applies to both actor and critic. A constant zero feature contributes no first-layer weight gradient. Training can therefore change the optimization path as well as deployment sensitivity.

### Comparisons

For seeds 48210–48212 we reuse A169.11 full-input final networks and train a paired masked network for 600,064 steps each using the same PPO settings. Every evaluation uses new starts. Full/full denotes original training and test input. Full/masked tests those same weights without contact readings. Masked/masked evaluates training adapted to that deployment. We also stress both masked deployments with a one-step delay on velocity, replacing the first reading with its training mean. All conditions use standard rewards and termination on 100 paired starts per seed.

[Gymnasium's Ant specification](https://gymnasium.farama.org/environments/mujoco/ant/) describes the contact observation and reward. [Stahlhofen et al., September 14, 2026 preprint](https://arxiv.org/abs/2609.15297) study adversarial missing features. [Liu et al., September 27, 2026 preprint revision](https://arxiv.org/abs/2603.18257) study intervention-based feature selection. We impose one known mask. The experiment cannot establish that contacts are irrelevant.

---

## Separating deployment loss from training adaptation

Let R_ab be return with training input a and test input b, using F for full and M for masked. Let T denote mean return or the lower-decile mean. At identical start distributions,

```
T(R_MM) − T(R_FF)
= [T(R_FM) − T(R_FF)] + [T(R_MM) − T(R_FM)].
```

The first bracket changes the test input only. The second changes training at the same deployment input. This arithmetic decomposition applies to separate tail functionals. Taking the worst tenth of paired differences estimates a different quantity.

For a finite sample, average the paired change over the new policy's bottom set to obtain a lower bound on the difference of lower-tail means. The average over the old policy's bottom set is an upper bound. Each bottom set minimizes the subset mean of its own outcomes, which gives both inequalities. Hence evaluating only the worst episodes of the original policy can overstate improvement.

### Does training alter the allocation effect?

On the 16-step paid task keep contacts masked and the delivery delay fixed. For calibration control C, compute the interaction

```
[J30 − C] under masked training − [J30 − C] under full training.
```

Use H30 and uniform as C. The 14 first exchanges, four calibration streams and two test streams are paired across training conditions. Each schedule pair pays identical fees with equal counts. We use the A169.11 estimator on 40,320 new calibration and 67,200 new test trajectories. Three training seeds remain the units of inference. The two standard contrasts and twelve sensing contrasts form one family of 14 paired intervals.
