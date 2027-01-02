## A170.8 review | Better than pooling, worse than nominal training

All seed, domain masking, separate-quantile, direct grid and rollout checks passed. Across four gravity multipliers separate thresholds for the loss quantile improved the mean over pooling in all four and the lower decile in three, but worsened the tail at 1.2. Against nominal training mean was lower at every factor, with a lower tail in the first three. At .8 gravity the separate solution beat mixed grid by .00832 in mean but lost .01029 in tail. This does not rescue the stress case. Stop benchmark tuning.

The remaining question is structural. The gate class cannot infer a missing measurement for the motor. Check whether an observer with memory can algebraically recover velocity from free positions under these ideal integrators. Evaluate this separately as a boundary on interpretation, with no adjustment of the learned policies.
