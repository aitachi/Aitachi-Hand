## 14 · Lower prediction error without demonstrated policy gain

We kept the paid pilot design of Section 13 and used 160 new blocks. Each block shared 1,152 pilot and 9,216 test cases across five target reliabilities. No historical data were used. We fitted a prognostic model to observed terminal scores, pooling both actions. Two folds by row parity predicted the opposite fold using 11 pre-action features and their squares. Each training fold supplied its own standardization and centered ridge fit with penalty 10.

Among high warnings, subtract the difference in predicted scores between pilot arms from the raw net estimate. The adjusted gate opens for a positive result. Paired potential outcomes define the pilot reference for error scoring only. The estimand is the average gain on the realized high pilot cases. It can differ from the deployment gain.

| Paired contrast | Mean | Simultaneous interval |
|---|---:|---:|
| Raw minus adjusted MSE | 4.64615 | [3.09486, 6.19743] |
| Adjusted minus raw net | +0.00048 | [−0.00090, 0.00185] |
| Adjusted minus guard net | −0.00073 | [−0.00249, 0.00103] |
| Adjusted minus skip net | −0.00146 | [−0.00332, 0.00040] |

Intervals protect four paired tests at family error 0.05. Mean squared error fell from 6.914 to 2.268, a 67.2% reduction. None of the three net superiority tests passed. With common pilot charges, only gate changes affect net differences. Of 800 block-level target decisions, 286 changed. Of these, 156 improved realized test gain and 130 reduced it. These counts share trajectories and are descriptive.

Within the grid, adjusted net trailed raw at the three lowest reliability levels and exceeded it at the other two. A more accurate pilot estimate need not correct the sign of a deployment decision. The data do not establish equivalence, unbiased adjustment under fixed treatment counts, or generality beyond these frozen motors.
