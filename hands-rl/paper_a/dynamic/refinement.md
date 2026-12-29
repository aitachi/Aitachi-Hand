# Second pass · 20 interventions on paired trajectories

Motivated by development scores (AS 86.24%, DD 85.79%, VT 86.12%). The first study is immutable. Execute this loop after primary scoring. Use the same development actors for all iterations. Admit a candidate only for higher macro mean net than the incumbent, earlier ties win. Use DD as the initial incumbent. Retain every failure. Freeze a single winner and all parameters before opening the independent PPO panel. Report the five-method results even if the PPO winner hurts other algorithms. This is an exploratory family; no independence claim across successive iterations or from the primary outcomes.

A and V refer to full axis pooling and 0.25 shrinkage. S uses the second pilot's sign, B attenuates by posterior sign, T requests a second full measurement and aligns the old reading. All S/B/T gates using a pilot pay for that pilot on every live step 9. No policy gets free pilot information. At the first decision, a task screen can choose RR instead of the two-stage procedure. This screen uses 384 paired target calibration starts from three other PPO actors, not online task labels inferred for free. The gate knows which task it is deployed on. Report a comparable constant path selected on the same target data. Separate screening and dynamic timing effects.

| Iteration | New intervention |
|---|---|
| 1–4 | AS, AB, VS, VB. Reuse after sign test or posterior attenuation without vector refresh. |
| 5–8 | AS to AT refresh on low posterior sign reliability (0.25, 0.50, 0.75). Fourth uses the squared error proxy m²(1−reliability²) above 0.012. |
| 9–12 | Screen RR vs DD using paired net advantage and a one-seed-standard-error margin. When not screened, run AS, AT, VT or AS to AT at 0.50. |
| 13–16 | Screened paired ridge of second-stage success gain of refreshing over S. Vary regularization and pooled vs local calibration, then use lower estimates across split training seeds. |
| 17–20 | Sequentially refine the best screened AS to AT threshold using disjoint candidate pairs. Center on the incumbent threshold (initial 0.50), halve the step each time from 0.25. Compare both neighbors, then retain the current threshold on ties. |

For thresholds use |tanh(m z / 0.14²)| where m is the first reading's mean, z is pilot 2. Dynamic refresh timing is also compared with exact uniform reassignment of the same number of refreshes among live opportunities of each task, actor and seed. Fix the processing choice on each side of that decision. Static prices are 0.01 per full reading and 0.002 per pilot. Audit gross online savings separately from calibration. No costs for compute time or real sensor operation are known. In addition to the adaptive winner report the best dynamic threshold from rounds 17–20 even if it lost. All inferences in this family remain secondary.
