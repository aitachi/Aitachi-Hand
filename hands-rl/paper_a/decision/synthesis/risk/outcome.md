## Locomotion results · a mixed tail response

![Paired return changes in nine cells](locomotion.png)

Each bar is a point estimate across three paired fits. Against the mean hybrid, both endpoints rose for Hopper PPO, Hopper TD3 and Walker2d PPO. Both fell for Hopper SAC, Walker2d SAC and Walker2d TD3. In Ant the tail improved at a mean cost for all three algorithms. Against the selected rule, Ant TD3 gained .0186 mean but lost .0861 in the tail.

### What the intervals allow

None of 36 adjusted lower bounds exceeded zero. For Hopper PPO the apparent mean advantage of .1001 over the mean hybrid came from just one positive pair and the simultaneous interval was [−2.659, 2.859]. Its tail advantage was positive for all three pairs, yet the interval was [−5.816, 6.276]. The 16,257,024 training steps increase exposure within runs. They cannot resolve between-controller uncertainty.

These results motivate a separate high-replication experiment on smaller systems. It isolates a stage estimator and a comparator design choice. It does not validate transfer of the trained neural policies.

---

## Separating grid resolution from price exposure

We returned to the two modified paid-velocity systems with 30 new draws per system and paired training prices [.01,.10] and [.01,.20]. A fixed grid always had the same maximum .20. We crossed 16 time cutoffs with 8 or 16 positive gates, using 294 or 147 episodes per schedule. A finer grid therefore trades precision for coverage. Two searches ranked schedules by mean or mean plus half the lower-decile return. Extending the highest gate to infinity must leave primary predictions unchanged. We checked this identity before interpreting triple-price results.

### Policy update

At each stage choose delivery with probability ε or 1−ε according to the threshold, ε in {.15,.30}. Estimate a separate threshold for each λ in {0,.10,.25,.50}. Remove the immediate fee, subtract a past-loss hinge from the tail term and center outcomes with the other half batch. Divide weighted sums by the live count plus three. Invert the empirical charge with nine bisections on [0,.6]. Average thresholds with step 1/min(batch,24) and past empirical loss quantiles with step 1/min(batch,10), indexing from one. A moving quantile and changing future policy can bias the fitted crossing.

Each of 960 threshold fits uses 602,112 slots including absorbing steps. Per draw each family selects between two options by mean plus half the lower-decile return on 2,000 nominal validation paths. Use 2,000 fresh common paths per regime. Average endpoints equally over nominal, double-price and faster starts. Triple price and one-step stale velocities are separate diagnostics. Compare λ=.25 to zero and to the fine grid using 16 Bonferroni-adjusted paired t intervals, 29 degrees of freedom. Test weights were fixed before training.

---

## Conditional gains and a failed generalization

![Mean and lower-decile changes with simultaneous intervals](charge.png)

Differences favor λ=.25 to the right of zero. Only narrow-price CartPole passed all four contrasts. Versus zero weight its mean rose .00518 [.00281,.00755] and its lower decile rose .10065 [.08866,.11264]. Against the fine grid the changes were .01395 [.00965,.01825] and .06255 [.03743,.08767]. The fee rose from .12656 to .19125 against zero weight. Positive net returns relative to a comparator need not imply lower spending.

With broader training, CartPole gained .02326 in the tail but lost .02701 on average against zero weight. Under one-step stale readings in the narrow setting, the mean contrast was −.00757 despite a .11170 tail gain. The latter contrast is descriptive and uses different evaluation paths from nominal.

Pendulum lost on both endpoints against both references in both settings. In narrow training, fees rose from .42408 to .94734 versus zero weight. The .52326 increase exceeded the .49666 drop in net mean. This accounting identifies excess spending relative to physical benefit, without identifying the estimator error responsible.

---

## What changed when the benchmark changed?

For agent A and grid G let D = A − G in each regime. The change in advantage when widening training support is ΔD = ΔA − ΔG. The decomposition below fixes the fine grid and uses the average over the three primary profiles. Values are rounded after differencing.

| System and endpoint | Δ agent | Δ grid | Δ advantage |
|---|---:|---:|---:|
| Pendulum mean | −.0073 | +.0451 | −.0524 |
| Pendulum tail | −.0069 | +.3340 | −.3409 |
| CartPole mean | −.0359 | −.0335 | −.0024 |
| CartPole tail | −.0195 | +.0147 | −.0341 |

In Pendulum, the large change in relative tail performance is mostly a grid effect even with a fixed price ceiling. By comparison, replacing the narrow coarse grid with the fine grid changed its mean from −1.66058 to −1.65478. Matched simulator slots do not match the variance of schedule selection. Neither decomposition identifies a unique causal mechanism.

### Implications for the combined paper

The evidence supports reporting the information contract, extrapolation rule, cost and tail together. A uniform risk penalty has no demonstrated cross-task advantage. The Bellman identity explains how a fee can change tail membership, but the experiments learn pooled time thresholds, omit cumulative loss at deployment and do not optimize the full belief state. There is no finite-sample safety guarantee.

A decisive replication should freeze the continuation policy during calibration, separate quantile drift from threshold error, match spending, include a never-buy option in both grids and jointly train long-horizon motor and measurement policies. Power the replication from independent controller draws and reserve unseen dynamics for confirmation.
