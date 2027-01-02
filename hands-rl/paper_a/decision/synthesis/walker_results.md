## 15  The purchase rule did not transfer

Nine DVA motors supplied calibration paths. For each of nine distinct earlier motors, exclude every source with the same training seed. Each fold uses two seeds from each of PPO, SAC and TD3. Use 240 randomized teacher starts per source to learn the observer. In each delay condition, use 120 starts per included motor for paired labels and 60 for selection. All learned rules choose between two ridge penalties using mean plus lower-decile return. The full grid selects a stage or refusal on those same starts. No target outcomes enter selection.

![Walker2d conditional net returns by reference and delivery condition](walker_stop.png)

At .055, with 400 new starts per motor and condition, immediate delivery beats greedy but one-step delay reverses the sign. The clean immediate mean differences are +.0417 for PPO, −.0152 for SAC and +.5539 for TD3. Only four individual motors improve, with three ties. Intervals use 20,000 paired resamples within each fixed motor with Bonferroni adjustment over 24 contrasts. They exclude uncertainty about learning new motors or fitting new observers.

Both endpoints favor the full grid and refusal throughout. The rule buys on 95.4% to 99.3% of starts. In the clean immediate cell only 527 of 3,482 orders repay their price on matched paths. Source validation gives +.12006 over refusal but the target gives −.05892. This descriptive gap confounds model transfer with validation selection. At .005, refitting on the same bank still loses to refusal on every mean.

Shock conditions add independent N(0,.40²) impulses to six joint velocities after each integration before the next decision. The result concerns the one-order interface. New motion policies were not trained.
