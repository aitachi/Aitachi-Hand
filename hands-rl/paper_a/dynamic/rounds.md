# Twenty development experiments

These interventions modify the two-decision allocator. Each reuses the same potential trajectories. They do not multiply the number of independent training jobs. Initial calibration and development jobs have been launched. No final A146 scores have been read when setting this list.

Training on 3001–3003 uses only allowed source tasks. Within each outer target exclude that task entirely. Each of the other four tasks becomes a validation task in turn, excluded from its own fit. Average validation net over the four and over the ten development seeds 3201–3210. At each round keep the higher-scoring incumbent, tie goes to earlier. Refit on all four permitted source tasks. Use the identical frozen winner for all actors at that target. The 20 candidates are fixed before the sweep. Each candidate can fail. Report the pooled curve descriptively; pooling is never used for selection.

|Round|Intervention|Main alternative explanation tested|
|---:|---|---|
|1|Risk threshold on noisy pilot|Mismatch alone suffices|
|2|Two-stage ridge on paired outcomes|Estimate continuation value|
|3|Include action and state summaries|Pilot alone misses state sensitivity|
|4|Add hinge and interaction terms|Threshold effects|
|5|Pair differences with raw measurement|Cancel common success shifts|
|6|Clip contrast targets and bound scores|Suppress sparse extremes|
|7|Increase ridge penalty|Small sample variance|
|8|Newton logistic fits with cross-entropy|Bound probabilities|
|9|Regularized logistic fits with line search|Near-separation|
|10|Penalize uncertainty of retaining prior|Prior mismatch|
|11|Veto prior on uncertain sign|Asymmetric action risk|
|12|Source disagreement bonus for measuring|Can unknown tasks trigger a request?|
|13|Twin split critics with pessimistic estimates|Optimism in continuation estimates|
|14|Delay first-stage policy update via seed cross-fitting|In-sample continuation bias|
|15|Entropy-smoothed continuation|SAC-inspired smoothing|
|16|KL penalty towards fresh reading|Conservative departure from the strong baseline|
|17|Feature, target and score clipping|Bound amplification at multiple steps|
|18|Robust minimum over source-task contrasts|Task shift|
|19|Switch-aware uncertainty and cache veto|Stale readings|
|20|Combine cross-fit, uncertainty, clipped paired regression and conservative fallback|Incremental value of the combined rule|

Primary cost .01 per requested reading, .002 per pilot. Dynamic rules pay a first pilot and a second if live. Constant actions use none. Include a stage-conditional randomized timing check holding the first action fixed and comparing second-stage allocation at the same realized count among live opportunities. Compare intervention values on fresh raw reads (MM), shrunk reads (DD), the prior (PP), no intervention (RR), reuse (MC) and all other feasible constant paths. No direct privileged input to any gate. Exact cancellation is a simulator diagnostic. Use a fixed 50% sensor-to-axis-mean shrinkage and equal-weight fusion. Uncertainty measures are heuristics, not confidence guarantees. Each episode contains one of eight balanced combinations of initial sign, magnitude and reversal. Reversal is a hidden intervention. The pilot and sensor use distinct random noise.
