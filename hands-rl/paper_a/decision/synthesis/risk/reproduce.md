# Reproducing A169

The scripts use Python 3.12, PyTorch 2.5.1+cu121, Gymnasium 1.2.3, MuJoCo 3.3.7 and NumPy. Install the MuJoCo extras in an isolated environment. The original run used a single RTX 3070 Laptop GPU for actor and critic updates, motor inference and threshold estimation. MuJoCo integration used four CPU workers on an i7-11370H. Do not interpret device utilization samples as sustained throughput. CPU simulation dominates the locomotion runs.

## Audit saved outputs first

Run from synthesis/risk. Use an interpreter with NumPy and SciPy to run summary.py and pricestats.py. Then run audit.py and plot.py. The summary rebuilds 36 intervals using 3 paired training draws within each task and optimizer. The second analysis covers 16 intervals with 30 pairs. Audit reconstructs lower-decile values from hinge losses, checks sensor bills, controller checksums, comparator selection and interval endpoints. Run check.py in the CUDA environment to check randomized score and potential identities, hidden velocity masking and 90 MuJoCo transitions per system. Parent build.py makes the merged paper, PDF and HTML. Build dependencies are listed in ../reproduce.md.

## Locomotion

Use an isolated copy of the repository with the same relative paths. Arrange a fresh risk directory containing the scripts and plans only, with no data or tests subfolder. The 27 archived A159 motor weights in ../../../dva/runs are required. The pinned ../engine.py and ../../joint/train.py supply optimizer definitions. Run train.py from risk to train sensor networks and estimate stage values. It accepts existing model records only under the same source lock. Use eval.py after training, or holdout.py while completed cells are becoming available. The holdout process reads frozen networks only. Do not run both evaluation scripts at once.

Each model file contains the three deterministic sensor policy state slices. Each coefficient file contains stage estimates and the mean training return trace. Optimizer state and individual training transitions were not saved. For a trained network, the tests archive records validation and deployment episodes by regime, seed and policy. The final axis holds return, bill, realized count and sum of purchase probabilities. Method order is neural, mean, risk, selected rule. Rule indices are never, always, first eight, cheap. All requests, including reference requests, are implemented with the same [.10,.90] propensity restriction. The names describe intentions. Three prices use separate paths with shared initial conditions and coins within each comparison. The training and evaluation locks apply to separate phases. No terminal padding or adaptive stopping was used for locomotion. Stepwise MuJoCo rollout restores position and velocity state without a cross-step solver warm start. Ant contact channels are zero. The step checks compare reset-state transitions; they are not a full Gymnasium trajectory equivalence test.

## Threshold study

Run from the parent synthesis directory in an isolated copy. Keep the first-round review and ../joint and r4 policy dependencies. Use python -c "import runpy; runpy.run_path('risk/pricing.py',run_name='__main__')" with no risk/pricing subfolder. Its four data archives contain 30 training replicas per task and price range. Eight threshold options in each archive correspond to four risk weights with two exploration levels. One option is 147 batches of 256 trajectories, 16 slots including absorbing states. Data order is validation, nominal, expensive, fast, triple, delayed. Eight neural-free policy families each have two validation options. Each grid option uses a matched count of simulator slots with common paths across schedules. Equal budget is not equal estimator variance. Safety, long-horizon locomotion and hardware deployment are outside this study.

## Deployment constraints

Training and test schedules are independent and adaptive across studies. No enterprise or journal review has been performed. The data enable conditional verification, not an assertion of journal ranking. Run the next trial from fresh seeds after reviewing failure modes, never overwriting the archived outputs.

## Matched timing audit

In synthesis/risk, run python phase_stats.py with SciPy. Use the CUDA and MuJoCo environment for python phase_replay.py to check all nine nominal cells against an alternative one-slot queue on the same physics implementation. To reproduce from scratch in a separate copy, retain data/ and omit phase/. Run python phase.py and then phase_stats.py. The local pre-evaluation lock was generated on Windows under code page 936. The UTF-8 plan text was decoded as cp936 for hashing and re-encoded as UTF-8. The audit explicitly reproduces that legacy transformation for phase.md only. On a UTF-8 system use the same explicit encoding in the sha helper for that plan during a fresh run and expect a new script digest. The original locked sources remain unchanged.

Axes for y are latency, nominal/double, motor, original/selected/uniform phase, path, and net return/bill/count. Validation omits the price axis and compares all 16 offsets. One controller is one paired observation, irrespective of the number of simulator calls.

## Deadline and controller transfer

From synthesis/risk run python deadline_stats.py for the plan and motor hashes, selection, charge reconstruction, terminal invariance, tail identities and four paired intervals. Run python deadline_replay.py with CUDA and MuJoCo to check the motor implementation against separate linear layers and replay selected schedules with a separate queue on shared physics. Run python deadline.py in a separate copy without the deadline folder for fresh simulation. Retain the original data/hopper_ppo.npz and DVA motor weights. Each b file contains three consecutive controller seeds. Test axes are profile, motor, schedule, path and metric. Schedule order is selected rotation, prefix, price, original, one-step advance, uncapped rotation. Metrics are net return, bill, order count and physical utility. The term capped denotes a .1 delivery probability at the last step.
