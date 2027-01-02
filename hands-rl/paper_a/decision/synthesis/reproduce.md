# A171.4 · Confirmation under random calibration

The local protocol was committed as bc3554f, and selections and bills as 8b7e0c3 before generating the evaluation banks. The current PDF has 20 pages. The HTML includes 34 expandable studies. Source and test arrays are archived. Run the following in synthesis/risk with the A171.3 environment. NumPy suffices for the first three scripts.

    python -B panel_check.py --bootstrap
    python -B panel_stats.py
    python -B panel_diagnose.py
    python -B panel_plot.py

The independent checker reconstructs selections from raw data, uses integer multiplicities for the crossed resamples, and verifies the shipping CSVs. The next command regenerates the primary analysis. The third computes the descriptive fixed-choice price ceilings and matched random retention comparisons. The plot uses Matplotlib. Use python build.py in synthesis to rebuild the paper and report. The report links additional files by paths relative to the checkout.

For simulator replication use an isolated copy without the generated risk/panel directory. Retain risk/antfresh/motor4821*.npz, the historical observer and fit archives in risk/antstop, and the shared DVA dependencies of world.py. From risk run the following in order.

    python -B panel.py calibrate
    python -B panel_fit.py
    python -B panel_check.py --calibration-only
    python -B panel.py test
    python -B panel.py probe
    python -B panel_stats.py
    python -B panel_check.py --bootstrap
    python -B panel_diagnose.py
    python -B panel_plot.py

Banks follow bank{lag}{bank}.npz. Arm zero means refusal, positive codes are one plus the zero-indexed purchase time. The primary selection archives use motor, calibration price, method and panel axes. The score and velocity regressions are frozen. No historical target outcomes are used in selection. Calibration labels are simulated together, with payments defined by accessed orders. Test banks are disjoint from calibration banks. The 24 × 200 panel-by-start combinations within each motor are dependent. Only 200 simulated starts contribute to each such grid. Probe replays do not increase the sample size.

[Plan](risk/panel.md) · [Review](risk/panel/review.md) · [Primary intervals](risk/panel/tests.csv) · [Per motor](risk/panel/motors.csv) · [Price ceiling](risk/panel/frontier.csv) · [Retention](risk/panel/retention.csv)

# A171.3 · Ant stopping with paid local calibration

The plan was recorded in 20092f4. The fitting code, source data, selections, pricing convention and interval estimator were committed in ed1a2fd before evaluation. Both are local Git checkpoints. The A171.3 snapshot had 18 pages and 33 study panels. Use relative links from a full checkout.

For the archive audit, run these commands in synthesis/risk.

```bash
python -B antstop_check.py --bootstrap
python -B antstop_tail.py
python -B antstop_plot.py
```

The first command needs only NumPy and does not import the simulator. It independently reconstructs reset positions, observer actions, direct-leverage regression, threshold selection, held-out actions, charges and intervals. antstop_stats.py regenerates the choices and primary tables. The diagnostic tail.csv compares the worst decile of paired differences with the difference of worst deciles and the fixed-membership estimate, all before calibration. Run python build.py from synthesis to embed figures and regenerate paper.md, paper.pdf and report.html using Python Markdown, PyMuPDF, Playwright and Edge.

For a fresh simulation in a separate copy without the generated antstop folder, preserve the other files, including the DVA and A158 motor archives, and use this order.

```bash
python -B antstop.py source
python -B antstop_fit.py
python -B antstop_check.py --source-only
python -B antstop.py target
python -B antstop_stats.py
python -B antstop.py probe
python -B antstop_check.py --bootstrap
python -B antstop_tail.py
python -B antstop_plot.py
```

Windows, Python 3.12.12, NumPy 2.2.6, Gymnasium 1.2.3, MuJoCo 3.3.7 with four CPU rollout threads and PyTorch 2.5.1+cu121 on a local RTX 3070 Laptop GPU. Teacher velocities are randomly available to the archived source policy with probability .5 and otherwise zero. Learned estimates are clipped to [−10,10]. Immediate paid readings use the raw velocity. Lagged measurements condition the next estimate. The contact padding uses raw zeros before normalization. Source weights are immutable. Only observer and stopping regressions and finite choices are new.

Each bank filename gives lag, bank, cyclic offset and algorithm. Arrays use fold, start and stage axes, with an extra branch axis before stage for physical utility. The teacher is regenerated from seeds. The ledgers include refusal positions and actions plus all branch utilities. They do not include all physics states. One deterministic probe block per cell overwrites unpurchased velocities. A complete replay requires the simulator. Different numerical backends can change action ties. Price transport and repricing reuse existing physical paths and charge the scenario price on local calibration in both cases.

[Protocol](risk/antstop.md) · [Decisions](risk/antstop_fit.py) · [Independent checks](risk/antstop_check.py) · [Review](risk/antstop/review.md)

# A171.2 · Walker2d stopping under common reconstruction

Work from synthesis/risk with the A171.1 environments. In an isolated copy without the generated walker directory, use the CUDA Python for walker.py source. Use NumPy Python for walker_fit.py to lock the two regularizers, grid options and stopping rules at all prices. Only then use the CUDA interpreter for walker.py target. The inputs are the A159 dva/runs and A158 regret/weights Walker2d archives. Motor weights stay frozen. The libraries used were PyTorch 2.5.1+cu121 and MuJoCo on CPU with CUDA-batched inference. All sources and fitted policies are hashed in walker/lock.json and walker/fit_lock.json. The old SAC-TR rows in the separate policy benchmark are not part of this trial.

For saved data run python walker_audit.py, python walker_stats.py, python walker_diagnosis.py and python walker_plot.py. Run walker.py probe using CUDA for the unpurchased input replay. The estimated uncertainty is conditional on fixed controllers and fitted gates. For the main manuscript use python build.py from synthesis. The two new sections are walker_method.md and walker_results.md. The A171.2 snapshot had 16 pages and 32 studies. Relative data links require the checkout.

The experiment has 9 × 240 teacher paths, 2 × 9 × (120 + 60) × (17 + 16) source fitting and validation paths, and 2 × 9 × 400 × (17 + 16) target evaluation paths. The 17 and 16 branches include never buying. Price sweeps reuse the same physical outcomes. The study is one round with locked target choices, not multiple independent motor training experiments. [Protocol](risk/walker.md) · [intervals](risk/walker/tests.csv) · [controller table](risk/walker/motors.csv) · [review](risk/walker/review.md).

# A171.1 · Shared-observer Hopper trial

From synthesis/risk, python hopper_stats.py rebuilds independent budget checks, masks, source validation choices, pathwise accounting and paired intervals using NumPy and SciPy. Run python hopper_plot.py for the new figure, and python build.py in synthesis to render the current manuscript and HTML. The two additional paper sources are handoff.md and handoff_results.md.

Use the same CUDA runtime as A170 for hopper_replay.py. It reruns one block of three target motors per condition after replacing unpurchased measurements, with bytewise equality required for the arrays. The recorded local run used MuJoCo CPU physics and CUDA for motor inference. In a separate copy without the generated risk/hopper directory run python hopper.py from risk to fit the observers, score regressions and quota policies. Retain world.py, deadline.py, data, the 21 motor archives under paper_a/dva, and innovation/review.md. No network weights are updated. Preserve the original ledgers for comparison. A171 uses its own source lock and the parent decision manifest.

The four conditions each contain 9 × (320 + 120) teacher trajectories, 9 × 100 × 16 validation trajectories and 21 × 300 × 8 test trajectories. Distinct paths share starts across competitors. Price changes reuse the same decisions. See [protocol](risk/hopper.md), [code](risk/hopper.py), [review](risk/hopper/review.md) and [intervals](risk/hopper/tests.csv). The archived SAC-TR scores flagged by Reinforcement-Learning-Policy were not used. Here SAC denotes the original SAC motor on three source seeds.

# A170 · Reproduction and audit guide

All reported A170 outputs were created on local Windows with PyTorch 2.5.1+cu121 and an RTX 3070 Laptop GPU. The short MuJoCo physics runs are CPU bound and use CUDA motor inference. The paired control runs use batched CUDA. We did not attain sustained 95% GPU occupancy. No remote GPU time is counted. These studies use local design files and source hashes, not an external preregistration. The repeat seed slices of a batch are independent pseudo-random draws with common random numbers between arms. The 60 training draws in the main replication are two disjoint 30-draw blocks. Evaluation blocks in A170.11 estimate simulator uncertainty only.

The parent directory for commands is hands-rl/paper_a/decision/synthesis. Use Python with UTF-8 mode. Saved-data analysis in risk uses NumPy and SciPy. For CUDA commands install the prior Gymnasium/MuJoCo environment and use the same PyTorch runtime for replay. Keep the archived motor files and A165 joint training code available. All simulation paths are custom finite-horizon returns. A fixed number of slots includes post-failure padding. Do not add trajectories, grid options, calibration streams or replay calls to the independent training sample size.

## Sequence

Each row has an independent plan, results and a review under risk. Run only a selected study. Read and assess its output before deciding on another. Training entry points generally refuse to replace an existing result. Reproduce in a separate copy without the target result directory and preserve upstream inputs. Python module names below are executed with python -m from synthesis unless the base is explicitly risk. The source locks refer to the original paths. Use a byte-preserving checkout for the NPZ files.

| Round | Base | Generate | Verify or recompute |
|---|---|---|---|
| 1 | risk | crossed.py with CUDA | crossed_stats.py |
| 2 | risk | split.py with CUDA | split_stats.py with CUDA libraries |
| 3 | synthesis | risk.branch | risk.branch_audit and branch_stats.py from risk |
| 4 | synthesis | risk.angle | risk.angle_audit and risk.streams, then angle_stats.py from risk |
| 5 | synthesis | risk.latency | risk.latency_audit and latency_stats.py from risk |
| 6 | synthesis | risk.parity then risk.guard | risk.guard_audit and latency_stats.py --guard from risk |
| 7 | synthesis | risk.gravity | gravity_stats.py from risk |
| 8 | synthesis | risk.domain | risk.domain_audit and domain_stats.py from risk |
| 9 | synthesis | risk.memory | per-path ledgers and risk/evidence.py |
| 10 | synthesis | risk.observer | observer_stats.py from risk |
| 11 | synthesis | risk.innovation | 30-block ledger and risk/evidence.py |

For saved-data verification run python evidence.py followed by python policy_plots.py from risk. Then run python build.py from synthesis. This rebuilds paper.md, paper.pdf and report.html. The manuscript uses abstract, theory, findings, crossing, boundary and discussion Markdown sources. The previous A169 PDF is preserved byte-for-byte as supplement.pdf. The prior source is regenerated as supplement.md. The HTML includes summary tables for 30 rounds. Full draw ledgers and NPZ files are accessible by relative link in a complete checkout. A standalone HTML retains text, plots and summary tables, while relative attachments need the repository.

## Exclusions and controls

The original fourth-round seed was reused across batches. The first sixth-round implementation left the hinge quantile fixed. The angle_invalid and guard_invalid folders preserve excluded outputs and snapshots for forensics. Do not execute their source snapshots against live output directories. The corrected fourth round checks distinct training summaries and branch identity. Sixth-round parity verifies exact traces and levels against delayed CartPole before the fresh independent comparison. No failed-run contrasts enter formal results.

In the calibration study both policies pay exactly the same bill under paired permutations. In the angle study policies share exogenous paths but may pay different amounts. Training with paired resets has a privilege relative to a learner restricted to online samples. The grid receives the same interaction budget per option. In A170.9 and .10 the observer can inject a replacement velocity. Only A170.11 controls for this privilege in both arms. There is no common performance scale that permits pooling these study types.

## Primary archives

[Calibration contrast](risk/crossed/components.csv) · [Resource split](risk/split/results.csv) · [Paired roots](risk/branch/tests.csv) · [Conditioning](risk/angle/tests.csv) · [Delay](risk/latency/tests.csv) · [Projection](risk/guard/tests.csv) · [Gravity](risk/gravity/tests.csv) · [Domains](risk/domain/tests.csv) · [Reconstruction](risk/memory/summary.csv) · [Observer](risk/observer/tests.csv) · [Innovations](risk/innovation/tests.csv)

# A168 · reproduction and provenance

The parent directory is hands-rl/paper_a/decision. The simulator dependency is [A165 train.py](../joint/train.py). The seven local plans precede the corresponding training calls. Each lock.json contains normalized SHA-256 hashes of key source and design files. Plans are not an external registration. Only the requested single stage is started by a training script. It refuses to replace its output directory.

## Saved-data checks

Use Python with NumPy and SciPy for stats1.py through stats7.py. These regenerate tables from archived results. To preserve original files, work in a copy. Run python physics.py with Gymnasium 1.4.0. The saved r3/reference.npz is regenerated with python physics_audit.py reference. Run python physics_audit.py cuda with CUDA and PyTorch 2.5.1+cu121. Run verify.py, audit56.py and audit7.py with the latter interpreter. They replay actors or coefficients, check rule choices and recompute contrasts. Linux and other GPU versions may need tolerance checks. No optimizer checkpoints are required for replay. The original run used a local RTX 3070 Laptop GPU with TF32 allowed for matrix multiplication.

Regenerate plots with python plots.py and the English paper and Chinese report with python build.py using matplotlib, Markdown, Playwright, Edge and PyMuPDF. Markdown sources are front.md, core.md, results.md and end.md. Report tables are embedded, local CSV and plan links require the repository.

## Refit a single stage in an isolated copy

Maintain the relative path to ../joint/train.py. Keep prior review and input files, excluding the output folder for the selected stage. Use the CUDA interpreter for one training script. The following are mappings, not a batch launcher.

| Round | Script | Design | Review | Fits |
|---|---|---|---|---|
| 1 | screen.py | [plan](plan1.md) | [review](r1/review.md) | 160 SAC |
| 2 | fee.py | [plan](plan2.md) | [review](r2/review.md) | 320 SAC/TD3 |
| 3 | sensor.py | [plan](plan3.md) | [review](r3/review.md) | 960 including 240 exact duplicate controls |
| 4 | repeat.py | [plan](plan4.md) | [review](r4/review.md) | 240 SAC |
| 5 | threshold.py | [plan](plan5.md) | [review](r5/review.md) | 240 threshold fits |
| 6 | grid.py | [plan](plan6.md) | [review](r6/review.md) | 240 threshold fits, 120 search options |
| 7 | support.py | [plan](plan7.md) | [review](r7/review.md) | 480 threshold fits, 240 search options |

Each neural candidate and threshold fit uses 602,112 slots. Neural counts include the exact null and both learning rates. The 1,680 neural slices represent 1,440 nonduplicate configurations by draw. They are not independent seeds. Threshold training repeats identical halves in the tensor to check pairing and retains only one. Each search option uses 128 × 294 × 16 slots with matched draws across the 128 schedules. Slots include absorbing positions. Reported budgets exclude evaluation.

R5–R7 use the same threshold learner. R5 directly compares with saved R4 SAC actors, R6–R7 discard SAC results. In R7 the state-dependent fits are auxiliary only. In R6 and R7 the grid selector ranks the lower tail using floor(294/10) episodes. Serialized test arrays contain episode summaries. All means are undiscounted. Statistical units are paired simulation draws within a task and round. Each algorithm and environment uses a single vectorized random stream with separate draws. Same paths are shared across paired treatments; R7 broad and nominal training use shared underlying draws. No overlap with prior model weights except the declared R4 replay.

## Confirmed implementation checks

- Deterministic SAC in R1 runs without perturbations at deployment, even when entropy is positive at training.
- R2 fee subtraction enters both prediction and bootstrap. The reward already contains cost.
- R3 duplicate controls pass equality, transition tests use 2,000 independent Gymnasium states per system and frozen observation contracts.
- R4 fake receipt affects only score estimation. Full and sham use the same physical sensor.
- R6 extended rules were examined after the results. R7 specified the extension before training. A degenerate all-zero contrast is a mechanical tie, not an equivalence test.
- Risk comparisons were not protected endpoints. This study does not establish clinical or hardware safety.
