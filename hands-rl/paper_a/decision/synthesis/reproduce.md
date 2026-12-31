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
