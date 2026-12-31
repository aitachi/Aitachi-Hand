# Reproduction guide

Use a clean checkout and work in a copy. Existing generated files are evidence. solver.py opens each round CSV exclusively to prevent accidental reuse.

## Deep intervention

Run deep.py in a separate runs directory with SB3 2.9.2, Gymnasium 1.4.0 and MuJoCo 3.17.0. Example for one seed and one arm:

```sh
python ../deep.py pendulum sac 0 project
```

Tasks pendulum and hopper, algorithms ppo, sac and td3, seed indices 0–2 and arms plain or project. The pilot ran on spare CPU workers on wen02 and wen03 respectively. Each fit runs in its own process. Every neural run stores the evaluation returns, elapsed training seconds, update counts, loss calls, learning trace, normalization statistics and policy or actor weights. These are inference records, not resumable optimizer checkpoints. The default loss was changed only inside the chosen algorithm module. Run python check_math.py --gym to check the detached gradient and pendulum step against Gymnasium. Omit --gym for a torch-only check.

## Fitted intervention

PyTorch with CUDA and Python 3, NumPy, SciPy. Run exactly the selected round in an isolated directory with its JSON file and the matching world module. R02 used solver_r02.py, R03–05 solver_r03.py, R06–08 solver_r06.py, R09–11 solver_r09.py, R12–14 solver_r12.py, R15–17 solver_r15.py, R18–20 solver.py. For R02–19 world_dev.py can be copied as world.py. R20 adds two tasks without changing earlier equations. CPU SB3 and CUDA fitted control have different workloads. R08 ran on wen01, R17 on wen03, other fitted rounds on the local GPU. Resource checks at dispatch did not measure sustained GPU utilization. Torch versions differed across hosts. Reported effects are paired on each host.

```sh
python solver.py r20.json
python stats.py 20
```

Each configuration fixes the stage budget, task list and seed count. Defaults for omitted settings are in the corresponding source. In the final configuration, full and rich coincide. The three labels small, medium and rich refer to earlier feature dimensions and now index three ridge penalties. The 19 arms include duplicates and controls. All use a common continuation fit. In each NPZ, the task key stores action coefficients by reverse stage, seed, feature, arm. The choices suffix stores weights by reverse stage, seed, candidate and nonfixed arm. Evaluations store discounted returns, lower-tail returns and positive-action counts. Only sense interprets positive actions as purchases.

The launcher was invoked separately per round. ledger.jsonl records the reviews and source digests. For archived versions, a solver.py hash recorded before the next change is resolved by round in verify.py. A configuration encoding error in R02 was corrected before training. During the R20 analysis the shape assertion was corrected from 17 to the actual 19 arms with no new sampling. record.py appends a review, and does not launch any training.

## Verify and rebuild

Run python stats.py 1 to summarize neural results, python confirm.py for the locked comparisons, and python verify.py to check the ledger, coefficient reconstruction, unique seeds and independently keyed contrasts. The main family is primary.csv. Individual exploratory comparisons in the round tables do not carry the six-test correction. The mean row in r20_stats.csv pools all nine tasks and is descriptive.

For graphics run python plot.py with Matplotlib. To regenerate offline HTML and three PDFs, install Markdown, Playwright, Microsoft Edge and PyMuPDF and run python build.py. A pinned historical index can be regenerated with python inventory.py if both repository snapshots are present locally. Binary PDF metadata may differ after rendering. The SHA256SUMS manifest covers the published snapshot using repository LF endings for text. No external service or scheduler is needed for reproduction.
