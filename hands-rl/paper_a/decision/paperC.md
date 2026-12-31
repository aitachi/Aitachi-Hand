# How baseline selection changes a reinforcement-learning result

**Paper C · Reproducibility and audit report**

**A167 audit.** Two validation choices per method gave a positive penalty-by-prior interaction (.05232). The combined policy still lost to the signal rule in every paired average. An interaction contrast does not test policy superiority.

## Abstract

We examine how distinct choices of comparator change the interpretation of a critic-selection experiment. The comparison uses common trajectories, three ridge penalties, a prediction-based selector, a paired decision rule and a fixed reference chosen on earlier replicates. The same final observations support a gain over one reference and a loss against another. We report the provenance and inferential limits of these contrasts, including reuse of earlier motor policies and the difference between simulation draws and training seeds.

In the seven development environments, the proposed policy gained 0.05830 in raw mean return over a conventional fixed penalty. It trailed a per-task fixed penalty selected on prior data by 0.00406. On two new equations, a positive pooled result against the global fixed winner coexisted with worse average return than the conventional fixed penalty. The difference illustrates the need to specify reference selection before examining final data.

In a new four-candidate comparison we separate validation spending from candidate replacement. We also show how a calibration gate can win five selected contrasts yet lose on average against one fixed comparator.

## Research question

What part of the apparent gain can be attributed to the decision rule when candidate generation, training transitions and tuning privileges are made explicit? This report audits [A159](https://github.com/aitachi/Aitachi-Hand/tree/main/hands-rl/paper_a/dva) and the new A160 experiment. Its estimates reuse Papers A and B. They are not additional independent samples.

---

## Estimands and units of replication

A task, an initial condition and a training seed are different experimental units. In the deep pilot, three initializations per algorithm and task each generate 32 deterministic evaluation returns on independent environment streams. We first average returns within a training seed and compare matched seeds. A second episode on an evaluation stream is still part of the same fit. The six descriptive intervals with two degrees of freedom have low precision. Choosing the largest observed cell and pooling it with a later replication would bias attribution.

For fitted control, one seed determines every generative transition in a single task and the evaluation stream uses an offset. Within a task, common randomness pairs all arms. Across tasks, disjoint streams are grouped by replicate number to compute an equal-task mean. Different tasks have different reward scales. Raw averages can be dominated by a single environment. We report every cell and retain losses. A confidence interval over these replicates quantifies simulation variation on the specified task set. It does not represent a random sample of environments.

### What is held equal?

Fitted candidates share action permissions, one outcome per state and sampled action, state features, training contexts and continuation targets. Model selection requires additional computation relative to a fixed critic. The comparison with validation MSE controls candidate generation. A selector with an expanded tuning allowance or privileged counterfactual data would need its own cost accounting. No hardware transfer is claimed.

---

## Historical evidence and excluded comparisons

The [historical ledger](https://github.com/aitachi/Aitachi-Hand/tree/main/hands-rl/paper_a/dva) indexes both project snapshots. It contains code, figures, checksums and many views of the same experiments. It is not a count of independent studies.

- A155's dynamic regularization gain of 0.04539 against a legacy reference became −0.00052 with matched fitting. The matched interval crossed zero.
- A158 corrected charging after termination. Its Walker contrast changed from −1.643 to +0.464. Old missing trace entries cannot support sample-efficiency claims.
- A159's 16 sensing policies reused motor fits. A gain of 0.10134 over static timing fell to 0.00034 over guarded greedy. None of eight protected interaction intervals excluded zero.
- The selected Hopper–PPO pilot gain of about 749 fell to 159 in twelve new pairs, with interval [−781, 1099]. These used a different critic intervention from A160.
- The historical ORCA results mix tasks, contact shapes and force limits. Sharp hexagonal failures, rounded-cap force violations and engine disagreement remain open. We exclude them from estimates for abstract sensing and value learning.

These audits illustrate several distinct failure modes. Their effect sizes cannot be meta-analyzed as repeated measurements of one algorithm. The 17-algorithm reference matrix is archival context. Only the three named deep algorithms are retrained here.

---

## The same data under different references

![Comparisons](primary.png)

For the seven development environments the proposed rule beat penalty 0.002 by 0.05830, trailed the MSE selector by 0.00035, and lost to the R19 task-specific winner by 0.00406. The last difference was negative in every aggregate replicate. On two new tasks the prespecified global fixed comparator used penalty 0.00002. Against it the proposed rule gained 0.00073. Against penalty 0.002 its raw mean difference was −0.01264.

The first comparison asks whether a policy improves upon a convention. The second asks whether replacing prediction selection adds value. The third asks whether learning a selector beats investing in task-specific tuning. All are legitimate but support different claims. Only the protected intervals in primary.csv receive confirmatory interpretation conditional on these tasks.

We make no claim that tuning allowances are identical for every arm. Fixed controls use development outcomes, whereas validation selectors use current training samples. A more stringent benchmark would tune selector hyperparameters and fixed penalties within identical outer training budgets on several new task families. We recommend publishing all selection rules, per-task results and return scales, following [prior work on statistical uncertainty](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html).

---

## What the archive actually contains

We enumerated all tracked files under hands-rl at 7bce5c6 and the Reinforcement-Learning-Policy repository at a4c9d3c. The two snapshots contain 7,657 entries, including scripts and redundant views of experiments. The archive script reads Git objects rather than local working files. It checks CSV row widths, parses JSON and JSONL, tests NPZ archive CRCs, indexes Markdown headings and compares stored checksums. The CSV scan counted 305,278 nonempty rows after headers. There were 1,144 NPZ archives and 321 Markdown files. These are not replication counts or a semantic validation of every result.

Of 2,895 prior checksum entries, 2,863 matched Git bytes directly. Twenty-three matched a conversion to CRLF and nine matched a final-line CRLF conversion. No unresolved content mismatch remained under these explicit transformations. The original manifests remain unchanged.

### An invariant caught an accounting defect

In an initial lag diagnostic in A161, the never-buy policy appeared to gain approximately .00225 when observation delivery was delayed. With shared noise and no orders its trajectory and fees must be unchanged. The delayed evaluator had charged squared state after clipping, whereas the instantaneous evaluator used squared state before clipping. We now charge the original transition score with its built-in price set to zero and charge the current order separately.

Recomputing the identical seed set restored exact no-purchase equality. All 1,408 zero-delay records were unchanged. We retain the rejected table as invalid_delay.csv. No corrected lag outcome entered the six zero-delay primary tests. This check supplements, rather than replaces, verification of the historical termination billing fix.

---

## Comparator choice and task removal

A161 allocates 75% of training transitions to fitting and 25% to closed-loop validation, compared to a direct learner using all transitions for fitting. Both selection menus contain three fixed candidates and share the same validation cost. Replacing the fourth candidate alone changed the two new tasks' average return by −.000003 [−.000023, +.000017]. Changing the entire budget allocation relative to direct MSE gave +.001444 [+.001188, +.001700]. These quantities address different questions. In tracking, neither menu chose its adaptive slot.

The direct contrast on the familiar set was −.000285. A paired percentile bootstrap across 10,000 draws gave a pointwise interval of approximately [−.000592, −.000006], while the protected t interval crossed zero. Both resampling method and multiplicity differ. We retain the protected result for inference. The sign of the budget change on the new pair reverses when tracking is omitted. Resampling seeds cannot address that source of uncertainty.

Paper A's calibration screen offers another example. Five prespecified comparisons passed against a baseline that changed with noise scale. The gate lost .00106 on average to the same always-recalibrate comparator across all scales. A conditional success claim and a portfolio-level comparison must not be interchanged.

### Audit limits

[Online evaluation budgets](https://proceedings.mlr.press/v162/kurenkov22a.html) and [statistical reporting](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html) motivate these checks. We do not claim a new statistical test. Our archival summaries reuse experiments reported in A and B. A standalone audit paper would need independent implementations and a prospective benchmark beyond this project.

### Proposed independent test (not yet run)

Freeze comparator menus, search budgets and environment weights before any new test. Repeat the analysis in two independent codebases. Report paired seed differences within tasks and resample task families separately. Compare fixed-reference results with conditional contrasts and publish all exclusions. With too few task families, report task-specific estimates without claiming population transfer.

**A166 audit.** Four fixed-rate SAC arms shared ten new draws. Reward correction added .00864 to actor-only training but the interaction interval [−.01222, .00177] included zero. Superiority to one component alone does not establish synergy. The additional signal rule had a validation choice and is excluded from the four-test family.
