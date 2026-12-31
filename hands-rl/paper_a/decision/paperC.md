# How baseline selection changes a reinforcement-learning result

**Paper C · Reproducibility and audit report**

## Abstract

We examine how distinct choices of comparator change the interpretation of a critic-selection experiment. The comparison uses common trajectories, three ridge penalties, a prediction-based selector, a paired decision rule and a fixed reference chosen on earlier replicates. The same final observations support a gain over one reference and a loss against another. We report the provenance and inferential limits of these contrasts, including reuse of earlier motor policies and the difference between simulation draws and training seeds.

In the seven development environments, the proposed policy gained 0.05830 in raw mean return over a conventional fixed penalty. It trailed a per-task fixed penalty selected on prior data by 0.00406. On two new equations, a positive pooled result against the global fixed winner coexisted with worse average return than the conventional fixed penalty. The difference illustrates the need to specify reference selection before examining final data.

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
