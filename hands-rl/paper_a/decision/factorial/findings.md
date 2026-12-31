## The actor term improves SAC on its own

Each actor was evaluated on 4,000 fresh paths per regime. First average seven regime scores within a training draw. Then compute differences between cells. Four two-sided paired t intervals use a Bonferroni family error of .05. The ten training blocks, rather than individual episodes, are the units of analysis.

| Contrast | Return difference | Adjusted interval | Positive pairs |
|---|---:|---:|---:|
| Actor only vs base | +.10948 | [.06385, .15511] | 10/10 |
| Reward only vs base | +.01386 | [.00422, .02350] | 9/10 |
| Both vs actor only | +.00864 | [.00269, .01459] | 9/10 |
| Interaction | −.00522 | [−.01222, .00177] | 3/10 |

The interaction subtracts the reward effect without the actor intervention from the reward effect with it. The combined intervention improved over actor-only training, yet the interval for superadditivity crossed zero. Neither equivalence nor antagonism is established. The actor-only contrast also increased mean lower-decile return by .34728 and reduced spending by .06126 descriptively.

### A failure against a simple policy

On the same paths, a post hoc policy used clip(k |v| w, 0, 1), choosing k from {.5, 1} on validation. Its return was −2.18099 versus −2.41681 for the combined policy. The neural policy reduced mean non-fee cost by .11693 but increased spending by .35275. Under degraded signals it lost .68796 in return, with higher costs in both components. The rule received a validation choice and the neural cells had fixed hyperparameters. This is a diagnostic, outside the four primary tests.

### Interpretation

The clearest improvement within SAC comes from penalizing costly actions. This separate experiment does not rescue the earlier fitted critic selector. All four cells used the same simulator and update density. The data cannot establish a result for another optimizer, a separate physical system or a wider hyperparameter search.
