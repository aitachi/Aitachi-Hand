## 13 · Paying for calibration with one outcome per trial

A simulator can score buying and skipping for the same case. A deployed learner usually sees one outcome. We used 160 fresh blocks at shock 0.35 and zero delay. Each block averaged the 20 unequal source–target reliability pairs. The old linear gate used 1,152 historical paired draws. Refresh randomized half the high warnings (rounded down) among 1,152 current pilot contexts to buy late. The remaining 9,216 contexts used the selected gate. Every purchase cost one point. Scores include pilot outcomes. The historical log was a common sunk resource.

Greedy opened when the difference of observed arm means exceeded one point. Guard additionally required a margin of 1.645 standard errors. A privileged diagnostic instead used both potential outcomes on the same high-warning cases. All three shared pilot actions and charges.

| Greedy minus reference | Difference | Simultaneous interval |
|---|---:|---:|
| Old linear gate | +0.00117 | [−0.00037, +0.00270] |
| Always skip | −0.00289 | [−0.00461, −0.00118] |
| Guard | −0.00223 | [−0.00379, −0.00067] |
| Privileged greedy | −0.00609 | [−0.00782, −0.00436] |

Two-sided paired block intervals protect four contrasts at family error 0.05. Practical recovery failed. The pilot averaged 143.41 purchases and −5.53 total points relative to skipping. Deployment alone averaged −0.00266 per context. Removing pilot accounting alone cannot explain the loss.

Let D be test gain from always following high, and A and P the observed and privileged binary gates. The total difference per context equals (8/9)(A−P)D because pilot terms cancel. Thus the information penalty here measures changed decisions, holding charges fixed. It does not establish that every single-outcome estimator must lose. Results concern frozen motors, one pilot budget and one feedback design.
