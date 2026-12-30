## 12 · Transporting a calibration decision

We crossed five source and five deployment reliabilities on 128 new blocks using Section 11 budgets. The old rule used source calibration only. Its matched counterpart used the same number of paired outcomes under deployment reliability, without access to deployment labels. This is a diagnostic with contemporary calibration available, not an online drift detector.

**Matched minus old linear net points.** Rows give calibration reliability, columns deployment reliability. Positive entries favor replacement. The diagonal is zero by construction.

| Source ↓ | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | −.00327 | −.00106 | .00789 | .02336 |
| 0.25 | .00603 | 0 | −.00049 | .00570 | .01861 |
| 0.5 | .01229 | .00327 | 0 | .00318 | .01312 |
| 0.75 | .02158 | .00849 | .00117 | 0 | .00572 |
| 1 | .02938 | .01321 | .00234 | −.00233 | 0 |

For a block let Aᵢ be the decision to enable high-warning purchases at calibration level i, and Gⱼ the test gain of following high at level j. The recovery is (Aⱼ−Aᵢ)Gⱼ. Summing over all ordered unequal pairs and dividing by K(K−1) yields the sample covariance of A and G across K levels. This identity explains why average recovery can be positive even when replacement hurts in some cells.

Average recovery was +0.00954 [0.00781, 0.01127] for declines and +0.00728 [0.00565, 0.00891] for increases. Matched linear beat skipping by 0.00511 [0.00370, 0.00651] but its difference from matched greedy was 0.00077 [−0.00026, 0.00180]. Intervals protect four paired tests at family error 0.05. Thus calibration transport loss replicated in both directions. Superiority over both controls failed. Calibration labels were free in this simulation.
