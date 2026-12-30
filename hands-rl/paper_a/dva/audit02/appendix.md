## 11 · The cost of rejecting a useful signal

The visible warning copies the latent uniform signal with probability r, otherwise it is independent uniform noise. Both sources exceed 0.75 with probability 0.25. Conditioning on a high warning therefore leaves the mixing probability unchanged. For late gain G relative to skipping, including the fee,

```
E[G | visible high] = r E[G | latent high] + (1−r) E[G].
```

This identity predicts a linear reliability response without learning. With zero delay and shock 0.35 we sampled 128 independent pairs of calibration and test blocks. Within each pair, five reliability levels shared trajectories. Each rule could buy only above 0.75. Fixed always followed high. Greedy required positive mean high-group gain on calibration data. Guard required that mean to exceed 1.645 standard errors. Linear regressed gain on all displayed warnings and required positive prediction at 0.875, the high-group mean warning. Rules never observed r.

| Reliability | Fixed | Greedy | Guard | Linear |
|---:|---:|---:|---:|---:|
| 0 | −0.03829 | −0.00507 | 0 | −0.00237 |
| 0.25 | −0.02141 | −0.00530 | −0.00011 | −0.00430 |
| 0.50 | −0.00428 | −0.00178 | +0.00005 | −0.00225 |
| 0.75 | +0.01265 | +0.00810 | +0.00140 | +0.00744 |
| 1 | +0.02967 | +0.02287 | +0.00572 | +0.02439 |

Entries average test gain per context over skipping. Each calibrated rule used 1,152 paired simulator outcomes before 9,216 test contexts. Averaging reliability levels equally, linear beat fixed by 0.00891 and guard by 0.00317. Against greedy the difference was 0.00081 [−0.00013, 0.00176] with two-sided Bonferroni intervals across three comparisons. Joint superiority failed. At full reliability guard accepted only 24 of 128 blocks. Calibration and deployment shared reliability. The experiment does not establish robustness to drift or motor improvement.
