## 17  Calibration rarely pays for itself on Ant

We fit on six of nine DVA motors per fold, excluding the target seed across PPO, SAC and TD3. Per included motor we use 160 teacher starts, 80 paired starts to fit the score and 40 to choose the source threshold. Nine other archived motors supplied 60 local starts each per lag, then 200 new starts per condition. The gate orders at the first strict crossing. The grid chooses one purchase time or refusal. We froze all choices before testing. Bars are paired percentile intervals from 20,000 within-motor resamples, Bonferroni adjusted over 24 comparisons. They condition on the fitted policies.

![Conditional mean and tail gains with and without amortized calibration fees](ant_bill.png)

At price .055 the local rule buys on 21–43% of starts. Against source transfer both online point estimates rise in three cells. The estimated volumes needed to recover local bills are 1,393 starts for immediate delivery with shocks, 926 for clean delayed delivery and 2,131 for delayed delivery with shocks. In the remaining cell both online gains are negative. These are point estimates, without uncertainty guarantees.

All eight billed contrasts against refusal have negative upper limits. All eight grid intervals include zero. Even without the local bill, mean return trails refusal in every cell. Reselecting both menus at .005 and .165 preserves that last result. Local selection beats shuffled labels on both endpoints in three cells but loses on both with clean immediate delivery. Dropping odd stages from the grid does not change either delayed result.

**Tail substitution.** Holding each reference's tail fixed flips six of twelve online point estimates. For clean immediate delivery against the grid, 32.2% of tail starts change. The apparent +.351 becomes −.201. The identity in Section 16 accounts for the entire .552 gap. This diagnostic uses the same paths as the primary test.
