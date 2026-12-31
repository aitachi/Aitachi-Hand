## A deadline correction does not rescue transfer

Test each frozen option on 500 common paths per motor and price. Average the nominal and double-price statistics equally. Tail denotes the average of the worst 50 returns per profile. All values below refer to the same one-step delay.

| Schedule | Mean | Tail | Bill | Orders |
|---|---:|---:|---:|---:|
| Selected rotation | .4822 | −.3668 | .5612 | 6.59 |
| Selected prefix | .8931 | .3704 | .5686 | 4.01 |
| Selected price ceiling | .7970 | .0367 | .4208 | 3.82 |
| Unshifted | .4363 | −.4128 | .5914 | 6.92 |
| Advance by one | .4463 | −.4055 | .5683 | 6.62 |
| Rotation without terminal cap | .4505 | −.4024 | .5929 | 7.00 |

The cap removed 5,814 orders over 18,000 paired paths including triple price, leaving every physical return unchanged. Its primary mean gain of .0317 equals its fee saving. Yet all 12 motors lost to each tuned control on both primary endpoints. The rotation minus prefix mean was −.4110 [−.6347, −.1872] and tail −.7372 [−1.4476, −.0267]. Against the ceiling these were −.3148 [−.4632, −.1664] and −.4035 [−.7018, −.1052]. Intervals use paired t statistics with 11 degrees of freedom and Bonferroni family .05. The two-sided exact sign test gives 2/4096 per endpoint under independent fair signs.

The prefix earned .4184 more physical utility at .0074 extra cost. Triple-price net means also favored the prefix (.3154) over rotation (−.0255). Eight motors selected a zero-length prefix, retaining the .1 floor. A mismatch in purchase volume is plausible. The next test should vary volume independently of timing and include rejection of the pooled prior. These results concern one archived motor family and a short custom horizon.
