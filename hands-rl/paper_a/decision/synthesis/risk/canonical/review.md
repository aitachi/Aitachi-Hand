## Transfer across locomotion systems

Each distinct option uses 80 nominal paths per motor. Selection maximizes mean plus lower-decile return. Test on 500 new paths per distinct schedule. Reprice the same paths because purchase decisions and physical dynamics ignore fees. The mean is affine in the price multiplier. The empirical lower-decile mean is concave as the minimum over subset means of 50 paths. Neither fact guarantees a constant ordering across tariffs.

| Risk minus tuned prefix | Mean | Lower decile |
|---|---:|---:|
| Hopper PPO | −.0610 | −.0739 |
| Hopper SAC | +.0284 | +.0061 |
| Hopper TD3 | +.1419 | +.1026 |
| Walker2d PPO | +.0332 | −.0240 |
| Walker2d SAC | −.0350 | −.1608 |
| Walker2d TD3 | −.0103 | −.0842 |
| Ant PPO | +.2041 | +.3283 |
| Ant SAC | +.2341 | −.0113 |
| Ant TD3 | +.1208 | +.0455 |

Equal averages over nominal and doubled prices show four joint directional gains and three joint declines. None of 18 Bonferroni paired intervals excluded zero (family .05, df=2). Against the mean ranking, 19 of 27 selected schedules were identical. Four cells tied throughout, three lost on both endpoints and two traded mean for tail. No cell improved both. All Ant TD3 risk schedules selected zero promoted stages, so their gain over prefix cannot demonstrate useful ordering.

We counted 102,480 validation and 81,000 test trajectories, excluding 9,000 batch padding slots. A direct triple-price replay of the selected risk arm agreed within 2e−7. Next, isolate decisions near the crossing on independent controllers, with a fixed calibration budget and uncertainty estimates for the score gaps.
