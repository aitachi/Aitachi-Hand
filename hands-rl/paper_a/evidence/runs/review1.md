# Fit 1 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[-2.827000e-02  0.000000e+00 -1.774300e-01 -2.564600e-01  3.754603e+01]
 [-1.401000e-02  0.000000e+00 -9.083000e-02 -1.247700e-01  3.440842e+01]
 [ 2.450000e-03  0.000000e+00  5.924000e-02 -1.104700e-01  3.478472e+01]]
~~~

Large unconditional increase weakens PPO and A2C. Reduce the multiplier to 15.
