# Fit 2 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 8.830000e-03  0.000000e+00  5.000000e-02  3.961700e-01  7.703499e+01]
 [ 1.543000e-02  0.000000e+00  1.053800e-01  2.039900e-01  8.085378e+01]
 [-3.000000e-04  0.000000e+00  5.900000e-04  1.875300e-01  8.049982e+01]]
~~~

Unweighted interaction gives near-zero TRPO change. Include time and signed state to resolve finite horizon effects.
