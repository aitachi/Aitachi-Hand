# Fit 8 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 1.081000e-02  0.000000e+00  7.845000e-02  8.636300e-01  8.392619e+01]
 [ 9.419000e-02  0.000000e+00  4.538000e-01  8.036800e-01  8.306005e+01]
 [-1.200000e-04  0.000000e+00 -7.340000e-03  7.033300e-01  8.478700e+01]]
~~~

R8 loses PPO gain versus R5 and misses TRPO. Limit the gate to avoid overshooting the base.
