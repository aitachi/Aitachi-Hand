# Fit 7 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 9.960000e-03  0.000000e+00  5.971000e-02  3.308300e-01 -2.950086e+01]
 [ 2.042000e-02  0.000000e+00  1.283400e-01  3.076200e-01 -2.954393e+01]
 [-3.330000e-03  0.000000e+00 -5.653000e-02 -7.206000e-02 -2.955503e+01]]
~~~

Reducing influence helps A2C but TRPO tail still declines. Test partial out-of-fold correction.
