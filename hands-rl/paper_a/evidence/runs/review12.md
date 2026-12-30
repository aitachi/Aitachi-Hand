# Fit 12 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 3.830000e-03  0.000000e+00  2.340000e-02  3.650200e-01 -2.974401e+01]
 [ 4.620000e-02  0.000000e+00  2.481300e-01  3.202000e-01 -2.973397e+01]
 [ 2.030000e-03  0.000000e+00  3.346000e-02 -4.898000e-02 -2.976773e+01]]
~~~

Higher clipping point favors A2C but reduces TRPO return. Increase dynamic penalty at fixed influence cap.
