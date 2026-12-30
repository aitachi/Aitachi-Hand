# Fit 4 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 2.842000e-02  0.000000e+00  1.486300e-01  4.034000e-01  7.373833e+01]
 [ 1.038200e-01  0.000000e+00  4.558200e-01  4.740900e-01  7.435300e+01]
 [ 1.790000e-03  0.000000e+00 -1.060000e-03  3.052100e-01  7.044023e+01]]
~~~

TRPO lowest tail nudges negative. Reduce weighting and loosen ridge shrinkage on temporal coefficients.
