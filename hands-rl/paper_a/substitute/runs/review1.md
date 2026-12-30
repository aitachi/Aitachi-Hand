# Fit 1 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 1.680000e-02  0.000000e+00  1.151900e-01  4.171900e-01  8.988935e+01]
 [ 4.923000e-02  0.000000e+00  2.398100e-01  4.561100e-01  8.984583e+01]
 [-1.340000e-03  0.000000e+00 -1.804000e-02 -5.287000e-02  8.210165e+01]]
~~~

Small gains for PPO and A2C, slight TRPO tail loss. Remove score weighting to isolate feature effects.
