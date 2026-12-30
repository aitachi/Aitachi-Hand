# Fit 11 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[7.2830000e-02 0.0000000e+00 3.7760000e-01 1.0558200e+00 1.0568114e+02]
 [8.1370000e-02 0.0000000e+00 3.5274000e-01 1.0463400e+00 1.0428636e+02]
 [7.0200000e-03 0.0000000e+00 1.0376000e-01 9.1627000e-01 1.0592863e+02]]
~~~

R11 uses extrapolation on average and improves TRPO tail but reduces A2C gain. Restore penalty and test higher maximum.
