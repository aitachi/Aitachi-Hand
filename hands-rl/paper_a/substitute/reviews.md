# Fit 1 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 1.680000e-02  0.000000e+00  1.151900e-01  4.171900e-01  8.988935e+01]
 [ 4.923000e-02  0.000000e+00  2.398100e-01  4.561100e-01  8.984583e+01]
 [-1.340000e-03  0.000000e+00 -1.804000e-02 -5.287000e-02  8.210165e+01]]
~~~

Small gains for PPO and A2C, slight TRPO tail loss. Remove score weighting to isolate feature effects.

~~~json
{}
~~~


# Fit 2 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 8.830000e-03  0.000000e+00  5.000000e-02  3.961700e-01  7.703499e+01]
 [ 1.543000e-02  0.000000e+00  1.053800e-01  2.039900e-01  8.085378e+01]
 [-3.000000e-04  0.000000e+00  5.900000e-04  1.875300e-01  8.049982e+01]]
~~~

Unweighted interaction gives near-zero TRPO change. Include time and signed state to resolve finite horizon effects.

~~~json
{"weight": 0, "score": 0}
~~~


# Fit 3 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[5.781000e-02 0.000000e+00 2.751100e-01 5.670700e-01 6.905977e+01]
 [9.072000e-02 0.000000e+00 3.671300e-01 5.264800e-01 7.048556e+01]
 [1.680000e-03 0.000000e+00 2.214000e-02 3.515000e-02 6.837363e+01]]
~~~

All score directions positive with temporal features. Restore likelihood-score weighting at equal regularization.

~~~json
{"features": 3, "weight": 0, "score": 0}
~~~


# Fit 4 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 2.842000e-02  0.000000e+00  1.486300e-01  4.034000e-01  7.373833e+01]
 [ 1.038200e-01  0.000000e+00  4.558200e-01  4.740900e-01  7.435300e+01]
 [ 1.790000e-03  0.000000e+00 -1.060000e-03  3.052100e-01  7.044023e+01]]
~~~

TRPO lowest tail nudges negative. Reduce weighting and loosen ridge shrinkage on temporal coefficients.

~~~json
{"features": 3, "weight": 0.5, "score": 0.5}
~~~


# Fit 5 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[1.202800e-01 0.000000e+00 6.096800e-01 9.880500e-01 8.455938e+01]
 [1.005500e-01 0.000000e+00 5.322000e-01 1.016100e+00 8.340550e+01]
 [3.790000e-03 0.000000e+00 4.244000e-02 7.549700e-01 8.533809e+01]]
~~~

R5 improves all three lower tails. Reduce candidate regularization again to probe bias.

~~~json
{"features": 3, "weight": 0.25, "score": 0.25, "ridge": 0.2}
~~~


# Fit 6 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 1.005100e-01  0.000000e+00  5.011000e-01  1.187260e+00  7.954193e+01]
 [ 1.661200e-01  0.000000e+00  7.911800e-01  1.114720e+00  7.933640e+01]
 [-4.080000e-03  0.000000e+00 -6.755000e-02  5.816800e-01  7.933810e+01]]
~~~

R6 hurts TRPO while helping A2C. Return to R5 regularization and increase confidence penalty.

~~~json
{"features": 3, "weight": 0.25, "score": 0.25, "ridge": 0.05}
~~~


# Fit 7 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 3.826000e-02  0.000000e+00  2.324100e-01  7.786200e-01  6.371316e+01]
 [ 1.242200e-01  0.000000e+00  5.333100e-01  8.871500e-01  6.412911e+01]
 [-2.300000e-03  0.000000e+00 -3.469000e-02  2.625200e-01  6.344043e+01]]
~~~

R7 suppresses acceptance but does not recover TRPO. Test unweighted temporal ridge with R5 shrinkage.

~~~json
{"features": 3, "weight": 0.25, "score": 0.25, "ridge": 0.2, "penalty": 2}
~~~


# Fit 8 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 1.081000e-02  0.000000e+00  7.845000e-02  8.636300e-01  8.392619e+01]
 [ 9.419000e-02  0.000000e+00  4.538000e-01  8.036800e-01  8.306005e+01]
 [-1.200000e-04  0.000000e+00 -7.340000e-03  7.033300e-01  8.478700e+01]]
~~~

R8 loses PPO gain versus R5 and misses TRPO. Limit the gate to avoid overshooting the base.

~~~json
{"features": 3, "weight": 0, "score": 0, "ridge": 0.2, "penalty": 1}
~~~


# Fit 9 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 1.117000e-02  0.000000e+00  6.220000e-02  6.788100e-01  6.483893e+01]
 [ 7.431000e-02  0.000000e+00  3.868000e-01  6.796900e-01  6.470522e+01]
 [-2.980000e-03  0.000000e+00 -4.679000e-02  3.532300e-01  6.463129e+01]]
~~~

Low cap reduced gain without recovering TRPO. Probe extrapolation with milder uncertainty discount.

~~~json
{"features": 3, "weight": 0.25, "score": 0.25, "ridge": 0.2, "limit": 0.65}
~~~


# Fit 10 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[7.766000e-02 0.000000e+00 3.834700e-01 7.998000e-01 9.513200e+01]
 [1.368400e-01 0.000000e+00 6.054800e-01 1.115170e+00 9.415328e+01]
 [7.450000e-03 0.000000e+00 9.395000e-02 1.938620e+00 9.669998e+01]]
~~~

Best minimum family score so far. Remove the dispersion penalty to test whether it suppresses improvements.

~~~json
{"features": 3, "weight": 0.25, "score": 0.25, "ridge": 0.2, "limit": 1.2, "penalty": 0.5}
~~~


# Fit 11 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[7.2830000e-02 0.0000000e+00 3.7760000e-01 1.0558200e+00 1.0568114e+02]
 [8.1370000e-02 0.0000000e+00 3.5274000e-01 1.0463400e+00 1.0428636e+02]
 [7.0200000e-03 0.0000000e+00 1.0376000e-01 9.1627000e-01 1.0592863e+02]]
~~~

R11 uses extrapolation on average and improves TRPO tail but reduces A2C gain. Restore penalty and test higher maximum.

~~~json
{"features": 3, "weight": 0.25, "score": 0.25, "ridge": 0.2, "limit": 1.2, "penalty": 0}
~~~


# Fit 12 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 8.502000e-02  0.000000e+00  5.240900e-01  1.117390e+00  9.566344e+01]
 [ 1.287200e-01  0.000000e+00  5.486800e-01  1.104920e+00  9.425281e+01]
 [-6.500000e-04  0.000000e+00 -2.295000e-02  5.817400e-01  9.610027e+01]]
~~~

Higher cap again loses TRPO. Return to 1.2 and clip extreme influence weights at two.

~~~json
{"features": 3, "weight": 0.25, "score": 0.25, "ridge": 0.2, "limit": 1.5, "penalty": 0.5}
~~~


# Fit 13 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 2.410000e-02  0.000000e+00  1.265600e-01  8.311000e-01  9.589382e+01]
 [ 5.365000e-02  0.000000e+00  3.107100e-01  9.858600e-01  9.466342e+01]
 [-6.200000e-04  0.000000e+00 -2.843000e-02  3.239400e-01  9.612302e+01]]
~~~

Severe influence clipping weakened all three. Raise score weighting and restore cap six.

~~~json
{"features": 3, "weight": 0.25, "score": 0.25, "ridge": 0.2, "limit": 1.2, "penalty": 0.5, "cap": 2}
~~~


# Fit 14 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[1.125500e-01 0.000000e+00 5.775000e-01 1.267500e+00 9.585181e+01]
 [1.365300e-01 0.000000e+00 6.056900e-01 1.170590e+00 9.366426e+01]
 [5.180000e-03 0.000000e+00 7.640000e-02 8.792300e-01 9.587500e+01]]
~~~

R14 recovers all three but minimum trails R10. Increase influence contribution toward full score weighting.

~~~json
{"features": 3, "weight": 0.65, "score": 0.65, "ridge": 0.2, "limit": 1.2, "penalty": 0.5}
~~~


# Fit 15 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[8.153000e-02 0.000000e+00 3.491500e-01 8.539800e-01 9.318700e+01]
 [1.880100e-01 0.000000e+00 8.773200e-01 1.203100e+00 9.204858e+01]
 [4.360000e-03 0.000000e+00 4.607000e-02 2.923500e-01 9.075316e+01]]
~~~

R15 favors A2C but not the weakest family. Separate fit weights and trust weights with moderate regularization.

~~~json
{"features": 3, "weight": 0.9, "score": 0.9, "ridge": 0.2, "limit": 1.2, "penalty": 0.5}
~~~


# Fit 16 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[3.524000e-02 0.000000e+00 1.969300e-01 8.273400e-01 9.622681e+01]
 [1.238500e-01 0.000000e+00 5.380900e-01 8.425800e-01 9.340203e+01]
 [1.034000e-02 0.000000e+00 1.344400e-01 2.002400e-01 9.661520e+01]]
~~~

R16 improves the minimum to about 0.010. Check a stronger penalty with the decoupled weights.

~~~json
{"features": 3, "weight": 0.65, "score": 0.25, "ridge": 0.35, "limit": 1.2, "penalty": 0.5}
~~~


# Fit 17 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 5.235000e-02  0.000000e+00  2.512700e-01  7.815300e-01  8.736869e+01]
 [ 1.200000e-01  0.000000e+00  5.523600e-01  9.187500e-01  8.404283e+01]
 [ 1.200000e-04  0.000000e+00 -4.610000e-03  3.575700e-01  8.478836e+01]]
~~~

Higher penalty weakened worst-family performance. Disable extrapolation and retain R16 weights.

~~~json
{"features": 3, "weight": 0.65, "score": 0.25, "ridge": 0.35, "limit": 1.2, "penalty": 1}
~~~


# Fit 18 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 7.073000e-02  0.000000e+00  2.315700e-01  1.105810e+00  9.213386e+01]
 [ 1.484000e-01  0.000000e+00  6.914800e-01  8.556300e-01  9.100369e+01]
 [-4.070000e-03  0.000000e+00 -2.795000e-02  2.251600e-01  9.165405e+01]]
~~~

TRPO again negative when capped at one. Remove temporal features while restoring extrapolation to probe dependence.

~~~json
{"features": 3, "weight": 0.65, "score": 0.25, "ridge": 0.35, "limit": 1, "penalty": 0.5}
~~~


# Fit 19 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 4.762000e-02  0.000000e+00  2.697900e-01  9.880200e-01  9.833662e+01]
 [ 2.102500e-01  0.000000e+00  1.034640e+00  1.287800e+00  9.464397e+01]
 [-4.110000e-03  0.000000e+00 -7.181000e-02  7.807400e-01  9.922149e+01]]
~~~

Removing time terms favors A2C at the expense of TRPO tail. Repeat current leader R16 on independent random draws.

~~~json
{"features": 2, "weight": 0.65, "score": 0.25, "ridge": 0.35, "limit": 1.2, "penalty": 0.5}
~~~


# Fit 20 | PPO, A2C, TRPO

Score, success, low tail, return, gate (x100) relative to pooled ridge.

~~~
[[ 5.489000e-02  0.000000e+00  2.959500e-01  7.655700e-01  9.721855e+01]
 [ 1.141300e-01  0.000000e+00  6.057600e-01  9.393900e-01  9.479720e+01]
 [-1.450000e-03  0.000000e+00 -2.149000e-02  1.399100e-01  9.666500e+01]]
~~~

R16 replication loses the small TRPO improvement. Freeze by the prospective minimum and test all contrasts independently.

~~~json
{"features": 3, "weight": 0.65, "score": 0.25, "ridge": 0.35, "limit": 1.2, "penalty": 0.5}
~~~
