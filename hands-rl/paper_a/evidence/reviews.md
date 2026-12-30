# Fit 1 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[-2.827000e-02  0.000000e+00 -1.774300e-01 -2.564600e-01  3.754603e+01]
 [-1.401000e-02  0.000000e+00 -9.083000e-02 -1.247700e-01  3.440842e+01]
 [ 2.450000e-03  0.000000e+00  5.924000e-02 -1.104700e-01  3.478472e+01]]
~~~

Large unconditional increase weakens PPO and A2C. Reduce the multiplier to 15.

~~~json
{"dynamic": 100}
~~~

# Fit 2 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[-9.94000e-03  0.00000e+00 -5.93400e-02 -5.45400e-02  5.69587e+00]
 [-9.62000e-03  0.00000e+00 -4.27200e-02 -4.17900e-02  5.59166e+00]
 [-3.30000e-04  0.00000e+00 -7.96000e-03 -2.03200e-02  5.90159e+00]]
~~~

Both actor gradients still lose. Lower the floor and retain the same response to disagreement.

~~~json
{"dynamic": 15}
~~~

# Fit 3 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 1.496000e-02  0.000000e+00  1.076000e-01  3.364000e-01 -2.585050e+01]
 [ 1.087000e-02  0.000000e+00  8.477000e-02  2.284700e-01 -2.575457e+01]
 [-9.900000e-04  0.000000e+00 -9.250000e-03  3.678200e-01 -2.585709e+01]]
~~~

Lower ridge helps both actor methods but TRPO is slightly negative. Check smaller floor.

~~~json
{"dynamic": 15, "ridge": 0.08}
~~~

# Fit 4 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[-4.400000e-03  0.000000e+00 -4.780000e-03  3.056600e-01 -3.269811e+01]
 [ 2.199000e-02  0.000000e+00  1.305500e-01  3.063800e-01 -3.269998e+01]
 [ 4.020000e-03  0.000000e+00  3.347000e-02  5.362300e-01 -3.270292e+01]]
~~~

R4 recovers TRPO at cost to PPO. Try intermediate ridge and selective shrinkage along unstable coefficients.

~~~json
{"dynamic": 15, "ridge": 0.02}
~~~

# Fit 5 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[-2.230000e-03  0.000000e+00 -9.890000e-03  1.910400e-01 -2.928744e+01]
 [ 3.880000e-03  0.000000e+00  2.725000e-02  1.896500e-01 -2.922722e+01]
 [-8.700000e-04  0.000000e+00 -1.492000e-02 -6.934000e-02 -2.926271e+01]]
~~~

Diagonal shrinkage weakened two tails. Remove it and increase Gaussian score influence.

~~~json
{"dynamic": 15, "ridge": 0.05, "diag": 0.5}
~~~

# Fit 6 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 1.451000e-02  0.000000e+00  8.702000e-02  3.653600e-01 -2.937961e+01]
 [-5.500000e-04  0.000000e+00  3.000000e-03  2.725600e-01 -2.945290e+01]
 [-3.010000e-03  0.000000e+00 -3.746000e-02  2.115000e-01 -2.937852e+01]]
~~~

Near-total score weighting hurts TRPO. Check reduced influence at the same regularization.

~~~json
{"dynamic": 10, "ridge": 0.05, "weight": 0.9}
~~~

# Fit 7 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 9.960000e-03  0.000000e+00  5.971000e-02  3.308300e-01 -2.950086e+01]
 [ 2.042000e-02  0.000000e+00  1.283400e-01  3.076200e-01 -2.954393e+01]
 [-3.330000e-03  0.000000e+00 -5.653000e-02 -7.206000e-02 -2.955503e+01]]
~~~

Reducing influence helps A2C but TRPO tail still declines. Test partial out-of-fold correction.

~~~json
{"dynamic": 10, "ridge": 0.05, "weight": 0.4}
~~~

# Fit 8 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 4.610000e-03  0.000000e+00  5.078000e-02  3.589000e-01 -2.977775e+01]
 [-1.510000e-03  0.000000e+00  7.000000e-05  2.426200e-01 -2.976578e+01]
 [ 8.000000e-05  0.000000e+00 -7.040000e-03  2.392100e-01 -2.976746e+01]]
~~~

A2C changes sign with partial cross fitting. Test full opposite-fold prediction to isolate in-batch dependence.

~~~json
{"dynamic": 5, "ridge": 0.05, "weight": 0.55, "cross": 0.25}
~~~

# Fit 9 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 1.854000e-02  0.000000e+00  1.171600e-01  3.236100e-01 -2.975289e+01]
 [-1.585000e-02  0.000000e+00 -7.770000e-02  1.603400e-01 -2.976657e+01]
 [-6.550000e-03  0.000000e+00 -1.055700e-01  6.849700e-01 -2.977270e+01]]
~~~

Pure cross bypasses pooled dynamic regularization and hurts two families. Return to pooled prediction with the same fit weights.

~~~json
{"dynamic": 5, "ridge": 0.05, "weight": 0.55, "cross": 1}
~~~

# Fit 10 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 1.350000e-02  0.000000e+00  9.727000e-02  2.992300e-01 -2.975889e+01]
 [ 3.287000e-02  0.000000e+00  1.628500e-01  3.433800e-01 -2.975263e+01]
 [ 3.720000e-03  0.000000e+00  5.013000e-02  7.666400e-01 -2.977213e+01]]
~~~

R10 leads and all score changes are positive. Test tighter clipping of high influence samples.

~~~json
{"weight": 0.55, "ridge": 0.05, "dynamic": 5}
~~~

# Fit 11 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 7.220000e-03  0.000000e+00  2.654000e-02  2.943900e-01 -2.978339e+01]
 [ 1.042000e-02  0.000000e+00  6.199000e-02  2.114500e-01 -2.977943e+01]
 [ 1.660000e-03  0.000000e+00  2.426000e-02  8.082900e-01 -2.979081e+01]]
~~~

R11 remains positive but score gains shrink. Allow larger score weights before clipping.

~~~json
{"weight": 0.55, "ridge": 0.05, "dynamic": 5, "cap": 3}
~~~

# Fit 12 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 3.830000e-03  0.000000e+00  2.340000e-02  3.650200e-01 -2.974401e+01]
 [ 4.620000e-02  0.000000e+00  2.481300e-01  3.202000e-01 -2.973397e+01]
 [ 2.030000e-03  0.000000e+00  3.346000e-02 -4.898000e-02 -2.976773e+01]]
~~~

Higher clipping point favors A2C but reduces TRPO return. Increase dynamic penalty at fixed influence cap.

~~~json
{"weight": 0.55, "ridge": 0.05, "dynamic": 5, "cap": 10}
~~~

# Fit 13 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 3.843000e-02  0.000000e+00  2.196000e-01  3.279700e-01 -2.869560e+01]
 [ 3.649000e-02  0.000000e+00  2.037200e-01  3.527000e-01 -2.875060e+01]
 [ 1.940000e-03  0.000000e+00  1.621000e-02  5.350600e-01 -2.869904e+01]]
~~~

R13 leads across mean score and has positive returns for all three. Test doubling the disagreement coefficient.

~~~json
{"weight": 0.55, "ridge": 0.05, "dynamic": 25, "cap": 10}
~~~

# Fit 14 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 4.020000e-03  0.000000e+00  3.367000e-02  2.601700e-01 -2.737643e+01]
 [ 2.414000e-02  0.000000e+00  1.256700e-01  3.732500e-01 -2.717006e+01]
 [ 1.490000e-03  0.000000e+00  1.122000e-02  4.808400e-01 -2.772253e+01]]
~~~

Doubling weakens mean score. Add small coordinate penalty to R13 instead.

~~~json
{"weight": 0.55, "ridge": 0.05, "dynamic": 50, "cap": 10}
~~~

# Fit 15 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 1.903000e-02  0.000000e+00  1.122800e-01  3.975800e-01 -2.863280e+01]
 [ 1.452000e-02  0.000000e+00  9.169000e-02  2.413800e-01 -2.869509e+01]
 [-7.800000e-04  0.000000e+00 -7.600000e-03  2.689000e-01 -2.874548e+01]]
~~~

Coordinate penalty did not improve TRPO. Remove time features and retain signed terms for a simpler basis.

~~~json
{"weight": 0.55, "ridge": 0.05, "dynamic": 25, "cap": 10, "diag": 0.1}
~~~

# Fit 16 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 5.830000e-03  0.000000e+00  6.281000e-02  2.549100e-01 -2.867919e+01]
 [ 3.384000e-02  0.000000e+00  1.879400e-01  3.466000e-01 -2.877777e+01]
 [-3.160000e-03  0.000000e+00 -4.581000e-02  2.072800e-01 -2.877604e+01]]
~~~

Without time terms TRPO declines. Restore time and raise the influence mixture slightly.

~~~json
{"weight": 0.55, "ridge": 0.05, "dynamic": 25, "cap": 10, "features": 2}
~~~

# Fit 17 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 4.960000e-03  0.000000e+00  4.042000e-02  4.149400e-01 -2.871397e+01]
 [ 3.218000e-02  0.000000e+00  1.410600e-01  4.798700e-01 -2.849936e+01]
 [ 1.020000e-03  0.000000e+00  2.792000e-02  3.604000e-02 -2.859792e+01]]
~~~

Positive scores with higher influence but small PPO change. Reduce floor from R13 and restore moderate weighting.

~~~json
{"weight": 0.7, "ridge": 0.05, "dynamic": 25, "cap": 10}
~~~

# Fit 18 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 3.490000e-02  0.000000e+00  1.997700e-01  5.596200e-01 -3.056578e+01]
 [ 4.026000e-02  0.000000e+00  2.227200e-01  3.231500e-01 -3.060383e+01]
 [ 2.800000e-03  0.000000e+00  2.944000e-02  2.379500e-01 -3.060680e+01]]
~~~

R18 close to R13 on all three with positive tails. Test weaker adaptation before independent repeat.

~~~json
{"weight": 0.55, "ridge": 0.035, "dynamic": 25, "cap": 10}
~~~

# Fit 19 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 4.300000e-03  0.000000e+00  1.708000e-02  4.953000e-01 -3.108205e+01]
 [ 3.460000e-03  0.000000e+00  2.275000e-02  3.342700e-01 -3.107440e+01]
 [ 3.530000e-03  0.000000e+00  5.516000e-02  4.069200e-01 -3.107678e+01]]
~~~

R19 shows weak gains. Repeat current mean leader R18 on fresh starts to expose selection variability.

~~~json
{"weight": 0.55, "ridge": 0.035, "dynamic": 12, "cap": 10}
~~~

# Fit 20 | PPO, A2C, TRPO

Score, success, low tail, return and lambda change (x100) versus fixed.

~~~
[[ 1.860000e-02  0.000000e+00  1.164700e-01  4.624700e-01 -3.060150e+01]
 [ 3.387000e-02  0.000000e+00  1.847600e-01  4.007100e-01 -3.052837e+01]
 [ 1.230000e-03  0.000000e+00  3.386000e-02  9.285000e-02 -3.063807e+01]]
~~~

R18 replication positive but attenuated, especially PPO. Freeze by mean and compare with an identical fixed floor.

~~~json
{"weight": 0.55, "ridge": 0.035, "dynamic": 25, "cap": 10}
~~~