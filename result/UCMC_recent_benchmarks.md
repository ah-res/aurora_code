# UCMC Recent Benchmark Results

This note summarizes the two reproducible benchmark scripts added under `py_scripts/`:

- `py_scripts/benchmark_ucmc_chebyshev_moments.py`
- `py_scripts/benchmark_ucmc_forced_scale.py`

Both scripts use cached molecular data and saved FCI spectra. They do not regenerate molecular integrals or training data.

## 1. Chebyshev Moment Benchmark

Command:

```bash
MPLCONFIGDIR=/tmp /home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/benchmark_ucmc_chebyshev_moments.py
```

Purpose:

Compare UCMC-continued Chebyshev moments against Chebyshev moments generated directly from the cached Hamiltonian with the same center and scale:

```text
true_n = <q | T_n((H - E0 - center) / scale) | q>
```

The benchmark shows that the known region `n < 24` matches well, while the UCMC-predicted tail `n >= 24` diverges immediately from the Hamiltonian-generated moments.

### Moment Error Summary

| Dataset | Direction | Safety factor | Known max error, `n<24` | Tail max error, `n>=24` | Tail MAE, `n>=24` |
| --- | ---: | ---: | ---: | ---: | ---: |
| H2O | X | 1.46410000 | 7.76191472e-09 | 7.97321585e+07 | 5.95178837e+06 |
| H2O | Y | 1.77156100 | 1.55375850e-08 | 5.16527482e+08 | 3.72535351e+07 |
| H2O | Z | 1.00000000 | 2.69007039e-13 | 1.90378941e-02 | 3.82220962e-03 |
| NH3 | X | 2.14358881 | 3.00823083e-09 | 1.71109039e+09 | 1.12346380e+08 |
| NH3 | Y | 2.59374246 | 3.30256017e-10 | 7.38176999e+09 | 4.73004402e+08 |
| NH3 | Z | 1.94871710 | 5.11151160e-09 | 9.24121836e+09 | 5.97144076e+08 |

### Example Rows: H2O X Direction

| n | Hamiltonian Chebyshev | UCMC Chebyshev | Difference |
| ---: | ---: | ---: | ---: |
| 20 | 4.86565009e-01 | 4.86565010e-01 | 9.13446263e-10 |
| 21 | -6.73608570e-02 | -6.73608599e-02 | -2.90987807e-09 |
| 22 | -2.81268867e-01 | -2.81268862e-01 | 4.76525525e-09 |
| 23 | 3.99451988e-01 | 3.99451996e-01 | 7.76191472e-09 |
| 24 | 9.56138827e-01 | 2.95523900e-01 | -6.60614927e-01 |
| 25 | 1.23115622e+00 | -2.22365301e-01 | -1.45352152e+00 |
| 26 | 2.74590642e+00 | -2.31500248e-01 | -2.97740667e+00 |
| 27 | 6.95304723e+00 | 2.07894909e-01 | -6.74515232e+00 |
| 28 | 1.55885194e+01 | 1.79599245e-01 | -1.54089202e+01 |
| 29 | 3.43415285e+01 | -1.84871737e-01 | -3.45264002e+01 |
| 30 | 7.72489997e+01 | -1.41119599e-01 | -7.73901193e+01 |

### Example Rows: NH3 X Direction

| n | Hamiltonian Chebyshev | UCMC Chebyshev | Difference |
| ---: | ---: | ---: | ---: |
| 20 | 7.44867292e-01 | 7.44867292e-01 | 3.15694137e-11 |
| 21 | -2.24059812e-02 | -2.24059816e-02 | -3.39150132e-10 |
| 22 | -6.62015598e-01 | -6.62015598e-01 | 2.83818968e-10 |
| 23 | 1.51917858e-01 | 1.51917861e-01 | 3.00823083e-09 |
| 24 | 9.46792263e-01 | 6.53427300e-01 | -2.93364963e-01 |
| 25 | 6.36388530e-01 | -7.61889176e-02 | -7.12577447e-01 |
| 26 | 1.09475541e+00 | -6.19208041e-01 | -1.71396345e+00 |
| 27 | 4.55122383e+00 | 8.17521004e-02 | -4.46947173e+00 |
| 28 | 1.23207187e+01 | 5.86352643e-01 | -1.17343661e+01 |
| 29 | 3.04821956e+01 | -8.66481618e-02 | -3.05688437e+01 |
| 30 | 7.95573888e+01 | -5.54888741e-01 | -8.01122776e+01 |

Interpretation:

The first 24 moments are not the issue. The UCMC extrapolated tail is the issue. It does not reproduce the Hamiltonian Chebyshev moment tail once extrapolation begins at `n=24`.

## 2. Forced Large-Scale UCMC Benchmark

Command:

```bash
MPLCONFIGDIR=/tmp /home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/benchmark_ucmc_forced_scale.py
```

Purpose:

Test whether using a very large Chebyshev scale fixes UCMC by keeping the Hamiltonian spectrum inside the bounded Chebyshev region. The script fixes:

```text
center = 25 eV
low_cutoff = 24
UCMC requested cutoff = 90
```

and tests forced scales:

```text
100, 250, 500, 1000, 5000, 10000 eV
```

### H2O Spectrum Metrics

| Method | Scale (eV) | Effective levels | Mode | Peak (eV) | MAE vs FCI | Max abs error | L2 error |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Naive MKCT N=24 | - | [24, 24, 24] | - | 22.12212212 | 7.35101860e-04 | 3.34987837e-02 | 1.10817723e-01 |
| Naive MKCT N=90 | - | [90, 90, 90] | - | 22.12212212 | 9.66763344e-14 | 9.54092361e-12 | 2.39271470e-11 |
| Forced UCMC | 100 | [11, 11, 19] | projected | 20.82082082 | 3.06588894e-02 | 1.00000000e+00 | 3.86848761e+00 |
| Forced UCMC | 250 | [6, 6, 14] | projected | 22.47247247 | 2.16708097e-02 | 9.66624823e-01 | 3.36513975e+00 |
| Forced UCMC | 500 | [5, 4, 15] | projected | 23.97397397 | 2.86609668e-02 | 1.00000000e+00 | 3.80581236e+00 |
| Forced UCMC | 1000 | [10, 12, 13] | projected | 20.82082082 | 2.12688384e-02 | 1.00000000e+00 | 3.30218915e+00 |
| Forced UCMC | 5000 | [11, 11, 12] | projected | 22.77277277 | 2.36705046e-02 | 9.99990799e-01 | 3.67765654e+00 |
| Forced UCMC | 10000 | [11, 11, 12] | projected | 23.12312312 | 2.38327265e-02 | 1.00000000e+00 | 3.67708407e+00 |

### NH3 Spectrum Metrics

| Method | Scale (eV) | Effective levels | Mode | Peak (eV) | MAE vs FCI | Max abs error | L2 error |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Naive MKCT N=24 | - | [24, 24, 24] | - | 24.67467467 | 9.06302971e-04 | 4.12052478e-02 | 1.19593579e-01 |
| Naive MKCT N=90 | - | [90, 90, 90] | - | 24.67467467 | 4.18484085e-05 | 1.67622850e-03 | 5.22756342e-03 |
| Forced UCMC | 100 | [17, 16, 17] | projected | 23.57357357 | 2.83241631e-02 | 1.00000000e+00 | 3.80349915e+00 |
| Forced UCMC | 250 | [6, 6, 6] | projected | 23.97397397 | 2.10742143e-02 | 9.99998056e-01 | 3.44948989e+00 |
| Forced UCMC | 500 | [5, 4, 5] | projected | 24.32432432 | 2.13264203e-02 | 9.61502518e-01 | 3.09097362e+00 |
| Forced UCMC | 1000 | [8, 13, 10] | projected | 21.22122122 | 2.82789349e-02 | 9.99721788e-01 | 4.03030795e+00 |
| Forced UCMC | 5000 | [11, 11, 11] | projected | 23.52352352 | 1.71225198e-02 | 1.00000000e+00 | 2.78722255e+00 |
| Forced UCMC | 10000 | failed | - | - | - | - | UCMC Prony continuation found no stable unit-circle roots |

Interpretation:

Large scaling does not rescue UCMC. It prevents the obvious growth of true Chebyshev moments, but the continued moment sequence still fails positive Stieltjes construction. Every successful forced-scale UCMC case required the NNLS projected repair and produced a short effective recurrence, not the requested 90-level continued fraction.

The best forced-scale UCMC cases are still much worse than naive MKCT with only 24 levels:

| Dataset | Naive MKCT N=24 MAE | Best forced-scale UCMC MAE |
| --- | ---: | ---: |
| H2O | 7.35101860e-04 | 2.12688384e-02 |
| NH3 | 9.06302971e-04 | 1.71225198e-02 |

## Overall Conclusion

The recent benchmarks support the same conclusion:

1. UCMC matches the known input moments before the cutoff.
2. The extrapolated UCMC tail diverges from the Hamiltonian-generated Chebyshev moments after the cutoff.
3. Large forced scales do not restore a valid 90-level Jacobi recurrence.
4. The UCMC spectra remain much worse than naive MKCT with `N_cutoff=24`.

For these H2O and NH3 cached systems, UCMC should be treated as an experimental closure that is not reliable without additional positivity and accuracy checks.

