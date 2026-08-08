# Encoded ELPH VMC/NQS Benchmark Summary

Input: `result/H2O_sto3g_8_6_pyscf/encoded_vmc_nqs_h2o_exactfit_strong_spectrum_with_png.csv`

## H2O_sto3g_8_6_pyscf

Lowest raw spectrum L2 row: `modewise` / `exact` (sample_factor=1.0, unique_factor=1.0).
Raw spectrum L2 is reported without peak normalization; interpret it together with fidelity, response-state error, M0 delta, and raw poles.
Best state-quality row by response error then fidelity: `modewise` / `exact` (sample_factor=1.0, unique_factor=1.0).

| parameterization | warm_start | n | dE mean | variance mean | fidelity mean | response err mean | spectrum L2 mean | M0 delta mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| modewise | exact | 1 | 6.18875090e-03 | 1.14191669e-02 | 9.96393191e-01 | 7.73505663e-02 | 3.06108654e+01 | 1.17019318e-01 |
| qubit | exact | 1 | 7.05630382e-03 | 1.40278789e-02 | 9.96087219e-01 | 7.85944918e-02 | 4.20931756e+01 | 1.14306146e-01 |

