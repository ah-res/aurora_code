# Encoded ELPH VMC/NQS Benchmark Summary

Input: `result/H2O_sto3g_8_6_pyscf/encoded_vmc_nqs_h2o_multiseed_spectra_smoke.csv`

## H2O_sto3g_8_6_pyscf

Lowest raw spectrum L2 row: `qubit` / `physical` (sample_factor=1.0, unique_factor=1.0).
Raw spectrum L2 is reported without peak normalization; interpret it together with fidelity, response-state error, M0 delta, and raw poles.
Best state-quality row by response error then fidelity: `modewise` / `exact` (sample_factor=1.0, unique_factor=1.0).

| parameterization | warm_start | n | dE mean | variance mean | fidelity mean | response err mean | spectrum L2 mean | M0 delta mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qubit | physical | 3 | 1.41635163e+00 | 7.53463651e-01 | 9.96986802e-03 | 1.38009984e+00 | 6.48941347e+01 | 1.28783555e+00 |
| modewise | physical | 3 | 1.37425025e+00 | 7.55095792e-01 | 9.02385194e-03 | 1.38045204e+00 | 6.78182544e+01 | 1.28751519e+00 |
| qubit | exact | 3 | 5.84779799e-02 | 1.03390707e-01 | 9.40096719e-01 | 2.76507422e-01 | 9.36909830e+01 | 6.43244689e-01 |
| modewise | exact | 3 | 5.55142285e-02 | 1.02856615e-01 | 9.41857760e-01 | 2.66060474e-01 | 9.39664289e+01 | 6.01257478e-01 |

