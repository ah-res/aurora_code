# Encoded ELPH VMC/NQS Benchmark Summary

Input: `result/H2O_sto3g_8_6_pyscf/encoded_vmc_nqs_h2o_multiseed_state_smoke.csv`

## H2O_sto3g_8_6_pyscf

Best available row by spectrum L2 then fidelity: `modewise` / `exact` (sample_factor=1.0, unique_factor=1.0).

| parameterization | warm_start | n | dE mean | variance mean | fidelity mean | response err mean | spectrum L2 mean | M0 delta mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| modewise | exact | 3 | 5.55142285e-02 | 1.02856615e-01 | 9.41857760e-01 | 2.66060474e-01 |  |  |
| qubit | exact | 3 | 5.84779799e-02 | 1.03390707e-01 | 9.40096719e-01 | 2.76507422e-01 |  |  |
| qubit | physical | 3 | 1.41635163e+00 | 7.53463651e-01 | 9.96986802e-03 | 1.38009984e+00 |  |  |
| modewise | physical | 3 | 1.37425025e+00 | 7.55095792e-01 | 9.02385194e-03 | 1.38045204e+00 |  |  |

