# Encoded ELPH VMC/NQS Benchmark Summary

Input: `result/N2_sto3g_10_8_pyscf/encoded_vmc_nqs_n2_multiseed_state_smoke.csv`

## N2_sto3g_10_8_pyscf

Best available row by spectrum L2 then fidelity: `modewise` / `exact` (sample_factor=1.0, unique_factor=1.0).

| parameterization | warm_start | n | dE mean | variance mean | fidelity mean | response err mean | spectrum L2 mean | M0 delta mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| modewise | exact | 3 | 1.49682414e-01 | 3.28797028e-01 | 9.00631232e-01 | 4.19782275e-01 |  |  |
| qubit | exact | 3 | 1.52587388e-01 | 3.31694147e-01 | 8.97736907e-01 | 4.22856443e-01 |  |  |
| modewise | physical | 3 | 1.56059810e+00 | 8.57044998e-01 | 2.30249560e-03 | 1.38907162e+00 |  |  |
| qubit | physical | 3 | 1.56683809e+00 | 8.78147325e-01 | 2.17755244e-03 | 1.39347162e+00 |  |  |

