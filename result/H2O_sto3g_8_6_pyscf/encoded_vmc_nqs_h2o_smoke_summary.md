# Encoded ELPH VMC/NQS Benchmark Summary

Input: `result/H2O_sto3g_8_6_pyscf/encoded_vmc_nqs_h2o_smoke.csv`

## H2O_sto3g_8_6_pyscf

Best available row by spectrum L2 then fidelity: `modewise` / `zero_label` (sample_factor=1.0, unique_factor=1.0).

| parameterization | warm_start | n | dE mean | variance mean | fidelity mean | response err mean | spectrum L2 mean | M0 delta mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| modewise | zero_label | 1 | 2.95895784e+00 | 7.92559854e-01 | 3.23516549e-06 | 1.41188166e+00 | 1.52919208e+00 | 1.81889665e+00 |
| modewise | physical | 1 | 2.96193590e+00 | 7.91406792e-01 | 2.77607858e-06 | 1.41168493e+00 | 1.53329416e+00 | 1.85243383e+00 |
| qubit | zero_label | 1 | 2.98414085e+00 | 8.01113855e-01 | 5.26197137e-06 | 1.41268697e+00 | 1.53681717e+00 | 1.69410292e+00 |
| qubit | physical | 1 | 2.98541140e+00 | 7.98345669e-01 | 4.93925667e-06 | 1.41244402e+00 | 1.53806000e+00 | 1.70784009e+00 |

