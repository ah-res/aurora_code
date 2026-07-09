# PySCF/Psi4 Hamiltonian-Dipole Mix-Match Benchmark

This folder contains an isolated benchmark for testing whether mixed package
Hamiltonian/dipole data can change active-space FCI absorption spectra.

No production molecular-data path was modified.  The benchmark script and its
outputs live under `mix_match/`.

## What Was Tested

For each molecule, the script computes PySCF and Psi4 SCF molecular data in
STO-3G, builds active-space Hamiltonians and dipole operators, diagonalizes the
active-space Hamiltonian, and evaluates transition weights:

```text
|<n|D_x|0>|^2, |<n|D_y|0>|^2, |<n|D_z|0>|^2
```

The four tested combinations are:

```text
pyscf_ham__pyscf_dipole
pyscf_ham__psi4_dipole
psi4_ham__psi4_dipole
psi4_ham__pyscf_dipole
```

The mixed cases intentionally use a Hamiltonian/eigenvector basis from one
backend with MO-basis dipole integrals from the other backend.

## Active Spaces

| Molecule | Active electrons | Active orbitals | Sector dimension |
| --- | ---: | ---: | ---: |
| H2O | 8 | 6 | 225 |
| NH3 | 8 | 7 | 1225 |
| N2 | 10 | 8 | 3136 |

## Command

The completed benchmark used the default reduced root count:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python mix_match/benchmark_mix_match.py
```

The script default is `--k 250`.  H2O is fully diagonalized because its sector
dimension is only 225.  NH3 and N2 use `scipy.sparse.linalg.eigsh(..., k=250)`.

I also tried launching NH3/N2 with `--k 1001`, but it was too slow for this
interactive run and was interrupted before completion.  The script still
supports `--k 1001` for a longer offline benchmark.

## Output Files

Top-level metadata:

```text
mix_match/results/all_metadata.json
mix_match/results/spectrum_difference_metrics.csv
```

Each molecule has:

```text
mix_match/results/<molecule>/<molecule>_mix_match_spectra.png
mix_match/results/<molecule>/metadata.json
mix_match/results/<molecule>/strongest_transitions.csv
mix_match/results/<molecule>/<case>_spectrum.csv
mix_match/results/<molecule>/<case>_transitions.csv
```

The cache files used by this isolated run are under:

```text
mix_match/cache/
```

## Numerical Summary

The matched PySCF and matched Psi4 spectra are essentially identical on the
normalized spectrum grid:

| Molecule | Matched PySCF vs matched Psi4 MAE | Max difference |
| --- | ---: | ---: |
| H2O | 1.05e-9 | 6.56e-8 |
| NH3 | 1.12e-9 | 7.92e-8 |
| N2 | 2.09e-9 | 1.43e-7 |

The mixed dipole cases are much larger:

| Molecule | PySCF H, Psi4 D MAE | Max diff | Psi4 H, PySCF D MAE | Max diff |
| --- | ---: | ---: | ---: | ---: |
| H2O | 1.57e-2 | 9.19e-1 | 1.57e-2 | 9.19e-1 |
| NH3 | 3.64e-3 | 1.45e-1 | 3.64e-3 | 1.45e-1 |
| N2 | 2.20e-2 | 1.00e+0 | 2.20e-2 | 1.00e+0 |

## Interpretation

The diagonalization and spectrum construction are not the source of the
difference in this benchmark.  When Hamiltonian and dipole data are matched by
backend, PySCF and Psi4 agree to numerical precision.

The mixed cases can substantially change the normalized spectrum, especially
for H2O and N2.  This supports the concern that a Hamiltonian built in one
backend/orbital convention and dipole integrals taken from another backend can
behave like a basis mismatch, even when both packages individually produce
valid SCF results.

## Validation

Completed checks:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python -m compileall -q mix_match/benchmark_mix_match.py
git diff --check -- mix_match/benchmark_mix_match.py
```

The benchmark completed for H2O, NH3, and N2 with `k=250`.
