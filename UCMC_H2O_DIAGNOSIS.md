# UCMC-MKCT H2O Diagnosis

## Summary

For cached `H2O_sto3g_8_6`, the current UCMC-MKCT closure is numerically unreliable. The first 24 ordinary MKCT/Lanczos levels are already accurate, but the UCMC extrapolated tail does not define a valid positive spectral measure. As a result, the Stieltjes/Jacobi recurrence breaks down early and the reconstructed spectrum is worse than naive MKCT.

## Reproduction Command

```bash
MPLCONFIGDIR=/tmp /home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/diagnose_ucmc_moments.py --data-name H2O_sto3g_8_6 --mkct-cutoff 24 --ucmc-cutoff 90 --ucmc-low-cutoff 24
```

This uses existing cached H2O Hamiltonian, dipoles, ground state, and saved FCI spectrum. It does not regenerate molecular data.

## Spectrum Comparison

Using a 0-50 eV grid with 1000 points and 0.136 eV Gaussian broadening:

| Method | Peak energy (eV) | MAE vs FCI | Max abs error | L2 error |
| --- | ---: | ---: | ---: | ---: |
| Naive MKCT, `N_cutoff=24` | 22.12212212 | 7.35101859e-04 | 3.34987837e-02 | 1.10817723e-01 |
| UCMC-MKCT, `N_cutoff=90`, `low_cutoff=24` | 23.52352352 | 3.60489575e-02 | 1.00000000e+00 | 4.33130164e+00 |

The important point is that naive MKCT with only 24 levels is much better than the UCMC-extended 90-level result. Therefore the problem is not the low-order MKCT information itself; it is introduced by the UCMC tail closure.

## Where The Numerical Problem Appears

The UCMC path takes known low-order moments, continues them using a unit-circle/Prony tail, converts the continued sequence back to power moments, and then builds Jacobi coefficients through the Stieltjes recurrence.

The failed sequence is the UCMC-extrapolated power-moment sequence for each dipole direction:

```text
raw moments from (H - E0)^n
-> scaled power moments
-> Chebyshev moments
-> UCMC/Prony continued Chebyshev moments
-> converted back to power moments
-> Stieltjes/Jacobi recurrence
```

The known low-order moments are not the failing object. They are accurate enough that naive MKCT with `N_cutoff=24` already gives a good spectrum. The failure is introduced after the UCMC/Prony continuation, when the continued Chebyshev sequence is converted back into power moments and used to build a Jacobi recurrence.

For a valid Hermitian spectral measure, the Stieltjes norms must remain positive. In H2O they do not:

| Direction | Direct UCMC tail first bad level | Direct bad norm | Projected tail first bad level | Projected bad norm |
| --- | ---: | ---: | ---: | ---: |
| X | 10 | -1.450413166544e-12 | 18 | 4.219367910618e-13 |
| Y | 11 | -1.899522431931e-07 | 18 | 7.470898899520e-13 |
| Z | 6 | 2.656227184083e-14 | 7 | 8.208377288940e-14 |

The direct UCMC tail produces negative or near-zero norms. The positive NNLS projection repairs the sequence enough to avoid an immediate crash, but the projected recurrence still reaches numerical zero far before the requested 90 levels.

The effective UCMC Jacobi lengths are:

```text
[19, 19, 8]
```

So the requested 90-level UCMC spectrum is actually built from very short, projected, distorted directional recurrences.

## Why This Means The Moment Sequence Is Invalid

For an absorption spectrum, the spectral weights should be nonnegative. Mathematically, the corresponding power moments must define a positive measure. In the Stieltjes procedure this appears as positive recurrence norms. If one of these norms becomes zero or negative, the moment sequence cannot generate a valid Hermitian Jacobi matrix of the requested length.

The UCMC/Prony continuation can make the Chebyshev moments bounded, but boundedness is not enough. The continued moments must also satisfy positivity constraints. In the H2O and NH3 checks, the continued UCMC tail violates those constraints. The NNLS projection enforces nonnegative grid weights approximately, but it still leaves only a short stable recurrence before the norms become numerically zero.

For NH3 with `N_cutoff=90` and `low_cutoff=24`, the same diagnosis appears:

| Direction | Direct UCMC tail first bad level | Direct bad norm | Projected tail first bad level | Projected bad norm |
| --- | ---: | ---: | ---: | ---: |
| X | 10 | 1.013129674996e-13 | 17 | 7.064166959725e-13 |
| Y | 10 | 3.046156767413e-13 | 18 | 2.910588436933e-13 |
| Z | 11 | -9.577400272690e-08 | 18 | 4.410673215549e-13 |

The effective NH3 UCMC Jacobi lengths are:

```text
[18, 19, 19]
```

This means that the X, Y, and Z dipole directions produced only 18, 19, and 19 Jacobi diagonal coefficients, respectively, even though 90 were requested. By contrast, naive MKCT with `N_cutoff=24` produces `[24, 24, 24]`, and naive MKCT with `N_cutoff=90` produces `[90, 90, 90]`.

## UCMC-Generated Moments Versus Hamiltonian Moments

The moment failure can also be seen by comparing the UCMC-generated Chebyshev moments against Chebyshev moments generated directly from the Hamiltonian using the same center and scale. This checks whether the UCMC tail is reproducing the real MKCT moment sequence.

For each direction, the first 24 moments are the known input moments. They match the Hamiltonian moments to numerical precision. The problem starts immediately after the known cutoff, when UCMC begins extrapolating.

Summary over Chebyshev moments `n=0,...,47` with `low_cutoff=24`:

| Dataset | Direction | Safety factor | Known-region max error, `n<24` | Tail max error, `n>=24` | Tail MAE, `n>=24` |
| --- | ---: | ---: | ---: | ---: | ---: |
| H2O | X | 1.46410000 | 2.21708666e-08 | 7.97321585e+07 | 5.95178837e+06 |
| H2O | Y | 1.77156100 | 4.23094576e-09 | 5.16527482e+08 | 3.72535351e+07 |
| H2O | Z | 1.00000000 | 4.96547248e-13 | 1.90378941e-02 | 3.82220962e-03 |
| NH3 | X | 2.14358881 | 6.46773163e-10 | 1.71109039e+09 | 1.12346380e+08 |
| NH3 | Y | 2.59374246 | 1.78013412e-09 | 7.38176999e+09 | 4.73004402e+08 |
| NH3 | Z | 1.94871710 | 5.35159694e-10 | 9.24121837e+09 | 5.97144077e+08 |

Example: H2O, X direction. Here `true` is the Hamiltonian-generated Chebyshev moment and `UCMC` is the continued moment used by the UCMC tail.

| n | true | UCMC | UCMC - true |
| ---: | ---: | ---: | ---: |
| 20 | 4.86565009e-01 | 4.86565009e-01 | 9.12064868e-11 |
| 21 | -6.73608570e-02 | -6.73608545e-02 | 2.52296786e-09 |
| 22 | -2.81268867e-01 | -2.81268878e-01 | -1.11035031e-08 |
| 23 | 3.99451988e-01 | 3.99452010e-01 | 2.21708666e-08 |
| 24 | 9.56138827e-01 | 2.95523560e-01 | -6.60615267e-01 |
| 25 | 1.23115622e+00 | -2.22366284e-01 | -1.45352251e+00 |
| 26 | 2.74590642e+00 | -2.31499239e-01 | -2.97740566e+00 |
| 27 | 6.95304723e+00 | 2.07895305e-01 | -6.74515192e+00 |
| 28 | 1.55885194e+01 | 1.79597931e-01 | -1.54089215e+01 |
| 29 | 3.43415285e+01 | -1.84871249e-01 | -3.45263997e+01 |
| 30 | 7.72489997e+01 | -1.41118527e-01 | -7.73901182e+01 |
| 31 | 1.74354987e+02 | 1.58776159e-01 | -1.74196210e+02 |
| 32 | 3.92427960e+02 | 1.15193451e-01 | -3.92312766e+02 |
| 33 | 8.83407510e+02 | -1.34203083e-01 | -8.83541713e+02 |

Example: NH3, X direction.

| n | true | UCMC | UCMC - true |
| ---: | ---: | ---: | ---: |
| 20 | 7.44867292e-01 | 7.44867292e-01 | 2.56618060e-11 |
| 21 | -2.24059812e-02 | -2.24059813e-02 | -6.85563377e-11 |
| 22 | -6.62015598e-01 | -6.62015598e-01 | 6.76552148e-11 |
| 23 | 1.51917858e-01 | 1.51917858e-01 | 6.46773163e-10 |
| 24 | 9.46792263e-01 | 6.53427299e-01 | -2.93364964e-01 |
| 25 | 6.36388530e-01 | -7.61889179e-02 | -7.12577448e-01 |
| 26 | 1.09475541e+00 | -6.19208040e-01 | -1.71396345e+00 |
| 27 | 4.55122383e+00 | 8.17521010e-02 | -4.46947173e+00 |
| 28 | 1.23207188e+01 | 5.86352642e-01 | -1.17343661e+01 |
| 29 | 3.04821956e+01 | -8.66481627e-02 | -3.05688438e+01 |
| 30 | 7.95573889e+01 | -5.54888740e-01 | -8.01122776e+01 |
| 31 | 2.11592568e+02 | 9.09139856e-02 | -2.11501654e+02 |
| 32 | 5.61185250e+02 | 5.24820504e-01 | -5.60660430e+02 |
| 33 | 1.49114194e+03 | -9.45838162e-02 | -1.49123652e+03 |

This benchmark shows that UCMC does not reproduce the real Hamiltonian moments beyond the cutoff. The known moment region is correct, but the extrapolated tail immediately diverges from the true sequence.

One reason is that the UCMC continuation assumes a bounded unit-circle tail. The adaptive scaling only ensures that the known low-order moments look bounded. It does not prove that the full Hamiltonian spectrum is inside the scaled interval. When the true scaled Hamiltonian has spectral weight outside the assumed interval, the true Chebyshev moments can grow quickly, while the UCMC tail remains artificially bounded. That mismatch then leads to the invalid Stieltjes norms described above.

## Interpretation

UCMC is attempting to infer a long spectral tail from a small number of moments. For H2O, that inferred tail is not compatible with a positive spectral density. This is visible in the Stieltjes recurrence because the moment sequence loses positive definiteness.

The adaptive scaling makes the Chebyshev moments bounded, but bounded moments alone are not sufficient. They must also correspond to a positive measure. The current Prony continuation can satisfy the boundedness check while still producing an invalid Hankel/Stieltjes moment sequence.

The positive projection is only a repair step. It prevents hard failure, but it changes the moment sequence and truncates the recurrence early. That is why the final UCMC spectrum has a shifted peak and large spurious background intensity.

## Practical Recommendation

Treat the current UCMC implementation as experimental for H2O-like spectra. A production path should reject UCMC results when:

- direct Stieltjes construction fails,
- positive projection is required,
- projected Jacobi length is much smaller than the requested cutoff,
- or UCMC is worse than naive MKCT at the same known-moment cutoff.

For this H2O case, naive MKCT with `N_cutoff=24` is the safer result.
