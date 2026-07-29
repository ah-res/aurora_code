# Chebyshev-conditioned MKCT experiments

This note documents the experimental Lanczos-preserving conditioning options
added after raw moment-alpha alpha generation failed for NH3.

## Implemented options

The default CF-MKCT path is unchanged. It still runs a Hermitian Lanczos
recurrence directly on

```text
G = H - E0
```

and computes

```text
alpha_n = <q_n|G|q_n>
beta_n  = ||r_n||
```

Two optional conditioning paths are available:

- `lanczos_scaling=True`: run Lanczos internally on
  `x = (G - center) / scale`, then map coefficients back with
  `alpha = center + scale * alpha_x` and `beta = scale * beta_x`.
- `moment_alpha=True, moment_alpha_basis=...`: keep the Lanczos residual
  workflow but calculate the diagonal alpha coefficient from a moment
  contraction. Valid bases are `"raw"`, `"scaled_power"`, and `"chebyshev"`.

`"raw"` preserves the original moment-alpha formula calculation in the unscaled power basis.
`"scaled_power"` applies the same contraction to moments of `x`. `"chebyshev"`
computes bounded moments `<q0|T_n(x)|q0>` and evaluates `<p_n(x)|x|p_n(x)>`
with Chebyshev product identities, avoiding conversion back to raw powers.

## Why raw moment-alpha fails

For NH3, the raw moments of `G` grow rapidly:

```text
m30  ~ 1e12
m60  ~ 1e35
m90  ~ 1e58
m179 ~ 1e126
```

moment-alpha formula combines those moments with high-degree Krylov-polynomial
coefficients and relies on cancellation to recover an `O(1)` alpha. Double
precision loses that cancellation by roughly `n=7--10`; by `n=30` the
moment-derived coefficients are unusable.

## NH3 diagnostic

Dataset: `NH3_sto3g_8_7_pyscf`, active space `(8e, 7o)`, sector dimension
`1225`. The local sparse matrix pickles were Git LFS pointers, so this check
rebuilt the operators in memory from the HDF5 integrals and active-space
metadata. The rebuilt Hamiltonian and dipoles were Hermitian to displayed
precision.

The table compares each option to default direct Lanczos on a 0--50 eV grid
with 0.136 eV Gaussian broadening.

| N | mode | max spectrum diff | mean spectrum diff | max `|alpha|` | max `|beta|` |
|---:|---|---:|---:|---:|---:|
| 10 | scaled direct | 5.349e-13 | 1.600e-14 | 3.765e+00 | 1.354e+00 |
| 10 | raw moment-alpha | 3.958e-03 | 8.676e-05 | 3.766e+00 | 1.354e+00 |
| 10 | scaled power moment-alpha | 1.452e-05 | 3.498e-07 | 3.765e+00 | 1.354e+00 |
| 10 | Chebyshev alpha | 5.005e-04 | 1.657e-05 | 3.765e+00 | 1.354e+00 |
| 30 | scaled direct | 2.737e-11 | 4.654e-13 | 3.765e+00 | 1.575e+00 |
| 30 | raw moment-alpha | 5.513e-01 | 1.236e-02 | 9.194e+31 | 1.617e+43 |
| 30 | scaled power moment-alpha | 1.603e-01 | 4.232e-03 | 6.133e+31 | 1.297e+36 |
| 30 | Chebyshev alpha | 7.730e-02 | 2.705e-03 | 3.187e+31 | 3.859e+32 |
| 90 | scaled direct | 2.058e-08 | 3.161e-10 | 3.765e+00 | 1.587e+00 |
| 90 | raw moment-alpha | 5.513e-01 | 1.240e-02 | 9.194e+31 | 6.134e+139 |
| 90 | scaled power moment-alpha | 4.317e-01 | 8.379e-03 | 9.431e+30 | 1.183e+127 |
| 90 | Chebyshev alpha | 2.555e-02 | 1.058e-03 | 1.960e+31 | 1.653e+120 |

## Interpretation

Affine scaling is useful and safe for the direct Lanczos recurrence: it matches
the default spectrum and keeps coefficients physical after mapping back to
Hartree units.

Moment-derived alpha remains unstable for NH3 at useful cutoffs. Scaling and
Chebyshev moments improve the spectrum error relative to raw moment-alpha, but they
do not prevent the Krylov-polynomial coefficient contraction from producing
astronomical internal alpha/beta values. These modes should therefore remain
diagnostic only.

The production recommendation is:

```python
MKCT_AS(data_name)
```

or, for an algebraically equivalent scaled diagnostic:

```python
MKCT_AS(data_name, lanczos_scaling=True)
```

Do not use `moment_alpha=True` for NH3 production spectra.
