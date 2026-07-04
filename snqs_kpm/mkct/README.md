# CF-MKCT implementation

This directory implements the continued-fraction memory-kernel theory
(CF-MKCT) described in `MKCT.pdf`, alongside the existing FCI and KPM paths.
`KPNQS_main.py` now computes and saves all three NH3 spectra. Existing FCI and
KPM calls and their training workflow were not changed.

CF-MKCT is computationally independent of both methods. `MKCT_AS` has its own
sparse-operator loader, ground-state eigensolve, unit conversion, recurrence,
and spectrum reconstruction. It neither imports KPM code nor reads FCI/KPM
energies, states, moments, or spectra. The separate analysis script imports all
three methods only to produce a comparison plot; that is not part of CF-MKCT.

## Method

For each Cartesian dipole, the elastic contribution is removed from
`mu |psi0>`. A Hermitian Lanczos recurrence for `H - E0` then constructs the
Jacobi coefficients of the continued fraction. This is the conditioned form of
the moment construction in Eqs. (21)--(23): it avoids explicitly forming large
power moments and avoids the unstable polynomial cancellation in Eq. (18).

The class supports two evaluations:

- `profile="lorentzian"` evaluates the Laplace-domain continued fraction.
- `profile="gaussian"` diagonalizes its finite Jacobi matrix and applies the
  same Gaussian width as `FCI_AS`. This is the default so numerical comparisons
  isolate the CF truncation error rather than a lineshape convention.

`MKCT` remains an alias for `CFMKCT` for compatibility. `MKCT_AS` defaults to a
256-level Krylov hierarchy (or the Hilbert dimension when smaller).

## NH3 validation

Dataset: `NH3_sto3g_8_7`, energy grid 0--50 eV, Gaussian width 0.136 eV. The
reference is freshly recomputed by the PySCF-operator `FCI_AS` path rather than
read from a saved spectrum. Convergence was:

| CF order | maximum absolute error | mean absolute error |
|---:|---:|---:|
| 32 | 2.847e-2 | 7.904e-4 |
| 64 | 2.230e-3 | 7.469e-5 |
| 128 | 7.877e-5 | 2.404e-6 |
| 256 | 2.060e-10 | 2.902e-12 |

Both spectra place their normalized maximum at 24.6746747 eV. Run the focused
check with the repository's conda interpreter:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python analysis_cfmkct_nh3.py
```

The final fresh-reference run gave maximum error `2.060e-10` and mean error
`2.876e-12`. It took 11.23 s for FCI and 1.42 s for CF-MKCT in this workspace.

## Difficulty and resolution

The initial implementation formed the rational numerator and denominator from
raw moments, converted them with polynomial division, and selected a default
order proportional to the absolute ground-state energy (roughly tens of
thousands for NH3). Its peaks moved away from the FCI result as the cutoff grew.
The paper explicitly identifies this polynomial representation as
ill-conditioned. Replacing it with the equivalent Jacobi/Lanczos continued
fraction removed that cancellation. Full reorthogonalization was retained to
prevent duplicate (ghost) poles at the molecular Krylov orders used here.

The second comparison issue was broadening: direct CF evaluation produces a
Lorentzian while `FCI_AS` uses a Gaussian. Comparing different profiles cannot
establish algorithmic consistency. Evaluating the CF poles with the FCI
Gaussian makes the comparison like-for-like while preserving direct
Lorentzian evaluation as an option.
