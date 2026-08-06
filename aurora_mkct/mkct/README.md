# CF-MKCT implementation

This directory implements the continued-fraction memory-kernel theory
(CF-MKCT) described in `MKCT.pdf`, alongside the existing FCI and KPM paths.
`py_scripts/main.py` computes and saves all three NH3 spectra. Existing FCI and
KPM calls and their training workflow were not changed.

CF-MKCT is computationally independent of FCI and KPM. By default, `MKCT_AS`
has its own sparse-operator loader, ground-state eigensolve, unit conversion,
recurrence, and spectrum reconstruction. With `use_nqs=True`, the eigensolve is
replaced by the trained NQS vector and variational energy exported by
`aurora_mkct.nqs.run_moments`; FCI and KPM data are still not used.

Run the main workflow with NQS-backed CF-MKCT using:

```bash
python py_scripts/main.py --mkct-use-nqs
```

NQS-backed outputs use the suffixes `_energy_mkct_NQS.npy` and
`_intensity_mkct_NQS.npy`, keeping them separate from exact-state CF-MKCT.

## Publication total workflow

For the ordered publication comparison, use `py_scripts/main_total.py`.  It
runs, in order:

1. optional FCI reference with `--run-fci`;
2. exact-state `MKCT`;
3. electronic VMC-trained `MKCT-NQS`;
4. `MKCT-NQS-ELPH` initialized from the trained electronic NQS;
5. encoded-phonon `MKCT-NQS-ELPH` initialized from the same electronic NQS.

Example:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/main_total.py \
  --mol-name NH3 \
  --basis sto-3g \
  --active-electrons 8 \
  --active-orbitals 7 \
  --phonon-cutoffs 3 \
  --encoded-full-phonon-levels 4 \
  --encoded-phonon-levels 2 \
  --run-label nh3_total_vmc
```

`FCI` is intentionally opt-in because it can be expensive:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/main_total.py \
  --run-fci
```

The electronic NQS stage uses the repository's standard VMC training path and
rebuilds the electronic NQS by default.  The ELPH-NQS stages also default to the
VMC backend and rebuild their coupled NQS artifacts by default:

```text
--retrain-nqs
--retrain-elph-nqs
--elph-nqs-backend vmc
--elph-nqs-qubit-phonons
```

Reuse existing electronic or ELPH-NQS caches with `--no-retrain-nqs` and
`--no-retrain-elph-nqs`.

`main_total.py` enables molecule-aware electronic NQS defaults by default:
sample counts are derived from the active-sector dimension, `output_freq`
defaults to `1000`, and `lr_lut` defaults to `0.001`.  Override individual
values with `--nqs-n-samps`, `--nqs-n-samps-max`,
`--nqs-n-unq-samps-min`, `--nqs-n-unq-samps-max`, `--nqs-output-freq`, and
`--nqs-lr-lut`, or disable the policy with `--no-molecule-aware-nqs`.

The ELPH VMC branches are also molecule-aware, using the final coupled
electronic-phonon dimension separately for unencoded and encoded runs.  With
`D_coupled = D_electronic * D_phonon`, unset ELPH VMC sampling options are
resolved after electronic warm-start pretraining.  The probe budget is:

```text
n_unq_probe      = min(D_coupled, 5000, max(4, ceil(sqrt(D_coupled))))
n_samps          = min(50 * n_unq_probe, 20000)
n_samps_max      = min(10 * n_samps, 20 * D_coupled, 200000)
```

The final adaptive unique window is then based on the observed warm-start
unique count `U_probe`:

```text
n_unq_samps_min = min(D_coupled, 5000, max(n_unq_probe, floor(0.75 * U_probe)))
n_unq_samps_max = min(D_coupled, 5000, max(2 * U_probe, 2 * n_unq_samps_min))
```

For H2_2 with `D_coupled = 2304`, the probe budget is `2400..24000`; if the
warm-start probe produces `66` unique samples, the final unique window is
`49..132`.  The unique window is always capped by the physical limit
`D_coupled`, including explicit overrides.  If an explicit sample maximum is
below the automatic initial sample count, the initial sample count is clamped
and logged as capped/debug sampling.

Because the VMC ELPH backend maps retained phonon levels to qubits, each
retained local phonon dimension must be a power of two.  The default encoded
comparison derives the encoded source dimension from `phonon_cutoffs + 1`.
For example, `--phonon-cutoffs 3 --encoded-full-phonon-levels 4
--encoded-phonon-levels 2` compares a four-level unencoded phonon space with a
two-level encoded space.  Encoder files must provide at least the selected
unencoded full dimension for every retained mode.  If a non-power-of-two
retained dimension is needed, run the ELPH stage with
`--elph-nqs-backend enumerated`.

## Convergence benchmark

The five standard convergence criteria can be timed and compared with an
already saved FCI spectrum using:

```bash
python py_scripts/benchmark_mkct_convergence.py
```

The default dataset is `NH3_sto3g_8_7`. The script tests MAE criteria `0.01`,
`0.001`, `0.0001`, `0.00001`, and `0.000001`, reporting the selected cutoff,
achieved successive-spectrum MAE, wall time, FCI MAE, and maximum FCI error.
It only loads existing `*_energy_fci.npy` and `*_intensity_fci.npy` arrays; it
never launches an FCI calculation. Results are also written to
`result/<data-name>_mkct_benchmark.csv`.

## Method

For each Cartesian dipole, the elastic contribution is removed from
`mu |psi0>`. A Hermitian Lanczos recurrence for `H - E0` then constructs the
Jacobi coefficients of the continued fraction. This is the conditioned form of
the moment construction in the stable Jacobi recurrence: it avoids explicitly forming large
power moments and avoids the unstable polynomial cancellation in Eq. (18).

The class supports two evaluations:

- `profile="lorentzian"` evaluates the Laplace-domain continued fraction.
- `profile="gaussian"` diagonalizes its finite Jacobi matrix and applies the
  same Gaussian width as `FCI_AS`. This is the default so numerical comparisons
  isolate the CF truncation error rather than a lineshape convention.

`MKCT` remains an alias for `CFMKCT` for compatibility. When `N_cutoff=None`,
`MKCT_AS` determines the hierarchy depth with a linear convergence scan. It tests
`N = 10, 30, 50, 70, ...` and compares successive normalized spectra using mean
absolute change. The first change below the requested `cutoff_tolerance` is
accepted. The scan continues up to the Hilbert dimension or `max_cutoff`. The
finite hierarchy uses the MKCT formulation's closure `K_(N+1)=0`.

An explicit `N_cutoff` still bypasses automatic selection. The convergence
threshold can be changed with `cutoff_tolerance`, and `max_cutoff` can impose a
hard resource limit. Failure to meet the threshold before that limit raises an
error rather than silently returning an unconverged spectrum.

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
| 320 (automatic) | 9.532e-12 | 1.832e-13 |

Both spectra place their normalized maximum at 24.6746747 eV. Run the focused
check with the repository's conda interpreter:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python analysis_cfmkct_nh3.py
```

With `N_cutoff=None`, the method-based convergence scan selected `N=320` for
NH3. It took 3.17 s and gave maximum reference error `9.532e-12` and mean error
`1.832e-13` in this workspace.

## Difficulty and resolution

The initial implementation formed the rational numerator and denominator from
raw moments, converted them with polynomial division, and selected a default
order proportional to the absolute ground-state energy (roughly tens of
thousands for NH3). Its peaks moved away from the FCI result as the cutoff grew.
The MKCT reference derivation explicitly identifies this polynomial representation as
ill-conditioned. Replacing it with the equivalent Jacobi/Lanczos continued
fraction removed that cancellation. Full reorthogonalization was retained to
prevent duplicate (ghost) poles at the molecular Krylov orders used here.

Experimental scaled-Lanczos and Chebyshev-conditioned alpha options are
documented in `CHEBYSHEV_MKCT.md`. They do not change the default production
workflow.

The second comparison issue was broadening: direct CF evaluation produces a
Lorentzian while `FCI_AS` uses a Gaussian. Comparing different profiles cannot
establish algorithmic consistency. Evaluating the CF poles with the FCI
Gaussian makes the comparison like-for-like while preserving direct
Lorentzian evaluation as an option.
