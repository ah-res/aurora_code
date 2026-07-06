# How the CF-MKCT spectrum is produced

The implementation is in `snqs_kpm/mkct/mkctpy.py` and the dataset-level entry
point is `MKCT_AS` in `snqs_kpm/mkct/utils_mkct.py`. It implements the
continued-fraction memory-kernel theory (CF-MKCT) described in `MKCT.pdf`.
CF-MKCT is independent of the FCI and KPM spectrum implementations.

## 1. Molecular inputs

`MKCT_AS(data_name, ...)` loads only:

- `<data_name>_ham_sp.pkl`: the sparse active-space Hamiltonian, `H`;
- `<data_name>_dip_sp_XYZ.pkl`: the X, Y, and Z dipole matrices.

`load_mkct_data` independently obtains the lowest eigenpair with
`scipy.sparse.linalg.eigsh(H, k=1, which="SA")`. This gives the ground-state
energy `E0` and normalized state `|psi0>`. No FCI or KPM energy, state, moment,
or spectrum file is read.

## 2. Centered dipole-excited states

For each Cartesian dipole component `mu_a`, the starting state is

```text
|phi_a> = (mu_a - <psi0|mu_a|psi0>) |psi0>.
```

Subtracting the ground-state expectation removes the elastic zero-energy line.
The total directional oscillator weight before propagation is

```text
C0_a = <phi_a|phi_a>.
```

The three values of `C0_a` are retained, so weak directions are not normalized
independently and their physical relative strengths are preserved.

## 3. Jacobi continued fraction

For every `|phi_a>`, a Hermitian Lanczos recurrence is applied to `H - E0`:

```text
q_0 = phi_a / sqrt(C0_a)
alpha_n = <q_n|(H - E0)|q_n>
r_n = (H - E0)q_n - alpha_n q_n - beta_(n-1) q_(n-1)
beta_n = ||r_n||
q_(n+1) = r_n / beta_n.
```

Full reorthogonalization is used to prevent loss of orthogonality and duplicate
or ghost poles at high order. The resulting diagonal coefficients `alpha_n`
and off-diagonal coefficients `beta_n` define a finite Jacobi matrix. This is
the numerically conditioned continued-fraction representation associated with
Eqs. (21)--(23) of `MKCT.pdf`; it avoids forming unstable high powers of the
Hamiltonian or explicitly dividing the numerator and denominator polynomials
from Eq. (18).

The normalized Laplace-domain correlation is evaluated as

```text
C_a(s) = 1 / [s + i alpha_0
                  + beta_0^2 / (s + i alpha_1
                  + beta_1^2 / (s + i alpha_2 + ...))].
```

For direct Lorentzian evaluation, `s = eta - i omega` and the directional
spectrum is `Re[C0_a C_a(s)]`.

## 4. Automatic hierarchy cutoff

An explicit `N_cutoff` uses exactly that many Lanczos/Jacobi levels. When
`N_cutoff=None`, the implementation follows the convergence study in the paper:

```text
N = 4, 5, 6, 7, 8, 9, 10, 20, 40.
```

Each finite convergent is reconstructed on the requested energy grid and
peak-normalized. The mean absolute change from the preceding spectrum is
computed. The first order satisfying

```text
mean(abs(I_N - I_previous)) < 1e-6
```

is selected. The `1e-6` threshold is the accuracy level used in the paper's
CF-MKCT convergence discussion. Molecular spectra can require more levels than
the spin-boson example, so an unconverged sequence continues as
`80, 160, 320, ...`, bounded by the Hilbert-space dimension or `max_cutoff`.
The finite hierarchy corresponds to the paper's closure `K_(N+1) = 0`.

For `NH3_sto3g_8_7`, the default tolerance selects `N_cutoff=320`.

## 5. Spectrum reconstruction

`MKCT_AS` constructs a uniform grid from 0 to `XLIM` eV and converts it to
Hartree internally. Two profiles are available:

- `profile="lorentzian"` directly evaluates the Laplace-domain continued
  fraction using `broadening_eV` as `eta`.
- `profile="gaussian"` (default) diagonalizes the finite Jacobi matrix. Its
  eigenvalues are transition energies and the squared first-row eigenvector
  elements, multiplied by `C0_a`, are transition weights. Gaussian delta
  functions of width `broadening_eV` are then placed at those energies.

The default Gaussian directional spectrum is therefore

```text
I_a(omega) = 2 pi sum_j w_(a,j)
             exp[-(epsilon_(a,j) - omega)^2 / (2 sigma^2)]
             / (sqrt(2 pi) sigma).
```

Negative numerical noise is clipped to zero. The X, Y, and Z spectra are
summed first, and the resulting total is normalized once by its global maximum:

```text
I(omega) = sum_a max(I_a(omega), 0)
I_normalized(omega) = I(omega) / max_omega I(omega).
```

## 6. Saved results

With `SAVE=True`, the following arrays are written into the molecular dataset:

```text
<data_name>_energy_mkct.npy
<data_name>_intensity_mkct.npy
```

The first contains excitation energies in eV. The second contains the
peak-normalized summed spectrum.

## 7. Running the calculation

From the repository root:

```python
from snqs_kpm.mkct import MKCT_AS

energy_eV, intensity = MKCT_AS(
    "NH3_sto3g_8_7",
    N_cutoff=None,
    XLIM=50,
    broadening_eV=0.136,
    profile="gaussian",
    SAVE=True,
)
```

The main workflow invokes the same calculation after KPM and FCI:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python main.py \
  --mol-name NH3 --basis sto-3g \
  --active-electrons 8 --active-orbitals 7
```

For the validated NH3 dataset, automatic CF-MKCT and the independently
reconstructed reference have the same principal peak at `24.6746747 eV`; the
maximum normalized-grid difference was approximately `9.53e-12`.
