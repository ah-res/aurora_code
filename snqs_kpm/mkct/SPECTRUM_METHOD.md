# How the CF-MKCT spectrum is produced

The implementation is in `snqs_kpm/mkct/mkctpy.py` and the dataset-level entry
point is `MKCT_AS` in `snqs_kpm/mkct/utils_mkct.py`. It implements the
continued-fraction memory-kernel theory (CF-MKCT) described in `MKCT.pdf`.
CF-MKCT is independent of the FCI and KPM spectrum implementations.

## 1. Molecular inputs

By default, `MKCT_AS(data_name, ...)` loads:

- `<data_name>_ham_sp.pkl`: the sparse active-space Hamiltonian, $H$;
- `<data_name>_dip_sp_XYZ.pkl`: the X, Y, and Z dipole matrices.

`load_mkct_data` independently obtains the lowest eigenpair with
`scipy.sparse.linalg.eigsh(H, k=1, which="SA")`. This gives the ground-state
energy $E_0$ and normalized state $\lvert\psi_0\rangle$. No FCI or KPM energy,
state, moment,
or spectrum file is read.

When `use_nqs=True`, CF-MKCT instead loads the matching restricted-basis files

- `<data_name>_NQS_ham_sp.pkl`;
- `<data_name>_NQS_dip_sp_XYZ.pkl`;
- `<data_name>_NQS_psi0.npy`;
- `<data_name>_NQS_e_gs_HSC_NOM.npy`.

The first two contain the Hamiltonian and dipoles in the NQS restricted basis.
The third contains the normalized neural quantum-state vector exported by
`snqs_kpm.nqs.run_moments`, and the first element of the fourth contains its
variational energy expectation. This mode does not invoke the exact sparse
ground-state eigensolve. The subsequent dipole centering, Lanczos recurrence,
continued fraction, cutoff selection, and reconstruction are unchanged.

Because a finite-trained NQS is generally only an approximate eigenstate, its
CF-MKCT result measures both the physical spectrum and the residual variational
state error. Exact-state CF-MKCT remains the default.

## 2. Centered dipole-excited states

For each Cartesian dipole component $\mu_a$, the starting state is

$$
\lvert\phi_a\rangle
= \left(\mu_a - \langle\psi_0\rvert\mu_a\lvert\psi_0\rangle\right)
  \lvert\psi_0\rangle.
$$

Subtracting the ground-state expectation removes the elastic zero-energy line.
The total directional oscillator weight before propagation is

$$
C_{0,a} = \langle\phi_a\vert\phi_a\rangle.
$$

The three values of $C_{0,a}$ are retained, so weak directions are not
normalized independently and their physical relative strengths are preserved.

### Autocorrelation used for absorption

The absorption autocorrelation for direction $a$ is

$$
C_a(t)
= \langle\psi_0\rvert\mu_a(t)\mu_a(0)\lvert\psi_0\rangle.
$$

After removing the elastic component and shifting the Hamiltonian by the
ground-state energy, this becomes

$$
C_a(t)
= \langle\phi_a\rvert
  e^{-i(H-E_0)t}
  \lvert\phi_a\rangle.
$$

Equivalently, define the initial and propagated dipole-excited states as

$$
\lvert\psi_a(0)\rangle=\lvert\phi_a\rangle,
\qquad
\lvert\psi_a(t)\rangle=e^{-i(H-E_0)t}\lvert\phi_a\rangle.
$$

The required autocorrelation is then

$$
C_a(t)=\langle \psi_a(0) \vert \psi_a(t) \rangle.
$$

It is **not** the overlap between the bare molecular ground state and the
propagated dipole state,

$$
\langle \psi_0 \vert \psi_a(t) \rangle.
$$

Indeed, dipole centering gives

$$
\langle \psi_0 \vert \phi_a \rangle
= \langle \psi_0 \rvert \mu_a \lvert \psi_0\rangle
 - \langle\psi_0 \rvert \mu_a \lvert \psi_0 \rangle
   \langle \psi_0 \vert \psi_0 \rangle
=0.
$$

Because $\lvert\psi_0\rangle$ is an eigenstate of $H$, the bare ground-state
overlap remains zero during propagation and would therefore produce no
absorption spectrum. If a notation uses $\lvert\psi_0\rangle$ to mean the
*initial dipole-excited state* rather than the molecular ground state, then
$\langle\psi_0\vert\psi_a(t)\rangle$ is equivalent to the implemented
autocorrelation; the distinction is purely notational.

### How the MKCT memory kernel is used

For one dipole direction, define the normalized connected correlation

$$
c_a(t)=\frac{C_a(t)}{C_a(0)},
\qquad c_a(0)=1.
$$

The generalized master equation used by MKCT is

$$
\dot c_a(t)
= \Omega_{1,a}c_a(t)
  + \int_0^t K_{1,a}(t-\tau)c_a(\tau)\,d\tau,
$$

where $\Omega_{1,a}$ is the instantaneous frequency and $K_{1,a}(t)$ is the
physical first-level memory kernel. Taking the Laplace transform gives

$$
\widetilde c_a(s)
= \frac{1}{s-\Omega_{1,a}-\widetilde K_{1,a}(s)}.
$$

The code does not load or sample a separate kernel dataset. Instead, the
Lanczos/Jacobi coefficients encode the kernel. With the sign convention used
in `CFMKCT.c_laplace`, the first coefficient gives

$$
\Omega_{1,a}=-i\alpha_{0,a},
$$

because the implementation propagates with $e^{-i(H-E_0)t}$. Writing
$G=H-E_0$ and using the normalized Lanczos starting state gives

$$
c_a(t)=\langle q_0\rvert e^{-iGt}\lvert q_0\rangle
$$

and therefore

$$
\begin{aligned}
\dot c_a(0)
&= \langle q_0\rvert(-iG)\lvert q_0\rangle \\
&= -i\langle q_0\rvert G\lvert q_0\rangle \\
&= -i\alpha_{0,a}.
\end{aligned}
$$

At $t=0$, the memory integral in the generalized master equation is zero and
$c_a(0)=1$. Consequently,

$$
\Omega_{1,a}=\dot c_a(0)=-i\alpha_{0,a}.
$$

The same sign follows in the Laplace domain. For a memory-free single mode,

$$
c_a(t)=e^{-i\alpha_{0,a}t}
\quad\Longrightarrow\quad
\widetilde c_a(s)=\frac{1}{s+i\alpha_{0,a}}
=\frac{1}{s-\Omega_{1,a}}.
$$

The sign would reverse for a propagation convention using $e^{+iGt}$, but that
is not the convention used by this implementation.

The remaining Jacobi tail gives

$$
\widetilde K_{1,a}(s)
= -\cfrac{\beta_{0,a}^2}
{s+i\alpha_{1,a}
 + \cfrac{\beta_{1,a}^2}
 {s+i\alpha_{2,a}
 + \cfrac{\beta_{2,a}^2}
 {s+i\alpha_{3,a}+\ddots}}}}.
$$

This is consistent with the paper's first continued-fraction numerator,

$$
\Delta_{1,a}
= \Omega_{2,a}-\Omega_{1,a}^2
= -\beta_{0,a}^2.
$$

Substitution into the generalized master equation yields the correlation used
by the implementation:

$$
\widetilde c_a(s)
= \cfrac{1}
{s+i\alpha_{0,a}
 + \cfrac{\beta_{0,a}^2}
 {s+i\alpha_{1,a}
 + \cfrac{\beta_{1,a}^2}
 {s+i\alpha_{2,a}+\ddots}}}}.
$$

Consequently, the memory kernel is not an optional post-processing correction:
it is the continued-fraction tail that determines the poles and shape of the
correlation spectrum. Truncating the Jacobi recurrence at order $N$ terminates
this tail and is the finite representation of the paper's closure
$K_{N+1}(t)=0$.

For `profile="lorentzian"`, the code evaluates this kernel-containing continued
fraction directly at $s=\eta-i\omega$. For `profile="gaussian"`, it diagonalizes
the mathematically equivalent finite Jacobi matrix and reconstructs the same
poles and oscillator weights with Gaussian broadening. Neither route uses the
Jackson damping kernel from KPM; that is unrelated to the MKCT memory kernel.

## 3. Jacobi continued fraction

For every $\lvert\phi_a\rangle$, a Hermitian Lanczos recurrence is applied to
$H-E_0$:

$$
\begin{aligned}
\lvert q_0\rangle &= \frac{\lvert\phi_a\rangle}{\sqrt{C_{0,a}}}, \\
\alpha_n &= \langle q_n\rvert(H-E_0)\lvert q_n\rangle, \\
\lvert r_n\rangle &= (H-E_0)\lvert q_n\rangle
 - \alpha_n\lvert q_n\rangle
 - \beta_{n-1}\lvert q_{n-1}\rangle, \\
\beta_n &= \lVert r_n\rVert, \\
\lvert q_{n+1}\rangle &= \frac{\lvert r_n\rangle}{\beta_n}.
\end{aligned}
$$

Full reorthogonalization is used to prevent loss of orthogonality and duplicate
or ghost poles at high order. The resulting diagonal coefficients $\alpha_n$
and off-diagonal coefficients $\beta_n$ define a finite Jacobi matrix. This is
the numerically conditioned continued-fraction representation associated with
Eqs. (21)--(23) of `MKCT.pdf`; it avoids forming unstable high powers of the
Hamiltonian or explicitly dividing the numerator and denominator polynomials
from Eq. (18).

The normalized Laplace-domain correlation is evaluated as

$$
C_a(s) =
\cfrac{1}{s+i\alpha_0
 + \cfrac{\beta_0^2}{s+i\alpha_1
 + \cfrac{\beta_1^2}{s+i\alpha_2+\ddots}}}.
$$

For direct Lorentzian evaluation, $s=\eta-i\omega$ and the directional
spectrum is $\operatorname{Re}[C_{0,a}C_a(s)]$.

## 4. Automatic hierarchy cutoff

An explicit `N_cutoff` uses exactly that many Lanczos/Jacobi levels. When
`N_cutoff=None`, the implementation follows the convergence study in the paper:

$$
N \in \{4,5,6,7,8,9,10,20,40\}.
$$

Each finite convergent is reconstructed on the requested energy grid and
peak-normalized. The mean absolute change from the preceding spectrum is
computed. The first order satisfying

$$
\operatorname{mean}\!\left(\left|I_N-I_{\mathrm{previous}}\right|\right)
< 10^{-6}.
$$

is selected. The $10^{-6}$ threshold is the accuracy level used in the paper's
CF-MKCT convergence discussion. Molecular spectra can require more levels than
the spin-boson example, so an unconverged sequence continues as
`80, 160, 320, ...`, bounded by the Hilbert-space dimension or `max_cutoff`.
The finite hierarchy corresponds to the paper's closure $K_{N+1}=0$.

For `NH3_sto3g_8_7`, the default tolerance selects `N_cutoff=320`.

## 5. Spectrum reconstruction

`MKCT_AS` constructs a uniform grid from 0 to `XLIM` eV and converts it to
Hartree internally. Two profiles are available:

- `profile="lorentzian"` directly evaluates the Laplace-domain continued
  fraction using `broadening_eV` as $\eta$.
- `profile="gaussian"` (default) diagonalizes the finite Jacobi matrix. Its
  eigenvalues are transition energies and the squared first-row eigenvector
  elements, multiplied by $C_{0,a}$, are transition weights. Gaussian delta
  functions of width `broadening_eV` are then placed at those energies.

The default Gaussian directional spectrum is therefore

$$
I_a(\omega)
= 2\pi\sum_j w_{a,j}
  \frac{\exp\!\left[-\dfrac{(\epsilon_{a,j}-\omega)^2}{2\sigma^2}\right]}
       {\sqrt{2\pi}\,\sigma}.
$$

Negative numerical noise is clipped to zero. The X, Y, and Z spectra are
summed first, and the resulting total is normalized once by its global maximum:

$$
\begin{aligned}
I(\omega) &= \sum_a \max\!\left(I_a(\omega),0\right), \\
I_{\mathrm{normalized}}(\omega)
&= \frac{I(\omega)}{\max_{\omega} I(\omega)}.
\end{aligned}
$$

## 6. Saved results

With `SAVE=True`, the following arrays are written into the molecular dataset:

```text
<data_name>_energy_mkct.npy
<data_name>_intensity_mkct.npy
```

The first contains excitation energies in eV. The second contains the
peak-normalized summed spectrum.

With `use_nqs=True`, the corresponding filenames are
`<data_name>_energy_mkct_NQS.npy` and
`<data_name>_intensity_mkct_NQS.npy` so the two modes do not overwrite each
other.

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

To use the exported neural quantum state:

```python
energy_eV, intensity_nqs = MKCT_AS(
    "NH3_sto3g_8_7",
    N_cutoff=None,
    use_nqs=True,
    SAVE=True,
)
```

The NQS state export is produced by:

```bash
python -u -m snqs_kpm.nqs.run_moments <existing workflow arguments>
```

The main workflow invokes the same calculation after KPM and FCI:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/main.py \
  --mol-name NH3 --basis sto-3g \
  --active-electrons 8 --active-orbitals 7
```

For the validated NH3 dataset, automatic CF-MKCT and the independently
reconstructed reference have the same principal peak at `24.6746747 eV`; the
maximum normalized-grid difference was approximately `9.53e-12`.
