# MKCT-NQS Math Workflow

This note summarizes the mathematics of the `MKCT-NQS` path, focusing only on
how the trained neural quantum state enters the CF-MKCT spectrum calculation.
The implementation entry point is `MKCT_AS(..., use_nqs=True)`.

## 1. NQS State Principle

The neural quantum state represents the electronic wavefunction in a selected
many-electron occupation basis. Let

$$
\mathcal{B}
=
\left\{|x\rangle\right\}_{x=1}^{D}
$$

be the restricted Hilbert-space basis after fixing the active-space electron
sector. The NQS ansatz assigns a complex amplitude to each configuration:

$$
\psi_\theta(x)
=
\langle x|\psi_\theta\rangle
=
A_\theta(x)\exp\left[i\Phi_\theta(x)\right],
$$

where $A_\theta(x)$ and $\Phi_\theta(x)$ are produced by the neural network.
Equivalently,

$$
|\psi_\theta\rangle
=
\sum_{x \in \mathcal{B}}
\psi_\theta(x)|x\rangle.
$$

The normalized variational state is

$$
|\tilde{\psi}_\theta\rangle
=
\frac{|\psi_\theta\rangle}
{\sqrt{\sum_x |\psi_\theta(x)|^2}}.
$$

Training minimizes the Rayleigh quotient

$$
E_\theta
=
\frac{\langle \psi_\theta|H|\psi_\theta\rangle}
{\langle \psi_\theta|\psi_\theta\rangle}.
$$

In a sampled formulation this is commonly written with the local energy

$$
E_{\mathrm{loc}}(x)
=
\frac{(H\psi_\theta)(x)}{\psi_\theta(x)}
=
\sum_y H_{xy}\frac{\psi_\theta(y)}{\psi_\theta(x)},
$$

and probability distribution

$$
p_\theta(x)
=
\frac{|\psi_\theta(x)|^2}{\sum_y|\psi_\theta(y)|^2}.
$$

Then

$$
E_\theta
=
\sum_x p_\theta(x)E_{\mathrm{loc}}(x).
$$

For `MKCT-NQS`, the trained state is evaluated on the full restricted subspace,
not just kept as samples. The exported vector is therefore

$$
\psi_{\theta,\mathrm{export}} =
\left(\psi_\theta(x_1), \ldots, \psi_\theta(x_D)\right)^T,
$$

with normalization enforced before it is used by CF-MKCT.

## 2. Exported Inputs From NQS

The NQS moment workflow exports a restricted-basis Hamiltonian, dipole
operators, neural state, and variational energy:

```text
<data_name>_NQS_ham_sp.pkl
<data_name>_NQS_dip_sp_XYZ.pkl
<data_name>_NQS_psi0.npy
<data_name>_NQS_e_gs_HSC_NOM.npy
```

Mathematically these are

$$
H \in \mathbb{C}^{D \times D},
\qquad
\mu_\alpha \in \mathbb{C}^{D \times D},
\qquad
|\psi_\theta\rangle \in \mathbb{C}^{D},
\qquad
E_\theta = \langle \psi_\theta | H | \psi_\theta \rangle,
$$

where $\alpha \in \{x,y,z\}$ labels the available Cartesian dipole components.
The state is normalized before CF-MKCT propagation:

$$
|\psi_0\rangle =
\frac{|\psi_\theta\rangle}{\sqrt{\langle \psi_\theta|\psi_\theta\rangle}}.
$$

In `MKCT-NQS`, $|\psi_0\rangle$ and $E_0$ are the NQS state and NQS energy,
not an exact sparse eigensolver result:

$$
E_0 \equiv E_\theta.
$$

The Hamiltonian and dipoles are represented in the same restricted occupation
basis used by the exported NQS vector:

$$
H_{xy} = \langle x|H|y\rangle,
\qquad
(\mu_\alpha)_{xy} = \langle x|\mu_\alpha|y\rangle.
$$

This basis consistency is the key interface between NQS and MKCT-NQS.

## 3. Dipole-Excited Initial State

For each dipole direction, CF-MKCT first applies the dipole to the NQS state:

$$
|\eta_\alpha\rangle = \mu_\alpha |\psi_0\rangle.
$$

The elastic ground-state component is removed by subtracting the dipole
expectation value:

$$
d_\alpha = \langle \psi_0 | \mu_\alpha | \psi_0 \rangle,
$$

$$
|\phi_\alpha\rangle =
|\eta_\alpha\rangle - d_\alpha |\psi_0\rangle
=
\left(\mu_\alpha - d_\alpha I\right)|\psi_0\rangle.
$$

This removes the zero-frequency elastic contribution from the absorption
spectrum.

The oscillator-strength prefactor for direction $\alpha$ is

$$
C_{0,\alpha}
=
\langle \phi_\alpha | \phi_\alpha \rangle.
$$

The normalized first Krylov vector is

$$
|q_{0,\alpha}\rangle =
\frac{|\phi_\alpha\rangle}{\sqrt{C_{0,\alpha}}}.
$$

## 4. Shifted Hamiltonian

The recurrence propagates excitation energies relative to the NQS ground-state
energy:

$$
\bar{H} = H - E_0 I.
$$

Because $E_0$ is the NQS variational energy, the MKCT-NQS spectrum includes both
the physical response approximation and any residual error in the trained NQS
state.

The exact ground-state response would use

$$
H|\psi_{\mathrm{exact}}\rangle
=
E_{\mathrm{exact}}|\psi_{\mathrm{exact}}\rangle.
$$

For the NQS state, this relation is only approximate:

$$
H|\psi_\theta\rangle
=
E_\theta|\psi_\theta\rangle + |\epsilon_\theta\rangle,
$$

where the residual

$$
|\epsilon_\theta\rangle
=
\left(H-E_\theta I\right)|\psi_\theta\rangle
$$

measures remaining variational error. MKCT-NQS propagates this exported state as
given, so spectral differences from exact-state MKCT can come from both finite
MKCT cutoff and NQS state error.

## 5. Lanczos/Jacobi Recurrence

For each dipole direction, CF-MKCT builds a Hermitian Jacobi representation of
$\bar{H}$ in the Krylov space generated from $|q_{0,\alpha}\rangle$:

$$
\mathcal{K}_N(\bar{H}, q_{0,\alpha})
=
\operatorname{span}
\left\{
|q_{0,\alpha}\rangle,
\bar{H}|q_{0,\alpha}\rangle,
\bar{H}^2|q_{0,\alpha}\rangle,
\ldots,
\bar{H}^{N-1}|q_{0,\alpha}\rangle
\right\}.
$$

The three-term recurrence is

$$
|r_{n,\alpha}\rangle
=
\bar{H}|q_{n,\alpha}\rangle
- \beta_{n-1,\alpha}|q_{n-1,\alpha}\rangle,
$$

$$
a_{n,\alpha}
=
\langle q_{n,\alpha}|r_{n,\alpha}\rangle,
$$

$$
|r_{n,\alpha}\rangle
\leftarrow
|r_{n,\alpha}\rangle
- a_{n,\alpha}|q_{n,\alpha}\rangle,
$$

$$
\beta_{n,\alpha}
=
\|r_{n,\alpha}\|,
\qquad
|q_{n+1,\alpha}\rangle
=
\frac{|r_{n,\alpha}\rangle}{\beta_{n,\alpha}}.
$$

In matrix form this produces a finite Jacobi matrix

$$
J_\alpha =
\begin{pmatrix}
a_{0,\alpha} & \beta_{0,\alpha} & 0 & \cdots \\
\beta_{0,\alpha} & a_{1,\alpha} & \beta_{1,\alpha} & \cdots \\
0 & \beta_{1,\alpha} & a_{2,\alpha} & \cdots \\
\vdots & \vdots & \vdots & \ddots
\end{pmatrix}.
$$

This is CF-MKCT's conditioned form of the moment hierarchy. It avoids explicitly
forming unstable high-order power moments of $\bar{H}$.

## 6. Continued Fraction

The finite Jacobi coefficients define the Laplace-domain correlation continued
fraction:

$$
C_\alpha(s)
=
\frac{1}{
s + i a_{0,\alpha}
+ \dfrac{\beta_{0,\alpha}^2}{
s + i a_{1,\alpha}
+ \dfrac{\beta_{1,\alpha}^2}{
s + i a_{2,\alpha} + \cdots
}}}.
$$

The directional response includes the dipole-strength prefactor:

$$
G_\alpha(s) = C_{0,\alpha} C_\alpha(s).
$$

## 7. Pole-And-Weight Spectrum

For the default Gaussian reconstruction, the finite Jacobi matrix is
diagonalized:

$$
J_\alpha u_{k,\alpha}
=
\omega_{k,\alpha} u_{k,\alpha}.
$$

The oscillator weight of pole $k$ in direction $\alpha$ is

$$
w_{k,\alpha}
=
C_{0,\alpha}
\left|u_{k,\alpha}^{(0)}\right|^2,
$$

where $u_{k,\alpha}^{(0)}$ is the first component of the normalized Jacobi
eigenvector.

With Gaussian broadening $\sigma$, the directional absorption spectrum is

$$
I_\alpha(\omega)
=
2\pi
\sum_k
w_{k,\alpha}
\frac{1}{\sqrt{2\pi}\sigma}
\exp\left[
-\frac{1}{2}
\left(
\frac{\omega_{k,\alpha}-\omega}{\sigma}
\right)^2
\right].
$$

The isotropic spectrum is summed after preserving directional oscillator
strengths:

$$
I(\omega)
=
\sum_{\alpha}
\max\left(I_\alpha(\omega), 0\right).
$$

The saved output is peak-normalized:

$$
I_{\mathrm{out}}(\omega)
=
\frac{I(\omega)}{\max_{\omega'} I(\omega')}.
$$

The public output grid is in electronvolts:

$$
E_{\mathrm{eV}} = \omega \times 27.211386245988.
$$

## 8. What Is NQS-Specific

The NQS-specific substitution is

$$
|\psi_{\mathrm{exact}}\rangle,\ E_{\mathrm{exact}}
\quad \longrightarrow \quad
|\psi_\theta\rangle,\ E_\theta.
$$

All later MKCT steps are unchanged:

$$
\mu_\alpha|\psi_0\rangle
\rightarrow
|\phi_\alpha\rangle
\rightarrow
\mathcal{K}_N(\bar{H}, q_{0,\alpha})
\rightarrow
J_\alpha
\rightarrow
\{(\omega_{k,\alpha}, w_{k,\alpha})\}
\rightarrow
I(\omega).
$$

Thus `MKCT-NQS` is not using the KPM Chebyshev recurrence and is not using the
old faulty initialization where the first propagated state was built from
$H|\psi_0\rangle$. It applies the dipole first, removes the elastic component,
and then builds the MKCT continued fraction from the centered dipole-excited
state.
