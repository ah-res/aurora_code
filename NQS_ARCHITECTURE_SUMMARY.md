# NQS Architecture Summary

This note summarizes the neural quantum state (NQS) architecture implemented in
`aurora_mkct/nqs`. The user request mentioned `snqs_npm`; this repository does not
contain that folder, so this summary refers to the `aurora_mkct/nqs` package.

## Mathematical Pipeline

The NQS workflow starts from a second-quantized electronic Hamiltonian and ends
with a trainable complex wavefunction over qubit occupation strings. In abstract
form, the calculation is:

$$
\hat{H}_{\mathrm{ferm}}
\xrightarrow{\mathrm{Jordan\text{-}Wigner}}
\hat{H}_{q}
= \sum_{k=1}^{K} c_k \hat{P}_k,
\qquad
\hat{P}_k \in \{I,X,Y,Z\}^{\otimes N},
$$

followed by variational optimization of

$$
\Psi_\theta(s)
= \langle s | \Psi_\theta \rangle,
\qquad
s \in \mathcal{H}_{N_\alpha,N_\beta}
\subset \{-1,+1\}^{N}.
$$

The main implementation path is:

- `aurora_mkct/nqs/_base.py`: ground-state NQS training.
- `aurora_mkct/nqs/_base_moments.py`: KPM/correlation-moment generation.
- `aurora_mkct/nqs/network/wavefunction.py`: complex wavefunction wrapper.
- `aurora_mkct/nqs/network/network/nade.py`: orbital NADE neural architecture.
- `aurora_mkct/nqs/optimizer/energy.py`: variational optimization.
- `aurora_mkct/nqs/optimizer/hamiltonian.py`: sparse Pauli Hamiltonian backend.

## Fermionic Hamiltonian

For molecular electronic structure, the usual active-space Hamiltonian has the
form

$$
\hat{H}_{\mathrm{ferm}}
= E_{\mathrm{core}}
+ \sum_{pq} h_{pq} a_p^\dagger a_q
+ \frac{1}{2}\sum_{pqrs} h_{pqrs}
a_p^\dagger a_q^\dagger a_r a_s .
$$

Here \(a_p^\dagger\) and \(a_p\) create and annihilate electrons in spin-orbital
\(p\). The NQS routines do not train directly on these ladder operators. They
consume qubit-space `QubitOperator` objects, produced upstream from molecular
Hamiltonian and dipole data.

Dipole operators enter similarly as one-body fermionic observables,

$$
\hat{\mu}_\alpha
= \sum_{pq} \mu^{(\alpha)}_{pq} a_p^\dagger a_q,
\qquad
\alpha \in \{x,y,z\},
$$

and are transformed to Pauli-string series before the NQS/KPM moment machinery
uses them.

## Jordan-Wigner Transformation

The Jordan-Wigner transform in `aurora_mkct/transforms/jordan_wigner.py` maps each
spin orbital to one qubit. The creation and annihilation operators are encoded as

$$
a_j^\dagger
\mapsto
\left(\prod_{\ell=0}^{j-1} Z_\ell\right)
\frac{X_j - iY_j}{2},
\qquad
a_j
\mapsto
\left(\prod_{\ell=0}^{j-1} Z_\ell\right)
\frac{X_j + iY_j}{2}.
$$

The parity string

$$
\prod_{\ell=0}^{j-1} Z_\ell
$$

is the essential Jordan-Wigner ingredient: it stores the parity of all lower
indexed orbitals and preserves fermionic anticommutation after mapping to qubit
Pauli operators.

Number operators become diagonal Pauli terms:

$$
n_j = a_j^\dagger a_j
\mapsto
\frac{I - Z_j}{2}.
$$

The transformed Hamiltonian is therefore a weighted Pauli expansion,

$$
\hat{H}_q
= \sum_{k=1}^{K} c_k
\prod_{j \in S_k} \sigma_j^{(k)},
\qquad
\sigma_j^{(k)} \in \{X,Y,Z\}.
$$

The optimized interaction-operator path maps one- and two-body tensor entries
directly into Pauli strings. For example, off-diagonal one-body hopping terms
produce parity-string-separated \(XX\), \(YY\), \(YX\), and \(XY\) components.
For \(p < q\), the code uses the same algebraic structure as

$$
a_p^\dagger a_q + a_q^\dagger a_p
\mapsto
\frac{1}{2}
\left(
X_p Z_{p+1}\cdots Z_{q-1}X_q
+ Y_p Z_{p+1}\cdots Z_{q-1}Y_q
\right),
$$

with additional \(XY/YX\) terms when the coefficient is complex.

## Restricted Hilbert Space

The Hilbert utilities in `aurora_mkct/nqs/utils/hilbert.py` represent computational
basis states as signed bit strings,

$$
s = (s_0,\ldots,s_{N-1}),
\qquad
s_j \in \{-1,+1\}.
$$

In the molecular convention used by the NQS path, \(+1\) corresponds to an
occupied spin orbital and \(-1\) to an unoccupied spin orbital. Physical training
usually restricts the basis to a fixed electron sector:

$$
\mathcal{H}_{N_\alpha,N_\beta}
=
\left\{
s \in \{-1,+1\}^{N}
:
\sum_{j \in \alpha} \frac{s_j+1}{2} = N_\alpha,
\quad
\sum_{j \in \beta} \frac{s_j+1}{2} = N_\beta
\right\}.
$$

The code also supports unrestricted and partially restricted sectors, but the
molecular workflows normally build a restricted alpha/beta basis from the
molecule metadata.

Integer state indices are used for sparse matrix construction. Conceptually,
for binary occupations \(b_j=(s_j+1)/2\),

$$
\mathrm{idx}(s)
= \sum_{j=0}^{N-1} b_j 2^j.
$$

The Hilbert object stores maps between full \(2^N\) indices and restricted
subspace indices so that Pauli-coupled states outside
\(\mathcal{H}_{N_\alpha,N_\beta}\) can be discarded.

## Complex Autoregressive Wavefunction

The active ansatz is `NAQSComplex_NADE_orbitals`, wrapping
`ComplexAutoregressiveMachine1D_OrbitalNade`. It represents a complex
wavefunction in polar form,

$$
\Psi_\theta(s)
= A_\theta(s) e^{i\phi_\theta(s)}
= \exp\left(\log A_\theta(s) + i\phi_\theta(s)\right).
$$

The model is autoregressive. If the state is decomposed into \(M=N/2\)
spatial-orbital shells,

$$
s = (o_1,\ldots,o_M),
\qquad
o_m = (s_{2m},s_{2m+1}),
$$

then each shell has four possible occupations:

$$
o_m \in \{|00\rangle, |10\rangle, |01\rangle, |11\rangle\}.
$$

The ansatz factorizes the amplitude through conditional probabilities:

$$
|\Psi_\theta(s)|^2
=
\prod_{m=1}^{M}
p_\theta(o_m \mid o_{<m}),
$$

so that

$$
\log A_\theta(s)
=
\frac{1}{2}
\sum_{m=1}^{M}
\log p_\theta(o_m \mid o_{<m}).
$$

The phase is represented additively:

$$
\phi_\theta(s)
=
\sum_{m=1}^{M}
\phi_{\theta,m}(o_m \mid o_{<m}),
$$

giving

$$
\log \Psi_\theta(s)
=
\sum_{m=1}^{M}
\left[
\frac{1}{2}\log p_\theta(o_m \mid o_{<m})
+ i\phi_{\theta,m}(o_m \mid o_{<m})
\right].
$$

In the implementation, amplitude outputs use `SoftmaxLogProbAmps`, so the
conditional shell amplitudes are normalized locally. This local normalization is
what enables direct autoregressive sampling without Markov-chain moves.

## Orbital Blocks and Lookup Tables

For shell \(m\), the NADE block receives the previous shell history \(o_{<m}\)
and outputs scores for the four next-shell occupations. Abstractly,

$$
z^{(A)}_m
= f^{(A)}_{\theta_m}(o_{<m}),
\qquad
z^{(\phi)}_m
= f^{(\phi)}_{\theta_m}(o_{<m}).
$$

The amplitude logits become normalized log-amplitudes:

$$
\ell_{m,r}
=
\frac{1}{2}
\log
\frac{\exp z^{(A)}_{m,r}}
{\sum_{r'} \exp z^{(A)}_{m,r'}},
\qquad
r \in \{00,10,01,11\}.
$$

The phase block returns shell phases \(\varphi_{m,r}\). For the selected shell
occupation \(o_m=r\), the contribution to the full log wavefunction is

$$
\log\Psi_{\theta,m}
= \ell_{m,r} + i\varphi_{m,r}.
$$

Each shell block is either:

- `OrbitalBlock`, an MLP with configurable hidden widths and activation.
- `OrbitalLUT`, a trainable lookup table for early shells when `num_lut > 0`.

The wrapper also maintains permutations between physical qubit order, model
order, and shell order. With the default reversed ordering, the model learns
conditionals in the reverse orbital sequence while still evaluating physical
states in the original qubit basis.

## Electron Masking

Electron-count masking enforces the restricted Hilbert sector during
autoregressive generation. Suppose, before shell \(m\), the partial alpha and
beta occupation counts are

$$
n_\alpha^{(<m)}
= \sum_{r<m} \frac{s_{2r}+1}{2},
\qquad
n_\beta^{(<m)}
= \sum_{r<m} \frac{s_{2r+1}+1}{2}.
$$

For a candidate next shell \(o_m=(u_\alpha,u_\beta)\), the candidate is invalid
if it makes the final target counts impossible:

$$
n_\alpha^{(<m)} + u_\alpha > N_\alpha
\quad \text{or} \quad
n_\beta^{(<m)} + u_\beta > N_\beta,
$$

or if too few remaining shells exist to reach \(N_\alpha,N_\beta\). The code
implements this by masking invalid shell outputs before applying the amplitude
normalization.

The masking mode is controlled by `NadeMasking`:

- `NONE`: no physical-sector masking.
- `PARTIAL`: masking is skipped at the final shell.
- `FULL`: masking is applied throughout the chain.

## Spin-exchange Symmetry

When spin symmetry is enabled, the model identifies alpha/beta-exchanged
histories. Let \(S\) be the exchange operation

$$
S(o_1,\ldots,o_M)
=
(\tilde{o}_1,\ldots,\tilde{o}_M),
\qquad
\tilde{o}_m=(s_{2m+1},s_{2m}).
$$

For amplitudes, the architecture symmetrizes conditional outputs so that

$$
A_\theta(s) \approx A_\theta(Ss).
$$

For phases, the implementation can add a parity-dependent shift. In simplified
form, the phase relation is

$$
\phi_\theta(Ss)
=
\phi_\theta(s) + \pi\,\nu(s)
\pmod{2\pi},
$$

where \(\nu(s)\) is determined from the number of spin-exchanged singly occupied
shell patterns. This gives the model a way to encode sign changes while sharing
amplitude structure across spin-exchanged configurations.

If the molecule has nonzero spin projection and the workflow restricts to
\(m_s=S\), the orchestration code disables amplitude spin symmetry because the
alpha and beta sectors are no longer exchange-equivalent in that restricted
sector.

## Sparse Pauli Coupling Algebra

The Pauli backend rewrites each Pauli string in a bit-mask form. For one Pauli
term

$$
\hat{P}_k
= \bigotimes_{j=0}^{N-1} \sigma_{k,j},
\qquad
\sigma_{k,j}\in\{I,X,Y,Z\},
$$

define an \(XY\) flip mask

$$
x_{k,j} =
\begin{cases}
1, & \sigma_{k,j}\in\{X,Y\},\\
0, & \sigma_{k,j}\in\{I,Z\},
\end{cases}
$$

and a \(YZ\) parity mask

$$
y_{k,j} =
\begin{cases}
1, & \sigma_{k,j}\in\{Y,Z\},\\
0, & \sigma_{k,j}\in\{I,X\}.
\end{cases}
$$

For an integer-encoded state \(i\), the connected state under this Pauli string
is

$$
j = i \oplus x_k,
$$

where \(\oplus\) is bitwise XOR. The sign/phase is obtained from the parity of
occupied bits touched by the \(YZ\) mask:

$$
\eta_k(i)
= (-1)^{\operatorname{popcount}(i \,\&\, y_k)}
\times i^{n_Y(k)},
$$

up to the coefficient convention already absorbed into the stored coupling
\(c_k\). The Hamiltonian matrix element is then accumulated as

$$
H_{ij}
\mathrel{+}=
c_k\,\eta_k(i),
\qquad
j=i\oplus x_k.
$$

The implementation stores these couplings in sparse CSR matrices and discards
transitions whose \(j\) index falls outside the restricted electron sector.
The same bit-mask algebra is used for dipole Pauli series.

## Variational Objective

The variational energy minimized during ground-state training is

$$
E(\theta)
=
\frac{\langle \Psi_\theta | \hat{H} | \Psi_\theta\rangle}
{\langle \Psi_\theta | \Psi_\theta\rangle}.
$$

In a normalized sampling distribution

$$
p_\theta(s)=\frac{|\Psi_\theta(s)|^2}{\sum_{s'}|\Psi_\theta(s')|^2},
$$

the local energy is

$$
E_{\mathrm{loc}}(s)
=
\frac{1}{\Psi_\theta(s)}
\sum_{s'} H_{s,s'}\Psi_\theta(s').
$$

The exact expectation can be written as

$$
E(\theta)
=
\sum_s p_\theta(s) E_{\mathrm{loc}}(s)
=
\mathbb{E}_{s\sim p_\theta}
\left[E_{\mathrm{loc}}(s)\right].
$$

The optimizer estimates this expectation from autoregressive samples. Its
gradient estimator follows the standard log-derivative form:

$$
\nabla_\theta E
=
2\,\mathrm{Re}
\left[
\mathbb{E}_{s\sim p_\theta}
\left[
\left(E_{\mathrm{loc}}(s)-E\right)
\nabla_\theta \log \Psi_\theta(s)
\right]
\right].
$$

The code computes \(\log\Psi_\theta(s)\), builds or retrieves the sparse
Hamiltonian couplings for sampled states, evaluates \(E_{\mathrm{loc}}(s)\), and
backpropagates the centered estimator through the neural log-wavefunction.

## Moment-generation Path

The moment workflow in `aurora_mkct/nqs/_base_moments.py` reuses the same trained
wavefunction and Pauli backend. For KPM, the Hamiltonian is scaled to a
Chebyshev domain:

$$
\tilde{H}
=
\frac{\hat{H}-H_{\mathrm{center}}I}{H_{\mathrm{scale}}}.
$$

Correlation moments have the schematic form

$$
\mu_n^{(\alpha)}
=
\langle \Psi_0 |
\hat{\mu}_\alpha
T_n(\tilde{H})
\hat{\mu}_\alpha
| \Psi_0 \rangle,
$$

where \(T_n\) is the \(n\)-th Chebyshev polynomial and
\(\hat{\mu}_\alpha\) is a Jordan-Wigner-transformed dipole component. In the NQS
path, the same sparse Pauli machinery supplies both \(\tilde{H}\) actions and
dipole-series actions on sampled or restricted basis states.

## Summary

The architecture is mathematically a complex autoregressive ansatz over a
fixed-electron qubit Hilbert space:

$$
\Psi_\theta(s)
=
\prod_{m=1}^{N/2}
\exp\left[
\frac{1}{2}\log p_\theta(o_m\mid o_{<m})
+ i\phi_{\theta,m}(o_m\mid o_{<m})
\right],
\qquad
s\in\mathcal{H}_{N_\alpha,N_\beta}.
$$

Jordan-Wigner transformation supplies the Pauli Hamiltonian

$$
\hat{H}_q=\sum_k c_k\hat{P}_k,
$$

and the optimizer evaluates it through sparse bit-mask couplings rather than
dense matrix construction. The result is a variational molecular NQS workflow
that combines exact fermion-to-qubit parity accounting, physical electron-sector
constraints, direct autoregressive sampling, and sparse local-energy evaluation.
