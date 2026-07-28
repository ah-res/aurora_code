# Electron-Phonon Integrated NQS

This note documents the electron-phonon NQS workflow implemented in
`snqs_kpm.elph.paper_nqs` and exposed by `snqs_kpm.nqs.run_elph`.  The design is
paper-first: when the older molecular electron-phonon helper and
`literature/elph_nqs.pdf` use different conventions, this path follows the
paper's Holstein-style model and variational basis-state encoder.

The current implementation is a small-reference workflow.  It builds explicit
sparse Hamiltonians, optionally compresses the phonon basis with the paper's
variational encoder, solves the ground state exactly or with the compact
full-product NQS reference model, and exports MKCT-compatible artifacts.

## 1. Product Electron-Phonon Basis

For a lattice with `L` sites and fixed spinless electron number `N_e`, the
electronic basis is the set of occupation bitstrings

```math
|x\rangle = |x_1 x_2 \cdots x_L\rangle,\qquad
x_i \in \{0,1\},\qquad \sum_{i=1}^L x_i = N_e .
```

The number of electronic configurations is

```math
D_e = {L \choose N_e}.
```

For `M` phonon modes, mode `l` is represented by a truncated Fock basis

```math
|m_l\rangle,\qquad m_l = 0,1,\ldots,N_l-1 ,
```

where `N_l` is the number of retained levels for that mode.  The full phonon
product basis is

```math
|m\rangle = |m_1,m_2,\ldots,m_M\rangle,
\qquad
D_p = \prod_{l=1}^M N_l .
```

The full electron-phonon basis is

```math
|x,m\rangle = |x\rangle \otimes |m\rangle,
\qquad
D = D_e D_p .
```

In code this metadata is carried by `ProductElectronPhononBasis`.  The flattened
index order is electron-major:

```math
\mathrm{flat}(a,b) = a D_p + b ,
```

where `a` indexes the electronic bitstring and `b` indexes the phonon product
state.

## 2. Paper Hamiltonian

The implemented model is a spinless Holstein Hamiltonian:

```math
\hat H
= \hat H_{\mathrm{el}}
+ \sum_{l=1}^{M} \omega_l \hat b_l^\dagger \hat b_l
+ \sum_{i=1}^{L}\sum_{l=1}^{M}
g_{i l}\omega_l \hat n_i(\hat b_l^\dagger+\hat b_l).
```

Here

```math
\hat n_i |x\rangle = x_i |x\rangle ,
```

and `g_il` is dimensionless.  Therefore the displacement-coupling coefficient
used in the matrix is `g_il * omega_l`.

For the built-in spinless Holstein helper, the electronic part is nearest-neighbor
hopping:

```math
\hat H_{\mathrm{el}}
= -t \sum_{\langle i,j\rangle}
\left(\hat c_i^\dagger \hat c_j + \hat c_j^\dagger \hat c_i\right).
```

The helper supports open and periodic boundary conditions.  With periodic
boundary conditions, the neighbor list includes the final link from site `L` back
to site `1`.

The truncated local phonon matrices are

```math
\hat b^\dagger \hat b
= \sum_{m=0}^{N-1} m |m\rangle\langle m|,
```

and

```math
\hat b^\dagger+\hat b
= \sum_{m=0}^{N-2}\sqrt{m+1}
\left(|m+1\rangle\langle m| + |m\rangle\langle m+1|\right).
```

The explicit full-basis builder is `build_paper_elph_hamiltonian`.

## 3. Fully Electronic NQS Comparison

The existing fully electronic NQS workflow represents molecular active-space
electronic basis states directly as occupation strings.  There is no unary or
binary level encoding there because the basis states are not harmonic oscillator
levels.  A many-electron determinant or configuration is represented by orbital
occupation data, and the NQS learns amplitudes over those electronic
configurations.

The electron-phonon path is different because a phonon mode has an infinite local
Hilbert space.  A truncation or encoding is required before the state can be
represented by a finite model.

## 4. Variational Basis-State Encoder

The paper's key idea is to replace a fixed low-level phonon truncation by a
learned local phonon subspace.  For each phonon mode `l`, define an encoder
matrix

```math
C^{[l]} \in \mathbb{R}^{N_l^{\mathrm{full}}\times N_l^{\mathrm{enc}}},
```

where `N_l^full` is the number of Fock levels available to the encoder and
`N_l^enc` is the number of encoded basis states retained in the simulation.
Usually

```math
N_l^{\mathrm{enc}} \ll N_l^{\mathrm{full}} .
```

The encoded basis vector `|n_l>` corresponds to a linear combination of full Fock
states:

```math
|n_l\rangle_{\mathrm{enc}}
\equiv
\sum_{m_l=0}^{N_l^{\mathrm{full}}-1}
C^{[l]}_{m_l n_l}|m_l\rangle .
```

The paper writes the encoder operator as

```math
\hat B^{[l]}
=
\sum_{m_l,n_l}
C^{[l]}_{m_l n_l}
|n_l\rangle_l\langle m_l|_l .
```

The columns of `C[l]` must be orthonormal:

```math
\sum_{m_l}
C^{[l]}_{m_l n}
C^{[l]*}_{m_l n'}
= \delta_{n n'} ,
```

or, in matrix form,

```math
C^{[l]\dagger} C^{[l]} = I .
```

This is the paper's Eq. 3 constraint.  The code currently uses real-valued
encoders for ground-state Holstein tests, so this is implemented as

```math
C^{[l]T} C^{[l]} = I .
```

The initialization is the paper's identity truncation:

```math
C^{[l]}_{m n} = \delta_{mn},
```

for the first `N_l^enc` Fock levels.

## 5. Encoded Operators

A local full-Fock phonon operator `h_l` is projected into the encoded basis as

```math
\tilde h_l = C^{[l]T} h_l C^{[l]} .
```

For example,

```math
\widetilde{b_l^\dagger b_l}
= C^{[l]T}(b_l^\dagger b_l)C^{[l]},
```

and

```math
\widetilde{b_l^\dagger+b_l}
= C^{[l]T}(b_l^\dagger+b_l)C^{[l]}.
```

The fully encoded Hamiltonian is assembled by replacing every local phonon
operator with its encoded version:

```math
\tilde H(C)
=
\hat H_{\mathrm{el}}\otimes I_{\mathrm{enc}}
+ \sum_l \omega_l I_e\otimes
\widetilde{b_l^\dagger b_l}
+ \sum_{i,l} g_{il}\omega_l \hat n_i\otimes
\widetilde{b_l^\dagger+b_l}.
```

In code this is `build_encoded_paper_elph_hamiltonian`.

The encoded Hilbert-space size is

```math
D_{\mathrm{enc}}
=
D_e \prod_l N_l^{\mathrm{enc}},
```

whereas the full comparison Hilbert-space size is

```math
D_{\mathrm{full}}
=
D_e \prod_l N_l^{\mathrm{full}} .
```

The objective of the encoder is to approach full-Fock accuracy while working in
the smaller `D_enc` space.

## 6. Half-Encoded Hamiltonian

The paper does not update `C[l]` using a Hamiltonian where every phonon mode is
already compressed.  Instead, for a target mode `l`, it defines a half-encoded
Hamiltonian:

```math
\tilde H^{[l]}
=
\left(\prod_{k\ne l}\hat B^{[k]}\right)
\hat H
\left(\prod_{k\ne l}\hat B^{[k]\dagger}\right).
```

Only the target mode `l` remains in the full Fock basis.  All other modes are
encoded.  Its basis dimension is

```math
D_{\mathrm{half}}^{[l]}
=
D_e N_l^{\mathrm{full}}\prod_{k\ne l}N_k^{\mathrm{enc}} .
```

This matters because the update of `C[l]` must be able to see full-basis
directions outside the current encoded subspace.  If every mode were already
compressed during the update, missing Fock levels would be invisible and the
encoder could remain stuck at the initial identity truncation.

In code this is `build_half_encoded_paper_elph_hamiltonian`.

## 7. Eq. 13 Encoder Update

For fixed encoded wavefunction parameters, the paper obtains the variational
condition for `C[l]`:

```math
(1-\hat P^{[l]})
\langle \phi|\tilde H^{[l]}|\phi\rangle = 0 .
```

Here

```math
\hat P^{[l]}
= \hat B^{[l]\dagger}\hat B^{[l]}
= C^{[l]}C^{[l]T}
```

is the projector onto the current encoded subspace of mode `l`, and
`|\phi\rangle` is the optimized encoded state for the current macroiteration.

The implementation converts this condition into a real residual matrix.  First,
the encoded state is reshaped as

```math
\phi_{a,n_1,\ldots,n_M},
```

where `a` indexes electronic configurations.  For target mode `l`, this state is
lifted only along that mode:

```math
\psi^{[l]}_{a,n_1,\ldots,m_l,\ldots,n_M}
=
\sum_{n_l}
C^{[l]}_{m_l n_l}
\phi_{a,n_1,\ldots,n_l,\ldots,n_M}.
```

Then the half-encoded Hamiltonian response is computed:

```math
\chi^{[l]} = \tilde H^{[l]}\psi^{[l]} .
```

The residual before projection is the contraction

```math
G^{[l]}_{m_l n_l}
=
\sum_{a,\{n_{k\ne l}\}}
\chi^{[l]}_{a,n_1,\ldots,m_l,\ldots,n_M}
\phi^*_{a,n_1,\ldots,n_l,\ldots,n_M}.
```

In this expression the free encoded index `n_l` is the column index of `G[l]`;
the summation runs over the electron index and the encoded indices of all
non-target modes.  This is the tensor form of the implementation's matrix
product

```math
G^{[l]} = \chi^{[l]}_{(m_l),r}\,\phi^*_{(n_l),r},
```

where `r` is the combined electron plus non-target-mode index.

The Eq. 13 residual is

```math
R^{[l]} = G^{[l]} - C^{[l]}C^{[l]T}G^{[l]} .
```

The target equation is

```math
R^{[l]} = 0 .
```

The implementation solves this nonlinear equation using
`scipy.optimize.root(..., method="df-sane")`, which matches the algorithm named
in the paper's experimental appendix.  Because the nonlinear solve can return a
matrix that is slightly off the orthonormal manifold, the code applies QR after
each candidate update:

```math
C^{[l]} \leftarrow \mathrm{qr}(C^{[l]}) .
```

This restores

```math
C^{[l]T}C^{[l]} = I
```

to numerical precision.

The code tries three deterministic initial guesses for each `C[l]` update:

1. the current encoder,
2. the identity-truncation encoder,
3. a small seeded QR-random perturbation of the current encoder.

After solving and QR-orthonormalizing the candidates, it selects the candidate
with the lowest fully encoded ground-state energy.

## 8. Macroiteration

The full variational encoder loop alternates two optimizations:

1. optimize the encoded wavefunction `|\phi>` for the current encoded
   Hamiltonian `H_tilde(C)`;
2. update each local encoder `C[l]` by solving Eq. 13 with `H_tilde[l]`.

The current implementation uses exact diagonalization for step 1 on small
reference systems:

```math
\tilde H(C^{(s)})|\phi^{(s)}\rangle
=
E^{(s)}|\phi^{(s)}\rangle .
```

Then for each mode `l`,

```math
C^{[l](s+1)}
=
\operatorname{DF\text{-}SANE}
\left(R^{[l]}(C^{[l]};\phi^{(s)},\tilde H^{[l]})=0\right).
```

The loop records

```math
\Delta E^{(s)} = |E^{(s)}-E^{(s-1)}|,
```

the maximum encoder displacement

```math
\Delta C^{(s)}
=
\max_l
\left\|C^{[l](s+1)}-C^{[l](s)}\right\|_F ,
```

the maximum orthonormality error

```math
\epsilon_{\mathrm{orth}}^{(s)}
=
\max_l
\left\|C^{[l]T}C^{[l]}-I\right\|_F ,
```

and the maximum Eq. 13 residual norm after the update.

Convergence is declared when both

```math
\Delta E^{(s)} < \epsilon_E
```

and

```math
\Delta C^{(s)} < \epsilon_C .
```

The default tolerances are `epsilon_E = 1e-10` and `epsilon_C = 1e-8`.

## 9. NQS Component

The module also includes `FullProductNQS`, a compact reference neural quantum
state over the full product basis.  It assigns a trainable complex amplitude to
each product-basis state:

```math
\psi_j
=
\sqrt{p_j}\exp(i\theta_j),
```

with

```math
p_j = \frac{\exp(\alpha_j)}{\sum_k\exp(\alpha_k)} .
```

The energy objective is

```math
E(\alpha,\theta)
=
\langle \psi(\alpha,\theta)|H|\psi(\alpha,\theta)\rangle .
```

Since the softmax normalizes `p_j`, the state is normalized by construction:

```math
\sum_j |\psi_j|^2 = 1 .
```

This model is intentionally not a scalable autoregressive production NQS.  It is
a correctness reference for small matrices, artifact export, and future
integration with a larger electron-phonon NQS architecture.

## 10. MKCT Export

The workflow exports the objects expected by the MKCT NQS loader:

```text
<data_name>_ham_sp.pkl
<data_name>_dip_sp_XYZ.pkl
<data_name>_psi0.npy
<data_name>_e_gs_HSC_NOM.npy
```

The exported Hamiltonian can be either the explicit full electron-phonon
Hamiltonian or the variationally encoded Hamiltonian.  The exported ground state
must match that Hamiltonian's dimension.

The default toy dipole used by `run_elph.py` is an electronic position operator:

```math
\hat \mu
=
\left(\sum_i i\,\hat n_i\right)\otimes I_{\mathrm{phonon}} .
```

It is a simple smoke-test observable, not a molecular ab initio dipole.

MKCT loading uses:

```python
MKCT_AS(
    data_name,
    electron_phonon_coupling=True,
    use_nqs=True,
    SAVE=False,
)
```

The `SAVE=False` setting should be used in tests to avoid writing spectra into
the repository result tree.

## 11. Command-Line Usage

Build and export a two-site open-boundary Holstein dataset without the
variational encoder:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python -m snqs_kpm.nqs.run_elph \
  --data-name holstein_plain \
  --path-root /tmp \
  --n-sites 2 \
  --open-boundary \
  --phonon-cutoff 1 \
  --coupling 0.5
```

Build and export the same model with the paper-faithful variational encoder:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python -m snqs_kpm.nqs.run_elph \
  --data-name holstein_variational \
  --path-root /tmp \
  --n-sites 2 \
  --open-boundary \
  --coupling 0.5 \
  --variational-encoder \
  --full-phonon-levels 3 \
  --encoded-phonon-levels 2 \
  --macroiterations 5
```

Important parameters:

- `--full-phonon-levels`: number of Fock levels available inside each `C[l]`.
- `--encoded-phonon-levels`: number of retained encoded local basis states.
- `--macroiterations`: number of alternating `phi` and `C[l]` updates.
- `--open-boundary`: disables the periodic final hopping link.

There is no SVD update option.  The variational encoder path uses the paper's
half-encoded DF-SANE Eq. 13 update.

## 12. Reference Benchmark Behavior

For a two-site open-boundary Holstein model with
`encoded_phonon_levels = 2`, exact-`phi` macroiterations, and
`macroiterations = 8`, the paper-faithful encoder substantially improves over
bare two-level truncation in medium and strong coupling regimes.

```text
full_levels  g      bare_err     variational_err
3            0.2    5.09e-04     3.70e-08
3            0.5    1.59e-02     6.28e-06
3            1.0    1.40e-01     1.14e-04
3            2.0    6.68e-01     3.82e-04
4            0.5    1.71e-02     9.60e-06
4            1.0    1.80e-01     4.04e-04
4            2.0    1.06e+00     2.80e-03
5            0.5    1.72e-02     1.01e-05
5            1.0    1.90e-01     6.18e-04
5            2.0    1.33e+00     7.07e-03
```

One weak-coupling case, `full_levels = 5` and `g = 0.2`, remained at the bare
two-level solution in the current deterministic DF-SANE candidate selection.  The
full-Fock energy improvement available there is about `5e-4`, so this should be
treated as a solver-sensitivity case rather than a failure of the half-encoded
formulation.

## 13. Current Limitations

- The variational encoder currently uses exact diagonalization for `|\phi>` in
  the macroiteration.  This isolates the encoder mathematics, but it is not yet a
  scalable NQS/VQE training loop.
- Encoders are real-valued.  The paper allows complex `C[l]` for time-dependent
  problems; this implementation targets real ground-state Holstein references.
- The built-in dipole is a toy electronic position operator.
- The Holstein helper uses site-local phonon modes and diagonal site-mode
  couplings by default.  More general coupling matrices are supported by the
  lower-level Hamiltonian builder.
- The workflow is intended for small correctness and MKCT integration tests
  before scaling to production electron-phonon NQS architectures.
