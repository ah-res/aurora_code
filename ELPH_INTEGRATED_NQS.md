# Electron-Phonon Integrated NQS

This note documents the electron-phonon NQS workflow implemented in
`aurora_mkct.elph`.  The original exact-enumerated reference backend lives in
`aurora_mkct.elph.elph_nqs` and is exposed by `aurora_mkct.nqs.run_elph`.  The
molecular VMC backend lives in `aurora_mkct.elph.elph_vmc`, is exposed through
`py_scripts/main.py --elph-nqs-backend vmc`, and can also be called directly with
`python -m aurora_mkct.nqs.run_elph_vmc`.

This is now a two-backend ELPH-NQS workflow.  The enumerated backend builds
explicit sparse Hamiltonians, optionally compresses the phonon basis with the
variational encoder, trains by evaluating every coupled basis state, and exports
MKCT-compatible artifacts.  The VMC backend maps retained phonon levels to
qubits, builds a coupled electron-phonon `QubitOperator`, trains through the
existing sampled local-energy NQS optimizer stack, and then exports the same
MKCT-compatible artifacts.

When this workflow and the older molecular electron-phonon helper use different
conventions, this workflow's local definitions are authoritative.

The architecture has four separable layers:

1. `ProductElectronPhononBasis` defines the explicit electron-major product
   ordering used by every Hamiltonian, wavefunction, and exported cache.
2. Hamiltonian builders assemble either the full truncated Holstein matrix or a
   variationally encoded matrix in that same ordering.
3. The state backend supplies `psi0`: exact diagonalization, the dense
   full-product NQS reference, an exact-enumerated autoregressive ELPH NQS, or
   the sampled VMC ELPH-NQS backend.
4. `export_elph_nqs_artifacts` writes the Hamiltonian, dipoles, energy, and
   `psi0` with an `_elph_NQS` filename tag so MKCT can load the coupled system.

These layers are intentionally independent.  For example, encoded-mode options
change the Hamiltonian basis, while NQS options change only how `psi0` is
generated for the chosen basis.  The molecular `py_scripts/main.py` CLI uses
`--elph-encoded-modes`; the toy `python -m aurora_mkct.nqs.run_elph` CLI uses
`--variational-encoder`.

## Major Version Change: VMC ELPH-NQS Backend

The major workflow change is that ELPH-NQS is no longer limited to the
small-system exact-enumerated training loop.  A VMC backend now reuses the
existing electronic NQS optimizer machinery:

```text
electron qubits | phonon qubits
       ↓
coupled ELPH QubitOperator
       ↓
PartialSamplingOptimizer sampled local-energy training
       ↓
_elph_NQS_qphonon_vmc_* MKCT caches
```

The VMC backend is selected explicitly:

```bash
--elph-nqs-backend vmc --elph-nqs-qubit-phonons
```

It is a training-backend change, not a spectrum-backend change.  MKCT still
loads exported sparse Hamiltonian, dipole, `psi0`, and energy artifacts.  For
this reason the VMC backend enumerates the final restricted coupled qubit basis
at export time, guarded by `--elph-nqs-vmc-max-export-dim`.

## Major Version Change: VMC ELPH-NQS Backend

The major workflow change is that ELPH-NQS is no longer limited to the
small-system exact-enumerated training loop.  A VMC backend now reuses the
existing electronic NQS optimizer machinery:

```text
electron qubits | phonon qubits
       ↓
coupled ELPH QubitOperator
       ↓
PartialSamplingOptimizer sampled local-energy training
       ↓
_elph_NQS_qphonon_vmc_* MKCT caches
```

The VMC backend is selected explicitly:

```bash
--elph-nqs-backend vmc --elph-nqs-qubit-phonons
```

It is a training-backend change, not a spectrum-backend change.  MKCT still
loads exported sparse Hamiltonian, dipole, `psi0`, and energy artifacts.  For
this reason the VMC backend enumerates the final restricted coupled qubit basis
at export time, guarded by `--elph-nqs-vmc-max-export-dim`.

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

## 2. Electron-Phonon Hamiltonian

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

The molecular MKCT-ELPH builders use the same product-space structure:

```math
\hat H
= \hat H_{\mathrm{el}}\otimes I_{\mathrm{ph}}
+ I_{\mathrm{el}}\otimes
  \sum_{l=1}^{M} \omega_l \hat b_l^\dagger \hat b_l
+ \sum_{i=1}^{L}\sum_{l=1}^{M}
g_{i l}\hat n_i\otimes(\hat b_l^\dagger+\hat b_l).
```

For molecular datasets, `g_il` is the ab initio displacement-coupling
coefficient in Hartree.  The exact MKCT-ELPH path and the MKCT-NQS-ELPH cache
export path both build this Hamiltonian; the difference is only whether the
ground state is solved directly in the sparse product space or loaded from
`_elph_NQS` artifacts.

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

The explicit full-basis builder is `build_elph_hamiltonian`.

### Phonon Cutoffs Versus Encoded Level Counts

The unencoded and encoded command-line options use different conventions:

- `--phonon-cutoffs C` is a maximum Fock occupation.  It keeps occupations
  `0, 1, ..., C`, so the local phonon dimension is `C + 1`.
- `--full-phonon-levels N` and `--elph-full-phonon-levels N` are already level
  counts.  They build each local full phonon operator with dimension `N`.
- `--encoded-phonon-levels R` and `--elph-encoded-phonon-levels R` are also
  level counts.  They retain `R` encoded local basis states per selected mode.

For example, `--phonon-cutoffs 3` gives four unencoded local levels per mode
(`|0>`, `|1>`, `|2>`, `|3>`), while `--elph-encoded-phonon-levels 2` gives two
retained encoded local states per selected mode.  The number of selected modes is
set separately by the Huang-Rhys mode filter; encoded level counts do not select
how many modes are kept.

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

The mixed electron-phonon NQS uses the same occupation-string idea for the
electronic part and appends categorical phonon variables:

```math
(x_1,\ldots,x_L)
\quad\longrightarrow\quad
(x_1,\ldots,x_L,m_1,\ldots,m_M).
```

This is not a binary expansion of the phonon level.  A phonon level `m_l` is a
single categorical variable with `N_l` possible values.  A mode with one retained
encoded state is therefore a radix-one variable, which contributes no physical
choice but preserves a uniform sequence layout.

## 4. Variational Basis-State Encoder

The variational encoder replaces a fixed low-level phonon truncation with a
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

The encoder operator is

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

This is the encoder orthonormality constraint.  The code currently uses real-valued
encoders for ground-state Holstein tests, so this is implemented as

```math
C^{[l]T} C^{[l]} = I .
```

The initialization is identity truncation:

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

In code this is `build_encoded_elph_hamiltonian`.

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

The variational encoder does not update `C[l]` using a Hamiltonian where every
phonon mode is already compressed.  Instead, for a target mode `l`, it defines a half-encoded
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

In code this is `build_half_encoded_elph_hamiltonian`.

## 7. Encoder Residual Update

For fixed encoded wavefunction parameters, the variational encoder obtains the variational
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

The projected encoder residual is

```math
R^{[l]} = G^{[l]} - C^{[l]}C^{[l]T}G^{[l]} .
```

The target condition is

```math
R^{[l]} = 0 .
```

The implementation solves this nonlinear condition using
`scipy.optimize.root(..., method="df-sane")`, which matches the algorithm named
for this workflow.  Because the nonlinear solve can return a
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
2. update each local encoder `C[l]` by solving its stationarity condition with `H_tilde[l]`.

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

and the maximum encoder residual norm after the update.

Convergence is declared when both

```math
\Delta E^{(s)} < \epsilon_E
```

and

```math
\Delta C^{(s)} < \epsilon_C .
```

The default tolerances are `epsilon_E = 1e-10` and `epsilon_C = 1e-8`.

## 9. NQS Components

The module includes two trainable NQS choices for the electron-phonon basis, plus
exact diagonalization when `train_epochs=0` is requested explicitly.

The current state-backend choices are:

| Backend | CLI path | Parameter count | Main use |
| --- | --- | --- | --- |
| Exact diagonalization | `--train-epochs 0` | none | reference `psi0` for small matrices |
| `FullProductNQS` | `--train-epochs > 0` without `--mixed-nqs` | `2D` scalar parameters | dense correctness reference over the flattened basis |
| `MixedRadixAutoregressiveNQS` | `--mixed-nqs --train-epochs > 0` | conditional MLP parameters | structured electron-phonon NQS over occupation and phonon labels |
| Qubit-phonon autoregressive NQS | `--qubit-phonon-nqs --train-epochs > 0` | conditional MLP parameters | first-step qubit-compatible phonon labels |

Trained ELPH-NQS exports also save the variational energy curve in the dataset
directory as `_elph_NQS_training_history.csv`, `_elph_NQS_training_curve.png`,
and `_elph_NQS_training_curve.pdf`.  Exact exports with `train_epochs=0` do not
create training-curve files because no optimizer history exists.

`FullProductNQS` is a compact reference neural quantum state over the flattened
product basis.  It assigns a trainable complex amplitude to each product-basis
state:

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

Here `j` is the flattened product-basis index and `D` is the Hamiltonian
dimension.  Since the softmax normalizes `p_j`, the state is normalized by
construction:

```math
\sum_j |\psi_j|^2 = 1 .
```

This model is intentionally not scalable.  It is a correctness reference for
small matrices and artifact export.  It does not expose electron or phonon
structure to the neural network.

`MixedRadixAutoregressiveNQS` is the combined electron-phonon option.  It
represents each state as a sequence of categorical variables:

```math
y = (x_1,\ldots,x_L,m_1,\ldots,m_M),
```

where each electronic site has radix two and each phonon variable has radix
equal to its retained level count.  The fixed-electron-number constraint is
handled by enumerating only product-basis states with the requested electron
count; the model itself assigns amplitudes to the supplied valid labels.

The model uses a NADE-like ordering over heterogeneous variables.  For a variable
`r`, the input is the concatenated one-hot prefix

```math
\mathrm{prefix}_r(y)
=
\mathrm{onehot}(y_1)\oplus\cdots\oplus\mathrm{onehot}(y_{r-1}).
```

For `r=1`, the prefix is a single constant zero feature.  Each variable owns two
conditional MLPs:

```math
a_r = f_r^{\mathrm{amp}}(\mathrm{prefix}_r),
\qquad
\vartheta_r = f_r^{\mathrm{phase}}(\mathrm{prefix}_r).
```

The amplitude logits become conditional probabilities

```math
p_r(k\mid y_{<r})
=
\frac{\exp(a_{r,k})}{\sum_{q=0}^{R_r-1}\exp(a_{r,q})},
```

where `R_r` is the radix of variable `r`.  The phase network directly returns a
phase value for each category.

The autoregressive factorization is

```math
\psi(y)
=
\prod_{r=1}^{L+M}
\sqrt{p_r(y_r\mid y_{<r})}
\exp\left(i\theta_r(y_r\mid y_{<r})\right).
```

The full state vector used by the current trainer is obtained by evaluating this
model on the enumerated product-basis table and normalizing over that table:

```math
\psi \leftarrow \psi / \sqrt{\sum_y |\psi(y)|^2}.
```

The training objective is the exact enumerated expectation value

```math
E =
\langle \psi | H | \psi \rangle .
```

This keeps the implementation aligned with the existing small-system MKCT export
path while making the neural parameterization structurally closer to the fully
electronic autoregressive NQS workflow.

The present trainer still evaluates all valid product-basis labels, but it uses
sparse Hamiltonian matvecs for the exact energy.  This avoids dense
`D x D` Hamiltonian materialization while preserving the benchmarked full-basis
variational objective.  The architecture is therefore useful for intermediate
enumerable molecular ELPH spaces, while a sampled local-energy implementation is
still needed for genuinely large spaces.

The electron-phonon workflow can be warm-started from an already exported
fully electronic NQS state.  The electronic vector is lifted into the
electron-major product basis with every phonon mode in the vacuum:

```math
\psi_{\mathrm{ep}}^{\mathrm{init}}(x,m)
=
\psi_{\mathrm{e}}(x)\delta_{m,0}.
```

This is a one-way initialization only.  The electronic `_NQS` artifacts and the
electron-phonon `_elph_NQS` artifacts remain separate, and the ordinary
electronic NQS model is not reused as a phonon-aware neural architecture.  For
exact sparse export, the lifted state is passed as the eigensolver initial
vector.  For full-product ELPH NQS training, it initializes the amplitude and
phase parameters.  For mixed-radix ELPH NQS training, it can be used for a short
supervised warm-start before energy optimization.

## 10. Combined Encoder and NQS Modes

The variational basis encoder and the NQS backend can be combined because they
act on different parts of the workflow.

Without the variational encoder, the state labels are

```math
y = (x_1,\ldots,x_L,m_1,\ldots,m_M),
\qquad
m_l \in \{0,\ldots,N_l^{\mathrm{full}}-1\}.
```

With the variational encoder, the Hamiltonian is first projected into an encoded
phonon basis.  The NQS labels then refer to encoded local basis indices:

```math
y_{\mathrm{enc}} = (x_1,\ldots,x_L,n_1,\ldots,n_M),
\qquad
n_l \in \{0,\ldots,N_l^{\mathrm{enc}}-1\}.
```

The mixed-radix NQS does not need to know the coefficients inside `C[l]`.  It
only sees the finite encoded basis after the Hamiltonian has been projected.
This is why `--variational-encoder --mixed-nqs` is a valid combination:

1. run macroiterations to build `H_tilde(C)`;
2. enumerate labels for the encoded product basis;
3. train `MixedRadixAutoregressiveNQS` against `H_tilde(C)`;
4. export `H_tilde(C)`, toy dipole operators in the same encoded basis, and the
   trained `psi0`.

The exported `psi0` is always a vector in the same basis as the exported
Hamiltonian.  MKCT does not distinguish whether it came from exact
diagonalization, the dense reference NQS, or the mixed-radix NQS.

## 11. MKCT Export

Every backend exports the objects expected by the MKCT NQS loader:

```text
<data_name>_elph_NQS_ham_sp.pkl
<data_name>_elph_NQS_dip_sp_XYZ.pkl
<data_name>_elph_NQS_psi0.npy
<data_name>_elph_NQS_e_gs_HSC_NOM.npy
```

The exported Hamiltonian can be the explicit full electron-phonon Hamiltonian,
the variationally encoded Hamiltonian, or the restricted coupled qubit-basis
Hamiltonian generated after VMC training.  The exported ground state must always
match that Hamiltonian's dimension and ordering.

The `_elph` tag is intentional.  It prevents electron-phonon NQS caches from
colliding with fully electronic NQS caches for the same dataset name.

Backends and encodings extend the filename stem:

```text
<data_name>_elph_NQS_qphonon_psi0.npy
<data_name>_elph_NQS_enc_f4_r2_psi0.npy
<data_name>_elph_NQS_qphonon_enc_f4_r2_psi0.npy
<data_name>_elph_NQS_qphonon_vmc_psi0.npy
<data_name>_elph_NQS_qphonon_vmc_enc_f4_r2_psi0.npy
```

The same variant tag is propagated to result CSV/plot filenames so VMC,
enumerated, encoded, and unencoded spectra do not overwrite each other.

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

The explicit MKCT-NQS-ELPH convenience workflow is:

```python
from aurora_mkct import MKCT_NQS_ELPH_AS

energy, intensity, info = MKCT_NQS_ELPH_AS(
    data_name,
    electron_phonon_couplings=couplings,
    phonon_cutoffs=[1],
    export_if_missing=True,
    elph_nqs_train_epochs=3000,
    return_info=True,
)
```

This wrapper first ensures that `_elph_NQS` caches exist when
`export_if_missing=True`, then calls MKCT with `use_nqs=True` and
`electron_phonon_coupling=True`.  Saved spectra use the distinct
`mkct_NQS_elph` tag, so they do not overwrite exact MKCT-ELPH spectra.

For VMC-trained caches, use:

```python
energy, intensity, info = MKCT_NQS_ELPH_AS(
    data_name,
    electron_phonon_couplings=couplings,
    phonon_cutoffs=[1],
    export_if_missing=True,
    elph_nqs_backend="vmc",
    elph_nqs_qubit_phonons=True,
    return_info=True,
)
```

The returned `info` dictionary includes `elph_nqs_backend`,
`elph_nqs_artifact_variant`, export timing, training timing, and the selected
MKCT cutoff metadata.

When `elph_nqs_initial_state` and a positive `elph_nqs_init_epochs` are supplied
with `elph_nqs_backend="vmc"`, the VMC ELPH wavefunction is first fitted to the
electronic NQS state lifted into the phonon vacuum.  Energy training then
continues with sampled local-energy VMC.

The `SAVE=False` setting should be used in tests to avoid writing spectra into
the repository result tree.

### Backend Interface Summary

The molecular wrapper accepts two ELPH-NQS training backends:

```python
MKCT_NQS_ELPH_AS(..., elph_nqs_backend="enumerated")
MKCT_NQS_ELPH_AS(..., elph_nqs_backend="vmc", elph_nqs_qubit_phonons=True)
```

The enumerated backend is implemented by `export_elph_nqs_artifacts` and the
trainers in `aurora_mkct.elph.elph_nqs`.  The VMC backend is implemented by
`export_elph_vmc_nqs_artifacts` in `aurora_mkct.elph.elph_vmc`; it uses
`ElphQubitHilbert`, `ElphQubitWavefunction`, and the existing
`PartialSamplingOptimizer`.

## 12. Command-Line Usage

Build and export a two-site open-boundary Holstein dataset without the
variational encoder:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python -m aurora_mkct.nqs.run_elph \
  --data-name holstein_plain \
  --path-root /tmp \
  --n-sites 2 \
  --open-boundary \
  --phonon-cutoff 1 \
  --coupling 0.5
```

Build and export the same model with the variational encoder:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python -m aurora_mkct.nqs.run_elph \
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

Train the mixed-radix electron-phonon NQS before export:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python -m aurora_mkct.nqs.run_elph \
  --data-name holstein_mixed_nqs \
  --path-root /tmp \
  --n-sites 2 \
  --open-boundary \
  --coupling 0.5 \
  --mixed-nqs \
  --train-epochs 500 \
  --nqs-hidden-size 16
```

Combine the variational encoder and mixed-radix NQS:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python -m aurora_mkct.nqs.run_elph \
  --data-name holstein_encoded_mixed_nqs \
  --path-root /tmp \
  --n-sites 2 \
  --open-boundary \
  --coupling 0.5 \
  --variational-encoder \
  --full-phonon-levels 4 \
  --encoded-phonon-levels 2 \
  --macroiterations 5 \
  --mixed-nqs \
  --train-epochs 500 \
  --nqs-hidden-size 16
```

Important parameters:

- `--phonon-cutoff`: maximum Fock occupation in the unencoded Holstein helper;
  the local dimension is `phonon_cutoff + 1`.
- `--full-phonon-levels`: number of Fock levels available inside each `C[l]`.
- `--encoded-phonon-levels`: number of retained encoded local basis states.
- `--macroiterations`: number of alternating `phi` and `C[l]` updates.
- `--mixed-nqs`: trains the mixed-radix autoregressive electron-phonon NQS for
  the exported state instead of exact diagonalization or the full-product
  reference model.
- `--open-boundary`: disables the periodic final hopping link.

There is no SVD update option.  The variational encoder path uses the
half-encoded DF-SANE encoder-residual update.

The top-level molecular workflow script also exposes MKCT-NQS-ELPH:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/main.py \
  --methods MKCT-NQS-ELPH \
  --mol-name NH3 \
  --basis sto-3g
```

To initialize the coupled workflow from the electronic NQS state:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/main.py \
  --methods MKCT-NQS-ELPH \
  --mol-name NH3 \
  --basis sto-3g \
  --initialize-elph-from-electronic-nqs \
  --retrain-elph-nqs
```

If `_elph_NQS` caches are missing, `py_scripts/main.py` generates them before
running the spectrum.  Use `--retrain-elph-nqs` to rebuild those caches.
For molecular spaces, `--elph-nqs-train-epochs` defaults to `3000`.  Positive
values train the selected ELPH-NQS backend.  The exact-enumerated backend
evaluates the NQS on every coupled basis state but uses sparse Hamiltonian
matvecs; it refuses training above `--elph-nqs-max-enumerated-dim` to avoid
accidental very large full-basis sweeps.  The VMC backend trains with sampled
local energies and is guarded at export time by
`--elph-nqs-vmc-max-export-dim`, because MKCT still needs a final explicit
restricted Hamiltonian and `psi0`.  Use `--elph-nqs-train-epochs 0` only when
you want to export the sparse exact coupled ground state into `_elph_NQS` caches
instead of training.  With `--elph-nqs-mixed`, the enumerated NQS uses one
categorical variable per phonon mode.  With `--elph-nqs-qubit-phonons`, each
phonon level is expanded into binary variables for NQS training while the
exported Hamiltonian and MKCT state remain in the physical product-basis
ordering.  Non-power-of-two phonon level counts have unused bitstrings in the
enumerated qubit-label path; VMC rejects non-power-of-two retained local
dimensions.  The warm-start supervised stage is controlled by
`--elph-nqs-init-epochs`; it defaults to 100 when electronic initialization is
enabled and 0 otherwise.

### Ordered Total Workflow

For publication comparisons that must run the electronic and electron-phonon
spectra in one fixed order, use:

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

The order is:

```text
optional FCI
MKCT
MKCT-NQS
MKCT-NQS-ELPH
MKCT-NQS-ELPH with phonon encoding
```

`FCI` is disabled by default and can be included with `--run-fci`.  The
electronic NQS is trained with the standard VMC path and exported with
`aurora_mkct.nqs.run_moments`.  The ELPH-NQS backend defaults to sampled VMC:

```text
--retrain-nqs
--retrain-elph-nqs
--elph-nqs-backend vmc
--elph-nqs-qubit-phonons
```

Both electronic NQS and ELPH-NQS retraining are enabled by default in
`main_total.py` so publication runs rebuild the neural states unless told
otherwise.  Reuse existing caches with `--no-retrain-nqs` and
`--no-retrain-elph-nqs`.

`main_total.py` loads the exported electronic NQS `psi0.npy` and passes it into
both ELPH-NQS branches as the warm-start state.  The unencoded branch exports a
`qphonon_vmc` cache, and the encoded branch exports a
`qphonon_vmc_enc_f<full>_r<retained>` cache.  Results are written under
`result/<data_name>/<run_label>/` as spectra CSVs, a timing CSV, a summary JSON,
and a combined spectrum plot.

`main_total.py` enables molecule-aware electronic NQS hyperparameters by
default.  It derives `n_samps`, `n_samps_max`, `n_unq_samps_min`, and
`n_unq_samps_max` from the active-sector dimension, and defaults to
`output_freq=1000` and `lr_lut=0.001`.  Override individual values with the
`--nqs-*` options or disable the policy with `--no-molecule-aware-nqs`.

The ELPH VMC sample counts are resolved separately for the unencoded and
encoded branches because phonon encoding changes the final coupled basis size.
Let `D_coupled = D_electronic * D_phonon`.  `main_total.py` leaves unset
ELPH VMC sampling options as automatic, and the VMC export resolves them after
the electronic warm-start pretraining.  The dimension-only fallback and
warm-start probe budget are:

```text
n_unq_probe      = min(D_coupled, 5000, max(4, ceil(sqrt(D_coupled))))
n_samps          = min(50 * n_unq_probe, 20000)
n_samps_max      = min(10 * n_samps, 20 * D_coupled, 200000)
```

After the warm-started wavefunction is sampled once, the final adaptive unique
window is based on the observed unique count `U_probe`:

```text
n_unq_samps_min = min(D_coupled, 5000, max(n_unq_probe, floor(0.75 * U_probe)))
n_unq_samps_max = min(D_coupled, 5000, max(2 * U_probe, 2 * n_unq_samps_min))
```

For example, H2_2 with `D_coupled = 36 * 8 * 8 = 2304` uses a `2400..24000`
total sample budget.  If the warm-start probe produces `66` unique samples,
the final unique window is `49..132`.  A collapsed H2_3 probe with only a few
unique states still keeps the dimension floor `ceil(sqrt(D_coupled)) = 160`.
All unique-sample targets are capped by the physical limit `D_coupled`;
explicit `--elph-vmc-*` overrides are also resolved against that cap.  If an
explicit `--elph-vmc-n-samples-max` is below the automatic initial sample
count, the initial sample count is clamped to that cap and the run is logged as
a capped/debug sampling run.

The VMC backend requires all retained phonon dimensions to be powers of two.
Therefore `--phonon-cutoffs 3` gives four unencoded local levels, and
`--encoded-phonon-levels 2` gives a two-level encoded local space.  If
`--encoded-full-phonon-levels` is omitted, `main_total.py` uses the largest
selected unencoded phonon dimension as the encoded source dimension; if an
encoder file is supplied, every encoder must have at least that many source
levels.  Use `--elph-nqs-backend enumerated` for non-power-of-two retained
phonon dimensions.

The molecular MKCT-NQS-ELPH export can also project phonon operators into an
encoded local basis:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/main.py \
  --methods MKCT-NQS-ELPH \
  --mol-name NH3 \
  --basis sto-3g \
  --elph-encoded-modes \
  --elph-full-phonon-levels 4 \
  --elph-encoded-phonon-levels 2 \
  --retrain-elph-nqs
```

Without an encoder file, this command uses the lowest
`--elph-encoded-phonon-levels` local Fock levels from a full operator built with
`--elph-full-phonon-levels`.  With `--elph-encoder-file`, it instead loads a
precomputed `.npz` containing either an `encoders` array with shape
`(n_modes, full_levels, encoded_levels)` or keys `encoder_0`, `encoder_1`, ...
for the selected Huang-Rhys modes.

For molecular runs, `--phonon-cutoffs` remains a maximum occupation and therefore
uses `cutoff + 1` local levels before any encoding.  In contrast,
`--elph-full-phonon-levels` and `--elph-encoded-phonon-levels` are direct level
counts, with no `+1` conversion.

The molecular script can also optimize the encoders before cache export:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/main.py \
  --methods MKCT-NQS-ELPH \
  --mol-name NH3 \
  --basis sto-3g \
  --elph-encoded-modes \
  --optimize-elph-encoders \
  --elph-full-phonon-levels 4 \
  --elph-encoded-phonon-levels 2 \
  --elph-encoder-macroiterations 3 \
  --retrain-elph-nqs
```

For each selected Huang-Rhys mode, the optimizer alternates between solving the
exact ground state in the currently encoded molecular product space and updating
one local encoder with the half-encoded residual.  After optimization, the
molecular script projects each local `a†a` and `a† + a` matrix as
`C[l]† h[l] C[l]`, assembles the coupled Hamiltonian in the encoded product
basis, exports matching `_elph_NQS` caches, and runs MKCT-NQS-ELPH from those
caches.  Encoded caches include the full/result local levels in the artifact
name, for example
`<data_name>_elph_NQS_enc_f4_r2_ham_sp.pkl`; qubit-phonon NQS labels add a
`qphonon` prefix.  Result CSV/plot filenames use the same variant tag so encoded
and unencoded spectra do not collide.  If `--elph-encoder-file` is also supplied,
those encoders are used as the initial guess.  The optimized encoders are saved
by default as
`molecules/<data_name>/<data_name>_elph_encoders_f4_r2.npz`, with the
macroiteration history beside it as CSV; `--elph-encoder-output` overrides the
`.npz` destination.

#### SVD Encoders Followed by VMC

`main_total.py` also supports an SVD encoder construction before the encoded
VMC stage.  This is selected with `--elph-encoder-strategy svd`:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python -u py_scripts/main_total.py \
  --mol-name H2O \
  --basis sto-3g \
  --active-electrons 8 \
  --active-orbitals 6 \
  --run-label h2o_svd_vmc \
  --elph-nqs-backend vmc \
  --elph-encoder-strategy svd \
  --encoded-phonon-levels 2 \
  --elph-encoder-macroiterations 5
```

Here SVD is not the final NQS training method.  It is a deterministic
precompression step that defines the phonon basis used by the later encoded
VMC calculation.

Before encoding, the selected molecular ELPH Hamiltonian is represented in the
direct-product basis

$$
\lvert x, n_1, \ldots, n_M \rangle
= \lvert x \rangle \otimes \lvert n_1 \rangle
\otimes \cdots \otimes \lvert n_M \rangle .
$$

where `x` is one electronic active-space configuration, `M` is the number of
selected Huang-Rhys modes, and each local phonon coordinate has

$$
n_l = 0, \ldots, N_{\mathrm{full}} - 1 .
$$

For diagonal Holstein-style molecular couplings, the Hamiltonian used here has
the form

$$
H_{\mathrm{ep}}
= H_e \otimes I_{\mathrm{ph}}
+ I_e \otimes \sum_l \omega_l b_l^\dagger b_l
+ \sum_l \sum_p g_{p l} n_p \otimes
  \left(b_l^\dagger + b_l\right) .
$$

with `p` running over spin-orbitals and `l` over selected phonon modes.  A local
encoder for mode `l` is a tall matrix

$$
C_l \in \mathbb{R}^{N_{\mathrm{full}} \times N_{\mathrm{enc}}},
\qquad
C_l^T C_l = I_{N_{\mathrm{enc}}}.
$$

which defines encoded phonon basis states

$$
\lvert \alpha_l \rangle_{\mathrm{enc}}
= \sum_{n_l=0}^{N_{\mathrm{full}}-1}
  C_l[n_l,\alpha_l] \lvert n_l \rangle .
$$

Therefore an encoded local phonon operator is projected as

$$
O_l^{\mathrm{enc}} = C_l^T O_l C_l .
$$

and the final encoded product space has dimension

$$
D_{\mathrm{enc}} = D_e \prod_l N_{\mathrm{enc},l}
$$

instead of

$$
D_{\mathrm{full}} = D_e \prod_l N_{\mathrm{full},l}.
$$

The SVD construction alternates over modes.  When optimizing mode `l`, all other
modes are projected by their current encoders, while mode `l` remains in the full
local Fock basis:

$$
H^{\mathrm{half}(l)}
= P_{\neq l}^{\dagger} H_{\mathrm{ep}} P_{\neq l},
\qquad
P_{\neq l}
= I_e \otimes I_l \otimes \bigotimes_{j \neq l} C_j .
$$

The exact lowest state of this half-encoded Hamiltonian is

$$
\lvert \Psi^{\mathrm{half}(l)} \rangle
= \sum_{x,n_l,\{\alpha_{j \neq l}\}}
  A^{(l)}_{n_l,\,(x,\{\alpha_{j \neq l}\})}
  \lvert x \rangle \lvert n_l \rangle
  \prod_{j \neq l} \lvert \alpha_j \rangle_{\mathrm{enc}} .
$$

The coefficient tensor is reshaped into the matrix

$$
A^{(l)} \in
\mathbb{C}^{N_{\mathrm{full}}
\times \left(D_e \prod_{j \neq l} N_{\mathrm{enc},j}\right)} .
$$

The local reduced density matrix for mode `l` is then

$$
\rho_l = A^{(l)} A^{(l)\dagger}.
$$

Equivalently, if

$$
A^{(l)} = U_l S_l V_l^\dagger,
$$

then the eigenvectors of `rho_l` are the left singular vectors `U_l`.  The SVD
encoder keeps the leading `N_enc` columns:

$$
C_l = U_l[:, 0:N_{\mathrm{enc}}].
$$

The retained local weight recorded in the CSV is

$$
w_l =
\frac{\sum_{a=0}^{N_{\mathrm{enc}}-1} s_{l,a}^2}
     {\sum_a s_{l,a}^2},
$$

and the reported discarded weight is

$$
\epsilon_l = 1 - w_l.
$$

Across modes, `svd_retained_weight_min = min_l w_l` and
`svd_discarded_weight_max = max_l epsilon_l`.  These are direct diagnostics of
whether the selected encoded local dimension is large enough.

After the SVD sweep converges, `main_total.py` uses the resulting `C_l` matrices
to assemble the fully encoded ELPH Hamiltonian, exports the encoded
`*_elph_NQS_*` artifacts, and then runs the usual encoded MKCT-NQS-ELPH VMC
optimization.  The VMC wavefunction is trained over encoded variables

$$
\psi_{\theta}(x,\alpha_1,\ldots,\alpha_M),
$$

not over the original full phonon occupations.  The SVD step therefore reduces
the Hilbert space that VMC must sample, but it does not replace VMC and it does
not directly provide the NQS parameters.

For H2O/STO-3G with active space `8e/6o`, Huang-Rhys filtering selected two
modes.  With four full local levels and two encoded levels per selected mode,
the encoder-only comparison was:

| Encoder strategy | Macroiterations | Converged | Encoded exact energy / Eh | Gap to full truncated ELPH / Eh | Main diagnostic |
| --- | ---: | ---: | ---: | ---: | --- |
| SVD | 3/5 | yes | `-75.274867500551` | `4.75e-11` | discarded weight `2.35e-11` |
| DFSANE variational | 5/5 | no | `-75.167969616306` | `1.07e-1` | residual `8.61e-2` |
| DFSANE variational | 23/50 | yes | `-75.194425823794` | `8.04e-2` | residual `6.35e-2` |

This comparison only measures the encoder construction against the exact
Hamiltonian in the same truncated ELPH space.  The subsequent encoded VMC still
has its own sampling and optimization error.  In the H2O full `main_total.py`
run above, the SVD encoder construction took about one second on CPU, reduced
the coupled dimension from `3600` to `900`, and then the encoded VMC stage ran
normally.

The default strategy remains `--elph-encoder-strategy variational`; use
`--no-optimize-elph-encoders` or `--elph-encoder-strategy identity` for plain
lowest-Fock-level truncation.  Current SVD encoder artifacts are saved in the
run result directory with a strategy tag, for example
`<data_name>_optimized_elph_encoders_svd_f4_r2.npz`, plus matching `.csv` and
`.png` files.

### VMC ELPH-NQS Backend

The major molecular backend addition is sampled VMC training for ELPH-NQS:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/main.py \
  --methods MKCT-NQS-ELPH \
  --mol-name NH3 \
  --basis sto-3g \
  --elph-nqs-backend vmc \
  --elph-nqs-qubit-phonons \
  --retrain-elph-nqs
```

When `--elph-nqs-backend vmc` is selected, `py_scripts/main.py` enables
qubit-phonon labels if they were not already requested.  The VMC backend appends
phonon qubits after the electronic qubits, builds a coupled electron-phonon
`QubitOperator`, and trains through the existing `PartialSamplingOptimizer`
local-energy machinery.  This is the first ELPH-NQS path that uses the original
sampled VMC stack rather than exact full-basis energy evaluation.

Important VMC controls:

- `--elph-nqs-vmc-samples`: initial sample count per epoch.
- `--elph-nqs-vmc-samples-max`: maximum adaptive sample count.
- `--elph-nqs-vmc-unique-min`: increase sample count below this many unique
  sampled states.
- `--elph-nqs-vmc-unique-max`: decrease sample count above this many unique
  sampled states.
- `--elph-nqs-vmc-output-freq`: optimizer progress-print interval.
- `--elph-nqs-vmc-max-export-dim`: maximum final restricted ELPH qubit basis
  dimension allowed for MKCT artifact export.

The VMC backend has stricter phonon-basis requirements than the enumerated
backend.  Each retained local phonon dimension must be a power of two so it maps
cleanly to binary qubits.  For example, `--phonon-cutoffs 1` gives two local
levels and one phonon qubit per mode.  Encoded runs with
`--elph-encoded-phonon-levels 2` are also valid.  Retained level counts such as
3 are rejected for VMC; use the enumerated backend for those cases.

The VMC backend still exports full MKCT-compatible artifacts after training:

```text
<data_name>_elph_NQS_qphonon_vmc_ham_sp.pkl
<data_name>_elph_NQS_qphonon_vmc_dip_sp_XYZ.pkl
<data_name>_elph_NQS_qphonon_vmc_psi0.npy
<data_name>_elph_NQS_qphonon_vmc_e_gs_HSC_NOM.npy
```

With encoded modes the tag becomes, for example,
`qphonon_vmc_enc_f4_r2`.  The export step must enumerate the final restricted
coupled qubit basis because MKCT consumes sparse matrices and a full `psi0`
vector.  This export enumeration is separate from the VMC training protocol and
is protected by `--elph-nqs-vmc-max-export-dim`.

The same VMC export can be run directly when spectra are not needed immediately:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python -m aurora_mkct.nqs.run_elph_vmc \
  <data_name> \
  --path-root ./molecules \
  --phonon-cutoffs 1 \
  --train-epochs 3000 \
  --samples 10000
```

## 13. Reference Benchmark Behavior

For a two-site open-boundary Holstein model with
`encoded_phonon_levels = 2`, exact-`phi` macroiterations, and
`macroiterations = 8`, the variational encoder substantially improves over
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

The NQS backends can be benchmarked with:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python benchmarks/benchmark_elph_nqs.py \
  --system holstein \
  --couplings 0.2,0.5,1.0 \
  --hidden-sizes 8,16 \
  --epochs 300 \
  --reference-phonon-cutoff 3 \
  --plot-dir /tmp/elph_nqs_training_curves
```

The same NQS machinery can also be benchmarked on a spin-boson model:

```math
\hat H_{\mathrm{SB}}
=
\frac{\epsilon}{2}\sigma_z
- \frac{\Delta}{2}\sigma_x
+ \sum_l \omega \hat b_l^\dagger \hat b_l
+ \sum_l g\omega\,\sigma_z(\hat b_l^\dagger+\hat b_l).
```

Run:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python benchmarks/benchmark_elph_nqs.py \
  --system spin_boson \
  --n-modes 1 \
  --bias 0.0 \
  --tunneling 1.0 \
  --couplings 0.2,0.5,1.0 \
  --phonon-cutoff 3 \
  --reference-phonon-cutoff 6 \
  --hidden-sizes 8,16 \
  --epochs 300 \
  --plot-dir /tmp/spin_boson_nqs_training_curves
```

For spin-boson runs, `--phonon-cutoff` and `--reference-phonon-cutoff` still
mean the maximum occupation retained per boson mode.  `--include-encoded` is
currently restricted to the Holstein path because the variational encoder helper
is implemented for the Holstein product basis.

To include the combined variational-encoder plus mixed-radix NQS path:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python benchmarks/benchmark_elph_nqs.py \
  --couplings 0.2,0.5,1.0 \
  --hidden-sizes 8,16 \
  --epochs 300 \
  --include-encoded \
  --full-phonon-levels 4 \
  --encoded-phonon-levels 2 \
  --macroiterations 3
```

The script reports energy error against the higher-cutoff exact reference,
energy error against exact diagonalization in the same basis, same-basis
wavefunction overlap, parameter count, and wall time.  For NQS rows, `seconds`
is total NQS time, `train_seconds` is optimizer time, and `eval_seconds` is a
post-training forward pass plus energy evaluation with fixed parameters.  Use
`--plot-dir /tmp/elph_nqs_training_curves` to save energy-against-step PNG files.
The summary table is saved by default to
`benchmarks/elph_nqs_benchmark_summary.csv`; use `--output /tmp/file.csv` to
choose another path, or `--no-output` for terminal-only runs.

## 14. Current Limitations

- The variational encoder currently uses exact diagonalization for `|\phi>` in
  the macroiteration.  This isolates the encoder mathematics, but it is not yet a
  scalable NQS/VQE training loop.
- The enumerated mixed-radix and qubit-phonon NQS trainers still enumerate all
  valid basis states.  They use sparse Hamiltonian matvecs, but they are
  reference backends rather than sampled large-system training backends.
- The VMC backend trains with sampled local energies, but MKCT artifact export
  still enumerates the final restricted coupled qubit basis.  This is required
  because the current MKCT path consumes sparse matrices and a full `psi0`
  vector.
- VMC phonon dimensions must be powers of two.  Non-power-of-two retained
  phonon levels remain supported by the enumerated backend.
- Direct electronic NQS checkpoint parameter migration is not implemented.
  Electronic compatibility is currently via exported electronic `psi0.npy`
  warm-starts and the new shared VMC optimizer stack.
- Encoders are real-valued.  Complex `C[l]` support is reserved for time-dependent
  problems; this implementation targets real ground-state Holstein references.
- The built-in dipole is a toy electronic position operator.
- The Holstein helper uses site-local phonon modes and diagonal site-mode
  couplings by default.  More general coupling matrices are supported by the
  lower-level Hamiltonian builder.
- The VMC molecular backend is a major architecture step, but large production
  runs still need benchmark-driven choices of sample count, cutoff dimension,
  encoded phonon levels, and optimizer settings.
