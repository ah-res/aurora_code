# Methodology: Neural Quantum State Training and Nevergrad Recovery Search

## 1. Computational Objective

The electronic-structure problem is represented in a finite occupation-number
Hilbert space after active-space selection and Jordan-Wigner mapping. The
Hamiltonian is a Pauli operator,

```text
H = sum_k c_k P_k,
```

where each `P_k` is a Pauli string acting on the qubit/spin-orbital occupation
basis. The objective of NQS training is to minimize the variational energy

```text
E(theta) = <Psi_theta|H|Psi_theta> / <Psi_theta|Psi_theta>
```

over neural-network parameters `theta`. The implementation uses stochastic
variational Monte Carlo (VMC): configurations are sampled from the model
distribution and the local energy is evaluated on those samples.

The Nevergrad component does not modify this physical objective. It optimizes a
small set of training-control variables for short recovery probes from a saved
NQS checkpoint. The inner wavefunction parameters are still optimized only by
the repository's existing PyTorch Adam/VMC code.

## 2. NQS Ansatz and Architecture

### 2.1 Complex Autoregressive Wavefunction

The NQS ansatz is implemented by `NAQSComplex_NADE_orbitals` in
`aurora_mkct/nqs/network/wavefunction.py`. The underlying neural model is
`ComplexAutoregressiveMachine1D_OrbitalNade` in
`aurora_mkct/nqs/network/network/nade.py`.

For a basis configuration `s`, the wavefunction is represented in polar form:

```text
Psi_theta(s) = exp(A_theta(s) + i Phi_theta(s)),
```

where:

```text
A_theta(s)   = log |Psi_theta(s)|
Phi_theta(s) = phase of Psi_theta(s)
```

The model is autoregressive. After a qubit/orbital-shell ordering is chosen, the
configuration probability amplitude is factorized into conditional components:

```text
A_theta(s)   = sum_j a_theta,j(s_j | s_<j)
Phi_theta(s) = sum_j phi_theta,j(s_j | s_<j)
```

The code path is:

```text
state s
  -> _state2model(s)
  -> ComplexAutoregressiveMachine1D_OrbitalNade
  -> conditional outputs [log-amplitude contribution, phase contribution]
  -> _model2state(...)
  -> log_psi(s)
  -> psi(s)
```

`SoftmaxLogProbAmps` is used for the amplitude output, so each conditional
amplitude block produces normalized log-probability amplitudes. Phase outputs
are produced by separate phase blocks unless a combined amplitude/phase block is
requested.

### 2.2 Orbital Blocks, LUT Blocks, and Parameter Groups

The architecture supports two parameter categories:

1. neural conditional blocks, implemented as small MLPs over previous
   occupations;
2. optional lookup-table (LUT) blocks for the first `n_lut` conditionals.

The wavefunction exposes grouped parameters through
`NAQSComplex_NADE_orbitals.parameters(group_idx)`:

```text
group_idx = 0: non-LUT neural-network parameters
group_idx = 1: LUT parameters
```

The optimizer is constructed with two Adam parameter groups:

```text
optimizer_args = [
  {"lr": lr,     "betas": (0.9, 0.99), "eps": 1e-15, ...},
  {"lr": lr_lut}
]
```

This separation is important because Nevergrad searches over both `lr` and
`lr_lut`. If no LUT parameters exist, the second parameter group may contain no
effective trainable parameters, but the learning-rate handling remains uniform.

### 2.3 Hilbert-Space Restrictions

The molecular Hilbert space is restricted using electron-number constraints:

```text
N_alpha = number of alpha electrons
N_beta  = number of beta electrons
```

The normal H2 workflow uses signed occupation encoding and partial masking by
default. This restricts generated samples toward the physically valid
electron-number sector while preserving the autoregressive sampling structure.

The qubit order can be default, reversed, random, or explicitly supplied. In the
H2 workflow used here, the command path uses the standard reverse ordering
unless overridden.

### 2.4 Architecture Used in H2 Runs

The default H2 NQS architecture in `py_scripts/main_H2.py` is:

```text
n_layer       = 1
n_hid         = 64
n_layer_phase = 1
n_hid_phase   = 128
seed          = 111
lr            = 0.001
n_train       = 3000
```

The same architecture arguments are passed to the Nevergrad recovery search so
each candidate reconstructs the identical model before loading the saved
checkpoint.

## 3. VMC Training Algorithm

### 3.1 Local Energy

For each sampled configuration `s`, the local energy is:

```text
E_loc(s) = (H Psi)(s) / Psi(s)
         = sum_s' H_s,s' Psi(s') / Psi(s).
```

In the implementation, `PartialSamplingOptimizer.calculate_local_energy(...)`
updates or queries the cached sparse Pauli Hamiltonian for the sampled state
indices and evaluates the ratio using the current wavefunction amplitudes.

### 3.2 Stochastic Energy Estimator

The sampled energy estimate is:

```text
E_hat = sum_s w_s Re[E_loc(s)]
```

where `w_s` is either derived from sample counts or from `|Psi(s)|^2`,
depending on `reweight_samples_by_psi`. In the current H2 workflow, samples are
weighted by their frequency.

The local-energy variance stored in logs and metrics is:

```text
Var(E_loc) = sum_s w_s (Re[E_loc(s)] - E_hat)^2.
```

### 3.3 Variational Gradient Used by the Code

The VMC gradient is evaluated through the log-derivative form. In
`OptimizerBase._SGD_step(...)`, the code computes:

```text
e_loc_corr = E_loc(s) - sum_s w_s E_loc(s)

exp_op = 2 * Re[ sum_s w_s log(Psi_theta(s)) * e_loc_corr(s) ]
```

Then:

```text
exp_op.backward()
optimizer.step()
```

This gives the standard variational gradient estimator proportional to:

```text
dE/dtheta ~ 2 Re[ <(E_loc - E) d log Psi_theta / dtheta> ].
```

The local energy itself is detached from the gradient path; gradients flow
through `log_psi`. This preserves the usual VMC estimator while avoiding
backpropagation through sparse Hamiltonian construction.

### 3.4 Optimizer State

The optimizer is a live `torch.optim.Adam` instance owned by the NQS optimizer
object. Its checkpoint contains:

```text
optimizer:state_dict
log
n_steps
n_epochs
run_time
sampled_idxs
wavefunction:fname
hamiltonian_fname
```

The wavefunction sidecar checkpoint contains:

```text
model:state_dict
wavefunction:permute_qubits
wavefunction:qubit2model_permutation
wavefunction:model2qubit_permutation
```

Calling `reset_optimizer()` constructs a fresh Adam optimizer attached to the
existing model parameter tensors. It does not reload or reinitialize the
wavefunction parameters. Consequently:

```text
model parameters: preserved
Adam exp_avg:     cleared
Adam exp_avg_sq:  cleared
Adam step counts: cleared
```

This distinction is central to the Nevergrad search, because `reset_optimizer`
is treated as a recoverable training-control variable.

## 4. Why an Outer-Loop Optimizer Was Needed

The motivating failure mode was a plateau or poor recovery after staged NQS
training. In particular, training behavior for H2_2 could differ between:

```text
single stage:      3000 epochs at lr = 0.01
staged schedule:     50 epochs at lr = 0.001
                 + 3000 epochs at lr = 0.01
```

Inspection of the staged implementation showed that learning rates were updated
in the PyTorch Adam parameter groups, but Adam state was preserved unless
explicitly reset. Therefore a failed recovery after a stage change could be due
to several coupled causes:

```text
1. unfavorable wavefunction parameter trajectory;
2. stale Adam first-moment estimates;
3. stale Adam second-moment estimates;
4. Adam step-count bias correction after a long previous phase;
5. too small or too large a new learning rate;
6. insufficient perturbation to escape a local plateau;
7. sampling noise obscuring the true recovery direction.
```

Manually testing all combinations is inefficient. Nevergrad provides a simple
derivative-free outer loop over these training-control choices while keeping the
scientific inner loop unchanged.

## 5. Nevergrad Outer-Loop Search

### 5.1 Search Variables

Each Nevergrad candidate is a short recovery policy:

```text
candidate = {
  lr:              main Adam learning rate,
  lr_lut:          LUT Adam learning rate,
  reset_optimizer: whether to discard Adam state,
  noise_scale:     relative model-parameter perturbation,
  probe_epochs:    number of VMC epochs in the probe
}
```

The default search space is:

```text
lr              ~ Log(1e-4, 3e-2)
lr_lut          ~ Log(1e-4, 3e-2)
reset_optimizer ~ Choice(False, True)
noise_scale     ~ Choice(0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
probe_epochs    ~ Choice(100, 200, 300, 500)
```

Nevergrad defaults to `NGOpt`. The instrumentation random state is seeded from
`base_seed`, making candidate generation reproducible for a fixed budget and
execution order.

### 5.2 Parameter Perturbation

If `noise_scale > 0`, only trainable model parameters are perturbed. Buffers and
non-trainable tensors are not modified. The perturbation is relative global-norm
noise:

```text
xi ~ N(0, I)

delta_theta =
    noise_scale * ||theta||_2 / (||xi||_2 + epsilon) * xi

theta <- theta + delta_theta
```

The actual measured ratio is recorded:

```text
||delta_theta||_2 / (||theta||_2 + epsilon)
```

This makes the perturbation scale comparable across checkpoints and molecules.

### 5.3 Candidate Execution

Each candidate repeat starts independently from the same base checkpoint.
Trials never continue from the preceding candidate.

```mermaid
flowchart TD
    A[Base optimizer checkpoint] --> B[Create isolated trial/repeat directory]
    B --> C[Reconstruct molecule, Hilbert space, NQS architecture]
    C --> D[Load optimizer checkpoint and wavefunction sidecar]
    D --> E{reset_optimizer?}
    E -- yes --> F[Create fresh Adam on existing parameter tensors]
    E -- no --> G[Keep loaded Adam state]
    F --> H[Apply candidate lr and lr_lut]
    G --> H
    H --> I{noise_scale > 0?}
    I -- yes --> J[Apply relative global-norm parameter perturbation]
    I -- no --> K[No parameter perturbation]
    J --> L[Run short VMC probe]
    K --> L
    L --> M[Fresh no-update evaluation]
    M --> N[Save metrics, logs, checkpoint]
    N --> O[Return loss to Nevergrad]
```

The implementation records optimizer-state summaries before and after the probe:

```text
optimizer_state_after_load
optimizer_state_before_probe
optimizer_state_after_probe
```

These include learning rates, number of Adam state entries, and per-parameter
Adam step counts. This allows direct verification of whether optimizer state was
preserved or reset for a candidate.

### 5.4 Evaluation and Loss

The candidate is not scored using the last noisy training energy. After the VMC
probe, `evaluate_optimizer(...)` performs fresh sampling with no optimizer step.
It reports:

```text
evaluated_mean_energy
evaluated_energy_standard_error
local_energy_variance
evaluation_unique_samples_mean
minimum_training_energy
final_training_energy
```

The default Nevergrad loss is:

```text
loss = evaluated_mean_energy
```

Optionally:

```text
loss = evaluated_mean_energy
     + uncertainty_weight * evaluated_energy_standard_error
```

Reference energies such as FCI, CCSD, and CCSD(T) are deliberately excluded
from the Nevergrad objective. They may be reported elsewhere for analysis, but
they do not guide the search.

### 5.5 Failure Handling

A failed candidate is caught, written to trial metadata, and assigned:

```text
FAILED_TRIAL_LOSS = 1e6
```

This is necessary because short molecular probes can fail for reasons unrelated
to global search logic, including sparse-Hamiltonian edge cases, checkpoint
incompatibilities, or pathological candidate values. A single failed candidate
must not terminate the full search.

## 6. Workflow Integration

### 6.1 Normal NQS Entrypoint

The Nevergrad search is exposed through the normal training entrypoint:

```bash
python -u -m aurora_mkct.nqs.run_training --nevergrad ...
```

The parser in `aurora_mkct/nqs/_base.py` maps the normal NQS arguments into the
Nevergrad runner. This means molecule path, Hamiltonian path, architecture,
sampling settings, masking settings, and output directory are supplied through
the same user-facing workflow as standard NQS training.

```mermaid
flowchart LR
    A[run_training parser] --> B{--nevergrad?}
    B -- no --> C[standard NQS training in _run]
    B -- yes --> D[_build_nevergrad_args]
    D --> E[py_scripts.nevergrad_nqs_search.run_search]
    E --> F[trials, best checkpoint, summary.pdf]
```

### 6.2 H2 Workflow Integration

`py_scripts/main_H2.py` enables Nevergrad by default for NQS-backed methods:

```text
--use-nevergrad-nqs     default
--no-use-nevergrad-nqs  restore previous direct NQS behavior
```

The H2 workflow can run Nevergrad either from a base checkpoint or from a
deterministic random initialization. The current default is from-scratch
Nevergrad: every candidate starts from the same initial NQS parameters generated
with seed `111`, and only one initial candidate is injected manually. The
remaining budget is chosen by Nevergrad.

```mermaid
flowchart TD
    A[generate_mol_data / load dataset] --> B{NQS-backed method selected?}
    B -- no --> Z[Run selected non-NQS spectra]
    B -- yes --> C{--use-nevergrad-nqs?}
    C -- no --> D[Use or create normal NQS checkpoint]
    C -- yes --> E{--nevergrad-from-scratch?}
    E -- yes --> F[Run candidates from deterministic random init]
    E -- no --> G[Use or create base checkpoint]
    F --> H[run_training --nevergrad]
    G --> H
    H --> I[Copy best checkpoint bundle to data/<dataset>/]
    I --> K[Mark NQS moment artifacts stale]
    D --> L[run_moments -c]
    K --> L
    L --> M[Run KPM-NQS / MKCT-NQS spectra]
```

Before the Nevergrad-selected checkpoint overwrites the normal checkpoint, the
workflow creates a one-time backup:

```text
energy_optimizer_<basis>_<active-space>_NQS_before_nevergrad.pth
```

The checkpoint copy preserves the wavefunction sidecar semantics by rewriting
`wavefunction:fname` to point to the copied sidecar file.

### 6.3 Molecule-Aware Sampling Defaults

The original non-Nevergrad NQS parser used very large fixed sampling defaults,
including `n_unq_samps_min = 50000`. That is not meaningful for small active
spaces: H2_3 in STO-3G has only 400 states in the restricted
`N_alpha = N_beta = 3` sector. For Nevergrad probes, `main_H2.py` therefore
derives sampling limits from the active-sector dimension recorded in
`<dataset>_active_space.json`.

Let:

```text
D = sector_dimension
```

The default Nevergrad probe sampling is:

```text
n_unq_samps_max = min(D, 5000)
n_unq_samps_min = max(10, min(D // 2, n_unq_samps_max))
n_samps          = max(1000, 50 * D)
n_samps_max      = max(10 * n_samps, 500 * D)
```

These are search-probe defaults, not a replacement for every production NQS
training run. The intent is to keep the sampled support commensurate with the
available molecular sector while avoiding the pathological inflation that occurs
when the requested number of unique samples exceeds the sector size.

Examples:

```text
H2_2, D = 36:
  n_samps            = 1800
  n_samps_max        = 18000
  n_unq_samps_min    = 18
  n_unq_samps_max    = 36

H2_3, D = 400:
  n_samps            = 20000
  n_samps_max        = 200000
  n_unq_samps_min    = 200
  n_unq_samps_max    = 400
```

All four values remain explicit command-line controls:

```text
--nevergrad-n-samps
--nevergrad-n-samps-max
--nevergrad-n-unq-samps-min
--nevergrad-n-unq-samps-max
```

When any of these options is supplied, the supplied value overrides only that
field; the other fields continue to use the sector-size rule.

### 6.4 Output Layout

The default H2 Nevergrad output directory is:

```text
data/<dataset>/nevergrad_search/
```

The layout is:

```text
nevergrad_search/
  search_config.json
  trials.csv
  summary.json
  summary.pdf
  trials/
    trial_0000/
      candidate.json
      metrics.json
      training.log
      repeat_00/
        metrics.json
        checkpoint.pt
        checkpoint_naqs.pth
  best/
    candidate.json
    metrics.json
    checkpoint.pt
    checkpoint_naqs.pth
```

`summary.pdf` is regenerated after each trial and once again after final
best-candidate selection. It contains a run overview, ranked candidate table,
loss/energy plots, training-energy plots, learning-rate plots, variance plots,
and candidate-control plots.

## 7. Example H2_2 Command

Short H2_2 Nevergrad-enabled KPM-NQS test:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/main_H2.py \
  --mol-name H2_2 \
  --basis sto-3g \
  --active-electrons 4 \
  --active-orbitals 4 \
  --methods KPM-NQS \
  --nevergrad-budget 1
```

Equivalent direct normal-entrypoint Nevergrad probe:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python -u -m aurora_mkct.nqs.run_training \
  --nevergrad \
  --nevergrad_base_checkpoint data/H2_2_sto3g_4_4_pyscf/energy_optimizer_sto3g_4_4_NQS.pth \
  -m molecules/H2_2_sto3g_4_4_pyscf \
  -o nevergrad_search_H2_2_test \
  --nevergrad_budget 1 \
  --nevergrad_base_seed 111 \
  -n_samps 100 \
  -n_samps_max 1000 \
  -n_unq_samps_min 10 \
  -n_unq_samps_max 100 \
  --nevergrad_eval_batches 1 \
  -output_freq 100 \
  -n_layer 1 \
  -n_hid 64 \
  -n_layer_phase 1 \
  -n_hid_phase 128
```

Disable Nevergrad in `main_H2.py`:

```bash
--no-use-nevergrad-nqs
```

## 8. Limitations and Interpretation

Nevergrad optimizes short-horizon recovery behavior, not the molecular energy
directly in the full long-training limit. A candidate with the best short-probe
evaluated energy is a practical continuation candidate, not a proof of global
optimality.

The current implementation is serial. Trial directories are isolated so future
parallel execution can be added, but parallel execution would need explicit
resource management for CPU threads, CUDA devices, and checkpoint I/O.

Finally, Nevergrad uses stochastic sampled-energy estimates. Increasing
`--nevergrad_repeats_per_candidate`, `--nevergrad_eval_batches`, and sample
counts reduces noise at higher computational cost.
