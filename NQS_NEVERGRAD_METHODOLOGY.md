# Methodology: Neural Quantum State Training and Nevergrad Recovery Search

## Overview

This workflow uses a neural quantum state (NQS) as a compact variational ansatz
for the molecular electronic ground state. The NQS parameters are trained with
the existing variational Monte Carlo (VMC) implementation in `snqs_kpm.nqs`.
Nevergrad is not used to optimize the wavefunction parameters directly. Instead,
it acts as an outer-loop optimizer over short recovery probes that start from a
saved NQS checkpoint and vary only training-control variables such as learning
rates, Adam reset state, parameter perturbation scale, and probe length.

The practical goal is to recover from training plateaus without replacing the
existing PyTorch Adam/VMC optimization machinery. Each Nevergrad candidate starts
from the same base checkpoint, runs a short independent NQS training probe, is
evaluated with fresh samples, and is scored by the evaluated mean energy.

## Neural Quantum State Architecture

The NQS implementation is based on the complex NADE-style autoregressive
wavefunction in `snqs_kpm/nqs/network/wavefunction.py`, primarily
`NAQSComplex_NADE_orbitals`, backed by
`ComplexAutoregressiveMachine1D_OrbitalNade` in
`snqs_kpm/nqs/network/network/nade.py`.

For a molecular Hilbert-space basis state \(s\), the wavefunction is represented
in polar form,

```text
Psi(s) = exp(log |Psi(s)| + i phi(s)).
```

The model factorizes the wavefunction autoregressively over ordered spin-orbital
or orbital-shell degrees of freedom. In practice, each conditional block predicts
the log-amplitude contribution and phase contribution for the next degree of
freedom conditioned on the previously generated occupations. The total
log-amplitude and total phase are obtained by summing the conditional outputs.

The architecture used by the H2 workflow is configured in the NQS command
arguments:

```text
n_layer       = 1
n_hid         = 64
n_layer_phase = 1
n_hid_phase   = 128
seed          = 111
```

The amplitude network uses `SoftmaxLogProbAmps`, so conditional amplitude
outputs are normalized as log-probability amplitudes. The phase network produces
phase contributions separately unless a combined amplitude/phase block is
requested. The model supports spin and Hilbert-space restrictions through
masking and electron-number constraints. In the normal H2 workflow the ansatz is
restricted to the physically valid electron-number sector, which reduces invalid
samples and keeps VMC estimates focused on the molecular subspace.

Sampling is performed autoregressively: the model generates configurations from
its own probability distribution, then evaluates their complex amplitudes. This
is used both during VMC training and during independent post-probe evaluation.

## VMC Training Procedure

The inner optimization remains the repository's existing NQS/VMC training loop
implemented in `snqs_kpm/nqs/optimizer/energy.py`. The molecular Hamiltonian is
loaded or reconstructed, mapped to a Pauli Hamiltonian, and local energies are
computed for sampled basis states:

```text
E_loc(s) = sum_s' H_s,s' Psi(s') / Psi(s).
```

The training objective is the sampled variational energy estimate. Gradients are
backpropagated through the neural wavefunction and applied with a live
`torch.optim.Adam` optimizer. The NQS optimizer object owns the PyTorch optimizer,
its parameter groups, Adam moment estimates, per-parameter step counters, logs,
and checkpoint state.

The standard training path writes:

```text
data/<dataset>/energy_optimizer_<basis>_<active-space>_NQS.pth
data/<dataset>/energy_optimizer_<basis>_<active-space>_NQS_naqs.pth
data/<dataset>/training_<basis>_<active-space>_NQS.pdf
data/<dataset>/training_<basis>_<active-space>_NQS.png
```

The optimizer checkpoint stores the Adam state, training log, step/epoch counts,
sample history, and a pointer to the wavefunction checkpoint. The wavefunction
checkpoint stores the neural-network parameters and qubit-ordering metadata.

## Motivation for Nevergrad

During the H2_2 debugging runs, the NQS training behavior depended strongly on
the training trajectory. A staged schedule such as a short low-learning-rate
stage followed by a larger learning rate could fail even when the nominal
learning rate was updated correctly. Inspection showed that changing stages
preserved the existing Adam optimizer state unless explicitly reset. Therefore,
poor recovery could arise from either:

1. the current wavefunction parameters being in an unfavorable region, or
2. the preserved Adam first- and second-moment estimates suppressing useful
   updates after a learning-rate change.

Nevergrad was introduced to test recovery strategies systematically without
hard-coding one schedule. It searches over a small set of training-control
variables while leaving the actual wavefunction optimization to the established
PyTorch Adam/VMC code.

The searched variables are:

```text
main learning rate
LUT learning rate
whether to reset Adam
relative parameter perturbation scale
short probe length
```

This makes the outer loop cheap enough to run as a recovery probe and avoids
using reference energies such as FCI or CCSD(T) in the objective. The objective
is the independently evaluated mean energy after the probe, optionally plus a
weighted standard-error penalty.

## Nevergrad Search Implementation

The experimental search logic is implemented in
`py_scripts/nevergrad_nqs_search.py` and is exposed through the normal NQS
workflow via:

```bash
python -u -m snqs_kpm.nqs.run_training --nevergrad ...
```

The normal NQS parser in `snqs_kpm/nqs/_base.py` maps molecule, architecture,
sampling, Hamiltonian, and output options into the Nevergrad search runner. The
standalone script remains usable, but `main_H2.py` now uses the merged normal
workflow by default.

For each candidate, the search performs the following sequence:

1. Create an isolated trial directory.
2. Reconstruct the same NQS architecture and molecular Hamiltonian.
3. Load the same base optimizer/wavefunction checkpoint.
4. Optionally reset the PyTorch Adam optimizer while preserving all model
   parameters.
5. Apply the candidate main and LUT learning rates to Adam parameter groups.
6. Optionally perturb trainable parameters using a reproducible relative
   global-norm perturbation,

   ```text
   delta_theta = noise_scale * ||theta|| / (||xi|| + eps) * xi,
   xi ~ N(0, I).
   ```

7. Run a short VMC probe for the candidate number of epochs.
8. Evaluate the resulting wavefunction using fresh sampling and no parameter
   updates.
9. Save metrics, logs, checkpoints, and candidate metadata.
10. Return the evaluated mean energy as the Nevergrad loss.

A failed trial is recorded and assigned a large finite penalty rather than
terminating the full search. This is important for molecular workflows where a
candidate can fail because of sampling, numerical instability, or checkpoint
compatibility.

The search space is:

```text
lr              ~ Log(1e-4, 3e-2)
lr_lut          ~ Log(1e-4, 3e-2)
reset_optimizer ~ Choice(False, True)
noise_scale     ~ Choice(0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
probe_epochs    ~ Choice(100, 200, 300, 500)
```

The Nevergrad optimizer defaults to `NGOpt`, and its random state is seeded from
the supplied base seed. Each repeat uses a deterministic trial seed derived from
the base seed and trial index.

## Integration in the H2 Workflow

`py_scripts/main_H2.py` now enables Nevergrad NQS recovery by default for
NQS-backed methods. The relevant option is:

```bash
--use-nevergrad-nqs / --no-use-nevergrad-nqs
```

When enabled, the workflow is:

1. Generate or load the molecular dataset.
2. Locate the normal NQS checkpoint in `data/<dataset>/`.
3. If no base checkpoint exists, run the normal NQS training once to create it.
4. Run the Nevergrad recovery search from that base checkpoint.
5. Copy the best Nevergrad checkpoint bundle back into the normal data
   checkpoint location.
6. Mark NQS moment artifacts stale and regenerate them from the selected
   checkpoint.
7. Continue with KPM-NQS, MKCT-NQS, MKCT, or FCI spectral calculations as
   requested.

Before overwriting the normal NQS checkpoint, `main_H2.py` makes a one-time
backup named:

```text
energy_optimizer_<basis>_<active-space>_NQS_before_nevergrad.pth
```

The Nevergrad run directory defaults to:

```text
data/<dataset>/nevergrad_search/
```

It contains:

```text
search_config.json
trials.csv
summary.json
summary.pdf
trials/trial_XXXX/
best/checkpoint.pt
best/checkpoint_naqs.pth
```

The PDF report summarizes all candidates, ranked losses, evaluated energies,
standard errors, local-energy variances, training energies, learning rates,
perturbation scales, and probe lengths.

## Example H2_2 Command

For a short H2_2 test:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python py_scripts/main_H2.py \
  --mol-name H2_2 \
  --basis sto-3g \
  --active-electrons 4 \
  --active-orbitals 4 \
  --methods KPM-NQS \
  --nevergrad-budget 1
```

To disable the Nevergrad recovery step and use the previous direct NQS path:

```bash
--no-use-nevergrad-nqs
```

## Notes and Limitations

Nevergrad does not replace the VMC optimizer and does not train against FCI,
CCSD, or CCSD(T) reference energies. It only selects short recovery probes based
on independently evaluated NQS energy estimates. The quality of the selected
candidate therefore depends on probe length, sampling noise, repeat count, and
the representational capacity of the NQS architecture.

The current implementation executes trials serially, while keeping trial output
directories isolated so future parallel execution can be added without changing
the result layout.
