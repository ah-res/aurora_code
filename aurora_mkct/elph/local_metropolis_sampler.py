"""GPU-oriented local Metropolis sampler for ELPH VMC wavefunctions."""

from __future__ import annotations

import math

import numpy as np
import torch

from aurora_mkct.nqs.utils.hilbert import Encoding


class LocalMetropolisElphSampler:
    """Batched local Metropolis sampler that keeps proposals on the Torch device."""

    def __init__(
        self,
        hilbert,
        phonon_widths,
        n_walkers=4096,
        burn_in=100,
        thin=1,
        seed=0,
        electronic_move_probability=0.4,
        phonon_move_probability=0.4,
    ):
        self.hilbert = hilbert
        self.phonon_widths = tuple(int(width) for width in phonon_widths)
        self.n_walkers = max(1, int(n_walkers))
        self.burn_in = max(0, int(burn_in))
        self.thin = max(1, int(thin))
        self.seed = int(seed)
        electronic_probability = float(electronic_move_probability)
        phonon_probability = float(phonon_move_probability)
        if electronic_probability < 0.0 or phonon_probability < 0.0:
            raise ValueError("local Metropolis move probabilities must be non-negative.")
        if electronic_probability + phonon_probability > 1.0:
            raise ValueError(
                "local Metropolis electronic and phonon move probabilities must sum "
                "to at most 1; the remainder is used for coupled moves."
            )
        self.electronic_move_probability = electronic_probability
        self.phonon_move_probability = phonon_probability
        self.current_full = None
        self.torch_generators = {}

    def _torch_generator(self, device):
        device = torch.device(device)
        key = str(device)
        if key not in self.torch_generators:
            try:
                generator = torch.Generator(device=device)
            except RuntimeError:
                generator = torch.Generator()
            generator.manual_seed(self.seed)
            self.torch_generators[key] = generator
        return self.torch_generators[key]

    def _ensure_device_tensors(self, device):
        if getattr(self, "_tensor_device", None) == str(device):
            return
        self._tensor_device = str(device)
        self.initial_full_indices = torch.as_tensor(
            np.asarray(self.hilbert.restricted2full_basis_idxs, dtype=np.int64),
            dtype=torch.long,
            device=device,
        )
        allowed_electronic = np.sort(
            np.unique(
                np.asarray(self.hilbert.electronic_states_binary, dtype=np.int64)
                @ (2 ** np.arange(self.hilbert.n_electronic_qubits, dtype=np.int64))
            )
        ).astype(np.int64)
        self.allowed_electronic = torch.as_tensor(
            allowed_electronic,
            dtype=torch.long,
            device=device,
        )
        self.electronic_mask = int((1 << self.hilbert.n_electronic_qubits) - 1)
        self.phonon_masks = (
            2
            ** torch.arange(
                self.hilbert.n_electronic_qubits,
                self.hilbert.N,
                dtype=torch.long,
                device=device,
            )
        )
        self.bit_weights = (2 ** torch.arange(self.hilbert.N, device=device)).long()

    def _initialize_walkers(self, wavefunction):
        device = wavefunction.device
        self._ensure_device_tensors(device)
        if self.current_full is not None and self.current_full.device == device:
            return
        generator = self._torch_generator(device)
        draw = torch.randint(
            self.initial_full_indices.numel(),
            (self.n_walkers,),
            device=device,
            generator=generator,
        )
        self.current_full = self.initial_full_indices[draw].clone()

    def _states_from_full_indices(self, full_indices):
        bits = ((full_indices[:, None] & self.bit_weights[None, :]) > 0).to(torch.int8)
        if self.hilbert.encoding == Encoding.SIGNED:
            bits = 2 * bits - 1
        return bits

    def _propose(self, generator):
        device = self.current_full.device
        candidate = self.current_full.clone()
        move_draw = torch.rand(self.n_walkers, device=device, generator=generator)
        electronic = move_draw < self.electronic_move_probability
        phonon = (
            (move_draw >= self.electronic_move_probability)
            & (
                move_draw
                < self.electronic_move_probability + self.phonon_move_probability
            )
        )
        coupled = ~(electronic | phonon)
        electronic = electronic | coupled
        phonon = phonon | coupled

        if self.allowed_electronic.numel() > 1:
            draws = torch.randint(
                self.allowed_electronic.numel(),
                (self.n_walkers,),
                device=device,
                generator=generator,
            )
            replacement = self.allowed_electronic[draws]
            proposed = torch.bitwise_and(candidate, ~self.electronic_mask) | replacement
            candidate = torch.where(electronic, proposed, candidate)

        if self.phonon_masks.numel() > 0:
            draws = torch.randint(
                self.phonon_masks.numel(),
                (self.n_walkers,),
                device=device,
                generator=generator,
            )
            proposed = torch.bitwise_xor(candidate, self.phonon_masks[draws])
            candidate = torch.where(phonon, proposed, candidate)
        return candidate

    def _step(self, wavefunction, generator):
        candidate = self._propose(generator)
        current_states = self._states_from_full_indices(self.current_full)
        candidate_states = self._states_from_full_indices(candidate)
        with torch.no_grad():
            current_components = wavefunction.psi(current_states)
            candidate_components = wavefunction.psi(candidate_states)
            current_norm = torch.linalg.vector_norm(current_components, dim=1).clamp_min(
                1e-300
            )
            candidate_norm = torch.linalg.vector_norm(candidate_components, dim=1)
            ratio = (candidate_norm / current_norm).pow(2)
            accept_probability = torch.minimum(ratio, torch.ones_like(ratio))
            accept = torch.rand(
                self.n_walkers,
                device=self.current_full.device,
                generator=generator,
            ) < accept_probability
        self.current_full[accept] = candidate[accept]

    def sample(self, wavefunction, n_samps):
        n_samps = int(n_samps)
        if n_samps <= 0:
            raise ValueError("n_samps must be positive.")
        self._initialize_walkers(wavefunction)
        generator = self._torch_generator(wavefunction.device)
        collected = []
        collection_rounds = int(math.ceil(n_samps / self.n_walkers))
        total_steps = self.burn_in + collection_rounds * self.thin
        for step in range(total_steps):
            self._step(wavefunction, generator)
            if step >= self.burn_in and (step - self.burn_in) % self.thin == 0:
                collected.append(self.current_full.clone())
        draws = torch.cat(collected)[:n_samps]
        unique, counts = torch.unique(draws, sorted=True, return_counts=True)
        states = self._states_from_full_indices(unique)
        counts = counts.to(dtype=torch.float32)
        probs = counts / counts.sum()
        return states, counts, probs, wavefunction.log_psi(states)
