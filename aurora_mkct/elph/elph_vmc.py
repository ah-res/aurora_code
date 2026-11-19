"""VMC-backed electron-phonon NQS helpers with phonon qubit labels."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
import math
import os
import pickle
import time
import warnings

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

from aurora_mkct.elph.elph_nqs import (
    MixedRadixAutoregressiveNQS,
    MixedRadixVariable,
    ProductElectronPhononBasis,
    _encoded_local_operator,
    exact_ground_state,
    phonon_basis,
    phonon_displacement,
    phonon_number,
)
from aurora_mkct.elph.local_metropolis_sampler import LocalMetropolisElphSampler
from aurora_mkct.filenames import elph_nqs_artifact_name
from aurora_mkct.nqs.network.network.nade import MaxBatchSizeExceededError
from aurora_mkct.nqs.optimizer.energy import PartialSamplingOptimizer
from aurora_mkct.nqs.optimizer.utils import LogKey
from aurora_mkct.nqs.utils.hilbert import Encoding
from aurora_mkct.ops import FermionOperator, QubitOperator
from aurora_mkct.transforms import jordan_wigner


_PAULI_MATRICES = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


def _resolve_torch_training_device(device="auto"):
    requested = "auto" if device is None else str(device).lower()
    if requested in {"auto", "cuda"}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if requested == "cuda":
            print(
                "WARNING: CUDA requested for ELPH VMC training but is not "
                "available; falling back to CPU.",
                flush=True,
            )
        return torch.device("cpu")
    if requested in {"cpu", "torch_cpu"}:
        return torch.device("cpu")
    raise ValueError("training_device must be 'auto', 'cuda', 'cpu', or 'torch_cpu'.")


def _torch_compile_model(model, enabled=False, mode="default"):
    """Optionally wrap an ELPH VMC module with torch.compile."""
    if not bool(enabled):
        return model
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is not available in this PyTorch build.")
    compile_kwargs = {}
    if mode not in (None, "", "default"):
        compile_kwargs["mode"] = str(mode)
    print(
        "Compiling ELPH VMC Torch model with torch.compile"
        f"(mode={str(mode or 'default')}).",
        flush=True,
    )
    return torch.compile(model, **compile_kwargs)


def _state_dict_model(model):
    """Return the original module when torch.compile wraps it as _orig_mod."""
    return getattr(model, "_orig_mod", model)


@dataclass(frozen=True)
class ElphVMCTrainingResult:
    """Container for a trained VMC ELPH-NQS state and exported artifacts."""

    energy: float
    psi0: np.ndarray
    history: tuple[float | None, ...]
    training_elapsed_s: float
    artifact_variant: str
    hamiltonian_path: str | None
    dipoles_path: str | None
    state_path: str | None
    energy_path: str | None
    training_history_path: str | None = None
    training_curve_png_path: str | None = None
    training_curve_pdf_path: str | None = None
    sampling: dict | None = None
    diagnostics: dict | None = None
    export_skipped: bool = False
    skip_reason: str | None = None


class ElphQubitHilbert:
    """Restricted electronic Hilbert with unrestricted appended phonon qubits."""

    def __init__(
        self,
        electronic_states,
        n_phonon_qubits,
        encoding=Encoding.SIGNED,
    ):
        self.electronic_states_binary = np.asarray(electronic_states, dtype=np.int8)
        if self.electronic_states_binary.ndim != 2:
            raise ValueError("electronic_states must be a 2D bitstring array.")
        self.n_electronic_qubits = int(self.electronic_states_binary.shape[1])
        self.n_phonon_qubits = int(n_phonon_qubits)
        if self.n_phonon_qubits < 0:
            raise ValueError("n_phonon_qubits must be non-negative.")
        self.N = self.n_electronic_qubits + self.n_phonon_qubits
        self.N_occ = 0
        self.encoding = encoding
        self.verbose = False
        self._state_torch_dtype = torch.int8
        self._state_np_dtype = np.int8
        if self.N < 16:
            self._idx_torch_dtype, self._idx_np_dtype = torch.int16, np.int16
        elif self.N < 30:
            self._idx_torch_dtype, self._idx_np_dtype = torch.int32, np.int32
        else:
            self._idx_torch_dtype, self._idx_np_dtype = torch.int64, np.int64
        self._idx_basis_vec = self.to_idx_tensor([2**n for n in range(self.N)])

        phonon_basis_binary = np.asarray(
            list(product([0, 1], repeat=self.n_phonon_qubits)), dtype=np.int8
        )
        if phonon_basis_binary.size == 0:
            phonon_basis_binary = np.zeros((1, 0), dtype=np.int8)
        basis = []
        electronic_indices = []
        phonon_indices = []
        for electronic_index, electronic in enumerate(self.electronic_states_binary):
            for phonon_index, phonon in enumerate(phonon_basis_binary):
                basis.append(np.concatenate([electronic, phonon]))
                electronic_indices.append(electronic_index)
                phonon_indices.append(phonon_index)
        self.basis_binary = np.asarray(basis, dtype=np.int8)
        self.electronic_indices = np.asarray(electronic_indices, dtype=np.int64)
        self.phonon_indices = np.asarray(phonon_indices, dtype=np.int64)
        self.restricted2full_basis_idxs = self.to_idx_array(self.basis_binary)
        order = np.argsort(self.restricted2full_basis_idxs)
        self.basis_binary = self.basis_binary[order]
        self.electronic_indices = self.electronic_indices[order]
        self.phonon_indices = self.phonon_indices[order]
        self.restricted2full_basis_idxs = self.restricted2full_basis_idxs[order]
        self.size = int(self.basis_binary.shape[0])
        basis_states = self.basis_binary
        if self.encoding == Encoding.SIGNED:
            basis_states = 2 * basis_states - 1
        self.basis_states = self.to_state_tensor(basis_states)
        self.basis_idxs = self.to_idx_tensor(np.arange(self.size))
        if self.N <= 30:
            lut = -1 * np.ones(2**self.N, dtype=np.int64)
            lut[self.restricted2full_basis_idxs] = np.arange(self.size)
            self._full2restricted_lut = lut
        else:
            self._full2restricted_lut = {
                int(full): index
                for index, full in enumerate(self.restricted2full_basis_idxs)
            }

    def to_idx_tensor(self, values):
        return torch.as_tensor(values, dtype=self._idx_torch_dtype)

    def to_idx_array(self, values):
        if torch.is_tensor(values):
            values = values.detach().cpu().numpy()
        values = np.asarray(values)
        if values.ndim >= 2:
            values = ((values > 0).astype(np.int64) * (2 ** np.arange(self.N))).sum(
                axis=-1
            )
        return values.astype(self._idx_np_dtype, copy=False)

    def to_state_tensor(self, values):
        return torch.as_tensor(values, dtype=self._state_torch_dtype)

    def get_idx_dtype(self, kind):
        return self._idx_np_dtype if kind == "np" else self._idx_torch_dtype

    def get_subspace(
        self,
        ret_states=True,
        ret_idxs=False,
        use_restricted_idxs=False,
        **_,
    ):
        values = []
        if ret_states:
            values.append(self.basis_states.clone())
        if ret_idxs:
            # The shared PauliHamiltonian updater expects full bitstring indices
            # unless a caller explicitly asks for restricted matrix rows.
            idxs = (
                self.basis_idxs
                if use_restricted_idxs
                else self.to_idx_tensor(self.restricted2full_basis_idxs)
            )
            values.append(idxs.clone())
        if len(values) == 1:
            return values[0]
        return tuple(values)

    def full2restricted_idx(self, values):
        if torch.is_tensor(values):
            values_np = values.detach().cpu().numpy()
            return_torch = True
        else:
            values_np = np.asarray(values)
            return_torch = False
        flat = values_np.reshape(-1).astype(np.int64)
        if isinstance(self._full2restricted_lut, dict):
            mapped = np.asarray(
                [self._full2restricted_lut.get(int(value), -1) for value in flat],
                dtype=self._idx_np_dtype,
            )
        else:
            mapped = np.full(flat.shape, -1, dtype=self._idx_np_dtype)
            mask = (flat >= 0) & (flat < self._full2restricted_lut.size)
            mapped[mask] = self._full2restricted_lut[flat[mask]].astype(
                self._idx_np_dtype
            )
        mapped = mapped.reshape(values_np.shape)
        if return_torch:
            return self.to_idx_tensor(mapped)
        return mapped

    def state2idx(self, states, use_restricted_idxs=True):
        full = self.to_idx_array(states)
        if use_restricted_idxs:
            return self.full2restricted_idx(full)
        return full

    def idx2state(self, idxs, use_restricted_idxs=True):
        if torch.is_tensor(idxs):
            idxs_np = idxs.detach().cpu().numpy()
        else:
            idxs_np = np.asarray(idxs)
        flat = idxs_np.reshape(-1).astype(np.int64)
        full = (
            self.restricted2full_basis_idxs[flat]
            if use_restricted_idxs
            else flat
        )
        bits = ((full[:, None] >> np.arange(self.N)) & 1).astype(np.int8)
        if self.encoding == Encoding.SIGNED:
            bits = 2 * bits - 1
        return self.to_state_tensor(bits.reshape((*idxs_np.shape, self.N)))


class ElphQubitWavefunction:
    """Binary autoregressive wavefunction adapter for PartialSamplingOptimizer."""

    def __init__(self, hilbert, hidden_size=(16,), seed=0, device="auto"):
        self.hilbert = hilbert
        self.device = _resolve_torch_training_device(device)
        variables = [
            MixedRadixVariable("qubit", 2, f"q{index}")
            for index in range(hilbert.N)
        ]
        self.model = MixedRadixAutoregressiveNQS(
            variables, hidden_size=hidden_size, seed=seed
        ).double().to(self.device)
        self.connected_walker_sampler = None

    def to(self, device):
        self.device = _resolve_torch_training_device(device)
        self.model.to(self.device)
        return self

    def train_model(self):
        self.model.train()

    def eval_model(self):
        self.model.eval()

    def parameters(self, group_idx=None):
        if group_idx not in (None, -1):
            raise NotImplementedError("ELPH VMC wavefunction has one parameter group.")
        return self.model.parameters()

    def conditional_parameters(self, cond_idx=None):
        del cond_idx
        return self.model.parameters()

    def save(self, fname, quiet=False):
        directory = os.path.dirname(fname)
        if directory:
            os.makedirs(directory, exist_ok=True)
        if os.path.splitext(fname)[-1] != ".pth":
            fname += ".pth"
        torch.save({"model:state_dict": _state_dict_model(self.model).state_dict()}, fname)
        if not quiet:
            print(f"Saved ELPH VMC wavefunction model to {fname}.")
        return fname

    def load(self, fname):
        checkpoint = torch.load(fname, map_location=self.device, weights_only=False)
        _state_dict_model(self.model).load_state_dict(checkpoint["model:state_dict"])

    def _labels(self, states):
        states = torch.as_tensor(states, dtype=torch.long, device=self.device)
        if self.hilbert.encoding == Encoding.SIGNED:
            states = (states > 0).long()
        return states

    def log_psi(self, states, ret_complex=False):
        log_amplitude, phase = self.model.log_psi(self._labels(states))
        if ret_complex:
            values = (
                log_amplitude.detach().cpu().numpy()
                + 1j * phase.detach().cpu().numpy()
            )
            return values.astype(np.complex64)
        return torch.stack([log_amplitude, phase], dim=-1)

    def psi(self, states, ret_complex=False):
        values = self.model.psi(self._labels(states), normalize=False)
        if ret_complex:
            return values.detach().cpu().numpy().astype(np.complex64)
        return torch.stack([values.real, values.imag], dim=-1)

    def normalized_psi(self, states):
        """Return a normalized complex128 state from shifted log-amplitudes."""
        log_psi = self.log_psi(states)
        log_amplitude = log_psi[:, 0].detach().cpu().numpy().astype(np.float64)
        phase = log_psi[:, 1].detach().cpu().numpy().astype(np.float64)
        shifted = log_amplitude - np.max(log_amplitude)
        values = np.exp(shifted) * np.exp(1j * phase)
        norm = np.linalg.norm(values)
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError(
                "ELPH VMC wavefunction produced no finite amplitudes after "
                "log-amplitude shifting."
            )
        return values.astype(np.complex128) / norm

    def sample(self, n_samps, max_batch_size=None):
        del max_batch_size
        if self.connected_walker_sampler is not None:
            return self.connected_walker_sampler.sample(self, n_samps)
        basis = self.hilbert.basis_states.to(self.device)
        with torch.no_grad():
            log_psi = self.log_psi(basis)
            log_prob = 2.0 * (log_psi[:, 0] - torch.max(log_psi[:, 0]))
            probabilities = torch.exp(log_prob)
            probabilities = probabilities / probabilities.sum()
            draw = torch.multinomial(
                probabilities,
                int(n_samps),
                replacement=True,
            )
            unique, counts = torch.unique(draw, sorted=True, return_counts=True)
            states = basis[unique].clone()
            probs = probabilities[unique].detach()
        return states, counts.float(), probs, self.log_psi(states)


class ConnectedWalkerSampler:
    """Experimental finite-basis analogue of the literature connected walker."""

    def __init__(
        self,
        hilbert,
        hamiltonian,
        burn_in=100,
        thin=1,
        seed=0,
        transition_rule="psi-ratio",
    ):
        self.hilbert = hilbert
        self.hamiltonian = hamiltonian.tocsr()
        self.burn_in = max(0, int(burn_in))
        self.thin = max(1, int(thin))
        self.rng = np.random.default_rng(int(seed))
        self.torch_generators = {}
        self.seed = int(seed)
        self.transition_rule = str(transition_rule)
        if self.transition_rule not in {"psi-ratio", "h-psi-ratio"}:
            raise ValueError(
                "transition_rule must be either 'psi-ratio' or 'h-psi-ratio'."
            )
        self.current_index = int(self.rng.integers(max(1, self.hilbert.size)))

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

    def sample(self, wavefunction, n_samps):
        n_samps = int(n_samps)
        if n_samps <= 0:
            raise ValueError("n_samps must be positive.")
        total_steps = self.burn_in + n_samps * self.thin
        draws = []
        for step in range(total_steps):
            self.current_index = self._next_index(wavefunction, self.current_index)
            if step >= self.burn_in and (step - self.burn_in) % self.thin == 0:
                draws.append(self.current_index)
        unique, counts = np.unique(np.asarray(draws, dtype=np.int64), return_counts=True)
        states = self.hilbert.idx2state(unique, use_restricted_idxs=True).to(
            wavefunction.device
        )
        counts_tensor = torch.as_tensor(
            counts, dtype=torch.float32, device=wavefunction.device
        )
        probs = counts_tensor / counts_tensor.sum()
        return states, counts_tensor, probs, wavefunction.log_psi(states)

    def _next_index(self, wavefunction, current_index):
        start = self.hamiltonian.indptr[current_index]
        stop = self.hamiltonian.indptr[current_index + 1]
        neighbors = self.hamiltonian.indices[start:stop]
        matrix_elements = self.hamiltonian.data[start:stop]
        mask = neighbors != current_index
        neighbors = neighbors[mask]
        matrix_elements = matrix_elements[mask]
        if neighbors.size == 0:
            return current_index

        device = wavefunction.device
        current_state = self.hilbert.idx2state(
            np.asarray([current_index], dtype=np.int64),
            use_restricted_idxs=True,
        ).to(device)
        neighbor_states = self.hilbert.idx2state(neighbors, use_restricted_idxs=True).to(
            device
        )
        with torch.no_grad():
            current_components = wavefunction.psi(current_state)
            neighbor_components = wavefunction.psi(neighbor_states)
            denominator = torch.linalg.vector_norm(current_components[0]).clamp_min(
                1e-300
            )
            weights = torch.linalg.vector_norm(neighbor_components, dim=1) / denominator
            if self.transition_rule == "h-psi-ratio":
                matrix_weights = torch.as_tensor(
                    np.abs(matrix_elements),
                    dtype=weights.dtype,
                    device=device,
                )
                weights = weights * matrix_weights
            finite = torch.isfinite(weights) & (weights > 0.0)
            if not bool(torch.any(finite).detach().cpu()):
                return current_index
            valid_positions = torch.nonzero(finite, as_tuple=False).reshape(-1)
            weights = weights[valid_positions]
            weights = weights / weights.sum()
            draw = torch.multinomial(
                weights,
                1,
                replacement=True,
                generator=self._torch_generator(device),
            )
            selected_position = int(valid_positions[draw].detach().cpu().item())
        return int(neighbors[selected_position])


class ProceduralConnectedWalkerSampler:
    """Batched GPU-oriented connected sampler from Pauli flip masks."""

    def __init__(
        self,
        hilbert,
        qubit_hamiltonian,
        n_walkers=1024,
        burn_in=50,
        thin=1,
        seed=0,
        transition_rule="psi-ratio",
        sanitize_probabilities=True,
    ):
        self.hilbert = hilbert
        self.n_walkers = max(1, int(n_walkers))
        self.burn_in = max(0, int(burn_in))
        self.thin = max(1, int(thin))
        self.seed = int(seed)
        self.transition_rule = str(transition_rule)
        self.sanitize_probabilities = bool(sanitize_probabilities)
        if self.transition_rule not in {"psi-ratio", "h-psi-ratio"}:
            raise ValueError(
                "transition_rule must be either 'psi-ratio' or 'h-psi-ratio'."
            )
        self.xy_masks_np, self.xy_weights_np = self._compile_pauli_flip_masks(
            qubit_hamiltonian
        )
        if self.xy_masks_np.size == 0:
            raise ValueError("procedural connected sampler found no off-diagonal moves.")
        self.initial_full_indices_np = np.asarray(
            hilbert.restricted2full_basis_idxs, dtype=np.int64
        )
        self.allowed_electronic_np = np.sort(
            np.unique(
                np.asarray(hilbert.electronic_states_binary, dtype=np.int64)
                @ (2 ** np.arange(hilbert.n_electronic_qubits, dtype=np.int64))
            )
        ).astype(np.int64)
        self.current_full = None
        self.torch_generators = {}
        self._invalid_probability_warning_emitted = False

    @staticmethod
    def _compile_pauli_flip_masks(qubit_hamiltonian):
        weights_by_mask = {}
        for term, coefficient in qubit_hamiltonian.terms.items():
            mask = 0
            for index, label in term:
                if label in {"X", "Y"}:
                    mask |= 1 << int(index)
            if mask == 0:
                continue
            weights_by_mask[mask] = weights_by_mask.get(mask, 0.0) + abs(
                complex(coefficient)
            )
        masks = np.asarray(sorted(weights_by_mask), dtype=np.int64)
        weights = np.asarray([weights_by_mask[int(mask)] for mask in masks], dtype=float)
        weights = np.maximum(weights, np.finfo(float).tiny)
        return masks, weights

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
        self.xy_masks = torch.as_tensor(
            self.xy_masks_np, dtype=torch.long, device=device
        )
        self.xy_weights = torch.as_tensor(
            self.xy_weights_np, dtype=torch.float64, device=device
        )
        self.initial_full_indices = torch.as_tensor(
            self.initial_full_indices_np, dtype=torch.long, device=device
        )
        self.allowed_electronic = torch.as_tensor(
            self.allowed_electronic_np, dtype=torch.long, device=device
        )
        self.electronic_mask = int((1 << self.hilbert.n_electronic_qubits) - 1)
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

    def sample(self, wavefunction, n_samps):
        n_samps = int(n_samps)
        if n_samps <= 0:
            raise ValueError("n_samps must be positive.")
        self._initialize_walkers(wavefunction)
        device = wavefunction.device
        generator = self._torch_generator(device)
        collected = []
        collection_rounds = int(math.ceil(n_samps / self.n_walkers))
        total_steps = self.burn_in + collection_rounds * self.thin
        step_fn = (
            self._step_sanitized
            if self.sanitize_probabilities
            else self._step_unsanitized
        )
        for step in range(total_steps):
            step_fn(wavefunction, generator)
            if step >= self.burn_in and (step - self.burn_in) % self.thin == 0:
                collected.append(self.current_full.clone())
        draws = torch.cat(collected)[:n_samps]
        unique, counts = torch.unique(draws, sorted=True, return_counts=True)
        states = self._states_from_full_indices(unique)
        counts = counts.to(dtype=torch.float32)
        probs = counts / counts.sum()
        return states, counts, probs, wavefunction.log_psi(states)

    def _step_common_weights(self, wavefunction):
        current = self.current_full
        candidates = torch.bitwise_xor(current[:, None], self.xy_masks[None, :])
        electronic = torch.bitwise_and(candidates, self.electronic_mask)
        positions = torch.searchsorted(self.allowed_electronic, electronic.reshape(-1))
        in_range = positions < self.allowed_electronic.numel()
        matched = torch.zeros_like(in_range, dtype=torch.bool)
        matched[in_range] = (
            self.allowed_electronic[positions[in_range]]
            == electronic.reshape(-1)[in_range]
        )
        valid = matched.reshape_as(candidates)
        if not bool(torch.any(valid).detach().cpu()):
            return current, candidates, None

        candidate_states = self._states_from_full_indices(candidates.reshape(-1))
        current_states = self._states_from_full_indices(current)
        with torch.no_grad():
            candidate_components = wavefunction.psi(candidate_states).reshape(
                self.n_walkers, self.xy_masks.numel(), 2
            )
            current_components = wavefunction.psi(current_states)
            candidate_norm = torch.linalg.vector_norm(candidate_components, dim=2)
            current_norm = torch.linalg.vector_norm(current_components, dim=1).clamp_min(
                1e-300
            )
            weights = candidate_norm / current_norm[:, None]
            if self.transition_rule == "h-psi-ratio":
                weights = weights * self.xy_weights[None, :]
            weights = torch.where(valid, weights, torch.zeros_like(weights))
        return current, candidates, weights

    def _step_unsanitized(self, wavefunction, generator):
        current, candidates, weights = self._step_common_weights(wavefunction)
        if weights is None:
            return
        with torch.no_grad():
            row_sums = weights.sum(dim=1)
            active = row_sums > 0.0
            if not bool(torch.any(active).detach().cpu()):
                return
            probabilities = torch.where(
                active[:, None],
                weights / row_sums.clamp_min(torch.finfo(weights.dtype).tiny)[:, None],
                torch.zeros_like(weights),
            )
            draws = torch.multinomial(
                probabilities[active],
                1,
                replacement=True,
                generator=generator,
            ).reshape(-1)
            active_indices = torch.nonzero(active, as_tuple=False).reshape(-1)
        self.current_full[active_indices] = candidates[active_indices, draws]

    def _step_sanitized(self, wavefunction, generator):
        current, candidates, weights = self._step_common_weights(wavefunction)
        if weights is None:
            return
        with torch.no_grad():
            finite_weights = torch.isfinite(weights)
            if not bool(torch.all(finite_weights).detach().cpu()):
                # Avoid CUDA device-side asserts in torch.multinomial when an
                # unstable VMC update produces NaN/Inf amplitudes.
                if not self._invalid_probability_warning_emitted:
                    warnings.warn(
                        "Procedural ELPH connected sampler encountered non-finite "
                        "transition weights; invalid moves are being skipped. "
                        "Consider reducing the VMC learning rate or increasing SR "
                        "damping if this warning appears.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self._invalid_probability_warning_emitted = True
                weights = torch.where(finite_weights, weights, torch.zeros_like(weights))
            weights = torch.clamp(weights, min=0.0)
            row_sums = weights.sum(dim=1)
            active = torch.isfinite(row_sums) & (row_sums > 0.0)
            if not bool(torch.any(active).detach().cpu()):
                return
            probabilities = weights[active] / row_sums[active, None]
            probabilities = torch.where(
                torch.isfinite(probabilities),
                probabilities,
                torch.zeros_like(probabilities),
            )
            probabilities = torch.clamp(probabilities, min=0.0)
            probability_sums = probabilities.sum(dim=1)
            drawable = torch.isfinite(probability_sums) & (probability_sums > 0.0)
            if not bool(torch.any(drawable).detach().cpu()):
                return
            active_indices = torch.nonzero(active, as_tuple=False).reshape(-1)
            active_indices = active_indices[drawable]
            probabilities = probabilities[drawable] / probability_sums[
                drawable, None
            ].clamp_min(torch.finfo(probabilities.dtype).tiny)
            draws = torch.multinomial(
                probabilities,
                1,
                replacement=True,
                generator=generator,
            ).reshape(-1)
        self.current_full[active_indices] = candidates[active_indices, draws]


class ElphModewisePhononWavefunction(ElphQubitWavefunction):
    """Autoregressive adapter that treats each phonon mode as one category."""

    def __init__(self, hilbert, phonon_widths, hidden_size=(16,), seed=0, device="auto"):
        self.hilbert = hilbert
        self.device = _resolve_torch_training_device(device)
        self.phonon_widths = tuple(int(width) for width in phonon_widths)
        self.connected_walker_sampler = None
        if sum(self.phonon_widths) != hilbert.n_phonon_qubits:
            raise ValueError("phonon_widths do not match the Hilbert phonon width.")
        variables = [
            MixedRadixVariable("electron_site", 2, f"e{index}")
            for index in range(hilbert.n_electronic_qubits)
        ]
        variables.extend(
            MixedRadixVariable("phonon", 2**width, f"ph{mode}")
            for mode, width in enumerate(self.phonon_widths)
        )
        self.model = MixedRadixAutoregressiveNQS(
            variables, hidden_size=hidden_size, seed=seed
        ).double().to(self.device)

    def _labels(self, states):
        bits = torch.as_tensor(states, dtype=torch.long, device=self.device)
        if self.hilbert.encoding == Encoding.SIGNED:
            bits = (bits > 0).long()
        electronic = bits[:, : self.hilbert.n_electronic_qubits]
        phonon_bits = bits[:, self.hilbert.n_electronic_qubits :]
        phonon_labels = []
        offset = 0
        for width in self.phonon_widths:
            local_bits = phonon_bits[:, offset : offset + width]
            weights = torch.as_tensor(
                2 ** np.arange(width - 1, -1, -1, dtype=np.int64),
                dtype=torch.long,
                device=bits.device,
            )
            phonon_labels.append((local_bits * weights).sum(dim=1, keepdim=True))
            offset += width
        if phonon_labels:
            return torch.cat([electronic, *phonon_labels], dim=1)
        return electronic


class _NAQSJointCorrectionModel(torch.nn.Module):
    """Electronic autoregressive factor times a joint ELPH MLP correction."""

    def __init__(self, n_electronic_qubits, phonon_widths, hidden_size=(16,), seed=0):
        super().__init__()
        self.n_electronic_qubits = int(n_electronic_qubits)
        self.phonon_widths = tuple(int(width) for width in phonon_widths)
        generator = torch.Generator().manual_seed(int(seed))
        self.electronic_model = MixedRadixAutoregressiveNQS(
            [
                MixedRadixVariable("electron_site", 2, f"e{index}")
                for index in range(self.n_electronic_qubits)
            ],
            hidden_size=hidden_size,
            seed=seed,
        )
        input_size = self.n_electronic_qubits + len(self.phonon_widths)
        self.correction_amp = self._make_scalar_mlp(
            input_size, hidden_size, generator
        )
        self.correction_phase = self._make_scalar_mlp(
            input_size, hidden_size, generator
        )

    @staticmethod
    def _make_scalar_mlp(input_size, hidden_size, generator):
        layers = []
        previous = int(input_size)
        for width in tuple(int(value) for value in np.atleast_1d(hidden_size)):
            layer = torch.nn.Linear(previous, int(width))
            torch.nn.init.xavier_uniform_(layer.weight, generator=generator)
            torch.nn.init.zeros_(layer.bias)
            layers.extend([layer, torch.nn.ReLU()])
            previous = int(width)
        layer = torch.nn.Linear(previous, 1)
        torch.nn.init.xavier_uniform_(layer.weight, generator=generator)
        torch.nn.init.zeros_(layer.bias)
        layers.append(layer)
        return torch.nn.Sequential(*layers)

    def log_psi(self, labels):
        labels = torch.as_tensor(
            labels, dtype=torch.long, device=next(self.parameters()).device
        )
        if labels.ndim != 2:
            raise ValueError("labels must have shape (batch, n_variables).")
        expected = self.n_electronic_qubits + len(self.phonon_widths)
        if labels.shape[1] != expected:
            raise ValueError(
                "NAQS joint-correction labels must contain electronic bits "
                "followed by one phonon occupation label per mode."
            )
        electronic = labels[:, : self.n_electronic_qubits]
        phonons = labels[:, self.n_electronic_qubits :]
        electronic_log_amp, electronic_phase = self.electronic_model.log_psi(
            electronic
        )
        features = self._features(electronic, phonons)
        correction_log_amp = self.correction_amp(features).squeeze(1)
        correction_phase = self.correction_phase(features).squeeze(1)
        # Literature-inspired coherent-state stabilizer for physical phonon occupations.
        phonon_factorial = -0.5 * torch.lgamma(phonons.to(torch.float64) + 1.0).sum(
            dim=1
        )
        log_amplitude = (
            electronic_log_amp + correction_log_amp + phonon_factorial
        )
        phase = electronic_phase + correction_phase
        return log_amplitude, phase

    def _features(self, electronic, phonons):
        electronic_features = electronic.to(torch.float64)
        if phonons.shape[1] == 0:
            return electronic_features
        scales = torch.as_tensor(
            [max(1, 2**width - 1) for width in self.phonon_widths],
            dtype=torch.float64,
            device=phonons.device,
        )
        phonon_features = phonons.to(torch.float64) / scales
        return torch.cat([electronic_features, phonon_features], dim=1)

    def clear_cache(self):
        """Compatibility hook for the shared VMC optimizer interface."""
        self.electronic_model.clear_cache()
        return None

    def psi(self, labels, normalize=False):
        log_amplitude, phase = self.log_psi(labels)
        amplitudes = torch.exp(log_amplitude)
        values = torch.complex(
            amplitudes * torch.cos(phase), amplitudes * torch.sin(phase)
        )
        if normalize:
            norm = torch.linalg.vector_norm(values)
            if float(norm.detach().cpu()) == 0.0:
                raise ValueError("NAQS joint-correction model produced a zero vector.")
            values = values / norm
        return values


class ElphNAQSJointCorrectionWavefunction(ElphModewisePhononWavefunction):
    """NAQS-style electronic factor with a joint electron-phonon MLP correction."""

    def __init__(self, hilbert, phonon_widths, hidden_size=(16,), seed=0, device="auto"):
        self.hilbert = hilbert
        self.device = _resolve_torch_training_device(device)
        self.phonon_widths = tuple(int(width) for width in phonon_widths)
        self.connected_walker_sampler = None
        if sum(self.phonon_widths) != hilbert.n_phonon_qubits:
            raise ValueError("phonon_widths do not match the Hilbert phonon width.")
        self.model = _NAQSJointCorrectionModel(
            hilbert.n_electronic_qubits,
            self.phonon_widths,
            hidden_size=hidden_size,
            seed=seed,
        ).double().to(self.device)


def _pretrain_vmc_to_state(
    wavefunction,
    states,
    target_state,
    n_epochs,
    lr,
    output_freq,
    description,
    loss_mode="normalized_state",
):
    target = np.asarray(target_state, dtype=np.complex128).reshape(-1)
    target_norm = np.linalg.norm(target)
    if not np.isfinite(target_norm) or target_norm == 0.0:
        raise ValueError("VMC pretraining target has zero or invalid norm.")
    target = target / target_norm
    if target.size != len(states):
        raise ValueError("VMC pretraining target dimension does not match states.")

    if loss_mode not in {"log_phase", "normalized_state"}:
        raise ValueError("loss_mode must be either 'log_phase' or 'normalized_state'.")
    device = wavefunction.device
    floor = 1e-12
    if loss_mode == "log_phase":
        target_log_amp = torch.as_tensor(
            np.log(np.maximum(np.abs(target), floor)),
            dtype=torch.float64,
            device=device,
        )
        target_phase = torch.as_tensor(
            np.angle(target), dtype=torch.float64, device=device
        )
        phase_mask = torch.as_tensor(
            np.abs(target) > floor, dtype=torch.bool, device=device
        )
        target_complex = None
    else:
        target_log_amp = None
        target_phase = None
        phase_mask = None
        target_complex = torch.as_tensor(
            target, dtype=torch.complex128, device=device
        )
    optimizer = torch.optim.Adam(wavefunction.parameters(), lr=float(lr))
    states = torch.as_tensor(
        states, dtype=wavefunction.hilbert._state_torch_dtype, device=device
    )
    if loss_mode == "log_phase":
        batches = torch.arange(states.shape[0], device=device).chunk(
            max(1, (states.shape[0] - 1) // 50000 + 1)
        )
    else:
        batches = (torch.arange(states.shape[0], device=device),)
    print(
        f"Warm-starting ELPH VMC from {description} for {int(n_epochs)} epochs "
        f"using {loss_mode} loss."
    )
    started = time.perf_counter()
    for epoch in range(1, int(n_epochs) + 1):
        last_loss = None
        for batch in batches:
            optimizer.zero_grad()
            if loss_mode == "log_phase":
                log_psi = wavefunction.log_psi(states[batch])
                loss = F.mse_loss(log_psi[:, 0], target_log_amp[batch])
                batch_phase_mask = phase_mask[batch]
                if torch.any(batch_phase_mask):
                    phase_error = torch.sin(
                        log_psi[batch_phase_mask, 1]
                        - target_phase[batch][batch_phase_mask]
                    )
                    loss = loss + F.mse_loss(
                        phase_error, torch.zeros_like(phase_error)
                    )
            else:
                psi_components = wavefunction.psi(states[batch])
                psi = torch.complex(psi_components[:, 0], psi_components[:, 1])
                norm = torch.linalg.vector_norm(psi)
                if float(norm.detach().cpu()) == 0.0:
                    raise ValueError("VMC wavefunction produced a zero pretraining state.")
                psi = psi / norm
                loss = torch.mean(torch.abs(psi - target_complex[batch]) ** 2)
            loss.backward()
            optimizer.step()
            last_loss = loss
        if epoch == 1 or epoch % int(output_freq) == 0:
            elapsed = time.perf_counter() - started
            print(
                f"\tELPH VMC warm-start epoch {epoch}: "
                f"loss={last_loss.item():.5e}, elapsed={elapsed:.3f} s"
            )
            started = time.perf_counter()


def _pretrain_vmc_from_electronic_state(
    wavefunction,
    states,
    electronic_indices,
    phonon_indices,
    electronic_initial_state,
    phonon_vacuum_amplitudes,
    n_epochs,
    lr,
    output_freq,
    vacuum_description="the selected phonon vacuum",
    loss_mode="log_phase",
):
    """Warm-start ELPH VMC from |electronic NQS> tensor a phonon state."""
    target = _lift_electronic_state_to_qubit_hilbert(
        electronic_initial_state,
        electronic_indices,
        phonon_indices,
        phonon_vacuum_amplitudes=phonon_vacuum_amplitudes,
    )
    _pretrain_vmc_to_state(
        wavefunction,
        states,
        target,
        n_epochs,
        lr,
        output_freq,
        f"electronic NQS lifted into {vacuum_description}",
        loss_mode=loss_mode,
    )


def _lift_electronic_state_to_qubit_hilbert(
    electronic_initial_state,
    electronic_indices,
    phonon_indices,
    phonon_vacuum_amplitudes=None,
):
    """Lift an electronic state into the sorted ELPH qubit Hilbert ordering."""
    electronic_initial_state = np.asarray(
        electronic_initial_state, dtype=np.complex128
    ).reshape(-1)
    if electronic_initial_state.size <= np.max(electronic_indices):
        raise ValueError("electronic_initial_state is too small for ELPH basis.")
    electronic_norm = np.linalg.norm(electronic_initial_state)
    if not np.isfinite(electronic_norm) or electronic_norm == 0.0:
        raise ValueError("electronic_initial_state has zero or invalid norm.")
    electronic_initial_state = electronic_initial_state / electronic_norm

    if phonon_vacuum_amplitudes is None:
        phonon_vacuum_amplitudes = np.zeros(
            int(np.max(phonon_indices, initial=0)) + 1, dtype=np.complex128
        )
        phonon_vacuum_amplitudes[0] = 1.0
    phonon_vacuum_amplitudes = np.asarray(
        phonon_vacuum_amplitudes, dtype=np.complex128
    ).reshape(-1)
    if phonon_vacuum_amplitudes.size <= np.max(phonon_indices):
        raise ValueError("phonon_vacuum_amplitudes is too small for ELPH basis.")
    phonon_norm = np.linalg.norm(phonon_vacuum_amplitudes)
    if not np.isfinite(phonon_norm) or phonon_norm == 0.0:
        raise ValueError("phonon_vacuum_amplitudes has zero or invalid norm.")
    phonon_vacuum_amplitudes = phonon_vacuum_amplitudes / phonon_norm

    target = np.zeros(electronic_indices.size, dtype=np.complex128)
    target[:] = (
        electronic_initial_state[electronic_indices]
        * phonon_vacuum_amplitudes[phonon_indices]
    )
    target_norm = np.linalg.norm(target)
    if not np.isfinite(target_norm) or target_norm == 0.0:
        raise ValueError("lifted ELPH VMC initial state has zero or invalid norm.")
    return target / target_norm


def _encoded_phonon_vacuum_amplitudes(phonon_indices, phonon_widths, phonon_encoders):
    """Return amplitudes of the physical Fock vacuum in encoded qubit labels."""
    phonon_indices = np.asarray(phonon_indices, dtype=np.int64).reshape(-1)
    n_phonon_states = int(np.max(phonon_indices, initial=0)) + 1
    widths = tuple(int(width) for width in phonon_widths)
    total_width = int(sum(widths))
    if phonon_encoders is None:
        amplitudes = np.zeros(n_phonon_states, dtype=np.complex128)
        amplitudes[0] = 1.0
        return amplitudes
    if len(phonon_encoders) != len(widths):
        raise ValueError("phonon_encoders and phonon_widths must have same length.")
    local_vacua = []
    for mode_index, (encoder, width) in enumerate(zip(phonon_encoders, widths)):
        encoder = np.asarray(encoder, dtype=np.complex128)
        if encoder.ndim != 2:
            raise ValueError(f"phonon encoder {mode_index} must be two-dimensional.")
        if encoder.shape[1] != 2**width:
            raise ValueError(
                f"phonon encoder {mode_index} retained dimension does not match "
                "its qubit width."
            )
        # Encoded basis vector |alpha> = sum_n C[n, alpha] |n>, so
        # <alpha|0> = C[0, alpha]^*.
        local_vacua.append(np.conjugate(encoder[0, :]))

    amplitudes = np.empty(n_phonon_states, dtype=np.complex128)
    mode_offsets = np.cumsum((0,) + widths)
    shape = (2,) * total_width
    for phonon_index in range(n_phonon_states):
        bits = np.asarray(np.unravel_index(phonon_index, shape), dtype=np.int64)
        amplitude = 1.0 + 0.0j
        for mode_index, local in enumerate(local_vacua):
            start = int(mode_offsets[mode_index])
            stop = int(mode_offsets[mode_index + 1])
            local_bits = bits[start:stop]
            alpha = int(np.ravel_multi_index(tuple(local_bits), (2,) * local_bits.size))
            amplitude *= local[alpha]
        amplitudes[phonon_index] = amplitude
    norm = np.linalg.norm(amplitudes)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("encoded phonon vacuum amplitudes have invalid norm.")
    return amplitudes / norm


def _phonon_vacuum_amplitudes_by_strategy(
    phonon_indices,
    phonon_widths,
    phonon_encoders,
    strategy="physical",
):
    """Return the warm-start phonon vacuum selected for VMC diagnostics."""
    if strategy == "physical":
        return _encoded_phonon_vacuum_amplitudes(
            phonon_indices,
            phonon_widths,
            phonon_encoders,
        )
    if strategy == "zero_label":
        return _encoded_phonon_vacuum_amplitudes(
            phonon_indices,
            phonon_widths,
            None,
        )
    raise ValueError("phonon_vacuum_strategy must be 'physical' or 'zero_label'.")


def _physical_phonon_vacuum_weight(state, electronic_indices, phonon_indices, vacuum):
    """Return weight in electronic x physical encoded phonon-vacuum subspace."""
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    electronic_indices = np.asarray(electronic_indices, dtype=np.int64)
    phonon_indices = np.asarray(phonon_indices, dtype=np.int64)
    vacuum = np.asarray(vacuum, dtype=np.complex128).reshape(-1)
    weight = 0.0
    for electronic_index in np.unique(electronic_indices):
        mask = electronic_indices == int(electronic_index)
        amplitude = np.vdot(vacuum[phonon_indices[mask]], state[mask])
        weight += float(abs(amplitude) ** 2)
    return weight


def _state_energy(state, hamiltonian):
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    return float(np.real(np.vdot(state, hamiltonian @ state)))


def _state_variance(state, hamiltonian):
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    h_state = hamiltonian @ state
    energy = np.vdot(state, h_state)
    return float(max(0.0, np.real(np.vdot(h_state, h_state) - energy.conjugate() * energy)))


def _response_state_error(psi, psi_exact, dipoles):
    errors = []
    overlaps = []
    for dipole in dipoles:
        phi = dipole @ psi
        phi_exact = dipole @ psi_exact
        phi = phi - np.vdot(psi, phi) * psi
        phi_exact = phi_exact - np.vdot(psi_exact, phi_exact) * psi_exact
        norm = np.linalg.norm(phi)
        exact_norm = np.linalg.norm(phi_exact)
        if norm <= 0.0 or exact_norm <= 0.0:
            continue
        phi = phi / norm
        phi_exact = phi_exact / exact_norm
        overlap = np.vdot(phi_exact, phi)
        phase = overlap / abs(overlap) if abs(overlap) > 0 else 1.0
        errors.append(float(np.linalg.norm(phi / phase - phi_exact)))
        overlaps.append(float(abs(overlap) ** 2))
    if not errors:
        return {"response_state_error_max": np.nan, "response_state_overlap_min": np.nan}
    return {
        "response_state_error_max": float(np.max(errors)),
        "response_state_overlap_min": float(np.min(overlaps)),
    }


def _exact_state_quality_diagnostics(state, hamiltonian, dipoles):
    exact_energy, exact_state = exact_ground_state(hamiltonian)
    energy = _state_energy(state, hamiltonian)
    overlap = np.vdot(exact_state, state)
    diagnostics = {
        "exact_encoded_energy": float(exact_energy),
        "nqs_energy": float(energy),
        "delta_E": float(energy - exact_energy),
        "variance": _state_variance(state, hamiltonian),
        "fidelity": float(abs(overlap) ** 2),
    }
    diagnostics.update(_response_state_error(state, exact_state, dipoles))
    return diagnostics


def _dimension_based_elph_vmc_sampling(coupled_dimension):
    """Dimension-only fallback and warm-start probe budget for ELPH VMC."""
    physical_unique_limit = max(1, int(coupled_dimension))
    unique_target = int(
        min(
            physical_unique_limit,
            5000,
            max(4, math.ceil(math.sqrt(int(coupled_dimension)))),
        )
    )
    # Keep default sample count within the default unique-state cap used as
    # max_batch_size by the autoregressive sampler.
    n_samples = int(max(1000, min(50 * unique_target, 5000)))
    return {
        "n_samples": n_samples,
        "n_samples_max": int(
            max(n_samples, min(10 * n_samples, 20 * physical_unique_limit, 50000))
        ),
        "n_unq_samples_min": unique_target,
        "n_unq_samples_max": int(
            min(
                physical_unique_limit,
                5000,
                max(2 * unique_target, unique_target),
            )
        ),
        "physical_unique_limit": physical_unique_limit,
    }


def _resolve_elph_vmc_sampling_after_warm_start(
    wavefunction,
    coupled_dimension,
    n_samples=None,
    n_samples_max=None,
    n_unq_samples_min=None,
    n_unq_samples_max=None,
    use_warm_start_probe=False,
):
    """Resolve ELPH VMC sampling knobs from overrides and warm-start support."""
    fallback = _dimension_based_elph_vmc_sampling(coupled_dimension)
    physical_unique_limit = fallback["physical_unique_limit"]
    probe_n_samples = fallback["n_samples"] if n_samples is None else int(n_samples)
    probe_unique = None
    if use_warm_start_probe:
        states, counts, probs, log_psi = wavefunction.sample(probe_n_samples)
        probe_unique = int(len(states))
        del states, counts, probs, log_psi
        print(
            "ELPH VMC warm-start sampling probe: "
            f"samples={probe_n_samples}, unique={probe_unique}.",
            flush=True,
        )

    if probe_unique is None:
        default_unique_min = fallback["n_unq_samples_min"]
        default_unique_max = fallback["n_unq_samples_max"]
    else:
        dimension_floor = fallback["n_unq_samples_min"]
        default_unique_min = int(
            min(
                physical_unique_limit,
                5000,
                max(dimension_floor, math.floor(0.75 * probe_unique)),
            )
        )
        default_unique_max = int(
            max(
                default_unique_min,
                min(
                    physical_unique_limit,
                    5000,
                    max(2 * probe_unique, 2 * default_unique_min),
                ),
            )
        )

    requested_unique_min = (
        default_unique_min if n_unq_samples_min is None else int(n_unq_samples_min)
    )
    requested_unique_max = (
        default_unique_max if n_unq_samples_max is None else int(n_unq_samples_max)
    )
    resolved_unique_min = int(min(physical_unique_limit, requested_unique_min))
    resolved_unique_max = int(min(physical_unique_limit, requested_unique_max))
    if resolved_unique_max < resolved_unique_min:
        resolved_unique_min = resolved_unique_max
    resolved_n_samples = fallback["n_samples"] if n_samples is None else int(n_samples)
    resolved_n_samples_max = (
        int(min(10 * resolved_n_samples, 20 * physical_unique_limit, 200000))
        if n_samples_max is None
        else int(n_samples_max)
    )
    debug_sample_cap = bool(resolved_n_samples_max < resolved_n_samples)
    if debug_sample_cap:
        resolved_n_samples = resolved_n_samples_max
    return {
        "n_samples": resolved_n_samples,
        "n_samples_max": resolved_n_samples_max,
        "n_unq_samples_min": resolved_unique_min,
        "n_unq_samples_max": resolved_unique_max,
        "probe_n_samples": int(probe_n_samples),
        "probe_unique": probe_unique,
        "used_warm_start_probe": bool(use_warm_start_probe),
        "physical_unique_limit": physical_unique_limit,
        "dimension_unique_floor": fallback["n_unq_samples_min"],
        "debug_sample_cap": debug_sample_cap,
    }


def _sample_unique_probe(wavefunction, n_samples):
    """Return unique support size from a small NQS sampling probe."""
    if n_samples is None or int(n_samples) <= 0:
        return {"n_samples": 0, "unique": None}
    states, counts, probs, log_psi = wavefunction.sample(int(n_samples))
    unique = int(len(states))
    del states, counts, probs, log_psi
    return {"n_samples": int(n_samples), "unique": unique}


def _trainable_parameters(wavefunction):
    return [param for param in wavefunction.parameters() if param.requires_grad]


def _flatten_optional_grads(grads, params):
    pieces = []
    for grad, param in zip(grads, params):
        if grad is None:
            pieces.append(torch.zeros_like(param, dtype=torch.float64).reshape(-1))
        else:
            pieces.append(grad.detach().to(torch.float64).reshape(-1))
    return torch.cat(pieces).cpu().numpy()


def _apply_flat_update(params, update, lr):
    offset = 0
    with torch.no_grad():
        for param in params:
            size = param.numel()
            delta = torch.as_tensor(
                update[offset : offset + size].reshape(param.shape),
                dtype=param.dtype,
                device=param.device,
            )
            param.add_(-float(lr) * delta)
            offset += size


def _sampled_sr_step(opt, wavefunction, lr, damping, max_update_norm):
    """Take one sampled stochastic-reconfiguration step in NQS tangent space."""
    params = _trainable_parameters(wavefunction)
    states, counts, _, log_psi = wavefunction.sample(opt.n_samples)
    weights = counts.detach().cpu().numpy().astype(float)
    weights = weights / np.sum(weights)
    state_indices = wavefunction.hilbert.state2idx(states, use_restricted_idxs=False)
    psi_torch = torch.exp(torch.complex(log_psi[:, 0], log_psi[:, 1]))
    psi = psi_torch.detach().cpu().numpy().astype(np.complex128)
    sampled_hamiltonian = opt.pauli_hamiltonian.get_H(state_indices)
    local_energy = np.asarray(sampled_hamiltonian @ psi, dtype=np.complex128) / psi
    energy = np.sum(weights * local_energy)
    centered_energy = local_energy - energy

    derivative_rows = []
    for state in states:
        wavefunction.model.zero_grad(set_to_none=True)
        log_values = wavefunction.log_psi(state.reshape(1, -1))
        amp_grads = torch.autograd.grad(
            log_values[0, 0],
            params,
            retain_graph=True,
            allow_unused=True,
        )
        phase_grads = torch.autograd.grad(
            log_values[0, 1],
            params,
            retain_graph=False,
            allow_unused=True,
        )
        derivative_rows.append(
            _flatten_optional_grads(amp_grads, params)
            + 1j * _flatten_optional_grads(phase_grads, params)
        )
    operators = np.asarray(derivative_rows, dtype=np.complex128)
    mean_operator = np.sum(weights[:, None] * operators, axis=0)
    centered = operators - mean_operator[None, :]

    gram = (centered * weights[:, None]) @ centered.conj().T
    gram += float(damping) * np.eye(gram.shape[0], dtype=np.complex128)
    try:
        alpha = np.linalg.solve(gram, centered_energy)
    except np.linalg.LinAlgError:
        alpha = np.linalg.lstsq(gram, centered_energy, rcond=None)[0]
    # Parameters are real tensors, so use the real part of the complex update.
    update = 2.0 * np.real(centered.conj().T @ (weights * alpha))
    update_norm = float(np.linalg.norm(update))
    if np.isfinite(update_norm) and update_norm > float(max_update_norm):
        update *= float(max_update_norm) / update_norm
    _apply_flat_update(params, update, lr)

    local_energy_variance = float(
        np.sum(weights * (np.real(local_energy) - np.real(energy)) ** 2)
    )
    opt.n_steps += 1
    opt.n_epochs += 1
    opt.log[LogKey.E_LOC].append((opt.n_steps, float(np.real(energy))))
    opt.log[LogKey.E_LOC_VAR].append((opt.n_steps, local_energy_variance))
    opt.log[LogKey.N_UNIQUE_SAMP].append((opt.n_steps, int(len(states))))
    opt.log[LogKey.TIME].append((opt.n_steps, opt.run_time))
    return float(np.real(energy)), local_energy_variance, int(len(states)), update_norm


def _normalize_weighted_samples(values, weights, eps=1e-12):
    """Normalize sampled values in the weighted Monte Carlo metric."""
    norm = torch.sqrt(
        torch.sum(weights * torch.abs(values) ** 2).real.clamp_min(float(eps))
    )
    return values / norm, norm


def _sampled_generalized_eigh(hamiltonian, overlap, eps=1e-7):
    """Solve H c = E S c after pruning near-null sampled-overlap modes."""
    hamiltonian = 0.5 * (hamiltonian + hamiltonian.conj().T)
    overlap = 0.5 * (overlap + overlap.conj().T)
    evals_s, vecs_s = torch.linalg.eigh(overlap)
    cutoff = float(eps) * evals_s.max().real.clamp_min(1.0)
    keep = evals_s.real > cutoff
    if not bool(torch.any(keep).detach().cpu()):
        raise RuntimeError("sampled Krylov overlap matrix is numerically singular.")
    vecs_s = vecs_s[:, keep]
    evals_s = evals_s[keep].real
    inv_sqrt = vecs_s @ torch.diag(evals_s.rsqrt()).to(vecs_s.dtype) @ vecs_s.conj().T
    whitened_h = inv_sqrt @ hamiltonian @ inv_sqrt
    whitened_h = 0.5 * (whitened_h + whitened_h.conj().T)
    evals, vecs = torch.linalg.eigh(whitened_h)
    coeffs = inv_sqrt @ vecs
    for col in range(coeffs.shape[1]):
        coeff = coeffs[:, col]
        norm = torch.sqrt((coeff.conj() @ overlap @ coeff).real.clamp_min(1e-14))
        coeffs[:, col] = coeff / norm
    return evals.real, coeffs


def _sampled_hybrid_irl_target(
    wavefunction,
    ham_sp,
    n_samples,
    krylov_dim,
    overlap_eps,
    opt=None,
):
    """Build the lowest sampled Ritz target used by the hybrid IRL correction."""
    states, counts, _, log_psi = wavefunction.sample(int(n_samples))
    # A one-state sample cannot define a nontrivial Krylov subspace, and the
    # wavefunction API removes its singleton batch axis. Let the training loop
    # skip this recoverable IRL correction instead of entering distillation.
    if int(states.shape[0]) < 2:
        raise RuntimeError(
            "hybrid IRL correction requires at least two unique sampled states; "
            f"got {int(states.shape[0])}."
        )
    device = wavefunction.device
    weights = counts.to(dtype=torch.float64, device=device)
    weights = weights / weights.sum().clamp_min(torch.finfo(weights.dtype).tiny)

    log_psi = log_psi.detach()
    psi = torch.exp(torch.complex(log_psi[:, 0], log_psi[:, 1]))
    if ham_sp is None:
        if opt is None:
            raise RuntimeError("dynamic hybrid IRL target requires an optimizer.")
        # Large electronic sectors cannot materialize ham_sp; cache only the
        # sampled rows needed for this Ritz target.
        state_idxs = wavefunction.hilbert.state2idx(states, use_restricted_idxs=False)
        state_idxs = np.ravel(wavefunction.hilbert.to_idx_array(state_idxs))
        opt.pauli_hamiltonian.update_H(
            state_idxs,
            check_unseen=True,
            assume_unique=True,
        )
        sampled_h = opt.pauli_hamiltonian.get_H(state_idxs)
    else:
        restricted_idxs = wavefunction.hilbert.state2idx(states, use_restricted_idxs=True)
        restricted_idxs = np.ravel(wavefunction.hilbert.to_idx_array(restricted_idxs))
        sampled_h = ham_sp[restricted_idxs, :][:, restricted_idxs]
    h_psi = sampled_h @ psi.detach().cpu().numpy().astype(np.complex128)
    denominator = psi.detach().cpu().numpy().astype(np.complex128)
    denominator = np.where(np.abs(denominator) > 1e-300, denominator, 1e-300)
    eloc = torch.as_tensor(h_psi / denominator, dtype=torch.complex128, device=device)

    center = torch.sum(weights * eloc)
    scale = torch.sqrt(
        torch.sum(weights * torch.abs(eloc - center) ** 2).real
    ).clamp_min(1e-8)
    x = (eloc - center) / scale

    basis = []
    raw = torch.ones_like(x)
    for order in range(int(krylov_dim)):
        if order > 0:
            raw = raw * x
        vector = raw.clone()
        for previous in basis:
            coeff = torch.sum(weights * previous.conj() * vector)
            vector = vector - coeff * previous
        vector, norm = _normalize_weighted_samples(vector, weights)
        if float(norm.detach().cpu()) < 1e-8:
            break
        basis.append(vector)
    if len(basis) < 2:
        raise RuntimeError("sampled Krylov basis collapsed.")

    krylov_basis = torch.stack(basis, dim=1)
    weighted_basis = weights[:, None] * krylov_basis
    overlap = krylov_basis.conj().T @ weighted_basis
    projected_h = krylov_basis.conj().T @ (weights[:, None] * eloc[:, None] * krylov_basis)
    projected_h = 0.5 * (projected_h + projected_h.conj().T)
    evals, coeffs = _sampled_generalized_eigh(
        projected_h, overlap, eps=float(overlap_eps)
    )
    ratio = krylov_basis @ coeffs[:, 0]
    ratio = torch.where(
        torch.abs(ratio) > 1e-12,
        ratio,
        torch.full_like(ratio, 1e-12),
    )
    target_log_psi = torch.complex(log_psi[:, 0], log_psi[:, 1]) + torch.log(ratio)
    current_log_psi = torch.complex(log_psi[:, 0], log_psi[:, 1])
    target_log_psi = target_log_psi - (target_log_psi - current_log_psi).mean()
    return {
        "states": states.detach(),
        "target_log_psi": target_log_psi.detach(),
        "ritz_energy": float(evals[0].detach().cpu()),
        "distill_loss": np.nan,
        "krylov_rank": int(krylov_basis.shape[1]),
        "projected_evals": [float(value) for value in evals.detach().cpu().tolist()],
    }


def _distill_hybrid_irl_target(
    wavefunction,
    target,
    distill_steps,
    distill_lr,
    grad_clip,
):
    optimizer = torch.optim.Adam(wavefunction.parameters(), lr=float(distill_lr))
    states = target["states"].to(wavefunction.device)
    target_log_psi = target["target_log_psi"].to(wavefunction.device)
    final_loss = None
    for _ in range(int(distill_steps)):
        prediction = wavefunction.log_psi(states)
        prediction = torch.complex(prediction[:, 0], prediction[:, 1])
        delta = prediction - target_log_psi
        delta = delta - delta.mean()
        loss = torch.mean(torch.abs(delta) ** 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wavefunction.parameters(), float(grad_clip))
        optimizer.step()
        final_loss = loss.detach()
    return float(final_loss.detach().cpu()) if final_loss is not None else np.nan


def _run_hybrid_irl(
    opt,
    wavefunction,
    ham_sp,
    states_full,
    n_epochs,
    lr,
    output_freq,
    krylov_dim,
    krylov_every,
    krylov_overlap_eps,
    distill_steps,
    distill_lr,
    distill_grad_clip,
    track_best_local_energy=False,
    track_best_exact_energy=False,
    best_energy_window_steps=None,
    sample_adaptation_mode="legacy",
):
    """Run VMC steps with periodic sampled Krylov/Ritz distillation."""
    del lr
    sample_adaptation_mode = str(sample_adaptation_mode)
    if sample_adaptation_mode not in {"legacy", "stable"}:
        raise ValueError("sample_adaptation_mode must be 'legacy' or 'stable'.")
    total_epochs = int(n_epochs)
    if best_energy_window_steps is None:
        best_energy_start_step = opt.n_steps + 1
        opt.best_energy_window_steps = None
    else:
        best_energy_window_steps = max(1, int(best_energy_window_steps))
        best_energy_start_step = opt.n_steps + max(
            1, total_epochs - best_energy_window_steps + 1
        )
        opt.best_energy_window_steps = best_energy_window_steps
    opt.best_energy_window_start_step = int(best_energy_start_step)
    if track_best_local_energy:
        opt.best_local_energy = np.inf
        opt.best_local_energy_step = None
        opt.best_local_energy_state_dict = None
    if track_best_exact_energy:
        opt.best_exact_energy = np.inf
        opt.best_exact_energy_step = None
        opt.best_exact_energy_state_dict = None
    opt.irl_log = []
    print(
        "Training ELPH VMC with hybrid sampled Krylov/IRL: "
        f"epochs={total_epochs}, krylov_dim={int(krylov_dim)}, "
        f"krylov_every={int(krylov_every)}, distill_steps={int(distill_steps)}.",
        flush=True,
    )
    if best_energy_window_steps is not None:
        print(
            "ELPH VMC export best-energy tracking window: "
            f"last {best_energy_window_steps} steps "
            f"(eligible from step {best_energy_start_step}).",
            flush=True,
        )

    run_time_at_last_log = opt.run_time
    steps_at_last_log = opt.n_steps
    started = time.perf_counter()

    def sample_with_adaptation_legacy(last_action=0):
        action = 0
        try:
            sampled = wavefunction.sample(
                opt.n_samples,
                max_batch_size=opt.n_unq_samples_max,
            )
            states, counts, probs, log_psi = sampled
            n_unique, completed = len(states), True
        except MaxBatchSizeExceededError:
            n_unique, completed = opt.n_unq_samples_max + 1, False
            action = -1
        if (
            ((opt.n_samples != opt.n_unq_samples_min) and (opt.n_samples != opt.n_samples_max))
            or not completed
        ):
            if n_unique < opt.n_unq_samples_min and last_action >= 0:
                action = 1
                opt.n_samples = int(min(opt.n_samples * 10, opt.n_samples_max))
                print(
                    f"\t...{n_unique} unique samples generated --> increasing "
                    f"batch size to {opt.n_samples / 1e6:.1f}M at epoch {opt.n_epochs}.",
                    flush=True,
                )
            elif n_unique > opt.n_unq_samples_max and last_action <= 0:
                action = -1
                opt.n_samples = int(max(opt.n_samples / 10, opt.n_unq_samples_min))
                print(
                    f"\t...{n_unique} unique samples generated --> decreasing "
                    f"batch size to {opt.n_samples / 1e6:.1f}M at epoch {opt.n_epochs}.",
                    flush=True,
                )
        if action != 0:
            if completed:
                log_psi = log_psi.detach()
                del states, counts, probs, log_psi
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return sample_with_adaptation_legacy(action)
        return states, counts, probs, log_psi

    def sample_with_adaptation_stable():
        try:
            sampled = wavefunction.sample(
                opt.n_samples,
                max_batch_size=opt.n_unq_samples_max,
            )
            states, counts, probs, log_psi = sampled
        except MaxBatchSizeExceededError:
            next_samples = int(max((int(opt.n_samples) + 1) // 2, 1))
            if next_samples == int(opt.n_samples):
                raise
            opt.n_samples = next_samples
            print(
                f"\t...>{opt.n_unq_samples_max} unique samples generated --> "
                f"decreasing batch size to {opt.n_samples} samples at epoch {opt.n_epochs}.",
                flush=True,
            )
            return wavefunction.sample(
                opt.n_samples,
                max_batch_size=opt.n_unq_samples_max,
            )

        n_unique = len(states)
        if n_unique >= opt.n_unq_samples_min:
            return states, counts, probs, log_psi

        next_samples = int(min(max(int(opt.n_samples) * 2, int(opt.n_samples) + 1),
                               opt.n_samples_max))
        if next_samples == int(opt.n_samples):
            return states, counts, probs, log_psi

        # Keep this completed low-unique sample as a differentiable fallback
        # if the bounded retry exceeds max_batch_size.
        retry_state = states, counts, probs, log_psi
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        opt.n_samples = next_samples
        print(
            f"\t...{n_unique} unique samples generated --> increasing "
            f"batch size to {opt.n_samples} samples at epoch {opt.n_epochs}.",
            flush=True,
        )
        try:
            return wavefunction.sample(
                opt.n_samples,
                max_batch_size=opt.n_unq_samples_max,
            )
        except MaxBatchSizeExceededError:
            opt.n_samples = int(max(opt.n_unq_samples_min, opt.n_samples // 2))
            print(
                f"\t...>{opt.n_unq_samples_max} unique samples generated --> "
                f"using previous completed sample and setting next batch size "
                f"to {opt.n_samples} samples at epoch {opt.n_epochs}.",
                flush=True,
            )
            return retry_state

    def sample_with_adaptation(last_action=0):
        if sample_adaptation_mode == "stable":
            return sample_with_adaptation_stable()
        return sample_with_adaptation_legacy(last_action)

    for _ in range(total_epochs):
        step_started = time.perf_counter()
        states, counts, _, log_psi = sample_with_adaptation()
        weights = counts.float() / counts.sum().float()
        weights = weights.to(log_psi.device)
        local_energy, local_energy_variance = opt._SGD_step(
            states,
            opt.hilbert.state2idx(states, use_restricted_idxs=False),
            log_psi,
            sample_weights=weights,
            n_samps=opt.n_samples * weights,
        )
        opt.n_steps += 1
        opt.n_epochs += 1
        opt.run_time += time.perf_counter() - step_started
        opt.log[LogKey.E_LOC].append((opt.n_steps, local_energy))
        opt.log[LogKey.E_LOC_VAR].append((opt.n_steps, local_energy_variance))
        opt.log[LogKey.N_UNIQUE_SAMP].append((opt.n_steps, len(weights)))
        opt.log[LogKey.TIME].append((opt.n_steps, opt.run_time))

        state_model = _state_dict_model(wavefunction.model)
        if (
            track_best_local_energy
            and opt.n_steps >= best_energy_start_step
            and np.isfinite(local_energy)
            and local_energy < opt.best_local_energy
        ):
            opt.best_local_energy = float(local_energy)
            opt.best_local_energy_step = int(opt.n_steps)
            opt.best_local_energy_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in state_model.state_dict().items()
            }
        irl_entry = {
            "step": int(opt.n_steps),
            "ritz_energy": np.nan,
            "distill_loss": np.nan,
            "krylov_rank": 0,
        }
        if int(krylov_every) > 0 and opt.n_epochs % int(krylov_every) == 0:
            try:
                target = _sampled_hybrid_irl_target(
                    wavefunction,
                    ham_sp,
                    opt.n_samples,
                    int(krylov_dim),
                    float(krylov_overlap_eps),
                    opt=opt,
                )
                distill_loss = _distill_hybrid_irl_target(
                    wavefunction,
                    target,
                    int(distill_steps),
                    float(distill_lr),
                    float(distill_grad_clip),
                )
                irl_entry.update(
                    {
                        "ritz_energy": float(target["ritz_energy"]),
                        "distill_loss": float(distill_loss),
                        "krylov_rank": int(target["krylov_rank"]),
                    }
                )
            except RuntimeError as exc:
                warnings.warn(
                    f"Hybrid IRL correction skipped at epoch {opt.n_epochs}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        opt.irl_log.append(irl_entry)
        if track_best_exact_energy:
            psi_snapshot = wavefunction.normalized_psi(states_full)
            exact_snapshot_energy = _state_energy(psi_snapshot, ham_sp)
            if (
                np.isfinite(exact_snapshot_energy)
                and opt.n_steps >= best_energy_start_step
                and exact_snapshot_energy < opt.best_exact_energy
            ):
                opt.best_exact_energy = float(exact_snapshot_energy)
                opt.best_exact_energy_step = int(opt.n_steps)
                opt.best_exact_energy_state_dict = {
                    key: value.detach().cpu().clone()
                    for key, value in state_model.state_dict().items()
                }

        if opt.n_epochs == 1 or opt.n_epochs % int(output_freq) == 0:
            opt.log[LogKey.E].append((opt.n_steps, None))
            recent = [x[1] for x in opt.log[LogKey.E_LOC][-min(int(output_freq), opt.n_epochs):]]
            mean_energy = float(np.mean(recent))
            err_energy = float(np.std(recent))
            elapsed = time.perf_counter() - started
            time_per_epoch = (opt.run_time - run_time_at_last_log) / max(1, int(output_freq))
            run_time_at_last_log = opt.run_time
            steps = opt.n_steps - steps_at_last_log
            steps_at_last_log = opt.n_steps
            print(
                f"Hybrid-IRL epoch {opt.n_epochs} ({steps} SGD steps, "
                f"{len(weights)} unq.): <E_loc>={mean_energy:.5f} +/- "
                f"{err_energy:.5f}, var(<E_loc>)={local_energy_variance:.5f}, "
                f"ritz={irl_entry['ritz_energy']:.5f}, "
                f"distill={irl_entry['distill_loss']:.3e}, "
                f"epoch time={time_per_epoch:.2f}s, elapsed={elapsed:.1f}s",
                flush=True,
            )
            started = time.perf_counter()


def _run_sampled_sr(
    opt,
    wavefunction,
    n_epochs,
    lr,
    damping,
    max_update_norm,
    output_freq,
):
    """Run sampled SR with the same log keys as PartialSamplingOptimizer."""
    print(
        "Training ELPH VMC with sampled stochastic reconfiguration: "
        f"epochs={int(n_epochs)}, damping={float(damping):.3e}, "
        f"max_update_norm={float(max_update_norm):.3e}.",
        flush=True,
    )
    started = time.perf_counter()
    for epoch in range(1, int(n_epochs) + 1):
        step_started = time.perf_counter()
        energy, variance, n_unique, update_norm = _sampled_sr_step(
            opt,
            wavefunction,
            lr,
            damping,
            max_update_norm,
        )
        opt.run_time += time.perf_counter() - step_started
        if epoch == 1 or epoch % int(output_freq) == 0:
            elapsed = time.perf_counter() - started
            print(
                f"Sampled-SR epoch {opt.n_epochs}: "
                f"E_loc={energy:.8f}, var={variance:.5e}, "
                f"unique={n_unique}, update_norm={update_norm:.3e}, "
                f"elapsed={elapsed:.3f} s",
                flush=True,
            )
            started = time.perf_counter()


def _configure_elph_vmc_sampler(
    wavefunction,
    hilbert,
    hamiltonian,
    qubit_hamiltonian,
    sampler,
    burn_in,
    thin,
    n_walkers,
    seed,
    transition_rule,
    sanitize_probabilities,
    phonon_widths,
):
    sampler = str(sampler)
    if sampler == "direct":
        wavefunction.connected_walker_sampler = None
    elif sampler == "connected":
        wavefunction.connected_walker_sampler = ConnectedWalkerSampler(
            hilbert,
            hamiltonian,
            burn_in=burn_in,
            thin=thin,
            seed=seed,
            transition_rule=transition_rule,
        )
        print(
            "ELPH VMC sampler: connected walker "
            f"(burn_in={int(burn_in)}, thin={int(thin)}, "
            f"transition_rule={transition_rule}).",
            flush=True,
        )
    elif sampler == "procedural-connected":
        wavefunction.connected_walker_sampler = ProceduralConnectedWalkerSampler(
            hilbert,
            qubit_hamiltonian,
            n_walkers=n_walkers,
            burn_in=burn_in,
            thin=thin,
            seed=seed,
            transition_rule=transition_rule,
            sanitize_probabilities=sanitize_probabilities,
        )
        print(
            "ELPH VMC sampler: procedural connected walker "
            f"(n_walkers={int(n_walkers)}, burn_in={int(burn_in)}, "
            f"thin={int(thin)}, transition_rule={transition_rule}, "
            f"sanitize_probabilities={bool(sanitize_probabilities)}).",
            flush=True,
        )
    elif sampler == "local-metropolis":
        wavefunction.connected_walker_sampler = LocalMetropolisElphSampler(
            hilbert,
            phonon_widths,
            n_walkers=n_walkers,
            burn_in=burn_in,
            thin=thin,
            seed=seed,
        )
        print(
            "ELPH VMC sampler: local Metropolis "
            f"(n_walkers={int(n_walkers)}, burn_in={int(burn_in)}, "
            f"thin={int(thin)}).",
            flush=True,
        )
    else:
        raise ValueError(
            "vmc_sampler must be one of 'direct', 'connected', "
            "'procedural-connected', or 'local-metropolis'."
        )


def _pauli_string_matrix(labels):
    matrix = np.array([[1.0]], dtype=np.complex128)
    for label in labels:
        matrix = np.kron(matrix, _PAULI_MATRICES[label])
    return matrix


def _matrix_to_qubit_operator(matrix, qubit_offset, atol=1e-12):
    matrix = np.asarray(matrix, dtype=np.complex128)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")
    dimension = matrix.shape[0]
    n_qubits = int(round(math.log2(dimension)))
    if 2**n_qubits != dimension:
        raise ValueError("local phonon dimension must be a power of two.")
    operator = QubitOperator()
    labels = ("I", "X", "Y", "Z")
    for paulis in product(labels, repeat=n_qubits):
        pauli_matrix = _pauli_string_matrix(paulis)
        coefficient = np.trace(pauli_matrix.conj().T @ matrix) / dimension
        if abs(coefficient) <= atol:
            continue
        term = tuple(
            (qubit_offset + index, label)
            for index, label in enumerate(paulis)
            if label != "I"
        )
        operator += QubitOperator(term, coefficient)
    return operator


def _shift_qubit_operator(operator, offset):
    shifted = QubitOperator()
    for term, coefficient in operator.terms.items():
        shifted += QubitOperator(
            tuple((index + offset, pauli) for index, pauli in term),
            coefficient,
        )
    return shifted


def _occupation_qubit_operator(index):
    return 0.5 * QubitOperator((), 1.0) - 0.5 * QubitOperator(((index, "Z"),), 1.0)


def _one_body_qubit_operator(coefficients, atol=1e-12):
    coefficients = np.asarray(coefficients, dtype=np.complex128)
    if coefficients.ndim != 2 or coefficients.shape[0] != coefficients.shape[1]:
        raise ValueError("one-body coupling coefficients must be a square matrix.")
    fermion_operator = FermionOperator()
    for p in range(coefficients.shape[0]):
        for q in range(coefficients.shape[1]):
            coefficient = coefficients[p, q]
            if abs(coefficient) > atol:
                fermion_operator += FermionOperator(((p, 1), (q, 0)), coefficient)
    return jordan_wigner(fermion_operator)


def _coupling_qubit_operators(couplings):
    couplings = np.asarray(couplings)
    if couplings.ndim == 1:
        couplings = couplings[:, None]
    if couplings.ndim == 2:
        return tuple(
            sum(
                (
                    couplings[spin_orbital, mode_index]
                    * _occupation_qubit_operator(spin_orbital)
                    for spin_orbital in range(couplings.shape[0])
                    if couplings[spin_orbital, mode_index] != 0
                ),
                QubitOperator(),
            )
            for mode_index in range(couplings.shape[1])
        )
    if couplings.ndim == 3:
        if couplings.shape[0] != couplings.shape[1]:
            raise ValueError("one-body couplings must be square in spin-orbital axes.")
        return tuple(
            _one_body_qubit_operator(couplings[:, :, mode_index])
            for mode_index in range(couplings.shape[2])
        )
    raise ValueError("couplings must be a 2D matrix or 3D one-body tensor.")


def _coupling_qubit_n_modes(couplings):
    couplings = np.asarray(couplings)
    if couplings.ndim == 1:
        return 1
    if couplings.ndim == 2:
        return couplings.shape[1]
    if couplings.ndim == 3:
        return couplings.shape[2]
    raise ValueError("couplings must be a 2D matrix or 3D one-body tensor.")


def _phonon_qubit_specs_from_encoders(phonon_cutoffs, phonon_encoders=None):
    if phonon_encoders is None:
        dimensions = tuple(int(cutoff) + 1 for cutoff in phonon_cutoffs)
        number_ops = [phonon_number(cutoff).toarray() for cutoff in phonon_cutoffs]
        displacement_ops = [
            phonon_displacement(cutoff).toarray() for cutoff in phonon_cutoffs
        ]
    else:
        dimensions = tuple(np.asarray(encoder).shape[1] for encoder in phonon_encoders)
        full_cutoffs = tuple(
            np.asarray(encoder).shape[0] - 1 for encoder in phonon_encoders
        )
        number_ops = [
            _encoded_local_operator(phonon_number(cutoff), encoder).toarray()
            for cutoff, encoder in zip(full_cutoffs, phonon_encoders)
        ]
        displacement_ops = [
            _encoded_local_operator(
                phonon_displacement(cutoff), encoder
            ).toarray()
            for cutoff, encoder in zip(full_cutoffs, phonon_encoders)
        ]
    widths = []
    for dimension in dimensions:
        width = int(round(math.log2(int(dimension))))
        if 2**width != int(dimension):
            raise ValueError(
                "ELPH VMC backend requires power-of-two retained phonon levels."
            )
        widths.append(width)
    return tuple(dimensions), tuple(widths), number_ops, displacement_ops


def build_elph_vmc_qubit_hamiltonian(
    electronic_qubit_hamiltonian,
    couplings,
    phonon_frequencies,
    phonon_cutoffs,
    n_electronic_qubits,
    phonon_encoders=None,
):
    """Build an ELPH QubitOperator with appended phonon qubits."""
    dimensions, widths, number_ops, displacement_ops = (
        _phonon_qubit_specs_from_encoders(
            phonon_cutoffs, phonon_encoders=phonon_encoders
        )
    )
    del dimensions
    couplings = np.asarray(couplings)
    frequencies = np.asarray(phonon_frequencies, dtype=float).reshape(-1)
    if _coupling_qubit_n_modes(couplings) != len(widths):
        raise ValueError("couplings and phonon_frequencies must match modes.")
    if frequencies.size != len(widths):
        raise ValueError("phonon_frequencies must include one value per mode.")
    coupling_operators = _coupling_qubit_operators(couplings)
    operator = QubitOperator()
    operator += electronic_qubit_hamiltonian
    offset = int(n_electronic_qubits)
    for mode_index, width in enumerate(widths):
        number = _matrix_to_qubit_operator(number_ops[mode_index], offset)
        displacement = _matrix_to_qubit_operator(displacement_ops[mode_index], offset)
        if frequencies[mode_index] != 0:
            operator += float(frequencies[mode_index]) * number
        operator += coupling_operators[mode_index] * displacement
        offset += width
    return operator, widths


def _lift_electronic_sparse_operator_to_hilbert(operator, hilbert):
    operator = sp.coo_matrix(operator, dtype=np.complex128)
    electronic_by_phonon = {}
    for row, (electronic_index, phonon_index) in enumerate(
        zip(hilbert.electronic_indices, hilbert.phonon_indices)
    ):
        electronic_by_phonon[(int(phonon_index), int(electronic_index))] = row
    rows = []
    cols = []
    data = []
    for electronic_row, electronic_col, value in zip(
        operator.row, operator.col, operator.data
    ):
        for phonon_index in np.unique(hilbert.phonon_indices):
            row = electronic_by_phonon[(int(phonon_index), int(electronic_row))]
            col = electronic_by_phonon[(int(phonon_index), int(electronic_col))]
            rows.append(row)
            cols.append(col)
            data.append(value)
    return sp.csr_matrix(
        (data, (rows, cols)),
        shape=(hilbert.size, hilbert.size),
        dtype=np.complex128,
    )


def _real_scalar(value):
    value = np.asarray(value)
    if value.size == 0:
        return np.nan
    return float(np.real(value.reshape(-1)[0]))


def _save_elph_vmc_training_curve(dataset_dir, data_name, opt, artifact_variant):
    """Save sampled VMC ELPH-NQS training history as CSV and plot files."""
    local_energy_log = list(opt.log.get(LogKey.E_LOC, []))
    if not local_energy_log:
        return {}

    variance_by_step = {
        int(step): _real_scalar(value)
        for step, value in opt.log.get(LogKey.E_LOC_VAR, [])
    }
    unique_by_step = {
        int(step): _real_scalar(value)
        for step, value in opt.log.get(LogKey.N_UNIQUE_SAMP, [])
    }
    time_by_step = {
        int(step): _real_scalar(value)
        for step, value in opt.log.get(LogKey.TIME, [])
    }
    exact_by_step = {
        int(step): _real_scalar(value)
        for step, value in opt.log.get(LogKey.E, [])
        if value is not None
    }
    irl_by_step = {
        int(entry.get("step", -1)): entry
        for entry in getattr(opt, "irl_log", [])
    }

    csv_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(
            data_name, "training_history.csv", variant=artifact_variant
        ),
    )
    with open(csv_path, "w") as handle:
        handle.write(
            "epoch,step,local_energy,local_energy_variance,"
            "n_unique_samples,time_s,exact_energy,"
            "ritz_energy,distill_loss,krylov_rank\n"
        )
        for epoch, (step, local_energy) in enumerate(local_energy_log, start=1):
            step = int(step)
            exact_energy = exact_by_step.get(step, np.nan)
            irl_entry = irl_by_step.get(step, {})
            handle.write(
                f"{epoch},{step},{_real_scalar(local_energy):.16e},"
                f"{variance_by_step.get(step, np.nan):.16e},"
                f"{unique_by_step.get(step, np.nan):.16e},"
                f"{time_by_step.get(step, np.nan):.16e},"
                f"{exact_energy:.16e},"
                f"{float(irl_entry.get('ritz_energy', np.nan)):.16e},"
                f"{float(irl_entry.get('distill_loss', np.nan)):.16e},"
                f"{int(irl_entry.get('krylov_rank', 0))}\n"
            )

    import matplotlib.pyplot as plt

    epochs = np.arange(1, len(local_energy_log) + 1)
    local_energies = np.asarray(
        [_real_scalar(value) for _, value in local_energy_log], dtype=float
    )
    png_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(
            data_name, "training_curve.png", variant=artifact_variant
        ),
    )
    pdf_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(
            data_name, "training_curve.pdf", variant=artifact_variant
        ),
    )
    fig, axis = plt.subplots()
    axis.plot(epochs, local_energies)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Sampled local energy (Hartree)")
    axis.set_title(f"{data_name} ELPH-VMC-NQS training")
    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return {
        "training_history": csv_path,
        "training_curve_png": png_path,
        "training_curve_pdf": pdf_path,
    }


def export_elph_vmc_nqs_artifacts(
    data_name,
    electronic_qubit_hamiltonian,
    electronic_dipoles,
    electronic_states,
    electronic_hamiltonian,
    electronic_sparse_dipoles,
    couplings,
    phonon_frequencies,
    phonon_cutoffs,
    path_root="./molecules",
    phonon_encoders=None,
    train_epochs=3000,
    lr=0.001,
    seed=0,
    hidden_size=(16,),
    n_samples=None,
    n_samples_max=None,
    n_unq_samples_min=None,
    n_unq_samples_max=None,
    output_freq=50,
    max_export_dimension=1000000000,
    artifact_variant="qphonon_vmc",
    electronic_initial_state=None,
    init_epochs=0,
    phonon_nqs_parameterization="qubit",
    exact_init_epochs=0,
    phonon_vacuum_strategy="physical",
    init_loss_mode="normalized_state",
    vmc_optimizer="adam",
    sr_damping=1e-3,
    sr_max_update_norm=10.0,
    irl_krylov_dim=6,
    irl_krylov_every=10,
    irl_overlap_eps=1e-7,
    irl_distill_steps=30,
    irl_distill_lr=5e-4,
    irl_distill_grad_clip=10.0,
    vmc_sampler="direct",
    vmc_sampler_burn_in=100,
    vmc_sampler_thin=1,
    vmc_sampler_n_walkers=1024,
    vmc_sampler_transition_rule="psi-ratio",
    vmc_sampler_sanitize_probabilities=True,
    torch_compile=False,
    torch_compile_mode="default",
    training_device="auto",
    compute_exact_diagnostics=False,
    export_frame_policy="best_sampled_local_energy_last_1000",
):
    """Train ELPH-NQS with VMC sampling and export MKCT-compatible artifacts."""
    if vmc_optimizer not in {"adam", "amsgrad", "sampled-sr", "hybrid-irl"}:
        raise ValueError(
            "vmc_optimizer must be one of 'adam', 'amsgrad', 'sampled-sr', "
            "or 'hybrid-irl'."
        )
    if vmc_sampler not in {
        "direct",
        "connected",
        "procedural-connected",
        "local-metropolis",
    }:
        raise ValueError(
            "vmc_sampler must be one of 'direct', 'connected', "
            "'procedural-connected', or 'local-metropolis'."
        )
    valid_export_frame_policies = {"final", "best_sampled_local_energy_last_1000"}
    if export_frame_policy not in valid_export_frame_policies:
        raise ValueError(
            "export_frame_policy must be one of: "
            f"{', '.join(sorted(valid_export_frame_policies))}."
        )
    resolved_training_device = _resolve_torch_training_device(training_device)
    valid_parameterizations = {"qubit", "modewise", "naqs-joint-correction"}
    if phonon_nqs_parameterization not in valid_parameterizations:
        raise ValueError(
            "phonon_nqs_parameterization must be one of: "
            f"{', '.join(sorted(valid_parameterizations))}."
        )
    dataset_dir = os.path.join(path_root, str(data_name))
    dataset_dir_abs = os.path.abspath(dataset_dir)
    os.makedirs(dataset_dir_abs, exist_ok=True)
    electronic_states = np.asarray(electronic_states, dtype=np.int8)
    cutoffs = tuple(int(value) for value in np.atleast_1d(phonon_cutoffs))
    elph_qubit_hamiltonian, phonon_widths = build_elph_vmc_qubit_hamiltonian(
        electronic_qubit_hamiltonian,
        couplings,
        phonon_frequencies,
        cutoffs,
        electronic_states.shape[1],
        phonon_encoders=phonon_encoders,
    )
    n_phonon_qubits = int(sum(phonon_widths))
    hilbert = ElphQubitHilbert(electronic_states, n_phonon_qubits)
    physical_phonon_vacuum_amplitudes = _encoded_phonon_vacuum_amplitudes(
        hilbert.phonon_indices,
        phonon_widths,
        phonon_encoders,
    )
    warm_start_phonon_vacuum_amplitudes = _phonon_vacuum_amplitudes_by_strategy(
        hilbert.phonon_indices,
        phonon_widths,
        phonon_encoders,
        strategy=phonon_vacuum_strategy,
    )
    if hilbert.size > int(max_export_dimension):
        reason = (
            "ELPH VMC export requires full restricted-basis enumeration for MKCT; "
            f"dimension {hilbert.size} exceeds max_export_dimension."
        )
        print(f"WARNING: {reason} Skipping this ELPH VMC export.", flush=True)
        return ElphVMCTrainingResult(
            energy=np.nan,
            psi0=np.empty(0, dtype=np.complex128),
            history=(),
            training_elapsed_s=0.0,
            artifact_variant=artifact_variant,
            hamiltonian_path=None,
            dipoles_path=None,
            state_path=None,
            energy_path=None,
            sampling={
                "physical_unique_limit": int(hilbert.size),
                "max_export_dimension": int(max_export_dimension),
                "phonon_nqs_parameterization": str(phonon_nqs_parameterization),
                "phonon_vacuum_strategy": str(phonon_vacuum_strategy),
                "vmc_optimizer": str(vmc_optimizer),
                "vmc_sampler": str(vmc_sampler),
                "irl_krylov_dim": int(irl_krylov_dim),
                "irl_krylov_every": int(irl_krylov_every),
                "irl_overlap_eps": float(irl_overlap_eps),
                "irl_distill_steps": int(irl_distill_steps),
                "irl_distill_lr": float(irl_distill_lr),
                "irl_distill_grad_clip": float(irl_distill_grad_clip),
                "vmc_sampler_burn_in": int(vmc_sampler_burn_in),
                "vmc_sampler_thin": int(vmc_sampler_thin),
                "vmc_sampler_n_walkers": int(vmc_sampler_n_walkers),
                "vmc_sampler_transition_rule": str(vmc_sampler_transition_rule),
                "vmc_sampler_sanitize_probabilities": bool(
                    vmc_sampler_sanitize_probabilities
                ),
                "torch_compile": bool(torch_compile),
                "torch_compile_mode": str(torch_compile_mode),
                "training_device": str(resolved_training_device),
            },
            export_skipped=True,
            skip_reason=reason,
        )
    if phonon_nqs_parameterization == "qubit":
        wavefunction = ElphQubitWavefunction(
            hilbert,
            hidden_size=hidden_size,
            seed=seed,
            device=resolved_training_device,
        )
    elif phonon_nqs_parameterization == "modewise":
        wavefunction = ElphModewisePhononWavefunction(
            hilbert,
            phonon_widths,
            hidden_size=hidden_size,
            seed=seed,
            device=resolved_training_device,
        )
    elif phonon_nqs_parameterization == "naqs-joint-correction":
        wavefunction = ElphNAQSJointCorrectionWavefunction(
            hilbert,
            phonon_widths,
            hidden_size=hidden_size,
            seed=seed,
            device=resolved_training_device,
        )
    else:
        raise ValueError(
            "phonon_nqs_parameterization must be one of: "
            f"{', '.join(sorted(valid_parameterizations))}."
        )
    wavefunction.model = _torch_compile_model(
        wavefunction.model,
        enabled=torch_compile,
        mode=torch_compile_mode,
    )
    if init_loss_mode not in {"log_phase", "normalized_state"}:
        raise ValueError("init_loss_mode must be either 'log_phase' or 'normalized_state'.")
    print(f"ELPH VMC Torch training device: {resolved_training_device}.", flush=True)
    initial_sampling = _resolve_elph_vmc_sampling_after_warm_start(
        wavefunction,
        hilbert.size,
        n_samples=n_samples,
        n_samples_max=n_samples_max,
        n_unq_samples_min=n_unq_samples_min,
        n_unq_samples_max=n_unq_samples_max,
        use_warm_start_probe=False,
    )
    opt = PartialSamplingOptimizer(
        wavefunction=wavefunction,
        qubit_hamiltonian=elph_qubit_hamiltonian,
        qubit_dipole_series=list(electronic_dipoles),
        pre_compute_H=False,
        n_electrons=None,
        n_alpha_electrons=None,
        n_beta_electrons=None,
        n_fixed_electrons=None,
        n_excitations_max=None,
        normalise_psi=True,
        optimizer=torch.optim.Adam,
        # AMSGrad is the Adam variant used in the literature VMC update.
        optimizer_args={"lr": float(lr), "amsgrad": vmc_optimizer == "amsgrad"},
        save_loc=dataset_dir_abs,
        n_samples=int(initial_sampling["n_samples"]),
        n_samples_max=int(initial_sampling["n_samples_max"]),
        n_unq_samples_min=int(initial_sampling["n_unq_samples_min"]),
        n_unq_samples_max=int(initial_sampling["n_unq_samples_max"]),
        log_exact_energy=False,
    )
    states, state_idxs = hilbert.get_subspace(ret_states=True, ret_idxs=True)
    del state_idxs
    full_idxs = hilbert.restricted2full_basis_idxs
    opt.pauli_hamiltonian.update_H(full_idxs, check_unseen=True, assume_unique=True)
    opt.pauli_hamiltonian.freeze_H()
    ham_sp = opt.pauli_hamiltonian.get_restricted_H().tocsr()
    _configure_elph_vmc_sampler(
        wavefunction,
        hilbert,
        ham_sp,
        elph_qubit_hamiltonian,
        vmc_sampler,
        vmc_sampler_burn_in,
        vmc_sampler_thin,
        vmc_sampler_n_walkers,
        seed,
        vmc_sampler_transition_rule,
        vmc_sampler_sanitize_probabilities,
        phonon_widths,
    )
    exact_pretrain_state = None
    exact_pretrain_energy = None
    if int(exact_init_epochs) > 0:
        exact_pretrain_energy, exact_pretrain_state = exact_ground_state(ham_sp)
    target_state = None
    if electronic_initial_state is not None:
        target_state = _lift_electronic_state_to_qubit_hilbert(
            electronic_initial_state,
            hilbert.electronic_indices,
            hilbert.phonon_indices,
            phonon_vacuum_amplitudes=warm_start_phonon_vacuum_amplitudes,
        )
        physical_target_weight = _physical_phonon_vacuum_weight(
            target_state,
            hilbert.electronic_indices,
            hilbert.phonon_indices,
            physical_phonon_vacuum_amplitudes,
        )
        # This is the actual variational energy of the selected lifted warm start.
        print(
            "ELPH VMC lifted electronic warm-start target: "
            f"E={_state_energy(target_state, ham_sp):.12f}, "
            f"phonon_vacuum_strategy={phonon_vacuum_strategy}, "
            f"physical_phonon_vacuum_weight={physical_target_weight:.8f}.",
            flush=True,
        )
    if electronic_initial_state is not None and int(init_epochs) > 0:
        _pretrain_vmc_from_electronic_state(
            wavefunction,
            states,
            hilbert.electronic_indices,
            hilbert.phonon_indices,
            electronic_initial_state,
            warm_start_phonon_vacuum_amplitudes,
            init_epochs,
            lr,
            output_freq,
            (
                "the physical encoded phonon vacuum"
                if phonon_vacuum_strategy == "physical"
                else "the legacy encoded label-0 phonon sector"
            ),
            loss_mode=init_loss_mode,
        )
    if exact_pretrain_state is not None:
        print(
            "ELPH VMC exact encoded pretraining target: "
            f"E={float(exact_pretrain_energy):.12f}.",
            flush=True,
        )
        _pretrain_vmc_to_state(
            wavefunction,
            states,
            exact_pretrain_state,
            exact_init_epochs,
            lr,
            output_freq,
            "the exact encoded electron-phonon ground state",
            loss_mode="normalized_state",
        )
    report_target_state = (
        exact_pretrain_state if exact_pretrain_state is not None else target_state
    )
    report_target_label = (
        "exact_encoded_ground"
        if exact_pretrain_state is not None
        else "electronic_phonon_vacuum"
    )
    if report_target_state is not None:
        warm_state = wavefunction.normalized_psi(states)
        fidelity = abs(np.vdot(report_target_state, warm_state)) ** 2
        vacuum_weight = float(
            _physical_phonon_vacuum_weight(
                warm_state,
                hilbert.electronic_indices,
                hilbert.phonon_indices,
                physical_phonon_vacuum_amplitudes,
            )
        )
        print(
            "ELPH VMC state before energy optimization: "
            f"E={_state_energy(warm_state, ham_sp):.12f}, "
            f"target={report_target_label}, "
            f"target_fidelity={fidelity:.8f}, "
            f"physical_phonon_vacuum_weight={vacuum_weight:.8f}.",
            flush=True,
        )
    resolved_sampling = _resolve_elph_vmc_sampling_after_warm_start(
        wavefunction,
        hilbert.size,
        n_samples=n_samples,
        n_samples_max=n_samples_max,
        n_unq_samples_min=n_unq_samples_min,
        n_unq_samples_max=n_unq_samples_max,
        use_warm_start_probe=(
            target_state is not None and int(init_epochs) > 0
        ),
    )
    resolved_sampling["phonon_nqs_parameterization"] = str(
        phonon_nqs_parameterization
    )
    resolved_sampling["exact_init_epochs"] = int(exact_init_epochs)
    resolved_sampling["phonon_vacuum_strategy"] = str(phonon_vacuum_strategy)
    resolved_sampling["init_loss_mode"] = str(init_loss_mode)
    resolved_sampling["vmc_optimizer"] = str(vmc_optimizer)
    resolved_sampling["sr_damping"] = float(sr_damping)
    resolved_sampling["sr_max_update_norm"] = float(sr_max_update_norm)
    resolved_sampling["irl_krylov_dim"] = int(irl_krylov_dim)
    resolved_sampling["irl_krylov_every"] = int(irl_krylov_every)
    resolved_sampling["irl_overlap_eps"] = float(irl_overlap_eps)
    resolved_sampling["irl_distill_steps"] = int(irl_distill_steps)
    resolved_sampling["irl_distill_lr"] = float(irl_distill_lr)
    resolved_sampling["irl_distill_grad_clip"] = float(irl_distill_grad_clip)
    resolved_sampling["vmc_sampler"] = str(vmc_sampler)
    resolved_sampling["vmc_sampler_burn_in"] = int(vmc_sampler_burn_in)
    resolved_sampling["vmc_sampler_thin"] = int(vmc_sampler_thin)
    resolved_sampling["vmc_sampler_n_walkers"] = int(vmc_sampler_n_walkers)
    resolved_sampling["vmc_sampler_transition_rule"] = str(vmc_sampler_transition_rule)
    resolved_sampling["vmc_sampler_sanitize_probabilities"] = bool(
        vmc_sampler_sanitize_probabilities
    )
    resolved_sampling["torch_compile"] = bool(torch_compile)
    resolved_sampling["torch_compile_mode"] = str(torch_compile_mode)
    resolved_sampling["training_device"] = str(resolved_training_device)
    opt.n_samples = int(resolved_sampling["n_samples"])
    opt.n_samples_max = int(resolved_sampling["n_samples_max"])
    opt.n_unq_samples_min = int(resolved_sampling["n_unq_samples_min"])
    opt.n_unq_samples_max = int(resolved_sampling["n_unq_samples_max"])
    print(
        "Resolved ELPH VMC sampling: "
        f"D={resolved_sampling['physical_unique_limit']}, "
        f"U_dim={resolved_sampling['dimension_unique_floor']}, "
        f"U_probe={resolved_sampling['probe_unique']}, "
        f"n_samples={opt.n_samples}, "
        f"n_samples_max={opt.n_samples_max}, "
        f"n_unq_samples_min={opt.n_unq_samples_min}, "
        f"n_unq_samples_max={opt.n_unq_samples_max}.",
        flush=True,
    )
    if resolved_sampling["debug_sample_cap"]:
        print(
            "ELPH VMC sampling cap is below the automatic initial sample count; "
            "using capped/debug sampling.",
            flush=True,
        )
    started = time.perf_counter()
    if int(train_epochs) > 0:
        if vmc_optimizer in {"adam", "amsgrad"}:
            opt.run(
                int(train_epochs),
                save_freq=None,
                save_final=False,
                output_freq=int(output_freq),
                track_best_local_energy=True,
                track_best_exact_energy=False,
            )
        elif vmc_optimizer == "sampled-sr":
            _run_sampled_sr(
                opt,
                wavefunction,
                int(train_epochs),
                float(lr),
                float(sr_damping),
                float(sr_max_update_norm),
                int(output_freq),
            )
        else:
            best_energy_window_steps = (
                1000
                if export_frame_policy == "best_sampled_local_energy_last_1000"
                else None
            )
            _run_hybrid_irl(
                opt,
                wavefunction,
                ham_sp,
                states,
                int(train_epochs),
                float(lr),
                int(output_freq),
                int(irl_krylov_dim),
                int(irl_krylov_every),
                float(irl_overlap_eps),
                int(irl_distill_steps),
                float(irl_distill_lr),
                float(irl_distill_grad_clip),
                track_best_local_energy=best_energy_window_steps is not None,
                track_best_exact_energy=False,
                best_energy_window_steps=best_energy_window_steps,
            )
    training_elapsed_s = time.perf_counter() - started
    print(
        f"ELPH VMC NQS training timing: elapsed={training_elapsed_s:.3f} s.",
        flush=True,
    )
    training_paths = _save_elph_vmc_training_curve(
        dataset_dir, data_name, opt, artifact_variant
    )
    if training_paths:
        print(
            "Saved ELPH VMC training history: "
            f"{training_paths['training_history']}; curves: "
            f"{training_paths['training_curve_png']}, "
            f"{training_paths['training_curve_pdf']}"
        )

    state_model = _state_dict_model(wavefunction.model)
    final_state_dict = {
        key: value.detach().cpu().clone()
        for key, value in state_model.state_dict().items()
    }
    final_psi0 = wavefunction.normalized_psi(states)
    final_energy = _state_energy(final_psi0, ham_sp)
    psi0 = final_psi0
    energy = final_energy
    resolved_sampling["export_frame_policy"] = str(export_frame_policy)
    resolved_sampling["export_frame_window_start_step"] = int(
        getattr(opt, "best_energy_window_start_step", 1)
    )
    resolved_sampling["export_frame_source"] = "final"
    resolved_sampling["export_frame_step"] = int(opt.n_steps)
    resolved_sampling["export_frame_sampled_E_loc"] = np.nan
    resolved_sampling["export_frame_exact_E"] = float(final_energy)
    resolved_sampling["final_exact_E"] = float(final_energy)
    best_state_dict = getattr(opt, "best_local_energy_state_dict", None)
    if (
        export_frame_policy == "best_sampled_local_energy_last_1000"
        and best_state_dict is not None
    ):
        state_model.load_state_dict(best_state_dict)
        psi0 = wavefunction.normalized_psi(states)
        energy = _state_energy(psi0, ham_sp)
        best_local_energy = getattr(opt, "best_local_energy", np.nan)
        best_step = getattr(opt, "best_local_energy_step", None)
        resolved_sampling["export_frame_source"] = "sampled_local_energy_window"
        resolved_sampling["export_frame_step"] = None if best_step is None else int(best_step)
        resolved_sampling["export_frame_sampled_E_loc"] = float(best_local_energy)
        resolved_sampling["export_frame_exact_E"] = float(energy)
        print(
            "ELPH VMC export selected best sampled-local-energy trajectory snapshot: "
            f"step={best_step}, "
            f"window_start={resolved_sampling['export_frame_window_start_step']}, "
            f"sampled_E_loc={best_local_energy:.12f}, "
            f"export_E={energy:.12f}."
        )
    else:
        state_model.load_state_dict(final_state_dict)
        print(
            "ELPH VMC export kept final trajectory snapshot: "
            f"final_step={opt.n_steps}, "
            f"final_E={final_energy:.12f}; "
            f"policy={export_frame_policy}."
        )
    export_probe = _sample_unique_probe(wavefunction, opt.n_samples)
    resolved_sampling["export_probe_n_samples"] = int(export_probe["n_samples"])
    resolved_sampling["export_probe_unique"] = export_probe["unique"]
    print(
        "ELPH VMC export sampling probe: "
        f"samples={resolved_sampling['export_probe_n_samples']}, "
        f"unique={resolved_sampling['export_probe_unique']}.",
        flush=True,
    )
    dipoles = [
        _lift_electronic_sparse_operator_to_hilbert(dipole, hilbert)
        for dipole in electronic_sparse_dipoles
    ]
    if compute_exact_diagnostics:
        diagnostics = _exact_state_quality_diagnostics(psi0, ham_sp, dipoles)
        print(
            "ELPH VMC exact-state diagnostics: "
            f"delta_E={diagnostics['delta_E']:.3e}, "
            f"variance={diagnostics['variance']:.3e}, "
            f"fidelity={diagnostics['fidelity']:.8f}, "
            "response_state_error_max="
            f"{diagnostics['response_state_error_max']:.3e}.",
            flush=True,
        )
    else:
        diagnostics = {
            "exact_state_diagnostics": False,
            "reason": "disabled to avoid exact diagonalization during ELPH VMC export",
            "nqs_energy": float(energy),
            "variance": _state_variance(psi0, ham_sp),
            "export_frame": {
                "policy": resolved_sampling["export_frame_policy"],
                "window_start_step": resolved_sampling["export_frame_window_start_step"],
                "source": resolved_sampling["export_frame_source"],
                "step": resolved_sampling["export_frame_step"],
                "sampled_E_loc": resolved_sampling["export_frame_sampled_E_loc"],
                "export_E": resolved_sampling["export_frame_exact_E"],
            },
        }
        print(
            "ELPH VMC exact-state diagnostics skipped; "
            f"nqs_energy={diagnostics['nqs_energy']:.12f}, "
            f"variance={diagnostics['variance']:.3e}.",
            flush=True,
        )

    hamiltonian_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(data_name, "ham_sp.pkl", variant=artifact_variant),
    )
    dipoles_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(data_name, "dip_sp_XYZ.pkl", variant=artifact_variant),
    )
    state_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(data_name, "psi0.npy", variant=artifact_variant),
    )
    energy_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(
            data_name, "e_gs_HSC_NOM.npy", variant=artifact_variant
        ),
    )
    with open(hamiltonian_path, "wb") as handle:
        pickle.dump(ham_sp, handle)
    with open(dipoles_path, "wb") as handle:
        pickle.dump(dipoles, handle)
    np.save(state_path, psi0)
    np.save(energy_path, np.asarray([energy, np.nan, 0], dtype=np.complex128))
    diagnostics_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(
            data_name, "state_diagnostics.json", variant=artifact_variant
        ),
    )
    with open(diagnostics_path, "w") as handle:
        json.dump(diagnostics, handle, indent=2, sort_keys=True)
    return ElphVMCTrainingResult(
        energy=energy,
        psi0=psi0,
        history=tuple(value for _, value in opt.log.get(LogKey.E, [])),
        training_elapsed_s=float(training_elapsed_s),
        artifact_variant=artifact_variant,
        hamiltonian_path=hamiltonian_path,
        dipoles_path=dipoles_path,
        state_path=state_path,
        energy_path=energy_path,
        training_history_path=training_paths.get("training_history"),
        training_curve_png_path=training_paths.get("training_curve_png"),
        training_curve_pdf_path=training_paths.get("training_curve_pdf"),
        sampling=resolved_sampling,
        diagnostics=diagnostics,
    )
