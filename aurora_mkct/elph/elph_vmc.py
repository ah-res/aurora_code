"""VMC-backed electron-phonon NQS helpers with phonon qubit labels."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
import os
import pickle
import time

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

from aurora_mkct.elph.elph_nqs import (
    MixedRadixAutoregressiveNQS,
    MixedRadixVariable,
    ProductElectronPhononBasis,
    _encoded_local_operator,
    phonon_basis,
    phonon_displacement,
    phonon_number,
)
from aurora_mkct.filenames import elph_nqs_artifact_name
from aurora_mkct.nqs.optimizer.energy import PartialSamplingOptimizer
from aurora_mkct.nqs.optimizer.utils import LogKey
from aurora_mkct.nqs.utils.hilbert import Encoding
from aurora_mkct.ops import QubitOperator


_PAULI_MATRICES = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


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

    def __init__(self, hilbert, hidden_size=(16,), seed=0):
        self.hilbert = hilbert
        variables = [
            MixedRadixVariable("qubit", 2, f"q{index}")
            for index in range(hilbert.N)
        ]
        self.model = MixedRadixAutoregressiveNQS(
            variables, hidden_size=hidden_size, seed=seed
        ).double()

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
        torch.save({"model:state_dict": self.model.state_dict()}, fname)
        if not quiet:
            print(f"Saved ELPH VMC wavefunction model to {fname}.")
        return fname

    def load(self, fname):
        checkpoint = torch.load(fname, map_location="cpu", weights_only=False)
        self.model.load_state_dict(checkpoint["model:state_dict"])

    def _labels(self, states):
        states = torch.as_tensor(states, dtype=torch.long)
        if self.hilbert.encoding == Encoding.SIGNED:
            states = (states > 0).long()
        return states

    def log_psi(self, states, ret_complex=False):
        log_amplitude, phase = self.model.log_psi(self._labels(states))
        if ret_complex:
            values = (log_amplitude.detach().numpy() + 1j * phase.detach().numpy())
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
        basis = self.hilbert.basis_states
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


def _pretrain_vmc_from_electronic_state(
    wavefunction,
    states,
    electronic_indices,
    phonon_indices,
    electronic_initial_state,
    n_epochs,
    lr,
    output_freq,
):
    """Warm-start ELPH VMC from |electronic NQS> tensor |phonon vacuum>."""
    electronic_initial_state = np.asarray(
        electronic_initial_state, dtype=np.complex128
    ).reshape(-1)
    if electronic_initial_state.size <= np.max(electronic_indices):
        raise ValueError("electronic_initial_state is too small for ELPH basis.")
    electronic_norm = np.linalg.norm(electronic_initial_state)
    if not np.isfinite(electronic_norm) or electronic_norm == 0.0:
        raise ValueError("electronic_initial_state has zero or invalid norm.")
    electronic_initial_state = electronic_initial_state / electronic_norm

    target = np.zeros(electronic_indices.size, dtype=np.complex128)
    vacuum_mask = phonon_indices == 0
    target[vacuum_mask] = electronic_initial_state[electronic_indices[vacuum_mask]]
    target_norm = np.linalg.norm(target)
    if not np.isfinite(target_norm) or target_norm == 0.0:
        raise ValueError("lifted ELPH VMC initial state has zero or invalid norm.")
    target = target / target_norm

    floor = 1e-12
    target_log_amp = torch.as_tensor(
        np.log(np.maximum(np.abs(target), floor)), dtype=torch.float64
    )
    target_phase = torch.as_tensor(np.angle(target), dtype=torch.float64)
    phase_mask = torch.as_tensor(np.abs(target) > floor, dtype=torch.bool)
    optimizer = torch.optim.Adam(wavefunction.parameters(), lr=float(lr))
    states = torch.as_tensor(states, dtype=wavefunction.hilbert._state_torch_dtype)
    batches = torch.arange(states.shape[0]).chunk(max(1, (states.shape[0] - 1) // 50000 + 1))
    print(
        "Warm-starting ELPH VMC from electronic NQS lifted into the phonon vacuum "
        f"for {int(n_epochs)} epochs."
    )
    started = time.perf_counter()
    for epoch in range(1, int(n_epochs) + 1):
        last_loss = None
        for batch in batches:
            optimizer.zero_grad()
            log_psi = wavefunction.log_psi(states[batch])
            loss = F.mse_loss(log_psi[:, 0], target_log_amp[batch])
            batch_phase_mask = phase_mask[batch]
            if torch.any(batch_phase_mask):
                phase_error = torch.sin(
                    log_psi[batch_phase_mask, 1] - target_phase[batch][batch_phase_mask]
                )
                loss = loss + F.mse_loss(phase_error, torch.zeros_like(phase_error))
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


def _lift_electronic_state_to_qubit_hilbert(
    electronic_initial_state,
    electronic_indices,
    phonon_indices,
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

    target = np.zeros(electronic_indices.size, dtype=np.complex128)
    vacuum_mask = phonon_indices == 0
    target[vacuum_mask] = electronic_initial_state[electronic_indices[vacuum_mask]]
    target_norm = np.linalg.norm(target)
    if not np.isfinite(target_norm) or target_norm == 0.0:
        raise ValueError("lifted ELPH VMC initial state has zero or invalid norm.")
    return target / target_norm


def _state_energy(state, hamiltonian):
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    return float(np.real(np.vdot(state, hamiltonian @ state)))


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
    n_samples = int(min(50 * unique_target, 20000))
    return {
        "n_samples": n_samples,
        "n_samples_max": int(min(10 * n_samples, 20 * physical_unique_limit, 200000)),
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
    couplings = np.asarray(couplings, dtype=float)
    if couplings.ndim == 1:
        couplings = couplings[:, None]
    frequencies = np.asarray(phonon_frequencies, dtype=float).reshape(-1)
    if couplings.shape[1] != len(widths):
        raise ValueError("couplings and phonon_frequencies must match modes.")
    operator = QubitOperator()
    operator += electronic_qubit_hamiltonian
    offset = int(n_electronic_qubits)
    for mode_index, width in enumerate(widths):
        number = _matrix_to_qubit_operator(number_ops[mode_index], offset)
        displacement = _matrix_to_qubit_operator(displacement_ops[mode_index], offset)
        if frequencies[mode_index] != 0:
            operator += float(frequencies[mode_index]) * number
        for spin_orbital in range(couplings.shape[0]):
            coupling = couplings[spin_orbital, mode_index]
            if coupling != 0:
                operator += float(coupling) * (
                    _occupation_qubit_operator(spin_orbital) * displacement
                )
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

    csv_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(
            data_name, "training_history.csv", variant=artifact_variant
        ),
    )
    with open(csv_path, "w") as handle:
        handle.write(
            "epoch,step,local_energy,local_energy_variance,"
            "n_unique_samples,time_s,exact_energy\n"
        )
        for epoch, (step, local_energy) in enumerate(local_energy_log, start=1):
            step = int(step)
            exact_energy = exact_by_step.get(step, np.nan)
            handle.write(
                f"{epoch},{step},{_real_scalar(local_energy):.16e},"
                f"{variance_by_step.get(step, np.nan):.16e},"
                f"{unique_by_step.get(step, np.nan):.16e},"
                f"{time_by_step.get(step, np.nan):.16e},"
                f"{exact_energy:.16e}\n"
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
    max_export_dimension=200000,
    artifact_variant="qphonon_vmc",
    electronic_initial_state=None,
    init_epochs=0,
):
    """Train ELPH-NQS with VMC sampling and export MKCT-compatible artifacts."""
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
            },
            export_skipped=True,
            skip_reason=reason,
        )
    wavefunction = ElphQubitWavefunction(hilbert, hidden_size=hidden_size, seed=seed)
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
        optimizer_args={"lr": float(lr)},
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
    target_state = None
    if electronic_initial_state is not None:
        target_state = _lift_electronic_state_to_qubit_hilbert(
            electronic_initial_state,
            hilbert.electronic_indices,
            hilbert.phonon_indices,
        )
        # This is the actual variational energy of |NQS_e> tensor |0_ph>.
        print(
            "ELPH VMC lifted electronic-vacuum target: "
            f"E={_state_energy(target_state, ham_sp):.12f}, "
            f"phonon_vacuum_weight=1.000000.",
            flush=True,
        )
    if electronic_initial_state is not None and int(init_epochs) > 0:
        _pretrain_vmc_from_electronic_state(
            wavefunction,
            states,
            hilbert.electronic_indices,
            hilbert.phonon_indices,
            electronic_initial_state,
            init_epochs,
            lr,
            output_freq,
        )
    if target_state is not None:
        warm_state = wavefunction.normalized_psi(states)
        fidelity = abs(np.vdot(target_state, warm_state)) ** 2
        vacuum_weight = float(
            np.sum(np.abs(warm_state[hilbert.phonon_indices == 0]) ** 2)
        )
        print(
            "ELPH VMC state before energy optimization: "
            f"E={_state_energy(warm_state, ham_sp):.12f}, "
            f"target_fidelity={fidelity:.8f}, "
            f"phonon_vacuum_weight={vacuum_weight:.8f}.",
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
        opt.run(
            int(train_epochs),
            save_freq=None,
            save_final=False,
            output_freq=int(output_freq),
            track_best_local_energy=True,
            track_best_exact_energy=hilbert.size <= 5000,
        )
    training_elapsed_s = time.perf_counter() - started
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

    final_state_dict = {
        key: value.detach().cpu().clone()
        for key, value in wavefunction.model.state_dict().items()
    }
    final_psi0 = wavefunction.normalized_psi(states)
    final_energy = _state_energy(final_psi0, ham_sp)
    psi0 = final_psi0
    energy = final_energy
    best_exact_state_dict = getattr(opt, "best_exact_energy_state_dict", None)
    if best_exact_state_dict is not None:
        best_exact_energy = getattr(opt, "best_exact_energy", np.nan)
        best_exact_step = getattr(opt, "best_exact_energy_step", None)
        wavefunction.model.load_state_dict(best_exact_state_dict)
        psi0 = wavefunction.normalized_psi(states)
        energy = _state_energy(psi0, ham_sp)
        print(
            "ELPH VMC export selected best enumerated trajectory snapshot: "
            f"step={best_exact_step}, "
            f"tracked_exact_E={best_exact_energy:.12f}, "
            f"export_exact_E={energy:.12f}."
        )
    best_state_dict = getattr(opt, "best_local_energy_state_dict", None)
    if best_exact_state_dict is None and best_state_dict is not None:
        wavefunction.model.load_state_dict(best_state_dict)
        best_psi0 = wavefunction.normalized_psi(states)
        best_energy = _state_energy(best_psi0, ham_sp)
        best_local_energy = getattr(opt, "best_local_energy", np.nan)
        best_step = getattr(opt, "best_local_energy_step", None)
        # Local-energy minima are stochastic, so accept a snapshot only when its exact variational energy improves.
        if best_energy <= final_energy:
            psi0 = best_psi0
            energy = best_energy
            print(
                "ELPH VMC export selected best sampled trajectory snapshot: "
                f"step={best_step}, "
                f"sampled_E_loc={best_local_energy:.12f}, "
                f"exact_E={best_energy:.12f}."
            )
        else:
            wavefunction.model.load_state_dict(final_state_dict)
            print(
                "ELPH VMC export kept final trajectory snapshot: "
                f"final_exact_E={final_energy:.12f}, "
                f"best_sampled_step={best_step}, "
                f"best_sampled_E_loc={best_local_energy:.12f}, "
                f"best_sampled_exact_E={best_energy:.12f}."
            )
    dipoles = [
        _lift_electronic_sparse_operator_to_hilbert(dipole, hilbert)
        for dipole in electronic_sparse_dipoles
    ]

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
    )
