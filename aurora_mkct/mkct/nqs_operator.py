"""Matrix-free electronic MKCT-NQS operators.

This module keeps the trained NQS state in the fixed-particle Hilbert basis but
applies Pauli Hamiltonian and dipole operators directly in chunks.  It avoids
the full ``update_H(...); get_restricted_H()`` export path that materializes a
large sparse Hamiltonian before CF-MKCT can run.
"""

from __future__ import annotations

import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from aurora_mkct.filenames import active_space_tag, basis_tag, nqs_tagged_stem
from aurora_mkct.nqs.network.network.activations import SoftmaxLogProbAmps
from aurora_mkct.nqs.network.network.base import InputEncoding, NadeMasking
from aurora_mkct.nqs.network.wavefunction import NAQSComplex_NADE_orbitals
from aurora_mkct.nqs.optimizer.energy import PartialSamplingOptimizer
from aurora_mkct.nqs.optimizer.hamiltonian import get_Hij_cy, popcount_parity
from aurora_mkct.nqs.utils.hilbert import Encoding, Hilbert
from aurora_mkct.nqs.utils.system import load_dipole_series, load_molecule


def _as_numpy(array):
    if torch.is_tensor(array):
        return array.detach().cpu().numpy()
    if type(array).__module__.startswith("cupy."):
        return array.get()
    return np.asarray(array)


def _cupy_module():
    try:
        import cupy as cp
    except ImportError as error:
        raise RuntimeError("CuPy matrix-free MKCT requested but cupy is not installed.") from error
    try:
        if cp.cuda.runtime.getDeviceCount() <= 0:
            raise RuntimeError("CuPy is installed but no CUDA device is visible.")
    except Exception as error:
        raise RuntimeError("CuPy CUDA runtime initialization failed.") from error
    return cp


def _cupy_popcount_parity(cp, array):
    x = array.astype(cp.uint64, copy=False)
    x = x ^ (x >> 32)
    x = x ^ (x >> 16)
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    x = x ^ (x >> 1)
    parity = (x & 1).astype(cp.int8, copy=False)
    return 1 - 2 * parity


def _batched_wavefunction_psi(wavefunction, states, batch_size, progress_label=None):
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise ValueError("psi_batch_size must be positive.")
    values = np.empty(len(states), dtype=np.complex128)
    n_batches = (len(states) + batch_size - 1) // batch_size
    progress_interval = max(1, n_batches // 20)
    started = time.perf_counter()
    if progress_label is not None:
        print(
            f"{progress_label}: evaluating {len(states)} states "
            f"in {n_batches} batches of up to {batch_size}.",
            flush=True,
        )
    with torch.no_grad():
        for batch_index, start in enumerate(range(0, len(states), batch_size), start=1):
            stop = min(start + batch_size, len(states))
            batch_values = wavefunction.psi(
                states[start:stop], ret_complex=True
            ).reshape(-1)
            values[start:stop] = batch_values
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if progress_label is not None and (
                batch_index == 1
                or batch_index == n_batches
                or batch_index % progress_interval == 0
            ):
                elapsed = time.perf_counter() - started
                print(
                    f"{progress_label}: completed {batch_index}/{n_batches} "
                    f"batches ({stop}/{len(states)} states) in {elapsed:.1f}s.",
                    flush=True,
                )
    return values


class MatrixFreePauliOperator:
    """Restricted-basis matrix-vector product from Pauli coupling metadata."""

    def __init__(
        self,
        pauli_hamiltonian,
        full_state_indices,
        *,
        kind="hamiltonian",
        dipole_index=None,
        chunk_size=4096,
        dtype=np.complex128,
        device="cpu",
    ):
        self.pauli_hamiltonian = pauli_hamiltonian
        self.full_state_indices = _as_numpy(full_state_indices).reshape(-1)
        self.kind = kind
        self.dipole_index = dipole_index
        self.chunk_size = int(chunk_size)
        self.dtype = np.dtype(dtype)
        self.device = str(device).lower()
        if self.device not in {"cpu", "cupy", "auto"}:
            raise ValueError("device must be 'cpu', 'cupy', or 'auto'.")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        self.shape = (self.full_state_indices.size, self.full_state_indices.size)

        if kind == "hamiltonian":
            self._xy = pauli_hamiltonian._unique_XY_sites_idx
            self._yz = pauli_hamiltonian._unique_YZ_sites_idx
            self._unique2all_xy = pauli_hamiltonian._unique2all_XY_sites_idx
            self._unique2all_yz = pauli_hamiltonian._unique2all_YZ_sites_idx
            self._couplings = pauli_hamiltonian.couplings
        elif kind == "dipole":
            if dipole_index is None:
                raise ValueError("dipole_index is required for dipole operators.")
            self._xy = pauli_hamiltonian._unique_XY_sites_idx_dip[dipole_index]
            self._yz = pauli_hamiltonian._unique_YZ_sites_idx_dip[dipole_index]
            self._unique2all_xy = pauli_hamiltonian._unique2all_XY_sites_idx_dip[
                dipole_index
            ]
            self._unique2all_yz = pauli_hamiltonian._unique2all_YZ_sites_idx_dip[
                dipole_index
            ]
            self._couplings = pauli_hamiltonian.couplings_dip[dipole_index]
        else:
            raise ValueError("kind must be 'hamiltonian' or 'dipole'.")

        self._xy = np.asarray(self._xy).reshape(-1)
        self._yz = np.asarray(self._yz).reshape(-1)
        self._unique2all_xy = np.asarray(self._unique2all_xy).reshape(-1)
        self._unique2all_yz = np.asarray(self._unique2all_yz).reshape(-1)
        self._couplings = np.asarray(self._couplings).reshape(-1)
        self._terms_by_xy = [
            np.where(self._unique2all_xy == xy_index)[0]
            for xy_index in range(len(self._xy))
        ]

        self._cp = None
        if self.device in {"cupy", "auto"}:
            try:
                self._prepare_cupy()
            except RuntimeError:
                if self.device == "cupy":
                    raise
                self.device = "cpu"

    def _prepare_cupy(self):
        cp = _cupy_module()
        self._cp = cp
        self.device = "cupy"
        self._gpu_full_state_indices = cp.asarray(self.full_state_indices)
        self._gpu_xy = cp.asarray(self._xy)
        self._gpu_yz = cp.asarray(self._yz)
        self._gpu_terms_by_xy = [
            (
                cp.asarray(self._unique2all_yz[terms], dtype=cp.int64),
                cp.asarray(self._couplings[terms], dtype=cp.float64),
            )
            for terms in self._terms_by_xy
        ]
        hilbert = self.pauli_hamiltonian.hilbert
        if not getattr(hilbert, "use_full2restricted_lut_arr", False):
            raise RuntimeError(
                "CuPy matrix-free MKCT requires an array full-to-restricted LUT."
            )
        self._gpu_full2restricted = cp.asarray(
            _as_numpy(hilbert.full2restricted_basis_idxs)
        )

    def __matmul__(self, vector):
        if self.device == "cupy":
            return self._matmul_cupy(vector)
        return self._matmul_cpu(vector)

    def _matmul_cpu(self, vector):
        vector = np.asarray(vector, dtype=self.dtype).reshape(-1)
        if vector.size != self.shape[1]:
            raise ValueError("vector dimension does not match operator.")
        output = np.zeros(self.shape[0], dtype=self.dtype)
        k_xy = len(self._xy)
        for start in range(0, self.shape[0], self.chunk_size):
            stop = min(start + self.chunk_size, self.shape[0])
            source_full = self.full_state_indices[start:stop]
            parity_bits = np.bitwise_and(source_full[:, None], self._yz[None, :])
            parities = popcount_parity(parity_bits)
            target_full = np.bitwise_xor(source_full[:, None], self._xy[None, :]).ravel()
            target_restricted = self.pauli_hamiltonian.hilbert.full2restricted_idx(
                target_full
            ).reshape(-1)
            physical = np.where(target_restricted >= 0)[0]
            if physical.size == 0:
                continue
            couplings = get_Hij_cy(
                source_full,
                self._xy,
                self._unique2all_xy,
                parities,
                self._unique2all_yz,
                self._couplings,
            ).reshape(-1)
            rows = start + physical // k_xy
            cols = target_restricted[physical]
            np.add.at(output, rows, couplings[physical] * vector[cols])
        return output

    def _matmul_cupy(self, vector):
        cp = self._cp
        vector = cp.asarray(vector, dtype=self.dtype).reshape(-1)
        if vector.size != self.shape[1]:
            raise ValueError("vector dimension does not match operator.")
        output = cp.zeros(self.shape[0], dtype=self.dtype)
        for start in range(0, self.shape[0], self.chunk_size):
            stop = min(start + self.chunk_size, self.shape[0])
            source_full = self._gpu_full_state_indices[start:stop]
            parity_bits = cp.bitwise_and(source_full[:, None], self._gpu_yz[None, :])
            parities = _cupy_popcount_parity(cp, parity_bits)
            chunk_out = cp.zeros(stop - start, dtype=self.dtype)
            for xy_value, (yz_terms, couplings) in zip(
                self._gpu_xy, self._gpu_terms_by_xy
            ):
                if yz_terms.size == 0:
                    continue
                target_full = cp.bitwise_xor(source_full, xy_value)
                target_restricted = self._gpu_full2restricted[target_full]
                valid = target_restricted >= 0
                if yz_terms.size == 1:
                    h_col = parities[:, yz_terms[0]].astype(cp.float64) * couplings[0]
                else:
                    h_col = parities[:, yz_terms].astype(cp.float64) @ couplings
                chunk_out[valid] += h_col[valid] * vector[target_restricted[valid]]
            output[start:stop] = chunk_out
        return output

    def matvec(self, vector):
        return self @ vector

    def rmatvec(self, vector):
        # Hamiltonian and dipole inputs are Hermitian in this workflow.
        return self @ vector


def build_matrix_free_nqs_mkct_data(
    molecule_fname,
    *,
    exp_name=None,
    hamiltonian_fname=None,
    qubit_ordering=-1,
    lr=1e-3,
    lr_lut=1e-3,
    n_samps=100000,
    n_samps_max=100000,
    n_unq_samps_min=1000,
    n_unq_samps_max=100000,
    n_lut=0,
    n_hid=64,
    n_layer=1,
    n_hid_phase=128,
    n_layer_phase=1,
    comb_amp_phase=False,
    use_amp_spin_sym=True,
    use_phase_spin_sym=False,
    aggregate_phase=False,
    use_restrictedH=True,
    restrict_to_ms=True,
    chunk_size=4096,
    matrix_free_device="cpu",
    psi_batch_size=50000,
    checkpoint_name=None,
    seed=-1,
    verbose=False,
):
    """Load a trained electronic NQS checkpoint as matrix-free MKCT inputs."""
    total_started = time.perf_counter()
    print(
        "Starting matrix-free MKCT-NQS data build: "
        f"molecule={molecule_fname}, exp_name={exp_name}, "
        f"matrix_free_device={matrix_free_device}, chunk_size={chunk_size}, "
        f"psi_batch_size={psi_batch_size}.",
        flush=True,
    )
    if seed >= 0:
        torch.manual_seed(seed)
        np.random.seed(seed)

    started = time.perf_counter()
    molecule, qubit_hamiltonian = load_molecule(
        molecule_fname, hamiltonian_fname=hamiltonian_fname, verbose=True
    )
    qubit_dipole_series = load_dipole_series(molecule_fname)
    if qubit_dipole_series == 0:
        raise ValueError("molecule has no dipole operators.")
    print(
        "Loaded molecule operators for matrix-free MKCT-NQS "
        f"in {time.perf_counter() - started:.1f}s.",
        flush=True,
    )

    n_alpha = molecule.get_n_alpha_electrons()
    n_beta = molecule.get_n_beta_electrons()
    m_s = np.abs(n_alpha - n_beta) // 2
    if (m_s != 0) and restrict_to_ms:
        use_amp_spin_sym = False

    n_occ = None
    if m_s == 0 or restrict_to_ms:
        hilbert = Hilbert.get(
            N=molecule.n_qubits,
            N_alpha=n_alpha,
            N_beta=n_beta,
            encoding=Encoding.SIGNED,
            make_basis=True,
            verbose=verbose,
        )
    else:
        n = n_alpha + n_beta
        n_alpha_values = n // 2 + np.arange(-m_s, m_s + 1, 1)
        n_beta_values = n // 2 + np.arange(m_s, -m_s - 1, -1)
        hilbert = Hilbert.get(
            N=molecule.n_qubits,
            N_alpha=n_alpha_values,
            N_beta=n_beta_values,
            encoding=Encoding.SIGNED,
            make_basis=True,
            verbose=verbose,
        )

    wavefunction_args = {
        "qubit_ordering": qubit_ordering,
        "masking": NadeMasking.PARTIAL,
        "num_lut": n_lut,
        "input_encoding": InputEncoding.BINARY,
        "amp_hidden_size": [n_hid] * n_layer,
        "amp_hidden_activation": nn.ReLU,
        "amp_bias": True,
        "phase_hidden_size": [n_hid_phase] * n_layer_phase,
        "phase_hidden_activation": nn.ReLU,
        "phase_bias": True,
        "combined_amp_phase_blocks": comb_amp_phase,
        "use_amp_spin_sym": use_amp_spin_sym,
        "use_phase_spin_sym": use_phase_spin_sym,
        "aggregate_phase": aggregate_phase,
        "amp_batch_norm": False,
        "phase_batch_norm": False,
        "batch_norm_momentum": 1,
        "amp_activation": SoftmaxLogProbAmps,
        "phase_activation": None,
    }
    if use_restrictedH:
        wavefunction_args["n_alpha_electrons"] = n_alpha
        wavefunction_args["n_beta_electrons"] = n_beta

    print(
        "Constructed restricted Hilbert basis for matrix-free MKCT-NQS: "
        f"size={hilbert.size}, qubits={molecule.n_qubits}.",
        flush=True,
    )

    started = time.perf_counter()
    wavefunction = NAQSComplex_NADE_orbitals(hilbert, **wavefunction_args)
    print(
        "Constructed NAQS wavefunction shell for matrix-free MKCT-NQS "
        f"in {time.perf_counter() - started:.1f}s.",
        flush=True,
    )
    if exp_name is None:
        exp_name = os.path.join("data", os.path.basename(os.path.normpath(molecule_fname)))

    opt = PartialSamplingOptimizer(
        n_samples=n_samps,
        n_samples_max=n_samps_max,
        n_unq_samples_min=n_unq_samps_min,
        n_unq_samples_max=n_unq_samps_max,
        wavefunction=wavefunction,
        qubit_hamiltonian=qubit_hamiltonian,
        qubit_dipole_series=qubit_dipole_series,
        pre_compute_H=False,
        n_electrons=molecule.n_electrons,
        n_alpha_electrons=molecule.get_n_alpha_electrons(),
        n_beta_electrons=molecule.get_n_beta_electrons(),
        n_fixed_electrons=n_occ,
        n_excitations_max=None,
        reweight_samples_by_psi=False,
        normalise_psi=True,
        normalize_grads=False,
        grad_clip_factor=None,
        grad_clip_memory_length=50,
        optimizer=torch.optim.Adam,
        optimizer_args=[
            {
                "lr": lr,
                "betas": (0.9, 0.99),
                "weight_decay": 0,
                "eps": 1e-15,
                "amsgrad": False,
            },
            {"lr": lr_lut},
        ],
        save_loc=exp_name,
        pauli_hamiltonian_fname=None,
        overwrite_pauli_hamiltonian=False,
        pauli_hamiltonian_dtype=np.float64,
        verbose=verbose,
    )
    run_name = (
        f"{basis_tag(molecule.basis)}_"
        f"{active_space_tag(molecule.active_electrons_setting, molecule.active_orbitals_setting)}"
    )
    if checkpoint_name is None:
        checkpoint_name = nqs_tagged_stem(f"energy_optimizer_{run_name}")
    opt.checkpoint_name = checkpoint_name
    print("\n----------Loading previous optimizer----------\n", flush=True)
    started = time.perf_counter()
    checkpoint_path = Path(exp_name) / f"{opt.checkpoint_name}.pth"
    legacy_path = Path(exp_name) / f"energy_optimizer_{run_name}.pth"
    if not checkpoint_path.is_file() and legacy_path.is_file():
        checkpoint_path = legacy_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing NQS checkpoint: {checkpoint_path}")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=wavefunction.device,
        weights_only=False,
    )
    wavefunction_path = Path(checkpoint["wavefunction:fname"])
    candidates = []
    if wavefunction_path.is_absolute():
        candidates.append(wavefunction_path)
    else:
        candidates.extend([
            Path.cwd() / wavefunction_path,
            checkpoint_path.parent / wavefunction_path.name,
            Path(exp_name) / wavefunction_path.name,
        ])
    for candidate in candidates:
        if candidate.is_file():
            wavefunction.load(str(candidate))
            break
    else:
        tried = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(
            "Missing NQS wavefunction checkpoint referenced by "
            f"{checkpoint_path}: {checkpoint['wavefunction:fname']}. "
            f"Tried: {tried}"
        )
    print(
        "Loaded matrix-free NQS checkpoint "
        f"{checkpoint_path} at epoch {checkpoint.get('n_epochs', 'unknown')} "
        f"in {time.perf_counter() - started:.1f}s.",
        flush=True,
    )

    started = time.perf_counter()
    print(
        "Building full restricted basis arrays for matrix-free MKCT-NQS.",
        flush=True,
    )
    states, state_indices = opt.hilbert.get_subspace(
        ret_states=True,
        ret_idxs=True,
        use_restricted_idxs=False,
        **opt.subspace_args,
    )
    print(
        "Built full restricted basis arrays for matrix-free MKCT-NQS: "
        f"{len(state_indices)} states in {time.perf_counter() - started:.1f}s.",
        flush=True,
    )
    psi0 = _batched_wavefunction_psi(
        opt.wavefunction,
        states,
        batch_size=psi_batch_size,
        progress_label="Matrix-free MKCT-NQS psi0",
    )
    psi0 = np.asarray(psi0, dtype=np.complex128).reshape(-1)
    psi0 /= np.linalg.norm(psi0)
    print("Normalized matrix-free MKCT-NQS psi0.", flush=True)

    started = time.perf_counter()
    print(
        "Constructing matrix-free Hamiltonian operator "
        f"on {matrix_free_device}.",
        flush=True,
    )
    hamiltonian = MatrixFreePauliOperator(
        opt.pauli_hamiltonian,
        state_indices,
        kind="hamiltonian",
        chunk_size=chunk_size,
        device=matrix_free_device,
    )
    print(
        "Constructed matrix-free Hamiltonian operator "
        f"in {time.perf_counter() - started:.1f}s.",
        flush=True,
    )
    started = time.perf_counter()
    print(
        f"Constructing {len(qubit_dipole_series)} matrix-free dipole operators "
        f"on {matrix_free_device}.",
        flush=True,
    )
    dipoles = [
        MatrixFreePauliOperator(
            opt.pauli_hamiltonian,
            state_indices,
            kind="dipole",
            dipole_index=index,
            chunk_size=chunk_size,
            device=matrix_free_device,
        )
        for index in range(len(qubit_dipole_series))
    ]
    print(
        "Constructed matrix-free dipole operators "
        f"in {time.perf_counter() - started:.1f}s.",
        flush=True,
    )
    started = time.perf_counter()
    print("Evaluating matrix-free NQS ground-state energy.", flush=True)
    energy = np.vdot(psi0, _as_numpy(hamiltonian @ psi0))
    print(
        "Finished matrix-free MKCT-NQS data build: "
        f"E0={float(np.real(energy)):.8f} Hartree, "
        f"energy_eval_time={time.perf_counter() - started:.1f}s, "
        f"total_time={time.perf_counter() - total_started:.1f}s.",
        flush=True,
    )
    return hamiltonian, dipoles, psi0, float(np.real(energy))
