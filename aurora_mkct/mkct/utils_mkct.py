"""Dataset-level helpers for frequency-domain MKCT spectra."""

import hashlib
import gc
import json
import os
import pickle
import re
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from aurora_mkct.elph import (
    ProductElectronPhononBasis,
    build_encoded_conventional_electron_phonon_hamiltonian,
    build_electron_phonon_hamiltonian,
    calculate_pyscf_eph_couplings_and_frequencies,
    exact_ground_state,
    export_elph_nqs_artifacts,
    export_elph_vmc_nqs_artifacts,
    lift_electronic_state_to_elph,
    load_active_space_states,
    parse_phonon_cutoffs,
    phonon_basis,
)
from aurora_mkct.filenames import elph_nqs_artifact_name, nqs_artifact_name
from aurora_mkct.mkct.mkctpy import CFMKCT, _cupy_sparse_modules


HARTREE_TO_EV = 27.211386245988
CUTOFF_START = 10
CUTOFF_STEP = 20


def _clear_accelerator_memory(context: str = "MKCT") -> dict[str, object]:
    """Release cached Torch/CuPy allocator blocks before memory-heavy MKCT work."""
    started = time.perf_counter()
    gc.collect()
    torch_info = None
    cupy_info = None
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated_before = int(torch.cuda.memory_allocated())
            reserved_before = int(torch.cuda.memory_reserved())
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except RuntimeError:
                pass
            torch.cuda.synchronize()
            torch_info = {
                "available": True,
                "allocated_before": allocated_before,
                "reserved_before": reserved_before,
                "allocated_after": int(torch.cuda.memory_allocated()),
                "reserved_after": int(torch.cuda.memory_reserved()),
            }
    except Exception as error:
        torch_info = {"available": False, "error": str(error)}

    try:
        import cupy as cp

        cp.cuda.Stream.null.synchronize()
        free_before, total = cp.cuda.runtime.memGetInfo()
        pool = cp.get_default_memory_pool()
        pinned_pool = cp.get_default_pinned_memory_pool()
        pool_used_before = int(pool.used_bytes())
        pool_total_before = int(pool.total_bytes())
        pool.free_all_blocks()
        pinned_pool.free_all_blocks()
        cp.cuda.Stream.null.synchronize()
        free_after, _ = cp.cuda.runtime.memGetInfo()
        cupy_info = {
            "available": True,
            "free_before": int(free_before),
            "free_after": int(free_after),
            "total": int(total),
            "pool_used_before": pool_used_before,
            "pool_total_before": pool_total_before,
            "pool_used_after": int(pool.used_bytes()),
            "pool_total_after": int(pool.total_bytes()),
        }
    except Exception as error:
        cupy_info = {"available": False, "error": str(error)}

    elapsed = time.perf_counter() - started
    print(
        "Cleared accelerator memory before/after "
        f"{context}: torch={torch_info is not None}, "
        f"cupy={cupy_info is not None}, elapsed={elapsed:.3f} s.",
        flush=True,
    )
    return {
        "context": context,
        "elapsed_s": float(elapsed),
        "torch": torch_info,
        "cupy": cupy_info,
    }


def _solve_sparse_ground_state(
    hamiltonian,
    *,
    backend: str = "cupy",
    v0=None,
    tol: float = 0.0,
    maxiter: int | None = None,
    label: str = "MKCT ground state",
):
    """Solve the lowest sparse eigenpair with CuPy when available."""
    backend = str(backend).lower()
    if backend not in {"scipy", "cupy", "auto"}:
        raise ValueError("ground-state backend must be 'scipy', 'cupy', or 'auto'.")
    hamiltonian = sp.csr_matrix(hamiltonian, dtype=np.complex128)
    if backend in {"cupy", "auto"}:
        try:
            cp, cupyx_sp, cupyx_spla = _cupy_sparse_modules()
            device_index = cp.cuda.runtime.getDevice()
            print(f"Solving {label} with CuPy/cupyx on cuda:{device_index}.")
            gpu_hamiltonian = cupyx_sp.csr_matrix(hamiltonian)
            gpu_v0 = None if v0 is None else cp.asarray(v0, dtype=cp.complex128)
            values, vectors = cupyx_spla.eigsh(
                gpu_hamiltonian,
                k=1,
                which="SA",
                v0=gpu_v0,
                tol=tol,
                maxiter=maxiter,
            )
            state = cp.asnumpy(vectors[:, 0])
            energy = cp.asnumpy(values)[0].item()
            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            return state, energy, "cupy"
        except RuntimeError as error:
            print(
                f"CuPy requested for {label} but unavailable; "
                f"fallback to SciPy/ARPACK: {error}"
            )
    print(f"Solving {label} with SciPy/ARPACK.")
    energies, states = spla.eigsh(
        hamiltonian,
        k=1,
        which="SA",
        v0=v0,
        tol=tol,
        maxiter=maxiter,
    )
    return states[:, 0], energies[0].item(), "scipy"


def _encoder_digest(phonon_encoders):
    """Return a short content hash identifying the encoded phonon basis."""
    digest = hashlib.sha256()
    for encoder in phonon_encoders:
        matrix = np.ascontiguousarray(np.asarray(encoder, dtype=np.complex128))
        digest.update(np.asarray(matrix.shape, dtype=np.int64).tobytes())
        digest.update(matrix.view(np.float64).tobytes())
    return digest.hexdigest()[:12]


def _coupling_n_modes(couplings):
    couplings = np.asarray(couplings)
    if couplings.ndim == 1:
        return 1
    if couplings.ndim == 2:
        return couplings.shape[1]
    if couplings.ndim == 3:
        return couplings.shape[2]
    raise ValueError("couplings must be a 2D matrix or 3D one-body tensor.")


def _existing_nqs_artifact(prefix, data_name, suffix, artifact_variant=None):
    """Prefer new _NQS artifact names while keeping old _NN caches readable."""
    path = os.path.join(
        os.path.dirname(prefix),
        nqs_artifact_name(data_name, suffix, variant=artifact_variant),
    )
    if artifact_variant is not None:
        return path
    if os.path.isfile(path):
        return path
    legacy_path = prefix + "_NN_" + suffix
    if os.path.isfile(legacy_path):
        return legacy_path
    return path


def _elph_nqs_encoder_variant_tag(use_qubit_phonon_nqs=False, phonon_encoders=None):
    """Return the ELPH-NQS cache/result variant for phonon encoding choices."""
    parts = []
    if use_qubit_phonon_nqs == "modewise":
        parts.append("mphonon")
    elif use_qubit_phonon_nqs:
        parts.append("qphonon")
    if phonon_encoders is not None:
        shapes = []
        for encoder in phonon_encoders:
            matrix = np.asarray(encoder)
            if matrix.ndim != 2:
                raise ValueError("phonon encoders must be two-dimensional matrices.")
            shapes.append((int(matrix.shape[0]), int(matrix.shape[1])))
        full_levels = tuple(shape[0] for shape in shapes)
        result_levels = tuple(shape[1] for shape in shapes)
        full_tag = (
            str(full_levels[0])
            if len(set(full_levels)) == 1
            else "x".join(str(level) for level in full_levels)
        )
        result_tag = (
            str(result_levels[0])
            if len(set(result_levels)) == 1
            else "x".join(str(level) for level in result_levels)
        )
        # The digest prevents reusing NQS/MKCT artifacts across different
        # encoder gauges or projector snapshots with identical dimensions.
        parts.append(
            f"enc_f{full_tag}_r{result_tag}_h{_encoder_digest(phonon_encoders)}"
        )
    return "_".join(parts) if parts else None


def _artifact_label_tag(label):
    if label is None:
        return None
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label).strip())
    tag = tag.strip("_")
    return tag or None


def _hidden_size_variant_tag(hidden_size):
    widths = tuple(int(width) for width in np.atleast_1d(hidden_size))
    if widths == (16,):
        return None
    return "hs" + "x".join(str(width) for width in widths)


def _existing_elph_nqs_artifact(prefix, data_name, suffix, artifact_variant=None):
    """Return the ELPH-tagged NQS cache path for a coupled Hamiltonian."""
    return os.path.join(
        os.path.dirname(prefix),
        elph_nqs_artifact_name(data_name, suffix, variant=artifact_variant),
    )


def _elph_nqs_artifacts_present(
    data_name, path_root="./molecules", artifact_variant=None
):
    dataset_dir = os.path.join(path_root, data_name)
    prefix = os.path.join(dataset_dir, data_name)
    paths = {
        suffix: _existing_elph_nqs_artifact(
            prefix, data_name, suffix, artifact_variant=artifact_variant
        )
        for suffix in (
            "ham_sp.pkl",
            "dip_sp_XYZ.pkl",
            "psi0.npy",
            "e_gs_HSC_NOM.npy",
        )
    }
    if not all(os.path.isfile(path) for path in paths.values()):
        return False
    try:
        with open(paths["ham_sp.pkl"], "rb") as handle:
            hamiltonian = sp.csr_matrix(pickle.load(handle), dtype=np.complex128)
        with open(paths["dip_sp_XYZ.pkl"], "rb") as handle:
            dipoles = [
                sp.csr_matrix(operator, dtype=np.complex128)
                for operator in pickle.load(handle)
            ]
        state = np.asarray(np.load(paths["psi0.npy"]), dtype=np.complex128).reshape(-1)
        energy = np.asarray(np.load(paths["e_gs_HSC_NOM.npy"])).reshape(-1)
    except (OSError, pickle.UnpicklingError, ValueError, EOFError):
        return False
    return (
        hamiltonian.shape[0] == hamiltonian.shape[1]
        and state.size == hamiltonian.shape[0]
        and energy.size >= 1
        and np.isfinite(energy[0])
        and bool(dipoles)
        and all(dipole.shape == hamiltonian.shape for dipole in dipoles)
    )


def _load_mkct_operators(
    data_name: str,
    path_root: str = "./molecules",
    use_nqs: bool = False,
    elph_nqs: bool = False,
    nqs_artifact_variant=None,
    elph_nqs_artifact_variant=None,
):
    dataset_dir = os.path.join(path_root, data_name)
    prefix = os.path.join(dataset_dir, data_name)
    if use_nqs:
        if elph_nqs:
            hamiltonian_path = _existing_elph_nqs_artifact(
                prefix,
                data_name,
                "ham_sp.pkl",
                artifact_variant=elph_nqs_artifact_variant,
            )
            dipoles_path = _existing_elph_nqs_artifact(
                prefix,
                data_name,
                "dip_sp_XYZ.pkl",
                artifact_variant=elph_nqs_artifact_variant,
            )
        else:
            hamiltonian_path = _existing_nqs_artifact(
                prefix,
                data_name,
                "ham_sp.pkl",
                artifact_variant=nqs_artifact_variant,
            )
            dipoles_path = _existing_nqs_artifact(
                prefix,
                data_name,
                "dip_sp_XYZ.pkl",
                artifact_variant=nqs_artifact_variant,
            )
    else:
        hamiltonian_path = prefix + "_ham_sp.pkl"
        dipoles_path = prefix + "_dip_sp_XYZ.pkl"
        return _load_or_reconstruct_base_mkct_operators(
            data_name, path_root=path_root
        )
    for path in (hamiltonian_path, dipoles_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing CF-MKCT input: {path}")

    try:
        with open(hamiltonian_path, "rb") as handle:
            hamiltonian = sp.csr_matrix(pickle.load(handle), dtype=np.complex128)
        with open(dipoles_path, "rb") as handle:
            dipoles = [
                sp.csr_matrix(operator, dtype=np.complex128)
                for operator in pickle.load(handle)
            ]
    except pickle.UnpicklingError as error:
        raise ValueError(
            "CF-MKCT input is not a readable pickle artifact: "
            f"{hamiltonian_path if 'hamiltonian' not in locals() else dipoles_path}"
        ) from error
    if hamiltonian.shape[0] != hamiltonian.shape[1]:
        raise ValueError("The CF-MKCT Hamiltonian must be square.")
    if not dipoles or any(operator.shape != hamiltonian.shape
                           for operator in dipoles):
        raise ValueError("CF-MKCT dipoles must match the Hamiltonian shape.")
    return hamiltonian, dipoles


def load_mkct_data(
    data_name: str,
    path_root: str = "./molecules",
    use_nqs: bool = False,
    elph_nqs: bool = False,
    nqs_artifact_variant=None,
    elph_nqs_artifact_variant=None,
    ground_backend: str = "cupy",
):
    """Load CF-MKCT operators and its selected exact or neural state.

    The default path solves the sparse ground state independently. The NQS path
    loads the matching state, energy, Hamiltonian, and dipoles exported by NQS.
    """
    dataset_dir = os.path.join(path_root, data_name)
    prefix = os.path.join(dataset_dir, data_name)
    hamiltonian, dipoles = _load_mkct_operators(
        data_name,
        path_root=path_root,
        use_nqs=use_nqs,
        elph_nqs=elph_nqs,
        nqs_artifact_variant=nqs_artifact_variant,
        elph_nqs_artifact_variant=elph_nqs_artifact_variant,
    )

    if use_nqs:
        if elph_nqs:
            state_path = _existing_elph_nqs_artifact(
                prefix,
                data_name,
                "psi0.npy",
                artifact_variant=elph_nqs_artifact_variant,
            )
            energy_path = _existing_elph_nqs_artifact(
                prefix,
                data_name,
                "e_gs_HSC_NOM.npy",
                artifact_variant=elph_nqs_artifact_variant,
            )
        else:
            state_path = _existing_nqs_artifact(
                prefix,
                data_name,
                "psi0.npy",
                artifact_variant=nqs_artifact_variant,
            )
            energy_path = _existing_nqs_artifact(
                prefix,
                data_name,
                "e_gs_HSC_NOM.npy",
                artifact_variant=nqs_artifact_variant,
            )
        for path in (state_path, energy_path):
            if not os.path.isfile(path):
                export_hint = (
                    "aurora_mkct.nqs.run_elph or MKCT_NQS_ELPH_AS(..., "
                    "export_if_missing=True)"
                    if elph_nqs
                    else "aurora_mkct.nqs.run_moments"
                )
                raise FileNotFoundError(
                    f"Missing NQS CF-MKCT input: {path}. Rerun "
                    f"{export_hint} to export the NQS state."
                )
        ground_state = np.asarray(
            np.load(state_path), dtype=np.complex128
        ).reshape(-1)
        metadata = np.asarray(np.load(energy_path)).reshape(-1)
        if ground_state.size != hamiltonian.shape[0]:
            raise ValueError("The NQS state dimension does not match its Hamiltonian.")
        if metadata.size < 1 or not np.isfinite(metadata[0]):
            raise ValueError("The saved NQS ground-state energy is invalid.")
        return hamiltonian, dipoles, ground_state, float(np.real(metadata[0]))

    # Solve the ground state inside the standalone zero-temperature CF-MKCT path.
    ground_state, ground_energy, _ = _solve_sparse_ground_state(
        hamiltonian,
        backend=ground_backend,
        label="electronic MKCT ground state",
    )
    return hamiltonian, dipoles, ground_state, ground_energy


def _electron_phonon_ground_guess(
    electronic_hamiltonian, phonon_dimension, ground_backend: str = "cupy"
):
    """Build an electronic-ground-state times phonon-vacuum eigsh guess."""
    electronic_state, electronic_energy, _ = _solve_sparse_ground_state(
        electronic_hamiltonian,
        backend=ground_backend,
        label="electronic ELPH initial-guess ground state",
    )
    phonon_vacuum = np.zeros(int(phonon_dimension), dtype=np.complex128)
    phonon_vacuum[0] = 1.0
    guess = np.kron(electronic_state, phonon_vacuum)
    norm = np.linalg.norm(guess)
    if norm == 0:
        raise ValueError("Electron-phonon ground-state initial guess is zero.")
    return guess / norm, electronic_energy


def _encoded_product_vacuum_for_basis(basis, phonon_encoders):
    """Return physical Fock-vacuum amplitudes in an encoded product basis."""
    if phonon_encoders is None:
        vacuum = np.zeros(basis.n_phonon_states, dtype=np.complex128)
        matches = np.flatnonzero(np.all(basis.phonon_states == 0, axis=1))
        if matches.size != 1:
            raise ValueError("phonon basis must contain exactly one vacuum state.")
        vacuum[int(matches[0])] = 1.0
        return vacuum
    if len(phonon_encoders) != basis.phonon_states.shape[1]:
        raise ValueError("phonon_encoders must include one encoder per mode.")
    local_vacua = [
        np.conjugate(np.asarray(encoder, dtype=np.complex128)[0, :])
        for encoder in phonon_encoders
    ]
    vacuum = np.empty(basis.n_phonon_states, dtype=np.complex128)
    for row, labels in enumerate(np.asarray(basis.phonon_states, dtype=np.int64)):
        amplitude = 1.0 + 0.0j
        for mode_index, alpha in enumerate(labels):
            amplitude *= local_vacua[mode_index][int(alpha)]
        vacuum[row] = amplitude
    norm = np.linalg.norm(vacuum)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("encoded phonon vacuum has invalid norm.")
    return vacuum / norm


def _lift_electronic_state_to_encoded_elph(electronic_state, basis, phonon_encoders):
    """Lift an electronic state into physical |0_ph> in the encoded basis."""
    electronic_state = np.asarray(electronic_state, dtype=np.complex128).reshape(-1)
    if electronic_state.size != basis.n_electron_states:
        raise ValueError("electronic_state dimension does not match the basis.")
    norm = np.linalg.norm(electronic_state)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("electronic_state must not be zero.")
    electronic_state = electronic_state / norm
    phonon_vacuum = _encoded_product_vacuum_for_basis(basis, phonon_encoders)
    return np.kron(electronic_state, phonon_vacuum)


def _load_qubit_operator_artifacts(data_name, path_root="./molecules"):
    dataset_dir = os.path.join(path_root, data_name)
    prefix = os.path.join(dataset_dir, data_name)
    hamiltonian_path = prefix + "_qubit_hamiltonian.pkl"
    dipoles_path = prefix + "_qubit_dipole_series.pkl"
    for path in (hamiltonian_path, dipoles_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing ELPH VMC qubit artifact: {path}")
    with open(hamiltonian_path, "rb") as handle:
        qubit_hamiltonian = pickle.load(handle)
    with open(dipoles_path, "rb") as handle:
        qubit_dipoles = pickle.load(handle)
    return qubit_hamiltonian, qubit_dipoles


def _load_active_space_metadata(data_name, path_root="./molecules"):
    dataset_dir = os.path.join(path_root, data_name)
    path = os.path.join(dataset_dir, f"{data_name}_active_space.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing active-space metadata: {path}")
    with open(path) as handle:
        return json.load(handle)


def _active_space_states_and_full_indices(metadata):
    import netket as nk

    n_alpha = int(metadata["n_alpha"])
    n_beta = int(metadata["n_beta"])
    n_spin_orbitals = 2 * len(metadata["active_orbitals"])
    hilbert = nk.hilbert.Fock(n_max=1, N=n_spin_orbitals)
    states = np.asarray(hilbert.all_states(), dtype=np.int8)
    mask = (
        (states[:, 0::2].sum(axis=1) == n_alpha)
        & (states[:, 1::2].sum(axis=1) == n_beta)
    )
    sector_states = states[mask]
    expected = int(metadata.get("sector_dimension", sector_states.shape[0]))
    if sector_states.shape[0] != expected:
        raise ValueError("Reconstructed active-space basis does not match metadata.")
    # Avoid NetKet states_to_numbers here; it may allocate unexpectedly on GPU.
    weights = (1 << np.arange(n_spin_orbitals - 1, -1, -1, dtype=np.int64))
    sector_indices = np.asarray(sector_states, dtype=np.int64) @ weights
    return hilbert, sector_states, np.asarray(sector_indices, dtype=np.intp)


def _restricted_sparse_operator_from_qubit(qubit_operator, hilbert, states, indices):
    from aurora_mkct.ops import PauliStrings

    pauli_operator = PauliStrings.from_aurora_mkct(hilbert, qubit_operator)
    sections = np.empty(states.shape[0], dtype=np.int32)
    connected_states, matrix_elements = pauli_operator.get_conn_flattened(
        states, sections
    )
    n_spin_orbitals = states.shape[1]
    weights = (1 << np.arange(n_spin_orbitals - 1, -1, -1, dtype=np.int64))
    connected_indices = np.asarray(connected_states, dtype=np.int64) @ weights
    sector_columns = np.searchsorted(indices, connected_indices)
    in_sector = sector_columns < indices.size
    in_sector[in_sector] = indices[sector_columns[in_sector]] == connected_indices[
        in_sector
    ]
    row_counts = np.diff(np.concatenate(([0], sections)))
    rows = np.repeat(np.arange(states.shape[0]), row_counts)
    operator = sp.csr_matrix(
        (
            np.asarray(matrix_elements[in_sector], dtype=np.complex128),
            (rows[in_sector], sector_columns[in_sector]),
        ),
        shape=(states.shape[0], states.shape[0]),
        dtype=np.complex128,
    )
    return operator


def _load_or_reconstruct_base_mkct_operators(data_name, path_root="./molecules"):
    dataset_dir = os.path.join(path_root, data_name)
    prefix = os.path.join(dataset_dir, data_name)
    hamiltonian_path = prefix + "_ham_sp.pkl"
    dipoles_path = prefix + "_dip_sp_XYZ.pkl"
    hamiltonian = None
    dipoles = None
    fallback_reason = "missing"
    if os.path.isfile(hamiltonian_path) and os.path.isfile(dipoles_path):
        try:
            with open(hamiltonian_path, "rb") as handle:
                hamiltonian = sp.csr_matrix(pickle.load(handle), dtype=np.complex128)
            with open(dipoles_path, "rb") as handle:
                dipoles = [
                    sp.csr_matrix(operator, dtype=np.complex128)
                    for operator in pickle.load(handle)
                ]
        except (OSError, pickle.UnpicklingError, ValueError, EOFError) as error:
            fallback_reason = f"unreadable ({type(error).__name__}: {error})"
            hamiltonian = None
            dipoles = None
    if hamiltonian is None or dipoles is None:
        print(
            f"Base sparse MKCT artifacts are {fallback_reason}; reconstructing "
            f"restricted operators for {data_name} from saved qubit operators.",
            flush=True,
        )
        started = time.perf_counter()
        qubit_hamiltonian, qubit_dipoles = _load_qubit_operator_artifacts(
            data_name, path_root=path_root
        )
        metadata = _load_active_space_metadata(data_name, path_root=path_root)
        hilbert, states, indices = _active_space_states_and_full_indices(metadata)
        hamiltonian = _restricted_sparse_operator_from_qubit(
            qubit_hamiltonian, hilbert, states, indices
        )
        dipoles = [
            _restricted_sparse_operator_from_qubit(dipole, hilbert, states, indices)
            for dipole in qubit_dipoles
        ]
        print(
            "Reconstructed restricted base MKCT operators "
            f"for {data_name}: dimension={hamiltonian.shape[0]}, "
            f"dipoles={len(dipoles)}, elapsed={time.perf_counter() - started:.1f}s.",
            flush=True,
        )
    if hamiltonian.shape[0] != hamiltonian.shape[1]:
        raise ValueError("The active-space Hamiltonian must be square.")
    if np.max(np.abs((hamiltonian - hamiltonian.getH()).data), initial=0.0) > 1e-10:
        raise ValueError("The active-space Hamiltonian is not Hermitian.")
    if not dipoles or any(dipole.shape != hamiltonian.shape for dipole in dipoles):
        raise ValueError("Dipoles must match the Hamiltonian shape.")
    for dipole in dipoles:
        if np.max(np.abs((dipole - dipole.getH()).data), initial=0.0) > 1e-10:
            raise ValueError("An active-space dipole is not Hermitian.")
    return hamiltonian, dipoles


def export_mkct_elph_nqs_artifacts(
    data_name: str,
    path_root: str = "./molecules",
    couplings=None,
    phonon_frequencies=None,
    phonon_cutoffs=1,
    # Keep the molecular wrapper aligned with the ELPH-NQS trainer default.
    train_epochs: int = 3000,
    lr: float = 0.05,
    seed: int = 0,
    use_mixed_nqs: bool = False,
    nqs_hidden_size=(16,),
    max_dense_dimension: int | None = 200000,
    electronic_initial_state=None,
    init_epochs: int = 0,
    phonon_encoders=None,
    use_qubit_phonon_nqs: bool = False,
    nqs_backend: str = "enumerated",
    vmc_n_samples: int | None = None,
    vmc_n_samples_max: int | None = None,
    vmc_n_unq_samples_min: int | None = None,
    vmc_n_unq_samples_max: int | None = None,
    vmc_output_freq: int = 50,
    vmc_max_export_dimension: int = 1000000000,
    vmc_phonon_parameterization: str = "qubit",
    vmc_exact_init_epochs: int = 0,
    vmc_artifact_label: str | None = None,
    vmc_phonon_vacuum_strategy: str = "physical",
    vmc_init_loss_mode: str = "normalized_state",
    vmc_optimizer: str = "adam",
    vmc_sr_damping: float = 1e-3,
    vmc_sr_max_update_norm: float = 10.0,
    vmc_irl_krylov_dim: int = 6,
    vmc_irl_krylov_every: int = 10,
    vmc_irl_overlap_eps: float = 1e-7,
    vmc_irl_distill_steps: int = 30,
    vmc_irl_distill_lr: float = 5e-4,
    vmc_irl_distill_grad_clip: float = 10.0,
    vmc_sampler: str = "direct",
    vmc_sampler_burn_in: int = 100,
    vmc_sampler_thin: int = 1,
    vmc_sampler_n_walkers: int = 1024,
    vmc_sampler_transition_rule: str = "psi-ratio",
    vmc_sampler_sanitize_probabilities: bool = True,
    vmc_torch_compile: bool = False,
    vmc_torch_compile_mode: str = "default",
    vmc_training_device: str = "auto",
    vmc_compute_exact_diagnostics: bool = False,
    vmc_export_frame_policy: str = "best_sampled_local_energy_last_1000",
):
    """Build molecular MKCT-ELPH operators and export ELPH-NQS caches.

    ``train_epochs=0`` exports the exact coupled ground state. Positive
    ``train_epochs`` trains either the dense full-product reference NQS or the
    mixed-radix NQS before export.
    """
    electronic_hamiltonian, electronic_dipoles = _load_mkct_operators(
        data_name, path_root=path_root, use_nqs=False
    )
    if couplings is None:
        resolved_couplings, resolved_frequencies = (
            calculate_pyscf_eph_couplings_and_frequencies(
                data_name, path_root=path_root
            )
        )
    else:
        resolved_couplings = np.asarray(couplings)
        if phonon_frequencies is None:
            _, resolved_frequencies = calculate_pyscf_eph_couplings_and_frequencies(
                data_name, path_root=path_root
            )
        else:
            resolved_frequencies = np.asarray(phonon_frequencies, dtype=float)
    if resolved_couplings.ndim == 1:
        resolved_couplings = resolved_couplings[:, None]
    n_coupling_modes = _coupling_n_modes(resolved_couplings)
    resolved_cutoffs = parse_phonon_cutoffs(
        phonon_cutoffs, n_modes=n_coupling_modes
    )
    resolved_frequencies = np.asarray(resolved_frequencies, dtype=float).reshape(-1)
    if resolved_frequencies.size != n_coupling_modes:
        raise ValueError("phonon_frequencies must match selected coupling modes.")
    states = load_active_space_states(data_name, path_root=path_root)
    artifact_variant = _elph_nqs_encoder_variant_tag(
        use_qubit_phonon_nqs=(
            vmc_phonon_parameterization if nqs_backend == "vmc" else use_qubit_phonon_nqs
        ),
        phonon_encoders=phonon_encoders,
    )
    if nqs_backend != "vmc" and int(vmc_exact_init_epochs) > 0:
        artifact_variant = "_".join(
            part
            for part in (
                artifact_variant,
                _artifact_label_tag(f"exactinit_{vmc_exact_init_epochs}"),
            )
            if part is not None
        )
    if nqs_backend == "vmc":
        if not use_qubit_phonon_nqs:
            raise ValueError("ELPH VMC backend requires use_qubit_phonon_nqs=True.")
        valid_vmc_parameterizations = {
            "qubit",
            "modewise",
            "naqs-joint-correction",
        }
        if vmc_phonon_parameterization not in valid_vmc_parameterizations:
            raise ValueError(
                "vmc_phonon_parameterization must be one of: "
                f"{', '.join(sorted(valid_vmc_parameterizations))}."
            )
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
        variant_parts = [
            {
                "qubit": "qphonon",
                "modewise": "mphonon",
                "naqs-joint-correction": "naqsjoint",
            }[vmc_phonon_parameterization],
            "vmc",
        ]
        encoded_tag = _elph_nqs_encoder_variant_tag(
            use_qubit_phonon_nqs=False,
            phonon_encoders=phonon_encoders,
        )
        if encoded_tag is not None:
            variant_parts.append(encoded_tag)
        hidden_size_tag = _hidden_size_variant_tag(nqs_hidden_size)
        if hidden_size_tag is not None:
            variant_parts.append(hidden_size_tag)
        if vmc_phonon_vacuum_strategy != "physical":
            variant_parts.append(_artifact_label_tag(vmc_phonon_vacuum_strategy))
        if vmc_init_loss_mode != "log_phase":
            variant_parts.append(_artifact_label_tag(f"initloss_{vmc_init_loss_mode}"))
        if int(vmc_exact_init_epochs) > 0:
            variant_parts.append(_artifact_label_tag(f"exactinit_{vmc_exact_init_epochs}"))
        if vmc_optimizer != "adam":
            variant_parts.append(_artifact_label_tag(f"opt_{vmc_optimizer}"))
            if vmc_optimizer == "sampled-sr":
                variant_parts.append(_artifact_label_tag(f"srdamp_{vmc_sr_damping:g}"))
                variant_parts.append(_artifact_label_tag(f"srmax_{vmc_sr_max_update_norm:g}"))
            if vmc_optimizer == "hybrid-irl":
                variant_parts.append(_artifact_label_tag(f"kdim_{vmc_irl_krylov_dim}"))
                variant_parts.append(_artifact_label_tag(f"kevery_{vmc_irl_krylov_every}"))
                variant_parts.append(_artifact_label_tag(f"deps_{vmc_irl_overlap_eps:g}"))
                variant_parts.append(_artifact_label_tag(f"dsteps_{vmc_irl_distill_steps}"))
                variant_parts.append(_artifact_label_tag(f"dlr_{vmc_irl_distill_lr:g}"))
        if vmc_sampler != "direct":
            variant_parts.append(_artifact_label_tag(f"sampler_{vmc_sampler}"))
            if vmc_sampler in {"procedural-connected", "local-metropolis"}:
                variant_parts.append(_artifact_label_tag(f"walkers_{vmc_sampler_n_walkers}"))
            variant_parts.append(_artifact_label_tag(f"burn_{vmc_sampler_burn_in}"))
            variant_parts.append(_artifact_label_tag(f"thin_{vmc_sampler_thin}"))
            variant_parts.append(_artifact_label_tag(vmc_sampler_transition_rule))
            if not bool(vmc_sampler_sanitize_probabilities):
                variant_parts.append(_artifact_label_tag("unsafeprobs"))
        if bool(vmc_torch_compile):
            variant_parts.append(
                _artifact_label_tag(f"torchcompile_{vmc_torch_compile_mode}")
            )
        label_tag = _artifact_label_tag(vmc_artifact_label)
        if label_tag is not None:
            variant_parts.append(label_tag)
        artifact_variant = "_".join(variant_parts)
        qubit_hamiltonian, qubit_dipoles = _load_qubit_operator_artifacts(
            data_name, path_root=path_root
        )
        result = export_elph_vmc_nqs_artifacts(
            data_name,
            qubit_hamiltonian,
            qubit_dipoles,
            states,
            electronic_hamiltonian,
            electronic_dipoles,
            resolved_couplings,
            resolved_frequencies,
            resolved_cutoffs,
            path_root=path_root,
            phonon_encoders=phonon_encoders,
            train_epochs=train_epochs,
            lr=lr,
            seed=seed,
            hidden_size=nqs_hidden_size,
            n_samples=vmc_n_samples,
            n_samples_max=vmc_n_samples_max,
            n_unq_samples_min=vmc_n_unq_samples_min,
            n_unq_samples_max=vmc_n_unq_samples_max,
            output_freq=vmc_output_freq,
            max_export_dimension=vmc_max_export_dimension,
            artifact_variant=artifact_variant,
            electronic_initial_state=electronic_initial_state,
            init_epochs=init_epochs,
            phonon_nqs_parameterization=vmc_phonon_parameterization,
            exact_init_epochs=vmc_exact_init_epochs,
            phonon_vacuum_strategy=vmc_phonon_vacuum_strategy,
            init_loss_mode=vmc_init_loss_mode,
            vmc_optimizer=vmc_optimizer,
            sr_damping=vmc_sr_damping,
            sr_max_update_norm=vmc_sr_max_update_norm,
            irl_krylov_dim=vmc_irl_krylov_dim,
            irl_krylov_every=vmc_irl_krylov_every,
            irl_overlap_eps=vmc_irl_overlap_eps,
            irl_distill_steps=vmc_irl_distill_steps,
            irl_distill_lr=vmc_irl_distill_lr,
            irl_distill_grad_clip=vmc_irl_distill_grad_clip,
            vmc_sampler=vmc_sampler,
            vmc_sampler_burn_in=vmc_sampler_burn_in,
            vmc_sampler_thin=vmc_sampler_thin,
            vmc_sampler_n_walkers=vmc_sampler_n_walkers,
            vmc_sampler_transition_rule=vmc_sampler_transition_rule,
            vmc_sampler_sanitize_probabilities=vmc_sampler_sanitize_probabilities,
            torch_compile=vmc_torch_compile,
            torch_compile_mode=vmc_torch_compile_mode,
            training_device=vmc_training_device,
            compute_exact_diagnostics=vmc_compute_exact_diagnostics,
            export_frame_policy=vmc_export_frame_policy,
        )
        return {
            "data_name": str(data_name),
            "energy": float(result.energy),
            "dimension": int(result.psi0.size),
            "artifact_variant": artifact_variant,
            "training_elapsed_s": float(result.training_elapsed_s),
            "training_history": result.training_history_path,
            "training_curve_png": result.training_curve_png_path,
            "training_curve_pdf": result.training_curve_pdf_path,
            "sampling": result.sampling,
            "diagnostics": result.diagnostics,
            "backend": "vmc",
            "export_skipped": bool(result.export_skipped),
            "skip_reason": result.skip_reason,
        }
    encoding_elapsed_s = 0.0
    if phonon_encoders is None:
        print(
            "MKCT-NQS-ELPH encoding stage skipped: "
            "using unencoded phonon basis.",
            flush=True,
        )
        hamiltonian = build_electron_phonon_hamiltonian(
            data_name,
            couplings=resolved_couplings,
            phonon_cutoffs=resolved_cutoffs,
            phonon_frequencies=resolved_frequencies,
            path_root=path_root,
            nqs=False,
        )
        basis_phonon_cutoffs = resolved_cutoffs
    else:
        encoder_shapes = ", ".join(
            f"mode {index}: full={np.asarray(encoder).shape[0]}, "
            f"result={np.asarray(encoder).shape[1]}"
            for index, encoder in enumerate(phonon_encoders)
        )
        print(
            "MKCT-NQS-ELPH encoding stage started "
            f"({encoder_shapes}).",
            flush=True,
        )
        started = time.perf_counter()
        hamiltonian = build_encoded_conventional_electron_phonon_hamiltonian(
            electronic_hamiltonian,
            states,
            resolved_couplings,
            resolved_frequencies,
            phonon_encoders,
            nqs=False,
        )
        encoding_elapsed_s = time.perf_counter() - started
        print(
            "MKCT-NQS-ELPH encoding stage finished "
            f"in {encoding_elapsed_s:.3f} s; "
            f"H dimension = {hamiltonian.shape[0]}.",
            flush=True,
        )
        basis_phonon_cutoffs = tuple(
            np.asarray(encoder).shape[1] - 1 for encoder in phonon_encoders
        )
    if hamiltonian.shape[0] % electronic_hamiltonian.shape[0] != 0:
        raise ValueError("Coupled Hamiltonian dimension is inconsistent.")
    phonon_dimension = hamiltonian.shape[0] // electronic_hamiltonian.shape[0]
    phonon_identity = sp.identity(
        phonon_dimension, dtype=np.complex128, format="csr"
    )
    dipoles = [
        sp.kron(dipole, phonon_identity, format="csr")
        for dipole in electronic_dipoles
    ]
    basis = ProductElectronPhononBasis(
        states,
        phonon_basis(basis_phonon_cutoffs),
    )
    initial_state = None
    if electronic_initial_state is not None:
        if phonon_encoders is None:
            initial_state = lift_electronic_state_to_elph(
                electronic_initial_state, basis
            )
        else:
            initial_state = _lift_electronic_state_to_encoded_elph(
                electronic_initial_state, basis, phonon_encoders
            )
    effective_init_epochs = int(init_epochs)
    if nqs_backend != "vmc" and int(vmc_exact_init_epochs) > 0:
        print(
            "ELPH-NQS exact supervised initialization target: "
            f"backend={nqs_backend}, epochs={int(vmc_exact_init_epochs)}.",
            flush=True,
        )
        exact_energy, exact_state = exact_ground_state(
            hamiltonian, initial_state=initial_state
        )
        initial_state = exact_state
        effective_init_epochs = int(vmc_exact_init_epochs)
        print(
            "ELPH-NQS exact supervised initialization target built: "
            f"E={exact_energy:.12f}.",
            flush=True,
        )
    summary = export_elph_nqs_artifacts(
        data_name,
        hamiltonian,
        dipoles,
        path_root=path_root,
        basis=basis,
        use_mixed_nqs=use_mixed_nqs,
        nqs_hidden_size=nqs_hidden_size,
        train_epochs=train_epochs,
        lr=lr,
        seed=seed,
        max_dense_dimension=max_dense_dimension,
        initial_state=initial_state,
        init_epochs=effective_init_epochs,
        use_qubit_phonon_nqs=use_qubit_phonon_nqs,
        artifact_variant=artifact_variant,
    )
    summary["encoding_elapsed_s"] = float(encoding_elapsed_s)
    return summary


def load_mkct_elph_data(
    data_name: str,
    path_root: str = "./molecules",
    couplings=None,
    phonon_frequencies=None,
    phonon_cutoffs=1,
    use_nqs: bool = False,
    elph_nqs_artifact_variant=None,
    eigsh_tol: float = 1e-6,
    eigsh_maxiter: int | None = 1000,
    ground_backend: str = "cupy",
):
    """Load electronic data, build elph Hamiltonian, and extend dipoles."""
    if use_nqs:
        return load_mkct_data(
            data_name,
            path_root=path_root,
            use_nqs=True,
            elph_nqs=True,
            elph_nqs_artifact_variant=elph_nqs_artifact_variant,
        )
    electronic_hamiltonian, electronic_dipoles = _load_mkct_operators(
        data_name, path_root=path_root, use_nqs=False
    )
    hamiltonian = build_electron_phonon_hamiltonian(
        data_name,
        couplings=couplings,
        phonon_cutoffs=phonon_cutoffs,
        phonon_frequencies=phonon_frequencies,
        path_root=path_root,
        nqs=False,
    )
    if hamiltonian.shape[0] % electronic_hamiltonian.shape[0] != 0:
        raise ValueError("Coupled Hamiltonian dimension is inconsistent.")
    phonon_dimension = hamiltonian.shape[0] // electronic_hamiltonian.shape[0]
    phonon_identity = sp.identity(
        phonon_dimension, dtype=np.complex128, format="csr"
    )
    dipoles = [
        sp.kron(dipole, phonon_identity, format="csr")
        for dipole in electronic_dipoles
    ]
    if any(dipole.shape != hamiltonian.shape for dipole in dipoles):
        raise ValueError("Elph-extended dipoles must match the Hamiltonian shape.")

    # Warm-start ARPACK from |electronic ground state> ⊗ |phonon vacuum>.
    initial_state, _ = _electron_phonon_ground_guess(
        electronic_hamiltonian,
        phonon_dimension,
        ground_backend=ground_backend,
    )
    started = time.perf_counter()
    print(
        "Solving MKCT-ELPH ground state "
        f"(dim={hamiltonian.shape[0]}, tol={eigsh_tol}, "
        f"maxiter={eigsh_maxiter}, backend={ground_backend})..."
    )
    ground_state, ground_energy, actual_backend = _solve_sparse_ground_state(
        hamiltonian,
        backend=ground_backend,
        v0=initial_state,
        tol=eigsh_tol,
        maxiter=eigsh_maxiter,
        label="MKCT-ELPH ground state",
    )
    print(
        "MKCT-ELPH ground state solved "
        f"in {time.perf_counter() - started:.3f} s; "
        f"E0 = {ground_energy:.12f}; backend={actual_backend}"
    )
    return hamiltonian, dipoles, ground_state, ground_energy


def _normalized_spectrum(mkct, omega_grid, broadening, profile):
    """Evaluate and peak-normalize one finite CF-MKCT convergent."""
    if broadening is None:
        result = _stick_spectrum(mkct, omega_grid)
        intensity = np.asarray(result["isotropic"], dtype=float)
        maximum = np.max(intensity)
        if not np.isfinite(maximum) or maximum <= mkct.norm_tol:
            raise ValueError("The CF-MKCT spectrum has no finite positive intensity.")
        return result, intensity / maximum

    result = mkct.spectrum(omega_grid, broadening=broadening, profile=profile)
    intensity = np.asarray(result["isotropic"], dtype=float)
    maximum = np.max(intensity)
    if not np.isfinite(maximum) or maximum <= mkct.norm_tol:
        raise ValueError("The CF-MKCT spectrum has no finite positive intensity.")
    return result, intensity / maximum


def _mkct_workflow_tag(use_nqs, electron_phonon_coupling):
    if electron_phonon_coupling and use_nqs:
        return "mkct_NQS_elph"
    if electron_phonon_coupling:
        return "mkct_elph"
    if use_nqs:
        return "mkct_NQS"
    return "mkct"


def _stick_spectrum(mkct, omega_grid):
    """Evaluate the unbroadened CF-MKCT stick spectrum on a finite grid."""
    omega_grid = np.asarray(omega_grid, dtype=float)
    if omega_grid.ndim != 1 or omega_grid.size < 2:
        raise ValueError("omega_grid must be a one-dimensional grid.")
    if not mkct.moments_list:
        mkct.build_jacobi()

    directional = np.zeros((len(mkct.dip_sp_XYZ), omega_grid.size), dtype=float)
    for direction_index in range(len(mkct.dip_sp_XYZ)):
        poles, weights = mkct.poles_and_weights(direction_index)
        for pole, weight in zip(poles, weights):
            if weight <= 0:
                continue
            grid_index = int(np.argmin(np.abs(omega_grid - pole)))
            directional[direction_index, grid_index] += 2.0 * np.pi * float(weight)
    return {
        "omega": omega_grid,
        "directional": directional,
        "isotropic": np.sum(np.maximum(directional, 0.0), axis=0),
        "C0s": mkct.C0s,
    }


def cfmkct_autocutoff(
    hamiltonian,
    dipoles,
    ground_state,
    ground_energy,
    omega_grid,
    broadening,
    profile="gaussian",
    tolerance=1e-3,
    max_cutoff=None,
    moment_alpha: bool = False,
    moment_alpha_basis: str = "raw",
    lanczos_scaling: bool = False,
    mkct_backend: str = "cupy",
    clear_gpu_cache_interval: int = 0,
    reorthogonalize: int = 1,
    reorthogonalization_chunk_size: int = 64,
    reorthogonalization_memory_fraction: float = 0.20,
    return_timing: bool = False,
    progress_interval: int = 100,
):
    """Select ``N`` by the convergence procedure used in MKCT.pdf.

    The finite convergents are compared by mean absolute spectral change,
    starting at N=10 and then increasing by 20 until the criterion is met or
    the Hilbert dimension is reached.
    """
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("cutoff tolerance must be finite and positive.")
    dimension = hamiltonian.shape[0]
    limit = dimension if max_cutoff is None else min(int(max_cutoff), dimension)
    if limit < 1:
        raise ValueError("max_cutoff must be at least 1.")
    if limit < CUTOFF_START:
        candidates = [limit]
    else:
        # Test N=10 first, then N=30, 50, ... without geometric jumps.
        candidates = []
        order = CUTOFF_START
        while order < limit:
            candidates.append(order)
            order += CUTOFF_STEP
        if candidates[-1] != limit:
            candidates.append(limit)

    previous = None
    history = []
    selected = None
    selected_model = None
    selected_result = None
    selected_intensity = None
    progress_interval = max(0, int(progress_interval))
    next_progress = CUTOFF_START
    model = CFMKCT(
        H=hamiltonian,
        dip_sp_XYZ=dipoles,
        N_cutoff=limit,
        psi0=ground_state,
        E0=ground_energy,
        moment_alpha=moment_alpha,
        moment_alpha_basis=moment_alpha_basis,
        lanczos_scaling=lanczos_scaling,
        backend=mkct_backend,
        clear_gpu_cache_interval=clear_gpu_cache_interval,
        reorthogonalize=reorthogonalize,
        reorthogonalization_chunk_size=reorthogonalization_chunk_size,
        reorthogonalization_memory_fraction=reorthogonalization_memory_fraction,
    )
    incremental_scan = model._supports_incremental_jacobi()
    if incremental_scan:
        print(
            "CF-MKCT cutoff scan: reusing Lanczos/Jacobi recurrence across "
            "increasing N_cutoff checks.",
            flush=True,
        )
    for order in candidates:
        model.N_cutoff = int(order)
        candidate_started = time.perf_counter()
        if incremental_scan:
            model.ensure_jacobi_cutoff(order)
        else:
            model.moments_list = []
            model.betas = []
        result, intensity = _normalized_spectrum(
            model, omega_grid, broadening, profile
        )
        candidate_elapsed_s = time.perf_counter() - candidate_started
        error = np.inf if previous is None else float(
            np.mean(np.abs(intensity - previous))
        )
        history.append(
            {
                "N_cutoff": int(order),
                "error": float(error),
                "elapsed_s": float(candidate_elapsed_s),
            }
        )
        if progress_interval > 0 and int(order) >= next_progress:
            error_text = "n/a" if not np.isfinite(error) else f"{error:.3e}"
            print(
                "CF-MKCT scan progress: "
                f"N_cutoff={int(order)}/{int(limit)}, "
                f"mean_abs_change={error_text}, "
                f"elapsed={candidate_elapsed_s:.3f} s.",
                flush=True,
            )
            while next_progress <= int(order):
                next_progress += progress_interval
        # At the full Hilbert dimension the Krylov representation is exact, so
        # no higher finite convergent exists for a successive-order comparison.
        exact_dimension = order == dimension
        if (previous is not None and error < tolerance) or exact_dimension:
            selected = order
            selected_model = model
            selected_result = result
            selected_intensity = intensity
            break
        previous = intensity

    if selected is None:
        tested = ", ".join(
            (
                f"N={record['N_cutoff']}: {record['error']:.3e}"
                if np.isfinite(record["error"])
                else f"N={record['N_cutoff']}"
            )
            for record in history
        )
        raise RuntimeError(
            "CF-MKCT cutoff did not converge to mean absolute change "
            f"{tolerance:.3e} by N={limit}. Tested {tested}."
        )
    selected_elapsed_s = next(
        float(record["elapsed_s"])
        for record in history
        if int(record["N_cutoff"]) == int(selected)
    )
    if return_timing:
        return (
            selected,
            selected_model,
            selected_result,
            selected_intensity,
            history,
            selected_elapsed_s,
        )
    return selected, selected_model, selected_result, selected_intensity, history


def MKCT_AS(
    data_name: str,
    N_cutoff=None,
    XLIM: float = 50,
    PLOT: bool = False,
    SAVE: bool = True,
    path_root: str = "./molecules",
    broadening_eV: float = 0.136,
    n_points: int = 1000,
    profile: str = "gaussian",
    cutoff_tolerance: float = 1e-3,
    max_cutoff=None,
    use_nqs: bool = False,
    return_info: bool = False,
    electron_phonon_coupling: bool = False,
    electron_phonon_couplings=None,
    electron_phonon_frequencies=None,
    phonon_cutoffs=1,
    elph_eigsh_tol: float = 1e-6,
    elph_eigsh_maxiter: int | None = 1000,
    nqs_artifact_variant=None,
    elph_nqs_artifact_variant=None,
    moment_alpha: bool = False,
    moment_alpha_basis: str = "raw",
    lanczos_scaling: bool = False,
    mkct_backend: str = "cupy",
    clear_gpu_cache_interval: int = 0,
    reorthogonalize: int = 1,
    reorthogonalization_chunk_size: int = 64,
    reorthogonalization_memory_fraction: float = 0.20,
):
    """Compute a normalized frequency-domain MKCT absorption spectrum.

    Args:
        data_name: Qualified dataset name returned by ``generate_mol_data``.
        N_cutoff: Cutoff order of the MKCT moment hierarchy.
        XLIM: Maximum excitation energy in eV.
        PLOT: Plot the directional and isotropic spectra when true.
        SAVE: Save the energy and normalized isotropic spectrum when true.
        path_root: Root directory containing the molecular dataset.
        broadening_eV: Positive frequency-domain broadening ``eta`` in eV.
        n_points: Number of points in the uniform output grid.
        profile: ``gaussian`` applies normalized Gaussian broadening;
            ``lorentzian`` evaluates the continued fraction directly.
        cutoff_tolerance: Mean absolute change required between successive
            finite convergents when ``N_cutoff`` is None.
        max_cutoff: Optional upper bound for automatic cutoff determination.
        use_nqs: Use the exported neural quantum state and its restricted
            operators instead of solving the sparse ground-state eigenproblem.
        return_info: Return cutoff metadata as a third result when true.
        electron_phonon_coupling: Build an electron-phonon product-space
            Hamiltonian with ``aurora_mkct.elph`` when true.
        electron_phonon_couplings: Optional explicit ``g[i, alpha]`` matrix.
            If omitted, ``aurora_mkct.elph`` calculates it with ``pyscf.eph``.
        electron_phonon_frequencies: Optional selected harmonic mode
            frequencies in Hartree. Required when explicit couplings are already
            mode-filtered.
        phonon_cutoffs: Per-mode maximum Fock occupation for the elph space.
        elph_eigsh_tol: ARPACK tolerance for the coupled elph ground state.
        elph_eigsh_maxiter: ARPACK iteration cap for the elph ground state.
        moment_alpha: Generate the MKCT alpha series from monomial moments
            with moment-alpha formula of ``literature/MKCT_spaces.pdf``.
        moment_alpha_basis: ``"raw"``, ``"scaled_power"``, or ``"chebyshev"``
            basis for the optional moment-derived alpha calculation.
        lanczos_scaling: Run Lanczos internally on a scaled shifted Hamiltonian
            and map the Jacobi coefficients back to Hartree units.
        mkct_backend: ``"cupy"``, ``"auto"``, or ``"scipy"`` backend for
            sparse ground-state solves and CF-MKCT sparse matvec recurrences.
        reorthogonalize: Lanczos steps per full reorthogonalization. ``1`` is
            strict full reorthogonalization.
        reorthogonalization_chunk_size: Maximum number of Krylov vectors per
            full-reorthogonalization projection chunk. ``0`` disables chunking.
        reorthogonalization_memory_fraction: Maximum fraction of currently free
            GPU memory used to choose a projection chunk.

    Returns:
        The excitation-energy grid in eV and peak-normalized isotropic spectrum.
    """
    if XLIM <= 0:
        raise ValueError("XLIM must be positive.")
    if not electron_phonon_coupling and broadening_eV <= 0:
        raise ValueError("broadening_eV must be positive.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    if electron_phonon_coupling:
        ham_sp, dip_sp_XYZ, psi0, e_gs = load_mkct_elph_data(
            data_name,
            path_root=path_root,
            couplings=electron_phonon_couplings,
            phonon_frequencies=electron_phonon_frequencies,
            phonon_cutoffs=phonon_cutoffs,
            use_nqs=use_nqs,
            elph_nqs_artifact_variant=elph_nqs_artifact_variant,
            eigsh_tol=elph_eigsh_tol,
            eigsh_maxiter=elph_eigsh_maxiter,
            ground_backend=mkct_backend,
        )
    else:
        ham_sp, dip_sp_XYZ, psi0, e_gs = load_mkct_data(
            data_name,
            path_root=path_root,
            use_nqs=use_nqs,
            nqs_artifact_variant=nqs_artifact_variant,
            ground_backend=mkct_backend,
        )
    # CF-MKCT operates in Hartree units; its public grid and broadening use eV.
    x_energy = np.linspace(0.0, float(XLIM), int(n_points))
    omega_grid = x_energy / HARTREE_TO_EV
    broadening = None if electron_phonon_coupling else broadening_eV / HARTREE_TO_EV
    pre_mkct_cache_clear = _clear_accelerator_memory(
        f"CF-MKCT construction for {data_name}"
    )
    mkct_started = time.perf_counter()
    mkct_selected_elapsed_s = np.nan
    if N_cutoff is None:
        (
            N_cutoff,
            mkct,
            result,
            intensity,
            history,
            mkct_selected_elapsed_s,
        ) = cfmkct_autocutoff(
            ham_sp,
            dip_sp_XYZ,
            psi0.ravel(),
            e_gs,
            omega_grid,
            broadening,
            profile=profile,
            tolerance=cutoff_tolerance,
            max_cutoff=max_cutoff,
            moment_alpha=moment_alpha,
            moment_alpha_basis=moment_alpha_basis,
            lanczos_scaling=lanczos_scaling,
            mkct_backend=mkct_backend,
            clear_gpu_cache_interval=clear_gpu_cache_interval,
            reorthogonalize=reorthogonalize,
            reorthogonalization_chunk_size=reorthogonalization_chunk_size,
            reorthogonalization_memory_fraction=reorthogonalization_memory_fraction,
            return_timing=True,
        )
        print(f"CF-MKCT selected N_cutoff = {N_cutoff}")
    else:
        mkct = CFMKCT(
            H=ham_sp,
            dip_sp_XYZ=dip_sp_XYZ,
            N_cutoff=N_cutoff,
            psi0=psi0.ravel(),
            E0=e_gs,
            moment_alpha=moment_alpha,
            moment_alpha_basis=moment_alpha_basis,
            lanczos_scaling=lanczos_scaling,
            backend=mkct_backend,
            clear_gpu_cache_interval=clear_gpu_cache_interval,
            reorthogonalize=reorthogonalize,
            reorthogonalization_chunk_size=reorthogonalization_chunk_size,
            reorthogonalization_memory_fraction=reorthogonalization_memory_fraction,
        )
        selected_started = time.perf_counter()
        result, intensity = _normalized_spectrum(
            mkct, omega_grid, broadening, profile
        )
        mkct_selected_elapsed_s = time.perf_counter() - selected_started
        history = [
            {
                "N_cutoff": int(N_cutoff),
                "error": np.nan,
                "elapsed_s": float(mkct_selected_elapsed_s),
            }
        ]
    mkct_elapsed_s = time.perf_counter() - mkct_started
    print(
        f"CF-MKCT timing: N_cutoff={int(N_cutoff)}, "
        f"selected_elapsed={mkct_selected_elapsed_s:.3f} s, "
        f"scan_elapsed={mkct_elapsed_s:.3f} s.",
        flush=True,
    )
    directional = np.asarray(result["directional"], dtype=float)
    maximum = np.max(np.asarray(result["isotropic"], dtype=float))

    if PLOT:
        import matplotlib.pyplot as plt

        labels = "XYZ" if directional.shape[0] == 3 else None
        for index, component in enumerate(directional):
            label = labels[index] if labels is not None else f"direction {index}"
            plt.plot(x_energy, component / maximum, label=label)
        plt.plot(x_energy, intensity, label="isotropic")
        plt.xlim(0.0, XLIM)
        plt.legend()

    if SAVE:
        output_dir = os.path.join(path_root, data_name)
        if not os.path.isdir(output_dir):
            raise FileNotFoundError(f"Dataset directory does not exist: {output_dir}")
        output_tag = _mkct_workflow_tag(use_nqs, electron_phonon_coupling)
        if elph_nqs_artifact_variant is not None and electron_phonon_coupling:
            output_tag = f"{output_tag}_{elph_nqs_artifact_variant}"
        if nqs_artifact_variant is not None and use_nqs and not electron_phonon_coupling:
            output_tag = f"{output_tag}_{nqs_artifact_variant}"
        np.save(
            os.path.join(output_dir, f"{data_name}_energy_{output_tag}.npy"),
            x_energy,
        )
        np.save(
            os.path.join(output_dir, f"{data_name}_intensity_{output_tag}.npy"),
            intensity,
        )

    mkct_lanczos_center = float(mkct.lanczos_center)
    mkct_lanczos_scale = float(mkct.lanczos_scale)
    mkct_actual_backend = getattr(mkct, "actual_backend", "scipy")
    if hasattr(mkct, "reset_incremental_jacobi"):
        mkct.reset_incremental_jacobi()
    del mkct
    post_mkct_cache_clear = _clear_accelerator_memory(
        f"CF-MKCT completion for {data_name}"
    )

    if return_info:
        info = {
            "N_cutoff": int(N_cutoff),
            "cutoff_tolerance": float(cutoff_tolerance),
            "history": history,
            "mkct_elapsed_s": float(mkct_elapsed_s),
            "mkct_selected_elapsed_s": float(mkct_selected_elapsed_s),
            "use_nqs": bool(use_nqs),
            "electron_phonon_coupling": bool(electron_phonon_coupling),
            "broadening_eV": None if electron_phonon_coupling else float(broadening_eV),
            "moment_alpha": bool(moment_alpha),
            "moment_alpha_basis": moment_alpha_basis,
            "lanczos_scaling": bool(lanczos_scaling),
            "lanczos_center": mkct_lanczos_center,
            "lanczos_scale": mkct_lanczos_scale,
            "mkct_backend": mkct_backend,
            "mkct_actual_backend": mkct_actual_backend,
            "reorthogonalize": int(reorthogonalize),
            "reorthogonalization_chunk_size": int(reorthogonalization_chunk_size),
            "reorthogonalization_memory_fraction": float(
                reorthogonalization_memory_fraction
            ),
            "pre_mkct_cache_clear": pre_mkct_cache_clear,
            "post_mkct_cache_clear": post_mkct_cache_clear,
            "workflow": _mkct_workflow_tag(use_nqs, electron_phonon_coupling),
            "elph_nqs_artifact_variant": (
                elph_nqs_artifact_variant if electron_phonon_coupling else None
            ),
            "nqs_artifact_variant": (
                nqs_artifact_variant if use_nqs and not electron_phonon_coupling else None
            ),
            "elph_eigsh_tol": (
                float(elph_eigsh_tol) if electron_phonon_coupling else None
            ),
            "elph_eigsh_maxiter": (
                None if not electron_phonon_coupling else elph_eigsh_maxiter
            ),
        }
        return x_energy, intensity, info
    return x_energy, intensity


def MKCT_NQS_ELPH_AS(
    data_name: str,
    N_cutoff=None,
    XLIM: float = 50,
    PLOT: bool = False,
    SAVE: bool = True,
    path_root: str = "./molecules",
    n_points: int = 1000,
    cutoff_tolerance: float = 1e-3,
    max_cutoff=None,
    return_info: bool = False,
    electron_phonon_couplings=None,
    electron_phonon_frequencies=None,
    phonon_cutoffs=1,
    export_if_missing: bool = False,
    overwrite_elph_nqs: bool = False,
    # Positive by default so MKCT-NQS-ELPH uses a trained ELPH-NQS cache.
    elph_nqs_train_epochs: int = 3000,
    elph_nqs_lr: float = 0.05,
    elph_nqs_seed: int = 0,
    elph_nqs_mixed: bool = False,
    elph_nqs_hidden_size=(16,),
    elph_nqs_max_dense_dimension: int | None = 200000,
    elph_nqs_initial_state=None,
    elph_nqs_init_epochs: int = 0,
    elph_phonon_encoders=None,
    elph_nqs_qubit_phonons: bool = False,
    elph_nqs_backend: str = "enumerated",
    elph_vmc_n_samples: int | None = None,
    elph_vmc_n_samples_max: int | None = None,
    elph_vmc_n_unq_samples_min: int | None = None,
    elph_vmc_n_unq_samples_max: int | None = None,
    elph_vmc_output_freq: int = 50,
    elph_vmc_max_export_dimension: int = 1000000000,
    elph_vmc_phonon_parameterization: str = "qubit",
    elph_vmc_exact_init_epochs: int = 0,
    elph_vmc_artifact_label: str | None = None,
    elph_vmc_phonon_vacuum_strategy: str = "physical",
    elph_vmc_init_loss_mode: str = "normalized_state",
    elph_vmc_optimizer: str = "adam",
    elph_vmc_sr_damping: float = 1e-3,
    elph_vmc_sr_max_update_norm: float = 10.0,
    elph_vmc_irl_krylov_dim: int = 6,
    elph_vmc_irl_krylov_every: int = 10,
    elph_vmc_irl_overlap_eps: float = 1e-7,
    elph_vmc_irl_distill_steps: int = 30,
    elph_vmc_irl_distill_lr: float = 5e-4,
    elph_vmc_irl_distill_grad_clip: float = 10.0,
    elph_vmc_sampler: str = "direct",
    elph_vmc_sampler_burn_in: int = 100,
    elph_vmc_sampler_thin: int = 1,
    elph_vmc_sampler_n_walkers: int = 1024,
    elph_vmc_sampler_transition_rule: str = "psi-ratio",
    elph_vmc_sampler_sanitize_probabilities: bool = True,
    elph_vmc_torch_compile: bool = False,
    elph_vmc_torch_compile_mode: str = "default",
    elph_vmc_training_device: str = "auto",
    elph_vmc_compute_exact_diagnostics: bool = False,
    elph_vmc_export_frame_policy: str = "best_sampled_local_energy_last_1000",
    moment_alpha: bool = False,
    moment_alpha_basis: str = "raw",
    lanczos_scaling: bool = False,
    reorthogonalize: int = 1,
    reorthogonalization_chunk_size: int = 64,
    reorthogonalization_memory_fraction: float = 0.20,
):
    """Run MKCT with an exported electron-phonon NQS ground state.

    This is the explicit MKCT-NQS-ELPH workflow. It loads ``_elph_NQS`` caches
    produced by ``export_elph_nqs_artifacts``. With ``export_if_missing`` or
    ``overwrite_elph_nqs``, it first builds the molecular MKCT-ELPH Hamiltonian
    and exports compatible ELPH-NQS caches.
    """
    if elph_nqs_backend not in {"enumerated", "vmc"}:
        raise ValueError("elph_nqs_backend must be either 'enumerated' or 'vmc'.")
    if elph_nqs_backend == "vmc" and not elph_nqs_qubit_phonons:
        raise ValueError("ELPH VMC backend requires elph_nqs_qubit_phonons=True.")
    artifact_variant = _elph_nqs_encoder_variant_tag(
        use_qubit_phonon_nqs=(
            elph_vmc_phonon_parameterization
            if elph_nqs_backend == "vmc"
            else elph_nqs_qubit_phonons
        ),
        phonon_encoders=elph_phonon_encoders,
    )
    if elph_nqs_backend != "vmc" and int(elph_vmc_exact_init_epochs) > 0:
        artifact_variant = "_".join(
            part
            for part in (
                artifact_variant,
                _artifact_label_tag(f"exactinit_{elph_vmc_exact_init_epochs}"),
            )
            if part is not None
        )
    if elph_nqs_backend == "vmc":
        valid_vmc_parameterizations = {
            "qubit",
            "modewise",
            "naqs-joint-correction",
        }
        if elph_vmc_phonon_parameterization not in valid_vmc_parameterizations:
            raise ValueError(
                "elph_vmc_phonon_parameterization must be one of: "
                f"{', '.join(sorted(valid_vmc_parameterizations))}."
            )
        if elph_vmc_optimizer not in {"adam", "amsgrad", "sampled-sr", "hybrid-irl"}:
            raise ValueError(
                "elph_vmc_optimizer must be one of 'adam', 'amsgrad', or "
                "'sampled-sr', or 'hybrid-irl'."
            )
        if elph_vmc_sampler not in {
            "direct",
            "connected",
            "procedural-connected",
            "local-metropolis",
        }:
            raise ValueError(
                "elph_vmc_sampler must be one of 'direct', 'connected', "
                "'procedural-connected', or 'local-metropolis'."
            )
        variant_parts = [
            {
                "qubit": "qphonon",
                "modewise": "mphonon",
                "naqs-joint-correction": "naqsjoint",
            }[elph_vmc_phonon_parameterization],
            "vmc",
        ]
        encoded_tag = _elph_nqs_encoder_variant_tag(
            use_qubit_phonon_nqs=False,
            phonon_encoders=elph_phonon_encoders,
        )
        # use_qubit_phonon_nqs=False only to avoid unintended repeated prefix
        if encoded_tag is not None:
            variant_parts.append(encoded_tag)
        hidden_size_tag = _hidden_size_variant_tag(elph_nqs_hidden_size)
        if hidden_size_tag is not None:
            variant_parts.append(hidden_size_tag)
        if elph_vmc_phonon_vacuum_strategy != "physical":
            variant_parts.append(_artifact_label_tag(elph_vmc_phonon_vacuum_strategy))
        if elph_vmc_init_loss_mode != "log_phase":
            variant_parts.append(
                _artifact_label_tag(f"initloss_{elph_vmc_init_loss_mode}")
            )
        if int(elph_vmc_exact_init_epochs) > 0:
            variant_parts.append(
                _artifact_label_tag(f"exactinit_{elph_vmc_exact_init_epochs}")
            )
        if elph_vmc_optimizer != "adam":
            variant_parts.append(_artifact_label_tag(f"opt_{elph_vmc_optimizer}"))
            if elph_vmc_optimizer == "sampled-sr":
                variant_parts.append(_artifact_label_tag(f"srdamp_{elph_vmc_sr_damping:g}"))
                variant_parts.append(
                    _artifact_label_tag(f"srmax_{elph_vmc_sr_max_update_norm:g}")
                )
            if elph_vmc_optimizer == "hybrid-irl":
                variant_parts.append(
                    _artifact_label_tag(f"kdim_{elph_vmc_irl_krylov_dim}")
                )
                variant_parts.append(
                    _artifact_label_tag(f"kevery_{elph_vmc_irl_krylov_every}")
                )
                variant_parts.append(
                    _artifact_label_tag(f"deps_{elph_vmc_irl_overlap_eps:g}")
                )
                variant_parts.append(
                    _artifact_label_tag(f"dsteps_{elph_vmc_irl_distill_steps}")
                )
                variant_parts.append(
                    _artifact_label_tag(f"dlr_{elph_vmc_irl_distill_lr:g}")
                )
        if elph_vmc_sampler != "direct":
            variant_parts.append(_artifact_label_tag(f"sampler_{elph_vmc_sampler}"))
            if elph_vmc_sampler in {"procedural-connected", "local-metropolis"}:
                variant_parts.append(
                    _artifact_label_tag(f"walkers_{elph_vmc_sampler_n_walkers}")
                )
            variant_parts.append(_artifact_label_tag(f"burn_{elph_vmc_sampler_burn_in}"))
            variant_parts.append(_artifact_label_tag(f"thin_{elph_vmc_sampler_thin}"))
            variant_parts.append(_artifact_label_tag(elph_vmc_sampler_transition_rule))
            if not bool(elph_vmc_sampler_sanitize_probabilities):
                variant_parts.append(_artifact_label_tag("unsafeprobs"))
        if bool(elph_vmc_torch_compile):
            variant_parts.append(
                _artifact_label_tag(f"torchcompile_{elph_vmc_torch_compile_mode}")
            )
        label_tag = _artifact_label_tag(elph_vmc_artifact_label)
        if label_tag is not None:
            variant_parts.append(label_tag)
        artifact_variant = "_".join(variant_parts)
    export_summary = None
    export_elapsed_s = 0.0
    if overwrite_elph_nqs or (
        export_if_missing
        and not _elph_nqs_artifacts_present(
            data_name, path_root, artifact_variant=artifact_variant
        )
    ):
        started = time.perf_counter()
        export_summary = export_mkct_elph_nqs_artifacts(
            data_name,
            path_root=path_root,
            couplings=electron_phonon_couplings,
            phonon_frequencies=electron_phonon_frequencies,
            phonon_cutoffs=phonon_cutoffs,
            train_epochs=elph_nqs_train_epochs,
            lr=elph_nqs_lr,
            seed=elph_nqs_seed,
            use_mixed_nqs=elph_nqs_mixed and int(elph_nqs_train_epochs) > 0,
            nqs_hidden_size=elph_nqs_hidden_size,
            max_dense_dimension=elph_nqs_max_dense_dimension,
            electronic_initial_state=elph_nqs_initial_state,
            init_epochs=elph_nqs_init_epochs,
            phonon_encoders=elph_phonon_encoders,
            use_qubit_phonon_nqs=elph_nqs_qubit_phonons,
            nqs_backend=elph_nqs_backend,
            vmc_n_samples=elph_vmc_n_samples,
            vmc_n_samples_max=elph_vmc_n_samples_max,
            vmc_n_unq_samples_min=elph_vmc_n_unq_samples_min,
            vmc_n_unq_samples_max=elph_vmc_n_unq_samples_max,
            vmc_output_freq=elph_vmc_output_freq,
            vmc_max_export_dimension=elph_vmc_max_export_dimension,
            vmc_phonon_parameterization=elph_vmc_phonon_parameterization,
            vmc_exact_init_epochs=elph_vmc_exact_init_epochs,
            vmc_artifact_label=elph_vmc_artifact_label,
            vmc_phonon_vacuum_strategy=elph_vmc_phonon_vacuum_strategy,
            vmc_init_loss_mode=elph_vmc_init_loss_mode,
            vmc_optimizer=elph_vmc_optimizer,
            vmc_sr_damping=elph_vmc_sr_damping,
            vmc_sr_max_update_norm=elph_vmc_sr_max_update_norm,
            vmc_irl_krylov_dim=elph_vmc_irl_krylov_dim,
            vmc_irl_krylov_every=elph_vmc_irl_krylov_every,
            vmc_irl_overlap_eps=elph_vmc_irl_overlap_eps,
            vmc_irl_distill_steps=elph_vmc_irl_distill_steps,
            vmc_irl_distill_lr=elph_vmc_irl_distill_lr,
            vmc_irl_distill_grad_clip=elph_vmc_irl_distill_grad_clip,
            vmc_sampler=elph_vmc_sampler,
            vmc_sampler_burn_in=elph_vmc_sampler_burn_in,
            vmc_sampler_thin=elph_vmc_sampler_thin,
            vmc_sampler_n_walkers=elph_vmc_sampler_n_walkers,
            vmc_sampler_transition_rule=elph_vmc_sampler_transition_rule,
            vmc_sampler_sanitize_probabilities=(
                elph_vmc_sampler_sanitize_probabilities
            ),
            vmc_torch_compile=elph_vmc_torch_compile,
            vmc_torch_compile_mode=elph_vmc_torch_compile_mode,
            vmc_training_device=elph_vmc_training_device,
            vmc_compute_exact_diagnostics=elph_vmc_compute_exact_diagnostics,
            vmc_export_frame_policy=elph_vmc_export_frame_policy,
        )
        export_elapsed_s = time.perf_counter() - started
    post_export_cache_clear = _clear_accelerator_memory(
        f"ELPH-NQS export for {data_name}"
    )
    if export_summary is not None and export_summary.get("export_skipped", False):
        info = {
            "N_cutoff": None,
            "cutoff_tolerance": float(cutoff_tolerance),
            "history": [],
            "use_nqs": True,
            "electron_phonon_coupling": True,
            "broadening_eV": None,
            "moment_alpha": bool(moment_alpha),
            "moment_alpha_basis": moment_alpha_basis,
            "lanczos_scaling": bool(lanczos_scaling),
            "reorthogonalize": int(reorthogonalize),
            "reorthogonalization_chunk_size": int(reorthogonalization_chunk_size),
            "reorthogonalization_memory_fraction": float(
                reorthogonalization_memory_fraction
            ),
            "lanczos_center": np.nan,
            "lanczos_scale": np.nan,
            "workflow": "mkct_NQS_elph",
            "elph_nqs_artifact_variant": artifact_variant,
            "elph_nqs_result_variant": artifact_variant,
            "elph_nqs_exported": False,
            "elph_nqs_export_skipped": True,
            "elph_nqs_skip_reason": export_summary.get("skip_reason"),
            "elph_nqs_backend": elph_nqs_backend,
            "elph_nqs_export_elapsed_s": float(export_elapsed_s),
            "elph_nqs_encoding_elapsed_s": float(
                export_summary.get("encoding_elapsed_s", 0.0)
            ),
            "elph_nqs_training_elapsed_s": 0.0,
            "elph_nqs_sampling": export_summary.get("sampling"),
            "post_elph_export_cache_clear": post_export_cache_clear,
        }
        print(
            "Skipping MKCT-NQS-ELPH spectrum because ELPH VMC artifact export "
            f"was skipped: {info['elph_nqs_skip_reason']}",
            flush=True,
        )
        empty = np.asarray([], dtype=float)
        return (empty, empty, info) if return_info else (empty, empty)
    result = MKCT_AS(
        data_name,
        N_cutoff=N_cutoff,
        XLIM=XLIM,
        PLOT=PLOT,
        SAVE=SAVE,
        path_root=path_root,
        n_points=n_points,
        cutoff_tolerance=cutoff_tolerance,
        max_cutoff=max_cutoff,
        use_nqs=True,
        return_info=return_info,
        electron_phonon_coupling=True,
        electron_phonon_couplings=electron_phonon_couplings,
        electron_phonon_frequencies=electron_phonon_frequencies,
        phonon_cutoffs=phonon_cutoffs,
        elph_nqs_artifact_variant=artifact_variant,
        moment_alpha=moment_alpha,
        moment_alpha_basis=moment_alpha_basis,
        lanczos_scaling=lanczos_scaling,
        reorthogonalize=reorthogonalize,
        reorthogonalization_chunk_size=reorthogonalization_chunk_size,
        reorthogonalization_memory_fraction=reorthogonalization_memory_fraction,
    )
    if return_info:
        result[2]["elph_nqs_artifact_variant"] = artifact_variant
        result[2]["elph_nqs_result_variant"] = artifact_variant
        result[2]["elph_nqs_exported"] = export_summary is not None
        result[2]["elph_nqs_backend"] = elph_nqs_backend
        result[2]["elph_nqs_export_elapsed_s"] = float(export_elapsed_s)
        result[2]["post_elph_export_cache_clear"] = post_export_cache_clear
        result[2]["elph_nqs_encoding_elapsed_s"] = (
            0.0
            if export_summary is None
            else float(export_summary.get("encoding_elapsed_s", 0.0))
        )
        result[2]["elph_nqs_training_elapsed_s"] = (
            0.0
            if export_summary is None
            else float(export_summary.get("training_elapsed_s", 0.0))
        )
        if export_summary is not None:
            result[2]["elph_nqs_training_history"] = export_summary.get(
                "training_history"
            )
            result[2]["elph_nqs_training_curve_png"] = export_summary.get(
                "training_curve_png"
            )
            result[2]["elph_nqs_training_curve_pdf"] = export_summary.get(
                "training_curve_pdf"
            )
            result[2]["elph_nqs_sampling"] = export_summary.get("sampling")
            result[2]["elph_nqs_diagnostics"] = export_summary.get("diagnostics")
    return result
