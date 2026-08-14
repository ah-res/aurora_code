"""Electron-phonon Hamiltonian helpers for saved molecular datasets."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp


def _reject_nqs(nqs):
    if nqs:
        raise NotImplementedError("NQS electron-phonon coupling is not implemented.")


def _dataset_dir(data_name, path_root):
    path = Path(path_root) / str(data_name)
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {path}")
    return path


def _require_pyscf_dataset(data_name, path_root):
    metadata = _load_active_space_metadata(data_name, path_root)
    backend = metadata.get("electronic_structure_backend")
    if backend != "pyscf":
        raise ValueError(
            "Electron-phonon coupling via pyscf.eph requires a molecular "
            f"dataset generated with backend='pyscf'; got {backend!r}."
        )
    dft_backend = metadata.get("dft_calculation", {}).get("backend")
    if dft_backend == "psi4":
        raise ValueError(
            "Electron-phonon coupling via pyscf.eph is incompatible with "
            "Psi4-generated vibrational inputs."
        )
    return metadata


def _reject_psi4_vibrational_metadata(data_name, path_root):
    dataset_dir = _dataset_dir(data_name, path_root)
    path = dataset_dir / f"{data_name}.hdf5"
    if not path.is_file():
        return
    with h5py.File(path, "r") as molecule_file:
        if "vibrational_data" not in molecule_file:
            return
        value = molecule_file["vibrational_data"][...]
    if getattr(value, "dtype", None) is not None and value.dtype.num == 0:
        return
    modes = json.loads(value.tobytes().decode("utf-8"))
    if isinstance(modes, dict) and modes.get("backend") == "psi4":
        raise ValueError(
            "Electron-phonon coupling via pyscf.eph is incompatible with "
            "Psi4-generated vibrational inputs."
        )


def _active_space_states_and_indices(metadata):
    n_alpha = int(metadata["n_alpha"])
    n_beta = int(metadata["n_beta"])
    n_spin_orbitals = 2 * len(metadata["active_orbitals"])

    # Match generate_mol_data(): netket Fock all_states, then alpha/beta mask.
    import netket as nk

    hilbert = nk.hilbert.Fock(n_max=1, N=n_spin_orbitals)
    states = np.asarray(hilbert.all_states(), dtype=np.int8)
    mask = (
        (states[:, 0::2].sum(axis=1) == n_alpha)
        & (states[:, 1::2].sum(axis=1) == n_beta)
    )
    sector_states = states[mask]
    expected = int(metadata.get("sector_dimension", sector_states.shape[0]))
    if sector_states.shape[0] != expected:
        raise ValueError(
            "Reconstructed active-space basis does not match metadata."
        )
    # Avoid hilbert.states_to_numbers here: NetKet/JAX may place the conversion
    # on GPU and allocate a very large device buffer for large active spaces.
    weights = (1 << np.arange(n_spin_orbitals - 1, -1, -1, dtype=np.int64))
    sector_indices = np.asarray(sector_states, dtype=np.int64) @ weights
    sector_indices = np.asarray(sector_indices, dtype=np.intp)
    return hilbert, sector_states, sector_indices


def _load_qubit_electronic_hamiltonian(data_name, dataset_dir):
    path = dataset_dir / f"{data_name}_qubit_hamiltonian.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing electronic Hamiltonian: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle)


def _electronic_hamiltonian_from_qubit(data_name, path_root, metadata):
    dataset_dir = _dataset_dir(data_name, path_root)
    qubit_hamiltonian = _load_qubit_electronic_hamiltonian(data_name, dataset_dir)
    hilbert, sector_states, sector_indices = _active_space_states_and_indices(metadata)

    from aurora_mkct.ops import PauliStrings

    print(
        "Electronic sparse Hamiltonian file is missing; reconstructing "
        f"{data_name} from the saved qubit Hamiltonian in memory.",
        flush=True,
    )
    pauli_hamiltonian = PauliStrings.from_aurora_mkct(hilbert, qubit_hamiltonian)
    sections = np.empty(sector_states.shape[0], dtype=np.int32)
    connected_states, matrix_elements = pauli_hamiltonian.get_conn_flattened(
        sector_states, sections
    )
    n_spin_orbitals = sector_states.shape[1]
    weights = (1 << np.arange(n_spin_orbitals - 1, -1, -1, dtype=np.int64))
    connected_indices = np.asarray(connected_states, dtype=np.int64) @ weights
    sector_columns = np.searchsorted(sector_indices, connected_indices)
    in_sector = sector_columns < sector_indices.size
    in_sector[in_sector] = (
        sector_indices[sector_columns[in_sector]] == connected_indices[in_sector]
    )
    row_counts = np.diff(np.concatenate(([0], sections)))
    rows = np.repeat(np.arange(sector_states.shape[0]), row_counts)
    hamiltonian = sp.csr_matrix(
        (
            np.asarray(matrix_elements[in_sector], dtype=np.complex128),
            (rows[in_sector], sector_columns[in_sector]),
        ),
        shape=(sector_states.shape[0], sector_states.shape[0]),
        dtype=np.complex128,
    )
    if np.max(np.abs((hamiltonian - hamiltonian.getH()).data), initial=0.0) > 1e-10:
        raise ValueError("The reconstructed electronic Hamiltonian is not Hermitian.")
    return hamiltonian


def load_electronic_hamiltonian(data_name, path_root="./molecules", nqs=False):
    """Load the saved electronic sparse Hamiltonian for ``data_name``.

    Args:
        data_name: Dataset stem returned by ``generate_mol_data()``.
        path_root: Directory containing molecular dataset folders.
        nqs: Reserved for future support. ``True`` raises ``NotImplementedError``.

    Returns:
        The electronic Hamiltonian as a complex CSR matrix.
    """
    _reject_nqs(nqs)
    metadata = _require_pyscf_dataset(data_name, path_root)
    dataset_dir = _dataset_dir(data_name, path_root)
    path = dataset_dir / f"{data_name}_ham_sp.pkl"
    if not path.is_file():
        hamiltonian = _electronic_hamiltonian_from_qubit(
            data_name, path_root, metadata
        )
    else:
        with path.open("rb") as handle:
            hamiltonian = sp.csr_matrix(pickle.load(handle), dtype=np.complex128)
    if hamiltonian.shape[0] != hamiltonian.shape[1]:
        raise ValueError("Electronic Hamiltonian must be square.")
    return hamiltonian


def load_vibrational_modes(data_name, path_root="./molecules", nqs=False):
    """Load vibrational metadata saved inside the dataset HDF5 file."""
    _reject_nqs(nqs)
    _require_pyscf_dataset(data_name, path_root)
    dataset_dir = _dataset_dir(data_name, path_root)
    path = dataset_dir / f"{data_name}.hdf5"
    if not path.is_file():
        raise FileNotFoundError(f"Missing molecular HDF5 file: {path}")
    with h5py.File(path, "r") as molecule_file:
        if "vibrational_data" not in molecule_file:
            raise ValueError("Dataset does not contain generated vibrational data.")
        value = molecule_file["vibrational_data"][...]
    if getattr(value, "dtype", None) is not None and value.dtype.num == 0:
        raise ValueError("Dataset vibrational_data is empty.")
    modes = json.loads(value.tobytes().decode("utf-8"))
    if not isinstance(modes, dict):
        raise ValueError("Stored vibrational_data is malformed.")
    _reject_psi4_vibrational_metadata(data_name, path_root)
    return modes


def _load_active_space_metadata(data_name, path_root):
    dataset_dir = _dataset_dir(data_name, path_root)
    path = dataset_dir / f"{data_name}_active_space.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing active-space metadata: {path}")
    with path.open() as handle:
        metadata = json.load(handle)
    return metadata


def load_active_space_states(data_name, path_root="./molecules", nqs=False):
    """Reconstruct the fixed-particle active-space basis used by ``ham_sp.pkl``."""
    _reject_nqs(nqs)
    metadata = _require_pyscf_dataset(data_name, path_root)
    _, sector_states, _ = _active_space_states_and_indices(metadata)
    return sector_states


def _load_molecular_scf_data(data_name, path_root):
    dataset_dir = _dataset_dir(data_name, path_root)
    path = dataset_dir / f"{data_name}.hdf5"
    if not path.is_file():
        raise FileNotFoundError(f"Missing molecular HDF5 file: {path}")
    with h5py.File(path, "r") as handle:
        atoms = [
            atom.tobytes().decode("utf-8")
            for atom in handle["geometry/atoms"][...]
        ]
        positions = np.asarray(handle["geometry/positions"][...], dtype=float)
        basis = handle["basis"][...].tobytes().decode("utf-8")
        charge = int(handle["charge"][...])
        multiplicity = int(handle["multiplicity"][...])
        mo_coeff = np.asarray(handle["canonical_orbitals"][...], dtype=float)
        mo_energy = np.asarray(handle["orbital_energies"][...], dtype=float)
    if multiplicity != 1:
        raise NotImplementedError(
            "Automatic pyscf.eph couplings currently support closed-shell "
            "singlet datasets only."
        )
    geometry = [
        (symbol, tuple(coordinate))
        for symbol, coordinate in zip(atoms, positions)
    ]
    return geometry, basis, charge, multiplicity, mo_coeff, mo_energy


def _calculate_pyscf_eph_matrix(data_name, path_root, nqs):
    _reject_nqs(nqs)
    metadata = _require_pyscf_dataset(data_name, path_root)
    _reject_psi4_vibrational_metadata(data_name, path_root)
    (
        geometry,
        basis,
        charge,
        multiplicity,
        mo_coeff,
        mo_energy,
    ) = _load_molecular_scf_data(data_name, path_root)

    from pyscf import eph, gto, scf

    mol = gto.M(
        atom=geometry,
        basis=basis,
        charge=charge,
        spin=multiplicity - 1,
        unit="Angstrom",
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.mo_coeff = mo_coeff
    mf.mo_energy = mo_energy
    mf.mo_occ = mf.get_occ(mo_energy, mo_coeff)
    mf.e_tot = metadata.get("operator_hf_energy")
    mf.converged = True

    eph_matrix, frequencies_hartree = eph.EPH(mf).kernel(mo_rep=True)
    return metadata, np.asarray(eph_matrix), np.asarray(frequencies_hartree)


def _active_diagonal_eph_couplings(metadata, eph_matrix):
    active_orbitals = [int(index) for index in metadata["active_orbitals"]]
    active_diagonal = eph_matrix[:, active_orbitals, active_orbitals]
    if np.max(np.abs(active_diagonal.imag), initial=0.0) > 1e-8:
        raise ValueError("pyscf.eph returned complex diagonal couplings.")
    active_diagonal = np.real(active_diagonal)

    couplings = np.empty((2 * len(active_orbitals), active_diagonal.shape[0]))
    couplings[0::2, :] = active_diagonal.T
    couplings[1::2, :] = active_diagonal.T
    return couplings


def _active_full_eph_couplings(metadata, eph_matrix):
    active_orbitals = [int(index) for index in metadata["active_orbitals"]]
    active = np.asarray(eph_matrix[:, active_orbitals, :][:, :, active_orbitals])
    max_antihermitian = np.max(
        np.abs(active - np.swapaxes(active.conj(), 1, 2)), initial=0.0
    )
    if max_antihermitian > 1e-8:
        raise ValueError(
            "pyscf.eph returned a non-Hermitian active-space coupling block "
            f"(max anti-Hermitian element {max_antihermitian:.3e})."
        )
    active = 0.5 * (active + np.swapaxes(active.conj(), 1, 2))

    n_active = len(active_orbitals)
    n_modes = active.shape[0]
    couplings = np.zeros(
        (2 * n_active, 2 * n_active, n_modes), dtype=np.complex128
    )
    for p in range(n_active):
        for q in range(n_active):
            couplings[2 * p, 2 * q, :] = active[:, p, q]
            couplings[2 * p + 1, 2 * q + 1, :] = active[:, p, q]
    if np.max(np.abs(couplings.imag), initial=0.0) <= 1e-12:
        couplings = np.real(couplings)
    return couplings


def calculate_pyscf_eph_couplings_and_frequencies(
    data_name, path_root="./molecules", nqs=False, coupling_model="diagonal"
):
    """Calculate active-space EPH couplings and mode frequencies in Hartree.

    ``coupling_model="diagonal"`` returns the historical Holstein-like
    ``g[i, alpha]`` density coupling. ``"full-one-body"`` returns
    ``g[p, q, alpha]`` for spin-conserving orbital relaxation terms.
    """
    metadata, eph_matrix, frequencies_hartree = _calculate_pyscf_eph_matrix(
        data_name, path_root, nqs
    )
    if coupling_model == "diagonal":
        couplings = _active_diagonal_eph_couplings(metadata, eph_matrix)
    elif coupling_model == "full-one-body":
        couplings = _active_full_eph_couplings(metadata, eph_matrix)
    else:
        raise ValueError(
            "coupling_model must be either 'diagonal' or 'full-one-body'."
        )
    return couplings, frequencies_hartree


def calculate_pyscf_eph_couplings(
    data_name, path_root="./molecules", nqs=False, coupling_model="diagonal"
):
    """Calculate active-space EPH couplings with ``pyscf.eph``."""
    couplings, _ = calculate_pyscf_eph_couplings_and_frequencies(
        data_name, path_root=path_root, nqs=nqs, coupling_model=coupling_model
    )
    return couplings


def parse_phonon_cutoffs(cutoffs, n_modes=None):
    """Return per-mode phonon cutoffs from an int, sequence, or CSV string."""
    if cutoffs is None:
        raise ValueError("phonon cutoffs are required.")
    if isinstance(cutoffs, str):
        values = [int(value.strip()) for value in cutoffs.split(",") if value.strip()]
        # CLI callers pass a string; keep single-value input equivalent to an int.
        if n_modes is not None and len(values) == 1:
            values = values * int(n_modes)
    elif np.isscalar(cutoffs):
        values = [int(cutoffs)] if n_modes is None else [int(cutoffs)] * int(n_modes)
    else:
        values = [int(value) for value in cutoffs]
    if n_modes is not None and len(values) != int(n_modes):
        raise ValueError(
            f"Expected {n_modes} phonon cutoffs, received {len(values)}."
        )
    if any(value < 0 for value in values):
        raise ValueError("phonon cutoffs must be non-negative.")
    return tuple(values)


def select_modes_huang_rhys(omega, g, cutoff=0.01):
    """Select modes by cumulative Huang-Rhys factor."""
    omega = np.asarray(omega, dtype=float).reshape(-1)
    g = np.asarray(g, dtype=float).reshape(-1)
    if omega.shape != g.shape:
        raise ValueError("omega and g must have the same shape.")
    if np.any(omega <= 0):
        raise ValueError("omega values must be positive vibrational energies.")
    if not 0 <= cutoff <= 1:
        raise ValueError("cutoff must be between 0 and 1.")

    s_all = g ** 2 / (2.0 * omega ** 3)
    order = np.argsort(s_all)[::-1]
    total_s = float(np.sum(s_all))
    target = (1.0 - cutoff) * total_s
    selected = np.zeros(omega.size, dtype=bool)
    cumulative = 0.0
    for mode_index in order:
        if total_s <= 0.0:
            break
        selected[mode_index] = True
        cumulative += float(s_all[mode_index])
        if cumulative >= target:
            break

    print(
        "Huang-Rhys mode selection "
        f"(cutoff={cutoff:g}, total_S={total_s:.8e}, target={target:.8e})"
    )
    print("mode, frequency_cm^-1, g_hartree, S, cumulative_S, status")
    cumulative = 0.0
    for mode_index in order:
        cumulative += float(s_all[mode_index])
        frequency_cm1 = omega[mode_index] * 219474.6313705
        status = "KEPT" if selected[mode_index] else "DISCARDED"
        print(
            f"{mode_index}, {frequency_cm1:.8f}, {g[mode_index]:.12e}, "
            f"{s_all[mode_index]:.12e}, {cumulative:.12e}, {status}"
        )

    selected_indices = np.flatnonzero(selected)
    return selected_indices, omega[selected], g[selected], s_all


def select_huang_rhys_modes_for_couplings(
    couplings,
    frequencies_hartree,
    phonon_cutoffs,
    cutoff=0.01,
):
    """Filter coupling columns by cumulative Huang-Rhys factor."""
    couplings = np.asarray(couplings)
    if couplings.ndim not in (2, 3):
        raise ValueError("couplings must be a 2D matrix or 3D one-body tensor.")
    frequencies_hartree = np.asarray(frequencies_hartree, dtype=float).reshape(-1)
    mode_axis = 1 if couplings.ndim == 2 else 2
    if frequencies_hartree.size != couplings.shape[mode_axis]:
        raise ValueError(
            "Number of frequencies must match the number of coupling modes."
        )

    cutoffs = np.asarray(
        parse_phonon_cutoffs(phonon_cutoffs, n_modes=couplings.shape[mode_axis]),
        dtype=int,
    )
    # Use RMS/Frobenius mode strength for both diagonal and one-body tensors.
    mode_g = np.sqrt(np.mean(np.abs(couplings) ** 2, axis=tuple(range(mode_axis))))
    selected, _, _, s_all = select_modes_huang_rhys(
        frequencies_hartree, mode_g, cutoff=cutoff
    )
    return (
        couplings[:, selected] if couplings.ndim == 2 else couplings[:, :, selected],
        tuple(int(value) for value in cutoffs[selected]),
        selected,
        mode_g,
        s_all,
    )


def phonon_displacement(cutoff):
    """Return the truncated ``a† + a`` matrix for one phonon mode."""
    cutoff = int(cutoff)
    if cutoff < 0:
        raise ValueError("phonon cutoff must be non-negative.")
    dimension = cutoff + 1
    values = np.sqrt(np.arange(1, dimension, dtype=float))
    return sp.diags(
        [values, values],
        offsets=[1, -1],
        shape=(dimension, dimension),
        dtype=np.complex128,
        format="csr",
    )


def phonon_number(cutoff):
    """Return the truncated ``a†a`` matrix for one phonon mode."""
    cutoff = int(cutoff)
    if cutoff < 0:
        raise ValueError("phonon cutoff must be non-negative.")
    dimension = cutoff + 1
    return sp.diags(
        np.arange(dimension, dtype=float),
        dtype=np.complex128,
        format="csr",
    )


def _phonon_mode_operator(local_operator, mode_index, dimensions):
    result = None
    for index, dimension in enumerate(dimensions):
        factor = (
            sp.csr_matrix(local_operator, dtype=np.complex128)
            if index == mode_index
            else sp.identity(dimension, dtype=np.complex128, format="csr")
        )
        result = factor if result is None else sp.kron(result, factor, format="csr")
    return result


def _orthonormalize_encoder(encoder, mode_index):
    encoder = np.asarray(encoder, dtype=np.complex128)
    if encoder.ndim != 2:
        raise ValueError(f"encoder {mode_index} must be a 2D matrix.")
    if encoder.shape[0] < 1 or encoder.shape[1] < 1:
        raise ValueError(f"encoder {mode_index} must have nonzero dimensions.")
    if encoder.shape[1] > encoder.shape[0]:
        raise ValueError(
            f"encoder {mode_index} cannot have more encoded than full levels."
        )
    q, r = np.linalg.qr(encoder)
    signs = np.sign(np.real(np.diag(r)))
    signs[signs == 0] = 1.0
    return q[:, : encoder.shape[1]] * signs[: encoder.shape[1]]


def _encoded_local_operator(local_operator, encoder):
    local = sp.csr_matrix(local_operator, dtype=np.complex128).toarray()
    return sp.csr_matrix(encoder.conj().T @ local @ encoder, dtype=np.complex128)


def identity_phonon_encoders(n_modes, full_levels, encoded_levels):
    """Return per-mode encoders selecting the lowest Fock levels."""
    n_modes = int(n_modes)
    full_levels = int(full_levels)
    encoded_levels = int(encoded_levels)
    if n_modes < 1:
        raise ValueError("n_modes must be positive.")
    if full_levels < 1 or encoded_levels < 1:
        raise ValueError("full and encoded phonon levels must be positive.")
    if encoded_levels > full_levels:
        raise ValueError("encoded phonon levels cannot exceed full phonon levels.")
    encoder = np.eye(full_levels, encoded_levels, dtype=np.complex128)
    return tuple(encoder.copy() for _ in range(n_modes))


def occupation_matrix(states, spin_orbital):
    """Build diagonal ``n_i`` from active-space bitstrings."""
    states = np.asarray(states)
    if states.ndim != 2:
        raise ValueError("states must be a 2D array.")
    spin_orbital = int(spin_orbital)
    if not 0 <= spin_orbital < states.shape[1]:
        raise ValueError("spin_orbital is outside the state dimension.")
    occupations = (states[:, spin_orbital] > 0).astype(float)
    return sp.diags(occupations, format="csr", dtype=np.complex128)


def one_body_matrix(states, coefficients, atol=1e-12):
    """Build ``Σ_pq coefficients[p,q] c†_p c_q`` in the active determinant basis."""
    states = np.asarray(states)
    if states.ndim != 2:
        raise ValueError("states must be a 2D array.")
    coefficients = np.asarray(coefficients, dtype=np.complex128)
    if coefficients.shape != (states.shape[1], states.shape[1]):
        raise ValueError("coefficients must have shape (n_spin_orbitals, n_spin_orbitals).")

    index_by_state = {tuple(int(bit) for bit in state): index for index, state in enumerate(states)}
    rows = []
    cols = []
    data = []
    for col, ket in enumerate(states.astype(np.int8, copy=False)):
        for p in range(states.shape[1]):
            for q in range(states.shape[1]):
                coefficient = coefficients[p, q]
                if abs(coefficient) <= atol:
                    continue
                if p == q:
                    if ket[q] > 0:
                        rows.append(col)
                        cols.append(col)
                        data.append(coefficient)
                    continue
                if ket[q] == 0 or ket[p] != 0:
                    continue
                after_annihilation = ket.copy()
                annihilation_sign = -1 if int(np.sum(after_annihilation[:q])) % 2 else 1
                after_annihilation[q] = 0
                creation_sign = -1 if int(np.sum(after_annihilation[:p])) % 2 else 1
                after_annihilation[p] = 1
                row = index_by_state.get(tuple(int(bit) for bit in after_annihilation))
                if row is None:
                    continue
                rows.append(row)
                cols.append(col)
                data.append(coefficient * annihilation_sign * creation_sign)
    return sp.csr_matrix(
        (data, (rows, cols)),
        shape=(states.shape[0], states.shape[0]),
        dtype=np.complex128,
    )


def _coupling_electronic_operators(states, couplings):
    couplings = np.asarray(couplings)
    if couplings.ndim == 1:
        couplings = couplings[:, None]
    if couplings.ndim == 2:
        n_spin_orbitals, n_modes = couplings.shape
        if states.shape[1] != n_spin_orbitals:
            raise ValueError(
                "coupling rows must match the number of spin-orbitals/qubits."
            )
        return tuple(
            sp.diags(states @ couplings[:, mode_index], dtype=np.complex128, format="csr")
            for mode_index in range(n_modes)
        )
    if couplings.ndim == 3:
        n_spin_orbitals, n_spin_orbitals_col, n_modes = couplings.shape
        if n_spin_orbitals != n_spin_orbitals_col:
            raise ValueError("one-body couplings must be square in spin-orbital axes.")
        if states.shape[1] != n_spin_orbitals:
            raise ValueError(
                "coupling tensor axes must match the number of spin-orbitals/qubits."
            )
        return tuple(
            one_body_matrix(states, couplings[:, :, mode_index])
            for mode_index in range(n_modes)
        )
    raise ValueError("couplings must be a 2D matrix or 3D one-body tensor.")


def _coupling_n_modes(couplings):
    couplings = np.asarray(couplings)
    if couplings.ndim == 1:
        return 1
    if couplings.ndim == 2:
        return couplings.shape[1]
    if couplings.ndim == 3:
        return couplings.shape[2]
    raise ValueError("couplings must be a 2D matrix or 3D one-body tensor.")


def build_conventional_electron_phonon_hamiltonian(
    electronic_hamiltonian,
    states,
    couplings,
    phonon_cutoffs,
    nqs=False,
    phonon_frequencies=None,
):
    """Build ``H_el⊗I + I⊗H_ph + Σ_iα g[i,α] n_i⊗(a†_α+a_α)``.

    Args:
        electronic_hamiltonian: Active-space electronic sparse Hamiltonian.
        states: Active-space bitstrings in the same order as the Hamiltonian.
        couplings: Matrix ``g[i, alpha]`` with spin-orbitals along axis 0.
        phonon_cutoffs: Per-mode maximum Fock occupation.
        phonon_frequencies: Per-mode harmonic frequencies in Hartree.
        nqs: Reserved for future support. ``True`` raises ``NotImplementedError``.
    """
    _reject_nqs(nqs)
    electronic_hamiltonian = sp.csr_matrix(
        electronic_hamiltonian, dtype=np.complex128
    )
    if electronic_hamiltonian.shape[0] != electronic_hamiltonian.shape[1]:
        raise ValueError("electronic_hamiltonian must be square.")
    electronic_dimension = electronic_hamiltonian.shape[0]

    states = np.asarray(states)
    if states.ndim != 2:
        raise ValueError("states must be a 2D array.")
    if states.shape[0] != electronic_dimension:
        raise ValueError("states must have one row per electronic basis state.")

    couplings = np.asarray(couplings)
    n_modes = _coupling_n_modes(couplings)
    coupling_operators = _coupling_electronic_operators(states, couplings)
    if phonon_frequencies is None:
        raise ValueError("phonon_frequencies are required.")
    phonon_frequencies = np.asarray(phonon_frequencies, dtype=float).reshape(-1)
    if phonon_frequencies.size != n_modes:
        raise ValueError(
            "phonon_frequencies must include one value per coupling mode."
        )
    if np.any(phonon_frequencies < 0):
        raise ValueError("phonon_frequencies must be non-negative.")

    phonon_cutoffs = parse_phonon_cutoffs(phonon_cutoffs, n_modes=n_modes)
    phonon_dimensions = tuple(cutoff + 1 for cutoff in phonon_cutoffs)
    phonon_dimension = int(np.prod(phonon_dimensions, dtype=np.int64))
    phonon_identity = sp.identity(
        phonon_dimension, dtype=np.complex128, format="csr"
    )

    hamiltonian = sp.kron(electronic_hamiltonian, phonon_identity, format="csr")
    electronic_identity = sp.identity(
        electronic_dimension, dtype=np.complex128, format="csr"
    )
    for mode_index, (cutoff, frequency) in enumerate(
        zip(phonon_cutoffs, phonon_frequencies)
    ):
        if frequency != 0:
            number = _phonon_mode_operator(
                phonon_number(cutoff), mode_index, phonon_dimensions
            )
            hamiltonian += frequency * sp.kron(
                electronic_identity, number, format="csr"
            )

    displacements = [
        _phonon_mode_operator(
            phonon_displacement(cutoff), mode_index, phonon_dimensions
        )
        for mode_index, cutoff in enumerate(phonon_cutoffs)
    ]
    for coupling_operator, displacement in zip(coupling_operators, displacements):
        if coupling_operator.nnz:
            hamiltonian += sp.kron(coupling_operator, displacement, format="csr")
    return hamiltonian.tocsr()


def build_encoded_conventional_electron_phonon_hamiltonian(
    electronic_hamiltonian,
    states,
    couplings,
    phonon_frequencies,
    encoders,
    nqs=False,
):
    """Build the molecular elph Hamiltonian in an encoded phonon basis.

    Each encoder maps a full local Fock basis into the retained local basis for
    one mode. The molecular coupling convention is unchanged: ``couplings``
    already contains the displacement prefactor in Hartree.
    """
    _reject_nqs(nqs)
    electronic_hamiltonian = sp.csr_matrix(
        electronic_hamiltonian, dtype=np.complex128
    )
    if electronic_hamiltonian.shape[0] != electronic_hamiltonian.shape[1]:
        raise ValueError("electronic_hamiltonian must be square.")
    electronic_dimension = electronic_hamiltonian.shape[0]

    states = np.asarray(states)
    if states.ndim != 2:
        raise ValueError("states must be a 2D array.")
    if states.shape[0] != electronic_dimension:
        raise ValueError("states must have one row per electronic basis state.")

    couplings = np.asarray(couplings)
    n_modes = _coupling_n_modes(couplings)
    coupling_operators = _coupling_electronic_operators(states, couplings)

    phonon_frequencies = np.asarray(phonon_frequencies, dtype=float).reshape(-1)
    if phonon_frequencies.size != n_modes:
        raise ValueError(
            "phonon_frequencies must include one value per coupling mode."
        )
    if np.any(phonon_frequencies < 0):
        raise ValueError("phonon_frequencies must be non-negative.")
    if len(encoders) != n_modes:
        raise ValueError("encoders must include one matrix per coupling mode.")

    encoders = tuple(
        _orthonormalize_encoder(encoder, mode_index)
        for mode_index, encoder in enumerate(encoders)
    )
    full_cutoffs = tuple(encoder.shape[0] - 1 for encoder in encoders)
    encoded_dimensions = tuple(encoder.shape[1] for encoder in encoders)
    phonon_dimension = int(np.prod(encoded_dimensions, dtype=np.int64))
    phonon_identity = sp.identity(
        phonon_dimension, dtype=np.complex128, format="csr"
    )

    hamiltonian = sp.kron(electronic_hamiltonian, phonon_identity, format="csr")
    electronic_identity = sp.identity(
        electronic_dimension, dtype=np.complex128, format="csr"
    )

    encoded_numbers = []
    encoded_displacements = []
    for mode_index, (encoder, cutoff) in enumerate(zip(encoders, full_cutoffs)):
        encoded_numbers.append(
            _phonon_mode_operator(
                _encoded_local_operator(phonon_number(cutoff), encoder),
                mode_index,
                encoded_dimensions,
            )
        )
        encoded_displacements.append(
            _phonon_mode_operator(
                _encoded_local_operator(phonon_displacement(cutoff), encoder),
                mode_index,
                encoded_dimensions,
            )
        )

    for frequency, number in zip(phonon_frequencies, encoded_numbers):
        if frequency != 0:
            hamiltonian += frequency * sp.kron(
                electronic_identity, number, format="csr"
            )

    for coupling_operator, displacement in zip(
        coupling_operators, encoded_displacements
    ):
        if coupling_operator.nnz:
            hamiltonian += sp.kron(coupling_operator, displacement, format="csr")
    return hamiltonian.tocsr()


def build_half_encoded_conventional_electron_phonon_hamiltonian(
    electronic_hamiltonian,
    states,
    couplings,
    phonon_frequencies,
    encoders,
    target_mode,
    nqs=False,
):
    """Build a molecular elph Hamiltonian with one full local phonon mode.

    All modes except ``target_mode`` are projected by their encoders. The target
    mode remains in the full local Fock basis so the encoder residual can test
    directions outside the current retained subspace.
    """
    _reject_nqs(nqs)
    target_mode = int(target_mode)
    electronic_hamiltonian = sp.csr_matrix(
        electronic_hamiltonian, dtype=np.complex128
    )
    if electronic_hamiltonian.shape[0] != electronic_hamiltonian.shape[1]:
        raise ValueError("electronic_hamiltonian must be square.")
    electronic_dimension = electronic_hamiltonian.shape[0]

    states = np.asarray(states)
    if states.ndim != 2:
        raise ValueError("states must be a 2D array.")
    if states.shape[0] != electronic_dimension:
        raise ValueError("states must have one row per electronic basis state.")

    couplings = np.asarray(couplings)
    n_modes = _coupling_n_modes(couplings)
    coupling_operators = _coupling_electronic_operators(states, couplings)
    if not 0 <= target_mode < n_modes:
        raise ValueError("target_mode is out of range.")

    phonon_frequencies = np.asarray(phonon_frequencies, dtype=float).reshape(-1)
    if phonon_frequencies.size != n_modes:
        raise ValueError(
            "phonon_frequencies must include one value per coupling mode."
        )
    if np.any(phonon_frequencies < 0):
        raise ValueError("phonon_frequencies must be non-negative.")
    if len(encoders) != n_modes:
        raise ValueError("encoders must include one matrix per coupling mode.")

    encoders = tuple(
        _orthonormalize_encoder(encoder, mode_index)
        for mode_index, encoder in enumerate(encoders)
    )
    full_levels = tuple(encoder.shape[0] for encoder in encoders)
    encoded_dimensions = tuple(encoder.shape[1] for encoder in encoders)
    dimensions = tuple(
        full_levels[index] if index == target_mode else encoded_dimensions[index]
        for index in range(n_modes)
    )
    phonon_dimension = int(np.prod(dimensions, dtype=np.int64))
    phonon_identity = sp.identity(
        phonon_dimension, dtype=np.complex128, format="csr"
    )

    hamiltonian = sp.kron(electronic_hamiltonian, phonon_identity, format="csr")
    electronic_identity = sp.identity(
        electronic_dimension, dtype=np.complex128, format="csr"
    )

    numbers = []
    displacements = []
    for mode_index, encoder in enumerate(encoders):
        cutoff = full_levels[mode_index] - 1
        if mode_index == target_mode:
            number_local = phonon_number(cutoff)
            displacement_local = phonon_displacement(cutoff)
        else:
            number_local = _encoded_local_operator(phonon_number(cutoff), encoder)
            displacement_local = _encoded_local_operator(
                phonon_displacement(cutoff), encoder
            )
        numbers.append(_phonon_mode_operator(number_local, mode_index, dimensions))
        displacements.append(
            _phonon_mode_operator(displacement_local, mode_index, dimensions)
        )

    for frequency, number in zip(phonon_frequencies, numbers):
        if frequency != 0:
            hamiltonian += frequency * sp.kron(
                electronic_identity, number, format="csr"
            )

    for coupling_operator, displacement in zip(coupling_operators, displacements):
        if coupling_operator.nnz:
            hamiltonian += sp.kron(coupling_operator, displacement, format="csr")
    return hamiltonian.tocsr()


def build_electron_phonon_hamiltonian(
    data_name,
    couplings=None,
    phonon_cutoffs=None,
    path_root="./molecules",
    nqs=False,
    phonon_frequencies=None,
):
    """Load saved electronic data and build the electron-phonon Hamiltonian."""
    _reject_nqs(nqs)
    if phonon_cutoffs is None:
        raise ValueError("phonon_cutoffs are required.")
    if couplings is None:
        couplings, phonon_frequencies = calculate_pyscf_eph_couplings_and_frequencies(
            data_name, path_root=path_root
        )
    elif phonon_frequencies is None:
        _, phonon_frequencies = calculate_pyscf_eph_couplings_and_frequencies(
            data_name, path_root=path_root
        )
    electronic_hamiltonian = load_electronic_hamiltonian(
        data_name, path_root=path_root
    )
    states = load_active_space_states(data_name, path_root=path_root)
    return build_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        couplings,
        phonon_cutoffs,
        phonon_frequencies=phonon_frequencies,
    )
