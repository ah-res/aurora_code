"""Sparse electron-phonon product-space helpers for MKCT-NQS.

The MKCT routines operate on sparse matrices, so phonon degrees of freedom do
not need to be forced through the molecular ``InteractionOperator``.  These
helpers extend an already-restricted electronic basis with truncated phonon
Fock spaces and build

    H = H_el ⊗ I_ph + Σ_{i,α} g[i, α] n_i ⊗ (a_α† + a_α).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def load_coupling_matrix(source):
    """Load a spin-orbital by phonon-mode coupling matrix.

    ``source`` may already be array-like or may be a path to ``.npy``,
    ``.npz``, JSON, CSV, or whitespace-delimited text.
    """
    if source is None:
        raise ValueError("electron-phonon couplings are required.")
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix == ".npy":
            matrix = np.load(path)
        elif suffix == ".npz":
            data = np.load(path)
            if len(data.files) != 1:
                raise ValueError(
                    "Coupling .npz files must contain exactly one array."
                )
            matrix = data[data.files[0]]
        elif suffix == ".json":
            with path.open() as handle:
                matrix = json.load(handle)
        else:
            delimiter = "," if suffix == ".csv" else None
            matrix = np.loadtxt(path, delimiter=delimiter)
    else:
        matrix = source
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2:
        raise ValueError("electron-phonon couplings must be a 2D matrix.")
    return matrix


def parse_phonon_cutoffs(cutoffs, n_modes=None):
    """Return per-mode phonon cutoffs from an int, sequence, or CSV string."""
    if cutoffs is None:
        raise ValueError("phonon cutoffs are required.")
    if isinstance(cutoffs, str):
        values = [int(value.strip()) for value in cutoffs.split(",") if value.strip()]
    elif np.isscalar(cutoffs):
        if n_modes is None:
            values = [int(cutoffs)]
        else:
            values = [int(cutoffs)] * int(n_modes)
    else:
        values = [int(value) for value in cutoffs]
    if n_modes is not None and len(values) != int(n_modes):
        raise ValueError(
            f"Expected {n_modes} phonon cutoffs, received {len(values)}."
        )
    if any(value < 0 for value in values):
        raise ValueError("phonon cutoffs must be non-negative.")
    return tuple(values)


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


def _phonon_mode_operator(local_operator, mode_index, dimensions):
    """Embed one local phonon operator into the full phonon product space."""
    result = None
    for index, dimension in enumerate(dimensions):
        factor = (
            sp.csr_matrix(local_operator, dtype=np.complex128)
            if index == mode_index
            else sp.identity(dimension, dtype=np.complex128, format="csr")
        )
        result = factor if result is None else sp.kron(result, factor, format="csr")
    return result


def occupation_matrix(states, spin_orbital):
    """Build diagonal ``d_i†d_i`` from restricted NQS basis states."""
    if hasattr(states, "detach"):
        states = states.detach().cpu().numpy()
    states = np.asarray(states)
    if states.ndim != 2:
        raise ValueError("restricted states must be a 2D array.")
    spin_orbital = int(spin_orbital)
    if not 0 <= spin_orbital < states.shape[1]:
        raise ValueError("spin_orbital is outside the state dimension.")
    occupations = (states[:, spin_orbital] > 0).astype(float)
    return sp.diags(occupations, format="csr", dtype=np.complex128)


def extend_sparse_operators_with_electron_phonon(
    hamiltonian,
    dipoles,
    psi,
    states,
    couplings,
    phonon_cutoffs,
):
    """Extend electronic MKCT-NQS artifacts with electron-phonon coupling.

    Args:
        hamiltonian: Restricted electronic sparse Hamiltonian.
        dipoles: Restricted electronic dipole matrices.
        psi: Restricted electronic NQS wavefunction.
        states: Restricted electronic bitstrings in binary or signed encoding.
        couplings: Matrix ``g[i, alpha]`` with spin-orbitals along axis 0.
        phonon_cutoffs: Per-mode maximum Fock occupation.

    Returns:
        ``(hamiltonian_ep, dipoles_ep, psi_ep)``.
    """
    hamiltonian = sp.csr_matrix(hamiltonian, dtype=np.complex128)
    if hamiltonian.shape[0] != hamiltonian.shape[1]:
        raise ValueError("electronic Hamiltonian must be square.")
    electronic_dimension = hamiltonian.shape[0]

    if hasattr(states, "detach"):
        states = states.detach().cpu().numpy()
    states = np.asarray(states)
    if states.ndim != 2:
        raise ValueError("states must be a 2D array.")
    if states.shape[0] != electronic_dimension:
        raise ValueError("states must have one row per electronic basis state.")

    couplings = np.asarray(couplings, dtype=float)
    if couplings.ndim == 1:
        couplings = couplings[:, None]
    if couplings.ndim != 2:
        raise ValueError("couplings must be a 2D matrix.")
    n_spin_orbitals, n_modes = couplings.shape
    if states.shape[1] != n_spin_orbitals:
        raise ValueError(
            "coupling rows must match the number of spin-orbitals/qubits."
        )

    phonon_cutoffs = parse_phonon_cutoffs(phonon_cutoffs, n_modes=n_modes)
    phonon_dimensions = tuple(cutoff + 1 for cutoff in phonon_cutoffs)
    phonon_dimension = int(np.prod(phonon_dimensions, dtype=np.int64))
    phonon_identity = sp.identity(
        phonon_dimension, dtype=np.complex128, format="csr"
    )
    electronic_identity = sp.identity(
        electronic_dimension, dtype=np.complex128, format="csr"
    )

    coupled_hamiltonian = sp.kron(
        hamiltonian, phonon_identity, format="csr"
    )
    phonon_displacements = [
        _phonon_mode_operator(
            phonon_displacement(cutoff), mode_index, phonon_dimensions
        )
        for mode_index, cutoff in enumerate(phonon_cutoffs)
    ]
    occupation_operators = [
        occupation_matrix(states, spin_orbital)
        for spin_orbital in range(n_spin_orbitals)
    ]

    for spin_orbital, occupation in enumerate(occupation_operators):
        for mode_index, displacement in enumerate(phonon_displacements):
            coupling = couplings[spin_orbital, mode_index]
            if coupling != 0:
                coupled_hamiltonian += coupling * sp.kron(
                    occupation, displacement, format="csr"
                )
    coupled_hamiltonian = coupled_hamiltonian.tocsr()

    coupled_dipoles = [
        sp.kron(
            sp.csr_matrix(dipole, dtype=np.complex128),
            phonon_identity,
            format="csr",
        )
        for dipole in dipoles
    ]
    if any(dipole.shape != coupled_hamiltonian.shape for dipole in coupled_dipoles):
        raise ValueError("coupled dipoles must match the coupled Hamiltonian.")

    psi = np.asarray(psi, dtype=np.complex128).reshape(-1)
    if psi.size != electronic_dimension:
        raise ValueError("psi dimension must match the electronic Hamiltonian.")
    phonon_vacuum = np.zeros(phonon_dimension, dtype=np.complex128)
    phonon_vacuum[0] = 1.0
    coupled_psi = np.kron(psi, phonon_vacuum)
    norm = np.linalg.norm(coupled_psi)
    if norm == 0:
        raise ValueError("coupled wavefunction has zero norm.")
    coupled_psi /= norm
    return coupled_hamiltonian, coupled_dipoles, coupled_psi
