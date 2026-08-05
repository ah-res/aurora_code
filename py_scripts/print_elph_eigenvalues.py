"""Print low-lying electronic and electron-phonon Hamiltonian eigenvalues."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

HARTREE_TO_EV = 27.211386245988
KB_HARTREE_PER_K = 3.166811563e-6

parser = argparse.ArgumentParser(
    description=(
        "Print the lowest eigenvalues of a saved electronic Hamiltonian and "
        "its electron-phonon product-space Hamiltonian."
    )
)
parser.add_argument(
    "--data-name",
    default="NH3_sto3g_8_7_pyscf",
    help="Qualified molecular dataset name (default: NH3_sto3g_8_7_pyscf).",
)
parser.add_argument(
    "--path-root",
    default="./molecules",
    help="Molecular dataset root (default: ./molecules).",
)
parser.add_argument(
    "--phonon-cutoffs",
    default="1",
    help=(
        "Per-mode phonon Fock cutoffs for the electron-phonon Hamiltonian. "
        "A single value is broadcast to all modes (default: 1)."
    ),
)
parser.add_argument(
    "--electron-phonon-couplings",
    default=None,
    help=(
        "Optional .npy file containing explicit g[i, alpha] couplings. "
        "If omitted, couplings are calculated with pyscf.eph."
    ),
)
parser.add_argument(
    "-k",
    "--num-eigenvalues",
    type=int,
    default=10,
    help="Number of lowest eigenvalues to print (default: 10).",
)
parser.add_argument(
    "--eigsh-tol",
    type=float,
    default=1e-10,
    help="ARPACK eigsh tolerance (default: 1e-6).",
)
parser.add_argument(
    "--eigsh-maxiter",
    type=int,
    default=1000,
    help="ARPACK eigsh iteration cap (default: 1000).",
)
parser.add_argument(
    "--temperature-k",
    type=float,
    default=298.15,
    help="Temperature for Boltzmann weights in Kelvin (default: 298.15).",
)
parser.add_argument(
    "--boltzmann-cutoff",
    type=float,
    default=0.01,
    help=(
        "Mark printed eigenstates with Boltzmann coefficient at least this "
        "value relative to their ground state (default: 0.01, i.e. 1%%)."
    ),
)
parser.add_argument(
    "--elph-mode-hr-cutoff",
    type=float,
    default=0.01,
    help=(
        "Discard at most this fraction of cumulative Huang-Rhys weight for "
        "ELPH mode selection (default: 0.01)."
    ),
)
parser.add_argument(
    "--skip-electronic",
    action="store_true",
    help="Only solve the electron-phonon Hamiltonian.",
)
parser.add_argument(
    "--skip-elph",
    action="store_true",
    help="Only solve the electronic Hamiltonian.",
)


def solve_lowest(matrix, count, tol, maxiter, v0=None):
    if count >= matrix.shape[0]:
        raise ValueError("num_eigenvalues must be smaller than matrix dimension.")
    values = spla.eigsh(
        matrix,
        k=count,
        which="SA",
        return_eigenvectors=False,
        tol=tol,
        maxiter=maxiter,
        v0=v0,
    )
    return np.sort(np.real_if_close(values).real)


def boltzmann_coefficients(values, temperature_k):
    if temperature_k <= 0:
        raise ValueError("temperature-k must be positive.")
    deltas = values - values[0]
    beta_delta = deltas / (KB_HARTREE_PER_K * temperature_k)
    beta_delta = np.minimum(beta_delta, 700.0)
    coefficients = np.exp(-beta_delta)
    coefficients[0] = 1.0
    probabilities = coefficients / np.sum(coefficients)
    return coefficients, probabilities


def print_values(label, values, temperature_k, boltzmann_cutoff):
    if not 0 <= boltzmann_cutoff <= 1:
        raise ValueError("boltzmann-cutoff must be between 0 and 1.")
    reference = values[0]
    coefficients, probabilities = boltzmann_coefficients(values, temperature_k)
    selected = coefficients >= boltzmann_cutoff
    print(label)
    print(
        "index, energy_hartree, delta_hartree, delta_eV, "
        "boltzmann_coeff_GS_1, boltzmann_probability_printed, selected"
    )
    for index, value in enumerate(values):
        delta = value - reference
        print(
            f"{index:2d}, {value: .12f}, {delta: .12e}, "
            f"{delta * HARTREE_TO_EV: .12e}, "
            f"{coefficients[index]: .12e}, {probabilities[index]: .12e}, "
            f"{bool(selected[index])}"
        )
    selected_indices = np.flatnonzero(selected)
    print(
        f"Selected {selected_indices.size}/{values.size} printed states with "
        f"Boltzmann coefficient >= {boltzmann_cutoff:g}: "
        f"{selected_indices.tolist()}"
    )


def load_and_filter_elph_modes(args):
    from aurora_mkct.elph import (
        calculate_pyscf_eph_couplings_and_frequencies,
        select_huang_rhys_modes_for_couplings,
    )

    calculated_couplings, frequencies_hartree = (
        calculate_pyscf_eph_couplings_and_frequencies(
            args.data_name, path_root=args.path_root
        )
    )
    explicit_couplings = None
    if args.electron_phonon_couplings is not None:
        explicit_couplings = np.asarray(
            np.load(args.electron_phonon_couplings), dtype=float
        )
        if explicit_couplings.ndim != 2:
            raise ValueError("electron-phonon couplings must be a 2D array.")
        if explicit_couplings.shape[1] != frequencies_hartree.size:
            raise ValueError(
                "Explicit electron-phonon couplings must include one column per "
                "PySCF vibrational mode when Huang-Rhys mode filtering is enabled."
            )

    couplings = calculated_couplings if explicit_couplings is None else explicit_couplings
    filtered_couplings, filtered_cutoffs, selected_modes, mode_g, s_all = (
        select_huang_rhys_modes_for_couplings(
            couplings,
            frequencies_hartree,
            args.phonon_cutoffs,
            cutoff=args.elph_mode_hr_cutoff,
        )
    )
    print(
        "ELPH Huang-Rhys mode filter: "
        f"selected {selected_modes.size}/{frequencies_hartree.size} modes."
    )
    selected_set = set(selected_modes.tolist())
    for mode_index, s_value in enumerate(s_all):
        status = "keep" if mode_index in selected_set else "drop"
        print(
            f"  mode {mode_index}: omega={frequencies_hartree[mode_index]:.8e} Eh, "
            f"g_rms={mode_g[mode_index]:.8e} Eh, S={s_value:.8e}, {status}"
        )
    filtered_frequencies = frequencies_hartree[selected_modes]
    return filtered_couplings, filtered_frequencies, filtered_cutoffs


def main():
    args = parser.parse_args()
    if args.skip_electronic and args.skip_elph:
        raise ValueError("Cannot skip both electronic and electron-phonon solves.")

    from aurora_mkct.elph import build_electron_phonon_hamiltonian
    from aurora_mkct.mkct.utils_mkct import (
        _electron_phonon_ground_guess,
        _load_mkct_operators,
    )

    electronic_hamiltonian, _ = _load_mkct_operators(
        args.data_name, path_root=args.path_root, use_nqs=False
    )
    print(
        f"Dataset: {args.data_name}\n"
        f"Electronic dimension: {electronic_hamiltonian.shape[0]}, "
        f"nnz={electronic_hamiltonian.nnz}"
    )

    if not args.skip_electronic:
        started = time.perf_counter()
        electronic_values = solve_lowest(
            electronic_hamiltonian,
            args.num_eigenvalues,
            args.eigsh_tol,
            args.eigsh_maxiter,
        )
        print(f"Electronic eigsh time: {time.perf_counter() - started:.3f} s")
        print_values(
            "Electronic Hamiltonian eigenvalues",
            electronic_values,
            args.temperature_k,
            args.boltzmann_cutoff,
        )

    if not args.skip_elph:
        couplings, phonon_frequencies, phonon_cutoffs = load_and_filter_elph_modes(args)
        started = time.perf_counter()
        elph_hamiltonian = build_electron_phonon_hamiltonian(
            args.data_name,
            couplings=couplings,
            phonon_cutoffs=phonon_cutoffs,
            path_root=args.path_root,
            phonon_frequencies=phonon_frequencies,
        )
        print(
            f"Electron-phonon dimension: {elph_hamiltonian.shape[0]}, "
            f"nnz={elph_hamiltonian.nnz}, "
            f"build_time={time.perf_counter() - started:.3f} s"
        )

        phonon_dimension = elph_hamiltonian.shape[0] // electronic_hamiltonian.shape[0]
        initial_state, _ = _electron_phonon_ground_guess(
            electronic_hamiltonian, phonon_dimension
        )
        started = time.perf_counter()
        elph_values = solve_lowest(
            elph_hamiltonian,
            args.num_eigenvalues,
            args.eigsh_tol,
            args.eigsh_maxiter,
            v0=initial_state,
        )
        print(f"Electron-phonon eigsh time: {time.perf_counter() - started:.3f} s")
        print_values(
            "Electron-phonon Hamiltonian eigenvalues",
            elph_values,
            args.temperature_k,
            args.boltzmann_cutoff,
        )


if __name__ == "__main__":
    main()
