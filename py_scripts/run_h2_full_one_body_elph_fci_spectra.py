#!/usr/bin/env python
"""Dense exact ELPH spectra for H2_n with selectable EPH coupling."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

HARTREE_TO_EV = 27.211386245988


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build dense exact electron-phonon spectra for H2_n using either "
            "diagonal or non-diagonal full-one-body EPH coupling."
        )
    )
    parser.add_argument("--h2-min", type=int, default=1)
    parser.add_argument("--h2-max", type=int, default=3)
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--backend", choices=("pyscf", "psi4"), default="pyscf")
    parser.add_argument("--path-root", default="molecules")
    parser.add_argument(
        "--result-root",
        default="result/h2_full_one_body_elph_fci_spectra",
    )
    parser.add_argument("--phonon-cutoffs", default="7")
    parser.add_argument(
        "--elph-coupling-model",
        choices=("diagonal", "full-one-body"),
        default="full-one-body",
    )
    parser.add_argument("--huang-rhys-cutoff", type=float, default=0.01)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument(
        "--max-dense-dim",
        type=int,
        default=20000,
        help="Refuse dense diagonalization above this coupled Hilbert dimension.",
    )
    parser.add_argument("--run-label", default="full_one_body_elph_fci")
    parser.add_argument("--keep-going", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def term_masks(term):
    flip_mask = 0
    phase_mask = 0
    n_y = 0
    for index, label in term:
        bit = 1 << int(index)
        if label in {"X", "Y"}:
            flip_mask |= bit
        if label in {"Y", "Z"}:
            phase_mask |= bit
        if label == "Y":
            n_y += 1
    return np.int64(flip_mask), np.int64(phase_mask), n_y


def parity_sign(values):
    values = np.asarray(values, dtype=np.int64).reshape(-1)
    parity = np.fromiter((int(value).bit_count() & 1 for value in values), dtype=np.int8)
    return (1 - 2 * parity).astype(np.float64)


def qubit_operator_to_dense(operator, hilbert, label):
    full_indices = np.asarray(hilbert.restricted2full_basis_idxs, dtype=np.int64)
    n_states = int(full_indices.size)
    full_to_restricted = {
        int(full_index): restricted_index
        for restricted_index, full_index in enumerate(full_indices)
    }
    matrix = np.zeros((n_states, n_states), dtype=np.complex128)
    terms = list(operator.terms.items())
    print(
        f"Dense Pauli materializer for {label}: dim={n_states}, terms={len(terms)}.",
        flush=True,
    )
    for term_index, (term, coefficient) in enumerate(terms, start=1):
        coefficient = complex(coefficient)
        if coefficient == 0.0:
            continue
        flip_mask, phase_mask, n_y = term_masks(term)
        target_full = np.bitwise_xor(full_indices, flip_mask)
        columns = []
        rows = []
        selected_sources = []
        for col, target in enumerate(target_full):
            row = full_to_restricted.get(int(target))
            if row is not None:
                columns.append(col)
                rows.append(row)
                selected_sources.append(int(full_indices[col]))
        if rows:
            rows = np.asarray(rows, dtype=np.int64)
            columns = np.asarray(columns, dtype=np.int64)
            selected_sources = np.asarray(selected_sources, dtype=np.int64)
            signs = parity_sign(np.bitwise_and(selected_sources, phase_mask))
            matrix[rows, columns] += coefficient * ((1j) ** n_y) * signs
        if term_index == 1 or term_index == len(terms) or term_index % 250 == 0:
            print(
                f"  {label}: processed Pauli term {term_index}/{len(terms)}.",
                flush=True,
            )
    return matrix


def build_dense_elph_problem(data_name, args):
    from aurora_mkct.elph import (
        calculate_pyscf_eph_couplings_and_frequencies,
        load_active_space_states,
        parse_phonon_cutoffs,
        select_huang_rhys_modes_for_couplings,
    )
    from aurora_mkct.elph.elph_vmc import (
        ElphQubitHilbert,
        build_elph_vmc_qubit_hamiltonian,
    )
    from aurora_mkct.mkct.utils_mkct import _load_qubit_operator_artifacts

    couplings, frequencies = calculate_pyscf_eph_couplings_and_frequencies(
        data_name,
        path_root=args.path_root,
        coupling_model=args.elph_coupling_model,
    )
    mode_axis = couplings.ndim - 1
    cutoffs = parse_phonon_cutoffs(args.phonon_cutoffs, n_modes=couplings.shape[mode_axis])
    couplings, cutoffs, selected_modes, _, _ = select_huang_rhys_modes_for_couplings(
        couplings,
        frequencies,
        cutoffs,
        cutoff=args.huang_rhys_cutoff,
    )
    frequencies = np.asarray(frequencies[selected_modes], dtype=float)
    electronic_states = load_active_space_states(data_name, path_root=args.path_root)
    electronic_qubit_hamiltonian, qubit_dipoles = _load_qubit_operator_artifacts(
        data_name,
        path_root=args.path_root,
    )
    elph_hamiltonian, phonon_widths = build_elph_vmc_qubit_hamiltonian(
        electronic_qubit_hamiltonian,
        couplings,
        frequencies,
        cutoffs,
        electronic_states.shape[1],
        phonon_encoders=None,
    )
    hilbert = ElphQubitHilbert(electronic_states, sum(phonon_widths))
    if hilbert.size > int(args.max_dense_dim):
        raise ValueError(
            f"Coupled dense dimension {hilbert.size} exceeds --max-dense-dim "
            f"{args.max_dense_dim}."
        )
    hamiltonian = qubit_operator_to_dense(elph_hamiltonian, hilbert, "Hamiltonian")
    dipoles = [
        qubit_operator_to_dense(dipole, hilbert, f"dipole_{index}")
        for index, dipole in enumerate(qubit_dipoles)
    ]
    return hamiltonian, dipoles, {
        "selected_modes": [int(value) for value in selected_modes],
        "phonon_cutoffs": [int(value) for value in cutoffs],
        "phonon_widths": [int(value) for value in phonon_widths],
        "frequencies_hartree": [float(value) for value in frequencies],
    }


def dense_fci_stick_spectrum(hamiltonian, dipoles, args):
    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(hamiltonian, dtype=np.complex128))
    ground_index = int(np.argmin(eigenvalues))
    ground_energy = float(np.real(eigenvalues[ground_index]))
    ground_state = eigenvectors[:, ground_index]
    dipole_states = np.column_stack([dipole @ ground_state for dipole in dipoles])
    transition_weights = np.abs(eigenvectors.conj().T @ dipole_states) ** 2
    transition_weights[ground_index, :] = 0.0
    excitation_ev = (np.asarray(eigenvalues, dtype=float) - ground_energy) * HARTREE_TO_EV
    keep = (excitation_ev > 0.0) & (excitation_ev <= float(args.xlim))
    directional = np.asarray(transition_weights[keep, :].T, dtype=float)
    isotropic_raw = np.sum(directional, axis=0)
    maximum = float(np.max(isotropic_raw)) if isotropic_raw.size else 0.0
    if maximum <= 0.0 or not np.isfinite(maximum):
        raise ValueError("Dense FCI stick spectrum has no finite positive intensity.")
    return {
        "energy_ev": excitation_ev[keep],
        "directional_raw": np.asarray(directional, dtype=float),
        "isotropic_raw": np.asarray(isotropic_raw, dtype=float),
        "isotropic_normalized": np.asarray(isotropic_raw / maximum, dtype=float),
        "eigenvalues_hartree": np.asarray(eigenvalues, dtype=float),
        "ground_energy_hartree": ground_energy,
    }


def save_outputs(output_dir, spectrum, metadata, run_label):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"stick_spectrum_{run_label}.csv").open("w", newline="") as handle:
        fieldnames = ["energy_ev", "isotropic_raw", "isotropic_normalized"] + [
            f"direction_{index}_raw"
            for index in range(spectrum["directional_raw"].shape[0])
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for grid_index, energy_ev in enumerate(spectrum["energy_ev"]):
            row = {
                "energy_ev": float(energy_ev),
                "isotropic_raw": float(spectrum["isotropic_raw"][grid_index]),
                "isotropic_normalized": float(
                    spectrum["isotropic_normalized"][grid_index]
                ),
            }
            for direction_index in range(spectrum["directional_raw"].shape[0]):
                row[f"direction_{direction_index}_raw"] = float(
                    spectrum["directional_raw"][direction_index, grid_index]
                )
            writer.writerow(row)
    np.save(output_dir / f"eigenvalues_{run_label}.npy", spectrum["eigenvalues_hartree"])
    with (output_dir / f"metadata_{run_label}.json").open("w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)


def ensure_h2_dataset(index, args):
    from aurora_mkct.chem.utils_geometry import generate_mol_data

    return generate_mol_data(
        f"H2_{index}",
        path_root=args.path_root,
        basis=args.basis,
        active_electrons=2 * index,
        active_orbitals=2 * index,
        backend=args.backend,
        run_scf=True,
        run_mp2=False,
        run_cisd=False,
        run_ccsd=False,
        run_ccsd_t=False,
        run_fci=False,
        use_cache=True,
    )


def run_one(index, args):
    started = time.perf_counter()
    data_name = ensure_h2_dataset(index, args)
    output_dir = Path(args.result_root) / data_name / args.run_label
    hamiltonian, dipoles, elph_metadata = build_dense_elph_problem(data_name, args)
    spectrum = dense_fci_stick_spectrum(hamiltonian, dipoles, args)
    metadata = {
        "data_name": data_name,
        "molecule": f"H2_{index}",
        "basis": args.basis,
        "backend": args.backend,
        "coupling_model": args.elph_coupling_model,
        "dimension": int(hamiltonian.shape[0]),
        "hamiltonian_nnz_dense": int(np.count_nonzero(np.abs(hamiltonian) > 0.0)),
        "ground_energy_hartree": float(spectrum["ground_energy_hartree"]),
        "xlim": float(args.xlim),
        "broadening_ev": 0.0,
        "spectrum_type": "unbroadened_sticks",
        "elapsed_s": float(time.perf_counter() - started),
        **elph_metadata,
    }
    save_outputs(output_dir, spectrum, metadata, args.run_label)
    print(
        f"Saved dense {args.elph_coupling_model} ELPH FCI spectrum for {data_name}: "
        f"dim={metadata['dimension']}, E0={metadata['ground_energy_hartree']:.12f}, "
        f"output={output_dir}.",
        flush=True,
    )
    return metadata


def main():
    args = parse_args()
    rows = []
    for index in range(int(args.h2_min), int(args.h2_max) + 1):
        try:
            rows.append(run_one(index, args))
        except Exception as error:
            row = {
                "molecule": f"H2_{index}",
                "status": "failed",
                "failure_reason": f"{type(error).__name__}: {error}",
            }
            rows.append(row)
            print(f"FAILED H2_{index}: {row['failure_reason']}", flush=True)
            if not args.keep_going:
                break
    manifest = Path(args.result_root) / f"{args.run_label}_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Dense H2_n ELPH FCI manifest: {manifest}", flush=True)


if __name__ == "__main__":
    main()
