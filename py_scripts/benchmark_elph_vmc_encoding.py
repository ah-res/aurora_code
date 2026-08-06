"""Benchmark finite-Hamiltonian effects of ELPH VMC phonon encoding.

This script compares exact diagonalization inside the saved finite model:

* unencoded qubit-phonon Hamiltonian with the selected phonon cutoffs;
* encoded qubit-phonon Hamiltonian built from a saved encoder NPZ;
* optional saved VMC states against their matching Hamiltonian.

The reported "exact" values are exact only for these finite matrices.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

HARTREE_TO_EV = 27.211386245988


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare exact finite-model ELPH spectra before and after phonon "
            "encoding, and optionally benchmark saved VMC states."
        )
    )
    parser.add_argument(
        "--data-name",
        default="H2_1_sto3g_2_2_pyscf",
        help="Qualified molecular dataset name.",
    )
    parser.add_argument(
        "--path-root",
        default="./molecules",
        help="Molecular dataset root.",
    )
    parser.add_argument(
        "--encoder-file",
        default=None,
        help=(
            "NPZ containing 'encoders'. If omitted, the script searches under "
            "result/<data-name> for the first '*optimized*encoders*.npz'."
        ),
    )
    parser.add_argument(
        "--couplings-file",
        default=None,
        help="Optional .npy file with explicit g[i, alpha] couplings.",
    )
    parser.add_argument(
        "--frequencies-file",
        default=None,
        help="Optional .npy file with selected phonon frequencies in Hartree.",
    )
    parser.add_argument(
        "--mode-indices",
        default="auto",
        help=(
            "Comma-separated PySCF mode indices to use, or 'auto' to select "
            "the strongest coupling-norm modes matching the encoder count."
        ),
    )
    parser.add_argument(
        "--phonon-cutoffs",
        default=None,
        help=(
            "Comma-separated unencoded phonon cutoffs. Defaults to "
            "encoder full dimension minus one for each encoded mode."
        ),
    )
    parser.add_argument(
        "--encoded-variant",
        default=None,
        help=(
            "ELPH-NQS artifact variant for encoded VMC state/artifact writes. "
            "Defaults to qphonon_vmc_enc_f<full>_r<retained>."
        ),
    )
    parser.add_argument(
        "--unencoded-variant",
        default="qphonon_vmc",
        help="ELPH-NQS artifact variant for the unencoded VMC state.",
    )
    parser.add_argument(
        "--no-write-encoded-artifacts",
        action="store_true",
        help="Do not write encoded ham_sp.pkl and dip_sp_XYZ.pkl artifacts.",
    )
    parser.add_argument(
        "--no-write-unencoded-artifacts",
        action="store_true",
        help="Do not write unencoded ham_sp.pkl and dip_sp_XYZ.pkl artifacts.",
    )
    parser.add_argument(
        "--top-transitions",
        type=int,
        default=8,
        help="Number of strongest dipole transitions to print.",
    )
    parser.add_argument(
        "--first-gaps",
        type=int,
        default=8,
        help="Number of first excitation gaps to print.",
    )
    parser.add_argument(
        "--max-dense-dim",
        type=int,
        default=5000,
        help="Refuse dense diagonalization above this dimension.",
    )
    return parser.parse_args()


def load_encoder_file(args):
    if args.encoder_file is not None:
        path = Path(args.encoder_file)
    else:
        candidates = sorted(
            (Path("result") / args.data_name).glob("**/*optimized*encoders*.npz")
        )
        if not candidates:
            raise FileNotFoundError(
                "No encoder file found. Pass --encoder-file explicitly."
            )
        path = candidates[0]
    with np.load(path) as archive:
        if "encoders" not in archive:
            raise ValueError(f"Encoder NPZ lacks 'encoders': {path}")
        encoders = np.asarray(archive["encoders"], dtype=np.complex128)
    if encoders.ndim != 3:
        raise ValueError("'encoders' must have shape (n_modes, full, retained).")
    return path, tuple(encoders[index] for index in range(encoders.shape[0]))


def parse_int_list(text):
    return tuple(int(part.strip()) for part in str(text).split(",") if part.strip())


def load_couplings_and_frequencies(args):
    from aurora_mkct.elph.hamiltonian import (
        calculate_pyscf_eph_couplings_and_frequencies,
    )

    if args.couplings_file is None:
        couplings, frequencies = calculate_pyscf_eph_couplings_and_frequencies(
            args.data_name, path_root=args.path_root
        )
    else:
        couplings = np.asarray(np.load(args.couplings_file), dtype=float)
        if args.frequencies_file is None:
            _, frequencies = calculate_pyscf_eph_couplings_and_frequencies(
                args.data_name, path_root=args.path_root
            )
        else:
            frequencies = np.asarray(np.load(args.frequencies_file), dtype=float)
    couplings = np.asarray(couplings, dtype=float)
    if couplings.ndim == 1:
        couplings = couplings[:, None]
    frequencies = np.asarray(frequencies, dtype=float).reshape(-1)
    if couplings.shape[1] != frequencies.size:
        raise ValueError("couplings and frequencies must contain the same modes.")
    return couplings, frequencies


def select_modes(args, couplings, n_encoded_modes):
    if args.mode_indices == "auto":
        norms = np.linalg.norm(couplings, axis=0)
        mode_indices = tuple(np.argsort(norms)[::-1][:n_encoded_modes].tolist())
    else:
        mode_indices = parse_int_list(args.mode_indices)
    if len(mode_indices) != n_encoded_modes:
        raise ValueError(
            "Number of selected modes must match encoder count: "
            f"{len(mode_indices)} != {n_encoded_modes}."
        )
    if min(mode_indices) < 0 or max(mode_indices) >= couplings.shape[1]:
        raise ValueError("mode index out of range.")
    return mode_indices


def default_variant(prefix, encoders):
    full = tuple(int(encoder.shape[0]) for encoder in encoders)
    retained = tuple(int(encoder.shape[1]) for encoder in encoders)
    full_tag = str(full[0]) if len(set(full)) == 1 else "x".join(map(str, full))
    retained_tag = (
        str(retained[0])
        if len(set(retained)) == 1
        else "x".join(map(str, retained))
    )
    return f"{prefix}_enc_f{full_tag}_r{retained_tag}"


def load_qubit_artifacts(dataset_dir, data_name):
    with open(dataset_dir / f"{data_name}_qubit_hamiltonian.pkl", "rb") as handle:
        qubit_hamiltonian = pickle.load(handle)
    with open(dataset_dir / f"{data_name}_dip_sp_XYZ.pkl", "rb") as handle:
        electronic_dipoles = [
            sp.csr_matrix(operator, dtype=np.complex128)
            for operator in pickle.load(handle)
        ]
    return qubit_hamiltonian, electronic_dipoles


def build_matrix(data_name, path_root, qubit_hamiltonian, electronic_dipoles,
                 couplings, frequencies, phonon_cutoffs, encoders=None):
    from aurora_mkct.elph.elph_vmc import (
        ElphQubitHilbert,
        _lift_electronic_sparse_operator_to_hilbert,
        build_elph_vmc_qubit_hamiltonian,
    )
    from aurora_mkct.elph.hamiltonian import load_active_space_states
    from aurora_mkct.nqs.optimizer.hamiltonian import PauliHamiltonian

    states = load_active_space_states(data_name, path_root=path_root)
    operator, widths = build_elph_vmc_qubit_hamiltonian(
        qubit_hamiltonian,
        couplings,
        frequencies,
        phonon_cutoffs,
        states.shape[1],
        phonon_encoders=encoders,
    )
    hilbert = ElphQubitHilbert(states, sum(widths))
    pauli_hamiltonian = PauliHamiltonian.get(
        hilbert,
        operator,
        [],
        restricted_idxs=hilbert.get_subspace(ret_states=False, ret_idxs=True),
        verbose=False,
        dtype=np.float64,
    )
    pauli_hamiltonian.update_H(
        hilbert.restricted2full_basis_idxs,
        check_unseen=True,
        assume_unique=True,
    )
    pauli_hamiltonian.freeze_H()
    hamiltonian = sp.csr_matrix(
        pauli_hamiltonian.get_restricted_H(), dtype=np.complex128
    )
    dipoles = [
        _lift_electronic_sparse_operator_to_hilbert(dipole, hilbert)
        for dipole in electronic_dipoles
    ]
    return hamiltonian, dipoles


def exact_transitions(label, hamiltonian, dipoles, top_count, first_gaps, max_dense_dim):
    if hamiltonian.shape[0] > max_dense_dim:
        count = min(first_gaps + 1, hamiltonian.shape[0] - 1)
        values = np.sort(
            np.real(
                spla.eigsh(
                    hamiltonian,
                    k=count,
                    which="SA",
                    return_eigenvectors=False,
                    tol=1e-10,
                )
            )
        )
        print(f"\n{label}")
        print(f"dimension: {hamiltonian.shape[0]}")
        print(
            "dense transition analysis skipped: "
            f"dimension exceeds --max-dense-dim ({max_dense_dim})"
        )
        print(f"sparse finite-model E0: {values[0]:.12f} Eh")
        gaps = [
            float((values[index] - values[0]) * HARTREE_TO_EV)
            for index in range(1, values.size)
        ]
        print("first sparse gaps eV:", ", ".join(f"{gap:.6f}" for gap in gaps))
        return values, None, []
    values, vectors = np.linalg.eigh(hamiltonian.toarray())
    transitions = []
    for index in range(1, values.size):
        strength = 0.0
        for dipole in dipoles:
            strength += abs(np.vdot(vectors[:, index], dipole @ vectors[:, 0])) ** 2
        transitions.append(
            (
                float((values[index] - values[0]) * HARTREE_TO_EV),
                float(strength),
                int(index),
                float(values[index]),
            )
        )
    transitions.sort(key=lambda row: row[1], reverse=True)
    print(f"\n{label}")
    print(f"dimension: {hamiltonian.shape[0]}")
    print(f"exact finite-model E0: {values[0]:.12f} Eh")
    gaps = [
        float((values[index] - values[0]) * HARTREE_TO_EV)
        for index in range(1, min(first_gaps + 1, values.size))
    ]
    print("first gaps eV:", ", ".join(f"{gap:.6f}" for gap in gaps))
    print("strong dipole transitions: energy_eV, strength, eig_index, eig_energy")
    for energy_ev, strength, index, energy in transitions[:top_count]:
        print(f"{energy_ev:.9f}, {strength:.9e}, {index}, {energy:.12f}")
    return values, vectors, transitions


def response_metrics(label, values, vectors, dipoles, energy_window_ev=50.0):
    if vectors is None:
        print(f"\n{label} response metrics skipped: no dense eigenbasis.")
        return None
    psi0 = vectors[:, 0]
    response = sum(dipole @ psi0 for dipole in dipoles)
    norm2 = float(np.vdot(response, response).real)
    centered_response = response - psi0 * np.vdot(psi0, response)
    centered_norm2 = float(np.vdot(centered_response, centered_response).real)
    weights = np.abs(vectors.conj().T @ response) ** 2
    centered_weights = np.abs(vectors.conj().T @ centered_response) ** 2
    gaps_ev = (values - values[0]) * HARTREE_TO_EV
    in_window = gaps_ev <= float(energy_window_ev)
    nonelastic = gaps_ev > 1e-10
    print(f"\n{label} exact dipole-response metrics")
    print(f"||mu|psi0>||^2: {norm2:.12e}")
    print(f"centered ||(mu-<mu>)|psi0>||^2: {centered_norm2:.12e}")
    print(
        f"centered spectral weight <= {energy_window_ev:g} eV: "
        f"{float(centered_weights[in_window & nonelastic].sum()):.12e}"
    )
    return {
        "norm2": norm2,
        "centered_norm2": centered_norm2,
        "window_weight": float(centered_weights[in_window & nonelastic].sum()),
    }


def print_response_comparison(unencoded_metrics, encoded_metrics):
    if unencoded_metrics is None or encoded_metrics is None:
        return
    print("\nencoded / unencoded exact response ratios")
    for key in ("norm2", "centered_norm2", "window_weight"):
        denom = unencoded_metrics[key]
        ratio = np.nan if denom == 0 else encoded_metrics[key] / denom
        print(f"{key}: {ratio:.12e}")


def write_artifacts(dataset_dir, data_name, variant, hamiltonian, dipoles):
    from aurora_mkct.filenames import elph_nqs_artifact_name

    ham_path = dataset_dir / elph_nqs_artifact_name(
        data_name, "ham_sp.pkl", variant=variant
    )
    dip_path = dataset_dir / elph_nqs_artifact_name(
        data_name, "dip_sp_XYZ.pkl", variant=variant
    )
    with open(ham_path, "wb") as handle:
        pickle.dump(hamiltonian, handle)
    with open(dip_path, "wb") as handle:
        pickle.dump(dipoles, handle)
    print(f"\nwrote artifacts for variant={variant}")
    print(f"hamiltonian: {ham_path}")
    print(f"dipoles:     {dip_path}")


def compare_saved_state(label, dataset_dir, data_name, variant, hamiltonian,
                        values, vectors, dipoles, top_count):
    from aurora_mkct.filenames import elph_nqs_artifact_name

    state_path = dataset_dir / elph_nqs_artifact_name(
        data_name, "psi0.npy", variant=variant
    )
    energy_path = dataset_dir / elph_nqs_artifact_name(
        data_name, "e_gs_HSC_NOM.npy", variant=variant
    )
    if not state_path.is_file() or not energy_path.is_file():
        print(f"\n{label}: no saved state for variant={variant}")
        return
    psi = np.asarray(np.load(state_path), dtype=np.complex128).reshape(-1)
    metadata = np.asarray(np.load(energy_path)).reshape(-1)
    if psi.size != hamiltonian.shape[0]:
        print(
            f"\n{label}: saved state dimension {psi.size} does not match "
            f"Hamiltonian dimension {hamiltonian.shape[0]}."
        )
        return
    energy = float(np.real(np.vdot(psi, hamiltonian @ psi)))
    metadata_energy = float(np.real(metadata[0]))
    print(f"\n{label} saved VMC state: variant={variant}")
    print(f"state norm: {np.linalg.norm(psi):.12f}")
    print(f"metadata E0: {metadata_energy:.12f} Eh")
    print(f"energy against benchmark H: {energy:.12f} Eh")
    print(f"error to exact finite-model E0: {(energy - values[0]) * HARTREE_TO_EV:.9f} eV")
    if abs(energy - metadata_energy) > 1e-6:
        print(
            "WARNING: metadata energy differs from this Hamiltonian by "
            f"{(energy - metadata_energy) * HARTREE_TO_EV:.9f} eV."
        )

    if vectors is None:
        print("dominant mu|psi> eigen components skipped: no dense eigenbasis.")
        return
    q = sum(dipole @ psi for dipole in dipoles)
    weights = np.abs(vectors.conj().T @ q) ** 2
    order = np.argsort(weights)[::-1][:top_count]
    print("dominant mu|psi> eigen components: energy_from_metadata_eV, weight, eig_index")
    for index in order:
        energy_ev = (values[index] - metadata_energy) * HARTREE_TO_EV
        print(f"{energy_ev:.9f}, {weights[index]:.9e}, {int(index)}")


def main():
    args = parse_args()

    dataset_dir = Path(args.path_root) / args.data_name
    encoder_path, encoders = load_encoder_file(args)
    couplings_all, frequencies_all = load_couplings_and_frequencies(args)
    mode_indices = select_modes(args, couplings_all, len(encoders))
    couplings = couplings_all[:, mode_indices]
    frequencies = frequencies_all[list(mode_indices)]
    if args.phonon_cutoffs is None:
        phonon_cutoffs = tuple(int(encoder.shape[0]) - 1 for encoder in encoders)
    else:
        phonon_cutoffs = parse_int_list(args.phonon_cutoffs)
    if len(phonon_cutoffs) != len(encoders):
        raise ValueError("phonon cutoff count must match encoder count.")
    encoded_variant = args.encoded_variant or default_variant("qphonon_vmc", encoders)

    print(f"dataset: {args.data_name}")
    print(f"path_root: {args.path_root}")
    print(f"encoder_file: {encoder_path}")
    print(f"encoder_shapes: {[encoder.shape for encoder in encoders]}")
    print(f"selected_modes: {mode_indices}")
    for local_index, mode_index in enumerate(mode_indices):
        print(
            f"  mode {mode_index}: omega={frequencies[local_index]:.12e} Eh, "
            f"coupling_norm={np.linalg.norm(couplings[:, local_index]):.12e} Eh"
        )
    print(f"phonon_cutoffs: {phonon_cutoffs}")
    print(f"encoded_variant: {encoded_variant}")

    qubit_hamiltonian, electronic_dipoles = load_qubit_artifacts(
        dataset_dir, args.data_name
    )
    unencoded_hamiltonian, unencoded_dipoles = build_matrix(
        args.data_name,
        args.path_root,
        qubit_hamiltonian,
        electronic_dipoles,
        couplings,
        frequencies,
        phonon_cutoffs,
        encoders=None,
    )
    encoded_hamiltonian, encoded_dipoles = build_matrix(
        args.data_name,
        args.path_root,
        qubit_hamiltonian,
        electronic_dipoles,
        couplings,
        frequencies,
        phonon_cutoffs,
        encoders=encoders,
    )
    if not args.no_write_unencoded_artifacts:
        write_artifacts(
            dataset_dir,
            args.data_name,
            args.unencoded_variant,
            unencoded_hamiltonian,
            unencoded_dipoles,
        )
    if not args.no_write_encoded_artifacts:
        write_artifacts(
            dataset_dir,
            args.data_name,
            encoded_variant,
            encoded_hamiltonian,
            encoded_dipoles,
        )

    unencoded_values, unencoded_vectors, _ = exact_transitions(
        "unencoded finite Hamiltonian",
        unencoded_hamiltonian,
        unencoded_dipoles,
        args.top_transitions,
        args.first_gaps,
        args.max_dense_dim,
    )
    encoded_values, encoded_vectors, _ = exact_transitions(
        "encoded finite Hamiltonian",
        encoded_hamiltonian,
        encoded_dipoles,
        args.top_transitions,
        args.first_gaps,
        args.max_dense_dim,
    )
    print(
        "\nencoded exact E0 shift from unencoded: "
        f"{(encoded_values[0] - unencoded_values[0]) * HARTREE_TO_EV:.9f} eV"
    )
    unencoded_response = response_metrics(
        "unencoded finite Hamiltonian",
        unencoded_values,
        unencoded_vectors,
        unencoded_dipoles,
    )
    encoded_response = response_metrics(
        "encoded finite Hamiltonian",
        encoded_values,
        encoded_vectors,
        encoded_dipoles,
    )
    print_response_comparison(unencoded_response, encoded_response)
    compare_saved_state(
        "unencoded",
        dataset_dir,
        args.data_name,
        args.unencoded_variant,
        unencoded_hamiltonian,
        unencoded_values,
        unencoded_vectors,
        unencoded_dipoles,
        args.top_transitions,
    )
    compare_saved_state(
        "encoded",
        dataset_dir,
        args.data_name,
        encoded_variant,
        encoded_hamiltonian,
        encoded_values,
        encoded_vectors,
        encoded_dipoles,
        args.top_transitions,
    )


if __name__ == "__main__":
    main()
