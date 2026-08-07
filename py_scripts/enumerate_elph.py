"""Run exact/enumerated molecular ELPH MKCT spectra with optional encoding."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

HARTREE_TO_EV = 27.211386245988


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compute molecular electron-phonon absorption spectra from the exact "
            "enumerated sparse ground state, bypassing ELPH VMC."
        )
    )
    parser.add_argument("--data-name", required=True)
    parser.add_argument("--molecule-root", default="molecules")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--encoding",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use encoded local phonon bases. Default is full unencoded Fock basis.",
    )
    parser.add_argument(
        "--encoding-strategy",
        choices=("svd", "identity", "load"),
        default="svd",
        help="How to obtain encoders when --encoding is enabled.",
    )
    parser.add_argument("--encoder-file", default=None)
    parser.add_argument("--phonon-cutoffs", default="7")
    parser.add_argument("--huang-rhys-cutoff", type=float, default=0.01)
    parser.add_argument("--full-levels", type=int, default=None)
    parser.add_argument("--encoded-levels", type=int, default=4)
    parser.add_argument("--encoder-macroiterations", type=int, default=50)
    parser.add_argument("--encoder-backend", choices=("scipy", "cupy", "auto"), default="scipy")
    parser.add_argument("--svd-energy-tol", type=float, default=1e-8)
    parser.add_argument("--svd-projector-tol", type=float, default=1e-4)
    parser.add_argument("--svd-projector-stability-tol", type=float, default=0.25)
    parser.add_argument("--svd-discarded-weight-tol", type=float, default=1e-6)
    parser.add_argument("--svd-cutoff-gap-tol", type=float, default=1e-10)
    parser.add_argument("--svd-stability-window", type=int, default=3)
    parser.add_argument("--ground-backend", choices=("scipy", "cupy", "auto"), default="scipy")
    parser.add_argument("--mkct-cutoff", type=int, default=70)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument(
        "--broadening-ev",
        type=float,
        default=0.0,
        help="0 uses the unbroadened ELPH stick spectrum; positive uses Gaussian/Lorentzian broadening.",
    )
    parser.add_argument("--profile", choices=("gaussian", "lorentzian"), default="gaussian")
    return parser.parse_args()


def load_elph_phonon_encoders(path, n_modes):
    with np.load(path) as archive:
        if "encoders" in archive:
            encoders = np.asarray(archive["encoders"], dtype=np.complex128).copy()
            if encoders.ndim != 3 or encoders.shape[0] != n_modes:
                raise ValueError("'encoders' must have shape (n_modes, full, encoded).")
            return tuple(encoders[index] for index in range(n_modes))
        encoders = []
        for index in range(n_modes):
            key = f"encoder_{index}"
            if key not in archive:
                raise ValueError(
                    "Encoder file must contain 'encoders' or keys "
                    f"encoder_0 through encoder_{n_modes - 1}."
                )
            encoders.append(np.asarray(archive[key], dtype=np.complex128).copy())
    return tuple(encoders)


def resolve_filtered_modes(args):
    from aurora_mkct.elph import (
        calculate_pyscf_eph_couplings_and_frequencies,
        parse_phonon_cutoffs,
        select_huang_rhys_modes_for_couplings,
    )

    couplings, frequencies = calculate_pyscf_eph_couplings_and_frequencies(
        args.data_name, path_root=args.molecule_root
    )
    cutoffs = parse_phonon_cutoffs(args.phonon_cutoffs, n_modes=couplings.shape[1])
    filtered_couplings, filtered_cutoffs, selected_modes, _, _ = (
        select_huang_rhys_modes_for_couplings(
            couplings,
            frequencies,
            cutoffs,
            cutoff=args.huang_rhys_cutoff,
        )
    )
    return (
        np.asarray(filtered_couplings, dtype=float),
        np.asarray(frequencies[selected_modes], dtype=float),
        tuple(int(value) for value in filtered_cutoffs),
        tuple(int(value) for value in selected_modes),
    )


def extend_electronic_dipoles(electronic_dipoles, hamiltonian, electronic_dimension):
    if hamiltonian.shape[0] % electronic_dimension != 0:
        raise ValueError("Coupled Hamiltonian dimension is inconsistent.")
    phonon_dimension = hamiltonian.shape[0] // electronic_dimension
    phonon_identity = sp.identity(phonon_dimension, dtype=np.complex128, format="csr")
    return [
        sp.kron(dipole, phonon_identity, format="csr")
        for dipole in electronic_dipoles
    ]


def build_spectrum(hamiltonian, dipoles, psi0, energy, args):
    from aurora_mkct.mkct.mkctpy import CFMKCT
    from aurora_mkct.mkct.utils_mkct import _stick_spectrum

    omega_grid = np.linspace(0.0, float(args.xlim) / HARTREE_TO_EV, int(args.n_points))
    order = min(int(args.mkct_cutoff), int(hamiltonian.shape[0]))
    mkct = CFMKCT(
        H=hamiltonian,
        dip_sp_XYZ=dipoles,
        N_cutoff=order,
        psi0=np.asarray(psi0, dtype=np.complex128).reshape(-1),
        E0=float(energy),
    )
    mkct.build_jacobi()
    if args.broadening_ev > 0:
        result = mkct.spectrum(
            omega_grid,
            float(args.broadening_ev) / HARTREE_TO_EV,
            profile=args.profile,
        )
    else:
        result = _stick_spectrum(mkct, omega_grid)
    isotropic_raw = np.asarray(result["isotropic"], dtype=float)
    maximum = float(np.max(isotropic_raw)) if isotropic_raw.size else 0.0
    isotropic_normalized = (
        isotropic_raw / maximum if maximum > 0.0 else isotropic_raw.copy()
    )
    return {
        "N_cutoff": order,
        "energy_ev": omega_grid * HARTREE_TO_EV,
        "directional_raw": np.asarray(result["directional"], dtype=float),
        "isotropic_raw": isotropic_raw,
        "isotropic_normalized": isotropic_normalized,
        "C0s": np.asarray(result["C0s"], dtype=float),
    }


def save_spectrum(output_dir, spectrum, metadata):
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "energy_elph_enumerated.npy", spectrum["energy_ev"])
    np.save(output_dir / "intensity_elph_enumerated.npy", spectrum["isotropic_normalized"])
    np.save(output_dir / "intensity_raw_elph_enumerated.npy", spectrum["isotropic_raw"])
    np.save(output_dir / "directional_raw_elph_enumerated.npy", spectrum["directional_raw"])

    with (output_dir / "spectrum_elph_enumerated.csv").open("w", newline="") as file:
        fieldnames = ["energy_ev", "isotropic_raw", "isotropic_normalized"] + [
            f"direction_{index}_raw"
            for index in range(spectrum["directional_raw"].shape[0])
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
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

    with (output_dir / "metadata_elph_enumerated.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=sorted(metadata))
        writer.writeheader()
        writer.writerow(metadata)
    plot_spectrum(output_dir, spectrum, metadata)


def plot_spectrum(output_dir, spectrum, metadata):
    import matplotlib.pyplot as plt

    energy = np.asarray(spectrum["energy_ev"], dtype=float)
    directional = np.asarray(spectrum["directional_raw"], dtype=float)
    isotropic_raw = np.asarray(spectrum["isotropic_raw"], dtype=float)
    maximum = float(np.max(isotropic_raw)) if isotropic_raw.size else 0.0
    directional_normalized = (
        directional / maximum if maximum > 0.0 else directional.copy()
    )

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
    axes[0].plot(
        energy,
        spectrum["isotropic_normalized"],
        color="black",
        linewidth=1.6,
        label="isotropic",
    )
    axes[0].set_ylabel("Normalized intensity")
    axes[0].set_title(
        f"{metadata['data_name']} {metadata['workflow']} "
        f"(N={metadata['N_cutoff']})"
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    labels = "XYZ" if directional.shape[0] == 3 else None
    for direction_index, values in enumerate(directional_normalized):
        label = labels[direction_index] if labels else f"direction {direction_index}"
        axes[1].plot(energy, values, linewidth=1.2, label=label)
    axes[1].plot(
        energy,
        spectrum["isotropic_normalized"],
        color="black",
        linewidth=1.0,
        alpha=0.7,
        label="isotropic",
    )
    axes[1].set_xlabel("Excitation energy / eV")
    axes[1].set_ylabel("Directional / peak")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    axes[1].set_xlim(0.0, float(metadata["xlim"]))
    fig.tight_layout()
    fig.savefig(output_dir / "spectrum_elph_enumerated.png", dpi=200)
    plt.close(fig)


def main():
    args = parse_args()

    from aurora_mkct.elph import (
        build_electron_phonon_hamiltonian,
        build_encoded_conventional_electron_phonon_hamiltonian,
        exact_ground_state,
        identity_phonon_encoders,
        load_active_space_states,
        load_electronic_hamiltonian,
        save_molecular_phonon_encoder_result,
        svd_molecular_phonon_encoders,
    )
    from aurora_mkct.mkct.utils_mkct import (
        _elph_nqs_encoder_variant_tag,
        _load_mkct_operators,
    )

    couplings, frequencies, phonon_cutoffs, selected_modes = resolve_filtered_modes(args)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path("result")
        / args.data_name
        / ("elph_enumerated_encoded" if args.encoding else "elph_enumerated")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    electronic_hamiltonian = load_electronic_hamiltonian(
        args.data_name, path_root=args.molecule_root
    )
    electronic_hamiltonian_for_dipoles, electronic_dipoles = _load_mkct_operators(
        args.data_name, path_root=args.molecule_root, use_nqs=False
    )
    if electronic_hamiltonian.shape != electronic_hamiltonian_for_dipoles.shape:
        raise ValueError("Electronic Hamiltonian and dipoles use inconsistent bases.")
    states = load_active_space_states(args.data_name, path_root=args.molecule_root)

    encoder_variant = None
    encoder_path = ""
    started = time.perf_counter()
    if args.encoding:
        if args.encoding_strategy == "load":
            if args.encoder_file is None:
                raise ValueError("--encoder-file is required with --encoding-strategy load.")
            encoders = load_elph_phonon_encoders(args.encoder_file, couplings.shape[1])
            encoder_path = str(args.encoder_file)
        else:
            full_levels = (
                int(args.full_levels)
                if args.full_levels is not None
                else int(max(phonon_cutoffs) + 1)
            )
            if any(cutoff + 1 != full_levels for cutoff in phonon_cutoffs):
                raise ValueError(
                    "SVD/identity encoding expects uniform local full levels. "
                    "Pass matching --phonon-cutoffs or load explicit encoders."
                )
            if args.encoding_strategy == "identity":
                encoders = identity_phonon_encoders(
                    couplings.shape[1], full_levels, args.encoded_levels
                )
            else:
                encoder_result = svd_molecular_phonon_encoders(
                    electronic_hamiltonian,
                    states,
                    couplings,
                    frequencies,
                    full_levels,
                    args.encoded_levels,
                    macroiterations=args.encoder_macroiterations,
                    energy_tol=args.svd_energy_tol,
                    projector_tol=args.svd_projector_tol,
                    projector_stability_tol=args.svd_projector_stability_tol,
                    discarded_weight_tol=args.svd_discarded_weight_tol,
                    cutoff_gap_tol=args.svd_cutoff_gap_tol,
                    stability_window=args.svd_stability_window,
                    backend=args.encoder_backend,
                    verbose=True,
                )
                encoders = tuple(encoder_result["encoders"])
                encoder_path, history_path, plot_path = save_molecular_phonon_encoder_result(
                    output_dir / "svd_encoders.npz", encoder_result
                )
                print(
                    "Saved SVD encoders: "
                    f"{encoder_path}; history: {history_path}; plot: {plot_path}"
                )
        encoder_variant = _elph_nqs_encoder_variant_tag(
            use_qubit_phonon_nqs=True, phonon_encoders=encoders
        )
        hamiltonian = build_encoded_conventional_electron_phonon_hamiltonian(
            electronic_hamiltonian,
            states,
            couplings,
            frequencies,
            encoders,
        )
    else:
        hamiltonian = build_electron_phonon_hamiltonian(
            args.data_name,
            couplings=couplings,
            phonon_cutoffs=phonon_cutoffs,
            phonon_frequencies=frequencies,
            path_root=args.molecule_root,
        )
    build_elapsed = time.perf_counter() - started

    dipoles = extend_electronic_dipoles(
        electronic_dipoles, hamiltonian, electronic_hamiltonian.shape[0]
    )
    print(
        "Solving enumerated ELPH ground state "
        f"(dim={hamiltonian.shape[0]}, backend={args.ground_backend})..."
    )
    started = time.perf_counter()
    ground_energy, psi0 = exact_ground_state(hamiltonian, backend=args.ground_backend)
    ground_elapsed = time.perf_counter() - started
    print(
        "Enumerated ELPH ground state solved "
        f"in {ground_elapsed:.3f} s; E0={ground_energy:.12f} Eh"
    )

    started = time.perf_counter()
    spectrum = build_spectrum(hamiltonian, dipoles, psi0, ground_energy, args)
    spectrum_elapsed = time.perf_counter() - started
    metadata = {
        "data_name": args.data_name,
        "workflow": "elph_enumerated_encoded" if args.encoding else "elph_enumerated",
        "encoding": bool(args.encoding),
        "encoding_strategy": args.encoding_strategy if args.encoding else "",
        "encoder_file": encoder_path,
        "encoder_artifact_variant": encoder_variant or "",
        "selected_modes": ",".join(str(value) for value in selected_modes),
        "phonon_cutoffs": ",".join(str(value) for value in phonon_cutoffs),
        "dimension": int(hamiltonian.shape[0]),
        "ground_energy": float(ground_energy),
        "N_cutoff": int(spectrum["N_cutoff"]),
        "xlim": float(args.xlim),
        "n_points": int(args.n_points),
        "broadening_ev": float(args.broadening_ev),
        "build_elapsed_s": float(build_elapsed),
        "ground_elapsed_s": float(ground_elapsed),
        "spectrum_elapsed_s": float(spectrum_elapsed),
        "C0s": ",".join(f"{value:.16e}" for value in spectrum["C0s"]),
    }
    save_spectrum(output_dir, spectrum, metadata)
    print(
        "Saved enumerated ELPH spectrum under "
        f"{output_dir}; normalized intensity: "
        f"{output_dir / 'intensity_elph_enumerated.npy'}; raw CSV: "
        f"{output_dir / 'spectrum_elph_enumerated.csv'}; plot: "
        f"{output_dir / 'spectrum_elph_enumerated.png'}"
    )


if __name__ == "__main__":
    main()
