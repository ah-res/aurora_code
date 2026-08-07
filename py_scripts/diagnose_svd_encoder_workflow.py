"""Diagnose molecular SVD phonon encoders against exact MKCT spectra.

This script intentionally avoids NQS/VMC unless those artifacts are inspected
separately.  Its main purpose is to determine whether forced SVD macroiterations
change the encoded projector, the exact encoded spectrum, or only the encoder
basis gauge.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

HARTREE_TO_EV = 27.211386245988


def _parse_int_list(value):
    return tuple(int(item.strip()) for item in str(value).split(",") if item.strip())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Forced-SVD exact-spectrum diagnostics for molecular ELPH encoders."
    )
    parser.add_argument("--data-name", required=True)
    parser.add_argument("--molecule-root", default="molecules")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--couplings-file", default=None)
    parser.add_argument("--frequencies-file", default=None)
    parser.add_argument("--phonon-cutoffs", default="7")
    parser.add_argument("--huang-rhys-cutoff", type=float, default=0.01)
    parser.add_argument("--full-levels", type=int, default=None)
    parser.add_argument("--encoded-levels", type=int, default=4)
    parser.add_argument("--macroiterations", type=int, default=50)
    parser.add_argument("--save-iterations", default="1,2,3,5,10,20,50")
    parser.add_argument("--svd-energy-tol", type=float, default=1e-12)
    parser.add_argument("--svd-projector-tol", type=float, default=1e-8)
    parser.add_argument("--svd-discarded-weight-tol", type=float, default=1e-10)
    parser.add_argument("--svd-cutoff-gap-tol", type=float, default=1e-10)
    parser.add_argument("--svd-stability-window", type=int, default=3)
    parser.add_argument(
        "--backend",
        choices=("scipy", "cupy", "auto"),
        default="scipy",
        help="Backend used for exact SVD-loop ground-state solves.",
    )
    parser.add_argument("--mkct-cutoff", type=int, default=70)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument(
        "--broadening-ev",
        type=float,
        default=0.0,
        help="Use 0 for the same unbroadened ELPH stick spectrum path.",
    )
    parser.add_argument("--profile", choices=("gaussian", "lorentzian"), default="gaussian")
    parser.add_argument("--moment-orders", type=int, default=6)
    parser.add_argument("--n-poles", type=int, default=10)
    parser.add_argument(
        "--gauge-check-iterations",
        choices=("none", "last", "all"),
        default="last",
    )
    parser.add_argument(
        "--include-nqs-artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also diagnose encoded-NQS artifacts when matching files exist.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _load_or_calculate_modes(args):
    from aurora_mkct.elph import (
        calculate_pyscf_eph_couplings_and_frequencies,
        parse_phonon_cutoffs,
        select_huang_rhys_modes_for_couplings,
    )

    if args.couplings_file is None:
        couplings, frequencies = calculate_pyscf_eph_couplings_and_frequencies(
            args.data_name, path_root=args.molecule_root
        )
    else:
        couplings = np.load(args.couplings_file)
        if args.frequencies_file is None:
            raise ValueError("--frequencies-file is required with --couplings-file.")
        frequencies = np.load(args.frequencies_file)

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


def _extended_dipoles(electronic_dipoles, hamiltonian, electronic_dimension):
    if hamiltonian.shape[0] % electronic_dimension != 0:
        raise ValueError("Coupled Hamiltonian dimension is inconsistent.")
    phonon_dimension = hamiltonian.shape[0] // electronic_dimension
    phonon_identity = sp.identity(phonon_dimension, dtype=np.complex128, format="csr")
    return [
        sp.kron(dipole, phonon_identity, format="csr")
        for dipole in electronic_dipoles
    ]


def _raw_mkct_spectrum(label, hamiltonian, dipoles, psi0, e0, args, output_dir):
    from aurora_mkct.mkct.mkctpy import CFMKCT
    from aurora_mkct.mkct.utils_mkct import _stick_spectrum

    omega_grid_hartree = np.linspace(0.0, args.xlim / HARTREE_TO_EV, args.n_points)
    order = min(int(args.mkct_cutoff), int(hamiltonian.shape[0]))
    model = CFMKCT(
        H=hamiltonian,
        dip_sp_XYZ=dipoles,
        N_cutoff=order,
        psi0=np.asarray(psi0, dtype=np.complex128).reshape(-1),
        E0=float(e0),
    )
    model.build_jacobi()
    if args.broadening_ev > 0:
        result = model.spectrum(
            omega_grid_hartree,
            args.broadening_ev / HARTREE_TO_EV,
            profile=args.profile,
        )
    else:
        result = _stick_spectrum(model, omega_grid_hartree)
    isotropic = np.asarray(result["isotropic"], dtype=float)
    directional = np.asarray(result["directional"], dtype=float)
    spectrum_path = output_dir / f"{label}_raw_spectrum.csv"
    with spectrum_path.open("w", newline="") as file:
        fieldnames = ["energy_ev", "isotropic"] + [
            f"direction_{index}" for index in range(directional.shape[0])
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for grid_index, energy_hartree in enumerate(omega_grid_hartree):
            row = {
                "energy_ev": float(energy_hartree * HARTREE_TO_EV),
                "isotropic": float(isotropic[grid_index]),
            }
            for direction_index in range(directional.shape[0]):
                row[f"direction_{direction_index}"] = float(
                    directional[direction_index, grid_index]
                )
            writer.writerow(row)

    pole_rows = []
    pole_energies = []
    pole_weights = []
    for direction_index in range(len(dipoles)):
        poles, weights = model.poles_and_weights(direction_index)
        for pole, weight in zip(poles, weights):
            pole_energies.append(float(pole * HARTREE_TO_EV))
            pole_weights.append(float(np.real(weight)))
            pole_rows.append(
                {
                    "direction": int(direction_index),
                    "pole_energy_ev": float(pole * HARTREE_TO_EV),
                    "oscillator_strength": float(np.real(weight)),
                    "raw_intensity": float(2.0 * np.pi * np.real(weight)),
                }
            )
    pole_energies = np.asarray(pole_energies, dtype=float)
    pole_weights = np.asarray(pole_weights, dtype=float)
    positive_weight = np.maximum(pole_weights, 0.0)
    total_weight = float(np.sum(positive_weight))
    order_indices = np.argsort(pole_energies)
    lowest_rows = []
    for rank, pole_index in enumerate(order_indices[: args.n_poles]):
        weight = float(pole_weights[pole_index])
        fraction = 0.0 if total_weight <= 0 else max(weight, 0.0) / total_weight
        row = dict(pole_rows[pole_index])
        row.update(
            {
                "label": label,
                "rank": int(rank),
                "total_positive_oscillator_strength": total_weight,
                "fraction_of_total": float(fraction),
            }
        )
        lowest_rows.append(row)

    moments = {}
    for moment_order in range(args.moment_orders + 1):
        moments[f"M{moment_order}"] = float(
            np.sum(positive_weight * np.power(pole_energies, moment_order))
        )
    return {
        "label": label,
        "N_cutoff": int(order),
        "energy_grid_ev": omega_grid_hartree * HARTREE_TO_EV,
        "isotropic": isotropic,
        "moments": moments,
        "lowest_poles": lowest_rows,
        "spectrum_path": str(spectrum_path),
    }


def _spectrum_error(candidate, reference):
    delta = np.asarray(candidate["isotropic"]) - np.asarray(reference["isotropic"])
    row = {
        "label": candidate["label"],
        "N_cutoff": candidate["N_cutoff"],
        "L1_error": float(np.mean(np.abs(delta))),
        "L2_error": float(np.sqrt(np.mean(delta ** 2))),
        "max_abs_error": float(np.max(np.abs(delta))),
    }
    for key, ref_value in reference["moments"].items():
        row[f"{key}_candidate"] = float(candidate["moments"][key])
        row[f"{key}_reference"] = float(ref_value)
        row[f"{key}_delta"] = float(candidate["moments"][key] - ref_value)
    return row


def _random_unitary(size, rng):
    matrix = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    q, r = np.linalg.qr(matrix)
    diagonal = np.diag(r)
    phase = np.ones_like(diagonal)
    nonzero = np.abs(diagonal) > 0
    phase[nonzero] = diagonal[nonzero] / np.abs(diagonal[nonzero])
    return q * np.conj(phase)


def _gauge_rotated_encoders(encoders, seed):
    rng = np.random.default_rng(seed)
    rotated = []
    for encoder in encoders:
        unitary = _random_unitary(np.asarray(encoder).shape[1], rng)
        rotated.append(np.asarray(encoder) @ unitary)
    return tuple(rotated)


def main():
    args = parse_args()
    selected_iterations = _parse_int_list(args.save_iterations)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path("result") / args.data_name / "svd_encoder_debug"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    from aurora_mkct.elph import (
        build_encoded_conventional_electron_phonon_hamiltonian,
        exact_ground_state,
        load_active_space_states,
        load_electronic_hamiltonian,
        save_molecular_phonon_encoder_result,
        svd_molecular_phonon_encoders,
    )
    from aurora_mkct.mkct.utils_mkct import (
        _elph_nqs_encoder_variant_tag,
        _elph_nqs_artifacts_present,
        _load_mkct_operators,
        load_mkct_data,
        load_mkct_elph_data,
    )

    couplings, frequencies, phonon_cutoffs, selected_modes = _load_or_calculate_modes(
        args
    )
    full_levels = (
        int(args.full_levels)
        if args.full_levels is not None
        else int(max(phonon_cutoffs) + 1)
    )
    if any(cutoff + 1 != full_levels for cutoff in phonon_cutoffs):
        raise ValueError(
            "The debug workflow expects uniform full local levels; pass "
            "--full-levels explicitly after matching --phonon-cutoffs."
        )
    metadata_path = output_dir / "run_metadata.csv"
    with metadata_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "data_name",
                "selected_modes",
                "phonon_cutoffs",
                "full_levels",
                "encoded_levels",
                "macroiterations",
                "save_iterations",
                "mkct_cutoff",
                "broadening_ev",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "data_name": args.data_name,
                "selected_modes": ",".join(str(value) for value in selected_modes),
                "phonon_cutoffs": ",".join(str(value) for value in phonon_cutoffs),
                "full_levels": full_levels,
                "encoded_levels": args.encoded_levels,
                "macroiterations": args.macroiterations,
                "save_iterations": ",".join(str(value) for value in selected_iterations),
                "mkct_cutoff": args.mkct_cutoff,
                "broadening_ev": args.broadening_ev,
            }
        )

    electronic_hamiltonian = load_electronic_hamiltonian(
        args.data_name, path_root=args.molecule_root
    )
    electronic_hamiltonian_for_dipoles, electronic_dipoles = _load_mkct_operators(
        args.data_name, path_root=args.molecule_root, use_nqs=False
    )
    if electronic_hamiltonian.shape != electronic_hamiltonian_for_dipoles.shape:
        raise ValueError("Electronic Hamiltonian and dipoles use inconsistent bases.")
    states = load_active_space_states(args.data_name, path_root=args.molecule_root)

    print("Running forced SVD encoder macroiterations...")
    encoder_result = svd_molecular_phonon_encoders(
        electronic_hamiltonian,
        states,
        couplings,
        frequencies,
        full_levels,
        args.encoded_levels,
        macroiterations=args.macroiterations,
        energy_tol=args.svd_energy_tol,
        projector_tol=args.svd_projector_tol,
        discarded_weight_tol=args.svd_discarded_weight_tol,
        cutoff_gap_tol=args.svd_cutoff_gap_tol,
        stability_window=args.svd_stability_window,
        check_energy_convergence=True,
        check_projector_convergence=True,
        check_discarded_weight_convergence=True,
        snapshot_macroiterations=selected_iterations,
        force_macroiterations=True,
        verbose=True,
        backend=args.backend,
    )
    save_molecular_phonon_encoder_result(output_dir / "forced_svd_encoders.npz", encoder_result)

    print("Building unencoded exact ELPH reference spectrum...")
    reference_h, reference_dipoles, reference_psi0, reference_e0 = load_mkct_elph_data(
        args.data_name,
        path_root=args.molecule_root,
        couplings=couplings,
        phonon_frequencies=frequencies,
        phonon_cutoffs=phonon_cutoffs,
        use_nqs=False,
    )
    reference = _raw_mkct_spectrum(
        "unencoded_exact",
        reference_h,
        reference_dipoles,
        reference_psi0,
        reference_e0,
        args,
        output_dir,
    )

    metrics = []
    pole_rows = []
    gauge_rows = []
    nqs_artifact_rows = []
    snapshots = encoder_result.get("encoder_snapshots", {})
    last_selected = max(snapshots) if snapshots else None
    for macroiteration in selected_iterations:
        if macroiteration not in snapshots:
            continue
        encoders = snapshots[macroiteration]
        np.savez(
            output_dir / f"encoders_macro_{macroiteration:03d}.npz",
            encoders=np.asarray(encoders, dtype=np.complex128),
        )
        print(f"Building encoded exact spectrum for macroiteration {macroiteration}...")
        encoded_hamiltonian = build_encoded_conventional_electron_phonon_hamiltonian(
            electronic_hamiltonian,
            states,
            couplings,
            frequencies,
            encoders,
        )
        encoded_e0, encoded_psi0 = exact_ground_state(
            encoded_hamiltonian, backend=args.backend
        )
        encoded_dipoles = _extended_dipoles(
            electronic_dipoles, encoded_hamiltonian, electronic_hamiltonian.shape[0]
        )
        encoded = _raw_mkct_spectrum(
            f"encoded_exact_macro_{macroiteration:03d}",
            encoded_hamiltonian,
            encoded_dipoles,
            encoded_psi0,
            encoded_e0,
            args,
            output_dir,
        )
        row = _spectrum_error(encoded, reference)
        row["workflow"] = "encoded_exact"
        row["macroiteration"] = int(macroiteration)
        row["ground_energy"] = float(encoded_e0)
        encoder_artifact_variant = _elph_nqs_encoder_variant_tag(
            use_qubit_phonon_nqs=True,
            phonon_encoders=encoders,
        )
        row["encoder_artifact_variant"] = encoder_artifact_variant
        metrics.append(row)
        for pole_row in encoded["lowest_poles"]:
            pole_row = dict(pole_row)
            pole_row["macroiteration"] = int(macroiteration)
            pole_rows.append(pole_row)
        first = encoded["lowest_poles"][0]
        print(
            "lowest pole "
            f"macro={macroiteration}: E={first['pole_energy_ev']:.8e} eV, "
            f"osc={first['oscillator_strength']:.8e}, "
            f"fraction={first['fraction_of_total']:.8e}"
            )

        if args.include_nqs_artifacts:
            nqs_present = _elph_nqs_artifacts_present(
                args.data_name,
                path_root=args.molecule_root,
                artifact_variant=encoder_artifact_variant,
            )
            nqs_artifact_rows.append(
                {
                    "macroiteration": int(macroiteration),
                    "encoder_artifact_variant": encoder_artifact_variant,
                    "artifacts_present": bool(nqs_present),
                }
            )
            if nqs_present:
                nqs_h, nqs_dipoles, nqs_psi0, nqs_e0 = load_mkct_data(
                    args.data_name,
                    path_root=args.molecule_root,
                    use_nqs=True,
                    elph_nqs=True,
                    elph_nqs_artifact_variant=encoder_artifact_variant,
                )
                encoded_nqs = _raw_mkct_spectrum(
                    f"encoded_nqs_macro_{macroiteration:03d}",
                    nqs_h,
                    nqs_dipoles,
                    nqs_psi0,
                    nqs_e0,
                    args,
                    output_dir,
                )
                nqs_row = _spectrum_error(encoded_nqs, reference)
                nqs_row["workflow"] = "encoded_nqs"
                nqs_row["macroiteration"] = int(macroiteration)
                nqs_row["ground_energy"] = float(nqs_e0)
                nqs_row["encoder_artifact_variant"] = encoder_artifact_variant
                metrics.append(nqs_row)
                for pole_row in encoded_nqs["lowest_poles"]:
                    pole_row = dict(pole_row)
                    pole_row["macroiteration"] = int(macroiteration)
                    pole_rows.append(pole_row)

        run_gauge_check = (
            args.gauge_check_iterations == "all"
            or (
                args.gauge_check_iterations == "last"
                and macroiteration == last_selected
            )
        )
        if run_gauge_check:
            rotated = _gauge_rotated_encoders(
                encoders, args.seed + 1009 * int(macroiteration)
            )
            rotated_hamiltonian = (
                build_encoded_conventional_electron_phonon_hamiltonian(
                    electronic_hamiltonian,
                    states,
                    couplings,
                    frequencies,
                    rotated,
                )
            )
            rotated_e0, rotated_psi0 = exact_ground_state(
                rotated_hamiltonian, backend=args.backend
            )
            rotated_dipoles = _extended_dipoles(
                electronic_dipoles,
                rotated_hamiltonian,
                electronic_hamiltonian.shape[0],
            )
            rotated_spectrum = _raw_mkct_spectrum(
                f"encoded_exact_macro_{macroiteration:03d}_gauge_rotated",
                rotated_hamiltonian,
                rotated_dipoles,
                rotated_psi0,
                rotated_e0,
                args,
                output_dir,
            )
            delta = rotated_spectrum["isotropic"] - encoded["isotropic"]
            gauge_rows.append(
                {
                    "macroiteration": int(macroiteration),
                    "energy_delta": float(rotated_e0 - encoded_e0),
                    "spectrum_L2_delta": float(np.sqrt(np.mean(delta ** 2))),
                    "spectrum_max_abs_delta": float(np.max(np.abs(delta))),
                }
            )

    reference_poles = []
    for row in reference["lowest_poles"]:
        reference_row = dict(row)
        reference_row["macroiteration"] = 0
        reference_poles.append(reference_row)
    pole_rows = reference_poles + pole_rows

    if metrics:
        metrics_path = output_dir / "encoded_exact_spectrum_metrics.csv"
        metric_fields = sorted({field for row in metrics for field in row})
        with metrics_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=metric_fields)
            writer.writeheader()
            writer.writerows(metrics)
    if nqs_artifact_rows:
        nqs_status_path = output_dir / "encoded_nqs_artifact_status.csv"
        with nqs_status_path.open("w", newline="") as file:
            writer = csv.DictWriter(
                file, fieldnames=list(nqs_artifact_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(nqs_artifact_rows)
    poles_path = output_dir / "lowest_raw_poles.csv"
    pole_fields = [
        "label",
        "macroiteration",
        "rank",
        "direction",
        "pole_energy_ev",
        "oscillator_strength",
        "raw_intensity",
        "total_positive_oscillator_strength",
        "fraction_of_total",
    ]
    with poles_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=pole_fields)
        writer.writeheader()
        for row in pole_rows:
            writer.writerow({field: row.get(field, "") for field in pole_fields})
    if gauge_rows:
        gauge_path = output_dir / "gauge_checks.csv"
        with gauge_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(gauge_rows[0].keys()))
            writer.writeheader()
            writer.writerows(gauge_rows)

    print(f"Saved SVD encoder diagnostics under {output_dir}")


if __name__ == "__main__":
    main()
