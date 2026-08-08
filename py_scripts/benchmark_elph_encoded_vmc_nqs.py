"""Benchmark encoded ELPH VMC/NQS parameterizations across seeds.

This script exports encoded VMC ELPH-NQS artifacts and records exact-state
diagnostics for each run. It is intended for H2O/N2-sized diagnosis where the
encoded Hilbert space is still enumerable.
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


def _parse_csv_ints(text):
    return tuple(int(value) for value in str(text).split(",") if value.strip())


def _parse_csv_floats(text):
    return tuple(float(value) for value in str(text).split(",") if value.strip())


def _parse_hidden_sizes(text):
    values = _parse_csv_ints(text)
    if not values:
        raise ValueError("--hidden-size must contain at least one positive integer.")
    if any(value <= 0 for value in values):
        raise ValueError("--hidden-size values must be positive.")
    return values


def _scaled_int(value, factor):
    return max(1, int(round(int(value) * float(factor))))


def _load_encoders(path):
    with np.load(path) as archive:
        if "encoders" in archive:
            data = np.asarray(archive["encoders"], dtype=np.complex128)
            return tuple(data[index] for index in range(data.shape[0]))
        keys = sorted(key for key in archive.files if key.startswith("encoder_"))
        if not keys:
            raise ValueError(f"No encoders found in {path}.")
        return tuple(np.asarray(archive[key], dtype=np.complex128) for key in keys)


def _extend_electronic_dipoles(electronic_dipoles, hamiltonian, electronic_dimension):
    if hamiltonian.shape[0] % electronic_dimension != 0:
        raise ValueError("Coupled Hamiltonian dimension is inconsistent.")
    phonon_dimension = hamiltonian.shape[0] // electronic_dimension
    identity = sp.identity(phonon_dimension, dtype=np.complex128, format="csr")
    return [sp.kron(dipole, identity, format="csr") for dipole in electronic_dipoles]


def _raw_mkct_spectrum(
    label,
    hamiltonian,
    dipoles,
    psi0,
    e0,
    xlim,
    n_points,
    mkct_cutoff,
    broadening_ev,
    profile,
    moment_orders,
    n_poles,
    output_dir,
):
    from aurora_mkct.mkct.mkctpy import CFMKCT
    from aurora_mkct.mkct.utils_mkct import HARTREE_TO_EV, _stick_spectrum

    output_dir.mkdir(parents=True, exist_ok=True)
    omega_grid = np.linspace(0.0, float(xlim) / HARTREE_TO_EV, int(n_points))
    order = min(int(mkct_cutoff), int(hamiltonian.shape[0]))
    model = CFMKCT(
        H=hamiltonian,
        dip_sp_XYZ=dipoles,
        N_cutoff=order,
        psi0=np.asarray(psi0, dtype=np.complex128).reshape(-1),
        E0=float(e0),
    )
    model.build_jacobi()
    if float(broadening_ev) > 0:
        result = model.spectrum(
            omega_grid,
            float(broadening_ev) / HARTREE_TO_EV,
            profile=profile,
        )
    else:
        result = _stick_spectrum(model, omega_grid)
    energy_ev = omega_grid * HARTREE_TO_EV
    isotropic = np.asarray(result["isotropic"], dtype=float)
    directional = np.asarray(result["directional"], dtype=float)
    spectrum_path = output_dir / f"{label}_raw_spectrum.csv"
    with spectrum_path.open("w", newline="") as handle:
        fieldnames = ["energy_ev", "isotropic"] + [
            f"direction_{index}" for index in range(directional.shape[0])
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for grid_index, energy in enumerate(energy_ev):
            row = {
                "energy_ev": float(energy),
                "isotropic": float(isotropic[grid_index]),
            }
            for direction_index in range(directional.shape[0]):
                row[f"direction_{direction_index}"] = float(
                    directional[direction_index, grid_index]
                )
            writer.writerow(row)
    plot_path = output_dir / f"{label}_raw_spectrum.png"
    _plot_single_spectrum(plot_path, energy_ev, isotropic, label)

    pole_rows = []
    pole_energies = []
    pole_weights = []
    for direction_index in range(len(dipoles)):
        poles, weights = model.poles_and_weights(direction_index)
        for pole, weight in zip(poles, weights):
            pole_energy = float(pole * HARTREE_TO_EV)
            oscillator_strength = float(np.real(weight))
            pole_energies.append(pole_energy)
            pole_weights.append(oscillator_strength)
            pole_rows.append(
                {
                    "direction": int(direction_index),
                    "pole_energy_ev": pole_energy,
                    "oscillator_strength": oscillator_strength,
                    "raw_intensity": float(2.0 * np.pi * oscillator_strength),
                }
            )
    pole_energies = np.asarray(pole_energies, dtype=float)
    pole_weights = np.asarray(pole_weights, dtype=float)
    positive_weight = np.maximum(pole_weights, 0.0)
    total_weight = float(np.sum(positive_weight))
    order_indices = np.argsort(pole_energies)
    lowest_poles = []
    for rank, pole_index in enumerate(order_indices[: int(n_poles)]):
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
        lowest_poles.append(row)

    moments = {}
    for order_index in range(int(moment_orders) + 1):
        moments[f"M{order_index}"] = float(
            np.sum(positive_weight * np.power(pole_energies, order_index))
        )
    return {
        "label": label,
        "N_cutoff": int(order),
        "energy_grid_ev": energy_ev,
        "isotropic": isotropic,
        "moments": moments,
        "lowest_poles": lowest_poles,
        "spectrum_path": str(spectrum_path),
        "spectrum_plot_path": str(plot_path),
    }


def _spectrum_error(candidate, reference):
    delta = np.asarray(candidate["isotropic"]) - np.asarray(reference["isotropic"])
    row = {
        "spectrum_N_cutoff": int(candidate["N_cutoff"]),
        "spectrum_L1_error": float(np.mean(np.abs(delta))),
        "spectrum_L2_error": float(np.sqrt(np.mean(delta ** 2))),
        "spectrum_max_abs_error": float(np.max(np.abs(delta))),
        "spectrum_path": candidate["spectrum_path"],
        "spectrum_plot_path": candidate["spectrum_plot_path"],
        "reference_spectrum_path": reference["spectrum_path"],
        "reference_spectrum_plot_path": reference["spectrum_plot_path"],
    }
    for key, reference_value in reference["moments"].items():
        candidate_value = float(candidate["moments"][key])
        row[f"spectrum_{key}_candidate"] = candidate_value
        row[f"spectrum_{key}_reference"] = float(reference_value)
        row[f"spectrum_{key}_delta"] = float(candidate_value - reference_value)
    reference_poles = reference["lowest_poles"]
    candidate_poles = candidate["lowest_poles"]
    for index in range(min(len(reference_poles), len(candidate_poles), 5)):
        row[f"pole_{index}_energy_delta_ev"] = float(
            candidate_poles[index]["pole_energy_ev"]
            - reference_poles[index]["pole_energy_ev"]
        )
        row[f"pole_{index}_strength_delta"] = float(
            candidate_poles[index]["oscillator_strength"]
            - reference_poles[index]["oscillator_strength"]
        )
    if candidate_poles:
        row["lowest_pole_energy_ev"] = float(candidate_poles[0]["pole_energy_ev"])
        row["lowest_pole_strength"] = float(candidate_poles[0]["oscillator_strength"])
        row["lowest_pole_weight_fraction"] = float(candidate_poles[0]["fraction_of_total"])
    return row


def _write_lowest_poles(path, rows):
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_single_spectrum(path, energy_ev, isotropic, label):
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.plot(energy_ev, isotropic, color="black", linewidth=1.5)
    axis.set_xlabel("Energy (eV)")
    axis.set_ylabel("Raw isotropic intensity")
    axis.set_title(label)
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_spectrum_overlay(path, spectra):
    if not spectra:
        return
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 4.5))
    for label, spectrum in spectra:
        axis.plot(
            spectrum["energy_grid_ev"],
            spectrum["isotropic"],
            label=label,
            linewidth=1.5,
        )
    axis.set_xlabel("Energy (eV)")
    axis.set_ylabel("Raw isotropic intensity")
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run encoded ELPH VMC/NQS state-quality benchmarks."
    )
    parser.add_argument("data_names", nargs="+")
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument(
        "--encoder-file",
        default=None,
        help="Encoder .npz path. May include {data_name}.",
    )
    parser.add_argument(
        "--generate-encoders",
        action="store_true",
        help="Generate SVD encoders when --encoder-file is absent or missing.",
    )
    parser.add_argument("--full-levels", type=int, default=None)
    parser.add_argument("--encoded-levels", type=int, default=4)
    parser.add_argument("--encoder-macroiterations", type=int, default=50)
    parser.add_argument("--encoder-backend", choices=("scipy", "cupy", "auto"), default="scipy")
    parser.add_argument("--svd-energy-tol", type=float, default=1e-8)
    parser.add_argument("--svd-projector-tol", type=float, default=1e-4)
    parser.add_argument("--svd-discarded-weight-tol", type=float, default=1e-6)
    parser.add_argument("--svd-cutoff-gap-tol", type=float, default=1e-10)
    parser.add_argument("--svd-stability-window", type=int, default=3)
    parser.add_argument("--phonon-cutoffs", default="7")
    parser.add_argument("--huang-rhys-cutoff", type=float, default=0.01)
    parser.add_argument("--train-epochs", type=int, default=300)
    parser.add_argument("--init-epochs", type=int, default=100)
    parser.add_argument("--exact-init-epochs", type=int, default=0)
    parser.add_argument(
        "--init-loss-mode",
        choices=("log_phase", "normalized_state"),
        default="normalized_state",
        help="Supervised loss used for electronic-vacuum warm-start pretraining.",
    )
    parser.add_argument(
        "--warm-starts",
        default="physical",
        help=(
            "Comma-separated warm-start comparison set: physical,zero_label,exact. "
            "exact uses --exact-init-epochs and skips electronic-vacuum pretraining."
        ),
    )
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--hidden-size",
        default="16",
        help="Comma-separated hidden layer widths for the mixed-radix NQS.",
    )
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument(
        "--parameterizations",
        default="qubit,modewise",
        help="Comma-separated subset of: qubit,modewise.",
    )
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--samples-max", type=int, default=1000000)
    parser.add_argument("--unique-min", type=int, default=100)
    parser.add_argument("--unique-max", type=int, default=10000)
    parser.add_argument(
        "--sample-factors",
        default="1",
        help="Comma-separated factors multiplying --samples/--samples-max.",
    )
    parser.add_argument(
        "--unique-factors",
        default="1",
        help="Comma-separated factors multiplying --unique-min/--unique-max.",
    )
    parser.add_argument("--output-freq", type=int, default=50)
    parser.add_argument("--max-export-dim", type=int, default=200000)
    parser.add_argument(
        "--spectrum",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute raw MKCT spectrum metrics against encoded-exact reference.",
    )
    parser.add_argument("--mkct-cutoff", type=int, default=70)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--broadening-ev", type=float, default=0.0)
    parser.add_argument("--profile", choices=("gaussian", "lorentzian"), default="gaussian")
    parser.add_argument("--moment-orders", type=int, default=6)
    parser.add_argument("--n-poles", type=int, default=8)
    parser.add_argument(
        "--spectrum-dir",
        default=None,
        help="Directory for raw spectrum CSV/PNG files. Defaults beside output CSV.",
    )
    parser.add_argument(
        "--output-csv",
        default="result/elph_encoded_vmc_nqs_benchmark.csv",
    )
    return parser.parse_args()


def _encoder_path_for_data_name(args, data_name):
    if args.encoder_file is not None:
        return Path(args.encoder_file.format(data_name=data_name))
    return (
        Path("result")
        / data_name
        / "elph_encoded_vmc_nqs_benchmark"
        / "svd_encoders.npz"
    )


def _check_required_operator_artifacts(args, data_name):
    dataset_dir = Path(args.path_root) / data_name
    required = [
        dataset_dir / f"{data_name}_ham_sp.pkl",
        dataset_dir / f"{data_name}_dip_sp_XYZ.pkl",
        dataset_dir / f"{data_name}_qubit_hamiltonian.pkl",
        dataset_dir / f"{data_name}_qubit_dipole_series.pkl",
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        joined = "\n  ".join(str(path) for path in missing)
        raise FileNotFoundError(
            "Encoded ELPH VMC benchmark requires electronic sparse and qubit "
            "operator artifacts. Missing:\n  "
            f"{joined}\nRegenerate molecular/MKCT/NQS operator artifacts for "
            f"{data_name} before running this benchmark."
        )


def _load_or_generate_encoders(
    args,
    data_name,
    encoder_path,
    couplings,
    frequencies,
    cutoffs,
):
    if encoder_path.is_file():
        return _load_encoders(encoder_path)
    if not args.generate_encoders:
        raise FileNotFoundError(
            f"Missing encoder file {encoder_path}. Pass --generate-encoders "
            "to regenerate SVD encoders for this benchmark."
        )

    from aurora_mkct.elph import (
        load_active_space_states,
        load_electronic_hamiltonian,
        save_molecular_phonon_encoder_result,
        svd_molecular_phonon_encoders,
    )

    full_levels = (
        int(args.full_levels)
        if args.full_levels is not None
        else int(max(int(value) for value in cutoffs) + 1)
    )
    if any(int(cutoff) + 1 != full_levels for cutoff in cutoffs):
        raise ValueError(
            "SVD encoder generation expects uniform local full levels; pass "
            "--full-levels after matching --phonon-cutoffs."
        )
    electronic_hamiltonian = load_electronic_hamiltonian(
        data_name,
        path_root=args.path_root,
    )
    states = load_active_space_states(data_name, path_root=args.path_root)
    print(
        "Generating SVD phonon encoders for benchmark: "
        f"{data_name}, full_levels={full_levels}, "
        f"encoded_levels={args.encoded_levels}, "
        f"macroiterations={args.encoder_macroiterations}.",
        flush=True,
    )
    result = svd_molecular_phonon_encoders(
        electronic_hamiltonian,
        states,
        np.asarray(couplings, dtype=float),
        np.asarray(frequencies, dtype=float),
        full_levels,
        int(args.encoded_levels),
        macroiterations=int(args.encoder_macroiterations),
        energy_tol=float(args.svd_energy_tol),
        projector_tol=float(args.svd_projector_tol),
        discarded_weight_tol=float(args.svd_discarded_weight_tol),
        cutoff_gap_tol=float(args.svd_cutoff_gap_tol),
        stability_window=int(args.svd_stability_window),
        check_energy_convergence=True,
        check_projector_convergence=True,
        check_discarded_weight_convergence=True,
        verbose=True,
        backend=args.encoder_backend,
    )
    encoder_path.parent.mkdir(parents=True, exist_ok=True)
    save_molecular_phonon_encoder_result(encoder_path, result)
    return tuple(np.asarray(encoder, dtype=np.complex128) for encoder in result["encoders"])


def main():
    args = parse_args()
    from aurora_mkct.mkct.utils_mkct import (
        _load_mkct_operators,
        export_mkct_elph_nqs_artifacts,
        load_mkct_data,
    )
    from aurora_mkct.elph import (
        build_encoded_conventional_electron_phonon_hamiltonian,
        calculate_pyscf_eph_couplings_and_frequencies,
        exact_ground_state,
        load_active_space_states,
        parse_phonon_cutoffs,
        select_huang_rhys_modes_for_couplings,
    )

    seeds = _parse_csv_ints(args.seeds)
    sample_factors = _parse_csv_floats(args.sample_factors)
    unique_factors = _parse_csv_floats(args.unique_factors)
    hidden_size = _parse_hidden_sizes(args.hidden_size)
    parameterizations = tuple(
        value.strip() for value in args.parameterizations.split(",") if value.strip()
    )
    for value in parameterizations:
        if value not in {"qubit", "modewise"}:
            raise ValueError("parameterizations must contain only qubit/modewise.")
    warm_starts = tuple(
        value.strip() for value in args.warm_starts.split(",") if value.strip()
    )
    for value in warm_starts:
        if value not in {"physical", "zero_label", "exact"}:
            raise ValueError("warm-starts must contain only physical/zero_label/exact.")
    if "exact" in warm_starts and int(args.exact_init_epochs) <= 0:
        raise ValueError("--warm-starts exact requires --exact-init-epochs > 0.")

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    spectrum_dir = (
        Path(args.spectrum_dir)
        if args.spectrum_dir is not None
        else output_csv.parent / "spectra"
    )
    if args.spectrum:
        spectrum_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    pole_rows = []
    for data_name in args.data_names:
        _check_required_operator_artifacts(args, data_name)
        couplings, frequencies = calculate_pyscf_eph_couplings_and_frequencies(
            data_name,
            path_root=args.path_root,
        )
        cutoffs = parse_phonon_cutoffs(args.phonon_cutoffs, n_modes=couplings.shape[1])
        couplings, cutoffs, selected_modes, _, _ = select_huang_rhys_modes_for_couplings(
            couplings,
            frequencies,
            cutoffs,
            cutoff=args.huang_rhys_cutoff,
        )
        frequencies = np.asarray(frequencies, dtype=float)[selected_modes]
        encoder_path = _encoder_path_for_data_name(args, data_name)
        encoders = _load_or_generate_encoders(
            args,
            data_name,
            encoder_path,
            couplings,
            frequencies,
            cutoffs,
        )
        if len(encoders) != np.asarray(couplings).shape[1]:
            raise ValueError(
                f"{encoder_path} contains {len(encoders)} encoders, but "
                f"Huang-Rhys filtering selected {np.asarray(couplings).shape[1]} modes."
            )
        _, _, electronic_state, electronic_energy = load_mkct_data(
            data_name,
            path_root=args.path_root,
            use_nqs=False,
        )
        reference_spectrum = None
        spectrum_overlays = []
        if args.spectrum:
            electronic_hamiltonian, electronic_dipoles = _load_mkct_operators(
                data_name,
                path_root=args.path_root,
                use_nqs=False,
            )
            states = load_active_space_states(data_name, path_root=args.path_root)
            encoded_hamiltonian = build_encoded_conventional_electron_phonon_hamiltonian(
                electronic_hamiltonian,
                states,
                np.asarray(couplings, dtype=float),
                np.asarray(frequencies, dtype=float),
                encoders,
            )
            exact_energy, exact_state = exact_ground_state(encoded_hamiltonian)
            encoded_dipoles = _extend_electronic_dipoles(
                electronic_dipoles,
                encoded_hamiltonian,
                electronic_hamiltonian.shape[0],
            )
            label = f"{data_name}_encoded_exact"
            reference_spectrum = _raw_mkct_spectrum(
                label,
                encoded_hamiltonian,
                encoded_dipoles,
                exact_state,
                exact_energy,
                args.xlim,
                args.n_points,
                args.mkct_cutoff,
                args.broadening_ev,
                args.profile,
                args.moment_orders,
                args.n_poles,
                spectrum_dir / data_name,
            )
            spectrum_overlays.append(("encoded exact", reference_spectrum))
            for pole in reference_spectrum["lowest_poles"]:
                row = dict(pole)
                row.update(
                    {
                        "data_name": data_name,
                        "parameterization": "encoded_exact",
                        "seed": -1,
                    }
                )
                pole_rows.append(row)
        for parameterization in parameterizations:
            for warm_start in warm_starts:
                for seed in seeds:
                    for sample_factor in sample_factors:
                        for unique_factor in unique_factors:
                            phonon_vacuum_strategy = (
                                "physical" if warm_start == "exact" else warm_start
                            )
                            init_epochs = 0 if warm_start == "exact" else args.init_epochs
                            exact_init_epochs = (
                                args.exact_init_epochs if warm_start == "exact" else 0
                            )
                            samples = _scaled_int(args.samples, sample_factor)
                            samples_max = _scaled_int(args.samples_max, sample_factor)
                            unique_min = _scaled_int(args.unique_min, unique_factor)
                            unique_max = _scaled_int(args.unique_max, unique_factor)
                            artifact_label = (
                                f"ws{warm_start}_seed{int(seed)}_"
                                f"sf{sample_factor:g}_uf{unique_factor:g}"
                            )
                            print(
                                "Running encoded ELPH VMC benchmark: "
                                f"{data_name}, parameterization={parameterization}, "
                                f"warm_start={warm_start}, "
                                f"seed={seed}, sample_factor={sample_factor:g}, "
                                f"unique_factor={unique_factor:g}",
                                flush=True,
                            )
                            summary = export_mkct_elph_nqs_artifacts(
                                data_name,
                                path_root=args.path_root,
                                couplings=np.asarray(couplings, dtype=float),
                                phonon_frequencies=np.asarray(frequencies, dtype=float),
                                phonon_cutoffs=tuple(int(value) for value in cutoffs),
                                train_epochs=args.train_epochs,
                                lr=args.lr,
                                seed=seed,
                                nqs_hidden_size=hidden_size,
                                electronic_initial_state=electronic_state,
                                init_epochs=init_epochs,
                                phonon_encoders=encoders,
                                use_qubit_phonon_nqs=True,
                                nqs_backend="vmc",
                                vmc_n_samples=samples,
                                vmc_n_samples_max=samples_max,
                                vmc_n_unq_samples_min=unique_min,
                                vmc_n_unq_samples_max=unique_max,
                                vmc_output_freq=args.output_freq,
                                vmc_max_export_dimension=args.max_export_dim,
                                vmc_phonon_parameterization=parameterization,
                                vmc_exact_init_epochs=exact_init_epochs,
                                vmc_artifact_label=artifact_label,
                                vmc_phonon_vacuum_strategy=phonon_vacuum_strategy,
                                vmc_init_loss_mode=args.init_loss_mode,
                            )
                            diagnostics = summary.get("diagnostics") or {}
                            sampling = summary.get("sampling") or {}
                            row = {
                                "data_name": data_name,
                                "encoder_file": str(encoder_path),
                                "selected_modes": ",".join(
                                    str(int(value)) for value in selected_modes
                                ),
                                "parameterization": parameterization,
                                "warm_start": warm_start,
                                "phonon_vacuum_strategy": phonon_vacuum_strategy,
                                "init_loss_mode": args.init_loss_mode,
                                "hidden_size": ",".join(
                                    str(value) for value in hidden_size
                                ),
                                "init_epochs": int(init_epochs),
                                "exact_init_epochs": int(exact_init_epochs),
                                "seed": int(seed),
                                "sample_factor": float(sample_factor),
                                "unique_factor": float(unique_factor),
                                "samples": int(samples),
                                "samples_max": int(samples_max),
                                "unique_min": int(unique_min),
                                "unique_max": int(unique_max),
                                "artifact_variant": summary.get("artifact_variant"),
                                "dimension": summary.get("dimension"),
                                "energy": summary.get("energy"),
                                "electronic_reference_energy": float(electronic_energy),
                                "export_skipped": bool(
                                    summary.get("export_skipped", False)
                                ),
                                "skip_reason": summary.get("skip_reason"),
                            }
                            for key in (
                                "probe_n_samples",
                                "probe_unique",
                                "used_warm_start_probe",
                                "export_probe_n_samples",
                                "export_probe_unique",
                                "physical_unique_limit",
                                "dimension_unique_floor",
                                "debug_sample_cap",
                            ):
                                if key in sampling:
                                    row[f"sampling_{key}"] = sampling[key]
                            row.update(diagnostics)
                            if args.spectrum and not row["export_skipped"]:
                                hamiltonian, dipoles, psi0, e0 = load_mkct_data(
                                    data_name,
                                    path_root=args.path_root,
                                    use_nqs=True,
                                    elph_nqs=True,
                                    elph_nqs_artifact_variant=summary[
                                        "artifact_variant"
                                    ],
                                )
                                candidate_label = (
                                    f"{data_name}_{parameterization}_{artifact_label}"
                                )
                                candidate_spectrum = _raw_mkct_spectrum(
                                    candidate_label,
                                    hamiltonian,
                                    dipoles,
                                    psi0,
                                    e0,
                                    args.xlim,
                                    args.n_points,
                                    args.mkct_cutoff,
                                    args.broadening_ev,
                                    args.profile,
                                    args.moment_orders,
                                    args.n_poles,
                                    spectrum_dir / data_name,
                                )
                                row.update(
                                    _spectrum_error(
                                        candidate_spectrum, reference_spectrum
                                    )
                                )
                                spectrum_overlays.append(
                                    (
                                        f"{parameterization} {artifact_label}",
                                        candidate_spectrum,
                                    )
                                )
                                for pole in candidate_spectrum["lowest_poles"]:
                                    pole_row = dict(pole)
                                    pole_row.update(
                                        {
                                            "data_name": data_name,
                                            "parameterization": parameterization,
                                            "warm_start": warm_start,
                                            "seed": int(seed),
                                            "sample_factor": float(sample_factor),
                                            "unique_factor": float(unique_factor),
                                        }
                                    )
                                    pole_rows.append(pole_row)
                            rows.append(row)

                            fieldnames = sorted({key for item in rows for key in item})
                            with output_csv.open("w", newline="") as handle:
                                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                                writer.writeheader()
                                writer.writerows(rows)
                            if args.spectrum:
                                _write_lowest_poles(
                                    output_csv.with_name(
                                        output_csv.stem + "_lowest_poles.csv"
                                    ),
                                    pole_rows,
                                )
        if args.spectrum:
            _plot_spectrum_overlay(
                spectrum_dir / data_name / "encoded_vmc_spectrum_overlay.png",
                spectrum_overlays,
            )
    print(f"Wrote benchmark diagnostics to {output_csv}")
    if args.spectrum:
        print(
            "Wrote spectrum diagnostics to "
            f"{output_csv.with_name(output_csv.stem + '_lowest_poles.csv')} "
            f"and {spectrum_dir}"
        )


if __name__ == "__main__":
    main()
