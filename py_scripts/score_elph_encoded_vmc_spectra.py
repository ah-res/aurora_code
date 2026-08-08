"""Score spectra for already-exported encoded ELPH VMC/NQS artifacts.

This postprocesses rows written by benchmark_elph_encoded_vmc_nqs.py without
rerunning VMC training. It is intended for multi-seed spectroscopy diagnostics
after state-quality benchmark rows have already exported MKCT artifacts.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from py_scripts.benchmark_elph_encoded_vmc_nqs import (  # noqa: E402
    _extend_electronic_dipoles,
    _load_encoders,
    _plot_spectrum_overlay,
    _raw_mkct_spectrum,
    _spectrum_error,
    _write_lowest_poles,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compute MKCT spectrum errors for existing encoded ELPH VMC/NQS "
            "benchmark artifact variants."
        )
    )
    parser.add_argument("benchmark_csv")
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument(
        "--encoder-file",
        default=None,
        help=(
            "Encoder .npz path. May include {data_name}. Defaults to "
            "result/{data_name}/elph_encoded_vmc_nqs_benchmark/svd_encoders.npz."
        ),
    )
    parser.add_argument("--phonon-cutoffs", default="7")
    parser.add_argument("--huang-rhys-cutoff", type=float, default=0.01)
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
    parser.add_argument("--output-csv", default=None)
    return parser.parse_args()


def _encoder_path(args, data_name):
    if args.encoder_file is not None:
        return Path(args.encoder_file.format(data_name=data_name))
    return (
        Path("result")
        / data_name
        / "elph_encoded_vmc_nqs_benchmark"
        / "svd_encoders.npz"
    )


def _group_rows(rows):
    grouped = {}
    for row in rows:
        data_name = row.get("data_name")
        if not data_name:
            raise ValueError("Benchmark CSV row is missing data_name.")
        grouped.setdefault(data_name, []).append(row)
    return grouped


def _reference_spectrum(args, data_name, output_dir):
    from aurora_mkct.elph import (
        build_encoded_conventional_electron_phonon_hamiltonian,
        calculate_pyscf_eph_couplings_and_frequencies,
        exact_ground_state,
        load_active_space_states,
        parse_phonon_cutoffs,
        select_huang_rhys_modes_for_couplings,
    )
    from aurora_mkct.mkct.utils_mkct import _load_mkct_operators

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
    del cutoffs
    frequencies = np.asarray(frequencies, dtype=float)[selected_modes]
    encoders = _load_encoders(_encoder_path(args, data_name))
    if len(encoders) != np.asarray(couplings).shape[1]:
        raise ValueError(
            f"{_encoder_path(args, data_name)} contains {len(encoders)} encoders, "
            f"but Huang-Rhys filtering selected {np.asarray(couplings).shape[1]} modes."
        )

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
    return _raw_mkct_spectrum(
        f"{data_name}_encoded_exact",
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
        output_dir,
    )


def main():
    args = parse_args()
    input_csv = Path(args.benchmark_csv)
    output_csv = (
        Path(args.output_csv)
        if args.output_csv is not None
        else input_csv.with_name(input_csv.stem + "_spectra.csv")
    )
    spectrum_dir = (
        Path(args.spectrum_dir)
        if args.spectrum_dir is not None
        else output_csv.parent / (output_csv.stem + "_spectra")
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    spectrum_dir.mkdir(parents=True, exist_ok=True)

    with input_csv.open() as handle:
        rows = list(csv.DictReader(handle))
    scored_rows = []
    pole_rows = []

    from aurora_mkct.mkct.utils_mkct import load_mkct_data

    for data_name, data_rows in _group_rows(rows).items():
        data_output_dir = spectrum_dir / data_name
        reference = _reference_spectrum(args, data_name, data_output_dir)
        overlays = [("encoded exact", reference)]
        for pole in reference["lowest_poles"]:
            row = dict(pole)
            row.update(
                {
                    "data_name": data_name,
                    "parameterization": "encoded_exact",
                    "warm_start": "exact_reference",
                    "seed": -1,
                }
            )
            pole_rows.append(row)

        for row in data_rows:
            scored = dict(row)
            if str(row.get("export_skipped", "")).lower() == "true":
                scored["spectrum_skip_reason"] = row.get("skip_reason") or "export_skipped"
                scored_rows.append(scored)
                continue
            artifact_variant = row.get("artifact_variant")
            if not artifact_variant:
                scored["spectrum_skip_reason"] = "missing_artifact_variant"
                scored_rows.append(scored)
                continue

            hamiltonian, dipoles, psi0, e0 = load_mkct_data(
                data_name,
                path_root=args.path_root,
                use_nqs=True,
                elph_nqs=True,
                elph_nqs_artifact_variant=artifact_variant,
            )
            label = (
                f"{data_name}_{row.get('parameterization', 'unknown')}_"
                f"ws{row.get('warm_start', 'unknown')}_seed{row.get('seed', 'x')}_"
                f"sf{float(row.get('sample_factor', 1.0)):g}_"
                f"uf{float(row.get('unique_factor', 1.0)):g}"
            )
            candidate = _raw_mkct_spectrum(
                label,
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
                data_output_dir,
            )
            scored.update(_spectrum_error(candidate, reference))
            scored_rows.append(scored)
            overlays.append((label, candidate))
            for pole in candidate["lowest_poles"]:
                pole_row = dict(pole)
                pole_row.update(
                    {
                        "data_name": data_name,
                        "parameterization": row.get("parameterization"),
                        "warm_start": row.get("warm_start"),
                        "seed": row.get("seed"),
                        "sample_factor": row.get("sample_factor"),
                        "unique_factor": row.get("unique_factor"),
                    }
                )
                pole_rows.append(pole_row)
        _plot_spectrum_overlay(data_output_dir / "encoded_vmc_spectrum_overlay.png", overlays)

    fieldnames = sorted({key for row in scored_rows for key in row})
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scored_rows)
    _write_lowest_poles(output_csv.with_name(output_csv.stem + "_lowest_poles.csv"), pole_rows)
    print(f"Wrote spectrum-scored benchmark CSV to {output_csv}")
    print(
        "Wrote raw spectra, lowest poles, and overlays under "
        f"{spectrum_dir}"
    )


if __name__ == "__main__":
    main()
