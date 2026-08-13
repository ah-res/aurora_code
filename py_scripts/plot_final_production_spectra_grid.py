"""Plot final production suite spectra as fixed 2x3 method grids."""

from __future__ import annotations

import argparse
import csv
import os
import re
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "kpnqs_matplotlib"))

import matplotlib.pyplot as plt
import numpy as np


METHODS = (
    ("MKCT", "MKCT", "MKCT"),
    ("MKCT-NQS", "MKCT_NQS", "MKCT-NQS"),
    ("MKCT-ELPH", "MKCT_ELPH_QUBIT", "MKCT-ELPH"),
    ("MKCT-ELPH-ENC", "MKCT_ELPH_QUBIT_ENC", "MKCT-ELPH-ENC"),
    ("MKCT-ELPH-NQS", "MKCT_NQS_ELPH", "MKCT-ELPH-NQS"),
    ("MKCT-ELPH-NQS-ENC", "MKCT_NQS_ELPH_ENC", "MKCT-ELPH-NQS-ENC"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read spectra saved by py_scripts/main_total.py under a final "
            "production suite result root and write 2x3 subplot figures."
        )
    )
    parser.add_argument(
        "--result-root",
        default="result/final_production_suite",
        help="Final production suite result root.",
    )
    parser.add_argument(
        "--data-name",
        help="Qualified dataset name, for example NH3_sto3g_8_7_pyscf.",
    )
    parser.add_argument(
        "--run-label",
        help="Run-label directory under the selected dataset.",
    )
    parser.add_argument(
        "--spectral-convergence",
        help=(
            "Spectral convergence suffix used in CSV names. If omitted, each "
            "run directory is searched for matching spectral CSVs."
        ),
    )
    parser.add_argument(
        "--output-dir",
        help="Directory for generated figures. Defaults to each run directory.",
    )
    parser.add_argument("--xlim", type=float, default=None, help="Optional x-axis limit in eV.")
    parser.add_argument(
        "--formats",
        default="png",
        help="Comma-separated output formats, for example png,pdf.",
    )
    parser.add_argument(
        "--allow-missing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep missing spectra as labeled empty panels instead of failing.",
    )
    parser.add_argument(
        "--list-files",
        action="store_true",
        help="Print the method-to-CSV mapping without writing figures.",
    )
    return parser.parse_args()


def load_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    energies = []
    intensities = []
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        expected = {"energy_eV", "intensity"}
        if set(reader.fieldnames or ()) != expected:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        for row in reader:
            energies.append(float(row["energy_eV"]))
            intensities.append(float(row["intensity"]))
    return np.asarray(energies, dtype=float), np.asarray(intensities, dtype=float)


def spectrum_path(
    run_dir: Path, data_name: str, filename_tag: str, spectral_convergence: str | None
) -> Path | None:
    if spectral_convergence is not None:
        path = run_dir / f"{data_name}_spectral_{filename_tag}_{spectral_convergence}.csv"
        return path if path.is_file() else None
    pattern = re.compile(
        rf"^{re.escape(data_name)}_spectral_{re.escape(filename_tag)}_[^_]+\.csv$"
    )
    matches = sorted(path for path in run_dir.glob("*.csv") if pattern.match(path.name))
    return matches[-1] if matches else None


def candidate_run_dirs(args: argparse.Namespace) -> list[tuple[str, Path]]:
    root = Path(args.result_root)
    if args.data_name and args.run_label:
        return [(args.data_name, root / args.data_name / args.run_label)]
    if args.data_name:
        dataset_dir = root / args.data_name
        return [
            (args.data_name, path)
            for path in sorted(dataset_dir.iterdir())
            if path.is_dir()
        ]
    run_dirs = []
    for dataset_dir in sorted(root.iterdir() if root.is_dir() else ()):
        if not dataset_dir.is_dir():
            continue
        for path in sorted(dataset_dir.iterdir()):
            if path.is_dir():
                run_dirs.append((dataset_dir.name, path))
    return run_dirs


def plot_run(
    data_name: str,
    run_dir: Path,
    *,
    spectral_convergence: str | None,
    output_dir: Path | None,
    formats: tuple[str, ...],
    xlim: float | None,
    allow_missing: bool,
) -> list[Path]:
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12.0, 6.4),
        dpi=300,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    missing = []
    for axis, (_, filename_tag, title) in zip(axes.reshape(-1), METHODS):
        path = spectrum_path(run_dir, data_name, filename_tag, spectral_convergence)
        axis.set_title(title)
        axis.grid(alpha=0.25, linewidth=0.5)
        if path is None:
            missing.append(title)
            axis.text(
                0.5,
                0.5,
                "missing",
                ha="center",
                va="center",
                transform=axis.transAxes,
                color="0.35",
            )
            continue
        energy, intensity = load_spectrum(path)
        axis.plot(energy, intensity, linewidth=1.4)
        if xlim is None and energy.size:
            axis.set_xlim(float(np.nanmin(energy)), float(np.nanmax(energy)))
    if missing and not allow_missing:
        plt.close(fig)
        raise FileNotFoundError(
            f"{run_dir} is missing spectra for: {', '.join(missing)}"
        )
    if xlim is not None:
        for axis in axes.reshape(-1):
            axis.set_xlim(0.0, float(xlim))
    for axis in axes[-1, :]:
        axis.set_xlabel("Energy (eV)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Intensity (a.u.)")
    fig.suptitle(f"{data_name} spectra\n{run_dir.name}")
    fig.tight_layout()

    target_dir = output_dir if output_dir is not None else run_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    written = []
    stem = f"{data_name}_{run_dir.name}_mkct_spectra_2x3"
    for suffix in formats:
        path = target_dir / f"{stem}.{suffix}"
        fig.savefig(path)
        written.append(path)
    plt.close(fig)
    return written


def list_run_files(
    data_name: str,
    run_dir: Path,
    *,
    spectral_convergence: str | None,
) -> None:
    print(f"{data_name} / {run_dir.name}")
    for method_name, filename_tag, _ in METHODS:
        path = spectrum_path(run_dir, data_name, filename_tag, spectral_convergence)
        print(f"  {method_name}: {path.name if path is not None else 'missing'}")


def main() -> None:
    args = parse_args()
    formats = tuple(
        value.strip().lstrip(".")
        for value in args.formats.split(",")
        if value.strip()
    )
    if not formats:
        raise ValueError("--formats must include at least one file extension.")
    output_dir = Path(args.output_dir) if args.output_dir else None
    run_dirs = candidate_run_dirs(args)
    if not run_dirs:
        raise FileNotFoundError(f"No run directories found under {args.result_root}.")

    for data_name, run_dir in run_dirs:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
        if args.list_files:
            list_run_files(
                data_name,
                run_dir,
                spectral_convergence=args.spectral_convergence,
            )
            continue
        written = plot_run(
            data_name,
            run_dir,
            spectral_convergence=args.spectral_convergence,
            output_dir=output_dir,
            formats=formats,
            xlim=args.xlim,
            allow_missing=args.allow_missing,
        )
        for path in written:
            print(f"Wrote {path}")


if __name__ == "__main__":
    main()
