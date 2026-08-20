#!/usr/bin/env python3
"""Plot MKCT-NQS cutoff spectra and successive-convergence benchmark."""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from aurora_mkct import FCI_AS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot MKCT-NQS cutoff spectra and successive-MAE convergence."
    )
    parser.add_argument("--data-name", default="C2_sto3g_8_8_pyscf")
    parser.add_argument(
        "--cutoff-dir",
        type=Path,
        default=Path("result/C2_sto3g_8_8_pyscf/C2_mkct_nqs_cutoff_spectra_no_molaware"),
    )
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--broadening-ev", type=float, default=0.136)
    parser.add_argument("--fci-csv", type=Path, default=None)
    parser.add_argument("--summary-csv", type=Path, default=None)
    parser.add_argument("--output-prefix", type=Path, default=None)
    parser.add_argument(
        "--max-overlay-curves",
        type=int,
        default=9,
        help="Maximum number of cutoff spectra to label/draw in the overlay.",
    )
    return parser.parse_args()


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "dejavuserif",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "lines.linewidth": 1.0,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
        }
    )


def load_spectrum_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    if data.ndim != 1 or not {"energy_eV", "intensity"} <= set(data.dtype.names):
        raise ValueError(f"Spectrum CSV has invalid columns: {path}")
    energy = np.asarray(data["energy_eV"], dtype=float)
    intensity = np.asarray(data["intensity"], dtype=float)
    if energy.size != intensity.size or energy.size < 2:
        raise ValueError(f"Spectrum CSV is empty or inconsistent: {path}")
    if not np.all(np.isfinite(energy)) or not np.all(np.isfinite(intensity)):
        raise ValueError(f"Spectrum CSV contains non-finite values: {path}")
    if not np.all(np.diff(energy) > 0.0):
        raise ValueError(f"Spectrum energy grid must increase strictly: {path}")
    return energy, intensity


def parse_cutoff(path: Path) -> int:
    match = re.search(r"_N(\d+)_", path.name)
    if match is None:
        raise ValueError(f"Cannot parse N_cutoff from {path.name}")
    return int(match.group(1))


def load_cutoff_spectra(cutoff_dir: Path, data_name: str) -> list[dict[str, object]]:
    paths = sorted(cutoff_dir.glob(f"{data_name}_spectral_MKCT_NQS_N*_tol*.csv"), key=parse_cutoff)
    if not paths:
        raise FileNotFoundError(f"No cutoff spectra found in {cutoff_dir}")
    spectra = []
    reference_energy = None
    for path in paths:
        energy, intensity = load_spectrum_csv(path)
        if reference_energy is None:
            reference_energy = energy
        else:
            np.testing.assert_allclose(energy, reference_energy)
        spectra.append(
            {
                "N_cutoff": parse_cutoff(path),
                "energy": energy,
                "intensity": intensity,
                "path": path,
            }
        )
    return spectra


def find_summary_csv(cutoff_dir: Path, data_name: str) -> Path:
    candidates = sorted(cutoff_dir.glob(f"{data_name}_MKCT_NQS_cutoff_scan_tol*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No cutoff summary CSV found in {cutoff_dir}")
    return candidates[-1]


def load_summary_csv(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "N_cutoff": int(row["N_cutoff"]),
                    "successive_mae": float(row["successive_mae"]),
                    "target_convergence": float(row["target_convergence"]),
                    "converged": row["converged"].strip().lower() == "true",
                    "selected_cutoff": row["selected_cutoff"].strip(),
                }
            )
    if not rows:
        raise ValueError(f"Cutoff summary is empty: {path}")
    return rows


def find_saved_fci_csv(data_name: str) -> Path | None:
    candidates = sorted(Path(".").glob(f"result*/**/{data_name}_spectral_FCI_*.csv"))
    return candidates[0] if candidates else None


def load_or_compute_fci(
    data_name: str,
    path_root: str,
    xlim: float,
    broadening_ev: float,
    fci_csv: Path | None,
) -> tuple[np.ndarray, np.ndarray, bool, Path]:
    if fci_csv is None:
        fci_csv = find_saved_fci_csv(data_name)
    if fci_csv is not None:
        energy, intensity = load_spectrum_csv(fci_csv)
        return energy, intensity, False, Path(fci_csv)

    dataset_dir = Path(path_root) / data_name
    energy_path = dataset_dir / f"{data_name}_energy_fci.npy"
    intensity_path = dataset_dir / f"{data_name}_intensity_fci.npy"
    if energy_path.is_file() and intensity_path.is_file():
        return np.load(energy_path), np.load(intensity_path), False, energy_path

    energy, intensity = FCI_AS(
        data_name,
        XLIM=xlim,
        SAVE=True,
        path_root=path_root,
        broadening_eV=broadening_ev,
    )
    return np.asarray(energy), np.asarray(intensity), True, energy_path


def molecule_label(data_name: str) -> str:
    base = data_name.split("_sto3g_", 1)[0]

    def repl(match: re.Match[str]) -> str:
        element, number = match.group(1), match.group(2)
        return rf"{element}$_{number}$" if number else element

    return re.sub(r"([A-Z][a-z]?)(\d*)", repl, base)


def selected_overlay_indices(n_spectra: int, max_curves: int) -> set[int]:
    if n_spectra <= max_curves:
        return set(range(n_spectra))
    return set(np.unique(np.linspace(0, n_spectra - 1, max_curves).round().astype(int)))


def write_caption(
    path: Path,
    data_name: str,
    spectra: list[dict[str, object]],
    summary_rows: list[dict[str, object]],
    fci_source: Path,
) -> None:
    target = float(summary_rows[-1]["target_convergence"])
    selected = next((int(row["N_cutoff"]) for row in summary_rows if row["converged"]), None)
    tested = [int(record["N_cutoff"]) for record in spectra]
    selected_text = f" selected N_cutoff={selected}" if selected is not None else " no cutoff selected"
    caption = (
        f"Figure 1 | {molecule_label(data_name)} MKCT-NQS cutoff benchmark. "
        "a, Peak-normalized absorption spectra for selected MKCT-NQS hierarchy "
        "cutoffs overlaid with the FCI reference. b, Successive-spectrum mean "
        "absolute change versus N_cutoff; the dashed horizontal line marks the "
        f"target convergence criterion ({target:.1e}), with{selected_text}. "
        f"The full tested cutoff set was {tested[0]}-{tested[-1]} in steps of 20. "
        "No absolute error against FCI is plotted. No image adjustments were applied. "
        f"FCI source: {fci_source}."
    )
    path.write_text(caption + "\n")


def save_figure(fig: mpl.figure.Figure, output_prefix: Path) -> None:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{output_prefix}.svg", bbox_inches="tight")
    fig.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    fig.savefig(f"{output_prefix}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{output_prefix}.tiff", dpi=600, bbox_inches="tight")


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    spectra = load_cutoff_spectra(args.cutoff_dir, args.data_name)
    summary_path = args.summary_csv or find_summary_csv(args.cutoff_dir, args.data_name)
    summary_rows = load_summary_csv(summary_path)
    fci_energy, fci_intensity, computed_fci, fci_source = load_or_compute_fci(
        args.data_name,
        args.path_root,
        args.xlim,
        args.broadening_ev,
        args.fci_csv,
    )
    output_prefix = args.output_prefix
    if output_prefix is None:
        output_prefix = args.cutoff_dir / f"{args.data_name}_MKCT_NQS_cutoff_benchmark"

    fig, (ax_spec, ax_conv) = plt.subplots(
        2,
        1,
        figsize=(7.01, 4.72),
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.14},
        sharex=False,
    )

    colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(spectra)))
    overlay_indices = selected_overlay_indices(len(spectra), args.max_overlay_curves)
    for index, (color, record) in enumerate(zip(colors, spectra)):
        if index not in overlay_indices:
            continue
        ax_spec.plot(
            record["energy"],
            record["intensity"],
            color=color,
            alpha=0.88,
            linewidth=1.0,
            label=f"N={record['N_cutoff']}",
        )

    ax_spec.plot(
        fci_energy,
        fci_intensity,
        color="black",
        linestyle=(0, (4, 2)),
        linewidth=1.35,
        label="FCI",
        zorder=20,
    )
    ax_spec.set_xlim(0.0, args.xlim)
    ax_spec.set_ylim(bottom=0.0)
    ax_spec.set_ylabel("Normalized intensity")
    ax_spec.text(
        -0.075,
        1.02,
        "a",
        transform=ax_spec.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
    )
    ax_spec.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.17), handlelength=1.8)

    cutoff = np.asarray([row["N_cutoff"] for row in summary_rows if np.isfinite(row["successive_mae"])], dtype=float)
    mae = np.asarray([row["successive_mae"] for row in summary_rows if np.isfinite(row["successive_mae"])], dtype=float)
    target = float(summary_rows[-1]["target_convergence"])
    selected = next((int(row["N_cutoff"]) for row in summary_rows if row["converged"]), None)

    ax_conv.plot(cutoff, mae, color="#0072B2", marker="o", markersize=3.2, linewidth=1.15)
    ax_conv.axhline(target, color="black", linestyle=(0, (4, 2)), linewidth=1.0, label=f"Target={target:.0e}")
    if selected is not None:
        ax_conv.axvline(selected, color="#D55E00", linestyle=(0, (2, 2)), linewidth=1.0)
        ax_conv.text(
            selected,
            target * 1.8,
            f"N={selected}",
            color="#D55E00",
            fontsize=8,
            ha="right",
            va="bottom",
        )
    ax_conv.set_yscale("log")
    ax_conv.set_xlim(0.0, max(float(np.max(cutoff)) * 1.10, args.xlim))
    ax_conv.set_xlabel(r"$N_\mathrm{cutoff}$")
    ax_conv.set_ylabel("Successive MAE")
    ax_conv.text(
        -0.075,
        1.02,
        "b",
        transform=ax_conv.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
    )
    ax_conv.legend(loc="upper right")

    save_figure(fig, output_prefix)
    plt.close(fig)
    write_caption(
        output_prefix.with_name(f"{output_prefix.name}_caption.txt"),
        args.data_name,
        spectra,
        summary_rows,
        fci_source,
    )
    print(f"Saved figure prefix: {output_prefix}")
    print(f"Summary source: {summary_path}")
    print(f"FCI reference computed: {computed_fci}")
    print(f"FCI source: {fci_source}")


if __name__ == "__main__":
    main()
