"""Benchmark CF-MKCT convergence tolerances against a saved FCI spectrum."""

import argparse
import csv
import gc
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

parser = argparse.ArgumentParser(
    description="Benchmark CF-MKCT convergence tolerances against saved FCI."
)
parser.add_argument(
    "--data-name",
    default="NH3_sto3g_8_7",
    help="Qualified molecular dataset name (default: NH3_sto3g_8_7).",
)
parser.add_argument(
    "--path-root",
    default="./molecules",
    help="Molecular dataset root (default: ./molecules).",
)
parser.add_argument("--xlim", type=float, default=50.0)
parser.add_argument("--broadening-ev", type=float, default=0.136)
parser.add_argument(
    "--use-nqs",
    action="store_true",
    help="Benchmark CF-MKCT using the exported neural quantum state.",
)
parser.add_argument(
    "--output",
    type=Path,
    default=None,
    help="Output CSV path; defaults to result/<data-name>_mkct_benchmark.csv.",
)
parser.add_argument(
    "--plot-output",
    type=Path,
    default=None,
    help="Comparison plot path; defaults to the benchmark CSV path with .png.",
)
args = parser.parse_args()

import matplotlib.pyplot as plt
import numpy as np

from snqs_kpm.mkct import MKCT_AS


TOLERANCES = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


def load_saved_fci(data_name: str, path_root: str):
    """Load a persisted FCI spectrum without launching an FCI calculation."""
    dataset = Path(path_root) / data_name
    energy_path = dataset / f"{data_name}_energy_fci.npy"
    intensity_path = dataset / f"{data_name}_intensity_fci.npy"
    if not energy_path.is_file() or not intensity_path.is_file():
        return None
    energy = np.asarray(np.load(energy_path), dtype=float).reshape(-1)
    intensity = np.asarray(np.load(intensity_path), dtype=float).reshape(-1)
    if energy.size != intensity.size or not np.all(np.isfinite(energy)):
        raise ValueError("Saved FCI energy and intensity arrays are incompatible.")
    if not np.all(np.isfinite(intensity)):
        raise ValueError("Saved FCI intensity contains non-finite values.")
    return energy, intensity


def main() -> None:
    output = args.output
    if output is None:
        output = Path("result") / f"{args.data_name}_mkct_benchmark.csv"
    plot_output = args.plot_output or output.with_suffix(".png")

    fci_spectrum = load_saved_fci(args.data_name, args.path_root)
    if fci_spectrum is None:
        raise FileNotFoundError(
            f"Saved FCI spectrum unavailable for {args.data_name}; "
            "the benchmark requires an FCI reference."
        )
    print("Using saved FCI spectrum; no FCI calculation will be run.")

    # Add every timed spectrum immediately so the large Krylov work arrays can
    # still be released between independent convergence benchmarks.
    figure, axis = plt.subplots(dpi=200)
    fci_energy, fci_intensity = fci_spectrum
    axis.plot(
        fci_energy,
        fci_intensity,
        "--",
        color="black",
        linewidth=1.5,
        zorder=10,
        label="FCI reference",
    )

    rows = []
    for tolerance in TOLERANCES:
        start = time.perf_counter()
        energy, intensity, info = MKCT_AS(
            args.data_name,
            N_cutoff=None,
            XLIM=args.xlim,
            SAVE=False,
            path_root=args.path_root,
            broadening_eV=args.broadening_ev,
            cutoff_tolerance=tolerance,
            use_nqs=args.use_nqs,
            return_info=True,
        )
        elapsed = time.perf_counter() - start

        reference = np.interp(energy, fci_energy, fci_intensity)
        difference = np.abs(intensity - reference)
        mae_fci = float(np.mean(difference))
        max_error_fci = float(np.max(difference))

        rows.append({
            "convergence_tolerance": tolerance,
            "selected_cutoff": info["N_cutoff"],
            "time_seconds": elapsed,
            "fci_mae": mae_fci,
            "fci_max_error": max_error_fci,
        })
        axis.plot(
            energy,
            intensity,
            linewidth=1.0,
            label=f"CF-MKCT tolerance={tolerance:.0e}",
        )
        # High-cutoff Lanczos runs retain large Krylov bases temporarily; force
        # their release before timing the next independent convergence target.
        del energy, intensity, info
        gc.collect()

    headings = (
        "tolerance",
        "cutoff",
        "time (s)",
        "FCI MAE",
        "FCI max error",
    )
    print("\n" + " | ".join(f"{heading:>14s}" for heading in headings))
    print("-" * 105)
    for row in rows:
        print(
            f"{row['convergence_tolerance']:14.1e} | "
            f"{row['selected_cutoff']:14d} | "
            f"{row['time_seconds']:14.3f} | "
            f"{row['fci_mae']:14.6e} | "
            f"{row['fci_max_error']:14.6e}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved benchmark results to {output}")

    axis.set_xlim(0.0, args.xlim)
    axis.set_xlabel("Energy (eV)")
    axis.set_ylabel("Normalized intensity (a.u.)")
    axis.set_title(f"{args.data_name} CF-MKCT convergence benchmark")
    axis.legend(fontsize="small")
    figure.tight_layout()
    plot_output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_output, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved benchmark spectra comparison to {plot_output}")


if __name__ == "__main__":
    main()
