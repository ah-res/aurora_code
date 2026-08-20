"""Plot NH3 MKCT-NQS cutoff spectra overlaid with the FCI reference."""

import argparse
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot NH3 MKCT-NQS spectra for all N_cutoff values vs FCI."
    )
    parser.add_argument("--data-name", default="NH3_sto3g_8_7_pyscf")
    parser.add_argument(
        "--cutoff-dir",
        type=Path,
        default=Path(
            "result/NH3_sto3g_8_7_pyscf/nh3_mkct_nqs_cutoff_spectra_no_molaware"
        ),
    )
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--broadening-ev", type=float, default=0.136)
    parser.add_argument(
        "--fci-csv",
        type=Path,
        default=None,
        help="Optional saved FCI spectrum CSV with energy_eV,intensity columns.",
    )
    parser.add_argument("--output-prefix", type=Path, default=None)
    return parser.parse_args()


def configure_matplotlib():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 14,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 1.1,
            "axes.labelsize": 17,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 11,
            "legend.frameon": False,
            "lines.linewidth": 1.6,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "xtick.major.size": 5.0,
            "ytick.major.size": 5.0,
        }
    )


def load_spectrum_csv(path):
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
        raise ValueError(f"Spectrum energy grid must be strictly increasing: {path}")
    return energy, intensity


def parse_cutoff(path):
    match = re.search(r"_N(\d+)_", path.name)
    if match is None:
        raise ValueError(f"Cannot parse N_cutoff from {path.name}")
    return int(match.group(1))


def load_cutoff_spectra(cutoff_dir, data_name):
    paths = sorted(
        cutoff_dir.glob(f"{data_name}_spectral_MKCT_NQS_N*_tol*.csv"),
        key=parse_cutoff,
    )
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


def find_saved_fci_csv(data_name):
    candidates = sorted(
        Path(".").glob(f"result*/**/{data_name}_spectral_FCI_*.csv")
    )
    return candidates[0] if candidates else None


def load_or_compute_fci(data_name, path_root, xlim, broadening_ev, fci_csv=None):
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
    try:
        energy, intensity = FCI_AS(
            data_name,
            XLIM=xlim,
            SAVE=True,
            path_root=path_root,
            broadening_eV=broadening_ev,
        )
    except FileNotFoundError as error:
        raise FileNotFoundError(
            "No saved FCI CSV/NumPy spectrum was found, and FCI_AS could not "
            "run from the current molecular artifacts. Provide --fci-csv or "
            "restore the base Hamiltonian/dipole inputs."
        ) from error
    return np.asarray(energy), np.asarray(intensity), True, energy_path


def write_caption(path, data_name, fci_source):
    caption = (
        "Figure 1 | NH3 MKCT-NQS spectrum convergence against FCI. "
        "Peak-normalized absorption spectra for the NH3 active-space dataset "
        f"{data_name}, comparing MKCT-NQS hierarchy cutoffs "
        "N=10, 30, 50, 70, 90, 110 and 130 with the FCI reference. "
        "Colored solid curves denote MKCT-NQS spectra at the indicated "
        "N_cutoff values; the black dashed curve denotes FCI. Intensities are "
        "normalized to the maximum of each spectrum. No image adjustments were applied. "
        f"FCI source: {fci_source}."
    )
    path.write_text(caption + "\n")


def save_figure(fig, output_prefix):
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{output_prefix}.svg", bbox_inches="tight")
    fig.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    fig.savefig(f"{output_prefix}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{output_prefix}.tiff", dpi=600, bbox_inches="tight")


def main():
    args = parse_args()
    configure_matplotlib()
    spectra = load_cutoff_spectra(args.cutoff_dir, args.data_name)
    fci_energy, fci_intensity, computed_fci, fci_source = load_or_compute_fci(
        args.data_name,
        args.path_root,
        args.xlim,
        args.broadening_ev,
        args.fci_csv,
    )
    output_prefix = args.output_prefix
    if output_prefix is None:
        output_prefix = args.cutoff_dir / f"{args.data_name}_MKCT_NQS_cutoff_vs_FCI"

    colors = plt.cm.viridis(np.linspace(0.15, 0.88, len(spectra)))
    # Two-column width keeps seven cutoff curves and the FCI reference readable.
    fig, ax_spec = plt.subplots(figsize=(7.1, 4.7), constrained_layout=True)

    for color, record in zip(colors, spectra):
        label = f"N={record['N_cutoff']}"
        ax_spec.plot(
            record["energy"],
            record["intensity"],
            color=color,
            alpha=0.82,
            label=label,
        )

    ax_spec.plot(
        fci_energy,
        fci_intensity,
        color="black",
        linestyle=(0, (4, 2)),
        linewidth=2.0,
        label="FCI",
        zorder=20,
    )
    ax_spec.set_xlim(0.0, args.xlim)
    ax_spec.set_ylim(bottom=0.0)
    ax_spec.set_ylabel("Normalized intensity")
    ax_spec.set_xlabel("Energy (eV)")
    ax_spec.text(
        -0.055,
        1.075,
        "a",
        transform=ax_spec.transAxes,
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    ax_spec.legend(
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        handlelength=1.8,
        columnspacing=0.95,
    )

    save_figure(fig, output_prefix)
    plt.close(fig)
    write_caption(
        output_prefix.with_name(f"{output_prefix.name}_caption.txt"),
        args.data_name,
        fci_source,
    )
    print(f"Saved figure prefix: {output_prefix}")
    print(f"FCI reference computed: {computed_fci}")
    print(f"FCI source: {fci_source}")


if __name__ == "__main__":
    main()
