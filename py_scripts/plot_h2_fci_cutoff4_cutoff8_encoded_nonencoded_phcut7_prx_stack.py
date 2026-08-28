from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FCI8_PATH = (
    ROOT
    / "result/h2_diagonal_elph_fci_spectra/H2_1_sto3g_2_2_pyscf"
    / "diagonal_elph_fci/stick_spectrum_diagonal_elph_fci.csv"
)
FCI4_PATH = (
    ROOT
    / "result/h2_diagonal_elph_fci_spectra_cutoff4/H2_1_sto3g_2_2_pyscf"
    / "diagonal_elph_fci_cutoff4/stick_spectrum_diagonal_elph_fci_cutoff4.csv"
)
ENCODED_PATH = (
    ROOT
    / "result/vmc_mkct_nqs_elph_spectra_3000_noC6H6/H2_1_sto3g_2_2_pyscf"
    / "H2_1_sto3g_2_2_pyscf_qphonon_vmc_enc_f8_r4_hbb1da611ba07_initloss_normalized_state_opt_hybrid-irl"
    "_kdim_6_kevery_10_deps_1e-07_dsteps_30_dlr_0.0005_vmc_benchmark_irl_molecule-aware_svd-qubit_"
    "H2_1_sto3g_2_2_pyscf_spectrum.csv"
)
NONENCODED_TOL1E3_PATH = (
    ROOT
    / "result/nonencoded_irl_mkct_nqs_elph_3000_fci_consistent/H2_1_sto3g_2_2_pyscf"
    / "H2_1_sto3g_2_2_pyscf_qphonon_vmc_initloss_normalized_state_opt_hybrid-irl"
    "_kdim_6_kevery_10_deps_1e-07_dsteps_30_dlr_0.0005_nonencoded_no_warmstart_phcut7_tol_1e_3_irl_molecule-aware_qubit_"
    "H2_1_sto3g_2_2_pyscf_spectrum.csv"
)
NONENCODED_TOL1E6_PATH = (
    ROOT
    / "result/nonencoded_irl_mkct_nqs_elph_3000_fci_consistent/H2_1_sto3g_2_2_pyscf"
    / "H2_1_sto3g_2_2_pyscf_qphonon_vmc_initloss_normalized_state_opt_hybrid-irl"
    "_kdim_6_kevery_10_deps_1e-07_dsteps_30_dlr_0.0005_nonencoded_no_warmstart_phcut7_tol_1e_6_irl_molecule-aware_qubit_"
    "H2_1_sto3g_2_2_pyscf_spectrum.csv"
)
OUT_DIR = ROOT / "result/h2_fci_cutoff4_cutoff8_encoded_nonencoded_phcut7_prx"
OUT_STEM = OUT_DIR / "H2_1_diagonal_fci_cutoff4_cutoff8_encoded_nonencoded_phcut7_prx_stack"
PRX_SINGLE_COLUMN_IN = 3.35
FIGURE_HEIGHT_IN = 5.05


def read_csv_columns(path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    if data.dtype.names is None:
        raise ValueError(f"CSV has no header: {path}")
    return {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}


def normalize_peak(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    maximum = float(np.nanmax(values))
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("Cannot normalize spectrum with non-positive maximum.")
    return values / maximum


def assert_strictly_increasing(name: str, energy: np.ndarray) -> None:
    if np.any(np.diff(energy) <= 0.0):
        raise ValueError(f"{name} energy grid must be strictly increasing.")


def peak_position(energy: np.ndarray, intensity: np.ndarray) -> float:
    return float(energy[int(np.nanargmax(intensity))])


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.72,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )


def draw_sticks(
    ax: plt.Axes,
    energy: np.ndarray,
    intensity: np.ndarray,
    color: str,
    label: str,
    alpha: float,
    zorder: int,
) -> None:
    markerline, stems, baseline = ax.stem(
        energy,
        intensity,
        linefmt="-",
        markerfmt=" ",
        basefmt=" ",
        label=label,
    )
    plt.setp(stems, color=color, linewidth=0.78, alpha=alpha, zorder=zorder)
    plt.setp(baseline, visible=False)
    del markerline


def label_panel(ax: plt.Axes, letter: str, text: str, delta_ev: float | None = None) -> None:
    ax.text(
        0.02,
        0.88,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        fontweight="bold",
    )
    if delta_ev is None:
        label = text
    else:
        label = f"{text}\nΔEmax = {delta_ev:+.3f} eV"
    ax.text(
        0.98,
        0.88,
        label,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.7,
        linespacing=1.2,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    fci8 = read_csv_columns(FCI8_PATH)
    fci4 = read_csv_columns(FCI4_PATH)
    encoded = read_csv_columns(ENCODED_PATH)
    nonencoded_1e3 = read_csv_columns(NONENCODED_TOL1E3_PATH)
    nonencoded_1e6 = read_csv_columns(NONENCODED_TOL1E6_PATH)

    spectra = {
        "FCI8": {
            "energy": np.asarray(fci8["energy_ev"], dtype=float),
            "intensity": normalize_peak(fci8["isotropic_normalized"]),
            "label": "FCI sticks, 8 levels",
            "color": "0.34",
        },
        "FCI4": {
            "energy": np.asarray(fci4["energy_ev"], dtype=float),
            "intensity": normalize_peak(fci4["isotropic_normalized"]),
            "label": "FCI sticks, 4 levels",
            "color": "#A8753B",
        },
        "encoded": {
            "energy": np.asarray(encoded["energy_eV"], dtype=float),
            "intensity": normalize_peak(encoded["intensity"]),
            "label": "Encoded MKCT-NQS-IRL",
            "color": "#2A8C5D",
        },
        "nonencoded_1e3": {
            "energy": np.asarray(nonencoded_1e3["energy_eV"], dtype=float),
            "intensity": normalize_peak(nonencoded_1e3["intensity"]),
            "label": "Non-encoded MKCT-NQS-IRL, ε = 10⁻³",
            "color": "#3F6FB5",
        },
        "nonencoded_1e6": {
            "energy": np.asarray(nonencoded_1e6["energy_eV"], dtype=float),
            "intensity": normalize_peak(nonencoded_1e6["intensity"]),
            "label": "Non-encoded MKCT-NQS-IRL, ε = 10⁻⁶",
            "color": "#7B5EA7",
        },
    }
    for name, spectrum in spectra.items():
        assert_strictly_increasing(name, spectrum["energy"])

    peak_energy_ev = {
        name: peak_position(spectrum["energy"], spectrum["intensity"])
        for name, spectrum in spectra.items()
    }
    fci8_peak = peak_energy_ev["FCI8"]
    peak_offset_vs_fci8_ev = {
        name: float(energy - fci8_peak)
        for name, energy in peak_energy_ev.items()
        if name != "FCI8"
    }

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(PRX_SINGLE_COLUMN_IN, FIGURE_HEIGHT_IN),
        sharex=True,
        gridspec_kw={"hspace": 0.13},
        constrained_layout=False,
    )

    draw_sticks(
        axes[0],
        spectra["FCI8"]["energy"],
        spectra["FCI8"]["intensity"],
        spectra["FCI8"]["color"],
        spectra["FCI8"]["label"],
        alpha=0.62,
        zorder=2,
    )
    axes[0].scatter(
        [peak_energy_ev["FCI8"]],
        [1.0],
        s=10,
        color=spectra["FCI8"]["color"],
        edgecolor="white",
        linewidth=0.25,
        zorder=5,
    )
    label_panel(axes[0], "a", "FCI, 8 phonon levels")

    axes[1].axvline(
        fci8_peak, color="0.35", lw=0.5, ls=(0, (2.2, 1.8)), alpha=0.55, zorder=1
    )
    draw_sticks(
        axes[1],
        spectra["FCI4"]["energy"],
        spectra["FCI4"]["intensity"],
        spectra["FCI4"]["color"],
        spectra["FCI4"]["label"],
        alpha=0.50,
        zorder=2,
    )
    axes[1].scatter(
        [peak_energy_ev["FCI4"]],
        [1.0],
        s=10,
        color=spectra["FCI4"]["color"],
        edgecolor="white",
        linewidth=0.25,
        zorder=5,
    )
    label_panel(
        axes[1],
        "b",
        "FCI, 4 phonon levels",
        peak_offset_vs_fci8_ev["FCI4"],
    )

    panel_specs = [
        ("c", "encoded", "Encoded f8→r4"),
        ("d", "nonencoded_1e3", "Non-enc. ε = 10⁻³"),
        ("e", "nonencoded_1e6", "Non-enc. ε = 10⁻⁶"),
    ]
    for ax, (letter, name, panel_label) in zip(axes[2:], panel_specs):
        spectrum = spectra[name]
        # A faint FCI8 peak guide allows peak-center comparison without another overlaid spectrum.
        ax.axvline(fci8_peak, color="0.35", lw=0.5, ls=(0, (2.2, 1.8)), alpha=0.55, zorder=1)
        ax.plot(
            spectrum["energy"],
            spectrum["intensity"],
            color=spectrum["color"],
            lw=0.95,
            alpha=0.92,
            zorder=3,
        )
        ax.scatter(
            [peak_energy_ev[name]],
            [1.0],
            s=10,
            color=spectrum["color"],
            edgecolor="white",
            linewidth=0.25,
            zorder=4,
        )
        label_panel(ax, letter, panel_label, peak_offset_vs_fci8_ev[name])

    for ax in axes:
        ax.set_ylim(-0.03, 1.08)
        ax.set_xlim(18.0, 31.5)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.tick_params(direction="out", length=2.4, width=0.62, pad=2)
        ax.margins(x=0)

    fig.suptitle("(H₂)₁ ELPH spectra: separated peak-position comparison", fontsize=8.0, y=0.992)
    fig.supxlabel("Energy (eV)", fontsize=7, y=0.022)
    fig.supylabel("Normalized intensity", fontsize=7, x=0.025)
    fig.subplots_adjust(left=0.16, right=0.985, top=0.94, bottom=0.105)

    for suffix in (".pdf", ".svg", ".png", ".tiff"):
        kwargs = {"bbox_inches": "tight"}
        if suffix in {".png", ".tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(OUT_STEM.with_suffix(suffix), **kwargs)
    plt.close(fig)

    summary = {
        "core_conclusion": (
            "Separated stack subplots show that the encoded IRL curve tracks the "
            "8-level FCI major peak center, while 4-level FCI and the two "
            "non-encoded runs are displayed without overplotting ambiguity."
        ),
        "peak_energy_ev": peak_energy_ev,
        "peak_offset_vs_fci8_ev": peak_offset_vs_fci8_ev,
        "inputs": {
            "fci8": str(FCI8_PATH.relative_to(ROOT)),
            "fci4": str(FCI4_PATH.relative_to(ROOT)),
            "encoded": str(ENCODED_PATH.relative_to(ROOT)),
            "nonencoded_1e3": str(NONENCODED_TOL1E3_PATH.relative_to(ROOT)),
            "nonencoded_1e6": str(NONENCODED_TOL1E6_PATH.relative_to(ROOT)),
        },
        "output_stem": str(OUT_STEM.relative_to(ROOT)),
    }
    OUT_STEM.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
