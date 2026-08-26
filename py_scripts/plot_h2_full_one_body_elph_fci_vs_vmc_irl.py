from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FCI_PATH = (
    ROOT
    / "result/h2_full_one_body_elph_fci_spectra/H2_1_sto3g_2_2_pyscf"
    / "full_one_body_elph_fci/stick_spectrum_full_one_body_elph_fci.csv"
)
VMC_PATH = (
    ROOT
    / "result/vmc_mkct_nqs_elph_spectra_3000_noC6H6/H2_1_sto3g_2_2_pyscf"
    / "H2_1_sto3g_2_2_pyscf_qphonon_vmc_enc_f8_r4_hbb1da611ba07_initloss_normalized_state_opt_hybrid-irl"
    "_kdim_6_kevery_10_deps_1e-07_dsteps_30_dlr_0.0005_vmc_benchmark_irl_molecule-aware_svd-qubit_"
    "H2_1_sto3g_2_2_pyscf_spectrum.csv"
)
OUT_DIR = ROOT / "result/h2_full_one_body_elph_fci_vs_vmc_irl"
OUT_STEM = OUT_DIR / "H2_1_sto3g_2_2_pyscf_fci_vs_vmc_irl"


def read_csv_columns(path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    return {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}


def normalized(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    vmax = float(np.nanmax(values))
    if not np.isfinite(vmax) or vmax <= 0.0:
        raise ValueError("Cannot normalize a non-positive or non-finite spectrum.")
    return values / vmax


def gaussian_broaden_sticks(
    grid_ev: np.ndarray,
    stick_energy_ev: np.ndarray,
    stick_intensity: np.ndarray,
    sigma_ev: float,
) -> np.ndarray:
    # This broadening is a plotting/metric aid only; the raw FCI sticks are preserved.
    diff = grid_ev[:, None] - stick_energy_ev[None, :]
    broadened = np.exp(-0.5 * (diff / sigma_ev) ** 2) @ stick_intensity
    return normalized(broadened)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fci = read_csv_columns(FCI_PATH)
    vmc = read_csv_columns(VMC_PATH)

    fci_energy = fci["energy_ev"]
    fci_intensity = normalized(fci["isotropic_normalized"])
    vmc_energy = vmc["energy_eV"]
    vmc_intensity = normalized(vmc["intensity"])

    if np.any(np.diff(vmc_energy) <= 0.0):
        raise ValueError("VMC/IRL energy grid must be strictly increasing.")

    sigma_ev = 0.15
    fci_broadened = gaussian_broaden_sticks(
        vmc_energy, fci_energy, fci_intensity, sigma_ev=sigma_ev
    )

    fci_peak_idx = int(np.argmax(fci_intensity))
    vmc_peak_idx = int(np.argmax(vmc_intensity))
    delta_peak_ev = float(vmc_energy[vmc_peak_idx] - fci_energy[fci_peak_idx])
    rmse = float(np.sqrt(np.mean((vmc_intensity - fci_broadened) ** 2)))

    width_in = 8.89 / 2.54
    height_in = 6.2 / 2.54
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
            "legend.fontsize": 6,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )

    fig, ax = plt.subplots(figsize=(width_in, height_in), constrained_layout=True)

    ax.plot(
        vmc_energy,
        fci_broadened,
        color="0.70",
        lw=1.0,
        alpha=0.9,
        label=f"FCI sticks, Gaussian guide (sigma={sigma_ev:.2f} eV)",
        zorder=1,
    )
    markerline, stemlines, baseline = ax.stem(
        fci_energy,
        fci_intensity,
        linefmt="-",
        markerfmt=" ",
        basefmt=" ",
        label="FCI sticks",
    )
    plt.setp(stemlines, color="0.18", linewidth=0.8, alpha=0.72, zorder=2)
    plt.setp(baseline, visible=False)
    ax.plot(
        vmc_energy,
        vmc_intensity,
        color="#2A8C5D",
        lw=1.35,
        alpha=0.92,
        label="MKCT-NQS-IRL",
        zorder=3,
    )

    ax.scatter(
        [fci_energy[fci_peak_idx], vmc_energy[vmc_peak_idx]],
        [fci_intensity[fci_peak_idx], vmc_intensity[vmc_peak_idx]],
        s=12,
        color=["0.18", "#2A8C5D"],
        edgecolor="white",
        linewidth=0.35,
        zorder=4,
    )

    ax.text(
        0.02,
        0.97,
        "a",
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=8,
        va="top",
        ha="left",
    )
    ax.text(0.98, 0.94, f"Peak offset: {delta_peak_ev:+.2f} eV",
            transform=ax.transAxes, va="top", ha="right", fontsize=6)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Normalized intensity")
    ax.set_title(r"$(\mathrm{H}_2)_1$ full one-body el-ph spectrum", fontsize=8, pad=3)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.02, 0.04),
        borderaxespad=0.0,
        handlelength=2.4,
    )
    ax.tick_params(direction="out", length=2.5, width=0.65, pad=2)

    for suffix, kwargs in {
        ".pdf": {},
        ".svg": {},
        ".png": {"dpi": 600},
        ".tiff": {"dpi": 600},
    }.items():
        fig.savefig(OUT_STEM.with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)

    summary = {
        "fci_source_rows": int(fci_energy.size),
        "vmc_source_rows": int(vmc_energy.size),
        "fci_peak_energy_ev": float(fci_energy[fci_peak_idx]),
        "vmc_peak_energy_ev": float(vmc_energy[vmc_peak_idx]),
        "delta_peak_ev_vmc_minus_fci": delta_peak_ev,
        "gaussian_visual_broadening_sigma_ev": sigma_ev,
        "rmse_vmc_vs_gaussian_broadened_fci_on_vmc_grid": rmse,
        "output_stem": str(OUT_STEM.relative_to(ROOT)),
    }
    OUT_STEM.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
