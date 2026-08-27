from __future__ import annotations

import csv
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
IRL_PATH = (
    ROOT
    / "result/vmc_mkct_nqs_elph_spectra_3000_noC6H6/H2_1_sto3g_2_2_pyscf"
    / "H2_1_sto3g_2_2_pyscf_qphonon_vmc_enc_f8_r4_hbb1da611ba07_initloss_normalized_state_opt_hybrid-irl"
    "_kdim_6_kevery_10_deps_1e-07_dsteps_30_dlr_0.0005_vmc_benchmark_irl_molecule-aware_svd-qubit_"
    "H2_1_sto3g_2_2_pyscf_spectrum.csv"
)
OUT_DIR = ROOT / "result/h2_fci_cutoff4_cutoff8_encoded_prx"
OUT_STEM = OUT_DIR / "H2_1_diagonal_fci_cutoff4_cutoff8_encoded_prx_sticks"
PEAK_INTENSITY_THRESHOLD = 0.1


def read_csv_columns(path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    return {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}


def normalize_peak(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    maximum = float(np.nanmax(values))
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("Cannot normalize spectrum with non-positive maximum.")
    return values / maximum


def local_maxima_mask(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    mask = np.zeros(values.shape, dtype=bool)
    if values.size == 1:
        mask[0] = True
    elif values.size > 1:
        mask[0] = values[0] > values[1]
        mask[-1] = values[-1] > values[-2]
        mask[1:-1] = (values[1:-1] > values[:-2]) & (values[1:-1] > values[2:])
    return mask


def active_points(energy: np.ndarray, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    active = np.asarray(intensity, dtype=float) > PEAK_INTENSITY_THRESHOLD
    return np.asarray(energy, dtype=float)[active], np.asarray(intensity, dtype=float)[active]


def nearest_matches(
    reference_energy: np.ndarray,
    reference_intensity: np.ndarray,
    candidate_energy: np.ndarray,
    candidate_intensity: np.ndarray,
) -> list[dict[str, float]]:
    rows = []
    for energy, intensity in zip(reference_energy, reference_intensity):
        nearest = int(np.argmin(np.abs(candidate_energy - energy)))
        rows.append(
            {
                "fci8_energy_ev": float(energy),
                "fci8_intensity": float(intensity),
                "encoded_energy_ev": float(candidate_energy[nearest]),
                "encoded_intensity": float(candidate_intensity[nearest]),
                "encoded_minus_fci8_ev": float(candidate_energy[nearest] - energy),
            }
        )
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fci8 = read_csv_columns(FCI8_PATH)
    fci4 = read_csv_columns(FCI4_PATH)
    irl = read_csv_columns(IRL_PATH)
    fci8_energy = np.asarray(fci8["energy_ev"], dtype=float)
    fci8_intensity = normalize_peak(fci8["isotropic_normalized"])
    fci4_energy = np.asarray(fci4["energy_ev"], dtype=float)
    fci4_intensity = normalize_peak(fci4["isotropic_normalized"])
    irl_energy = np.asarray(irl["energy_eV"], dtype=float)
    irl_intensity = normalize_peak(irl["intensity"])
    if np.any(np.diff(irl_energy) <= 0.0):
        raise ValueError("IRL energy grid must be strictly increasing.")

    fci8_active_energy, fci8_active_intensity = active_points(fci8_energy, fci8_intensity)
    fci4_active_energy, fci4_active_intensity = active_points(fci4_energy, fci4_intensity)
    encoded_peak_mask = (
        (irl_intensity > PEAK_INTENSITY_THRESHOLD) & local_maxima_mask(irl_intensity)
    )
    encoded_peak_energy = irl_energy[encoded_peak_mask]
    encoded_peak_intensity = irl_intensity[encoded_peak_mask]
    matches = nearest_matches(
        fci8_active_energy,
        fci8_active_intensity,
        encoded_peak_energy,
        encoded_peak_intensity,
    )
    fci8_peak = float(fci8_energy[int(np.argmax(fci8_intensity))])
    fci4_peak = float(fci4_energy[int(np.argmax(fci4_intensity))])
    encoded_peak = float(irl_energy[int(np.argmax(irl_intensity))])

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
            "legend.fontsize": 5.8,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )

    fig, ax = plt.subplots(figsize=(8.5 / 2.54, 5.9 / 2.54), constrained_layout=True)
    markerline, stems8, baseline = ax.stem(
        fci8_energy,
        fci8_intensity,
        linefmt="-",
        markerfmt=" ",
        basefmt=" ",
        label="FCI sticks, 8 levels",
    )
    plt.setp(stems8, color="0.42", linewidth=0.8, alpha=0.62, zorder=2)
    plt.setp(baseline, visible=False)
    del markerline
    markerline, stems4, baseline = ax.stem(
        fci4_energy,
        fci4_intensity,
        linefmt="-",
        markerfmt=" ",
        basefmt=" ",
        label="FCI sticks, 4 levels",
    )
    plt.setp(stems4, color="#A8753B", linewidth=0.8, alpha=0.55, zorder=1)
    plt.setp(baseline, visible=False)
    del markerline
    ax.plot(
        irl_energy,
        irl_intensity,
        color="#2A8C5D",
        lw=1.25,
        alpha=0.96,
        label="Encoded MKCT-NQS-IRL",
        zorder=4,
    )
    ax.scatter(
        encoded_peak_energy,
        encoded_peak_intensity,
        color="#2A8C5D",
        edgecolor="white",
        linewidth=0.35,
        s=15,
        label="Encoded local maxima",
        zorder=5,
    )
    ax.scatter(
        [fci8_peak, fci4_peak, encoded_peak],
        [1.0, 1.0, 1.0],
        color=["0.18", "#8C5A2B", "#2A8C5D"],
        edgecolor="white",
        linewidth=0.35,
        s=14,
        zorder=6,
    )
    ax.text(
        0.02,
        0.97,
        "a",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontweight="bold",
        fontsize=8,
    )
    ax.text(
        0.98,
        0.64,
        "Encoded max - FCI8 max = -0.009 eV\n"
        "FCI4 max - FCI8 max = -3.031 eV",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=6,
    )
    ax.set_xlim(18.0, 31.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Normalized intensity")
    ax.set_title(r"$(\mathrm{H}_2)_1$ encoded peak-position benchmark", fontsize=8, pad=3)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.88), handlelength=2.1)
    ax.tick_params(direction="out", length=2.5, width=0.65, pad=2)

    for suffix, kwargs in {
        ".pdf": {},
        ".svg": {},
        ".png": {"dpi": 600},
        ".tiff": {"dpi": 600},
    }.items():
        fig.savefig(OUT_STEM.with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)

    with OUT_STEM.with_suffix(".fci8_encoded_peak_matches.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matches[0]))
        writer.writeheader()
        writer.writerows(matches)

    summary = {
        "peak_intensity_threshold": PEAK_INTENSITY_THRESHOLD,
        "fci8_active_rows": int(fci8_active_energy.size),
        "fci4_active_rows": int(fci4_active_energy.size),
        "encoded_local_maxima_rows": int(encoded_peak_energy.size),
        "fci8_peak_energy_ev": fci8_peak,
        "fci4_peak_energy_ev": fci4_peak,
        "encoded_peak_energy_ev": encoded_peak,
        "encoded_minus_fci8_peak_ev": float(encoded_peak - fci8_peak),
        "fci4_minus_fci8_peak_ev": float(fci4_peak - fci8_peak),
        "fci8_active_energy_ev": [float(value) for value in fci8_active_energy],
        "encoded_local_maxima_energy_ev": [float(value) for value in encoded_peak_energy],
        "nearest_encoded_to_fci8_active": matches,
        "output_stem": str(OUT_STEM.relative_to(ROOT)),
    }
    OUT_STEM.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
