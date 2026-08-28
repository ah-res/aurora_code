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
OUT_STEM = OUT_DIR / "H2_1_diagonal_fci_cutoff4_cutoff8_encoded_nonencoded_phcut7_prx_sticks"
PEAK_INTENSITY_THRESHOLD = 0.1
PRX_SINGLE_COLUMN_IN = 3.35
FIGURE_HEIGHT_IN = 2.46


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


def curve_peaks(
    energy: np.ndarray, intensity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mask = (intensity > PEAK_INTENSITY_THRESHOLD) & local_maxima_mask(intensity)
    return energy[mask], intensity[mask]


def nearest_matches(
    reference_energy: np.ndarray,
    reference_intensity: np.ndarray,
    candidate_energy: np.ndarray,
    candidate_intensity: np.ndarray,
    candidate_label: str,
) -> list[dict[str, float | str]]:
    rows = []
    for energy, intensity in zip(reference_energy, reference_intensity):
        nearest = int(np.argmin(np.abs(candidate_energy - energy)))
        rows.append(
            {
                "candidate": candidate_label,
                "fci8_energy_ev": float(energy),
                "fci8_intensity": float(intensity),
                "candidate_energy_ev": float(candidate_energy[nearest]),
                "candidate_intensity": float(candidate_intensity[nearest]),
                "candidate_minus_fci8_ev": float(candidate_energy[nearest] - energy),
            }
        )
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fci8 = read_csv_columns(FCI8_PATH)
    fci4 = read_csv_columns(FCI4_PATH)
    encoded = read_csv_columns(ENCODED_PATH)
    nonencoded_1e3 = read_csv_columns(NONENCODED_TOL1E3_PATH)
    nonencoded_1e6 = read_csv_columns(NONENCODED_TOL1E6_PATH)

    fci8_energy = np.asarray(fci8["energy_ev"], dtype=float)
    fci8_intensity = normalize_peak(fci8["isotropic_normalized"])
    fci4_energy = np.asarray(fci4["energy_ev"], dtype=float)
    fci4_intensity = normalize_peak(fci4["isotropic_normalized"])

    curves = {
        "encoded": {
            "energy": np.asarray(encoded["energy_eV"], dtype=float),
            "intensity": normalize_peak(encoded["intensity"]),
            "label": "Encoded",
            "color": "#2A8C5D",
            "lw": 1.05,
            "alpha": 0.90,
            "zorder": 5,
        },
        "nonencoded_1e3": {
            "energy": np.asarray(nonencoded_1e3["energy_eV"], dtype=float),
            "intensity": normalize_peak(nonencoded_1e3["intensity"]),
            "label": "Non-encoded, ε = 10⁻³",
            "color": "#3F6FB5",
            "lw": 1.0,
            "alpha": 0.92,
            "zorder": 6,
        },
        "nonencoded_1e6": {
            "energy": np.asarray(nonencoded_1e6["energy_eV"], dtype=float),
            "intensity": normalize_peak(nonencoded_1e6["intensity"]),
            "label": "Non-encoded, ε = 10⁻⁶",
            "color": "#7B5EA7",
            "lw": 0.95,
            "alpha": 0.88,
            "zorder": 4,
        },
    }
    for name, curve in curves.items():
        if np.any(np.diff(curve["energy"]) <= 0.0):
            raise ValueError(f"{name} energy grid must be strictly increasing.")

    fci8_active_energy, fci8_active_intensity = active_points(fci8_energy, fci8_intensity)
    fci4_active_energy, fci4_active_intensity = active_points(fci4_energy, fci4_intensity)
    matches = []
    for name, curve in curves.items():
        peak_energy, peak_intensity = curve_peaks(curve["energy"], curve["intensity"])
        curve["peak_energy"] = peak_energy
        curve["peak_intensity"] = peak_intensity
        matches.extend(
            nearest_matches(
                fci8_active_energy,
                fci8_active_intensity,
                peak_energy,
                peak_intensity,
                name,
            )
        )

    fci8_peak = float(fci8_energy[int(np.argmax(fci8_intensity))])
    fci4_peak = float(fci4_energy[int(np.argmax(fci4_intensity))])
    peak_summary = {
        "FCI8": fci8_peak,
        "FCI4": fci4_peak,
    }
    for name, curve in curves.items():
        peak_summary[name] = float(curve["energy"][int(np.argmax(curve["intensity"]))])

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
            "legend.fontsize": 5.6,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )
    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif", "serif"]

    fig, ax = plt.subplots(
        figsize=(PRX_SINGLE_COLUMN_IN, FIGURE_HEIGHT_IN), constrained_layout=True
    )
    markerline, stems8, baseline = ax.stem(
        fci8_energy,
        fci8_intensity,
        linefmt="-",
        markerfmt=" ",
        basefmt=" ",
        label="FCI sticks, 8 levels",
    )
    plt.setp(stems8, color="0.40", linewidth=0.75, alpha=0.58, zorder=2)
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
    plt.setp(stems4, color="#A8753B", linewidth=0.75, alpha=0.48, zorder=1)
    plt.setp(baseline, visible=False)
    del markerline

    for curve in curves.values():
        ax.plot(
            curve["energy"],
            curve["intensity"],
            color=curve["color"],
            lw=curve["lw"],
            alpha=curve["alpha"],
            label=curve["label"],
            zorder=curve["zorder"],
        )
        ax.scatter(
            curve["peak_energy"],
            curve["peak_intensity"],
            color=curve["color"],
            edgecolor="white",
            linewidth=0.28,
            s=10,
            zorder=curve["zorder"] + 1,
        )

    ax.scatter(
        [fci8_peak, fci4_peak],
        [1.0, 1.0],
        color=["0.18", "#8C5A2B"],
        edgecolor="white",
        linewidth=0.35,
        s=13,
        zorder=8,
    )
    text = (
        "ΔEmax vs FCI8:\n"
        f"Encoded {peak_summary['encoded'] - fci8_peak:+.3f} eV\n"
        f"Non-enc. 1e-3 {peak_summary['nonencoded_1e3'] - fci8_peak:+.3f} eV\n"
        f"Non-enc. 1e-6 {peak_summary['nonencoded_1e6'] - fci8_peak:+.3f} eV"
    )
    ax.text(
        0.98,
        0.96,
        text,
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=5.6,
        linespacing=1.2,
    )
    ax.set_xlim(18.0, 31.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Normalized intensity")
    ax.set_title("(H₂)₁ ELPH MKCT-NQS-IRL spectra", fontsize=8, pad=3)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.98), handlelength=1.9)
    ax.tick_params(direction="out", length=2.5, width=0.65, pad=2)

    fig.savefig(OUT_STEM.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUT_STEM.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(OUT_STEM.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)

    match_path = OUT_STEM.with_suffix(".fci8_curve_peak_matches.csv")
    with match_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matches[0]))
        writer.writeheader()
        writer.writerows(matches)

    summary = {
        "core_conclusion": (
            "The H2 non-encoded cutoff-7 IRL spectra can be compared directly "
            "against FCI cutoff sticks and the encoded IRL curve on the same "
            "normalized scale."
        ),
        "peak_intensity_threshold": PEAK_INTENSITY_THRESHOLD,
        "fci8_active_rows": int(fci8_active_energy.size),
        "fci4_active_rows": int(fci4_active_energy.size),
        "fci4_minus_fci8_peak_ev": float(fci4_peak - fci8_peak),
        "peak_energy_ev": peak_summary,
        "peak_offset_vs_fci8_ev": {
            key: float(value - fci8_peak)
            for key, value in peak_summary.items()
            if key != "FCI8"
        },
        "inputs": {
            "fci8": str(FCI8_PATH.relative_to(ROOT)),
            "fci4": str(FCI4_PATH.relative_to(ROOT)),
            "encoded": str(ENCODED_PATH.relative_to(ROOT)),
            "nonencoded_1e3": str(NONENCODED_TOL1E3_PATH.relative_to(ROOT)),
            "nonencoded_1e6": str(NONENCODED_TOL1E6_PATH.relative_to(ROOT)),
        },
        "nearest_matches_csv": str(match_path.relative_to(ROOT)),
        "output_stem": str(OUT_STEM.relative_to(ROOT)),
    }
    OUT_STEM.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
