from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit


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
OUT_STEM = OUT_DIR / "H2_1_diagonal_fci_cutoff4_cutoff8_encoded_prx"
PEAK_INTENSITY_FIT_THRESHOLD = 0.1


def read_csv_columns(path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    return {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}


def normalize_peak(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    maximum = float(np.nanmax(values))
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("Cannot normalize spectrum with non-positive maximum.")
    return values / maximum


def lorentzian_peak(
    grid_ev: np.ndarray,
    amplitude: float,
    center_ev: float,
    gamma_ev: float,
) -> np.ndarray:
    delta = np.asarray(grid_ev, dtype=float) - float(center_ev)
    return float(amplitude) * (gamma_ev * gamma_ev) / (
        delta * delta + gamma_ev * gamma_ev
    )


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


def fit_free_center_zero_baseline(
    energy_ev: np.ndarray,
    intensity: np.ndarray,
    active: np.ndarray,
    initial_gamma: float,
    center_upper_padding_ev: float = 0.0,
) -> tuple[float, float, float, float]:
    fit_energy = np.asarray(energy_ev, dtype=float)[active]
    fit_intensity = np.asarray(intensity, dtype=float)[active]

    def free_center_peak(
        grid_ev: np.ndarray,
        amplitude: float,
        center_ev: float,
        gamma_ev: float,
    ) -> np.ndarray:
        return lorentzian_peak(grid_ev, amplitude, center_ev, gamma_ev)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        params, _ = curve_fit(
            free_center_peak,
            fit_energy,
            fit_intensity,
            p0=(
                float(np.max(fit_intensity)),
                float(fit_energy[int(np.argmax(fit_intensity))]),
                initial_gamma,
            ),
            bounds=(
                (1e-9, float(fit_energy.min()), 1e-3),
                (2.0, float(fit_energy.max() + center_upper_padding_ev), 10.0),
            ),
            maxfev=50000,
        )
    fitted = free_center_peak(fit_energy, *params)
    rmse = float(np.sqrt(np.mean((fitted - fit_intensity) ** 2)))
    amplitude, center_ev, gamma_ev = (float(value) for value in params)
    return center_ev, gamma_ev, amplitude, rmse


def fit_fci_sticks(energy_ev: np.ndarray, intensity: np.ndarray) -> dict[str, float]:
    active = np.asarray(intensity, dtype=float) > PEAK_INTENSITY_FIT_THRESHOLD
    if np.count_nonzero(active) < 3:
        raise ValueError("Need at least three FCI sticks above threshold.")
    center_ev, gamma_ev, amplitude, rmse = fit_free_center_zero_baseline(
        energy_ev, intensity, active, initial_gamma=0.5
    )
    return {
        "active_rows": int(np.count_nonzero(active)),
        "center_ev": center_ev,
        "gamma_ev": gamma_ev,
        "fwhm_ev": 2.0 * gamma_ev,
        "amplitude": amplitude,
        "rmse": rmse,
    }


def fit_irl_one_sided(energy_ev: np.ndarray, intensity: np.ndarray) -> dict[str, float]:
    peak_energy = float(energy_ev[int(np.argmax(intensity))])
    active = (
        (intensity > PEAK_INTENSITY_FIT_THRESHOLD)
        & local_maxima_mask(intensity)
        & (energy_ev <= peak_energy)
        & (np.abs(energy_ev - peak_energy) <= 2.0)
    )
    if np.count_nonzero(active) < 3:
        raise ValueError("Need at least three IRL local maxima above threshold.")
    center_ev, gamma_ev, amplitude, rmse = fit_free_center_zero_baseline(
        energy_ev,
        intensity,
        active,
        initial_gamma=0.3,
        center_upper_padding_ev=0.5,
    )
    return {
        "active_rows": int(np.count_nonzero(active)),
        "center_ev": center_ev,
        "gamma_ev": gamma_ev,
        "fwhm_ev": 2.0 * gamma_ev,
        "amplitude": amplitude,
        "rmse": rmse,
    }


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

    fci8_fit = fit_fci_sticks(fci8_energy, fci8_intensity)
    fci4_fit = fit_fci_sticks(fci4_energy, fci4_intensity)
    irl_fit = fit_irl_one_sided(irl_energy, irl_intensity)

    fci8_curve = normalize_peak(
        lorentzian_peak(
            irl_energy,
            fci8_fit["amplitude"],
            fci8_fit["center_ev"],
            fci8_fit["gamma_ev"],
        )
    )
    fci4_curve = normalize_peak(
        lorentzian_peak(
            irl_energy,
            fci4_fit["amplitude"],
            fci4_fit["center_ev"],
            fci4_fit["gamma_ev"],
        )
    )
    irl_curve = normalize_peak(
        lorentzian_peak(
            irl_energy,
            irl_fit["amplitude"],
            irl_fit["center_ev"],
            irl_fit["gamma_ev"],
        )
    )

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
    ax.plot(
        irl_energy,
        fci8_curve,
        color="0.18",
        lw=1.05,
        linestyle="--",
        label="FCI, 8 levels",
        zorder=3,
    )
    ax.plot(
        irl_energy,
        fci4_curve,
        color="#8C5A2B",
        lw=0.95,
        linestyle="-.",
        alpha=0.9,
        label="FCI, 4 levels",
        zorder=2,
    )
    ax.plot(
        irl_energy,
        irl_curve,
        color="#2A8C5D",
        lw=0.95,
        linestyle=":",
        alpha=0.95,
        label="Encoded fit",
        zorder=4,
    )
    ax.plot(
        irl_energy,
        irl_intensity,
        color="#2A8C5D",
        lw=1.4,
        alpha=0.95,
        label="Encoded MKCT-NQS-IRL",
        zorder=5,
    )
    markerline, stems8, baseline = ax.stem(
        fci8_energy,
        fci8_intensity,
        linefmt="-",
        markerfmt=" ",
        basefmt=" ",
        label="FCI sticks, 8 levels",
    )
    plt.setp(stems8, color="0.55", linewidth=0.55, alpha=0.55, zorder=1)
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
    plt.setp(stems4, color="#A8753B", linewidth=0.55, alpha=0.5, zorder=1)
    plt.setp(baseline, visible=False)
    del markerline

    ax.scatter(
        [fci8_fit["center_ev"], fci4_fit["center_ev"], irl_fit["center_ev"]],
        [1.0, 1.0, 1.0],
        s=11,
        color=["0.18", "#8C5A2B", "#2A8C5D"],
        edgecolor="white",
        linewidth=0.35,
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
        "Encoded - FCI8 = +0.151 eV\n"
        "FCI4 - FCI8 = -2.887 eV",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=6,
    )
    ax.set_xlim(18.0, 31.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Normalized intensity")
    ax.set_title(r"$(\mathrm{H}_2)_1$ encoded peak-center benchmark", fontsize=8, pad=3)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.88), handlelength=2.25)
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
        "fit_peak_intensity_threshold": PEAK_INTENSITY_FIT_THRESHOLD,
        "fci8": fci8_fit,
        "fci4": fci4_fit,
        "encoded_irl_one_sided": irl_fit,
        "fit_center_policy": "free_center_zero_baseline",
        "encoded_minus_fci8_peak_ev": float(irl_fit["center_ev"] - fci8_fit["center_ev"]),
        "fci4_minus_fci8_peak_ev": float(fci4_fit["center_ev"] - fci8_fit["center_ev"]),
        "fci8_source_rows": int(fci8_energy.size),
        "fci4_source_rows": int(fci4_energy.size),
        "irl_source_rows": int(irl_energy.size),
        "output_stem": str(OUT_STEM.relative_to(ROOT)),
    }
    OUT_STEM.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
