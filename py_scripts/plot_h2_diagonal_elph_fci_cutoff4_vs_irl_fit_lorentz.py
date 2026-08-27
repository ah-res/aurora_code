from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit


ROOT = Path(__file__).resolve().parents[1]
FCI_PATH = (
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
OUT_DIR = ROOT / "result/h2_diagonal_elph_fci_cutoff4_vs_irl_lorentz_fit"
OUT_STEM = (
    OUT_DIR
    / "H2_1_sto3g_2_2_pyscf_diagonal_fci_cutoff4_single_peak_lorentz_vs_irl"
)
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
    baseline: float,
    amplitude: float,
    center_ev: float,
    gamma_ev: float,
) -> np.ndarray:
    # gamma_ev is the half-width at half-maximum of the fitted Lorentzian peak.
    delta = np.asarray(grid_ev, dtype=float) - float(center_ev)
    return float(baseline) + float(amplitude) * (
        gamma_ev * gamma_ev
    ) / (delta * delta + gamma_ev * gamma_ev)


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


def fit_single_lorentz_to_sticks(
    stick_energy_ev: np.ndarray,
    stick_intensity: np.ndarray,
) -> tuple[float, float, float, np.ndarray, float, float]:
    active = np.asarray(stick_intensity, dtype=float) > PEAK_INTENSITY_FIT_THRESHOLD
    if np.count_nonzero(active) < 3:
        raise ValueError("Need at least three active FCI sticks for one-peak fitting.")
    fit_energy = np.asarray(stick_energy_ev, dtype=float)[active]
    fit_intensity = np.asarray(stick_intensity, dtype=float)[active]
    peak_energy = float(stick_energy_ev[int(np.argmax(stick_intensity))])

    def fixed_center_zero_baseline_peak(
        grid_ev: np.ndarray,
        amplitude: float,
        gamma_ev: float,
    ) -> np.ndarray:
        return lorentzian_peak(grid_ev, 0.0, amplitude, peak_energy, gamma_ev)

    params, _ = curve_fit(
        fixed_center_zero_baseline_peak,
        fit_energy,
        fit_intensity,
        p0=(float(np.max(fit_intensity)), 0.5),
        bounds=((1e-9, 1e-3), (2.0, 10.0)),
        maxfev=20000,
    )
    fitted = fixed_center_zero_baseline_peak(fit_energy, *params)
    rmse = float(np.sqrt(np.mean((fitted - fit_intensity) ** 2)))
    amplitude, gamma_ev = (float(value) for value in params)
    baseline = 0.0
    return peak_energy, gamma_ev, rmse, active, baseline, amplitude


def fit_zero_baseline_free_center(
    energy_ev: np.ndarray,
    intensity: np.ndarray,
    active: np.ndarray,
    center_upper_padding_ev: float = 0.0,
) -> tuple[float, float, float, float]:
    fit_energy = np.asarray(energy_ev, dtype=float)[active]
    fit_intensity = np.asarray(intensity, dtype=float)[active]

    def zero_baseline_peak(
        grid_ev: np.ndarray,
        amplitude: float,
        center_ev: float,
        gamma_ev: float,
    ) -> np.ndarray:
        return lorentzian_peak(grid_ev, 0.0, amplitude, center_ev, gamma_ev)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        params, _ = curve_fit(
            zero_baseline_peak,
            fit_energy,
            fit_intensity,
            p0=(
                float(np.max(fit_intensity)),
                float(fit_energy[int(np.argmax(fit_intensity))]),
                0.5,
            ),
            bounds=(
                (1e-9, float(fit_energy.min()), 1e-3),
                (2.0, float(fit_energy.max() + center_upper_padding_ev), 10.0),
            ),
            maxfev=50000,
        )
    fitted = zero_baseline_peak(fit_energy, *params)
    rmse = float(np.sqrt(np.mean((fitted - fit_intensity) ** 2)))
    amplitude, center_ev, gamma_ev = (float(value) for value in params)
    return center_ev, gamma_ev, rmse, amplitude


def fit_single_lorentz_to_curve_peak(
    energy_ev: np.ndarray,
    intensity: np.ndarray,
) -> tuple[float, float, float, np.ndarray, float, float]:
    peak_idx = int(np.argmax(intensity))
    peak_energy = float(energy_ev[peak_idx])
    peak_points = local_maxima_mask(intensity)
    # The saved IRL spectrum is sparse; fit only local subpeak maxima, not flanks.
    active = (
        (np.asarray(intensity, dtype=float) > PEAK_INTENSITY_FIT_THRESHOLD)
        & peak_points
        & (np.asarray(energy_ev, dtype=float) <= peak_energy)
        & (np.abs(np.asarray(energy_ev, dtype=float) - peak_energy) <= 2.0)
    )
    if np.count_nonzero(active) < 3:
        raise ValueError("Need at least three local IRL subpeak maxima for one-sided fitting.")
    fit_energy = np.asarray(energy_ev, dtype=float)[active]
    fit_intensity = np.asarray(intensity, dtype=float)[active]

    def fixed_center_zero_baseline_peak(
        grid_ev: np.ndarray,
        amplitude: float,
        gamma_ev: float,
    ) -> np.ndarray:
        return lorentzian_peak(grid_ev, 0.0, amplitude, peak_energy, gamma_ev)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        params, _ = curve_fit(
            fixed_center_zero_baseline_peak,
            fit_energy,
            fit_intensity,
            p0=(float(np.max(fit_intensity)), 0.3),
            bounds=((1e-9, 1e-3), (2.0, 5.0)),
            maxfev=50000,
        )
    fitted = fixed_center_zero_baseline_peak(fit_energy, *params)
    rmse = float(np.sqrt(np.mean((fitted - fit_intensity) ** 2)))
    amplitude, gamma_ev = (float(value) for value in params)
    baseline = 0.0
    return peak_energy, gamma_ev, rmse, active, baseline, amplitude


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fci = read_csv_columns(FCI_PATH)
    irl = read_csv_columns(IRL_PATH)
    fci_energy = np.asarray(fci["energy_ev"], dtype=float)
    fci_intensity = normalize_peak(fci["isotropic_normalized"])
    irl_energy = np.asarray(irl["energy_eV"], dtype=float)
    irl_intensity = normalize_peak(irl["intensity"])

    if np.any(np.diff(irl_energy) <= 0.0):
        raise ValueError("IRL energy grid must be strictly increasing.")

    (
        center_ev,
        gamma_ev,
        rmse,
        active_sticks,
        fit_baseline,
        fit_amplitude,
    ) = fit_single_lorentz_to_sticks(
        fci_energy, fci_intensity
    )
    fci_lorentz_raw = lorentzian_peak(
        irl_energy, fit_baseline, fit_amplitude, center_ev, gamma_ev
    )
    fci_lorentz = normalize_peak(fci_lorentz_raw)
    (
        fci_free_center_ev,
        fci_free_gamma_ev,
        fci_free_rmse,
        fci_free_amplitude,
    ) = fit_zero_baseline_free_center(fci_energy, fci_intensity, active_sticks)
    (
        irl_fit_center_ev,
        irl_fit_gamma_ev,
        irl_fit_rmse,
        irl_active_peak,
        irl_fit_baseline,
        irl_fit_amplitude,
    ) = fit_single_lorentz_to_curve_peak(irl_energy, irl_intensity)
    irl_lorentz = normalize_peak(
        lorentzian_peak(
            irl_energy,
            irl_fit_baseline,
            irl_fit_amplitude,
            irl_fit_center_ev,
            irl_fit_gamma_ev,
        )
    )
    (
        irl_free_center_ev,
        irl_free_gamma_ev,
        irl_free_rmse,
        irl_free_amplitude,
    ) = fit_zero_baseline_free_center(
        irl_energy,
        irl_intensity,
        irl_active_peak,
        center_upper_padding_ev=0.5,
    )

    fci_peak_idx = int(np.argmax(fci_intensity))
    irl_peak_idx = int(np.argmax(irl_intensity))
    peak_offset_ev = float(irl_energy[irl_peak_idx] - fci_energy[fci_peak_idx])
    center_offset_ev = float(irl_energy[irl_peak_idx] - center_ev)
    fit_center_offset_ev = float(irl_fit_center_ev - center_ev)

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

    fig, ax = plt.subplots(figsize=(8.89 / 2.54, 5.9 / 2.54), constrained_layout=True)
    ax.plot(
        irl_energy,
        fci_lorentz,
        color="0.25",
        lw=1.05,
        linestyle="--",
        label=f"FCI Lorentz fit, FWHM={2.0 * gamma_ev:.3f} eV",
        zorder=2,
    )
    ax.plot(
        irl_energy,
        irl_lorentz,
        color="#2A8C5D",
        lw=0.95,
        linestyle=":",
        alpha=0.9,
        label=f"IRL one-sided fit, FWHM={2.0 * irl_fit_gamma_ev:.3f} eV",
        zorder=2,
    )
    markerline, stemlines, baseline = ax.stem(
        fci_energy,
        fci_intensity,
        linefmt="-",
        markerfmt=" ",
        basefmt=" ",
        label="FCI sticks",
    )
    plt.setp(stemlines, color="0.55", linewidth=0.65, alpha=0.7, zorder=1)
    plt.setp(baseline, visible=False)
    del markerline
    ax.plot(
        irl_energy,
        irl_intensity,
        color="#2A8C5D",
        lw=1.35,
        alpha=0.94,
        label="MKCT-NQS-IRL",
        zorder=3,
    )
    ax.scatter(
        [fci_energy[fci_peak_idx], irl_energy[irl_peak_idx]],
        [1.0, 1.0],
        s=11,
        color=["0.25", "#2A8C5D"],
        edgecolor="white",
        linewidth=0.35,
        zorder=4,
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
        f"FCI RMSE={rmse:.3f}; IRL RMSE={irl_fit_rmse:.3f}\n"
        f"IRL center fixed at peak",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=6,
    )
    ax.set_xlim(0.0, 50.0)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Normalized intensity")
    ax.set_title(r"$(\mathrm{H}_2)_1$ diagonal el-ph spectrum, 4 phonon levels", fontsize=8, pad=3)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.88), handlelength=2.4)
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
        "fit_peak_intensity_threshold": PEAK_INTENSITY_FIT_THRESHOLD,
        "fci_active_stick_rows_for_fit": int(np.count_nonzero(active_sticks)),
        "irl_source_rows": int(irl_energy.size),
        "irl_active_peak_rows_for_fit": int(np.count_nonzero(irl_active_peak)),
        "lorentz_gamma_ev": gamma_ev,
        "lorentz_fwhm_ev": 2.0 * gamma_ev,
        "lorentz_baseline": fit_baseline,
        "lorentz_amplitude": fit_amplitude,
        "single_lorentz_center_ev": center_ev,
        "stick_fit_rmse_normalized_intensity": rmse,
        "fci_free_center_lorentz_gamma_ev": fci_free_gamma_ev,
        "fci_free_center_lorentz_fwhm_ev": float(2.0 * fci_free_gamma_ev),
        "fci_free_center_lorentz_amplitude": fci_free_amplitude,
        "fci_free_center_lorentz_center_ev": fci_free_center_ev,
        "fci_free_center_lorentz_rmse_normalized_intensity": fci_free_rmse,
        "fci_free_center_lorentz_fit_status": "sensitivity",
        "irl_lorentz_gamma_ev": irl_fit_gamma_ev,
        "irl_lorentz_fwhm_ev": float(2.0 * irl_fit_gamma_ev),
        "irl_lorentz_baseline": irl_fit_baseline,
        "irl_lorentz_amplitude": irl_fit_amplitude,
        "irl_lorentz_center_ev": irl_fit_center_ev,
        "irl_lorentz_fit_rmse_normalized_intensity": irl_fit_rmse,
        "irl_lorentz_fit_status": "one_sided_fixed_center",
        "irl_lorentz_fit_note": (
            "The IRL center and baseline are fixed at the sampled maximum and zero; "
            "only local subpeak maxima above threshold constrain the inferred width."
        ),
        "irl_free_center_lorentz_gamma_ev": irl_free_gamma_ev,
        "irl_free_center_lorentz_fwhm_ev": float(2.0 * irl_free_gamma_ev),
        "irl_free_center_lorentz_amplitude": irl_free_amplitude,
        "irl_free_center_lorentz_center_ev": irl_free_center_ev,
        "irl_free_center_lorentz_rmse_normalized_intensity": irl_free_rmse,
        "irl_free_center_lorentz_fit_status": "exploratory_ill_conditioned",
        "irl_free_center_lorentz_fit_note": (
            "Only three one-sided IRL subpeak maxima constrain three free "
            "parameters; this fit is reported only as a sensitivity check."
        ),
        "fci_peak_energy_ev": float(fci_energy[fci_peak_idx]),
        "irl_peak_energy_ev": float(irl_energy[irl_peak_idx]),
        "peak_offset_ev_irl_minus_fci": peak_offset_ev,
        "center_offset_ev_irl_minus_single_lorentz_center": center_offset_ev,
        "fit_center_offset_ev_irl_minus_fci_lorentz": fit_center_offset_ev,
        "output_stem": str(OUT_STEM.relative_to(ROOT)),
    }
    OUT_STEM.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
