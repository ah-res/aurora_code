from __future__ import annotations

import csv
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
ENCODED_PATH = (
    ROOT
    / "result/vmc_mkct_nqs_elph_spectra_3000_noC6H6/H2_1_sto3g_2_2_pyscf"
    / "H2_1_sto3g_2_2_pyscf_qphonon_vmc_enc_f8_r4_hbb1da611ba07_initloss_normalized_state_opt_hybrid-irl"
    "_kdim_6_kevery_10_deps_1e-07_dsteps_30_dlr_0.0005_vmc_benchmark_irl_molecule-aware_svd-qubit_"
    "H2_1_sto3g_2_2_pyscf_spectrum.csv"
)
NONENCODED_TOL1E6_PATH = (
    ROOT
    / "result/nonencoded_irl_mkct_nqs_elph_3000_fci_consistent/H2_1_sto3g_2_2_pyscf"
    / "H2_1_sto3g_2_2_pyscf_qphonon_vmc_initloss_normalized_state_opt_hybrid-irl"
    "_kdim_6_kevery_10_deps_1e-07_dsteps_30_dlr_0.0005_nonencoded_no_warmstart_phcut7_tol_1e_6_irl_molecule-aware_qubit_"
    "H2_1_sto3g_2_2_pyscf_spectrum.csv"
)
OUT_DIR = ROOT / "result/h2_encoded_nonencoded_1e6_lorentz_fit"
OUT_STEM = OUT_DIR / "H2_1_encoded_f8_r4_vs_nonencoded_tol1e6_single_lorentz"
PEAK_INTENSITY_THRESHOLD = 0.01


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


def lorentzian(
    energy_ev: np.ndarray,
    amplitude: float,
    center_ev: float,
    gamma_ev: float,
) -> np.ndarray:
    # gamma_ev is HWHM; FWHM is 2 * gamma_ev.
    delta = np.asarray(energy_ev, dtype=float) - float(center_ev)
    return float(amplitude) * gamma_ev * gamma_ev / (delta * delta + gamma_ev * gamma_ev)


def normalized_fit_on_grid(fit: dict[str, object], grid: np.ndarray) -> np.ndarray:
    amplitude = float(fit["amplitude"])
    if not np.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError("Cannot normalize fitted Lorentzian with non-positive amplitude.")
    return lorentzian(
        grid,
        amplitude,
        float(fit["fit_center_ev"]),
        float(fit["gamma_ev"]),
    ) / amplitude


def fit_curve(name: str, energy_ev: np.ndarray, intensity: np.ndarray) -> dict[str, object]:
    active = (
        (np.asarray(intensity, dtype=float) > PEAK_INTENSITY_THRESHOLD)
        & local_maxima_mask(intensity)
    )
    if np.count_nonzero(active) < 3:
        raise ValueError(f"{name} needs at least three local maxima above threshold.")
    fit_energy = np.asarray(energy_ev, dtype=float)[active]
    fit_intensity = np.asarray(intensity, dtype=float)[active]
    peak_center = float(energy_ev[int(np.argmax(intensity))])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        params, covariance = curve_fit(
            lorentzian,
            fit_energy,
            fit_intensity,
            p0=(float(np.max(fit_intensity)), peak_center, 0.25),
            bounds=(
                (1e-9, float(fit_energy.min()), 1e-3),
                (2.0, float(fit_energy.max()), 10.0),
            ),
            maxfev=50000,
        )
    amplitude, center_ev, gamma_ev = (float(value) for value in params)
    fitted_points = lorentzian(fit_energy, amplitude, center_ev, gamma_ev)
    residual = fitted_points - fit_intensity
    return {
        "label": name,
        "active": active,
        "active_rows": int(np.count_nonzero(active)),
        "argmax_center_ev": peak_center,
        "fit_center_ev": center_ev,
        "gamma_ev": gamma_ev,
        "fwhm_ev": 2.0 * gamma_ev,
        "amplitude": amplitude,
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "covariance_diag": [float(value) for value in np.diag(covariance)],
        "fit_energy_ev": [float(value) for value in fit_energy],
        "fit_intensity": [float(value) for value in fit_intensity],
        "fitted_intensity": [float(value) for value in fitted_points],
    }


def fit_sticks(name: str, energy_ev: np.ndarray, intensity: np.ndarray) -> dict[str, object]:
    active = np.asarray(intensity, dtype=float) > PEAK_INTENSITY_THRESHOLD
    if np.count_nonzero(active) < 3:
        raise ValueError(f"{name} needs at least three sticks above threshold.")
    fit_energy = np.asarray(energy_ev, dtype=float)[active]
    fit_intensity = np.asarray(intensity, dtype=float)[active]
    peak_center = float(energy_ev[int(np.argmax(intensity))])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        params, covariance = curve_fit(
            lorentzian,
            fit_energy,
            fit_intensity,
            p0=(float(np.max(fit_intensity)), peak_center, 0.35),
            bounds=(
                (1e-9, float(fit_energy.min()), 1e-3),
                (2.0, float(fit_energy.max()), 10.0),
            ),
            maxfev=50000,
        )
    amplitude, center_ev, gamma_ev = (float(value) for value in params)
    fitted_points = lorentzian(fit_energy, amplitude, center_ev, gamma_ev)
    residual = fitted_points - fit_intensity
    return {
        "label": name,
        "active": active,
        "active_rows": int(np.count_nonzero(active)),
        "argmax_center_ev": peak_center,
        "fit_center_ev": center_ev,
        "gamma_ev": gamma_ev,
        "fwhm_ev": 2.0 * gamma_ev,
        "amplitude": amplitude,
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "covariance_diag": [float(value) for value in np.diag(covariance)],
        "fit_energy_ev": [float(value) for value in fit_energy],
        "fit_intensity": [float(value) for value in fit_intensity],
        "fitted_intensity": [float(value) for value in fitted_points],
    }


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


def draw_panel(
    ax: plt.Axes,
    letter: str,
    energy_ev: np.ndarray,
    intensity: np.ndarray,
    fit: dict[str, object],
    color: str,
    grid: np.ndarray,
    rmse_vs_fci_fit: float,
) -> None:
    fit_curve = normalized_fit_on_grid(fit, grid)

    ax.plot(grid, fit_curve, color=color, lw=0.95, alpha=0.88)
    ax.plot(energy_ev, intensity, color=color, lw=0.82, alpha=0.52)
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
    ax.text(
        2.8,
        0.88,
        f"{fit['label']}\nRMSE vs FCI fit = {float(rmse_vs_fci_fit):.3f}",
        ha="left",
        va="top",
        fontsize=5.8,
        linespacing=1.18,
    )
    ax.set_xlim(0.0, 50.0)
    ax.set_ylim(-0.03, 1.08)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(direction="out", length=2.4, width=0.62, pad=2)


def draw_stick_panel(
    ax: plt.Axes,
    letter: str,
    energy_ev: np.ndarray,
    intensity: np.ndarray,
    fit: dict[str, object],
    color: str,
    grid: np.ndarray,
) -> None:
    fit_curve = normalized_fit_on_grid(fit, grid)

    markerline, stems, baseline = ax.stem(
        energy_ev,
        intensity,
        linefmt="-",
        markerfmt=" ",
        basefmt=" ",
        label="FCI sticks",
    )
    plt.setp(stems, color=color, linewidth=0.72, alpha=0.64, zorder=2)
    plt.setp(baseline, visible=False)
    del markerline
    ax.plot(grid, fit_curve, color="0.10", lw=0.82, ls="--", alpha=0.92, label="FCI fit")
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
    ax.text(
        2.8,
        0.88,
        f"{fit['label']}\nreference fit",
        ha="left",
        va="top",
        fontsize=5.8,
        linespacing=1.18,
    )
    ax.set_xlim(0.0, 50.0)
    ax.set_ylim(-0.03, 1.08)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(direction="out", length=2.4, width=0.62, pad=2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    fci8 = read_csv_columns(FCI8_PATH)
    encoded = read_csv_columns(ENCODED_PATH)
    nonencoded = read_csv_columns(NONENCODED_TOL1E6_PATH)

    fci8_energy = np.asarray(fci8["energy_ev"], dtype=float)
    fci8_intensity = normalize_peak(fci8["isotropic_normalized"])
    fci8_peak_ev = float(fci8_energy[int(np.argmax(fci8_intensity))])

    encoded_energy = np.asarray(encoded["energy_eV"], dtype=float)
    encoded_intensity = normalize_peak(encoded["intensity"])
    nonencoded_energy = np.asarray(nonencoded["energy_eV"], dtype=float)
    nonencoded_intensity = normalize_peak(nonencoded["intensity"])
    for name, energy in {
        "encoded": encoded_energy,
        "nonencoded_1e6": nonencoded_energy,
    }.items():
        if np.any(np.diff(energy) <= 0.0):
            raise ValueError(f"{name} energy grid must be strictly increasing.")

    fci8_fit = fit_sticks("FCI, 8 phonon levels", fci8_energy, fci8_intensity)
    encoded_fit = fit_curve("Encoded f8→r4", encoded_energy, encoded_intensity)
    nonencoded_fit = fit_curve("Non-encoded ε = 10⁻⁶", nonencoded_energy, nonencoded_intensity)

    comparison_grid = np.linspace(0.0, 50.0, 5000)
    fci8_fit_curve = normalized_fit_on_grid(fci8_fit, comparison_grid)
    encoded_fit_curve = normalized_fit_on_grid(encoded_fit, comparison_grid)
    nonencoded_fit_curve = normalized_fit_on_grid(nonencoded_fit, comparison_grid)
    encoded_rmse_vs_fci_fit = float(
        np.sqrt(np.mean((encoded_fit_curve - fci8_fit_curve) ** 2))
    )
    nonencoded_rmse_vs_fci_fit = float(
        np.sqrt(np.mean((nonencoded_fit_curve - fci8_fit_curve) ** 2))
    )

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(3.35, 3.95),
        sharex=True,
        gridspec_kw={"hspace": 0.12},
    )
    draw_stick_panel(
        axes[0],
        "a",
        fci8_energy,
        fci8_intensity,
        fci8_fit,
        "0.45",
        comparison_grid,
    )
    draw_panel(
        axes[1],
        "b",
        encoded_energy,
        encoded_intensity,
        encoded_fit,
        "#2A8C5D",
        comparison_grid,
        encoded_rmse_vs_fci_fit,
    )
    draw_panel(
        axes[2],
        "c",
        nonencoded_energy,
        nonencoded_intensity,
        nonencoded_fit,
        "#7B5EA7",
        comparison_grid,
        nonencoded_rmse_vs_fci_fit,
    )
    axes[0].legend(loc="upper right", bbox_to_anchor=(0.985, 0.98), frameon=False, fontsize=5.4)
    fig.suptitle("(H₂)₁ ELPH Lorentz-envelope fits", fontsize=8.0, y=0.99)
    fig.supxlabel("Energy (eV)", fontsize=7, y=0.022)
    fig.supylabel("Normalized intensity", fontsize=7, x=0.03)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.93, bottom=0.11)

    for suffix in (".pdf", ".svg", ".png", ".tiff"):
        kwargs = {"bbox_inches": "tight"}
        if suffix in {".png", ".tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(OUT_STEM.with_suffix(suffix), **kwargs)
    plt.close(fig)

    fit_points_path = OUT_STEM.with_suffix(".fit_points.csv")
    with fit_points_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("curve", "energy_ev", "intensity", "fitted_intensity"),
        )
        writer.writeheader()
        for fit in (fci8_fit, encoded_fit, nonencoded_fit):
            for energy_ev, intensity, fitted in zip(
                fit["fit_energy_ev"],
                fit["fit_intensity"],
                fit["fitted_intensity"],
            ):
                writer.writerow(
                    {
                        "curve": fit["label"],
                        "energy_ev": energy_ev,
                        "intensity": intensity,
                        "fitted_intensity": fitted,
                    }
                )

    summary = {
        "fit_strategy": (
            "single Lorentzian, free center, zero baseline; FCI uses sticks and "
            "NQS curves use local maxima with normalized intensity > "
            f"{PEAK_INTENSITY_THRESHOLD:g}"
        ),
        "fci8_argmax_peak_ev": fci8_peak_ev,
        "peak_intensity_threshold": PEAK_INTENSITY_THRESHOLD,
        "displayed_panel_metric": (
            "RMSE of each fitted Lorentz envelope against the analytically "
            "peak-normalized FCI fitted Lorentz envelope across the dense "
            "0-50 eV energy grid."
        ),
        "comparison_region": {
            "grid_rows": int(comparison_grid.size),
            "energy_min_ev": float(comparison_grid[0]),
            "energy_max_ev": float(comparison_grid[-1]),
        },
        "fci8": {
            key: value
            for key, value in fci8_fit.items()
            if key not in {"active", "fit_energy_ev", "fit_intensity", "fitted_intensity"}
        },
        "encoded_f8_r4": {
            key: value
            for key, value in encoded_fit.items()
            if key not in {"active", "fit_energy_ev", "fit_intensity", "fitted_intensity"}
        },
        "nonencoded_1e6": {
            key: value
            for key, value in nonencoded_fit.items()
            if key not in {"active", "fit_energy_ev", "fit_intensity", "fitted_intensity"}
        },
        "fit_center_offset_vs_fci8_ev": {
            "fci8_fit_minus_fci8_argmax": float(fci8_fit["fit_center_ev"] - fci8_peak_ev),
            "encoded_f8_r4": float(encoded_fit["fit_center_ev"] - fci8_peak_ev),
            "nonencoded_1e6": float(nonencoded_fit["fit_center_ev"] - fci8_peak_ev),
            "nonencoded_minus_encoded": float(
                nonencoded_fit["fit_center_ev"] - encoded_fit["fit_center_ev"]
            ),
        },
        "envelope_rmse_vs_fci_fit_0_to_50_ev": {
            "encoded_f8_r4": encoded_rmse_vs_fci_fit,
            "nonencoded_1e6": nonencoded_rmse_vs_fci_fit,
        },
        "inputs": {
            "fci8": str(FCI8_PATH.relative_to(ROOT)),
            "encoded": str(ENCODED_PATH.relative_to(ROOT)),
            "nonencoded_1e6": str(NONENCODED_TOL1E6_PATH.relative_to(ROOT)),
        },
        "fit_points_csv": str(fit_points_path.relative_to(ROOT)),
        "output_stem": str(OUT_STEM.relative_to(ROOT)),
    }
    OUT_STEM.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
