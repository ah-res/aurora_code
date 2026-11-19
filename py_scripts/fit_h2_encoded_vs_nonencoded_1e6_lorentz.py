from __future__ import annotations

import csv
import json
import os
import sys
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit


ROOT = Path(__file__).resolve().parents[1]
FCI4_PATH = (
    ROOT
    / "result/h2_diagonal_elph_fci_spectra/H2_1_sto3g_2_2_pyscf"
    / "diagonal_elph_fci_cutoff4/stick_spectrum_diagonal_elph_fci_cutoff4.csv"
)
FCI8_PATH = (
    ROOT
    / "result/h2_diagonal_elph_fci_spectra/H2_1_sto3g_2_2_pyscf"
    / "diagonal_elph_fci/stick_spectrum_diagonal_elph_fci.csv"
)
ENCODED_PATH = (
    ROOT
    / "result/molaware_irl_mkct_nqs_elph_suite/hr_0p01/H2_1_sto3g_2_2_pyscf"
    / "H2_1_sto3g_2_2_pyscf_qphonon_vmc_enc_f8_r4_hcdd22e3d4c96_initloss_normalized_state_opt_hybrid-irl"
    "_kdim_6_kevery_10_deps_1e-07_dsteps_30_dlr_0.0005_ma001_spectrum.csv"
)
NONENCODED_TOL1E6_PATH = (
    ROOT
    / "result/nonencoded_irl_mkct_nqs_elph_3000_fci_consistent/H2_1_sto3g_2_2_pyscf"
    / "H2_1_sto3g_2_2_pyscf_qphonon_vmc_initloss_normalized_state_opt_hybrid-irl"
    "_kdim_6_kevery_10_deps_1e-07_dsteps_30_dlr_0.0005_nonencoded_no_warmstart_phcut7_tol_1e_6_irl_molecule-aware_qubit_"
    "H2_1_sto3g_2_2_pyscf_spectrum.csv"
)
OUT_DIR = ROOT / "result/h2_encoded_nonencoded_1e6_gaussian_fit"
OUT_STEM = OUT_DIR / "H2_1_encoded_f8_r4_vs_nonencoded_tol1e6_single_gaussian"
PEAK_INTENSITY_THRESHOLD = 0.01
GAUSSIAN_FWHM_FACTOR = float(np.sqrt(8.0 * np.log(2.0)))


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


def gaussian(
    energy_ev: np.ndarray,
    amplitude: float,
    center_ev: float,
    sigma_ev: float,
) -> np.ndarray:
    delta = np.asarray(energy_ev, dtype=float) - float(center_ev)
    sigma_ev = float(sigma_ev)
    return float(amplitude) * np.exp(-0.5 * (delta / sigma_ev) ** 2)


def normalized_fit_on_grid(fit: dict[str, object], grid: np.ndarray) -> np.ndarray:
    amplitude = float(fit["amplitude"])
    if not np.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError("Cannot normalize fitted Gaussian with non-positive amplitude.")
    return gaussian(
        grid,
        amplitude,
        float(fit["fit_center_ev"]),
        float(fit["sigma_ev"]),
    ) / amplitude


def normalize_trace_by_fit_amplitude(
    values: np.ndarray,
    fit: dict[str, object],
) -> np.ndarray:
    amplitude = float(fit["amplitude"])
    if not np.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError("Cannot normalize trace with non-positive fitted amplitude.")
    return np.asarray(values, dtype=float) / amplitude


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
            gaussian,
            fit_energy,
            fit_intensity,
            p0=(float(np.max(fit_intensity)), peak_center, 0.25),
            bounds=(
                (1e-9, float(fit_energy.min()), 1e-3),
                (2.0, float(fit_energy.max()), 10.0),
            ),
            maxfev=50000,
        )
    amplitude, center_ev, sigma_ev = (float(value) for value in params)
    fitted_points = gaussian(fit_energy, amplitude, center_ev, sigma_ev)
    residual = fitted_points - fit_intensity
    return {
        "label": name,
        "active": active,
        "active_rows": int(np.count_nonzero(active)),
        "argmax_center_ev": peak_center,
        "fit_center_ev": center_ev,
        "sigma_ev": sigma_ev,
        "fwhm_ev": float(GAUSSIAN_FWHM_FACTOR * sigma_ev),
        "amplitude": amplitude,
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "covariance_diag": [float(value) for value in np.diag(covariance)],
        "fit_energy_ev": [float(value) for value in fit_energy],
        "fit_intensity": [float(value) for value in fit_intensity],
        "fitted_intensity": [float(value) for value in fitted_points],
        "fit_strategy": "free-center",
    }


def fit_curve_fixed_center(
    name: str,
    energy_ev: np.ndarray,
    intensity: np.ndarray,
) -> dict[str, object]:
    active = (
        (np.asarray(intensity, dtype=float) > PEAK_INTENSITY_THRESHOLD)
        & local_maxima_mask(intensity)
    )
    if np.count_nonzero(active) < 2:
        raise ValueError(f"{name} needs at least two local maxima above threshold.")
    fit_energy = np.asarray(energy_ev, dtype=float)[active]
    fit_intensity = np.asarray(intensity, dtype=float)[active]
    peak_center = float(energy_ev[int(np.argmax(intensity))])

    def gaussian_fixed_center(
        energy_grid: np.ndarray,
        amplitude: float,
        sigma_ev: float,
    ) -> np.ndarray:
        return gaussian(energy_grid, amplitude, peak_center, sigma_ev)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        params, covariance = curve_fit(
            gaussian_fixed_center,
            fit_energy,
            fit_intensity,
            p0=(1.0, 0.25),
            bounds=((1e-9, 1e-3), (2.0, 10.0)),
            maxfev=50000,
        )
    amplitude, sigma_ev = (float(value) for value in params)
    fitted_points = gaussian_fixed_center(fit_energy, amplitude, sigma_ev)
    residual = fitted_points - fit_intensity
    return {
        "label": name,
        "active": active,
        "active_rows": int(np.count_nonzero(active)),
        "argmax_center_ev": peak_center,
        "fit_center_ev": peak_center,
        "sigma_ev": sigma_ev,
        "fwhm_ev": float(GAUSSIAN_FWHM_FACTOR * sigma_ev),
        "amplitude": amplitude,
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "covariance_diag": [float(value) for value in np.diag(covariance)],
        "fit_energy_ev": [float(value) for value in fit_energy],
        "fit_intensity": [float(value) for value in fit_intensity],
        "fitted_intensity": [float(value) for value in fitted_points],
        "fit_strategy": "fixed-center",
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
            gaussian,
            fit_energy,
            fit_intensity,
            p0=(float(np.max(fit_intensity)), peak_center, 0.35),
            bounds=(
                (1e-9, float(fit_energy.min()), 1e-3),
                (2.0, float(fit_energy.max()), 10.0),
            ),
            maxfev=50000,
        )
    amplitude, center_ev, sigma_ev = (float(value) for value in params)
    fitted_points = gaussian(fit_energy, amplitude, center_ev, sigma_ev)
    residual = fitted_points - fit_intensity
    return {
        "label": name,
        "active": active,
        "active_rows": int(np.count_nonzero(active)),
        "argmax_center_ev": peak_center,
        "fit_center_ev": center_ev,
        "sigma_ev": sigma_ev,
        "fwhm_ev": float(GAUSSIAN_FWHM_FACTOR * sigma_ev),
        "amplitude": amplitude,
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "covariance_diag": [float(value) for value in np.diag(covariance)],
        "fit_energy_ev": [float(value) for value in fit_energy],
        "fit_intensity": [float(value) for value in fit_intensity],
        "fitted_intensity": [float(value) for value in fitted_points],
        "fit_strategy": "free-center",
    }


def fit_curve_analytic_gaussian(
    name: str,
    energy_ev: np.ndarray,
    intensity: np.ndarray,
) -> dict[str, object]:
    active = (
        (np.asarray(intensity, dtype=float) > PEAK_INTENSITY_THRESHOLD)
        & local_maxima_mask(intensity)
    )
    if np.count_nonzero(active) != 3:
        raise ValueError(
            f"{name} analytic Gaussian solve requires exactly three local maxima above threshold."
        )
    fit_energy = np.asarray(energy_ev, dtype=float)[active]
    fit_intensity = np.asarray(intensity, dtype=float)[active]
    design = np.column_stack([np.ones_like(fit_energy), fit_energy, fit_energy * fit_energy])
    c0, c1, c2 = np.linalg.solve(design, np.log(fit_intensity))
    if c2 >= 0.0:
        raise ValueError(f"{name} analytic Gaussian solve produced a non-decaying quadratic.")
    sigma_sq = -1.0 / (2.0 * c2)
    sigma_ev = float(np.sqrt(sigma_sq))
    center_ev = float(c1 / (-2.0 * c2))
    amplitude = float(np.exp(c0 + center_ev * center_ev / (2.0 * sigma_sq)))
    fitted_points = gaussian(fit_energy, amplitude, center_ev, sigma_ev)
    residual = fitted_points - fit_intensity
    return {
        "label": name,
        "active": active,
        "active_rows": int(np.count_nonzero(active)),
        "argmax_center_ev": float(energy_ev[int(np.argmax(intensity))]),
        "fit_center_ev": center_ev,
        "sigma_ev": sigma_ev,
        "fwhm_ev": float(GAUSSIAN_FWHM_FACTOR * sigma_ev),
        "amplitude": amplitude,
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "covariance_diag": [],
        "quadratic_coefficients": [float(c0), float(c1), float(c2)],
        "fit_energy_ev": [float(value) for value in fit_energy],
        "fit_intensity": [float(value) for value in fit_intensity],
        "fitted_intensity": [float(value) for value in fitted_points],
        "fit_strategy": "analytic-three-point",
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
    delta_peak_ev: float,
) -> None:
    fit_curve = normalized_fit_on_grid(fit, grid)
    displayed_intensity = normalize_trace_by_fit_amplitude(intensity, fit)

    ax.plot(grid, fit_curve, color=color, lw=0.95, alpha=0.88, label="Gaussian fit")
    ax.plot(
        energy_ev,
        displayed_intensity,
        color=color,
        lw=0.82,
        alpha=0.52,
        label="NQS sticks",
    )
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
        f"{fit['label']}",
        ha="left",
        va="top",
        fontsize=5.8,
        linespacing=1.18,
    )
    # Compare fitted Gaussian centers with the eight-level FCI fit in every non-reference panel.
    ax.text(
        0.98,
        0.68,
        rf"$\Delta\mathrm{{pk}}={delta_peak_ev:+.3f}\,\mathrm{{eV}}$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.0,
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
    delta_peak_ev: float,
    reference: bool = False,
) -> None:
    fit_curve = normalized_fit_on_grid(fit, grid)
    displayed_intensity = normalize_trace_by_fit_amplitude(intensity, fit)

    markerline, stems, baseline = ax.stem(
        energy_ev,
        displayed_intensity,
        linefmt="-",
        markerfmt=" ",
        basefmt=" ",
        label="FCI sticks",
    )
    plt.setp(stems, color=color, linewidth=0.72, alpha=0.64, zorder=2)
    plt.setp(baseline, visible=False)
    del markerline
    ax.plot(grid, fit_curve, color="0.10", lw=0.82, ls="--", alpha=0.92, label="Gaussian fit")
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
        f"{fit['label']}",
        ha="left",
        va="top",
        fontsize=5.8,
        linespacing=1.18,
    )
    # The eight-level FCI fit defines the zero of the signed peak-center difference.
    delta_label = (
        r"$\Delta\mathrm{pk}=0\;\mathrm{(ref.)}$"
        if reference
        else rf"$\Delta\mathrm{{pk}}={delta_peak_ev:+.3f}\,\mathrm{{eV}}$"
    )
    ax.text(
        0.98,
        0.68,
        delta_label,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.0,
    )
    ax.set_xlim(0.0, 50.0)
    ax.set_ylim(-0.03, 1.08)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(direction="out", length=2.4, width=0.62, pad=2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    fci4 = read_csv_columns(FCI4_PATH)
    fci8 = read_csv_columns(FCI8_PATH)
    encoded = read_csv_columns(ENCODED_PATH)
    nonencoded = read_csv_columns(NONENCODED_TOL1E6_PATH)

    fci4_energy = np.asarray(fci4["energy_ev"], dtype=float)
    fci4_intensity = normalize_peak(fci4["isotropic_normalized"])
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

    fci4_fit = fit_sticks("FCI, 4 phonon levels", fci4_energy, fci4_intensity)
    fci8_fit = fit_sticks("FCI, 8 phonon levels", fci8_energy, fci8_intensity)
    encoded_fit = fit_curve_analytic_gaussian("NQS, 8 phonon levels\n → 4 encoded levels", encoded_energy, encoded_intensity)
    nonencoded_fit = fit_curve("NQS, 8 phonon levels", nonencoded_energy, nonencoded_intensity)
    fci8_fit_center_ev = float(fci8_fit["fit_center_ev"])
    delta_peak_vs_fci8_fit_ev = {
        "fci4": float(fci4_fit["fit_center_ev"] - fci8_fit_center_ev),
        "fci8": 0.0,
        "encoded_f8_r4": float(encoded_fit["fit_center_ev"] - fci8_fit_center_ev),
        "nonencoded_1e6": float(nonencoded_fit["fit_center_ev"] - fci8_fit_center_ev),
    }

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
    encoded_mae_vs_fci_fit = float(np.mean(np.abs(encoded_fit_curve - fci8_fit_curve)))
    nonencoded_mae_vs_fci_fit = float(
        np.mean(np.abs(nonencoded_fit_curve - fci8_fit_curve))
    )

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(3.35, 5.05),
        sharex=True,
        gridspec_kw={"hspace": 0.12},
    )
    draw_stick_panel(
        axes[0],
        "a",
        fci4_energy,
        fci4_intensity,
        fci4_fit,
        "#C49A61",
        comparison_grid,
        delta_peak_vs_fci8_fit_ev["fci4"],
    )
    draw_stick_panel(
        axes[1],
        "b",
        fci8_energy,
        fci8_intensity,
        fci8_fit,
        "0.45",
        comparison_grid,
        delta_peak_vs_fci8_fit_ev["fci8"],
        reference=True,
    )
    draw_panel(
        axes[2],
        "c",
        encoded_energy,
        encoded_intensity,
        encoded_fit,
        "#2A8C5D",
        comparison_grid,
        delta_peak_vs_fci8_fit_ev["encoded_f8_r4"],
    )
    draw_panel(
        axes[3],
        "d",
        nonencoded_energy,
        nonencoded_intensity,
        nonencoded_fit,
        "#7B5EA7",
        comparison_grid,
        delta_peak_vs_fci8_fit_ev["nonencoded_1e6"],
    )
    axes[0].legend(loc="upper right", bbox_to_anchor=(0.985, 0.98), frameon=False, fontsize=5.4)
    axes[1].legend(loc="upper right", bbox_to_anchor=(0.985, 0.98), frameon=False, fontsize=5.4)
    axes[2].legend(loc="upper right", bbox_to_anchor=(0.985, 0.98), frameon=False, fontsize=5.4)
    axes[3].legend(loc="upper right", bbox_to_anchor=(0.985, 0.98), frameon=False, fontsize=5.4)
    fig.suptitle(r"$(\mathrm{H}_2)_1$ ELPH Gaussian-envelope fits", fontsize=8.0, y=0.99)
    fig.supxlabel("Energy (eV)", fontsize=7, y=0.022)
    fig.supylabel("Normalized intensity", fontsize=7, x=0.03)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.93, bottom=0.11)

    # Run the publication panel-alignment gate when its external audit helper is available.
    audit_scripts = os.environ.get("NATURE_FIGURE_AUDIT_SCRIPTS")
    if audit_scripts:
        sys.path.insert(0, audit_scripts)
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            fig,
            json_out=str(OUT_STEM) + ".alignment.json",
            overlay_svg=str(OUT_STEM) + ".alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )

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
        for fit in (fci4_fit, fci8_fit, encoded_fit, nonencoded_fit):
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
            "single Gaussian, zero baseline; FCI uses numeric free-center fits to sticks, "
            "the encoded curve uses an analytic three-point Gaussian through its retained "
            "local maxima, and the non-encoded curve uses numeric free-center local-maxima fits "
            "with normalized intensity > "
            f"{PEAK_INTENSITY_THRESHOLD:g}"
        ),
        "fci8_argmax_peak_ev": fci8_peak_ev,
        "peak_intensity_threshold": PEAK_INTENSITY_THRESHOLD,
        "delta_peak_definition": "fitted Gaussian center minus fitted eight-level FCI Gaussian center (eV)",
        "delta_peak_vs_fci8_fit_ev": delta_peak_vs_fci8_fit_ev,
        "displayed_panel_metric": (
            "RMSE of each fitted Gaussian envelope against the analytically "
            "peak-normalized FCI fitted Gaussian envelope across the dense "
            "0-50 eV energy grid."
        ),
        "comparison_region": {
            "grid_rows": int(comparison_grid.size),
            "energy_min_ev": float(comparison_grid[0]),
            "energy_max_ev": float(comparison_grid[-1]),
        },
        "fci4": {
            key: value
            for key, value in fci4_fit.items()
            if key not in {"active", "fit_energy_ev", "fit_intensity", "fitted_intensity"}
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
        "envelope_mae_vs_fci_fit_0_to_50_ev": {
            "encoded_f8_r4": encoded_mae_vs_fci_fit,
            "nonencoded_1e6": nonencoded_mae_vs_fci_fit,
        },
        "inputs": {
            "fci4": str(FCI4_PATH.relative_to(ROOT)),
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
