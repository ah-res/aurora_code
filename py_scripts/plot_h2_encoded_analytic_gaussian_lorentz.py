from __future__ import annotations

import json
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
NONENCODED_PATH = (
    ROOT
    / "result/nonencoded_irl_mkct_nqs_elph_3000_fci_consistent/H2_1_sto3g_2_2_pyscf"
    / "H2_1_sto3g_2_2_pyscf_qphonon_vmc_initloss_normalized_state_opt_hybrid-irl"
    "_kdim_6_kevery_10_deps_1e-07_dsteps_30_dlr_0.0005_nonencoded_no_warmstart_phcut7_tol_1e_6_irl_molecule-aware_qubit_"
    "H2_1_sto3g_2_2_pyscf_spectrum.csv"
)
OUT_DIR = ROOT / "result/h2_encoded_analytic_gaussian_lorentz"
OUT_STEM = OUT_DIR / "H2_1_encoded_analytic_gaussian_lorentz_comparison"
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


def gaussian(energy_ev: np.ndarray, amplitude: float, center_ev: float, sigma_ev: float) -> np.ndarray:
    delta = np.asarray(energy_ev, dtype=float) - float(center_ev)
    sigma_ev = float(sigma_ev)
    return float(amplitude) * np.exp(-0.5 * (delta / sigma_ev) ** 2)


def lorentzian(
    energy_ev: np.ndarray,
    amplitude: float,
    center_ev: float,
    gamma_ev: float,
) -> np.ndarray:
    delta = np.asarray(energy_ev, dtype=float) - float(center_ev)
    return float(amplitude) * gamma_ev * gamma_ev / (delta * delta + gamma_ev * gamma_ev)


def fit_points_mask(values: np.ndarray, use_local_maxima: bool) -> np.ndarray:
    mask = np.asarray(values, dtype=float) > PEAK_INTENSITY_THRESHOLD
    if use_local_maxima:
        mask &= local_maxima_mask(values)
    return mask


def fit_curve_numeric(
    model_name: str,
    label: str,
    energy_ev: np.ndarray,
    intensity: np.ndarray,
    use_local_maxima: bool,
) -> dict[str, object]:
    active = fit_points_mask(intensity, use_local_maxima)
    minimum_points = 3
    if np.count_nonzero(active) < minimum_points:
        raise ValueError(f"{label} needs at least {minimum_points} fit points.")
    fit_energy = np.asarray(energy_ev, dtype=float)[active]
    fit_intensity = np.asarray(intensity, dtype=float)[active]
    peak_center = float(energy_ev[int(np.argmax(intensity))])

    if model_name == "gaussian":
        model = gaussian
        p0 = (float(np.max(fit_intensity)), peak_center, 0.30)
    elif model_name == "lorentzian":
        model = lorentzian
        p0 = (float(np.max(fit_intensity)), peak_center, 0.25)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        params, covariance = curve_fit(
            model,
            fit_energy,
            fit_intensity,
            p0=p0,
            bounds=((1e-9, float(fit_energy.min()), 1e-3), (3.0, float(fit_energy.max()), 10.0)),
            maxfev=50000,
        )
    amplitude, center_ev, width_ev = (float(value) for value in params)
    fitted_points = model(fit_energy, amplitude, center_ev, width_ev)
    residual = fitted_points - fit_intensity
    fit = {
        "label": label,
        "model": model_name,
        "fit_strategy": "numeric-free-center",
        "active_rows": int(np.count_nonzero(active)),
        "argmax_center_ev": peak_center,
        "fit_center_ev": center_ev,
        "amplitude": amplitude,
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "covariance_diag": [float(value) for value in np.diag(covariance)],
        "fit_energy_ev": [float(value) for value in fit_energy],
        "fit_intensity": [float(value) for value in fit_intensity],
        "fitted_intensity": [float(value) for value in fitted_points],
    }
    if model_name == "gaussian":
        fit["sigma_ev"] = width_ev
        fit["fwhm_ev"] = GAUSSIAN_FWHM_FACTOR * width_ev
    else:
        fit["gamma_ev"] = width_ev
        fit["fwhm_ev"] = 2.0 * width_ev
    return fit


def solve_gaussian_analytic(label: str, energy_ev: np.ndarray, intensity: np.ndarray) -> dict[str, object]:
    active = fit_points_mask(intensity, use_local_maxima=True)
    if np.count_nonzero(active) != 3:
        raise ValueError(f"{label} analytic Gaussian solve requires exactly 3 peak points.")
    fit_energy = np.asarray(energy_ev, dtype=float)[active]
    fit_intensity = np.asarray(intensity, dtype=float)[active]
    design = np.column_stack([np.ones_like(fit_energy), fit_energy, fit_energy * fit_energy])
    c0, c1, c2 = np.linalg.solve(design, np.log(fit_intensity))
    if c2 >= 0.0:
        raise ValueError("Analytic Gaussian solve produced non-decaying quadratic coefficient.")
    sigma_sq = -1.0 / (2.0 * c2)
    sigma_ev = float(np.sqrt(sigma_sq))
    center_ev = float(c1 / (-2.0 * c2))
    amplitude = float(np.exp(c0 + center_ev * center_ev / (2.0 * sigma_sq)))
    fitted_points = gaussian(fit_energy, amplitude, center_ev, sigma_ev)
    residual = fitted_points - fit_intensity
    return {
        "label": label,
        "model": "gaussian",
        "fit_strategy": "analytic-three-point",
        "active_rows": 3,
        "argmax_center_ev": float(energy_ev[int(np.argmax(intensity))]),
        "fit_center_ev": center_ev,
        "sigma_ev": sigma_ev,
        "fwhm_ev": GAUSSIAN_FWHM_FACTOR * sigma_ev,
        "amplitude": amplitude,
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "quadratic_coefficients": [float(c0), float(c1), float(c2)],
        "fit_energy_ev": [float(value) for value in fit_energy],
        "fit_intensity": [float(value) for value in fit_intensity],
        "fitted_intensity": [float(value) for value in fitted_points],
    }


def solve_lorentzian_analytic(label: str, energy_ev: np.ndarray, intensity: np.ndarray) -> dict[str, object]:
    active = fit_points_mask(intensity, use_local_maxima=True)
    if np.count_nonzero(active) != 3:
        raise ValueError(f"{label} analytic Lorentzian solve requires exactly 3 peak points.")
    fit_energy = np.asarray(energy_ev, dtype=float)[active]
    fit_intensity = np.asarray(intensity, dtype=float)[active]
    design = np.column_stack([fit_energy * fit_energy, fit_energy, np.ones_like(fit_energy)])
    alpha, beta, delta = np.linalg.solve(design, 1.0 / fit_intensity)
    if alpha <= 0.0:
        raise ValueError("Analytic Lorentzian solve produced non-positive quadratic coefficient.")
    center_ev = float(-beta / (2.0 * alpha))
    inv_amplitude = float(delta - beta * beta / (4.0 * alpha))
    if inv_amplitude <= 0.0:
        raise ValueError(
            "Analytic Lorentzian solve produced non-positive inverse amplitude; "
            "the three encoded peak points admit no real positive-amplitude Lorentzian."
        )
    amplitude = float(1.0 / inv_amplitude)
    gamma_sq = inv_amplitude / alpha
    if gamma_sq <= 0.0:
        raise ValueError("Analytic Lorentzian solve produced non-positive gamma^2.")
    gamma_ev = float(np.sqrt(gamma_sq))
    fitted_points = lorentzian(fit_energy, amplitude, center_ev, gamma_ev)
    residual = fitted_points - fit_intensity
    return {
        "label": label,
        "model": "lorentzian",
        "fit_strategy": "analytic-three-point",
        "active_rows": 3,
        "argmax_center_ev": float(energy_ev[int(np.argmax(intensity))]),
        "fit_center_ev": center_ev,
        "gamma_ev": gamma_ev,
        "fwhm_ev": 2.0 * gamma_ev,
        "amplitude": amplitude,
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "quadratic_coefficients": [float(alpha), float(beta), float(delta)],
        "fit_energy_ev": [float(value) for value in fit_energy],
        "fit_intensity": [float(value) for value in fit_intensity],
        "fitted_intensity": [float(value) for value in fitted_points],
    }


def normalized_fit_curve(fit: dict[str, object], grid: np.ndarray) -> np.ndarray:
    amplitude = float(fit["amplitude"])
    if fit["model"] == "gaussian":
        return gaussian(grid, amplitude, float(fit["fit_center_ev"]), float(fit["sigma_ev"])) / amplitude
    return lorentzian(grid, amplitude, float(fit["fit_center_ev"]), float(fit["gamma_ev"])) / amplitude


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
    panel_label: str,
    energy_ev: np.ndarray,
    intensity: np.ndarray,
    gaussian_fit: dict[str, object],
    lorentz_fit: dict[str, object],
    color: str,
    grid: np.ndarray,
    sticks: bool = False,
) -> None:
    gaussian_curve = normalized_fit_curve(gaussian_fit, grid)
    lorentz_curve = normalized_fit_curve(lorentz_fit, grid)

    if sticks:
        markerline, stems, baseline = ax.stem(
            energy_ev,
            intensity,
            linefmt="-",
            markerfmt=" ",
            basefmt=" ",
            label="Spectrum",
        )
        plt.setp(stems, color=color, linewidth=0.72, alpha=0.60, zorder=2)
        plt.setp(baseline, visible=False)
        del markerline
    else:
        ax.plot(energy_ev, intensity, color=color, lw=0.82, alpha=0.48, label="NQS spectrum")

    ax.plot(grid, gaussian_curve, color=color, lw=0.92, alpha=0.90, label="Gaussian fit")
    ax.plot(grid, lorentz_curve, color="0.10", lw=0.82, ls="--", alpha=0.92, label="Lorentz fit")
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
    ax.text(2.8, 0.88, panel_label, ha="left", va="top", fontsize=5.8, linespacing=1.18)
    ax.set_xlim(0.0, 50.0)
    ax.set_ylim(-0.03, 1.08)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(direction="out", length=2.4, width=0.62, pad=2)


def strip_fit_for_json(fit: dict[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in fit.items()
        if key not in {"fit_energy_ev", "fit_intensity", "fitted_intensity"}
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    fci4 = read_csv_columns(FCI4_PATH)
    fci8 = read_csv_columns(FCI8_PATH)
    encoded = read_csv_columns(ENCODED_PATH)
    nonencoded = read_csv_columns(NONENCODED_PATH)

    fci4_energy = np.asarray(fci4["energy_ev"], dtype=float)
    fci4_intensity = normalize_peak(fci4["isotropic_normalized"])
    fci8_energy = np.asarray(fci8["energy_ev"], dtype=float)
    fci8_intensity = normalize_peak(fci8["isotropic_normalized"])
    encoded_energy = np.asarray(encoded["energy_eV"], dtype=float)
    encoded_intensity = normalize_peak(encoded["intensity"])
    nonencoded_energy = np.asarray(nonencoded["energy_eV"], dtype=float)
    nonencoded_intensity = normalize_peak(nonencoded["intensity"])

    fci4_gaussian = fit_curve_numeric("gaussian", "FCI, 4 phonon levels", fci4_energy, fci4_intensity, False)
    fci4_lorentz = fit_curve_numeric("lorentzian", "FCI, 4 phonon levels", fci4_energy, fci4_intensity, False)
    fci8_gaussian = fit_curve_numeric("gaussian", "FCI, 8 phonon levels", fci8_energy, fci8_intensity, False)
    fci8_lorentz = fit_curve_numeric("lorentzian", "FCI, 8 phonon levels", fci8_energy, fci8_intensity, False)
    encoded_gaussian = solve_gaussian_analytic("Encoded f8→r4", encoded_energy, encoded_intensity)
    encoded_lorentz_analytic_error = None
    try:
        encoded_lorentz = solve_lorentzian_analytic("Encoded f8→r4", encoded_energy, encoded_intensity)
        encoded_lorentz_mode = "analytic-three-point"
    except ValueError as exc:
        encoded_lorentz = fit_curve_numeric(
            "lorentzian",
            "Encoded f8→r4",
            encoded_energy,
            encoded_intensity,
            True,
        )
        encoded_lorentz_analytic_error = str(exc)
        encoded_lorentz_mode = "numeric-fallback-no-real-analytic-solution"
    nonencoded_gaussian = fit_curve_numeric("gaussian", "Non-encoded", nonencoded_energy, nonencoded_intensity, True)
    nonencoded_lorentz = fit_curve_numeric("lorentzian", "Non-encoded", nonencoded_energy, nonencoded_intensity, True)

    comparison_grid = np.linspace(0.0, 50.0, 5000)

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(3.35, 5.15),
        sharex=True,
        gridspec_kw={"hspace": 0.12},
    )
    draw_panel(
        axes[0],
        "a",
        "FCI, 4 phonon levels",
        fci4_energy,
        fci4_intensity,
        fci4_gaussian,
        fci4_lorentz,
        "#C49A61",
        comparison_grid,
        sticks=True,
    )
    draw_panel(
        axes[1],
        "b",
        "FCI, 8 phonon levels",
        fci8_energy,
        fci8_intensity,
        fci8_gaussian,
        fci8_lorentz,
        "0.45",
        comparison_grid,
        sticks=True,
    )
    draw_panel(
        axes[2],
        "c",
        "Encoded f8→r4",
        encoded_energy,
        encoded_intensity,
        encoded_gaussian,
        encoded_lorentz,
        "#2A8C5D",
        comparison_grid,
    )
    draw_panel(
        axes[3],
        "d",
        "Non-encoded",
        nonencoded_energy,
        nonencoded_intensity,
        nonencoded_gaussian,
        nonencoded_lorentz,
        "#7B5EA7",
        comparison_grid,
    )
    for ax in axes:
        ax.legend(loc="upper right", bbox_to_anchor=(0.985, 0.98), frameon=False, fontsize=5.4)
    fig.suptitle("(H₂)₁ ELPH analytic and numeric envelope fits", fontsize=8.0, y=0.99)
    fig.supxlabel("Energy (eV)", fontsize=7, y=0.022)
    fig.supylabel("Normalized intensity", fontsize=7, x=0.03)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.93, bottom=0.11)

    for suffix in (".pdf", ".svg", ".png", ".tiff"):
        kwargs = {"bbox_inches": "tight"}
        if suffix in {".png", ".tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(OUT_STEM.with_suffix(suffix), **kwargs)
    plt.close(fig)

    summary = {
        "core_conclusion": (
            "For H2_1, the encoded three-peak envelope admits an exact analytic single-Gaussian "
            "solution, but no real positive-amplitude single-Lorentzian passes through the same "
            "three maxima exactly; the Lorentzian shown for the encoded spectrum is therefore a "
            "numeric fallback fit."
        ),
        "fit_point_rule": "FCI uses all sticks with normalized intensity > 0.01; NQS uses local maxima with normalized intensity > 0.01.",
        "inputs": {
            "fci4": str(FCI4_PATH.relative_to(ROOT)),
            "fci8": str(FCI8_PATH.relative_to(ROOT)),
            "encoded": str(ENCODED_PATH.relative_to(ROOT)),
            "nonencoded": str(NONENCODED_PATH.relative_to(ROOT)),
        },
        "fci4": {
            "gaussian": strip_fit_for_json(fci4_gaussian),
            "lorentzian": strip_fit_for_json(fci4_lorentz),
        },
        "fci8": {
            "gaussian": strip_fit_for_json(fci8_gaussian),
            "lorentzian": strip_fit_for_json(fci8_lorentz),
        },
        "encoded": {
            "gaussian": strip_fit_for_json(encoded_gaussian),
            "lorentzian": {
                **strip_fit_for_json(encoded_lorentz),
                "requested_analytic_mode": True,
                "resolved_mode": encoded_lorentz_mode,
                "analytic_error": encoded_lorentz_analytic_error,
            },
        },
        "nonencoded": {
            "gaussian": strip_fit_for_json(nonencoded_gaussian),
            "lorentzian": strip_fit_for_json(nonencoded_lorentz),
        },
        "encoded_vs_fci8": {
            "gaussian_delta_e_peak_ev": float(encoded_gaussian["fit_center_ev"] - fci8_gaussian["fit_center_ev"]),
            "lorentzian_delta_e_peak_ev": float(encoded_lorentz["fit_center_ev"] - fci8_lorentz["fit_center_ev"]),
            "gaussian_envelope_rmse": float(
                np.sqrt(
                    np.mean(
                        (
                            normalized_fit_curve(encoded_gaussian, comparison_grid)
                            - normalized_fit_curve(fci8_gaussian, comparison_grid)
                        )
                        ** 2
                    )
                )
            ),
            "lorentzian_envelope_rmse": float(
                np.sqrt(
                    np.mean(
                        (
                            normalized_fit_curve(encoded_lorentz, comparison_grid)
                            - normalized_fit_curve(fci8_lorentz, comparison_grid)
                        )
                        ** 2
                    )
                )
            ),
        },
        "output_stem": str(OUT_STEM.relative_to(ROOT)),
    }
    OUT_STEM.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
