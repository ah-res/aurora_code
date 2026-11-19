#!/usr/bin/env python3
"""Analyze C10H8 MKCT-NQS-IRL runtime versus iteration cutoff."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
from scipy.optimize import curve_fit


DEFAULT_INFO_JSON = Path(
    "result/electronic_irl_mkct_nqs_molaware_suite/"
    "C10H8_sto3g_10_10_pyscf/electronic_irl_molaware/"
    "C10H8_sto3g_10_10_pyscf_MKCT_NQS_IRL_info.json"
)
DEFAULT_OUTPUT_PREFIX = DEFAULT_INFO_JSON.with_name(
    "C10H8_sto3g_10_10_pyscf_MKCT_NQS_IRL_iteration_scaling"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit and plot C10H8 timing complexity against MKCT iteration cutoff."
    )
    parser.add_argument("--info-json", type=Path, default=DEFAULT_INFO_JSON)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument(
        "--fit-min-cutoff",
        type=int,
        default=70,
        help="Minimum N_cutoff used for the power-law fits.",
    )
    parser.add_argument(
        "--fit-display-min-cutoff",
        type=int,
        default=30,
        help="Smallest N used when drawing the fitted power-law guide.",
    )
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate figure files without rewriting CSV or summary JSON.",
    )
    return parser.parse_args()


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "dejavuserif",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 6.5,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 600,
        }
    )


def plain_log_formatter(value: float, _position: int) -> str:
    if value <= 0.0:
        return ""
    if 1.0e-2 <= value < 1.0e5:
        return f"{value:g}"
    return f"{value:.0e}"


def fit_power_law(x_values: np.ndarray, y_values: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(np.log(x_values), np.log(y_values), 1)
    return float(slope), float(np.exp(intercept))


def mixed_power_law(
    x_values: np.ndarray,
    prefactor: float,
    exponent: float,
    linear_coeff: float,
    offset: float,
) -> np.ndarray:
    return prefactor * x_values**exponent + linear_coeff * x_values + offset


def fit_mixed_power_law(x_values: np.ndarray, y_values: np.ndarray) -> tuple[float, float, float, float]:
    exponent0, prefactor0 = fit_power_law(x_values, y_values)
    linear0 = max(0.0, float((y_values[-1] - y_values[0]) / (x_values[-1] - x_values[0])) * 0.1)
    offset0 = max(0.0, float(np.nanmin(y_values)) * 0.25)
    parameters, _covariance = curve_fit(
        mixed_power_law,
        x_values,
        y_values,
        p0=(prefactor0, exponent0, linear0, offset0),
        bounds=([0.0, 0.0, 0.0, 0.0], [np.inf, 5.0, np.inf, np.inf]),
        maxfev=20000,
    )
    prefactor, exponent, linear_coeff, offset = parameters
    return float(exponent), float(prefactor), float(linear_coeff), float(offset)


def mixed_power_law_expression(
    symbol: str,
    prefactor: float,
    exponent: float,
    linear_coeff: float,
    offset: float,
) -> str:
    mantissa, exponent10 = f"{prefactor:.2e}".split("e")
    linear_mantissa, linear_exponent10 = f"{linear_coeff:.2e}".split("e")
    return (
        f"{symbol} = {float(mantissa):.2f} × 10^{int(exponent10)} N^{exponent:.2f}"
        f" + {float(linear_mantissa):.2f} × 10^{int(linear_exponent10)} N + {offset:.2f}"
    )


def write_csv(
    output_csv: Path,
    n_cutoff: np.ndarray,
    candidate_elapsed_s: np.ndarray,
    cumulative_elapsed_s: np.ndarray,
    error: np.ndarray,
) -> None:
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "N_cutoff",
                "candidate_elapsed_s",
                "cumulative_elapsed_s",
                "candidate_error",
            ],
        )
        writer.writeheader()
        for n_value, candidate, cumulative, err in zip(
            n_cutoff, candidate_elapsed_s, cumulative_elapsed_s, error, strict=True
        ):
            writer.writerow(
                {
                    "N_cutoff": int(n_value),
                    "candidate_elapsed_s": float(candidate),
                    "cumulative_elapsed_s": float(cumulative),
                    "candidate_error": float(err),
                }
            )


def main() -> None:
    args = parse_args()
    with args.info_json.open() as handle:
        info = json.load(handle)
    history = info.get("history") or []
    if not history:
        raise RuntimeError(f"No timing history found in {args.info_json}")

    n_cutoff = np.asarray([row["N_cutoff"] for row in history], dtype=float)
    candidate_elapsed_s = np.asarray([row["elapsed_s"] for row in history], dtype=float)
    error = np.asarray([row.get("error", np.nan) for row in history], dtype=float)
    cumulative_elapsed_s = np.cumsum(candidate_elapsed_s)
    valid = (
        np.isfinite(n_cutoff)
        & np.isfinite(candidate_elapsed_s)
        & np.isfinite(cumulative_elapsed_s)
        & (n_cutoff >= args.fit_min_cutoff)
        & (candidate_elapsed_s > 0.0)
        & (cumulative_elapsed_s > 0.0)
    )
    if np.count_nonzero(valid) < 3:
        raise RuntimeError(
            f"Need at least three positive points with N_cutoff >= {args.fit_min_cutoff}."
        )

    candidate_exponent, candidate_prefactor, candidate_linear_coeff, candidate_offset = fit_mixed_power_law(
        n_cutoff[valid], candidate_elapsed_s[valid]
    )
    cumulative_exponent, cumulative_prefactor, cumulative_linear_coeff, cumulative_offset = fit_mixed_power_law(
        n_cutoff[valid], cumulative_elapsed_s[valid]
    )

    output_prefix = args.output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        write_csv(
            output_prefix.with_suffix(".csv"),
            n_cutoff,
            candidate_elapsed_s,
            cumulative_elapsed_s,
            error,
        )

        summary = {
            "info_json": str(args.info_json),
            "backend": info.get("mkct_actual_backend") or info.get("mkct_backend"),
            "timing_provenance": (
                "2026-08-20 artifact generated before no-restart cutoff scans; "
                "history entries are full candidate calculations."
            ),
            "fit_min_cutoff": int(args.fit_min_cutoff),
            "fit_point_count": int(np.count_nonzero(valid)),
            "selected_N_cutoff": int(info.get("N_cutoff")),
            "reported_mkct_elapsed_s": float(info.get("mkct_elapsed_s")),
            "selected_candidate_elapsed_s": float(info.get("mkct_selected_elapsed_s")),
            "sum_history_elapsed_s": float(np.sum(candidate_elapsed_s)),
            "candidate_time_power_law_exponent": candidate_exponent,
            "candidate_time_power_law_prefactor_s": candidate_prefactor,
            "candidate_time_linear_coeff_s": candidate_linear_coeff,
            "candidate_time_power_law_offset_s": candidate_offset,
            "candidate_time_power_law_expression": mixed_power_law_expression(
                "t",
                candidate_prefactor,
                candidate_exponent,
                candidate_linear_coeff,
                candidate_offset,
            ),
            "cumulative_scan_power_law_exponent": cumulative_exponent,
            "cumulative_scan_power_law_prefactor_s": cumulative_prefactor,
            "cumulative_scan_linear_coeff_s": cumulative_linear_coeff,
            "cumulative_scan_power_law_offset_s": cumulative_offset,
            "cumulative_scan_power_law_expression": mixed_power_law_expression(
                "T",
                cumulative_prefactor,
                cumulative_exponent,
                cumulative_linear_coeff,
                cumulative_offset,
            ),
        }
        with output_prefix.with_suffix(".summary.json").open("w") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)

    configure_matplotlib()
    figure, axes = plt.subplots(2, 1, figsize=(3.35, 5.4), constrained_layout=True)
    labels = ("(A)", "(B)")
    y_values = (candidate_elapsed_s, cumulative_elapsed_s)
    exponents = (candidate_exponent, cumulative_exponent)
    prefactors = (candidate_prefactor, cumulative_prefactor)
    linear_coeffs = (candidate_linear_coeff, cumulative_linear_coeff)
    offsets = (candidate_offset, cumulative_offset)
    ylabels = ("Candidate time (s)", "Cumulative scan time (s)")
    colors = ("#0072B2", "#D55E00")
    fit_x_min = max(float(np.nanmin(n_cutoff)), float(args.fit_display_min_cutoff))
    fit_x = np.geomspace(fit_x_min, n_cutoff[valid].max(), 240)
    fit_colors = ("#56B4E9", "#E69F00")
    fit_symbols = ("t", "T")
    for axis, panel_label, y_value, exponent, prefactor, linear_coeff, offset, ylabel, color in zip(
        axes, labels, y_values, exponents, prefactors, linear_coeffs, offsets, ylabels, colors, strict=True
    ):
        fit_color = fit_colors[labels.index(panel_label)]
        fit_symbol = fit_symbols[labels.index(panel_label)]
        axis.loglog(n_cutoff, y_value, "o", ms=3.2, color=color, label="C₁₀H₈ timings")
        axis.loglog(
            fit_x,
            mixed_power_law(fit_x, prefactor, exponent, linear_coeff, offset),
            "--",
            lw=1.15,
            color=fit_color,
            label=mixed_power_law_expression(
                fit_symbol, prefactor, exponent, linear_coeff, offset
            ),
        )
        axis.set_xlabel(r"Iteration cutoff $N$")
        axis.set_ylabel(ylabel)
        axis.grid(True, color="#D0D0D0", linewidth=0.45, alpha=0.55)
        axis.legend(
            loc="upper left",
            handlelength=1.8,
            prop={"family": "DejaVu Serif", "size": 6.5},
        )
        axis.xaxis.set_major_formatter(FuncFormatter(plain_log_formatter))
        axis.yaxis.set_major_formatter(FuncFormatter(plain_log_formatter))
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.text(
            -0.14,
            1.05,
            panel_label,
            transform=axis.transAxes,
            fontweight="bold",
            fontsize=6.5,
            va="top",
            clip_on=False,
        )

    audit_scripts = os.environ.get("NATURE_FIGURE_AUDIT_SCRIPTS")
    if audit_scripts:
        sys.path.insert(0, audit_scripts)
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            figure,
            json_out=f"{output_prefix}.alignment.json",
            overlay_svg=f"{output_prefix}.alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )

    figure.savefig(f"{output_prefix}.png", dpi=args.dpi, bbox_inches="tight")
    figure.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    figure.savefig(f"{output_prefix}.svg", bbox_inches="tight")
    figure.savefig(f"{output_prefix}.tiff", dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)

    print(f"Candidate runtime exponent: {candidate_exponent:.3f}")
    print(f"Cumulative scan exponent: {cumulative_exponent:.3f}")
    if not args.plot_only:
        print(f"Saved {output_prefix}.csv")
        print(f"Saved {output_prefix}.summary.json")
    print(f"Saved {output_prefix}.png/.pdf/.svg/.tiff")


if __name__ == "__main__":
    main()
