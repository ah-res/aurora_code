#!/usr/bin/env python3
"""Plot MKCT cutoff-scan timing and empirical iteration scaling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np


DEFAULT_INFO_JSON = Path(
    "result/electronic_irl_mkct_nqs_molaware_suite/"
    "C10H8_sto3g_10_10_pyscf/electronic_irl_molaware/"
    "C10H8_sto3g_10_10_pyscf_MKCT_NQS_IRL_info.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot MKCT cutoff timing from an *_info.json scan history."
    )
    parser.add_argument(
        "--info-json",
        type=Path,
        default=DEFAULT_INFO_JSON,
        help="MKCT info JSON containing a history list with N_cutoff and elapsed_s.",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=None,
        help="Output prefix. Defaults to *_timing_complexity next to the JSON.",
    )
    parser.add_argument(
        "--fit-min-cutoff",
        type=int,
        default=70,
        help="Small cutoffs are often dominated by overhead; fit N >= this value.",
    )
    return parser.parse_args()


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "lines.linewidth": 1.0,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "legend.frameon": False,
        }
    )


def load_history(path: Path) -> tuple[dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    with path.open() as handle:
        info = json.load(handle)
    history = info.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError(f"No non-empty history list in {path}")

    n_cutoff = np.asarray([row["N_cutoff"] for row in history], dtype=float)
    elapsed_s = np.asarray([row["elapsed_s"] for row in history], dtype=float)
    error = np.asarray([row.get("error", np.nan) for row in history], dtype=float)

    if np.any(~np.isfinite(n_cutoff)) or np.any(~np.isfinite(elapsed_s)):
        raise ValueError(f"Non-finite N_cutoff or elapsed_s in {path}")
    if np.any(n_cutoff <= 0.0) or np.any(elapsed_s <= 0.0):
        raise ValueError(f"N_cutoff and elapsed_s must be positive in {path}")
    if np.any(np.diff(n_cutoff) <= 0.0):
        raise ValueError(f"N_cutoff must increase strictly in {path}")
    return info, n_cutoff, elapsed_s, error


def fit_power_law(
    n_cutoff: np.ndarray, elapsed_s: np.ndarray, fit_min_cutoff: int
) -> tuple[float, float, np.ndarray, np.ndarray]:
    mask = (n_cutoff >= fit_min_cutoff) & np.isfinite(elapsed_s) & (elapsed_s > 0.0)
    if np.count_nonzero(mask) < 3:
        raise ValueError("Need at least three positive timing points for a power-law fit")
    slope, intercept = np.polyfit(np.log(n_cutoff[mask]), np.log(elapsed_s[mask]), 1)
    fit_n = np.linspace(n_cutoff[mask].min(), n_cutoff[mask].max(), 200)
    fit_t = np.exp(intercept) * fit_n**slope
    return float(slope), float(np.exp(intercept)), fit_n, fit_t


def plain_log_formatter(value: float, _position: int) -> str:
    """Avoid tiny exponent glyphs from automatic log-axis mathtext labels."""
    if value <= 0.0:
        return ""
    if 1.0e-3 <= value < 1.0e4:
        return f"{value:g}"
    return f"{value:.0e}"


def default_output_prefix(info_json: Path) -> Path:
    stem = info_json.stem
    if stem.endswith("_info"):
        stem = stem[: -len("_info")]
    return info_json.with_name(f"{stem}_timing_complexity")


def make_plot(
    info_json: Path,
    info: dict[str, object],
    n_cutoff: np.ndarray,
    elapsed_s: np.ndarray,
    error: np.ndarray,
    fit_min_cutoff: int,
    output_prefix: Path,
) -> dict[str, object]:
    exponent, prefactor, fit_n, fit_t = fit_power_law(n_cutoff, elapsed_s, fit_min_cutoff)
    cumulative_s = np.cumsum(elapsed_s)
    finite_error = np.isfinite(error) & (error > 0.0)
    tol = info.get("cutoff_tolerance")
    selected_n = info.get("N_cutoff")

    configure_matplotlib()
    # PRX/Nature-style single-column width: 8.5 cm = 3.35 in.
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(3.35, 4.10),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.15, 1.0, 1.0]},
    )

    blue = "#0072B2"
    orange = "#D55E00"
    purple = "#CC79A7"
    gray = "#4D4D4D"

    axes[0].loglog(
        n_cutoff,
        elapsed_s,
        marker="o",
        markersize=3.0,
        color=blue,
        linewidth=1.0,
        label="Recorded candidate",
    )
    axes[0].loglog(
        fit_n,
        fit_t,
        color=gray,
        linestyle="--",
        linewidth=0.9,
        label=f"Fit: t ∝ N^{exponent:.2f}",
    )
    axes[0].set_ylabel("Candidate time (s)")
    axes[0].legend(loc="upper left", handlelength=2.0)
    axes[0].xaxis.set_major_formatter(FuncFormatter(plain_log_formatter))
    axes[0].yaxis.set_major_formatter(FuncFormatter(plain_log_formatter))
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].text(
        -0.15,
        1.04,
        "a",
        transform=axes[0].transAxes,
        fontweight="bold",
        fontsize=9,
        va="top",
        clip_on=False,
    )

    axes[1].plot(
        n_cutoff,
        cumulative_s,
        marker="o",
        markersize=3.0,
        color=orange,
        linewidth=1.0,
    )
    if selected_n is not None:
        axes[1].axvline(float(selected_n), color=gray, linestyle=":", linewidth=0.8)
    axes[1].set_ylabel("Cumulative time (s)")
    axes[1].text(
        0.02,
        0.94,
        "b",
        transform=axes[1].transAxes,
        fontweight="bold",
        fontsize=9,
        va="top",
    )

    axes[2].semilogy(
        n_cutoff[finite_error],
        error[finite_error],
        marker="o",
        markersize=3.0,
        color=purple,
        linewidth=1.0,
    )
    if isinstance(tol, int | float) and tol > 0.0:
        axes[2].axhline(float(tol), color=gray, linestyle="--", linewidth=0.8)
        axes[2].text(
            0.04,
            float(tol) * 1.22,
            "Target",
            transform=axes[2].get_yaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=6,
            color=gray,
        )
    if selected_n is not None:
        axes[2].axvline(float(selected_n), color=gray, linestyle=":", linewidth=0.8)
    axes[2].set_xlabel("N_cutoff")
    axes[2].set_ylabel("Successive change")
    axes[2].yaxis.set_major_formatter(FuncFormatter(plain_log_formatter))
    axes[2].yaxis.set_minor_formatter(NullFormatter())
    axes[2].text(
        0.02,
        0.94,
        "c",
        transform=axes[2].transAxes,
        fontweight="bold",
        fontsize=9,
        va="top",
    )

    for ax in axes:
        ax.grid(True, color="#D0D0D0", linewidth=0.45, alpha=0.55)
        ax.tick_params(direction="out")

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{output_prefix}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    fig.savefig(f"{output_prefix}.svg", bbox_inches="tight")
    fig.savefig(f"{output_prefix}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "info_json": str(info_json),
        "fit_min_cutoff": fit_min_cutoff,
        "candidate_time_power_law_exponent": exponent,
        "candidate_time_power_law_prefactor_s": prefactor,
        "n_candidates": int(n_cutoff.size),
        "selected_N_cutoff": int(selected_n) if selected_n is not None else None,
        "selected_candidate_elapsed_s": float(info.get("mkct_selected_elapsed_s", elapsed_s[-1])),
        "sum_history_elapsed_s": float(cumulative_s[-1]),
        "reported_mkct_elapsed_s": float(info.get("mkct_elapsed_s", cumulative_s[-1])),
        "backend": info.get("mkct_actual_backend", info.get("mkct_backend")),
        "cutoff_tolerance": tol,
    }
    with output_prefix.with_suffix(".summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    return summary


def main() -> None:
    args = parse_args()
    info_json = args.info_json
    output_prefix = args.output_prefix or default_output_prefix(info_json)
    info, n_cutoff, elapsed_s, error = load_history(info_json)
    summary = make_plot(
        info_json, info, n_cutoff, elapsed_s, error, args.fit_min_cutoff, output_prefix
    )
    print(f"Saved {output_prefix}.png")
    print(f"Saved {output_prefix}.pdf")
    print(f"Saved {output_prefix}.svg")
    print(f"Saved {output_prefix}.tiff")
    print(f"Saved {output_prefix.with_suffix('.summary.json')}")
    print(
        "candidate time scaling: "
        f"t = {summary['candidate_time_power_law_prefactor_s']:.3e} "
        f"* N_cutoff^{summary['candidate_time_power_law_exponent']:.3f} "
        f"for N_cutoff >= {summary['fit_min_cutoff']}"
    )


if __name__ == "__main__":
    main()
