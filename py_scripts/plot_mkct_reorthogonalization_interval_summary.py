"""Plot the MKCT reorthogonalization benchmark summary for PRX-style output."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys

import matplotlib as mpl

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
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import pandas as pd


SUPERSCRIPT_TRANSLATION = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def format_power_of_ten(value: float, _position: float) -> str:
    if value <= 0:
        return ""
    exponent = int(round(math.log10(value)))
    if not math.isclose(value, 10.0**exponent, rel_tol=1e-10):
        return ""
    return "10" + str(exponent).translate(SUPERSCRIPT_TRANSLATION)


def keep_log_ticks_at_full_size(ax: plt.Axes) -> None:
    ax.yaxis.set_major_formatter(FuncFormatter(format_power_of_ten))
    for label in ax.get_yticklabels():
        label.set_fontfamily("DejaVu Serif")


def save_pub_py(fig: plt.Figure, filename: Path) -> None:
    fig.savefig(f"{filename}.svg", bbox_inches="tight")
    fig.savefig(f"{filename}.pdf", bbox_inches="tight")
    fig.savefig(f"{filename}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{filename}.tiff", dpi=600, bbox_inches="tight")


def load_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["reorthogonalize"] = df["reorthogonalize"].astype(int)
    df["cutoff"] = df["cutoff"].astype(int)
    numeric_cols = [
        "elapsed_seconds",
        "spectrum_mae_vs_interval_1",
        "spectrum_max_abs_vs_interval_1",
        "peak_eV",
        "peak_intensity",
        "max_orthogonality_loss",
        "mean_directional_orthogonality_loss",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col])
    return df


def format_interval_ticks(ax: plt.Axes, values: list[int]) -> None:
    ax.set_xscale("log")
    ax.set_xticks(values)
    ax.set_xticklabels([str(v) for v in values])
    ax.set_xlim(min(values) * 0.9, max(values) * 1.1)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.16,
        1.04,
        label,
        transform=ax.transAxes,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def line_plot_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    intervals: list[int],
    molecule_order: list[str],
    palette: dict[str, str],
    metric: str,
    ylabel: str,
    yscale: str = "linear",
    drop_nonpositive: bool = False,
    show_legend: bool = True,
) -> None:
    default_colors = plt.get_cmap("tab10").colors
    for idx, name in enumerate(molecule_order):
        sub = df[df["data_name"] == name].sort_values("reorthogonalize")
        if sub.empty:
            continue
        if drop_nonpositive:
            sub = sub[sub[metric] > 0]
        color = palette.get(name, default_colors[idx % len(default_colors)])
        ax.plot(
            sub["reorthogonalize"],
            sub[metric],
            marker="o",
            ms=4.8,
            lw=1.6,
            color=color,
            label=name.replace("_sto3g_8_7_pyscf", "").replace("_sto3g_10_8_pyscf", ""),
        )
    format_interval_ticks(ax, intervals)
    if yscale == "log":
        ax.set_yscale("log")
        keep_log_ticks_at_full_size(ax)
    ax.set_xlabel("Reorthogonalization interval")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", axis="both", linewidth=0.4, alpha=0.25)
    if show_legend:
        ax.legend(loc="best")


def orthogonality_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    intervals: list[int],
    molecule_order: list[str],
    palette: dict[str, str],
    *,
    legend_mode: str = "inside",
) -> None:
    default_colors = plt.get_cmap("tab10").colors
    molecule_handles = []
    metric_specs = [
        ("max_orthogonality_loss", "Max orthogonality loss", "-"),
        ("mean_directional_orthogonality_loss", "Mean directional orthogonality loss", "--"),
    ]
    for idx, name in enumerate(molecule_order):
        sub = df[df["data_name"] == name].sort_values("reorthogonalize")
        if sub.empty:
            continue
        color = palette.get(name, default_colors[idx % len(default_colors)])
        molecule_handles.append(Line2D([0], [0], color=color, lw=1.6, marker="o", ms=4.8, label=name.replace("_sto3g_8_7_pyscf", "").replace("_sto3g_10_8_pyscf", "")))
        for metric, metric_label, linestyle in metric_specs:
            ax.plot(
                sub["reorthogonalize"],
                sub[metric],
                marker="o",
                ms=4.8,
                lw=1.6,
                linestyle=linestyle,
                color=color,
                label=f"{name.replace('_sto3g_8_7_pyscf', '').replace('_sto3g_10_8_pyscf', '')} {metric_label}",
            )
    format_interval_ticks(ax, intervals)
    ax.set_yscale("log")
    keep_log_ticks_at_full_size(ax)
    ax.set_xlabel("Reorthogonalization interval")
    ax.set_ylabel("Orthogonality loss")
    ax.grid(True, which="both", axis="both", linewidth=0.4, alpha=0.25)
    metric_handles = [
        Line2D([0], [0], color="black", lw=1.6, linestyle="-", label="Max orthogonality loss"),
        Line2D([0], [0], color="black", lw=1.6, linestyle="--", label="Mean directional orthogonality loss"),
    ]
    if legend_mode in {"bottom", "standalone_bottom"}:
        molecule_y = -0.24 if legend_mode == "bottom" else -0.34
        metric_y = -0.24 if legend_mode == "bottom" else -0.58
        legend_molecules = ax.legend(
            handles=molecule_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, molecule_y),
            ncol=2,
            borderaxespad=0.0,
        )
        ax.add_artist(legend_molecules)
        ax.legend(
            handles=metric_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, metric_y),
            borderaxespad=0.0,
        )
    elif legend_mode == "inside":
        legend_molecules = ax.legend(handles=molecule_handles, loc="upper left")
        ax.add_artist(legend_molecules)
        ax.legend(handles=metric_handles, loc="lower left")


def standalone_legend(
    molecule_order: list[str],
    palette: dict[str, str],
) -> plt.Figure:
    molecule_labels = {
        "NH3_sto3g_8_7_pyscf": "NH₃",
        "N2_sto3g_10_8_pyscf": "N₂",
    }
    molecule_handles = [
        Line2D(
            [0],
            [0],
            color=palette[name],
            lw=1.6,
            marker="o",
            ms=4.8,
            label=molecule_labels.get(
                name,
                name.replace("_sto3g_8_7_pyscf", "").replace("_sto3g_10_8_pyscf", ""),
            ),
        )
        for name in molecule_order
    ]
    metric_handles = [
        Line2D([0], [0], color="black", lw=1.6, linestyle="-", label="Max orthogonality loss"),
        Line2D(
            [0],
            [0],
            color="black",
            lw=1.6,
            linestyle="--",
            label="Mean directional orthogonality loss",
        ),
    ]
    fig = plt.figure(figsize=(3.4, 0.62))
    molecule_legend = fig.legend(
        handles=molecule_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.6,
    )
    for text in molecule_legend.get_texts():
        text.set_fontfamily("DejaVu Serif")
    fig.legend(
        handles=metric_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=1,
        frameon=False,
        handlelength=1.8,
        labelspacing=0.35,
    )
    return fig


def combined_stack(
    df: pd.DataFrame,
    intervals: list[int],
    molecule_order: list[str],
    palette: dict[str, str],
    output_stem: Path,
) -> None:
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(3.4, 5.6),
        sharex=True,
        gridspec_kw={"hspace": 0.0, "height_ratios": (1.0, 1.0, 1.12)},
    )

    line_plot_panel(
        axes[0],
        df,
        intervals,
        molecule_order,
        palette,
        "elapsed_seconds",
        "Elapsed time (s)",
        show_legend=False,
    )
    line_plot_panel(
        axes[1],
        df,
        intervals,
        molecule_order,
        palette,
        "spectrum_mae_vs_interval_1",
        "Spectrum MAE vs interval 1",
        "log",
        drop_nonpositive=True,
        show_legend=False,
    )
    orthogonality_panel(
        axes[2],
        df,
        intervals,
        molecule_order,
        palette,
        legend_mode="none",
    )

    for axis, label in zip(axes, ("(A)", "(B)", "(C)"), strict=True):
        axis.text(
            -0.17,
            0.96,
            label,
            transform=axis.transAxes,
            fontweight="bold",
            va="top",
            ha="left",
            clip_on=False,
        )
        axis.spines["left"].set_visible(True)
        axis.spines["right"].set_visible(True)
        axis.spines["bottom"].set_visible(True)
        axis.tick_params(axis="y", right=False)
    axes[0].spines["top"].set_visible(True)
    axes[1].spines["top"].set_visible(False)
    axes[2].spines["top"].set_visible(False)
    for axis in axes[:-1]:
        axis.set_xlabel("")
        axis.tick_params(axis="x", which="both", labelbottom=False)

    molecule_labels = {
        "NH3_sto3g_8_7_pyscf": "NH₃",
        "N2_sto3g_10_8_pyscf": "N₂",
    }
    molecule_handles = [
        Line2D(
            [0],
            [0],
            color=palette[name],
            lw=1.6,
            marker="o",
            ms=4.8,
            label=molecule_labels.get(name, name),
        )
        for name in molecule_order
    ]
    metric_handles = [
        Line2D([0], [0], color="black", lw=1.6, linestyle="-", label="Max orthogonality loss"),
        Line2D(
            [0],
            [0],
            color="black",
            lw=1.6,
            linestyle="--",
            label="Mean directional orthogonality loss",
        ),
    ]
    molecule_legend = fig.legend(
        handles=molecule_handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.972),
        ncol=2,
        handlelength=1.8,
        columnspacing=1.5,
    )
    for text in molecule_legend.get_texts():
        text.set_fontfamily("DejaVu Serif")
    fig.legend(
        handles=metric_handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.932),
        ncol=1,
        handlelength=1.8,
        labelspacing=0.18,
    )
    fig.subplots_adjust(left=0.20, right=0.98, top=0.845, bottom=0.085, hspace=0.0)

    # Keep the panel frames connected while moving the two adjacent logarithmic
    # tick labels into their respective panels so they do not crowd each other.
    axes[1].get_yticklabels()[0].set_verticalalignment("bottom")
    axes[2].get_yticklabels()[-1].set_verticalalignment("top")

    audit_scripts = os.environ.get("NATURE_FIGURE_AUDIT_SCRIPTS")
    if audit_scripts:
        sys.path.insert(0, audit_scripts)
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            fig,
            json_out=str(output_stem) + ".alignment.json",
            overlay_svg=str(output_stem) + ".alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )

    save_pub_py(fig, output_stem)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    input_csv = repo_root / "py_scripts" / "result" / "mkct_reorthogonalization_interval" / "summary.csv"
    output_dir = repo_root / "py_scripts" / "result" / "mkct_reorthogonalization_interval"
    caption_path = output_dir / "reortho_figure1.caption.txt"

    df = load_summary(input_csv)
    df = df[df["data_name"] != "H2O_sto3g_8_6_pyscf"].copy()
    df = df[df["reorthogonalize"] != 0].copy()
    df = df.sort_values(["data_name", "reorthogonalize"])
    if df.empty:
        raise ValueError("No rows left after filtering H2O and reorthogonalize=0.")

    intervals = sorted(df["reorthogonalize"].unique().tolist())
    molecule_order = [
        name
        for name in ["NH3_sto3g_8_7_pyscf", "N2_sto3g_10_8_pyscf"]
        if name in set(df["data_name"])
    ]
    if not molecule_order:
        molecule_order = sorted(df["data_name"].unique().tolist())

    palette = {
        "NH3_sto3g_8_7_pyscf": "#0072B2",
        "N2_sto3g_10_8_pyscf": "#D55E00",
    }

    panel_specs = [
        ("(A)", "elapsed_seconds", "Elapsed time (s)", "linear", "panel_a"),
        ("(B)", "spectrum_mae_vs_interval_1", "Spectrum MAE vs interval 1", "log", "panel_b"),
    ]
    for panel_label, metric, ylabel, yscale, stem in panel_specs:
        fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
        line_plot_panel(
            ax,
            df,
            intervals,
            molecule_order,
            palette,
            metric,
            ylabel,
            yscale,
            drop_nonpositive=(metric == "spectrum_mae_vs_interval_1"),
            show_legend=False,
        )
        add_panel_label(ax, panel_label)
        save_pub_py(fig, output_dir / stem)
        save_pub_py(fig, output_dir / f"reortho_{stem}")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
    orthogonality_panel(ax, df, intervals, molecule_order, palette, legend_mode="none")
    add_panel_label(ax, "(C)")
    save_pub_py(fig, output_dir / "panel_c")
    save_pub_py(fig, output_dir / "reortho_panel_c")
    plt.close(fig)

    legend_fig = standalone_legend(molecule_order, palette)
    save_pub_py(legend_fig, output_dir / "reortho_legend")
    plt.close(legend_fig)

    combined_stack(
        df,
        intervals,
        molecule_order,
        palette,
        output_dir / "reortho_combined_stack",
    )

    caption = (
        "Figure 1. MKCT reorthogonalization-interval benchmark for NH3 and N2, with H2O and the disabled reorthogonalization case excluded. "
        "(A) Elapsed time as a function of the reorthogonalization interval. "
        "(B) Mean absolute spectrum deviation relative to interval 1 on a logarithmic scale. "
        "The interval-1 reference point is exactly zero by definition and is omitted from the log plot. "
        "(C) Maximum orthogonality loss and mean directional orthogonality loss versus reorthogonalization interval on a logarithmic scale. "
        "Curves and symbols distinguish NH3 and N2 in panels (A) and (B); in panel (C), line style distinguishes the two orthogonality-loss metrics. "
        "The figure uses a colorblind-safe palette and is exported as one connected three-panel stack."
    )
    caption_path.write_text(caption + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
