"""Plot the MKCT reorthogonalization benchmark summary for PRX-style output."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


def save_pub_py(fig: plt.Figure, filename: Path, dpi: int = 600) -> None:
    fig.savefig(f"{filename}.png", dpi=dpi, bbox_inches="tight")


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
    ax.set_xlabel("Reorthogonalization interval")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", axis="both", linewidth=0.4, alpha=0.25)
    if show_legend:
        ax.legend(loc="best", title="Molecule")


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
            title="Molecule",
        )
        ax.add_artist(legend_molecules)
        ax.legend(
            handles=metric_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, metric_y),
            borderaxespad=0.0,
            title="Metric",
        )
    else:
        legend_molecules = ax.legend(handles=molecule_handles, loc="upper left", title="Molecule")
        ax.add_artist(legend_molecules)
        ax.legend(handles=metric_handles, loc="lower left", title="Metric")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    input_csv = repo_root / "py_scripts" / "result" / "mkct_reorthogonalization_interval" / "summary.csv"
    output_dir = repo_root / "py_scripts" / "result" / "mkct_reorthogonalization_interval"
    combined_base = output_dir / "summary_subplots"
    caption_path = combined_base.with_suffix(".caption.txt")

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
        ("a", "elapsed_seconds", "Elapsed time (s)", "linear", "panel_a"),
        ("b", "spectrum_mae_vs_interval_1", "Spectrum MAE vs interval 1", "log", "panel_b"),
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
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 4.1), constrained_layout=False)
    orthogonality_panel(ax, df, intervals, molecule_order, palette, legend_mode="standalone_bottom")
    fig.subplots_adjust(bottom=0.33)
    add_panel_label(ax, "c")
    save_pub_py(fig, output_dir / "panel_c")
    plt.close(fig)

    fig = plt.figure(figsize=(7.8, 5.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_blank = fig.add_subplot(gs[1, 1])
    ax_blank.axis("off")

    line_plot_panel(
        ax_a,
        df,
        intervals,
        molecule_order,
        palette,
        "elapsed_seconds",
        "Elapsed time (s)",
        "linear",
        show_legend=False,
    )
    line_plot_panel(
        ax_b,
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
    orthogonality_panel(ax_c, df, intervals, molecule_order, palette, legend_mode="bottom")

    add_panel_label(ax_a, "a")
    add_panel_label(ax_b, "b")
    add_panel_label(ax_c, "c")

    save_pub_py(fig, combined_base)

    caption = (
        "Figure 1. MKCT reorthogonalization-interval benchmark for NH3 and N2, with H2O and the disabled reorthogonalization case excluded. "
        "(a) Elapsed time as a function of the reorthogonalization interval. "
        "(b) Mean absolute spectrum deviation relative to interval 1 on a logarithmic scale. "
        "The interval-1 reference point is exactly zero by definition and is omitted from the log plot. "
        "(c) Maximum orthogonality loss and mean directional orthogonality loss versus reorthogonalization interval on a logarithmic scale. "
        "Curves and symbols distinguish NH3 and N2 in panels (a) and (b); in panel (c), line style distinguishes the two orthogonality-loss metrics. "
        "The figure uses a colorblind-safe palette and was exported as a single multi-panel file together with individual panel files for layout reuse."
    )
    caption_path.write_text(caption + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
