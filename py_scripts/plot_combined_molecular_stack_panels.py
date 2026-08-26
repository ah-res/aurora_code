#!/usr/bin/env python3
"""Combine final-production and molecule-aware IRL spectra as panels a and b."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

import plot_electronic_irl_suite as irl_plot
import plot_final_production_molecular_stack as final_plot


DEFAULT_FINAL_PANEL_MOLECULES = ("H2_1", "H2_2", "H2O", "NH3", "N2", "H2S", "C6H6", "C10H8")
DEFAULT_IRL_PANEL_MOLECULES = ("N2", "H2O")
ANNOTATION_FONT_SIZE = 6.4
ANNOTATION_LINE_SPACING = 1.22


def configure_matplotlib() -> None:
    # Keep the combined-panel script auditable even though it shares styling
    # with the standalone final-production stack plot.
    mpl.rcParams.update(
        {
            "axes.linewidth": 0.85,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "mathtext.fontset": "dejavuserif",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a two-panel molecular stack figure from existing spectra."
    )
    parser.add_argument(
        "--final-root",
        type=Path,
        default=Path("result/final_production_suite_tight_electroniconly"),
        help="Root containing final-production FCI and MKCT-NQS spectra.",
    )
    parser.add_argument(
        "--irl-root",
        type=Path,
        default=Path("result/electronic_irl_mkct_nqs_molaware_suite"),
        help="Root containing molecule-aware electronic IRL spectra.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/electronic_irl_mkct_nqs_molaware_suite/molecular_stack"),
        help="Directory for combined figure exports.",
    )
    parser.add_argument(
        "--prefix",
        default="combined_final_production_and_molaware_irl_panels",
    )
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--width-cm", type=float, default=irl_plot.DEFAULT_STACK_WIDTH_CM)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--final-panel-molecules",
        nargs="*",
        default=DEFAULT_FINAL_PANEL_MOLECULES,
        help="Base molecule names to keep in panel a, preserving electron-count order.",
    )
    parser.add_argument(
        "--irl-panel-molecules",
        nargs="*",
        default=DEFAULT_IRL_PANEL_MOLECULES,
        help="Base molecule names to keep in panel b, preserving electron-count order.",
    )
    return parser.parse_args()


def annotate_panel(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.12,
        1.02,
        label,
        transform=axis.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def draw_final_panel(axis: plt.Axes, items: list[final_plot.SpectrumSet], xlim: float) -> None:
    row_gap = 1.3
    amplitude = 0.7
    methods = ("MKCT-NQS-IRL", "MKCT-NQS", "FCI")
    styles = {
        "FCI": {"color": "#333333", "lw": 0.68, "ls": "--", "alpha": 0.92, "zorder": 8},
        "FCI-over-IRL": {"color": "#222222", "lw": 0.72, "ls": "--", "alpha": 0.95, "zorder": 8},
        "MKCT-NQS": {"color": "#D55E00", "lw": 1.02, "ls": "--", "zorder": 5},
        "MKCT-NQS-IRL": {"color": "#009E73", "lw": 0.74, "ls": "-", "alpha": 0.88, "zorder": 6},
    }
    yticks = []
    ylabels = []
    for row_index, item in enumerate(items):
        y0 = (len(items) - 1 - row_index) * row_gap
        yticks.append(y0)
        ylabels.append(item.label)
        axis.axhline(y0, color="#e6e6e6", lw=0.35, zorder=0)
        curves = final_plot.normalized_curves(item, xlim)
        for method in final_plot.DRAW_METHOD_ORDER:
            if method not in methods or method not in curves:
                continue
            if method == "FCI" and "MKCT-NQS-IRL" in curves:
                continue
            energy, intensity = curves[method]
            axis.plot(energy, y0 + amplitude * intensity, label=method, **styles[method])
        if "MKCT-NQS-IRL" in curves and "FCI" in curves:
            energy, intensity = curves["FCI"]
            axis.plot(energy, y0 + amplitude * intensity, label="FCI", **styles["FCI-over-IRL"])
        annotation = []
        if item.total_electrons is not None:
            annotation.append(rf"$N_e={item.total_electrons}$")
        mae_labels = final_plot.fci_mae_labels(curves, methods)
        annotation.extend(mae_labels)
        if annotation:
            axis.text(
                xlim * 0.72,
                y0 + row_gap * 0.62,
                "\n".join(annotation),
                color="#5a5a5a",
                fontsize=ANNOTATION_FONT_SIZE,
                va="top",
                linespacing=ANNOTATION_LINE_SPACING,
            )
    axis.set_xlim(0.0, xlim)
    axis.set_ylim(-0.05, (len(items) - 1) * row_gap + row_gap * 0.72)
    axis.set_yticks(yticks)
    axis.set_yticklabels(ylabels)


def draw_irl_panel(axis: plt.Axes, items: list[irl_plot.SpectrumSet], xlim: float) -> None:
    row_gap = 1.20
    amplitude = 0.70
    styles = {
        "FCI": {"color": "#222222", "lw": 0.72, "ls": "--", "alpha": 0.95, "zorder": 7},
        "MKCT-NQS-IRL": {"color": "#009E73", "lw": 1.02, "ls": "-", "alpha": 0.88, "zorder": 6},
    }
    yticks = []
    ylabels = []
    for row_index, item in enumerate(items):
        y0 = (len(items) - 1 - row_index) * row_gap
        yticks.append(y0)
        ylabels.append(item.label)
        axis.axhline(y0, color="#e6e6e6", lw=0.35, zorder=0)
        curves = {}
        for method in ("MKCT-NQS-IRL", "FCI"):
            path = item.spectra.get(method)
            if path is None:
                continue
            energy, intensity = irl_plot.read_spectrum(path)
            energy, intensity = irl_plot.normalize_curve(energy, intensity, xlim)
            curves[method] = (energy, intensity)
            axis.plot(energy, y0 + amplitude * intensity, label=method, **styles[method])
        annotation = []
        if item.total_electrons is not None:
            annotation.append(rf"$N_e={item.total_electrons}$")
        if "FCI" in curves and "MKCT-NQS-IRL" in curves:
            mae = irl_plot.curve_mae(curves["FCI"], curves["MKCT-NQS-IRL"])
            peak_delta = irl_plot.peak_delta_ev(curves["FCI"], curves["MKCT-NQS-IRL"])
            if (
                mae is not None
                and peak_delta is not None
            ):
                annotation.append(rf"$\mathrm{{MAE}}={mae:.3f}$")
                annotation.append(rf"pk $\Delta$ E={peak_delta:+.2f} eV")
        if annotation:
            axis.text(
                xlim * 0.73,
                y0 + amplitude * 1.00,
                "\n".join(annotation),
                color="#5a5a5a",
                fontsize=ANNOTATION_FONT_SIZE,
                va="top",
                linespacing=ANNOTATION_LINE_SPACING,
            )
    axis.set_xlim(0.0, xlim)
    axis.set_ylim(-0.05, (len(items) - 1) * row_gap + amplitude + 0.08)
    axis.set_yticks(yticks)
    axis.set_yticklabels(ylabels)


def style_axis(axis: plt.Axes, show_xlabel: bool) -> None:
    axis.set_ylabel("")
    axis.tick_params(axis="y", length=0)
    axis.tick_params(axis="x", length=3.5)
    axis.grid(False)
    if show_xlabel:
        axis.set_xlabel("Energy (eV)")
    else:
        axis.set_xlabel("")
        axis.tick_params(labelbottom=False)


def keep_molecules(items: list, molecules: tuple[str, ...]) -> list:
    keep = set(molecules)
    return [item for item in items if final_plot.base_molecule(item.data_name).removesuffix("_IRL") in keep]


def main() -> None:
    args = parse_args()
    configure_matplotlib()

    final_items = final_plot.collect_sets(
        args.final_root,
        "old",
        False,
        ("C2", "O2"),
        False,
        args.irl_root,
        ("FCI", "MKCT-NQS", "MKCT-NQS-IRL"),
        "electronic_irl_molaware",
        ("C6H6", "C10H8"),
    )
    final_items = keep_molecules(final_items, tuple(args.final_panel_molecules))
    irl_items = irl_plot.collect_sets(
        args.irl_root,
        args.final_root,
        run_label="electronic_irl_molaware",
        include_molecules=set(args.irl_panel_molecules),
    )
    if not final_items:
        raise RuntimeError("No final-production spectra were found.")
    if not irl_items:
        raise RuntimeError("No molecule-aware IRL spectra were found.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    height_cm = max(19.6, 1.52 * len(final_items) + 1.30 * len(irl_items) + 4.8)
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(args.width_cm / 2.54, height_cm / 2.54),
        gridspec_kw={"height_ratios": [len(final_items), max(1.3, len(irl_items) * 0.95)]},
    )
    draw_final_panel(axes[0], final_items, args.xlim)
    draw_irl_panel(axes[1], irl_items, args.xlim)
    annotate_panel(axes[0], "a")
    annotate_panel(axes[1], "b")
    style_axis(axes[0], show_xlabel=False)
    style_axis(axes[1], show_xlabel=True)

    handles, labels = [], []
    for axis in axes:
        axis_handles, axis_labels = axis.get_legend_handles_labels()
        for handle, label in zip(axis_handles, axis_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    order = [label for label in ("MKCT-NQS-IRL", "MKCT-NQS", "FCI") if label in labels]
    figure.legend(
        [handles[labels.index(label)] for label in order],
        order,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.996),
        borderaxespad=0.0,
        handlelength=1.7,
        columnspacing=0.85,
        labelspacing=0.25,
        ncol=len(order),
        frameon=False,
    )
    figure.tight_layout(pad=0.18, rect=(0.0, 0.0, 1.0, 0.955), h_pad=0.45)

    base = args.output_dir / args.prefix
    figure.savefig(f"{base}.png", dpi=args.dpi, bbox_inches="tight")
    figure.savefig(f"{base}.pdf", bbox_inches="tight")
    figure.savefig(f"{base}.svg", bbox_inches="tight")
    figure.savefig(f"{base}.tiff", dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"Panel a datasets: {len(final_items)}")
    print(f"Panel b datasets: {len(irl_items)}")
    print(f"Figure prefix: {base}")


if __name__ == "__main__":
    main()
