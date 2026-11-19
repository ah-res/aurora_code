from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HISTORY_PATH = (
    ROOT
    / "result/molaware_irl_mkct_nqs_elph_suite/hr_0p01/NH3_sto3g_8_7_pyscf/encoders"
    / "NH3_sto3g_8_7_pyscf_svd_encoders_f8_r4_m10_hrrel0p01_m2_3_5.csv"
)
OUT_DIR = ROOT / "result/nh3_svd_macroiteration_convergence"
OUT_STEM = OUT_DIR / "NH3_svd_macroiteration_convergence"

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


def read_history(path: Path) -> np.ndarray:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8")
    if data.dtype.names is None:
        raise ValueError(f"CSV has no header: {path}")
    if data.ndim == 0:
        data = np.asarray([tuple(data.tolist())], dtype=data.dtype)
    return data


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 6.5,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.72,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
            "legend.frameon": False,
            "savefig.dpi": 600,
        }
    )


def log_safe(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite_positive = values[np.isfinite(values) & (values > 0.0)]
    if finite_positive.size == 0:
        return np.full(values.shape, 1e-16, dtype=float)
    floor = float(np.min(finite_positive)) * 0.1
    safe = values.copy()
    safe[~np.isfinite(safe) | (safe <= 0.0)] = floor
    return safe


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()
    history = read_history(HISTORY_PATH)

    macro = np.asarray(history["macroiteration"], dtype=int)
    energy = np.asarray(history["energy"], dtype=float)
    energy_delta = energy - float(energy[-1])
    energy_change = np.asarray(history["energy_change"], dtype=float)
    projector_change = np.asarray(history["projector_change"], dtype=float)
    aligned_change = np.asarray(history["dC_aligned"], dtype=float)
    min_overlap = np.asarray(history["min_subspace_overlap"], dtype=float)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(3.35, 3.95),
        sharex=True,
        gridspec_kw={"height_ratios": (1.0, 1.15), "hspace": 0.12},
    )

    ax = axes[0]
    ax.plot(macro, energy_delta, color="#2A8C5D", marker="o", ms=3.0, lw=1.0)
    ax.text(
        -0.14,
        1.05,
        "(A)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        fontweight="bold",
        clip_on=False,
    )
    ax.set_ylabel("ΔEnergy (Eh)")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.tick_params(direction="out", length=2.4, width=0.62, pad=2)

    ax = axes[1]
    ax.plot(
        macro,
        log_safe(energy_change),
        color="#D27D2D",
        marker="o",
        ms=3.0,
        lw=0.95,
        label="Energy change",
    )
    ax.plot(
        macro,
        log_safe(projector_change),
        color="#3F6FB5",
        marker="s",
        ms=2.9,
        lw=0.95,
        label="Projector change",
    )
    ax.plot(
        macro,
        log_safe(aligned_change),
        color="#7B5EA7",
        marker="^",
        ms=3.1,
        lw=0.95,
        label="Encoder change",
    )
    ax2 = ax.twinx()
    ax2.plot(
        macro,
        min_overlap,
        color="0.35",
        marker="D",
        ms=2.8,
        lw=0.9,
        ls="--",
        label="Min overlap",
    )
    ax.text(
        -0.14,
        1.05,
        "(B)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        fontweight="bold",
        clip_on=False,
    )
    ax.set_yscale("log")
    keep_log_ticks_at_full_size(ax)
    ax.set_ylabel("Change metric")
    ax2.set_ylabel("Overlap")
    ax2.set_ylim(0.0, 1.03)
    ax.set_xlabel("Macroiteration")
    ax.set_xticks(macro)
    ax.tick_params(direction="out", length=2.4, width=0.62, pad=2)
    ax2.tick_params(direction="out", length=2.2, width=0.58, pad=2, labelsize=6.5)

    lines = ax.get_lines() + ax2.get_lines()
    labels = [line.get_label() for line in lines]
    ax.legend(
        lines,
        labels,
        loc="center right",
        bbox_to_anchor=(0.985, 0.44),
        fontsize=6.5,
        handlelength=2.2,
        labelspacing=0.45,
        borderaxespad=0.2,
    )

    fig.subplots_adjust(left=0.17, right=0.86, top=0.98, bottom=0.12)

    audit_scripts = os.environ.get("NATURE_FIGURE_AUDIT_SCRIPTS")
    if audit_scripts:
        sys.path.insert(0, audit_scripts)
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            fig,
            json_out=str(OUT_STEM) + ".alignment.json",
            overlay_svg=str(OUT_STEM) + ".alignment.svg",
            exclude_axes=[ax2],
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

    summary = {
        "input_history_csv": str(HISTORY_PATH.relative_to(ROOT)),
        "output_stem": str(OUT_STEM.relative_to(ROOT)),
        "macroiterations": [int(value) for value in macro],
        "energy_eh": [float(value) for value in energy],
        "energy_relative_to_final_eh": [float(value) for value in energy_delta],
        "energy_change": [float(value) for value in energy_change],
        "projector_change": [float(value) for value in projector_change],
        "aligned_change": [float(value) for value in aligned_change],
        "min_subspace_overlap": [float(value) for value in min_overlap],
    }
    OUT_STEM.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
