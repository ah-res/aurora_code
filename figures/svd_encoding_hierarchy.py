from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


OUT = Path(__file__).resolve().parent
BASE = OUT / "svd_encoding_hierarchy"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.linewidth": 0.8,
    }
)


COLORS = {
    "ink": "#1f2933",
    "muted": "#6b7280",
    "line": "#9aa5b1",
    "hilbert": "#eef2f6",
    "matrix": "#dbeafe",
    "svd": "#3b82f6",
    "keep": "#16a34a",
    "discard": "#cbd5e1",
    "encode": "#f59e0b",
    "encode_light": "#fff3d6",
}


def rounded_box(ax, xy, width, height, label, fc, ec, lw=1.0, fs=7, weight="normal"):
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.035",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        label,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight=weight,
        color=COLORS["ink"],
        linespacing=1.15,
    )
    return box


def arrow(ax, start, end, color=None, rad=0.0):
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=8,
        linewidth=1.1,
        color=color or COLORS["line"],
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=4,
        shrinkB=4,
    )
    ax.add_patch(arr)
    return arr


def draw_bit_tensor(ax):
    # Layered rectangles suggest the full coefficient tensor without implying a
    # specific molecule size.
    x0, y0 = 0.06, 0.60
    for i in range(5):
        ax.add_patch(
            Rectangle(
                (x0 + i * 0.018, y0 - i * 0.018),
                0.30,
                0.22,
                linewidth=0.8,
                edgecolor=COLORS["line"],
                facecolor=COLORS["hilbert"],
            )
        )
    ax.text(
        x0 + 0.16,
        y0 + 0.12,
        "Full wavefunction\ncoefficient tensor",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        x0 + 0.16,
        y0 + 0.045,
        "psi(n1,n2,...,nN)",
        ha="center",
        va="center",
        fontsize=7,
        color=COLORS["muted"],
    )
    for j, bit in enumerate(["0", "1", "1", "0", "..."]):
        rounded_box(
            ax,
            (x0 + 0.025 + j * 0.050, y0 - 0.085),
            0.042,
            0.045,
            bit,
            "#ffffff",
            COLORS["line"],
            fs=6,
        )
    ax.text(
        x0 + 0.16,
        y0 - 0.115,
        "occupation-string basis",
        ha="center",
        va="center",
        fontsize=6.5,
        color=COLORS["muted"],
    )


def draw_matrix(ax):
    x0, y0 = 0.39, 0.62
    ax.add_patch(
        Rectangle(
            (x0, y0),
            0.24,
            0.20,
            linewidth=0.9,
            edgecolor=COLORS["svd"],
            facecolor=COLORS["matrix"],
        )
    )
    for i in range(1, 4):
        ax.plot([x0 + i * 0.06, x0 + i * 0.06], [y0, y0 + 0.20], color="white", lw=0.8)
    for i in range(1, 4):
        ax.plot([x0, x0 + 0.24], [y0 + i * 0.05, y0 + i * 0.05], color="white", lw=0.8)
    ax.text(
        x0 + 0.12,
        y0 + 0.10,
        "reshape across\na bipartition",
        ha="center",
        va="center",
        fontsize=7,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        x0 + 0.12,
        y0 - 0.045,
        "C_alpha,beta",
        ha="center",
        va="center",
        fontsize=8,
        color=COLORS["svd"],
    )


def draw_svd(ax):
    y = 0.66
    rounded_box(ax, (0.68, y), 0.085, 0.10, "U", "#ffffff", COLORS["svd"], fs=9, weight="bold")
    rounded_box(ax, (0.79, y), 0.085, 0.10, "Sigma", "#ffffff", COLORS["svd"], fs=8, weight="bold")
    rounded_box(ax, (0.90, y), 0.085, 0.10, "V dagger", "#ffffff", COLORS["svd"], fs=7, weight="bold")
    ax.text(
        0.83,
        y - 0.045,
        "local basis rotations + ordered singular weights",
        ha="center",
        va="center",
        fontsize=6.5,
        color=COLORS["muted"],
    )
    for x in [0.775, 0.885]:
        ax.text(x, y + 0.05, "x", ha="center", va="center", fontsize=9, color=COLORS["muted"])


def draw_spectrum(ax):
    x0, y0 = 0.07, 0.20
    bars = [0.16, 0.125, 0.095, 0.066, 0.043, 0.027, 0.018, 0.012]
    for i, h in enumerate(bars):
        color = COLORS["keep"] if i < 4 else COLORS["discard"]
        ax.add_patch(Rectangle((x0 + i * 0.035, y0), 0.022, h, facecolor=color, edgecolor="none"))
    ax.plot([x0 - 0.015, x0 + 0.30], [y0, y0], color=COLORS["ink"], lw=0.8)
    ax.plot([x0 - 0.015, x0 - 0.015], [y0, y0 + 0.18], color=COLORS["ink"], lw=0.8)
    ax.text(x0 + 0.14, y0 + 0.23, "rank selection", ha="center", va="center", fontsize=8, fontweight="bold")
    ax.text(x0 + 0.14, y0 - 0.05, "keep chi dominant channels", ha="center", va="center", fontsize=6.5, color=COLORS["muted"])
    ax.text(x0 + 0.028, y0 + 0.185, "signal", ha="center", va="center", fontsize=6.2, color=COLORS["keep"])
    ax.text(x0 + 0.245, y0 + 0.085, "tail", ha="center", va="center", fontsize=6.2, color=COLORS["muted"])


def draw_recursive_tree(ax):
    nodes = {
        "root": (0.54, 0.37),
        "l1": (0.44, 0.25),
        "r1": (0.64, 0.25),
        "l2": (0.39, 0.12),
        "l3": (0.49, 0.12),
        "r2": (0.59, 0.12),
        "r3": (0.69, 0.12),
    }
    for a, b in [("root", "l1"), ("root", "r1"), ("l1", "l2"), ("l1", "l3"), ("r1", "r2"), ("r1", "r3")]:
        ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]], color=COLORS["line"], lw=1.0)
    for name, (x, y) in nodes.items():
        fc = COLORS["encode_light"] if name == "root" else "#ffffff"
        ec = COLORS["encode"] if name == "root" else COLORS["line"]
        rounded_box(ax, (x - 0.045, y - 0.030), 0.09, 0.06, "SVD", fc, ec, fs=6.5)
    ax.text(0.54, 0.48, "recursive encoding hierarchy", ha="center", va="center", fontsize=8, fontweight="bold")
    ax.text(0.54, 0.045, "smaller blocks; bonds carry retained singular channels", ha="center", va="center", fontsize=6.5, color=COLORS["muted"])


def draw_encoded_state(ax):
    x0, y0 = 0.80, 0.18
    for i in range(5):
        rounded_box(ax, (x0 + i * 0.037, y0), 0.03, 0.12, "", "#ffffff", COLORS["encode"], lw=0.9)
        if i < 4:
            ax.plot([x0 + i * 0.037 + 0.03, x0 + (i + 1) * 0.037], [y0 + 0.06, y0 + 0.06], color=COLORS["keep"], lw=2.0)
    ax.text(x0 + 0.09, y0 + 0.20, "compact NQS input", ha="center", va="center", fontsize=8, fontweight="bold")
    ax.text(x0 + 0.09, y0 - 0.055, "O(N chi^2) structured factors", ha="center", va="center", fontsize=6.5, color=COLORS["muted"])
    ax.text(x0 + 0.09, y0 + 0.060, "MPS-like\ncode", ha="center", va="center", fontsize=6.2, color=COLORS["ink"])


def main():
    fig, ax = plt.subplots(figsize=(7.01, 4.40))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(
        0.06,
        0.955,
        "SVD encoding hierarchy",
        fontsize=12,
        fontweight="bold",
        color=COLORS["ink"],
        ha="left",
        va="top",
    )
    fig.text(
        0.06,
        0.905,
        "A high-dimensional wavefunction is reshaped, factorized, truncated, and recursively encoded into low-rank channels.",
        fontsize=7.4,
        color=COLORS["muted"],
        ha="left",
        va="top",
    )

    draw_bit_tensor(ax)
    draw_matrix(ax)
    draw_svd(ax)
    draw_spectrum(ax)
    draw_recursive_tree(ax)
    draw_encoded_state(ax)

    arrow(ax, (0.33, 0.71), (0.39, 0.71))
    arrow(ax, (0.63, 0.71), (0.68, 0.71))
    arrow(ax, (0.31, 0.28), (0.49, 0.36), color=COLORS["keep"], rad=-0.20)
    arrow(ax, (0.72, 0.21), (0.80, 0.24), color=COLORS["encode"])

    fig.savefig(BASE.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(BASE.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(BASE.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(BASE.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


if __name__ == "__main__":
    main()
