"""Static UCMC reproduction attempt for Fig. 2 of UCMC.pdf.

This script is intentionally self-contained and does not import or modify the
project's production UCMC/MKCT code.  It implements the manuscript's
three-Gaussian density example, maps raw moments to Chebyshev/unit-circle
moments, continues the tail with the stated Prony idea, and reconstructs a
density from the continued Chebyshev moments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from math import comb

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


OUT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class GaussianPeak:
    weight: float
    mean: float
    sigma: float


PEAKS = (
    GaussianPeak(0.3, -4.8, 0.35),
    GaussianPeak(0.2, 2.5, 0.45),
    GaussianPeak(0.5, 0.0, 0.25),
)

# The manuscript states that a center and scale are chosen, but it does not
# provide numeric values for Fig. 2.  This interval covers all three peaks with
# several standard deviations while keeping |y| < 1 on the plotted range.
X_CENTER = -1.0
X_SCALE = 6.0
CONTINUED_MOMENTS = 180


def normal_raw_moment(mean: float, sigma: float, order: int) -> float:
    """Return E[X**order] for X ~ Normal(mean, sigma)."""
    value = 0.0
    for k in range(0, order + 1, 2):
        if k == 0:
            even_moment = 1.0
        else:
            even_moment = np.prod(np.arange(1, k, 2)) * sigma**k
        value += comb(order, k) * mean ** (order - k) * even_moment
    return float(value)


def mixture_raw_moments(max_order: int) -> np.ndarray:
    moments = np.zeros(max_order + 1, dtype=float)
    for order in range(max_order + 1):
        moments[order] = sum(
            peak.weight * normal_raw_moment(peak.mean, peak.sigma, order)
            for peak in PEAKS
        )
    return moments


def exact_density(x_grid: np.ndarray) -> np.ndarray:
    density = np.zeros_like(x_grid, dtype=float)
    for peak in PEAKS:
        z = (x_grid - peak.mean) / peak.sigma
        density += (
            peak.weight
            * np.exp(-0.5 * z**2)
            / (peak.sigma * np.sqrt(2.0 * np.pi))
        )
    return density


def chebyshev_coefficients(count: int) -> list[np.ndarray]:
    """Power-basis coefficients of T_0 through T_{count-1}."""
    coefficients = [np.array([1.0])]
    if count == 1:
        return coefficients
    coefficients.append(np.array([0.0, 1.0]))
    for _ in range(2, count):
        shifted = np.pad(2.0 * coefficients[-1], (1, 0))
        previous = np.pad(
            coefficients[-2],
            (0, shifted.size - coefficients[-2].size),
        )
        coefficients.append(shifted - previous)
    return coefficients


def raw_to_unit_circle(raw: np.ndarray, center: float, scale: float) -> np.ndarray:
    """Map raw moments mu_n to q_n=<T_n((x-center)/scale)>."""
    coefficients = chebyshev_coefficients(raw.size)
    q = np.zeros(raw.size, dtype=float)
    for order, coeff in enumerate(coefficients):
        total = 0.0
        for y_power, cheb_coeff in enumerate(coeff):
            shifted = 0.0
            for raw_power in range(y_power + 1):
                shifted += (
                    comb(y_power, raw_power)
                    * (-center) ** (y_power - raw_power)
                    * raw[raw_power]
                )
            total += cheb_coeff * shifted / scale**y_power
        q[order] = total
    return q


def continue_prony(known: np.ndarray, total_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Continue bounded moments with the manuscript's tail Prony idea."""
    known = np.asarray(known, dtype=np.complex128).reshape(-1)
    highest = known.size - 1
    order = max(1, min(8, highest // 3))
    start = highest - 2 * order
    tail = known[start:highest + 1]

    hankel = np.empty((order + 1, order + 1), dtype=np.complex128)
    for row in range(order + 1):
        hankel[row] = tail[row:row + order + 1]

    _, _, vh = np.linalg.svd(hankel)
    roots = np.roots(vh[-1][::-1])
    roots = roots[np.abs(roots) < 1.0]
    if roots.size == 0:
        raise RuntimeError("Prony continuation found no stable roots.")

    fit_indices = np.arange(start, highest + 1)
    vandermonde = roots[None, :] ** (fit_indices[:, None] - start)
    amplitudes, *_ = np.linalg.lstsq(vandermonde, known[start:], rcond=None)

    continued = np.empty(total_count, dtype=np.complex128)
    continued[:known.size] = known
    for index in range(known.size, total_count):
        continued[index] = np.dot(amplitudes, roots ** (index - start))
    return np.real_if_close(continued, tol=1000).real, roots


def jackson_kernel(count: int) -> np.ndarray:
    """Jackson damping for a stable Chebyshev reconstruction."""
    n = count - 1
    indices = np.arange(count)
    theta = np.pi / (n + 2)
    return (
        (n - indices + 2) * np.cos(indices * theta)
        + np.sin(indices * theta) / np.tan(theta)
    ) / (n + 2)


def reconstruct_density_from_cheb(
    x_grid: np.ndarray, q: np.ndarray, center: float, scale: float
) -> np.ndarray:
    """KPM-style Chebyshev reconstruction from continued q_n moments."""
    y = (x_grid - center) / scale
    inside = np.abs(y) < 1.0
    density_y = np.zeros_like(y, dtype=float)
    if not np.any(inside):
        return density_y

    y_inside = y[inside]
    values = np.empty((q.size, y_inside.size), dtype=float)
    values[0] = 1.0
    if q.size > 1:
        values[1] = y_inside
    for order in range(2, q.size):
        values[order] = 2.0 * y_inside * values[order - 1] - values[order - 2]

    kernel = jackson_kernel(q.size)
    series = kernel[0] * q[0] + 2.0 * np.sum(
        (kernel[1:] * q[1:])[:, None] * values[1:], axis=0
    )
    density_y[inside] = series / (np.pi * np.sqrt(1.0 - y_inside**2))
    density_x = np.clip(density_y / scale, 0.0, None)
    area = np.trapezoid(density_x, x_grid)
    if area > 0.0:
        density_x /= area
    return density_x


def run_case(known_order: int, x_grid: np.ndarray) -> dict[str, object]:
    raw = mixture_raw_moments(known_order)
    known_q = raw_to_unit_circle(raw, X_CENTER, X_SCALE)
    continued_q, roots = continue_prony(known_q, CONTINUED_MOMENTS)
    density = reconstruct_density_from_cheb(
        x_grid, continued_q, X_CENTER, X_SCALE
    )
    exact = exact_density(x_grid)
    return {
        "known_order": known_order,
        "known_q_max_abs": float(np.max(np.abs(known_q))),
        "roots": roots,
        "density": density,
        "l1_error": float(np.trapezoid(np.abs(density - exact), x_grid)),
        "l2_error": float(np.sqrt(np.trapezoid((density - exact) ** 2, x_grid))),
        "min_density": float(np.min(density)),
        "max_density": float(np.max(density)),
    }


def main() -> None:
    x_grid = np.linspace(-7.0, 5.0, 2000)
    exact = exact_density(x_grid)
    results = [run_case(order, x_grid) for order in (20, 40)]

    figure, axes = plt.subplots(2, 1, figsize=(7.0, 7.2), dpi=180)
    for axis, result in zip(axes, results):
        axis.plot(x_grid, exact, color="black", lw=1.8, label="exact")
        axis.plot(
            x_grid,
            result["density"],
            color="tab:blue",
            lw=1.4,
            label="UCMC attempt",
        )
        axis.set_xlim(-6.5, 4.5)
        axis.set_ylim(bottom=0.0)
        axis.set_ylabel("rho(x)")
        axis.set_title(f"N = {result['known_order']} known raw moments")
        axis.legend(frameon=False)
        axis.tick_params(direction="in")
        axis.grid(True, alpha=0.18, linewidth=0.5)
    axes[-1].set_xlabel("x")
    figure.tight_layout()
    figure.savefig(OUT / "static_density_reconstruction.png")
    plt.close(figure)

    with (OUT / "static_density_metrics.csv").open("w", encoding="utf-8") as stream:
        stream.write(
            "known_order,known_q_max_abs,l1_error,l2_error,min_density,max_density,"
            "stable_roots_abs\n"
        )
        for result in results:
            root_abs = " ".join(
                f"{value:.12g}" for value in np.sort(np.abs(result["roots"]))
            )
            stream.write(
                f"{result['known_order']},{result['known_q_max_abs']},"
                f"{result['l1_error']},{result['l2_error']},"
                f"{result['min_density']},{result['max_density']},"
                f"\"{root_abs}\"\n"
            )

    print("Wrote", OUT / "static_density_reconstruction.png")
    print("Wrote", OUT / "static_density_metrics.csv")
    for result in results:
        print(
            f"N={result['known_order']}: "
            f"L1={result['l1_error']:.6e}, "
            f"L2={result['l2_error']:.6e}, "
            f"max|q_known|={result['known_q_max_abs']:.6e}, "
            f"stable_roots={len(result['roots'])}"
        )


if __name__ == "__main__":
    main()
