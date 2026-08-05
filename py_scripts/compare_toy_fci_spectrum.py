"""Analytic toy check for FCI diagonalization and dipole spectra.

The reference FCI spectrum and the current package both use the same basic
operation: diagonalize H, then evaluate |<n|D|0>|^2.  This script removes all
molecular chemistry details and checks those formulas on a three-level system
whose answer is known by inspection.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


OUT = Path("result")
OUT.mkdir(exist_ok=True)


def gaussian_delta(x: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-(x / sigma) ** 2 / 2.0) / np.sqrt(2.0 * np.pi * sigma**2)


def current_style_spectrum(
    energy_grid: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    dipoles: list[np.ndarray],
    sigma: float,
) -> np.ndarray:
    """Vectorized version matching aurora_mkct.kpm.utils_kpm.spectral_density_many."""
    ground_index = int(np.argmin(eigenvalues))
    ground_state = eigenvectors[:, ground_index]
    dipole_states = np.column_stack([dipole @ ground_state for dipole in dipoles])
    transition_weights = np.abs(eigenvectors.conj().T @ dipole_states) ** 2
    transition_weights[ground_index, :] = 0.0
    broadened = gaussian_delta(
        eigenvalues[:, None] - eigenvalues[ground_index] - energy_grid[None, :],
        sigma,
    )
    return 2.0 * np.pi * transition_weights.T @ broadened


def reference_style_spectrum(
    energy_grid: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    dipole: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Loop version matching the reference_code/KPNQS FCI spectral_density."""
    ground_index = int(np.argmin(eigenvalues))
    spectral_density = np.zeros_like(energy_grid)
    for state in range(eigenvalues.shape[0]):
        if state == ground_index:
            continue
        matrix_element = (
            eigenvectors[:, state].conj().T
            @ (dipole @ eigenvectors[:, ground_index])
        )
        spectral_density += (
            np.abs(matrix_element) ** 2
            * gaussian_delta(
                eigenvalues[state] - eigenvalues[ground_index] - energy_grid,
                sigma,
            )
        )
    return 2.0 * np.pi * spectral_density


def rotation_matrix(theta: float) -> np.ndarray:
    """Rotate states 0 and 1 while leaving state 2 untouched."""
    cosine = np.cos(theta)
    sine = np.sin(theta)
    return np.array(
        [
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )


def transition_table(eigenvalues: np.ndarray, eigenvectors: np.ndarray,
                     dipoles: list[np.ndarray]) -> list[tuple[int, float, float, float, float]]:
    ground_index = int(np.argmin(eigenvalues))
    ground_state = eigenvectors[:, ground_index]
    rows = []
    for state in range(eigenvalues.shape[0]):
        if state == ground_index:
            continue
        weights = []
        for dipole in dipoles:
            amplitude = eigenvectors[:, state].conj().T @ (dipole @ ground_state)
            weights.append(float(np.abs(amplitude) ** 2))
        rows.append((
            state,
            float(eigenvalues[state] - eigenvalues[ground_index]),
            weights[0],
            weights[1],
            weights[2],
        ))
    return rows


def main() -> None:
    energies_exact = np.array([0.0, 1.0, 2.0])

    # In the exact eigenbasis, only X couples 0->1 and only Y couples 0->2.
    dip_x_exact = np.array(
        [
            [0.0, 2.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    dip_y_exact = np.array(
        [
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
        ]
    )
    dip_z_exact = np.zeros((3, 3))
    dipoles_exact = [dip_x_exact, dip_y_exact, dip_z_exact]

    # Analytic transition weights are immediate:
    # |<1|X|0>|^2 = 4, |<2|Y|0>|^2 = 0.25, all others zero.
    h_exact = np.diag(energies_exact)
    evals_exact, evecs_exact = np.linalg.eigh(h_exact)

    # Rotate the representation.  H and D change basis together, so the spectrum
    # must be identical if the Hamiltonian and dipoles are consistent.
    q = rotation_matrix(theta=0.37)
    h_rotated = q @ np.diag(energies_exact) @ q.T
    dipoles_rotated = [q @ dipole @ q.T for dipole in dipoles_exact]
    evals_rotated, evecs_rotated = np.linalg.eigh(h_rotated)

    # This intentionally inconsistent case mimics using a Hamiltonian in one
    # orbital basis with dipoles left in another basis.
    dipoles_wrong_basis = dipoles_exact

    energy_grid = np.linspace(0.0, 3.0, 1200)
    sigma = 0.04

    exact_current = current_style_spectrum(
        energy_grid, evals_exact, evecs_exact, dipoles_exact, sigma
    )
    exact_reference = np.vstack([
        reference_style_spectrum(energy_grid, evals_exact, evecs_exact, dipole, sigma)
        for dipole in dipoles_exact
    ])
    rotated_current = current_style_spectrum(
        energy_grid, evals_rotated, evecs_rotated, dipoles_rotated, sigma
    )
    wrong_current = current_style_spectrum(
        energy_grid, evals_rotated, evecs_rotated, dipoles_wrong_basis, sigma
    )

    rows = []
    for label, evals, evecs, dipoles in [
        ("exact_basis", evals_exact, evecs_exact, dipoles_exact),
        ("rotated_consistent", evals_rotated, evecs_rotated, dipoles_rotated),
        ("rotated_wrong_dipole_basis", evals_rotated, evecs_rotated, dipoles_wrong_basis),
    ]:
        for state, energy, wx, wy, wz in transition_table(evals, evecs, dipoles):
            rows.append((label, state, energy, wx, wy, wz, wx + wy + wz))

    csv_path = OUT / "toy_fci_matrix_check.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "case", "state", "excitation_energy_hartree",
            "weight_x", "weight_y", "weight_z", "weight_total",
        ])
        writer.writerows(rows)

    figure, axis = plt.subplots(figsize=(7.0, 4.4), dpi=180)
    axis.plot(energy_grid, exact_current.sum(axis=0), label="analytic basis")
    axis.plot(
        energy_grid,
        rotated_current.sum(axis=0),
        "--",
        label="rotated H and D together",
    )
    axis.plot(
        energy_grid,
        wrong_current.sum(axis=0),
        ":",
        label="rotated H, unrotated D",
    )
    axis.set_xlabel("Excitation energy [Hartree]")
    axis.set_ylabel("Intensity")
    axis.set_xlim(0.0, 2.5)
    axis.tick_params(direction="in")
    axis.legend(frameon=False)
    figure.tight_layout()
    png_path = OUT / "toy_fci_matrix_check.png"
    figure.savefig(png_path)
    plt.close(figure)

    print(f"current-vs-reference max abs diff: {np.max(np.abs(exact_current - exact_reference)):.3e}")
    print(f"consistent basis-change max abs diff: {np.max(np.abs(exact_current - rotated_current)):.3e}")
    print(f"inconsistent dipole-basis max abs diff: {np.max(np.abs(exact_current - wrong_current)):.3e}")
    print(f"wrote {csv_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
