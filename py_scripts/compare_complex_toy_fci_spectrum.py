"""More complex analytic FCI matrix/dipole consistency test.

This five-level example has known eigenvalues and known transition dipole
weights, but the Hamiltonian is represented in a non-diagonal basis.  It checks
that diagonalization plus transition-dipole evaluation recovers the analytic
answer when H and D are transformed consistently.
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


def reference_style_spectrum(
    energy_grid: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    dipole: np.ndarray,
    sigma: float,
) -> np.ndarray:
    ground_index = int(np.argmin(eigenvalues))
    density = np.zeros_like(energy_grid)
    for state in range(eigenvalues.size):
        if state == ground_index:
            continue
        amplitude = (
            eigenvectors[:, state].conj().T
            @ (dipole @ eigenvectors[:, ground_index])
        )
        density += (
            np.abs(amplitude) ** 2
            * gaussian_delta(
                eigenvalues[state] - eigenvalues[ground_index] - energy_grid,
                sigma,
            )
        )
    return 2.0 * np.pi * density


def current_style_spectrum(
    energy_grid: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    dipoles: list[np.ndarray],
    sigma: float,
) -> np.ndarray:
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


def fixed_orthogonal_matrix() -> np.ndarray:
    """Return a deterministic nontrivial orthogonal matrix."""
    seed_matrix = np.array(
        [
            [1.0, 0.3, -0.2, 0.4, 0.1],
            [0.2, 1.1, 0.5, -0.1, 0.3],
            [-0.4, 0.2, 1.0, 0.6, -0.2],
            [0.1, -0.5, 0.3, 1.2, 0.4],
            [0.3, 0.1, -0.4, 0.2, 1.0],
        ]
    )
    q, r = np.linalg.qr(seed_matrix)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs


def make_eigenbasis_dipoles() -> list[np.ndarray]:
    """Build Hermitian dipoles with known ground-state transition amplitudes."""
    x = np.zeros((5, 5))
    y = np.zeros((5, 5))
    z = np.zeros((5, 5))

    # Ground-state transition amplitudes in the exact eigenbasis.
    x[0, 1] = x[1, 0] = 1.5
    x[0, 3] = x[3, 0] = -0.4
    y[0, 2] = y[2, 0] = 0.8
    y[0, 4] = y[4, 0] = 0.25
    z[0, 1] = z[1, 0] = -0.3
    z[0, 4] = z[4, 0] = 1.1

    # Extra excited-excited couplings make the matrices less artificial, but do
    # not affect absorption from the ground state.
    x[2, 4] = x[4, 2] = 0.7
    y[1, 3] = y[3, 1] = -0.6
    z[2, 3] = z[3, 2] = 0.5
    return [x, y, z]


def transition_weights(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    dipoles: list[np.ndarray],
) -> list[tuple[int, float, float, float, float, float]]:
    ground_index = int(np.argmin(eigenvalues))
    ground_state = eigenvectors[:, ground_index]
    rows = []
    for state in range(eigenvalues.size):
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
            sum(weights),
        ))
    return rows


def main() -> None:
    energies = np.array([-0.2, 0.6, 1.45, 2.2, 3.1])
    dipoles_eigenbasis = make_eigenbasis_dipoles()

    # Analytic totals in the exact eigenbasis:
    # state 1: 1.5^2 + (-0.3)^2 = 2.34
    # state 2: 0.8^2 = 0.64
    # state 3: (-0.4)^2 = 0.16
    # state 4: 0.25^2 + 1.1^2 = 1.2725
    h_eigenbasis = np.diag(energies)
    evals_exact, evecs_exact = np.linalg.eigh(h_eigenbasis)

    q = fixed_orthogonal_matrix()
    h_rotated = q @ h_eigenbasis @ q.T
    dipoles_rotated = [q @ dipole @ q.T for dipole in dipoles_eigenbasis]
    evals_rotated, evecs_rotated = np.linalg.eigh(h_rotated)

    # Wrong on purpose: H is in the rotated basis but D remains in eigenbasis.
    dipoles_wrong_basis = dipoles_eigenbasis

    energy_grid = np.linspace(0.0, 3.6, 1600)
    sigma = 0.05
    exact_current = current_style_spectrum(
        energy_grid, evals_exact, evecs_exact, dipoles_eigenbasis, sigma
    )
    exact_reference = np.vstack([
        reference_style_spectrum(energy_grid, evals_exact, evecs_exact, dipole, sigma)
        for dipole in dipoles_eigenbasis
    ])
    rotated_current = current_style_spectrum(
        energy_grid, evals_rotated, evecs_rotated, dipoles_rotated, sigma
    )
    wrong_current = current_style_spectrum(
        energy_grid, evals_rotated, evecs_rotated, dipoles_wrong_basis, sigma
    )

    csv_path = OUT / "complex_toy_fci_matrix_check.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "case", "state", "excitation_energy_hartree",
            "weight_x", "weight_y", "weight_z", "weight_total",
        ])
        for label, evals, evecs, dipoles in [
            ("analytic_eigenbasis", evals_exact, evecs_exact, dipoles_eigenbasis),
            ("rotated_consistent", evals_rotated, evecs_rotated, dipoles_rotated),
            ("rotated_wrong_dipole_basis", evals_rotated, evecs_rotated, dipoles_wrong_basis),
        ]:
            for row in transition_weights(evals, evecs, dipoles):
                writer.writerow((label, *row))

    figure, axis = plt.subplots(figsize=(7.0, 4.4), dpi=180)
    axis.plot(energy_grid, exact_current.sum(axis=0), label="analytic eigenbasis")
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
    axis.set_xlim(0.0, 3.5)
    axis.tick_params(direction="in")
    axis.legend(frameon=False)
    figure.tight_layout()
    png_path = OUT / "complex_toy_fci_matrix_check.png"
    figure.savefig(png_path)
    plt.close(figure)

    print(f"current-vs-reference max abs diff: {np.max(np.abs(exact_current - exact_reference)):.3e}")
    print(f"consistent basis-change max abs diff: {np.max(np.abs(exact_current - rotated_current)):.3e}")
    print(f"inconsistent dipole-basis max abs diff: {np.max(np.abs(exact_current - wrong_current)):.3e}")
    print(f"wrote {csv_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
