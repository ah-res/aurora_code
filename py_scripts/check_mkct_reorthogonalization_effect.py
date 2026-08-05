"""Compare CF-MKCT with reorthogonalization enabled and disabled."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aurora_mkct.mkct.mkctpy import CFMKCT  # noqa: E402
from aurora_mkct.mkct.utils_mkct import HARTREE_TO_EV, load_mkct_data  # noqa: E402


def normalized_spectrum(model: CFMKCT, omega_grid: np.ndarray, broadening: float):
    result = model.spectrum(omega_grid, broadening=broadening, profile="gaussian")
    intensity = np.asarray(result["isotropic"], dtype=float)
    maximum = np.max(intensity)
    if maximum <= model.norm_tol:
        raise ValueError("Spectrum has no positive intensity.")
    return intensity / maximum


def basis_orthogonality_error(model: CFMKCT) -> list[float]:
    """Rebuild each Lanczos basis and return max |Q^H Q - I| per direction."""
    if not model.phis:
        model.build_phi()

    errors = []
    for phi, weight in zip(model.phis, model.C0s):
        q = phi / np.sqrt(weight)
        q_previous = np.zeros_like(q)
        beta_previous = 0.0
        basis = []
        for _ in range(model.N_cutoff):
            basis.append(q.copy())
            residual = model.H @ q - model.E0 * q - beta_previous * q_previous
            moment = float(np.real(np.vdot(q, residual)))
            residual -= moment * q
            if model.reorthogonalize:
                active_basis = np.asarray(basis)
                residual -= (active_basis.conj() @ residual) @ active_basis
            beta = float(np.linalg.norm(residual))
            if beta <= model.norm_tol or len(basis) == model.N_cutoff:
                break
            q_previous, q = q, residual / beta
            beta_previous = beta
        q_matrix = np.asarray(basis)
        gram = q_matrix.conj() @ q_matrix.T
        errors.append(float(np.max(np.abs(gram - np.eye(gram.shape[0])))))
    return errors


def compare_dataset(
    data_name: str,
    cutoff: int,
    broadening_ev: float,
    energy_max_ev: float,
    grid_points: int,
):
    hamiltonian, dipoles, ground_state, ground_energy = load_mkct_data(data_name)
    omega_grid_ev = np.linspace(0.0, energy_max_ev, grid_points)
    omega_grid = omega_grid_ev / HARTREE_TO_EV
    broadening = broadening_ev / HARTREE_TO_EV

    common = dict(
        H=hamiltonian,
        dip_sp_XYZ=dipoles,
        N_cutoff=cutoff,
        psi0=ground_state,
        E0=ground_energy,
    )
    model_on = CFMKCT(**common, reorthogonalize=True)
    model_off = CFMKCT(**common, reorthogonalize=False)

    intensity_on = normalized_spectrum(model_on, omega_grid, broadening)
    intensity_off = normalized_spectrum(model_off, omega_grid, broadening)
    moments_on, betas_on = model_on.build_jacobi()
    moments_off, betas_off = model_off.build_jacobi()
    orth_on = basis_orthogonality_error(model_on)
    orth_off = basis_orthogonality_error(model_off)

    rows = []
    for direction in range(len(moments_on)):
        count = min(moments_on[direction].size, moments_off[direction].size)
        beta_count = min(betas_on[direction].size, betas_off[direction].size)
        rows.append({
            "data_name": data_name,
            "direction": "XYZ"[direction],
            "cutoff": cutoff,
            "moment_count_on": int(moments_on[direction].size),
            "moment_count_off": int(moments_off[direction].size),
            "max_moment_abs_diff": float(
                np.max(np.abs(moments_on[direction][:count]
                              - moments_off[direction][:count]))
            ) if count else 0.0,
            "max_beta_abs_diff": float(
                np.max(np.abs(betas_on[direction][:beta_count]
                              - betas_off[direction][:beta_count]))
            ) if beta_count else 0.0,
            "orthogonality_error_on": orth_on[direction],
            "orthogonality_error_off": orth_off[direction],
        })

    spectrum_metrics = {
        "data_name": data_name,
        "cutoff": cutoff,
        "mae_normalized_spectrum": float(np.mean(np.abs(intensity_on - intensity_off))),
        "max_abs_normalized_spectrum": float(np.max(np.abs(intensity_on - intensity_off))),
        "argmax_on_eV": float(omega_grid_ev[int(np.argmax(intensity_on))]),
        "argmax_off_eV": float(omega_grid_ev[int(np.argmax(intensity_off))]),
    }
    return rows, spectrum_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-name", action="append", default=None)
    parser.add_argument("--cutoff", type=int, default=200)
    parser.add_argument("--broadening-eV", type=float, default=0.136)
    parser.add_argument("--energy-max-eV", type=float, default=50.0)
    parser.add_argument("--grid-points", type=int, default=1000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result") / "mkct_reorthogonalization",
    )
    args = parser.parse_args()

    data_names = args.data_name or [
        "H2O_sto3g_8_6",
        "NH3_sto3g_8_7",
        "N2_sto3g_10_8_pyscf",
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    all_metrics = []
    for data_name in data_names:
        print(f"Checking {data_name} with N_cutoff={args.cutoff}")
        rows, metrics = compare_dataset(
            data_name,
            args.cutoff,
            args.broadening_eV,
            args.energy_max_eV,
            args.grid_points,
        )
        all_rows.extend(rows)
        all_metrics.append(metrics)
        print(
            f"  spectrum MAE={metrics['mae_normalized_spectrum']:.6e}, "
            f"max={metrics['max_abs_normalized_spectrum']:.6e}, "
            f"peak on/off={metrics['argmax_on_eV']:.3f}/"
            f"{metrics['argmax_off_eV']:.3f} eV"
        )

    with (args.output_dir / "jacobi_reorthogonalization.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    with (args.output_dir / "spectrum_reorthogonalization.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_metrics[0]))
        writer.writeheader()
        writer.writerows(all_metrics)


if __name__ == "__main__":
    main()
