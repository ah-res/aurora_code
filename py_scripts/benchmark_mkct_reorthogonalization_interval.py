"""Benchmark CF-MKCT reorthogonalization intervals at a fixed Lanczos cutoff."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aurora_mkct.mkct.mkctpy import CFMKCT  # noqa: E402
from aurora_mkct.mkct.utils_mkct import HARTREE_TO_EV, load_mkct_data  # noqa: E402


def normalized_spectrum(
    model: CFMKCT,
    omega_grid: np.ndarray,
    broadening: float,
    profile: str,
) -> np.ndarray:
    result = model.spectrum(omega_grid, broadening=broadening, profile=profile)
    intensity = np.asarray(result["isotropic"], dtype=float)
    maximum = np.max(intensity)
    if maximum <= model.norm_tol:
        raise ValueError("The CF-MKCT spectrum has no positive intensity.")
    return intensity / maximum


def basis_orthogonality_errors(model: CFMKCT) -> list[dict[str, float]]:
    """Rebuild each Lanczos basis and measure max |Q^H Q - I| per direction."""
    if not model.phis:
        model.build_phi()

    rows = []
    for direction, (phi, weight) in enumerate(zip(model.phis, model.C0s)):
        q = phi / np.sqrt(weight)
        q_previous = np.zeros_like(q)
        beta_previous = 0.0
        basis = np.empty((model.N_cutoff, q.size), dtype=np.complex128)
        basis_count = 0

        for index in range(model.N_cutoff):
            basis[index] = q
            basis_count = index + 1
            residual = model.H @ q - model.E0 * q - beta_previous * q_previous
            moment = float(np.real(np.vdot(q, residual)))
            residual -= moment * q
            if (
                model.reorthogonalize
                and (index + 1) % model.reorthogonalize == 0
            ):
                # Match CFMKCT's interval reorthogonalization exactly.
                active_basis = basis[:index + 1]
                residual -= (active_basis.conj() @ residual) @ active_basis
            beta = float(np.linalg.norm(residual))
            if beta <= model.norm_tol or basis_count == model.N_cutoff:
                break
            q_previous, q = q, residual / beta
            beta_previous = beta

        q_matrix = basis[:basis_count]
        gram = q_matrix.conj() @ q_matrix.T
        deviation = np.abs(gram - np.eye(gram.shape[0]))
        rows.append({
            "direction": "XYZ"[direction] if direction < 3 else str(direction),
            "basis_count": int(basis_count),
            "max_orthogonality_loss": float(np.max(deviation)),
            "mean_orthogonality_loss": float(np.mean(deviation)),
        })
    return rows


def run_interval(
    hamiltonian,
    dipoles,
    ground_state,
    ground_energy,
    omega_grid,
    broadening,
    *,
    cutoff: int,
    profile: str,
    reorthogonalize: int,
) -> dict:
    model = CFMKCT(
        H=hamiltonian,
        dip_sp_XYZ=dipoles,
        N_cutoff=cutoff,
        psi0=ground_state,
        E0=ground_energy,
        reorthogonalize=reorthogonalize,
    )
    started = time.perf_counter()
    intensity = normalized_spectrum(model, omega_grid, broadening, profile)
    elapsed = time.perf_counter() - started
    orthogonality = basis_orthogonality_errors(model)
    return {
        "model": model,
        "intensity": intensity,
        "elapsed_seconds": elapsed,
        "orthogonality": orthogonality,
    }


def benchmark_dataset(args, data_name: str):
    hamiltonian, dipoles, ground_state, ground_energy = load_mkct_data(data_name, path_root="../molecules")
    omega_grid_ev = np.linspace(0.0, args.energy_max_eV, args.grid_points)
    omega_grid = omega_grid_ev / HARTREE_TO_EV
    broadening = args.broadening_eV / HARTREE_TO_EV
    intervals = sorted(set(args.reorthogonalize))
    if 1 not in intervals:
        intervals.insert(0, 1)

    runs = {}
    for interval in intervals:
        print(f"  interval={interval}")
        runs[interval] = run_interval(
            hamiltonian,
            dipoles,
            ground_state.ravel(),
            ground_energy,
            omega_grid,
            broadening,
            cutoff=args.cutoff,
            profile=args.profile,
            reorthogonalize=interval,
        )

    reference = runs[1]["intensity"]
    summary_rows = []
    orthogonality_rows = []
    for interval in intervals:
        run = runs[interval]
        intensity = run["intensity"]
        difference = np.abs(intensity - reference)
        peak_index = int(np.argmax(intensity))
        max_orthogonality = max(
            row["max_orthogonality_loss"] for row in run["orthogonality"]
        )
        mean_orthogonality = float(np.mean([
            row["mean_orthogonality_loss"] for row in run["orthogonality"]
        ]))
        summary_rows.append({
            "data_name": data_name,
            "cutoff": int(args.cutoff),
            "reorthogonalize": int(interval),
            "elapsed_seconds": run["elapsed_seconds"],
            "spectrum_mae_vs_interval_1": float(np.mean(difference)),
            "spectrum_max_abs_vs_interval_1": float(np.max(difference)),
            "peak_eV": float(omega_grid_ev[peak_index]),
            "peak_intensity": float(intensity[peak_index]),
            "max_orthogonality_loss": float(max_orthogonality),
            "mean_directional_orthogonality_loss": mean_orthogonality,
        })
        for row in run["orthogonality"]:
            orthogonality_rows.append({
                "data_name": data_name,
                "cutoff": int(args.cutoff),
                "reorthogonalize": int(interval),
                **row,
            })
    return summary_rows, orthogonality_rows


def parse_intervals(value: str) -> list[int]:
    intervals = [int(item) for item in value.split(",") if item.strip()]
    if not intervals:
        raise argparse.ArgumentTypeError("At least one interval is required.")
    if any(interval < 0 for interval in intervals):
        raise argparse.ArgumentTypeError("Intervals must be nonnegative integers.")
    return intervals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-name", action="append", default=None)
    parser.add_argument("--cutoff", type=int, default=90)
    parser.add_argument(
        "--reorthogonalize",
        type=parse_intervals,
        default=parse_intervals("1,2,3,4,5,10,15,30,45,90,0"),
        help="Comma-separated steps per reorthogonalization; 0 disables it.",
    )
    parser.add_argument("--broadening-eV", type=float, default=0.136)
    parser.add_argument("--energy-max-eV", type=float, default=50.0)
    parser.add_argument("--grid-points", type=int, default=1000)
    parser.add_argument("--profile", choices=("gaussian", "lorentzian"), default="gaussian")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result") / "mkct_reorthogonalization_interval",
    )
    args = parser.parse_args()

    if args.cutoff != 90:
        print(f"Using requested cutoff={args.cutoff}; default benchmark cutoff is 90.")

    data_names = args.data_name or [
        "H2O_sto3g_8_6_pyscf",
        "NH3_sto3g_8_7_pyscf",
        "N2_sto3g_10_8_pyscf",
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    orthogonality_rows = []
    for data_name in data_names:
        print(f"Benchmarking {data_name} with N_cutoff={args.cutoff}")
        dataset_summary, dataset_orthogonality = benchmark_dataset(args, data_name)
        summary_rows.extend(dataset_summary)
        orthogonality_rows.extend(dataset_orthogonality)
        for row in dataset_summary:
            print(
                f"  interval={row['reorthogonalize']}: "
                f"orth={row['max_orthogonality_loss']:.3e}, "
                f"spectrum MAE={row['spectrum_mae_vs_interval_1']:.3e}, "
                f"max={row['spectrum_max_abs_vs_interval_1']:.3e}, "
                f"time={row['elapsed_seconds']:.3f} s"
            )

    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (args.output_dir / "orthogonality.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(orthogonality_rows[0]))
        writer.writeheader()
        writer.writerows(orthogonality_rows)


if __name__ == "__main__":
    main()
