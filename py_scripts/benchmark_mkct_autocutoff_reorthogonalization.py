"""Time CF-MKCT autocutoff with reorthogonalization enabled or disabled."""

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
from aurora_mkct.mkct.utils_mkct import (  # noqa: E402
    CUTOFF_START,
    CUTOFF_STEP,
    HARTREE_TO_EV,
    load_mkct_data,
)


def normalized_spectrum(model: CFMKCT, omega_grid, broadening, profile):
    result = model.spectrum(omega_grid, broadening=broadening, profile=profile)
    intensity = np.asarray(result["isotropic"], dtype=float)
    maximum = np.max(intensity)
    if maximum <= model.norm_tol:
        raise ValueError("The CF-MKCT spectrum has no positive intensity.")
    return result, intensity / maximum


def autocutoff_timed(
    hamiltonian,
    dipoles,
    ground_state,
    ground_energy,
    omega_grid,
    broadening,
    *,
    profile,
    tolerance,
    max_cutoff,
    reorthogonalize,
):
    dimension = hamiltonian.shape[0]
    limit = dimension if max_cutoff is None else min(int(max_cutoff), dimension)
    if limit < CUTOFF_START:
        candidates = [limit]
    else:
        candidates = []
        order = CUTOFF_START
        while order < limit:
            candidates.append(order)
            order += CUTOFF_STEP
        if candidates[-1] != limit:
            candidates.append(limit)

    previous = None
    selected = None
    selected_intensity = None
    history = []
    started = time.perf_counter()
    for order in candidates:
        candidate_started = time.perf_counter()
        model = CFMKCT(
            H=hamiltonian,
            dip_sp_XYZ=dipoles,
            N_cutoff=order,
            psi0=ground_state,
            E0=ground_energy,
            reorthogonalize=reorthogonalize,
        )
        _, intensity = normalized_spectrum(model, omega_grid, broadening, profile)
        candidate_seconds = time.perf_counter() - candidate_started
        error = np.inf if previous is None else float(
            np.mean(np.abs(intensity - previous))
        )
        history.append({
            "order": int(order),
            "successive_mae": error,
            "candidate_seconds": candidate_seconds,
        })
        if previous is not None and error < tolerance:
            selected = order
            selected_intensity = intensity
            break
        if order == dimension:
            selected = order
            selected_intensity = intensity
            break
        previous = intensity

    if selected is None:
        raise RuntimeError(f"Autocutoff did not converge by N={limit}.")
    return int(selected), selected_intensity, history, time.perf_counter() - started


def run_case(args, data_name: str, reorthogonalize: bool):
    hamiltonian, dipoles, ground_state, ground_energy = load_mkct_data(data_name)
    omega_grid_ev = np.linspace(0.0, args.energy_max_eV, args.grid_points)
    omega_grid = omega_grid_ev / HARTREE_TO_EV
    broadening = args.broadening_eV / HARTREE_TO_EV
    selected, intensity, history, total_seconds = autocutoff_timed(
        hamiltonian,
        dipoles,
        ground_state.ravel(),
        ground_energy,
        omega_grid,
        broadening,
        profile=args.profile,
        tolerance=args.tolerance,
        max_cutoff=args.max_cutoff,
        reorthogonalize=reorthogonalize,
    )
    return {
        "data_name": data_name,
        "reorthogonalize": reorthogonalize,
        "selected_cutoff": selected,
        "total_seconds": total_seconds,
        "history": history,
        "intensity": intensity,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-name", action="append", default=None)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--max-cutoff", type=int, default=None)
    parser.add_argument("--broadening-eV", type=float, default=0.136)
    parser.add_argument("--energy-max-eV", type=float, default=50.0)
    parser.add_argument("--grid-points", type=int, default=1000)
    parser.add_argument("--profile", choices=("gaussian", "lorentzian"), default="gaussian")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result") / "mkct_autocutoff_reorthogonalization",
    )
    args = parser.parse_args()
    data_names = args.data_name or [
        "H2O_sto3g_8_6",
        "NH3_sto3g_8_7",
        "N2_sto3g_10_8_pyscf",
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    history_rows = []
    for data_name in data_names:
        print(f"Autocutoff timing for {data_name}")
        result_on = run_case(args, data_name, True)
        result_off = run_case(args, data_name, False)
        spectrum_mae = float(np.mean(np.abs(result_on["intensity"] - result_off["intensity"])))
        spectrum_max = float(np.max(np.abs(result_on["intensity"] - result_off["intensity"])))
        for result in (result_on, result_off):
            print(
                f"  reorth={result['reorthogonalize']}: "
                f"N={result['selected_cutoff']}, "
                f"time={result['total_seconds']:.3f} s"
            )
            summary_rows.append({
                "data_name": data_name,
                "reorthogonalize": result["reorthogonalize"],
                "selected_cutoff": result["selected_cutoff"],
                "total_seconds": result["total_seconds"],
                "spectrum_mae_vs_other": spectrum_mae,
                "spectrum_max_vs_other": spectrum_max,
            })
            for item in result["history"]:
                history_rows.append({
                    "data_name": data_name,
                    "reorthogonalize": result["reorthogonalize"],
                    **item,
                })
        print(f"  on/off spectrum MAE={spectrum_mae:.6e}, max={spectrum_max:.6e}")

    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (args.output_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history_rows[0]))
        writer.writeheader()
        writer.writerows(history_rows)


if __name__ == "__main__":
    main()
