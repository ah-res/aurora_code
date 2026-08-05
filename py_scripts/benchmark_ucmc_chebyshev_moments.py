"""Compare UCMC-continued Chebyshev moments with Hamiltonian moments."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from aurora_mkct.mkct.mkctpy import CFMKCT
from aurora_mkct.mkct.utils_mkct import HARTREE_TO_EV, load_mkct_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark UCMC-generated Chebyshev moments against moments "
            "generated directly by the Hamiltonian Chebyshev recurrence."
        )
    )
    parser.add_argument(
        "--data-name",
        action="append",
        default=None,
        help=(
            "Cached molecular dataset name. May be passed multiple times. "
            "Defaults to H2O_sto3g_8_6 and NH3_sto3g_8_7."
        ),
    )
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument("--low-cutoff", type=int, default=24)
    parser.add_argument("--total-moments", type=int, default=48)
    parser.add_argument("--n-cutoff", type=int, default=90)
    parser.add_argument("--first-row", type=int, default=20)
    parser.add_argument("--last-row", type=int, default=33)
    parser.add_argument(
        "--direction",
        type=int,
        default=None,
        help="Only print detailed rows for one dipole direction.",
    )
    return parser.parse_args()


def continued_chebyshev_moments(
    model: CFMKCT, krylov_state: np.ndarray, low_cutoff: int,
    total_moments: int
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    raw = model._monomial_moments(krylov_state, low_cutoff)
    center, base_scale = model._scaling_from_monomial_moments(raw)

    safety = 1.0
    for _ in range(1000):
        scaled_power = model._scaled_power_moments(
            raw, center, base_scale, safety=safety
        )
        known = model._power_to_chebyshev_moments(scaled_power)
        if np.max(np.abs(known)) < 1.0 + 1e-8:
            break
        safety *= 1.1
    else:
        raise ValueError("Could not bound known Chebyshev moments.")

    scale = safety * base_scale
    ucmc = model._continue_unit_circle_moments(known, total_moments, scale)
    true = model._chebyshev_moments(
        krylov_state, total_moments, center, scale
    ).real
    return true, ucmc, center, scale, safety


def print_direction(
    dataset: str, direction: int, true: np.ndarray, ucmc: np.ndarray,
    center: float, scale: float, safety: float, low_cutoff: int,
    first_row: int, last_row: int
) -> None:
    known_error = np.abs(ucmc[:low_cutoff] - true[:low_cutoff])
    tail_error = np.abs(ucmc[low_cutoff:] - true[low_cutoff:])

    print(f"\nDataset: {dataset}")
    print(f"Direction: {direction}")
    print(f"center_eV: {center * HARTREE_TO_EV:.8f}")
    print(f"scale_eV: {scale * HARTREE_TO_EV:.8f}")
    print(f"safety_factor: {safety:.12e}")
    print(f"known_max_abs_error_n_lt_{low_cutoff}: {np.max(known_error):.8e}")
    print(f"tail_max_abs_error_n_ge_{low_cutoff}: {np.max(tail_error):.8e}")
    print(f"tail_mae_n_ge_{low_cutoff}: {np.mean(tail_error):.8e}")
    print("n,true_chebyshev,ucmc_chebyshev,difference")

    start = max(0, first_row)
    stop = min(last_row, true.size - 1)
    for index in range(start, stop + 1):
        diff = ucmc[index] - true[index]
        print(f"{index},{true[index]: .8e},{ucmc[index]: .8e},{diff: .8e}")


def benchmark_dataset(args: argparse.Namespace, dataset: str) -> None:
    hamiltonian, dipoles, ground_state, ground_energy = load_mkct_data(
        dataset, path_root=args.path_root
    )
    model = CFMKCT(
        H=hamiltonian,
        dip_sp_XYZ=dipoles,
        psi0=ground_state.ravel(),
        E0=ground_energy,
        N_cutoff=args.n_cutoff,
        UCMC=True,
        UCMC_low_cutoff=args.low_cutoff,
    )
    model.build_phi()

    directions = range(len(model.phis))
    if args.direction is not None:
        directions = [args.direction]

    for direction in directions:
        phi = model.phis[direction]
        weight = model.C0s[direction]
        krylov_state = phi / np.sqrt(weight)
        true, ucmc, center, scale, safety = continued_chebyshev_moments(
            model, krylov_state, args.low_cutoff, args.total_moments
        )
        print_direction(
            dataset,
            direction,
            true,
            ucmc,
            center,
            scale,
            safety,
            args.low_cutoff,
            args.first_row,
            args.last_row,
        )


def main() -> None:
    args = parse_args()
    if args.low_cutoff < 4:
        raise ValueError("--low-cutoff must be at least 4 for UCMC.")
    if args.total_moments <= args.low_cutoff:
        raise ValueError("--total-moments must be larger than --low-cutoff.")
    if args.first_row < 0 or args.last_row < args.first_row:
        raise ValueError("Invalid row range.")

    datasets = args.data_name or ["H2O_sto3g_8_6", "NH3_sto3g_8_7"]
    for dataset in datasets:
        benchmark_dataset(args, dataset)


if __name__ == "__main__":
    main()
