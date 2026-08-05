"""Benchmark UCMC spectra with manually forced Chebyshev scales."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from aurora_mkct.mkct.mkctpy import CFMKCT, EV_TO_HARTREE
from aurora_mkct.mkct.utils_mkct import HARTREE_TO_EV, load_mkct_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Force large Chebyshev scales in the UCMC tail and compare the "
            "resulting spectra against saved FCI and naive MKCT."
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
    parser.add_argument("--center-ev", type=float, default=25.0)
    parser.add_argument(
        "--scale-ev",
        type=float,
        action="append",
        default=None,
        help=(
            "Forced Chebyshev scale in eV. May be passed multiple times. "
            "Defaults to 100, 250, 500, 1000, 5000, 10000."
        ),
    )
    parser.add_argument("--low-cutoff", type=int, default=24)
    parser.add_argument("--ucmc-cutoff", type=int, default=90)
    parser.add_argument("--mkct-cutoff", type=int, action="append", default=None)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--broadening-ev", type=float, default=0.136)
    return parser.parse_args()


def load_saved_fci(data_name: str, path_root: str) -> tuple[np.ndarray, np.ndarray]:
    dataset = Path(path_root) / data_name
    return (
        np.asarray(np.load(dataset / f"{data_name}_energy_fci.npy"), dtype=float),
        np.asarray(np.load(dataset / f"{data_name}_intensity_fci.npy"), dtype=float),
    )


def normalized_spectrum(
    model: CFMKCT, omega_grid: np.ndarray, broadening: float
) -> np.ndarray:
    intensity = np.asarray(
        model.spectrum(omega_grid, broadening=broadening, profile="gaussian")[
            "isotropic"
        ],
        dtype=float,
    )
    maximum = np.max(intensity)
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("Spectrum has no finite positive intensity.")
    return intensity / maximum


def print_metrics(
    method: str, center_ev: str, scale_ev: str, levels, modes,
    energy: np.ndarray, intensity: np.ndarray, fci: np.ndarray
) -> None:
    diff = intensity - fci
    print(
        f"{method},{center_ev},{scale_ev},{levels},{modes},"
        f"{energy[int(np.argmax(intensity))]:.8f},"
        f"{np.mean(np.abs(diff)):.8e},"
        f"{np.max(np.abs(diff)):.8e},"
        f"{np.linalg.norm(diff):.8e}"
    )


def forced_scale_ucmc(
    common: dict, center_ev: float, scale_ev: float,
    low_cutoff: int, ucmc_cutoff: int
) -> tuple[CFMKCT, list[int], list[str]]:
    model = CFMKCT(
        N_cutoff=ucmc_cutoff,
        UCMC=True,
        UCMC_low_cutoff=low_cutoff,
        **common,
    )
    model.build_phi()

    center = center_ev * EV_TO_HARTREE
    scale = scale_ev * EV_TO_HARTREE
    model.moments_list = []
    model.betas = []

    levels = []
    modes = []
    for phi, weight in zip(model.phis, model.C0s):
        krylov_state = phi / np.sqrt(weight)
        known = model._chebyshev_moments(
            krylov_state, low_cutoff, center, scale
        ).real
        circular = model._continue_unit_circle_moments(
            known, 2 * ucmc_cutoff, scale
        )
        power = model._unit_circle_to_power_moments(circular)
        mode = "direct"
        try:
            moments_scaled, betas_scaled = model._jacobi_from_power_moments(
                power, ucmc_cutoff
            )
        except ValueError:
            power = model._positive_power_moments_from_circular(circular)
            moments_scaled, betas_scaled = model._jacobi_from_power_moments(
                power, ucmc_cutoff, allow_early_stop=True
            )
            mode = "projected"

        model.moments_list.append(center + scale * moments_scaled)
        model.betas.append(scale * betas_scaled)
        levels.append(len(moments_scaled))
        modes.append(mode)

    return model, levels, modes


def benchmark_dataset(args: argparse.Namespace, data_name: str) -> None:
    hamiltonian, dipoles, ground_state, ground_energy = load_mkct_data(
        data_name, path_root=args.path_root
    )
    fci_energy, fci_intensity = load_saved_fci(data_name, args.path_root)

    energy = np.linspace(0.0, args.xlim, args.n_points)
    omega_grid = energy / HARTREE_TO_EV
    broadening = args.broadening_ev / HARTREE_TO_EV
    fci = np.interp(energy, fci_energy, fci_intensity)
    common = {
        "H": hamiltonian,
        "dip_sp_XYZ": dipoles,
        "psi0": ground_state.ravel(),
        "E0": ground_energy,
    }

    print(f"\nDATASET {data_name}")
    print("method,center_eV,scale_eV,levels,modes,peak_eV,mae,max_abs,l2")

    for cutoff in args.mkct_cutoff or [24, 90]:
        model = CFMKCT(N_cutoff=cutoff, **common)
        intensity = normalized_spectrum(model, omega_grid, broadening)
        print_metrics(
            f"naive_N{cutoff}",
            "",
            "",
            [len(moment) for moment in model.moments_list],
            "",
            energy,
            intensity,
            fci,
        )

    for scale_ev in args.scale_ev or [100.0, 250.0, 500.0, 1000.0, 5000.0, 10000.0]:
        try:
            model, levels, modes = forced_scale_ucmc(
                common,
                args.center_ev,
                scale_ev,
                args.low_cutoff,
                args.ucmc_cutoff,
            )
            intensity = normalized_spectrum(model, omega_grid, broadening)
            print_metrics(
                "forced_ucmc",
                f"{args.center_ev:g}",
                f"{scale_ev:g}",
                levels,
                modes,
                energy,
                intensity,
                fci,
            )
        except Exception as exc:
            print(
                f"forced_ucmc,{args.center_ev:g},{scale_ev:g},FAILED,,,"
                f"{type(exc).__name__}: {exc}"
            )


def main() -> None:
    args = parse_args()
    if args.low_cutoff < 4:
        raise ValueError("--low-cutoff must be at least 4 for UCMC.")
    if args.ucmc_cutoff <= 0:
        raise ValueError("--ucmc-cutoff must be positive.")
    if args.xlim <= 0.0 or args.n_points < 2 or args.broadening_ev <= 0.0:
        raise ValueError("Invalid spectrum grid or broadening.")

    for data_name in args.data_name or ["H2O_sto3g_8_6", "NH3_sto3g_8_7"]:
        benchmark_dataset(args, data_name)


if __name__ == "__main__":
    main()
