"""Diagnose UCMC moment-closure positivity for one cached molecule."""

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
            "Show where UCMC moment closure loses positivity in the "
            "Stieltjes/Jacobi construction."
        )
    )
    parser.add_argument("--data-name", default="H2O_sto3g_8_6")
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument("--mkct-cutoff", type=int, default=24)
    parser.add_argument("--ucmc-cutoff", type=int, default=90)
    parser.add_argument("--ucmc-low-cutoff", type=int, default=24)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--broadening-ev", type=float, default=0.136)
    parser.add_argument("--max-attempts", type=int, default=80)
    return parser.parse_args()


def load_saved_fci(data_name: str, path_root: str) -> tuple[np.ndarray, np.ndarray]:
    dataset = Path(path_root) / data_name
    energy_path = dataset / f"{data_name}_energy_fci.npy"
    intensity_path = dataset / f"{data_name}_intensity_fci.npy"
    return (
        np.asarray(np.load(energy_path), dtype=float).reshape(-1),
        np.asarray(np.load(intensity_path), dtype=float).reshape(-1),
    )


def normalized_spectrum(
    model: CFMKCT, omega_grid: np.ndarray, broadening: float
) -> np.ndarray:
    intensity = np.asarray(
        model.spectrum(omega_grid, broadening=broadening)["isotropic"],
        dtype=float,
    )
    return intensity / np.max(intensity)


def summarize_spectrum(label: str, energy: np.ndarray,
                       intensity: np.ndarray, fci: np.ndarray) -> None:
    diff = intensity - fci
    print(f"{label}:")
    print(f"  peak_energy_eV = {energy[int(np.argmax(intensity))]:.8f}")
    print(f"  mae_vs_fci     = {np.mean(np.abs(diff)):.8e}")
    print(f"  max_abs_error  = {np.max(np.abs(diff)):.8e}")
    print(f"  l2_error       = {np.linalg.norm(diff):.8e}")


def first_stieltjes_breakdown(
    model: CFMKCT, power_moments: np.ndarray, count: int
) -> tuple[int | None, float, float]:
    polynomials = [np.array([1.0])]
    norms = [model._poly_inner(polynomials[0], polynomials[0], power_moments)]
    previous = np.array([0.0])
    min_norm = norms[0]

    for index in range(count):
        current = polynomials[-1]
        x_current = np.pad(current, (1, 0))
        alpha = model._poly_inner(x_current, current, power_moments) / norms[-1]
        if index == count - 1:
            break

        beta_sq = norms[-1] / norms[-2] if index > 0 else 0.0
        previous_padded = np.pad(previous, (0, x_current.size - previous.size))
        current_padded = np.pad(current, (0, x_current.size - current.size))
        next_poly = x_current - alpha * current_padded - beta_sq * previous_padded
        next_norm = model._poly_inner(next_poly, next_poly, power_moments)
        min_norm = min(min_norm, next_norm)
        if next_norm <= model.norm_tol:
            return index, next_norm, min_norm

        previous = current
        polynomials.append(next_poly)
        norms.append(next_norm)

    return None, norms[-1], min_norm


def diagnose_direction(
    model: CFMKCT, direction: int, phi: np.ndarray, weight: float,
    max_attempts: int
) -> None:
    krylov_state = phi / np.sqrt(weight)
    raw = model._monomial_moments(krylov_state, model.UCMC_low_cutoff)
    center, scale = model._scaling_from_monomial_moments(raw)

    print(f"\nDirection {direction}")
    print(f"  dipole_weight        = {weight:.12e}")
    print(f"  moment_center_eV     = {center * HARTREE_TO_EV:.8f}")
    print(f"  base_scale_eV        = {scale * HARTREE_TO_EV:.8f}")

    safety = 1.0
    known = None
    for attempt in range(max_attempts):
        scaled = model._scaled_power_moments(raw, center, scale, safety=safety)
        known = model._power_to_chebyshev_moments(scaled)
        max_known = float(np.max(np.abs(known)))
        if max_known < 1.0 + 1e-8:
            print(f"  bounded_attempt      = {attempt}")
            print(f"  safety_factor        = {safety:.12e}")
            print(f"  max_abs_cheb_moment  = {max_known:.12e}")
            break
        safety *= 1.1
    else:
        print("  failure              = Chebyshev moments could not be bounded")
        return

    circular = model._continue_unit_circle_moments(
        known, 2 * model.N_cutoff, safety * scale
    )

    direct_power = model._unit_circle_to_power_moments(circular)
    direct_index, direct_norm, direct_min = first_stieltjes_breakdown(
        model, direct_power, model.N_cutoff
    )
    print("  direct_tail:")
    print(f"    first_bad_level    = {direct_index}")
    print(f"    bad_norm           = {direct_norm:.12e}")
    print(f"    min_norm_seen      = {direct_min:.12e}")

    projected_power = model._positive_power_moments_from_circular(circular)
    proj_index, proj_norm, proj_min = first_stieltjes_breakdown(
        model, projected_power, model.N_cutoff
    )
    print("  projected_tail:")
    print(f"    first_bad_level    = {proj_index}")
    print(f"    bad_norm           = {proj_norm:.12e}")
    print(f"    min_norm_seen      = {proj_min:.12e}")
    if proj_index is not None:
        print(
            "    interpretation     = projected UCMC moments stop defining "
            "a positive Jacobi recurrence before requested cutoff"
        )


def main() -> None:
    args = parse_args()
    hamiltonian, dipoles, ground_state, ground_energy = load_mkct_data(
        args.data_name, path_root=args.path_root
    )
    fci_energy, fci_intensity = load_saved_fci(args.data_name, args.path_root)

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
    naive = CFMKCT(N_cutoff=args.mkct_cutoff, **common)
    ucmc = CFMKCT(
        N_cutoff=args.ucmc_cutoff,
        UCMC=True,
        UCMC_low_cutoff=args.ucmc_low_cutoff,
        **common,
    )

    print(f"Dataset              = {args.data_name}")
    print(f"Naive MKCT cutoff    = {args.mkct_cutoff}")
    print(f"UCMC requested cutoff= {args.ucmc_cutoff}")
    print(f"UCMC known moments   = {args.ucmc_low_cutoff}")

    naive_intensity = normalized_spectrum(naive, omega_grid, broadening)
    ucmc_intensity = normalized_spectrum(ucmc, omega_grid, broadening)
    summarize_spectrum("Naive MKCT", energy, naive_intensity, fci)
    summarize_spectrum("UCMC-MKCT", energy, ucmc_intensity, fci)
    print(f"UCMC actual levels   = {[len(m) for m in ucmc.moments_list]}")

    probe = CFMKCT(
        N_cutoff=args.ucmc_cutoff,
        UCMC=True,
        UCMC_low_cutoff=args.ucmc_low_cutoff,
        **common,
    )
    probe.build_phi()
    for direction, (phi, weight) in enumerate(zip(probe.phis, probe.C0s)):
        diagnose_direction(probe, direction, phi, weight, args.max_attempts)


if __name__ == "__main__":
    main()
