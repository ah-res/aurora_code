"""Optimize a molecule with PySCF B3LYP/STO-3G and print thermal vibrations."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

DEFAULT_NH3 = """
C         -3.94460        1.82514       -0.00000
C         -3.93451        0.42613       -0.00000
C         -2.71789       -0.26464        0.00000
C         -1.51136        0.44360        0.00000
C         -1.52145        1.84260        0.00000
C         -2.73806        2.53337        0.00000
H         -2.74587        3.61569        0.00000
H         -4.88581        2.35953       -0.00000
H         -0.57015       -0.09080        0.00000
H         -0.58804        2.39052        0.00000
H         -4.86792       -0.12178       -0.00000
H         -2.71009       -1.34695        0.00000
"""

parser = argparse.ArgumentParser(
    description="Optimize geometry and run harmonic thermochemistry with PySCF."
)
parser.add_argument(
    "--atom",
    default=DEFAULT_NH3,
    help=(
        "PySCF atom specification. Default is an approximate NH3 geometry in "
        "Angstrom. For multi-line input, quote the string in the shell."
    ),
)
parser.add_argument("--charge", type=int, default=0, help="Molecular charge.")
parser.add_argument(
    "--spin",
    type=int,
    default=0,
    help="2S spin value used by PySCF; singlet closed shell is 0.",
)
parser.add_argument("--basis", default="sto-3g", help="Basis set (default: sto-3g).")
parser.add_argument(
    "--xc",
    default="b3lyp",
    help="DFT exchange-correlation functional (default: b3lyp).",
)
parser.add_argument(
    "--temperature-k",
    type=float,
    default=298.15,
    help="Thermochemistry temperature in Kelvin (default: 298.15).",
)
parser.add_argument(
    "--pressure-pa",
    type=float,
    default=101325.0,
    help="Thermochemistry pressure in Pa (default: 101325).",
)
parser.add_argument(
    "--verbose",
    type=int,
    default=3,
    help="PySCF verbosity level (default: 3).",
)


def print_geometry(mol):
    coords = mol.atom_coords(unit="Angstrom")
    for index in range(mol.natm):
        x, y, z = coords[index]
        print(f"{mol.atom_symbol(index):2s} {x: .10f} {y: .10f} {z: .10f}")


def print_vibrations(analysis):
    freqs = np.asarray(analysis["freq_wavenumber"])
    reduced_masses = np.asarray(analysis["reduced_mass"], dtype=float)
    force_constants = np.asarray(analysis["force_const_dyne"], dtype=float)
    vib_temps = np.asarray(analysis["vib_temperature"])

    print("\nHarmonic vibrational modes")
    print("mode, frequency_cm^-1, reduced_mass_amu, force_const, vib_temp_K")
    for index, frequency in enumerate(freqs):
        frequency_value = np.real_if_close(frequency)
        vib_temp = np.real_if_close(vib_temps[index])
        print(
            f"{index:2d}, {frequency_value: .8f}, "
            f"{reduced_masses[index]: .8f}, "
            f"{force_constants[index]: .8f}, {vib_temp: .8f}"
        )


def print_thermo(results):
    print("\nThermochemistry")
    for key in (
        "temperature",
        "pressure",
        "E0",
        "ZPE",
        "E_tot",
        "H_tot",
        "G_tot",
        "S_tot",
        "Cv_tot",
        "Cp_tot",
    ):
        if key in results:
            value, unit = results[key]
            print(f"{key:12s} {value: .12e} {unit}")

    print("\nThermal components")
    for key in (
        "E_trans",
        "E_rot",
        "E_vib",
        "S_trans",
        "S_rot",
        "S_vib",
        "Cv_trans",
        "Cv_rot",
        "Cv_vib",
    ):
        if key in results:
            value, unit = results[key]
            print(f"{key:12s} {value: .12e} {unit}")


def main():
    args = parser.parse_args()

    from pyscf import dft, gto
    from pyscf.geomopt.geometric_solver import optimize
    from pyscf.hessian import thermo

    mol = gto.M(
        atom=args.atom,
        basis=args.basis,
        charge=args.charge,
        spin=args.spin,
        unit="Angstrom",
        verbose=args.verbose,
    )

    mf = dft.RKS(mol)
    mf.xc = args.xc
    mf.grids.level = 3

    print(f"Optimizing with {args.xc.upper()}/{args.basis}...")
    opt_mol = optimize(mf)
    print("\nOptimized geometry (Angstrom)")
    print_geometry(opt_mol)

    mf_opt = dft.RKS(opt_mol)
    mf_opt.xc = args.xc
    mf_opt.grids.level = 3
    energy = mf_opt.kernel()
    if not mf_opt.converged:
        raise RuntimeError("Optimized-geometry DFT calculation did not converge.")
    print(f"\nOptimized electronic energy: {energy:.12f} Eh")

    print("\nComputing Hessian and harmonic frequencies...")
    hessian = mf_opt.Hessian().kernel()
    analysis = thermo.harmonic_analysis(opt_mol, hessian)
    print_vibrations(analysis)

    thermo_results = thermo.thermo(
        mf_opt,
        analysis["freq_au"],
        temperature=args.temperature_k,
        pressure=args.pressure_pa,
    )
    print_thermo(thermo_results)


if __name__ == "__main__":
    main()
