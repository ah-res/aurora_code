"""Standalone PySCF CASCI/FCI absorption spectrum for NH3 benchmarking."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pyscf import gto, mcscf, scf

from tddft_absorption import (
    HARTREE_TO_EV,
    MOLECULES,
    build_spectrum,
)


def calculate_fci(molecule_name, basis, active_electrons, active_orbitals,
                  nstates, verbose):
    """Return active-space FCI excitation energies and oscillator strengths."""
    molecule = gto.M(
        atom=MOLECULES[molecule_name],
        basis=basis,
        unit="Angstrom",
        charge=0,
        spin=0,
        symmetry=False,
        verbose=verbose,
    )
    mean_field = scf.RHF(molecule).run(conv_tol=1e-10)
    if not mean_field.converged:
        raise RuntimeError("The restricted Hartree-Fock calculation did not converge.")

    casci = mcscf.CASCI(mean_field, active_orbitals, active_electrons)
    casci.fcisolver.nroots = nstates + 1  # Include the ground state.
    total_energies, _, ci_vectors, _, _ = casci.kernel()
    total_energies = np.atleast_1d(total_energies)
    ci_vectors = list(ci_vectors)
    excitation_energy = total_energies[1:] - total_energies[0]

    ncore = (molecule.nelectron - active_electrons) // 2
    active_mo = casci.mo_coeff[:, ncore:ncore + active_orbitals]
    # PySCF int1e_r is the electron-position operator; its sign is irrelevant
    # for oscillator strengths because transition dipoles are squared.
    dipole_ao = molecule.intor_symmetric("int1e_r", comp=3)
    dipole_mo = np.einsum(
        "pi,xpq,qj->xij", active_mo.conj(), dipole_ao, active_mo,
        optimize=True,
    )

    transition_dipoles = []
    for excited_ci in ci_vectors[1:]:
        transition_rdm1 = casci.fcisolver.trans_rdm1(
            ci_vectors[0], excited_ci, active_orbitals, active_electrons
        )
        transition_dipoles.append(
            np.einsum("xij,ji->x", dipole_mo, transition_rdm1).real
        )
    transition_dipoles = np.asarray(transition_dipoles)
    oscillator_strengths = (
        (2.0 / 3.0)
        * excitation_energy
        * np.sum(transition_dipoles ** 2, axis=1)
    )
    return (
        molecule,
        mean_field,
        total_energies,
        excitation_energy,
        oscillator_strengths,
        transition_dipoles,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Calculate a PySCF active-space FCI absorption spectrum."
    )
    parser.add_argument("--molecule", choices=sorted(MOLECULES), default="NH3")
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--active-electrons", type=int, default=8)
    parser.add_argument("--active-orbitals", type=int, default=7)
    # FCI contains numerous dipole-dark states, so enough roots are needed to
    # reach all principal bright bands rather than merely 15 visible lines.
    parser.add_argument("--nstates", type=int, default=100)
    parser.add_argument("--energy-max", type=float, default=50.0)
    parser.add_argument("--grid-points", type=int, default=2000)
    parser.add_argument("--fwhm", type=float, default=0.32)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verbose", type=int, default=4)
    args = parser.parse_args()
    if args.nstates < 1 or args.grid_points < 2:
        parser.error("--nstates must be positive and --grid-points at least two")
    if args.active_electrons < 1 or args.active_orbitals < 1:
        parser.error("active-space sizes must be positive")
    if args.energy_max <= 0.0 or args.fwhm <= 0.0:
        parser.error("--energy-max and --fwhm must be positive")

    basis_tag = "".join(character for character in args.basis if character.isalnum())
    output_dir = args.output or Path(__file__).parent / "results" / (
        f"{args.molecule}_{basis_tag}_fci_{args.active_electrons}_{args.active_orbitals}"
    )
    (molecule, mean_field, total_energies, excitation_energy,
     strengths, dipoles) = calculate_fci(
        args.molecule, args.basis, args.active_electrons,
        args.active_orbitals, args.nstates, args.verbose,
    )
    energy_eV = excitation_energy * HARTREE_TO_EV
    energy_grid = np.linspace(0.0, args.energy_max, args.grid_points)
    raw_spectrum, normalized_spectrum, sigma_eV = build_spectrum(
        energy_eV, strengths, energy_grid, args.fwhm
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "transitions.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "state", "excitation_energy_eV", "oscillator_strength",
            "transition_dipole_x_au", "transition_dipole_y_au",
            "transition_dipole_z_au",
        ])
        for state, (energy, strength, dipole) in enumerate(
                zip(energy_eV, strengths, dipoles), start=1):
            writer.writerow([state, energy, strength, *dipole])
    with (output_dir / "spectrum.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["energy_eV", "intensity_raw", "intensity_normalized"])
        writer.writerows(zip(energy_grid, raw_spectrum, normalized_spectrum))

    metadata = {
        "method": "PySCF RHF followed by active-space CASCI/FCI",
        "molecule": args.molecule,
        "basis": args.basis,
        "geometry_unit": "Angstrom",
        "geometry": MOLECULES[args.molecule],
        "active_electrons": args.active_electrons,
        "active_orbitals": args.active_orbitals,
        "frozen_core_orbitals": (molecule.nelectron - args.active_electrons) // 2,
        "rhf_energy_hartree": float(mean_field.e_tot),
        "fci_ground_energy_hartree": float(total_energies[0]),
        "gaussian_fwhm_eV": args.fwhm,
        "gaussian_sigma_eV": float(sigma_eV),
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    print(f"Saved PySCF FCI spectrum to {output_dir / 'spectrum.csv'}")


if __name__ == "__main__":
    main()
