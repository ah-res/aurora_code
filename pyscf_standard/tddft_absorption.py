"""Standalone PySCF TDDFT absorption spectra for small molecules."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from pyscf import dft, gto


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


HARTREE_TO_EV = 27.211386245988
WATER_GEOMETRY_ANGSTROM = (
    ("O", (0.000000, 0.000000, 0.000000)),
    ("H", (0.277400, 0.892900, 0.254400)),
    ("H", (0.606800, -0.238300, -0.716900)),
)
AMMONIA_GEOMETRY_ANGSTROM = (
    ("N", (0.000000, 0.000000, 0.000000)),
    ("H", (-0.441700, 0.290600, 0.871100)),
    ("H", (0.725600, 0.689600, -0.190700)),
    ("H", (0.487500, -0.870100, 0.208900)),
)
MOLECULES = {
    "H2O": WATER_GEOMETRY_ANGSTROM,
    "NH3": AMMONIA_GEOMETRY_ANGSTROM,
}


def gaussian_lineshape(energy_grid, center, sigma):
    """Return a unit-area Gaussian centered at an excitation energy."""
    return np.exp(-0.5 * ((energy_grid - center) / sigma) ** 2) / (
        sigma * np.sqrt(2.0 * np.pi)
    )


def calculate_tddft(molecule_name, basis, xc, nstates, verbose):
    """Run an independent restricted-KS and full TDDFT calculation."""
    molecule = gto.M(
        atom=MOLECULES[molecule_name],
        basis=basis,
        unit="Angstrom",
        charge=0,
        spin=0,
        symmetry=False,
        verbose=verbose,
    )
    mean_field = dft.RKS(molecule)
    mean_field.xc = xc
    mean_field.grids.level = 4
    mean_field.conv_tol = 1e-10
    mean_field.kernel()
    if not mean_field.converged:
        raise RuntimeError("The restricted Kohn-Sham calculation did not converge.")

    # Full TDDFT includes excitation and de-excitation amplitudes, unlike TDA.
    tddft = mean_field.TDDFT()
    excitation_energy, amplitudes = tddft.kernel(nstates=nstates)
    if not np.all(np.asarray(tddft.converged)):
        raise RuntimeError("One or more TDDFT excited states did not converge.")

    oscillator_strength = np.asarray(
        tddft.oscillator_strength(
            e=excitation_energy, xy=amplitudes, gauge="length"
        )
    ).real
    transition_dipole = np.asarray(
        tddft.transition_dipole(xy=amplitudes)
    ).real
    return (
        molecule,
        mean_field,
        np.asarray(excitation_energy).real,
        oscillator_strength,
        transition_dipole,
    )


def build_spectrum(excitation_energy_eV, oscillator_strength, energy_grid,
                   fwhm_eV):
    """Broaden oscillator-strength sticks while preserving their relative area."""
    sigma_eV = fwhm_eV / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    spectrum = np.zeros_like(energy_grid)
    for energy, strength in zip(excitation_energy_eV, oscillator_strength):
        spectrum += strength * gaussian_lineshape(energy_grid, energy, sigma_eV)
    maximum = np.max(spectrum)
    normalized = spectrum / maximum if maximum > 0.0 else spectrum.copy()
    return spectrum, normalized, sigma_eV


def save_results(output_dir, metadata, transitions, energy_grid,
                 raw_spectrum, normalized_spectrum):
    """Save metadata, discrete transitions, and the broadened spectrum."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")

    with (output_dir / "transitions.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=transitions[0].keys())
        writer.writeheader()
        writer.writerows(transitions)

    with (output_dir / "spectrum.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["energy_eV", "intensity_raw", "intensity_normalized"]
        )
        writer.writerows(zip(energy_grid, raw_spectrum, normalized_spectrum))


def save_plot(output_dir, transitions, energy_grid, normalized_spectrum,
              energy_max, molecule_name, xc):
    """Plot the broadened curve and oscillator-strength sticks."""
    figure, axis = plt.subplots(figsize=(8, 5), dpi=180)
    axis.plot(energy_grid, normalized_spectrum, label=f"TDDFT/{xc} broadened")
    maximum_strength = max(row["oscillator_strength"] for row in transitions)
    for transition in transitions:
        stick_height = transition["oscillator_strength"] / maximum_strength
        axis.vlines(
            transition["excitation_energy_eV"], 0.0, stick_height,
            color="tab:orange", alpha=0.45, linewidth=1.0,
        )
    axis.set_xlim(0.0, energy_max)
    axis.set_ylim(bottom=0.0)
    axis.set_xlabel("Excitation energy (eV)")
    axis.set_ylabel("Normalized intensity")
    axis.set_title(f"{molecule_name} absorption spectrum: PySCF TDDFT/{xc}")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "absorption_spectrum.png")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description="Calculate a standalone PySCF TDDFT spectrum."
    )
    parser.add_argument("--molecule", choices=sorted(MOLECULES), default="H2O")
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument(
        "--xc", default="pbe0",
        help="PySCF exchange-correlation functional, for example pbe0 or b3lyp.",
    )
    parser.add_argument("--nstates", type=int, default=10)
    parser.add_argument("--energy-max", type=float, default=50.0)
    parser.add_argument("--grid-points", type=int, default=2000)
    parser.add_argument("--fwhm", type=float, default=0.32)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verbose", type=int, default=4)
    args = parser.parse_args()
    if args.nstates < 1 or args.grid_points < 2:
        parser.error("--nstates must be positive and --grid-points at least two")
    if args.energy_max <= 0.0 or args.fwhm <= 0.0:
        parser.error("--energy-max and --fwhm must be positive")

    basis_tag = "".join(character for character in args.basis if character.isalnum())
    xc_tag = "".join(character for character in args.xc if character.isalnum())
    output_dir = (
        args.output
        or Path(__file__).parent / "results" / (
            f"{args.molecule}_{basis_tag}_{xc_tag}"
        )
    )
    molecule, mean_field, energy_hartree, strengths, dipoles = calculate_tddft(
        args.molecule, args.basis, args.xc, args.nstates, args.verbose
    )
    energy_eV = energy_hartree * HARTREE_TO_EV
    energy_grid = np.linspace(0.0, args.energy_max, args.grid_points)
    raw_spectrum, normalized_spectrum, sigma_eV = build_spectrum(
        energy_eV, strengths, energy_grid, args.fwhm
    )

    transitions = []
    for index, (energy, strength, dipole) in enumerate(
            zip(energy_eV, strengths, dipoles), start=1):
        transitions.append({
            "state": index,
            "excitation_energy_eV": float(energy),
            "oscillator_strength": float(strength),
            "transition_dipole_x_au": float(dipole[0]),
            "transition_dipole_y_au": float(dipole[1]),
            "transition_dipole_z_au": float(dipole[2]),
        })

    metadata = {
        "method": "PySCF restricted Kohn-Sham followed by full TDDFT",
        "molecule": args.molecule,
        "basis": args.basis,
        "xc_functional": args.xc,
        "integration_grid_level": mean_field.grids.level,
        "geometry_unit": "Angstrom",
        "geometry": MOLECULES[args.molecule],
        "charge": molecule.charge,
        "spin": molecule.spin,
        "rks_energy_hartree": float(mean_field.e_tot),
        "rks_converged": bool(mean_field.converged),
        "requested_states": args.nstates,
        "returned_states": len(transitions),
        "energy_max_eV": args.energy_max,
        "grid_points": args.grid_points,
        "gaussian_fwhm_eV": args.fwhm,
        "gaussian_sigma_eV": float(sigma_eV),
    }
    save_results(
        output_dir, metadata, transitions, energy_grid,
        raw_spectrum, normalized_spectrum,
    )
    save_plot(
        output_dir, transitions, energy_grid, normalized_spectrum,
        args.energy_max, args.molecule, args.xc,
    )

    print(f"RKS/{args.xc} energy: {mean_field.e_tot:.12f} Ha")
    print(f"TDDFT states: {len(transitions)}")
    print(f"Strongest transition: {energy_eV[np.argmax(strengths)]:.6f} eV")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
