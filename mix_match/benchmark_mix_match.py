"""Benchmark matched and mixed backend FCI absorption spectra.

This script compares active-space spectra from Hamiltonians/orbitals generated
with one package and dipole integrals generated with either the same or the
other package:

* pyscf_ham__pyscf_dipole
* pyscf_ham__psi4_dipole
* psi4_ham__psi4_dipole
* psi4_ham__pyscf_dipole

The calculation is isolated in ``mix_match/`` and does not modify the normal
``molecules/`` cache.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
import netket as nk
import numpy as np
import scipy.sparse.linalg as spla


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aurora_mkct.chem import MolecularData, active_space, dipole_moments  # noqa: E402
from aurora_mkct.chem._run_pyscf import run_pyscf  # noqa: E402
from aurora_mkct.chem._run_psi4 import run_psi4  # noqa: E402
from aurora_mkct.chem.utils_geometry import get_geometry  # noqa: E402
from aurora_mkct.kpm.utils_kpm import gaussian_delta  # noqa: E402
from aurora_mkct.ops import PauliStrings  # noqa: E402
from aurora_mkct.transforms import get_fermion_operator, jordan_wigner  # noqa: E402


HARTREE_TO_EV = 27.211386245988
DEFAULT_ACTIVE_SPACES = {
    "H2O": (8, 6),
    "NH3": (8, 7),
    "N2": (10, 8),
}


@dataclass
class BackendData:
    backend: str
    molecule: MolecularData
    core: list[int]
    active: list[int]
    n_alpha: int
    n_beta: int
    hamiltonian: object
    dipoles: list[object]
    ham_sp: object | None = None
    dip_sp: list[object] | None = None
    eigenvalues: np.ndarray | None = None
    eigenvectors: np.ndarray | None = None


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def make_molecule(molecule_name: str, basis: str, backend: str) -> MolecularData:
    geometry = get_geometry(molecule_name, verbose=False)
    cache_dir = ROOT / "cache" / f"{molecule_name}_{basis}_{backend}"
    ensure_directory(cache_dir)
    return MolecularData(
        path=str(cache_dir),
        geometry=geometry,
        basis=basis,
        multiplicity=1,
        charge=0,
        filename=f"{molecule_name}_{basis}_{backend}",
    )


def run_backend(
    molecule_name: str,
    basis: str,
    backend: str,
    active_electrons: int,
    active_orbitals: int,
) -> BackendData:
    molecule = make_molecule(molecule_name, basis, backend)
    runner = run_pyscf if backend == "pyscf" else run_psi4
    molecule = runner(
        molecule,
        run_scf=True,
        run_mp2=False,
        run_cisd=False,
        run_ccsd=False,
        run_ccsd_t=False,
        run_fci=False,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
        verbose=False,
    )

    core, active = active_space(
        molecule.n_electrons,
        molecule.n_orbitals,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
    )
    n_active_electrons = molecule.n_electrons - 2 * len(core)
    if n_active_electrons != active_electrons:
        raise ValueError(
            f"{molecule_name} {backend}: active electron count mismatch."
        )
    if n_active_electrons % 2:
        raise ValueError("This benchmark expects closed-shell active spaces.")

    hamiltonian = molecule.get_molecular_hamiltonian(
        occupied_indices=core,
        active_indices=active,
    )
    dipoles = dipole_moments(
        path=str(ROOT / "cache"),
        symbols=molecule.symbols,
        coordinates=molecule.coordinates.flatten(),
        core=core,
        active=active,
        charge=molecule.charge,
        basis=basis,
        dipole_integrals=molecule._dipole_integrals_mo,
    )
    return BackendData(
        backend=backend,
        molecule=molecule,
        core=core,
        active=active,
        n_alpha=n_active_electrons // 2,
        n_beta=n_active_electrons // 2,
        hamiltonian=hamiltonian,
        dipoles=[dipole for dipole in dipoles if dipole.terms],
    )


def sector_indices(n_orbitals: int, n_alpha: int, n_beta: int) -> tuple[object, np.ndarray]:
    hi = nk.hilbert.Fock(n_max=1, N=2 * n_orbitals)
    states = np.asarray(hi.all_states())
    mask = (
        (states[:, 0::2].sum(axis=1) == n_alpha)
        & (states[:, 1::2].sum(axis=1) == n_beta)
    )
    selected = np.asarray(hi.states_to_numbers(states[mask]), dtype=np.intp)
    return hi, selected


def to_sector_matrix(qubit_operator, hi, selected: np.ndarray):
    matrix = PauliStrings.from_aurora_mkct(hi, qubit_operator).to_sparse()
    return matrix[selected][:, selected]


def build_hamiltonian_matrix(data: BackendData) -> None:
    hi, selected = sector_indices(len(data.active), data.n_alpha, data.n_beta)
    qubit_hamiltonian = jordan_wigner(get_fermion_operator(data.hamiltonian))
    data.ham_sp = to_sector_matrix(qubit_hamiltonian, hi, selected)
    data.dip_sp = [to_sector_matrix(component, hi, selected) for component in data.dipoles]


def build_mixed_dipoles(ham_data: BackendData, dipole_data: BackendData):
    if dipole_data.molecule.n_orbitals != ham_data.molecule.n_orbitals:
        raise ValueError(
            "Mixed dipole benchmark requires matching orbital dimensions; got "
            f"{ham_data.molecule.n_orbitals} and {dipole_data.molecule.n_orbitals}."
        )
    dipoles = dipole_moments(
        path=str(ROOT / "cache"),
        symbols=ham_data.molecule.symbols,
        coordinates=ham_data.molecule.coordinates.flatten(),
        core=ham_data.core,
        active=ham_data.active,
        charge=ham_data.molecule.charge,
        basis=ham_data.molecule.basis,
        dipole_integrals=dipole_data.molecule._dipole_integrals_mo,
    )
    hi, selected = sector_indices(
        len(ham_data.active), ham_data.n_alpha, ham_data.n_beta
    )
    return [
        to_sector_matrix(component, hi, selected)
        for component in dipoles
        if component.terms
    ]


def diagonalize(ham_sp, k: int) -> tuple[np.ndarray, np.ndarray, str]:
    dimension = ham_sp.shape[0]
    if k >= dimension - 1:
        eigenvalues, eigenvectors = np.linalg.eigh(ham_sp.toarray())
        method = "numpy.linalg.eigh_full"
    else:
        eigenvalues, eigenvectors = spla.eigsh(ham_sp, k=k, which="SA")
        order = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]
        method = f"scipy.sparse.linalg.eigsh_k_{k}"
    return eigenvalues, eigenvectors, method


def transition_weights(eigenvalues, eigenvectors, dipoles):
    ground_index = int(np.argmin(eigenvalues))
    ground_state = eigenvectors[:, ground_index]
    dipole_states = np.column_stack([dipole @ ground_state for dipole in dipoles])
    weights = np.abs(eigenvectors.conj().T @ dipole_states) ** 2
    weights[ground_index, :] = 0.0
    excitation = eigenvalues - eigenvalues[ground_index]
    return excitation, weights


def spectrum_from_weights(excitation, weights, energy_grid_h, sigma_h):
    broadened = gaussian_delta(
        excitation[:, None] - energy_grid_h[None, :],
        sigma_h,
    )
    directional = 2.0 * np.pi * weights.T @ broadened
    total = np.sum(directional, axis=0)
    maximum = np.max(total)
    normalized = total / maximum if maximum > 0.0 else total
    return directional, total, normalized


def write_transition_csv(path: Path, excitation, weights) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "state_index",
            "excitation_energy_hartree",
            "excitation_energy_eV",
            "weight_x",
            "weight_y",
            "weight_z",
            "weight_total",
        ])
        for state, energy_h in enumerate(excitation):
            if energy_h <= 1e-12:
                continue
            row_weights = weights[state]
            writer.writerow([
                state,
                float(energy_h),
                float(energy_h * HARTREE_TO_EV),
                *[float(value) for value in row_weights],
                float(np.sum(row_weights)),
            ])


def write_spectrum_csv(path: Path, energy_eV, directional, total, normalized) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "energy_eV",
            "intensity_x",
            "intensity_y",
            "intensity_z",
            "intensity_total",
            "intensity_normalized",
        ])
        for index, energy in enumerate(energy_eV):
            writer.writerow([
                float(energy),
                *[float(component[index]) for component in directional],
                float(total[index]),
                float(normalized[index]),
            ])


def benchmark_molecule(
    molecule_name: str,
    basis: str,
    active_electrons: int,
    active_orbitals: int,
    k: int,
    energy_max_ev: float,
    grid_points: int,
    broadening_ev: float,
) -> dict[str, object]:
    molecule_dir = ROOT / "results" / molecule_name
    ensure_directory(molecule_dir)

    backend_data = {
        backend: run_backend(
            molecule_name, basis, backend, active_electrons, active_orbitals
        )
        for backend in ("pyscf", "psi4")
    }
    for data in backend_data.values():
        build_hamiltonian_matrix(data)
        data.eigenvalues, data.eigenvectors, data.diagonalization_method = diagonalize(
            data.ham_sp, k
        )

    energy_grid_ev = np.linspace(0.0, energy_max_ev, grid_points)
    energy_grid_h = energy_grid_ev / HARTREE_TO_EV
    sigma_h = broadening_ev / HARTREE_TO_EV

    cases = {
        "pyscf_ham__pyscf_dipole": ("pyscf", "pyscf"),
        "pyscf_ham__psi4_dipole": ("pyscf", "psi4"),
        "psi4_ham__psi4_dipole": ("psi4", "psi4"),
        "psi4_ham__pyscf_dipole": ("psi4", "pyscf"),
    }

    spectra = {}
    summaries = []
    for case_name, (ham_backend, dipole_backend) in cases.items():
        ham_data = backend_data[ham_backend]
        if ham_backend == dipole_backend:
            dipoles = ham_data.dip_sp
        else:
            dipoles = build_mixed_dipoles(ham_data, backend_data[dipole_backend])

        excitation, weights = transition_weights(
            ham_data.eigenvalues, ham_data.eigenvectors, dipoles
        )
        directional, total, normalized = spectrum_from_weights(
            excitation, weights, energy_grid_h, sigma_h
        )
        spectra[case_name] = normalized
        write_transition_csv(
            molecule_dir / f"{case_name}_transitions.csv",
            excitation,
            weights,
        )
        write_spectrum_csv(
            molecule_dir / f"{case_name}_spectrum.csv",
            energy_grid_ev,
            directional,
            total,
            normalized,
        )
        positive = np.where(excitation > 1e-12)[0]
        strongest = positive[np.argsort(np.sum(weights[positive], axis=1))[-5:]]
        strongest = strongest[np.argsort(excitation[strongest])]
        for state in strongest:
            summaries.append({
                "case": case_name,
                "state_index": int(state),
                "excitation_eV": float(excitation[state] * HARTREE_TO_EV),
                "weight_total": float(np.sum(weights[state])),
                "weight_x": float(weights[state, 0]),
                "weight_y": float(weights[state, 1]),
                "weight_z": float(weights[state, 2]),
            })

    figure, axis = plt.subplots(figsize=(7.2, 4.4), dpi=180)
    styles = {
        "pyscf_ham__pyscf_dipole": "-",
        "pyscf_ham__psi4_dipole": "--",
        "psi4_ham__psi4_dipole": "-",
        "psi4_ham__pyscf_dipole": "--",
    }
    colors = {
        "pyscf_ham__pyscf_dipole": "tab:blue",
        "pyscf_ham__psi4_dipole": "tab:orange",
        "psi4_ham__psi4_dipole": "tab:green",
        "psi4_ham__pyscf_dipole": "tab:red",
    }
    for case_name, intensity in spectra.items():
        axis.plot(
            energy_grid_ev,
            intensity,
            styles[case_name],
            color=colors[case_name],
            lw=1.3,
            label=case_name.replace("__", " / "),
        )
    axis.set_title(f"{molecule_name} {basis} active ({active_electrons}, {active_orbitals})")
    axis.set_xlabel("Excitation energy [eV]")
    axis.set_ylabel("Normalized intensity")
    axis.set_xlim(0.0, energy_max_ev)
    axis.set_ylim(bottom=0.0)
    axis.tick_params(direction="in")
    axis.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(molecule_dir / f"{molecule_name}_mix_match_spectra.png")
    plt.close(figure)

    summary_path = molecule_dir / "strongest_transitions.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "case", "state_index", "excitation_eV", "weight_total",
            "weight_x", "weight_y", "weight_z",
        ])
        writer.writeheader()
        writer.writerows(summaries)

    metadata = {
        "molecule": molecule_name,
        "basis": basis,
        "active_electrons": active_electrons,
        "active_orbitals": active_orbitals,
        "sector_dimension": int(math.comb(active_orbitals, active_electrons // 2) ** 2),
        "requested_roots": k,
        "energy_max_eV": energy_max_ev,
        "grid_points": grid_points,
        "broadening_eV": broadening_ev,
        "backends": {
            backend: {
                "hf_energy_hartree": float(data.molecule.hf_energy),
                "n_orbitals": int(data.molecule.n_orbitals),
                "diagonalization_method": data.diagonalization_method,
                "computed_roots": int(data.eigenvalues.size),
                "ground_energy_hartree": float(np.min(data.eigenvalues)),
            }
            for backend, data in backend_data.items()
        },
    }
    with (molecule_dir / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark matched and mixed PySCF/Psi4 FCI spectra."
    )
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--molecules", nargs="+", default=["H2O", "NH3", "N2"])
    parser.add_argument("--k", type=int, default=250)
    parser.add_argument("--energy-max", type=float, default=50.0)
    parser.add_argument("--grid-points", type=int, default=2000)
    parser.add_argument("--broadening-eV", type=float, default=0.136)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_directory(ROOT / "results")
    all_metadata = []
    for molecule_name in args.molecules:
        active_electrons, active_orbitals = DEFAULT_ACTIVE_SPACES[molecule_name]
        print(
            f"Benchmarking {molecule_name}: active "
            f"({active_electrons}, {active_orbitals})"
        )
        metadata = benchmark_molecule(
            molecule_name,
            args.basis,
            active_electrons,
            active_orbitals,
            args.k,
            args.energy_max,
            args.grid_points,
            args.broadening_eV,
        )
        all_metadata.append(metadata)
    with (ROOT / "results" / "all_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(all_metadata, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
