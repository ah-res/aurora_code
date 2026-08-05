"""Report electron-phonon g values paired with vibrational frequencies."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

parser = argparse.ArgumentParser(
    description="Print per-mode electron-phonon couplings and frequencies."
)
parser.add_argument(
    "--data-name",
    default="NH3_sto3g_8_7_pyscf",
    help="Qualified molecular dataset name (default: NH3_sto3g_8_7_pyscf).",
)
parser.add_argument(
    "--path-root",
    default="./molecules",
    help="Molecular dataset root (default: ./molecules).",
)
parser.add_argument(
    "--electron-phonon-couplings",
    default=None,
    help=(
        "Optional .npy file containing explicit g[i, alpha] couplings. "
        "If omitted, couplings are calculated with pyscf.eph."
    ),
)
parser.add_argument(
    "--output",
    type=Path,
    default=None,
    help="Optional CSV output path.",
)


def mode_rows(frequencies_cm1, couplings, frequencies_hartree=None):
    rows = []
    for mode_index in range(couplings.shape[1]):
        values = couplings[:, mode_index]
        row = {
            "mode": mode_index,
            "frequency_cm1": float(frequencies_cm1[mode_index]),
            "g_l2": float(np.linalg.norm(values)),
            "g_rms": float(np.sqrt(np.mean(values ** 2))),
            "g_max_abs": float(np.max(np.abs(values))),
        }
        if frequencies_hartree is not None:
            row["frequency_hartree"] = float(frequencies_hartree[mode_index])
        for spin_orbital, value in enumerate(values):
            row[f"g_spin_orbital_{spin_orbital}"] = float(value)
        rows.append(row)
    return rows


def write_csv(path, rows):
    fieldnames = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_rows(rows):
    for row in rows:
        print(
            f"mode {row['mode']:2d}: "
            f"freq={row['frequency_cm1']:12.6f} cm^-1, "
            f"||g||={row['g_l2']: .8e}, "
            f"rms={row['g_rms']: .8e}, "
            f"max|g|={row['g_max_abs']: .8e}"
        )
        values = [
            row[f"g_spin_orbital_{index}"]
            for index in range(
                len([key for key in row if key.startswith("g_spin_orbital_")])
            )
        ]
        formatted = " ".join(f"{value: .8e}" for value in values)
        print(f"  g[i, mode] spin-orbitals: {formatted}")


def main():
    args = parser.parse_args()

    from aurora_mkct.elph import load_vibrational_modes
    from aurora_mkct.elph.hamiltonian import (
        _load_active_space_metadata,
        _load_molecular_scf_data,
        _reject_psi4_vibrational_metadata,
    )

    if args.electron_phonon_couplings is None:
        metadata = _load_active_space_metadata(args.data_name, args.path_root)
        _reject_psi4_vibrational_metadata(args.data_name, args.path_root)
        geometry, basis, charge, multiplicity, mo_coeff, mo_energy = (
            _load_molecular_scf_data(args.data_name, args.path_root)
        )
        if multiplicity != 1:
            raise NotImplementedError("PySCF EPH report supports singlets only.")

        from pyscf import eph, gto, scf
        from pyscf.eph.rhf import HARTREE2WAVENUMBER

        mol = gto.M(
            atom=geometry,
            basis=basis,
            charge=charge,
            spin=multiplicity - 1,
            unit="Angstrom",
            verbose=0,
        )
        mf = scf.RHF(mol)
        mf.mo_coeff = mo_coeff
        mf.mo_energy = mo_energy
        mf.mo_occ = mf.get_occ(mo_energy, mo_coeff)
        mf.e_tot = metadata.get("operator_hf_energy")
        mf.converged = True

        eph_matrix, omega = eph.EPH(mf).kernel(mo_rep=True)
        frequencies_hartree = np.asarray(omega, dtype=float)
        frequencies_cm1 = frequencies_hartree * HARTREE2WAVENUMBER
        active_orbitals = [int(index) for index in metadata["active_orbitals"]]
        active_diagonal = np.asarray(eph_matrix)[:, active_orbitals, active_orbitals]
        if np.max(np.abs(active_diagonal.imag), initial=0.0) > 1e-8:
            raise ValueError("pyscf.eph returned complex diagonal couplings.")
        active_diagonal = np.real(active_diagonal)
        couplings = np.empty((2 * len(active_orbitals), active_diagonal.shape[0]))
        couplings[0::2, :] = active_diagonal.T
        couplings[1::2, :] = active_diagonal.T
    else:
        modes = load_vibrational_modes(args.data_name, path_root=args.path_root)
        frequencies_cm1 = np.asarray(modes["frequencies_cm1"], dtype=float)
        frequencies_hartree = None
        couplings = np.asarray(np.load(args.electron_phonon_couplings), dtype=float)
    if couplings.ndim != 2:
        raise ValueError("electron-phonon couplings must be a 2D array.")
    if frequencies_cm1.size != couplings.shape[1]:
        raise ValueError(
            "Number of vibrational frequencies does not match coupling modes: "
            f"{frequencies_cm1.size} frequencies, {couplings.shape[1]} modes."
        )

    rows = mode_rows(frequencies_cm1, couplings, frequencies_hartree)
    print(f"Dataset: {args.data_name}")
    print(f"couplings shape: {couplings.shape}")
    print_rows(rows)
    if args.output is not None:
        write_csv(args.output, rows)
        print(f"Saved coupling report to {args.output}")


if __name__ == "__main__":
    main()
