#!/usr/bin/env python
"""Diagnose multireference character from FCI electronic-structure data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aurora_mkct.chem import MolecularData
from aurora_mkct.chem.utils_geometry import generate_mol_data
from aurora_mkct.filenames import molecule_basis_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute FCI-only multireference diagnostics from natural "
            "occupations, generating missing PySCF electronic data when needed."
        )
    )
    parser.add_argument("--molecule", action="append", default=[])
    parser.add_argument("--data-name", action="append", default=[])
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--active-electrons", type=int, default=None)
    parser.add_argument("--active-orbitals", default="sto3g_equivalent")
    parser.add_argument("--molecules-root", default="molecules")
    parser.add_argument(
        "--output-dir",
        default="result/fci_multireference_character",
    )
    parser.add_argument("--occ-tol", type=float, default=0.02)
    parser.add_argument("--max-sector-dim", type=int, default=5000)
    parser.add_argument("--generate-missing", dest="generate_missing", action="store_true")
    parser.add_argument("--no-generate-missing", dest="generate_missing", action="store_false")
    parser.set_defaults(generate_missing=True)
    return parser.parse_args()


def parse_active_orbitals(value: str):
    if value.lower() in {"none", "all"}:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def infer_request_from_data_name(data_name: str, basis: str):
    parts = data_name.rsplit("_", 4)
    if len(parts) != 5:
        raise ValueError(
            f"Cannot infer molecule/active-space request from data name {data_name!r}."
        )
    molecule, _basis_tag, active_electrons, active_orbitals, backend = parts
    if backend != "pyscf":
        raise ValueError(f"Only PySCF generation is supported; got backend {backend!r}.")
    return molecule, basis, int(active_electrons), int(active_orbitals)


def candidate_data_names(args: argparse.Namespace) -> list[str]:
    names = list(args.data_name)
    active_orbitals = parse_active_orbitals(str(args.active_orbitals))
    for molecule in args.molecule:
        names.append(
            molecule_basis_name(
                molecule,
                args.basis,
                args.active_electrons,
                active_orbitals,
                backend="pyscf",
            )
        )
    if names:
        return list(dict.fromkeys(names))
    root = Path(args.molecules_root)
    return sorted(
        path.name for path in root.glob("*_pyscf") if path.is_dir()
    )


def generate_dataset_if_needed(data_name: str, args: argparse.Namespace) -> tuple[str, str]:
    dataset_dir = Path(args.molecules_root) / data_name
    metadata_path = dataset_dir / f"{data_name}_active_space.json"
    hdf5_path = dataset_dir / f"{data_name}.hdf5"
    if metadata_path.exists() and hdf5_path.exists():
        return data_name, "cached"
    if not args.generate_missing:
        return data_name, "missing"

    molecule, basis, active_electrons, active_orbitals = infer_request_from_data_name(
        data_name, args.basis
    )
    started = time.perf_counter()
    resolved = generate_mol_data(
        molecule,
        path_root=args.molecules_root,
        basis=basis,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
        backend="pyscf",
        run_scf=True,
        run_mp2=False,
        run_cisd=False,
        run_ccsd=False,
        run_ccsd_t=False,
        run_fci=True,
        use_cache=True,
    )
    return resolved, f"generated_pyscf_seconds={time.perf_counter() - started:.1f}"


def load_metadata(data_name: str, molecules_root: str) -> dict:
    path = Path(molecules_root) / data_name / f"{data_name}_active_space.json"
    with path.open() as handle:
        return json.load(handle)


def load_molecule(data_name: str, molecules_root: str) -> MolecularData:
    return MolecularData(
        path=str(Path(molecules_root) / data_name),
        filename=data_name,
    )


def active_sector_states(metadata: dict) -> np.ndarray:
    import netket as nk

    n_alpha = int(metadata["n_alpha"])
    n_beta = int(metadata["n_beta"])
    n_spin_orbitals = 2 * len(metadata["active_orbitals"])
    hi = nk.hilbert.Fock(n_max=1, N=n_spin_orbitals)
    states = np.asarray(hi.all_states(), dtype=np.int8)
    mask = (
        (states[:, 0::2].sum(axis=1) == n_alpha)
        & (states[:, 1::2].sum(axis=1) == n_beta)
    )
    sector_states = states[mask]
    expected = int(metadata["sector_dimension"])
    if sector_states.shape[0] != expected:
        raise ValueError(
            f"Active-sector dimension mismatch: reconstructed "
            f"{sector_states.shape[0]}, metadata {expected}."
        )
    return sector_states


def load_active_hamiltonian(data_name: str, molecules_root: str, metadata: dict):
    dataset_dir = Path(molecules_root) / data_name
    path = dataset_dir / f"{data_name}_ham_sp.pkl"
    if path.exists():
        with path.open("rb") as handle:
            return sp.csr_matrix(pickle.load(handle), dtype=np.complex128)

    qubit_path = dataset_dir / f"{data_name}_qubit_hamiltonian.pkl"
    if not qubit_path.exists():
        raise FileNotFoundError(f"Missing active Hamiltonian artifact: {path}")

    import netket as nk
    from aurora_mkct.ops import PauliStrings

    states = active_sector_states(metadata)
    n_spin_orbitals = states.shape[1]
    weights = 1 << np.arange(n_spin_orbitals - 1, -1, -1, dtype=np.int64)
    sector_indices = np.asarray(states, dtype=np.int64) @ weights
    hi = nk.hilbert.Fock(n_max=1, N=n_spin_orbitals)
    with qubit_path.open("rb") as handle:
        qubit_hamiltonian = pickle.load(handle)
    full_hamiltonian = PauliStrings.from_aurora_mkct(hi, qubit_hamiltonian).to_sparse()
    return full_hamiltonian[sector_indices][:, sector_indices].tocsr()


def solve_fci_ground_state(hamiltonian, max_sector_dim: int):
    dimension = hamiltonian.shape[0]
    if dimension > max_sector_dim:
        raise ValueError(
            f"sector_dimension={dimension} exceeds --max-sector-dim={max_sector_dim}"
        )
    if dimension <= 2000:
        values, vectors = np.linalg.eigh(hamiltonian.toarray())
        return float(np.real(values[0])), np.asarray(vectors[:, 0], dtype=np.complex128)
    values, vectors = spla.eigsh(hamiltonian, k=1, which="SA")
    return float(np.real(values[0])), np.asarray(vectors[:, 0], dtype=np.complex128)


def apply_one_body(state: np.ndarray, create: int, annihilate: int):
    if state[annihilate] == 0:
        return None, 0
    if create != annihilate and state[create] == 1:
        return None, 0
    new_state = state.copy()
    sign = -1 if int(new_state[:annihilate].sum()) % 2 else 1
    new_state[annihilate] = 0
    sign *= -1 if int(new_state[:create].sum()) % 2 else 1
    new_state[create] = 1
    return tuple(int(x) for x in new_state), sign


def active_fci_one_rdm(states: np.ndarray, vector: np.ndarray) -> np.ndarray:
    n_spin_orbitals = states.shape[1]
    n_spatial = n_spin_orbitals // 2
    index_by_state = {tuple(int(x) for x in state): i for i, state in enumerate(states)}
    gamma_spin = np.zeros((n_spin_orbitals, n_spin_orbitals), dtype=np.complex128)

    # gamma[p, q] = <a_p^\dagger a_q>; off-diagonal coherences carry the
    # fermionic sign from annihilating q before creating p in the saved basis.
    for ket_index, state in enumerate(states):
        ket_coeff = vector[ket_index]
        if abs(ket_coeff) == 0:
            continue
        for q in range(n_spin_orbitals):
            for p in range(n_spin_orbitals):
                new_state, sign = apply_one_body(state, p, q)
                if new_state is None:
                    continue
                bra_index = index_by_state.get(new_state)
                if bra_index is not None:
                    gamma_spin[p, q] += np.conjugate(vector[bra_index]) * ket_coeff * sign

    gamma_spatial = np.zeros((n_spatial, n_spatial), dtype=np.complex128)
    for p in range(n_spatial):
        for q in range(n_spatial):
            gamma_spatial[p, q] = gamma_spin[2 * p, 2 * q] + gamma_spin[2 * p + 1, 2 * q + 1]
    return gamma_spatial


def natural_occupation_metrics(one_rdm, n_electrons: int, occ_tol: float) -> dict:
    rdm = np.asarray(one_rdm, dtype=np.complex128)
    rdm = 0.5 * (rdm + rdm.conjugate().T)
    max_imag = float(np.max(np.abs(rdm.imag))) if rdm.size else 0.0
    occupations = np.linalg.eigvalsh(rdm).real
    occupations = np.sort(np.clip(occupations, 0.0, 2.0))[::-1]
    trace = float(np.sum(occupations))
    fractional = (occupations > occ_tol) & (occupations < 2.0 - occ_tol)
    occupied = occupations[occupations > 1.0]
    virtual = occupations[occupations <= 1.0]
    frontier_gap = np.nan
    if occupied.size and virtual.size:
        frontier_gap = float(occupied[-1] - virtual[0])
    probabilities = np.clip(occupations / 2.0, 1e-15, 1.0 - 1e-15)
    entropy = float(-np.sum(probabilities * np.log(probabilities) + (1.0 - probabilities) * np.log(1.0 - probabilities)))
    unpaired = float(np.sum(occupations * (2.0 - occupations)))
    return {
        "natural_occupations": occupations.tolist(),
        "rdm_trace": trace,
        "rdm_trace_error": float(abs(trace - n_electrons)),
        "rdm_max_imaginary": max_imag,
        "fractional_occupation_count": int(np.count_nonzero(fractional)),
        "frontier_occupation_gap": frontier_gap,
        "effective_unpaired_electrons": unpaired,
        "natural_orbital_entropy": entropy,
    }


def reference_weight(states: np.ndarray, vector: np.ndarray, metadata: dict) -> float:
    n_alpha = int(metadata["n_alpha"])
    n_beta = int(metadata["n_beta"])
    hf = np.zeros(states.shape[1], dtype=np.int8)
    hf[0 : 2 * n_alpha : 2] = 1
    hf[1 : 2 * n_beta : 2] = 1
    matches = np.flatnonzero(np.all(states == hf, axis=1))
    if matches.size == 0:
        return math.nan
    return float(abs(vector[int(matches[0])]) ** 2)


def classify(metrics: dict, ref_weight: float) -> tuple[str, str]:
    reasons = []
    if metrics["fractional_occupation_count"] >= 4:
        reasons.append("at least four fractional natural occupations")
    if metrics["effective_unpaired_electrons"] > 2.0:
        reasons.append("effective unpaired electron count > 2")
    if metrics["natural_orbital_entropy"] > 1.0:
        reasons.append("natural-orbital entropy > 1")
    if not math.isnan(ref_weight) and ref_weight < 0.85:
        reasons.append("HF determinant weight < 0.85")
    if reasons:
        return "strong_multireference", "; ".join(reasons)

    reasons = []
    if metrics["fractional_occupation_count"] > 0:
        reasons.append("fractional natural occupations present")
    if metrics["effective_unpaired_electrons"] > 0.5:
        reasons.append("effective unpaired electron count > 0.5")
    if metrics["natural_orbital_entropy"] > 0.25:
        reasons.append("natural-orbital entropy > 0.25")
    if not math.isnan(ref_weight) and ref_weight < 0.95:
        reasons.append("HF determinant weight < 0.95")
    if reasons:
        return "moderate_multireference", "; ".join(reasons)
    return "single_reference", "FCI occupations are close to closed-shell idempotent"


def analyze_dataset(data_name: str, args: argparse.Namespace) -> dict:
    row = {
        "data_name": data_name,
        "status": "ok",
        "generation_status": "",
        "failure_reason": "",
    }
    try:
        data_name, row["generation_status"] = generate_dataset_if_needed(data_name, args)
        row["data_name"] = data_name
        metadata = load_metadata(data_name, args.molecules_root)
        row.update({
            "molecule": metadata.get("structure_name", data_name),
            "basis": metadata.get("basis", ""),
            "N_e": int(metadata.get("total_electrons", metadata["active_electrons"])),
            "active_electrons": int(metadata["active_electrons"]),
            "active_orbitals": len(metadata["active_orbitals"]),
            "sector_dimension": int(metadata["sector_dimension"]),
        })

        rdm_source = "active_sector_fci_vector"
        fci_energy = metadata.get("active_fci_energy")
        ref_wt = math.nan
        molecule = None
        try:
            molecule = load_molecule(data_name, args.molecules_root)
            if molecule.fci_one_rdm is not None:
                one_rdm = molecule.fci_one_rdm
                rdm_source = "persisted_fci_one_rdm"
                fci_energy = molecule.fci_energy
            else:
                one_rdm = None
        except Exception as error:
            row["hdf5_warning"] = f"{type(error).__name__}: {error}"
            one_rdm = None

        if one_rdm is None:
            states = active_sector_states(metadata)
            hamiltonian = load_active_hamiltonian(data_name, args.molecules_root, metadata)
            fci_energy, vector = solve_fci_ground_state(hamiltonian, args.max_sector_dim)
            one_rdm = active_fci_one_rdm(states, vector)
            ref_wt = reference_weight(states, vector, metadata)

        metrics = natural_occupation_metrics(
            one_rdm,
            int(metadata["active_electrons"]),
            args.occ_tol,
        )
        label, reason = classify(metrics, ref_wt)
        row.update(metrics)
        row.update({
            "fci_energy": "" if fci_energy is None else float(np.real(fci_energy)),
            "fci_rdm_source": rdm_source,
            "hf_determinant_weight": ref_wt,
            "classification": label,
            "classification_reason": reason,
        })
    except Exception as error:
        row["status"] = "failed"
        row["failure_reason"] = f"{type(error).__name__}: {error}"
    return row


def write_outputs(rows: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_keys = []
    for row in rows:
        for key in row:
            if key not in all_keys:
                all_keys.append(key)

    csv_path = output_dir / "fci_multireference_metrics.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_keys)
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "fci_multireference_metrics.json"
    with json_path.open("w") as handle:
        json.dump(rows, handle, indent=2)

    report_path = output_dir / "fci_multireference_report.md"
    with report_path.open("w") as handle:
        handle.write("# FCI Multireference Character Report\n\n")
        handle.write("| Data set | N_e | Active space | Classification | Reason |\n")
        handle.write("|---|---:|---:|---|---|\n")
        for row in rows:
            active = f"{row.get('active_electrons', '')}e/{row.get('active_orbitals', '')}o"
            handle.write(
                f"| {row.get('data_name', '')} | {row.get('N_e', '')} | "
                f"{active} | {row.get('classification', row.get('status', ''))} | "
                f"{row.get('classification_reason', row.get('failure_reason', ''))} |\n"
            )


def main() -> None:
    args = parse_args()
    rows = [analyze_dataset(data_name, args) for data_name in candidate_data_names(args)]
    write_outputs(rows, Path(args.output_dir))
    print(f"Wrote {len(rows)} FCI multireference rows to {args.output_dir}")


if __name__ == "__main__":
    main()
