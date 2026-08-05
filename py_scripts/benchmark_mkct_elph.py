"""Benchmark the staged cost of MKCT electron-phonon spectra."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

parser = argparse.ArgumentParser(
    description="Time MKCT-ELPH setup, eigensolve, and optional CF-MKCT steps."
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
    "--phonon-cutoffs",
    default="1",
    help=(
        "Per-mode phonon Fock cutoffs. A single value is broadcast to all "
        "modes, e.g. 1 -> one quantum per mode (default: 1)."
    ),
)
parser.add_argument(
    "--electron-phonon-couplings",
    default=None,
    help=(
        "Optional .npy file containing explicit g[i, alpha] couplings. "
        "If omitted, pyscf.eph is timed and used."
    ),
)
parser.add_argument(
    "--skip-eigsh",
    action="store_true",
    help="Stop after Hamiltonian and dipole expansion.",
)
parser.add_argument(
    "--eigsh-tol",
    type=float,
    default=0.0,
    help="Tolerance passed to scipy.sparse.linalg.eigsh (default: 0.0).",
)
parser.add_argument(
    "--eigsh-maxiter",
    type=int,
    default=None,
    help="Optional maximum ARPACK iterations for the ground-state eigensolve.",
)
parser.add_argument(
    "--no-warm-start",
    action="store_true",
    help="Use ARPACK's default initial vector instead of electronic GS x vacuum.",
)
parser.add_argument(
    "--run-mkct",
    action="store_true",
    help="Also time one CF-MKCT recurrence at --n-cutoff.",
)
parser.add_argument(
    "--n-cutoff",
    type=int,
    default=10,
    help="CF-MKCT cutoff for --run-mkct (default: 10).",
)
parser.add_argument(
    "--output",
    type=Path,
    default=None,
    help="Optional CSV path for stage timings.",
)


def seconds_since(start):
    return time.perf_counter() - start


def sparse_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def format_bytes(count):
    count = float(count)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if count < 1024.0:
            return f"{count:.2f} {unit}"
        count /= 1024.0
    return f"{count:.2f} TiB"


def record(rows, stage, started, **metrics):
    elapsed = seconds_since(started)
    rows.append({"stage": stage, "seconds": elapsed, **metrics})
    metric_text = ", ".join(f"{key}={value}" for key, value in metrics.items())
    suffix = f" ({metric_text})" if metric_text else ""
    print(f"{stage:30s} {elapsed:10.3f} s{suffix}", flush=True)
    return elapsed


def save_rows(path, rows):
    fieldnames = ["stage", "seconds"]
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    args = parser.parse_args()

    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    from aurora_mkct.elph import (
        build_conventional_electron_phonon_hamiltonian,
        calculate_pyscf_eph_couplings_and_frequencies,
        load_active_space_states,
        parse_phonon_cutoffs,
    )
    from aurora_mkct.mkct.mkctpy import CFMKCT
    from aurora_mkct.mkct.utils_mkct import _load_mkct_operators

    rows = []
    total_started = time.perf_counter()
    print(f"Dataset: {args.data_name}")
    print(f"Path root: {args.path_root}")
    print(f"Requested phonon cutoffs: {args.phonon_cutoffs}")

    started = time.perf_counter()
    electronic_hamiltonian, electronic_dipoles = _load_mkct_operators(
        args.data_name, path_root=args.path_root, use_nqs=False
    )
    record(
        rows,
        "load electronic MKCT data",
        started,
        dim=electronic_hamiltonian.shape[0],
        nnz=electronic_hamiltonian.nnz,
        bytes=format_bytes(sparse_bytes(electronic_hamiltonian)),
        dipoles=len(electronic_dipoles),
    )

    started = time.perf_counter()
    states = load_active_space_states(args.data_name, path_root=args.path_root)
    record(rows, "reconstruct active states", started, states=states.shape)

    if args.electron_phonon_couplings is None:
        started = time.perf_counter()
        couplings, phonon_frequencies = calculate_pyscf_eph_couplings_and_frequencies(
            args.data_name, path_root=args.path_root
        )
        record(
            rows,
            "calculate pyscf.eph g",
            started,
            couplings=couplings.shape,
            frequencies=phonon_frequencies.shape,
        )
    else:
        started = time.perf_counter()
        couplings = np.load(args.electron_phonon_couplings)
        if couplings.ndim != 2:
            raise ValueError("electron-phonon couplings must be a 2D array.")
        _, phonon_frequencies = calculate_pyscf_eph_couplings_and_frequencies(
            args.data_name, path_root=args.path_root
        )
        if phonon_frequencies.size != couplings.shape[1]:
            raise ValueError(
                "Explicit electron-phonon couplings must include one column per "
                "PySCF vibrational mode."
            )
        record(rows, "load explicit g", started, couplings=couplings.shape)

    cutoffs = parse_phonon_cutoffs(args.phonon_cutoffs, n_modes=couplings.shape[1])
    phonon_dimension = int(np.prod([cutoff + 1 for cutoff in cutoffs], dtype=np.int64))
    coupled_dimension = electronic_hamiltonian.shape[0] * phonon_dimension
    print(
        "Product-space size: "
        f"electronic_dim={electronic_hamiltonian.shape[0]}, "
        f"modes={couplings.shape[1]}, phonon_dim={phonon_dimension}, "
        f"coupled_dim={coupled_dimension}"
    )

    started = time.perf_counter()
    elph_hamiltonian = build_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        couplings,
        cutoffs,
        phonon_frequencies=phonon_frequencies,
    )
    record(
        rows,
        "build elph Hamiltonian",
        started,
        dim=elph_hamiltonian.shape[0],
        nnz=elph_hamiltonian.nnz,
        bytes=format_bytes(sparse_bytes(elph_hamiltonian)),
    )

    started = time.perf_counter()
    phonon_identity = sp.identity(
        phonon_dimension, dtype=np.complex128, format="csr"
    )
    dipoles = [
        sp.kron(dipole, phonon_identity, format="csr")
        for dipole in electronic_dipoles
    ]
    record(
        rows,
        "expand dipoles",
        started,
        dipoles=len(dipoles),
        nnz=sum(dipole.nnz for dipole in dipoles),
        bytes=format_bytes(sum(sparse_bytes(dipole) for dipole in dipoles)),
    )

    ground_state = None
    ground_energy = None
    if not args.skip_eigsh:
        initial_state = None
        if not args.no_warm_start:
            started = time.perf_counter()
            electronic_energies, electronic_states = spla.eigsh(
                electronic_hamiltonian, k=1, which="SA"
            )
            phonon_vacuum = np.zeros(phonon_dimension, dtype=np.complex128)
            phonon_vacuum[0] = 1.0
            initial_state = np.kron(electronic_states[:, 0], phonon_vacuum)
            initial_state /= np.linalg.norm(initial_state)
            record(
                rows,
                "build warm-start vector",
                started,
                electronic_E0=f"{electronic_energies[0].item():.12f}",
            )

        started = time.perf_counter()
        try:
            energies, states = spla.eigsh(
                elph_hamiltonian,
                k=1,
                which="SA",
                v0=initial_state,
                tol=args.eigsh_tol,
                maxiter=args.eigsh_maxiter,
            )
        except spla.ArpackNoConvergence as error:
            record(
                rows,
                "solve elph ground state",
                started,
                status="no convergence",
                converged=len(error.eigenvalues),
            )
            raise
        else:
            ground_state = states[:, 0]
            ground_energy = energies[0].item()
            record(
                rows,
                "solve elph ground state",
                started,
                E0=f"{ground_energy:.12f}",
            )

    if args.run_mkct:
        if ground_state is None:
            raise ValueError("--run-mkct requires eigsh; remove --skip-eigsh.")
        started = time.perf_counter()
        model = CFMKCT(
            H=elph_hamiltonian,
            dip_sp_XYZ=dipoles,
            N_cutoff=args.n_cutoff,
            psi0=ground_state,
            E0=ground_energy,
        )
        model.build_jacobi()
        record(
            rows,
            "build CF-MKCT Jacobi",
            started,
            N_cutoff=args.n_cutoff,
            directions=len(dipoles),
        )

    record(rows, "total", total_started)
    if args.output is not None:
        save_rows(args.output, rows)
        print(f"Saved timings to {args.output}")


if __name__ == "__main__":
    main()
