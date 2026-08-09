"""Run exact qubit-representation ELPH MKCT spectra without NQS training."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

HARTREE_TO_EV = 27.211386245988


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compute exact coupled ELPH MKCT spectra from the qubit Hamiltonian "
            "representation, with optional SVD phonon encoding and no NQS training."
        )
    )
    parser.add_argument("--data-name", required=True)
    parser.add_argument("--molecule-root", default="molecules")
    parser.add_argument("--output-root", default=None)
    parser.add_argument(
        "--workflow",
        choices=("both", "encoded", "unencoded"),
        default="both",
        help="Run encoded, unencoded, or both qubit exact coupled spectra.",
    )
    parser.add_argument(
        "--encoding-strategy",
        choices=("svd", "identity", "load"),
        default="svd",
        help="How to obtain encoders for the encoded branch.",
    )
    parser.add_argument("--encoder-file", default=None)
    parser.add_argument("--phonon-cutoffs", default="7")
    parser.add_argument(
        "--elph-coupling-model",
        choices=("diagonal", "full-one-body"),
        default="diagonal",
        help="Use density-only g_i n_i coupling or full g_pq c†_p c_q coupling.",
    )
    parser.add_argument("--huang-rhys-cutoff", type=float, default=0.01)
    parser.add_argument("--full-levels", type=int, default=None)
    parser.add_argument("--encoded-levels", type=int, default=4)
    parser.add_argument("--encoder-macroiterations", type=int, default=50)
    parser.add_argument(
        "--encoder-backend",
        choices=("scipy", "cupy", "auto"),
        default="cupy",
    )
    parser.add_argument("--svd-energy-tol", type=float, default=1e-8)
    parser.add_argument("--svd-projector-tol", type=float, default=1e-4)
    parser.add_argument("--svd-projector-stability-tol", type=float, default=0.25)
    parser.add_argument("--svd-discarded-weight-tol", type=float, default=1e-6)
    parser.add_argument("--svd-cutoff-gap-tol", type=float, default=1e-10)
    parser.add_argument("--svd-stability-window", type=int, default=3)
    parser.add_argument(
        "--ground-backend",
        choices=("scipy", "cupy", "auto"),
        default="scipy",
    )
    parser.add_argument("--mkct-cutoff", type=int, default=70)
    parser.add_argument(
        "--pauli-materializer",
        choices=("direct", "optimizer"),
        default="direct",
        help=(
            "How to materialize exact qubit sparse matrices. 'direct' uses "
            "RAM-aware chunked Pauli application; 'optimizer' uses the legacy "
            "PartialSamplingOptimizer path."
        ),
    )
    parser.add_argument(
        "--pauli-chunk-size",
        default="auto",
        help="Chunk size for direct Pauli materialization, or 'auto'.",
    )
    parser.add_argument(
        "--pauli-memory-fraction",
        type=float,
        default=0.10,
        help="Fraction of currently available host RAM used for auto chunk sizing.",
    )
    parser.add_argument(
        "--pauli-memory-limit-gb",
        type=float,
        default=8.0,
        help="Hard cap in GB for auto direct-materializer temporary arrays.",
    )
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument(
        "--broadening-ev",
        type=float,
        default=0.0,
        help=(
            "0 saves the finite-CF stick spectrum on the grid; positive applies "
            "Gaussian/Lorentzian broadening."
        ),
    )
    parser.add_argument("--profile", choices=("gaussian", "lorentzian"), default="gaussian")
    return parser.parse_args()


def load_elph_phonon_encoders(path, n_modes):
    with np.load(path) as archive:
        if "encoders" in archive:
            encoders = np.asarray(archive["encoders"], dtype=np.complex128).copy()
            if encoders.ndim != 3 or encoders.shape[0] != n_modes:
                raise ValueError("'encoders' must have shape (n_modes, full, encoded).")
            return tuple(encoders[index] for index in range(n_modes))
        encoders = []
        for index in range(n_modes):
            key = f"encoder_{index}"
            if key not in archive:
                raise ValueError(
                    "Encoder file must contain 'encoders' or keys "
                    f"encoder_0 through encoder_{n_modes - 1}."
                )
            encoders.append(np.asarray(archive[key], dtype=np.complex128).copy())
    return tuple(encoders)


def electron_phonon_mode_count(couplings):
    couplings = np.asarray(couplings)
    if couplings.ndim == 1:
        return 1
    if couplings.ndim == 2:
        return couplings.shape[1]
    if couplings.ndim == 3:
        return couplings.shape[2]
    raise ValueError("electron-phonon couplings must be a 2D or 3D array.")


def resolve_filtered_modes(args):
    from aurora_mkct.elph import (
        calculate_pyscf_eph_couplings_and_frequencies,
        parse_phonon_cutoffs,
        select_huang_rhys_modes_for_couplings,
    )

    couplings, frequencies = calculate_pyscf_eph_couplings_and_frequencies(
        args.data_name,
        path_root=args.molecule_root,
        coupling_model=args.elph_coupling_model,
    )
    mode_axis = 1 if couplings.ndim == 2 else 2
    cutoffs = parse_phonon_cutoffs(
        args.phonon_cutoffs, n_modes=couplings.shape[mode_axis]
    )
    filtered_couplings, filtered_cutoffs, selected_modes, _, _ = (
        select_huang_rhys_modes_for_couplings(
            couplings,
            frequencies,
            cutoffs,
            cutoff=args.huang_rhys_cutoff,
        )
    )
    return (
        np.asarray(filtered_couplings),
        np.asarray(frequencies[selected_modes], dtype=float),
        tuple(int(value) for value in filtered_cutoffs),
        tuple(int(value) for value in selected_modes),
    )


def build_svd_encoders(args, output_dir, couplings, frequencies, phonon_cutoffs):
    from aurora_mkct.elph import (
        identity_phonon_encoders,
        load_active_space_states,
        load_electronic_hamiltonian,
        save_molecular_phonon_encoder_result,
        svd_molecular_phonon_encoders,
    )

    if args.encoding_strategy == "load":
        if args.encoder_file is None:
            raise ValueError("--encoder-file is required with --encoding-strategy load.")
        return load_elph_phonon_encoders(
            args.encoder_file,
            electron_phonon_mode_count(couplings),
        ), str(args.encoder_file)

    full_levels = (
        int(args.full_levels)
        if args.full_levels is not None
        else int(max(phonon_cutoffs) + 1)
    )
    if any(cutoff + 1 != full_levels for cutoff in phonon_cutoffs):
        raise ValueError(
            "SVD/identity encoding expects uniform local full levels. "
            "Pass matching --phonon-cutoffs or load explicit encoders."
        )
    if args.encoding_strategy == "identity":
        return (
            identity_phonon_encoders(
                electron_phonon_mode_count(couplings),
                full_levels,
                args.encoded_levels,
            ),
            "",
        )

    electronic_hamiltonian = load_electronic_hamiltonian(
        args.data_name, path_root=args.molecule_root
    )
    states = load_active_space_states(args.data_name, path_root=args.molecule_root)
    result = svd_molecular_phonon_encoders(
        electronic_hamiltonian,
        states,
        couplings,
        frequencies,
        full_levels,
        args.encoded_levels,
        macroiterations=args.encoder_macroiterations,
        energy_tol=args.svd_energy_tol,
        projector_tol=args.svd_projector_tol,
        projector_stability_tol=args.svd_projector_stability_tol,
        discarded_weight_tol=args.svd_discarded_weight_tol,
        cutoff_gap_tol=args.svd_cutoff_gap_tol,
        stability_window=args.svd_stability_window,
        backend=args.encoder_backend,
        verbose=True,
    )
    encoder_path, history_path, plot_path = save_molecular_phonon_encoder_result(
        output_dir / "svd_encoders.npz", result
    )
    print(
        "Saved SVD encoders: "
        f"{encoder_path}; history: {history_path}; plot: {plot_path}",
        flush=True,
    )
    return tuple(result["encoders"]), str(encoder_path)


def _available_host_ram_bytes():
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    if hasattr(os, "sysconf"):
        try:
            pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            return pages * page_size
        except (OSError, ValueError):
            pass
    return 2 * 1024**3


def _resolve_pauli_chunk_size(args, n_states):
    requested = str(getattr(args, "pauli_chunk_size", "auto")).strip().lower()
    if requested != "auto":
        chunk_size = int(requested)
        if chunk_size < 1:
            raise ValueError("--pauli-chunk-size must be positive or 'auto'.")
        return min(chunk_size, int(n_states))

    memory_fraction = float(getattr(args, "pauli_memory_fraction", 0.10))
    memory_limit_gb = float(getattr(args, "pauli_memory_limit_gb", 8.0))
    if not 0.0 < memory_fraction <= 1.0:
        raise ValueError("--pauli-memory-fraction must be in (0, 1].")
    if memory_limit_gb <= 0.0:
        raise ValueError("--pauli-memory-limit-gb must be positive.")
    available = _available_host_ram_bytes()
    budget = min(int(available * memory_fraction), int(memory_limit_gb * 1024**3))
    # Direct term application keeps source, destination, row, parity, and data
    # temporaries for one chunk. This is intentionally conservative.
    bytes_per_state = 128
    chunk_size = max(1024, budget // bytes_per_state)
    chunk_size = min(int(chunk_size), int(n_states), 1_000_000)
    print(
        "Direct Pauli materializer auto chunking: "
        f"available_ram={available / 1024**3:.3f} GiB, "
        f"budget={budget / 1024**3:.3f} GiB, chunk_size={chunk_size}.",
        flush=True,
    )
    return int(chunk_size)


def _term_masks(term):
    flip_mask = 0
    phase_mask = 0
    n_y = 0
    for index, label in term:
        if index >= 63:
            raise ValueError(
                "Direct Pauli materialization requires fewer than 63 qubits "
                "because restricted basis indices are stored in signed int64."
            )
        bit = 1 << int(index)
        if label in {"X", "Y"}:
            flip_mask |= bit
        if label in {"Y", "Z"}:
            phase_mask |= bit
        if label == "Y":
            n_y += 1
    return np.int64(flip_mask), np.int64(phase_mask), n_y


def _pauli_operator_to_restricted_sparse(operator, hilbert, chunk_size, label):
    from aurora_mkct.nqs.utils.hamiltonian_math import popcount_parity

    full_indices = np.asarray(hilbert.restricted2full_basis_idxs, dtype=np.int64)
    n_states = int(full_indices.size)
    shape = (n_states, n_states)
    pieces = []
    n_emitted = 0
    terms = list(operator.terms.items())
    print(
        f"Direct Pauli materializer for {label}: dim={n_states}, "
        f"terms={len(terms)}, chunk_size={chunk_size}.",
        flush=True,
    )
    for term_index, (term, coefficient) in enumerate(terms, start=1):
        coefficient = complex(coefficient)
        if coefficient == 0.0:
            continue
        flip_mask, phase_mask, n_y = _term_masks(term)
        y_phase = (1j) ** n_y
        term_pieces = []
        for start in range(0, n_states, chunk_size):
            stop = min(start + chunk_size, n_states)
            source = full_indices[start:stop]
            destination = np.bitwise_xor(source, flip_mask)
            rows = hilbert.full2restricted_idx(destination)
            valid = rows >= 0
            if not np.any(valid):
                continue
            cols = np.arange(start, stop, dtype=np.int64)[valid]
            rows = np.asarray(rows[valid], dtype=np.int64)
            selected_source = source[valid]
            parity = popcount_parity(
                np.bitwise_and(selected_source, phase_mask).reshape(-1, 1)
            ).reshape(-1)
            signs = parity.astype(np.float64)
            data = (coefficient * y_phase) * signs.astype(np.complex128)
            term_pieces.append(
                sp.coo_matrix((data, (rows, cols)), shape=shape, dtype=np.complex128)
            )
            n_emitted += int(data.size)
        if term_pieces:
            term_matrix = term_pieces[0]
            for piece in term_pieces[1:]:
                term_matrix = term_matrix + piece
            pieces.append(term_matrix.tocsr())
        if term_index == 1 or term_index == len(terms) or term_index % 250 == 0:
            print(
                f"  {label}: processed Pauli term {term_index}/{len(terms)}, "
                f"emitted_entries={n_emitted}.",
                flush=True,
            )
    if not pieces:
        return sp.csr_matrix(shape, dtype=np.complex128)
    matrix = pieces[0]
    for piece in pieces[1:]:
        matrix = matrix + piece
    matrix = matrix.tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    print(
        f"Direct Pauli materializer for {label} finished: nnz={matrix.nnz}.",
        flush=True,
    )
    return matrix


def _build_qubit_sparse_problem_direct(
    args,
    elph_qubit_hamiltonian,
    qubit_dipoles,
    hilbert,
):
    if hilbert.N >= 63:
        raise ValueError(
            "Exact qubit ELPH sparse materialization currently requires fewer "
            f"than 63 total qubits; got {hilbert.N}."
        )
    chunk_size = _resolve_pauli_chunk_size(args, hilbert.size)
    hamiltonian = _pauli_operator_to_restricted_sparse(
        elph_qubit_hamiltonian, hilbert, chunk_size, "Hamiltonian"
    )
    dipoles = [
        _pauli_operator_to_restricted_sparse(
            dipole, hilbert, chunk_size, f"dipole_{index}"
        )
        for index, dipole in enumerate(qubit_dipoles)
    ]
    return hamiltonian, dipoles


def _build_qubit_sparse_problem_optimizer(
    args,
    elph_qubit_hamiltonian,
    qubit_dipoles,
    phonon_widths,
    hilbert,
):
    from aurora_mkct.elph.elph_vmc import ElphModewisePhononWavefunction
    from aurora_mkct.nqs.optimizer.energy import PartialSamplingOptimizer

    # Legacy path retained as an escape hatch. It may allocate a dense
    # (basis_size, unique_YZ_strings) parity table on host RAM.
    wavefunction = ElphModewisePhononWavefunction(
        hilbert, phonon_widths, hidden_size=(1,), seed=0
    )
    opt = PartialSamplingOptimizer(
        wavefunction=wavefunction,
        qubit_hamiltonian=elph_qubit_hamiltonian,
        qubit_dipole_series=list(qubit_dipoles),
        pre_compute_H=False,
        normalise_psi=True,
        optimizer=torch.optim.Adam,
        optimizer_args={"lr": 1e-3},
        save_loc=str(Path(args.output_root or "result").resolve()),
        n_samples=1,
        n_samples_max=1,
        n_unq_samples_min=1,
        n_unq_samples_max=1,
        log_exact_energy=False,
        pauli_hamiltonian_dtype=np.float64,
    )
    full_indices = hilbert.restricted2full_basis_idxs
    opt.pauli_hamiltonian.update_H(full_indices, check_unseen=True, assume_unique=True)
    opt.pauli_hamiltonian.freeze_H()
    for index in range(len(qubit_dipoles)):
        opt.pauli_hamiltonian.update_dip_series(
            index, full_indices, check_unseen=True, assume_unique=True
        )
        opt.pauli_hamiltonian.freeze_dip_series(index)
    hamiltonian = sp.csr_matrix(
        opt.pauli_hamiltonian.get_restricted_H(), dtype=np.complex128
    )
    dipoles = [
        sp.csr_matrix(
            opt.pauli_hamiltonian.get_restricted_dip_series(index),
            dtype=np.complex128,
        )
        for index in range(len(qubit_dipoles))
    ]
    return hamiltonian, dipoles


def build_qubit_sparse_problem(args, couplings, frequencies, phonon_cutoffs, encoders):
    from aurora_mkct.elph import load_active_space_states
    from aurora_mkct.elph.elph_vmc import (
        ElphQubitHilbert,
        build_elph_vmc_qubit_hamiltonian,
    )
    from aurora_mkct.mkct.utils_mkct import _load_qubit_operator_artifacts

    states = load_active_space_states(args.data_name, path_root=args.molecule_root)
    qubit_hamiltonian, qubit_dipoles = _load_qubit_operator_artifacts(
        args.data_name, path_root=args.molecule_root
    )
    elph_qubit_hamiltonian, phonon_widths = build_elph_vmc_qubit_hamiltonian(
        qubit_hamiltonian,
        couplings,
        frequencies,
        phonon_cutoffs,
        states.shape[1],
        phonon_encoders=encoders,
    )
    hilbert = ElphQubitHilbert(states, sum(phonon_widths))
    materializer = getattr(args, "pauli_materializer", "direct")
    if materializer == "direct":
        hamiltonian, dipoles = _build_qubit_sparse_problem_direct(
            args, elph_qubit_hamiltonian, qubit_dipoles, hilbert
        )
    elif materializer == "optimizer":
        hamiltonian, dipoles = _build_qubit_sparse_problem_optimizer(
            args, elph_qubit_hamiltonian, qubit_dipoles, phonon_widths, hilbert
        )
    else:
        raise ValueError("pauli_materializer must be either 'direct' or 'optimizer'.")
    return hamiltonian, dipoles, tuple(int(width) for width in phonon_widths)


def solve_ground_state(hamiltonian, backend):
    from aurora_mkct.elph import exact_ground_state

    return exact_ground_state(hamiltonian, backend=backend)


def build_spectrum(hamiltonian, dipoles, psi0, energy, args):
    from aurora_mkct.mkct.mkctpy import CFMKCT
    from aurora_mkct.mkct.utils_mkct import _stick_spectrum

    omega_grid = np.linspace(0.0, float(args.xlim) / HARTREE_TO_EV, int(args.n_points))
    order = min(int(args.mkct_cutoff), int(hamiltonian.shape[0]))
    mkct = CFMKCT(
        H=hamiltonian,
        dip_sp_XYZ=dipoles,
        N_cutoff=order,
        psi0=np.asarray(psi0, dtype=np.complex128).reshape(-1),
        E0=float(energy),
    )
    mkct.build_jacobi()
    if args.broadening_ev > 0.0:
        result = mkct.spectrum(
            omega_grid,
            float(args.broadening_ev) / HARTREE_TO_EV,
            profile=args.profile,
        )
    else:
        result = _stick_spectrum(mkct, omega_grid)
    isotropic_raw = np.asarray(result["isotropic"], dtype=float)
    maximum = float(np.max(isotropic_raw)) if isotropic_raw.size else 0.0
    return {
        "N_cutoff": order,
        "energy_ev": omega_grid * HARTREE_TO_EV,
        "directional_raw": np.asarray(result["directional"], dtype=float),
        "isotropic_raw": isotropic_raw,
        "isotropic_normalized": (
            isotropic_raw / maximum if maximum > 0.0 else isotropic_raw.copy()
        ),
        "C0s": np.asarray(result["C0s"], dtype=float),
    }


def save_spectrum(output_dir, spectrum, metadata):
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "energy_elph_qubit_mkct.npy", spectrum["energy_ev"])
    np.save(
        output_dir / "intensity_elph_qubit_mkct.npy",
        spectrum["isotropic_normalized"],
    )
    np.save(
        output_dir / "intensity_raw_elph_qubit_mkct.npy",
        spectrum["isotropic_raw"],
    )
    np.save(
        output_dir / "directional_raw_elph_qubit_mkct.npy",
        spectrum["directional_raw"],
    )
    with (output_dir / "spectrum_elph_qubit_mkct.csv").open("w", newline="") as file:
        fieldnames = ["energy_ev", "isotropic_raw", "isotropic_normalized"] + [
            f"direction_{index}_raw"
            for index in range(spectrum["directional_raw"].shape[0])
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for grid_index, energy_ev in enumerate(spectrum["energy_ev"]):
            row = {
                "energy_ev": float(energy_ev),
                "isotropic_raw": float(spectrum["isotropic_raw"][grid_index]),
                "isotropic_normalized": float(
                    spectrum["isotropic_normalized"][grid_index]
                ),
            }
            for direction_index in range(spectrum["directional_raw"].shape[0]):
                row[f"direction_{direction_index}_raw"] = float(
                    spectrum["directional_raw"][direction_index, grid_index]
                )
            writer.writerow(row)
    with (output_dir / "metadata_elph_qubit_mkct.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=sorted(metadata))
        writer.writeheader()
        writer.writerow(metadata)
    plot_spectrum(output_dir / "spectrum_elph_qubit_mkct.png", spectrum, metadata)


def plot_spectrum(path, spectrum, metadata):
    import matplotlib.pyplot as plt

    energy = np.asarray(spectrum["energy_ev"], dtype=float)
    directional = np.asarray(spectrum["directional_raw"], dtype=float)
    maximum = float(np.max(spectrum["isotropic_raw"])) if energy.size else 0.0
    directional_normalized = (
        directional / maximum if maximum > 0.0 else directional.copy()
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
    axes[0].plot(
        energy,
        spectrum["isotropic_normalized"],
        color="black",
        linewidth=1.6,
        label="isotropic",
    )
    axes[0].set_ylabel("Normalized intensity")
    axes[0].set_title(
        f"{metadata['data_name']} {metadata['workflow']} "
        f"(dim={metadata['dimension']}, N={metadata['N_cutoff']})"
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    labels = "XYZ" if directional.shape[0] == 3 else None
    for direction_index, values in enumerate(directional_normalized):
        label = labels[direction_index] if labels else f"direction {direction_index}"
        axes[1].plot(energy, values, linewidth=1.2, label=label)
    axes[1].plot(
        energy,
        spectrum["isotropic_normalized"],
        color="black",
        linewidth=1.0,
        alpha=0.7,
        label="isotropic",
    )
    axes[1].set_xlabel("Excitation energy / eV")
    axes[1].set_ylabel("Directional / peak")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    axes[1].set_xlim(0.0, float(metadata["xlim"]))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_case(args, output_root, case, couplings, frequencies, phonon_cutoffs, selected_modes):
    encoded = case == "encoded"
    output_dir = output_root / ("qubit_mkct_svd_encoded" if encoded else "qubit_mkct_unencoded")
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder_path = ""
    encoders = None
    if encoded:
        encoders, encoder_path = build_svd_encoders(
            args, output_dir, couplings, frequencies, phonon_cutoffs
        )
    started = time.perf_counter()
    hamiltonian, dipoles, phonon_widths = build_qubit_sparse_problem(
        args, couplings, frequencies, phonon_cutoffs, encoders
    )
    build_elapsed = time.perf_counter() - started
    print(
        f"Built {case} qubit ELPH Hamiltonian: "
        f"dim={hamiltonian.shape[0]}, nnz={hamiltonian.nnz}, "
        f"phonon_widths={phonon_widths}",
        flush=True,
    )
    started = time.perf_counter()
    ground_energy, psi0 = solve_ground_state(hamiltonian, args.ground_backend)
    ground_elapsed = time.perf_counter() - started
    residual = float(np.linalg.norm(hamiltonian @ psi0 - ground_energy * psi0))
    print(
        f"Solved {case} exact qubit ELPH ground state in {ground_elapsed:.3f} s; "
        f"E0={ground_energy:.12f} Eh; residual={residual:.3e}",
        flush=True,
    )
    started = time.perf_counter()
    spectrum = build_spectrum(hamiltonian, dipoles, psi0, ground_energy, args)
    spectrum_elapsed = time.perf_counter() - started
    metadata = {
        "data_name": args.data_name,
        "workflow": f"elph_qubit_mkct_{case}",
        "encoding": bool(encoded),
        "encoding_strategy": args.encoding_strategy if encoded else "",
        "encoder_file": encoder_path,
        "selected_modes": ",".join(str(value) for value in selected_modes),
        "phonon_cutoffs": ",".join(str(value) for value in phonon_cutoffs),
        "phonon_widths": ",".join(str(value) for value in phonon_widths),
        "dimension": int(hamiltonian.shape[0]),
        "nnz": int(hamiltonian.nnz),
        "ground_energy": float(ground_energy),
        "ground_residual": residual,
        "N_cutoff": int(spectrum["N_cutoff"]),
        "xlim": float(args.xlim),
        "n_points": int(args.n_points),
        "broadening_ev": float(args.broadening_ev),
        "pauli_materializer": str(args.pauli_materializer),
        "pauli_chunk_size": str(args.pauli_chunk_size),
        "pauli_memory_fraction": float(args.pauli_memory_fraction),
        "pauli_memory_limit_gb": float(args.pauli_memory_limit_gb),
        "build_elapsed_s": float(build_elapsed),
        "ground_elapsed_s": float(ground_elapsed),
        "spectrum_elapsed_s": float(spectrum_elapsed),
        "C0s": ",".join(f"{value:.16e}" for value in spectrum["C0s"]),
    }
    save_spectrum(output_dir, spectrum, metadata)
    print(
        f"Saved {case} exact qubit ELPH MKCT spectrum under {output_dir}; "
        f"plot={output_dir / 'spectrum_elph_qubit_mkct.png'}",
        flush=True,
    )
    return case, spectrum, metadata


def save_overlay(output_root, results):
    if len(results) < 2:
        return
    import matplotlib.pyplot as plt

    output_root.mkdir(parents=True, exist_ok=True)
    energy = results[0][1]["energy_ev"]
    with (output_root / "qubit_mkct_overlay.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["energy_ev"] + [f"{case}_normalized" for case, _, _ in results])
        for index, energy_ev in enumerate(energy):
            writer.writerow(
                [float(energy_ev)]
                + [float(spectrum["isotropic_normalized"][index]) for _, spectrum, _ in results]
            )
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for case, spectrum, metadata in results:
        axis.plot(
            spectrum["energy_ev"],
            spectrum["isotropic_normalized"],
            linewidth=1.5,
            label=(
                f"{case}, dim={metadata['dimension']}, "
                f"E0={metadata['ground_energy']:.6f}"
            ),
        )
    axis.set_xlabel("Excitation energy / eV")
    axis.set_ylabel("Normalized intensity")
    axis.set_xlim(0.0, float(results[0][2]["xlim"]))
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_root / "qubit_mkct_overlay.png", dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    output_root = (
        Path(args.output_root)
        if args.output_root is not None
        else Path("result") / args.data_name / "elph_qubit_mkct"
    )
    args.output_root = str(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    couplings, frequencies, phonon_cutoffs, selected_modes = resolve_filtered_modes(args)
    cases = ("unencoded", "encoded") if args.workflow == "both" else (args.workflow,)
    results = [
        run_case(
            args,
            output_root,
            case,
            couplings,
            frequencies,
            phonon_cutoffs,
            selected_modes,
        )
        for case in cases
    ]
    save_overlay(output_root, results)
    print(f"Qubit exact ELPH MKCT workflow complete: {output_root}", flush=True)


if __name__ == "__main__":
    main()
