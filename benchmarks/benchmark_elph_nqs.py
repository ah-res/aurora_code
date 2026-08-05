"""Benchmark small Holstein electron-phonon NQS backends.

The benchmark compares exact diagonalization, the dense full-product NQS
reference, and the mixed-radix autoregressive NQS on explicit product bases.
Optional variational-encoder runs compare the encoded Hamiltonian and a
mixed-radix NQS trained on that encoded basis against a higher-cutoff reference.
"""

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

import numpy as np
import scipy.sparse as sp
import torch

from aurora_mkct.elph import (
    ProductElectronPhononBasis,
    build_spinless_holstein_hamiltonian,
    exact_ground_state,
    mixed_radix_state_table,
    phonon_basis,
    phonon_displacement,
    phonon_number,
    run_variational_encoder_macroiterations,
    train_full_product_nqs,
    train_mixed_radix_elph_nqs,
)


SUMMARY_COLUMNS = [
    "case",
    "backend",
    "coupling",
    "dimension",
    "energy",
    "error_vs_reference",
    "error_vs_same_basis_exact",
    "overlap_same_basis_exact",
    "seconds",
    "train_seconds",
    "eval_seconds",
    "parameters",
]


def _float_list(text):
    return [float(value) for value in str(text).split(",") if value.strip()]


def _int_list(text):
    return [int(value) for value in str(text).split(",") if value.strip()]


def _parameter_count(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


def _seconds_since(started):
    return time.perf_counter() - started


def _state_overlap(left, right):
    left = np.asarray(left, dtype=np.complex128).reshape(-1)
    right = np.asarray(right, dtype=np.complex128).reshape(-1)
    return float(abs(np.vdot(left, right)))


def _add_row(rows, **values):
    rows.append(values)
    return values


def _format_value(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _print_rows(rows):
    if not rows:
        return
    columns = SUMMARY_COLUMNS
    widths = {
        column: max(
            len(column),
            *(len(_format_value(row.get(column, ""))) for row in rows),
        )
        for column in columns
    }
    header = "  ".join(column.ljust(widths[column]) for column in columns)
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            "  ".join(
                _format_value(row.get(column, "")).ljust(widths[column])
                for column in columns
            )
        )


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(SUMMARY_COLUMNS)
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sanitize_filename(value):
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
    return "".join(character if character in allowed else "_" for character in value)


def _evaluate_full_product_model(model, hamiltonian):
    started = time.perf_counter()
    with torch.no_grad():
        state = model.psi().detach().cpu().numpy().astype(np.complex128)
    energy = float(np.real(np.vdot(state, hamiltonian @ state)))
    return state, energy, _seconds_since(started)


def _evaluate_mixed_radix_model(model, hamiltonian, basis):
    labels = torch.as_tensor(mixed_radix_state_table(basis), dtype=torch.long)
    started = time.perf_counter()
    with torch.no_grad():
        state = model.psi(labels, normalize=True).detach().cpu().numpy()
    energy = float(np.real(np.vdot(state, hamiltonian @ state)))
    return state.astype(np.complex128), energy, _seconds_since(started)


def _plot_histories(histories, plot_dir):
    if not histories:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)
    for entry in histories:
        steps = np.arange(1, len(entry["history"]) + 1)
        fig, axis = plt.subplots(figsize=(7.0, 4.5))
        axis.plot(steps, entry["history"], label="NQS training energy")
        if entry.get("same_basis_exact") is not None:
            axis.axhline(
                entry["same_basis_exact"],
                color="black",
                linestyle="--",
                linewidth=1.0,
                label="same-basis exact",
            )
        if entry.get("reference_exact") is not None:
            axis.axhline(
                entry["reference_exact"],
                color="tab:red",
                linestyle=":",
                linewidth=1.0,
                label="higher-cutoff reference",
            )
        axis.set_xlabel("training step")
        axis.set_ylabel("energy")
        axis.set_title(f"{entry['case']} / {entry['backend']}")
        axis.legend()
        axis.grid(True, alpha=0.25)
        fig.tight_layout()
        filename = _sanitize_filename(f"{entry['case']}_{entry['backend']}.png")
        fig.savefig(plot_dir / filename, dpi=160)
        plt.close(fig)


def _mode_operator(local_operator, mode_index, dimensions):
    result = None
    for index, dimension in enumerate(dimensions):
        factor = (
            sp.csr_matrix(local_operator, dtype=np.complex128)
            if index == mode_index
            else sp.identity(dimension, dtype=np.complex128, format="csr")
        )
        result = factor if result is None else sp.kron(result, factor, format="csr")
    return result


def _build_spin_boson_hamiltonian(args, cutoff, coupling):
    """Build a spin-boson model with sigma_z displacement coupling."""
    n_modes = int(args.n_modes)
    cutoff = int(cutoff)
    dimensions = tuple([cutoff + 1] * n_modes)
    phonon_dimension = int(np.prod(dimensions, dtype=np.int64))
    phonon_identity = sp.identity(
        phonon_dimension, dtype=np.complex128, format="csr"
    )
    spin_identity = sp.identity(2, dtype=np.complex128, format="csr")
    sigma_x = sp.csr_matrix([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sigma_z = sp.csr_matrix([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    spin_hamiltonian = 0.5 * args.bias * sigma_z - 0.5 * args.tunneling * sigma_x
    hamiltonian = sp.kron(spin_hamiltonian, phonon_identity, format="csr")
    for mode_index in range(n_modes):
        number = _mode_operator(phonon_number(cutoff), mode_index, dimensions)
        displacement = _mode_operator(
            phonon_displacement(cutoff), mode_index, dimensions
        )
        hamiltonian += args.omega * sp.kron(spin_identity, number, format="csr")
        coefficient = float(coupling) * args.omega
        if coefficient != 0.0:
            hamiltonian += coefficient * sp.kron(
                sigma_z, displacement, format="csr"
            )
    spin_states = np.asarray([[1, 0], [0, 1]], dtype=np.int8)
    basis = ProductElectronPhononBasis(spin_states, phonon_basis([cutoff] * n_modes))
    return hamiltonian.tocsr(), basis


def _build_benchmark_hamiltonian(args, cutoff, coupling):
    if args.system == "holstein":
        return build_spinless_holstein_hamiltonian(
            n_sites=args.n_sites,
            phonon_cutoff=cutoff,
            n_electrons=args.n_electrons,
            hopping=args.hopping,
            omega=args.omega,
            coupling=coupling,
            periodic=not args.open_boundary,
        )
    if args.system == "spin_boson":
        return _build_spin_boson_hamiltonian(args, cutoff, coupling)
    raise ValueError(f"unsupported benchmark system: {args.system}")


def _benchmark_direct_basis(args, rows, histories, coupling, case_name):
    ref_started = time.perf_counter()
    reference_hamiltonian, _ = _build_benchmark_hamiltonian(
        args, args.reference_phonon_cutoff, coupling
    )
    reference_energy, _ = exact_ground_state(reference_hamiltonian)
    reference_seconds = _seconds_since(ref_started)
    _add_row(
        rows,
        case=case_name,
        backend="reference_exact",
        coupling=coupling,
        dimension=reference_hamiltonian.shape[0],
        energy=reference_energy,
        error_vs_reference=0.0,
        seconds=reference_seconds,
        parameters=0,
    )

    target_started = time.perf_counter()
    hamiltonian, basis = _build_benchmark_hamiltonian(
        args, args.phonon_cutoff, coupling
    )
    exact_energy, exact_state = exact_ground_state(hamiltonian)
    exact_seconds = _seconds_since(target_started)
    _add_row(
        rows,
        case=case_name,
        backend="target_exact",
        coupling=coupling,
        dimension=hamiltonian.shape[0],
        energy=exact_energy,
        error_vs_reference=exact_energy - reference_energy,
        error_vs_same_basis_exact=0.0,
        overlap_same_basis_exact=1.0,
        seconds=exact_seconds,
        parameters=0,
    )

    full_started = time.perf_counter()
    full_model, full_state, full_energy, full_history = train_full_product_nqs(
        hamiltonian,
        n_epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
    )
    full_train_seconds = _seconds_since(full_started)
    full_state, full_energy, full_eval_seconds = _evaluate_full_product_model(
        full_model, hamiltonian
    )
    histories.append(
        {
            "case": case_name,
            "backend": "full_product_nqs",
            "history": full_history,
            "same_basis_exact": exact_energy,
            "reference_exact": reference_energy,
        }
    )
    _add_row(
        rows,
        case=case_name,
        backend="full_product_nqs",
        coupling=coupling,
        dimension=hamiltonian.shape[0],
        energy=full_energy,
        error_vs_reference=full_energy - reference_energy,
        error_vs_same_basis_exact=full_energy - exact_energy,
        overlap_same_basis_exact=_state_overlap(full_state, exact_state),
        seconds=full_train_seconds + full_eval_seconds,
        train_seconds=full_train_seconds,
        eval_seconds=full_eval_seconds,
        parameters=_parameter_count(full_model),
        initial_energy=full_history[0],
        final_history_energy=full_history[-1],
    )

    for hidden_size in args.hidden_sizes:
        mixed_started = time.perf_counter()
        model, state, energy, history = train_mixed_radix_elph_nqs(
            hamiltonian,
            basis,
            n_epochs=args.epochs,
            lr=args.lr,
            hidden_size=(hidden_size,),
            seed=args.seed,
        )
        train_seconds = _seconds_since(mixed_started)
        state, energy, eval_seconds = _evaluate_mixed_radix_model(
            model, hamiltonian, basis
        )
        backend = f"mixed_radix_h{hidden_size}"
        histories.append(
            {
                "case": case_name,
                "backend": backend,
                "history": history,
                "same_basis_exact": exact_energy,
                "reference_exact": reference_energy,
            }
        )
        _add_row(
            rows,
            case=case_name,
            backend=backend,
            coupling=coupling,
            dimension=hamiltonian.shape[0],
            energy=energy,
            error_vs_reference=energy - reference_energy,
            error_vs_same_basis_exact=energy - exact_energy,
            overlap_same_basis_exact=_state_overlap(state, exact_state),
            seconds=train_seconds + eval_seconds,
            train_seconds=train_seconds,
            eval_seconds=eval_seconds,
            parameters=_parameter_count(model),
            initial_energy=history[0],
            final_history_energy=history[-1],
        )


def _benchmark_encoded_basis(args, rows, histories, coupling, case_name):
    started = time.perf_counter()
    reference_hamiltonian, _ = build_spinless_holstein_hamiltonian(
        n_sites=args.n_sites,
        phonon_cutoff=args.full_phonon_levels - 1,
        n_electrons=args.n_electrons,
        hopping=args.hopping,
        omega=args.omega,
        coupling=coupling,
        periodic=not args.open_boundary,
    )
    reference_energy, _ = exact_ground_state(reference_hamiltonian)
    _add_row(
        rows,
        case=case_name,
        backend="encoded_reference_exact",
        coupling=coupling,
        dimension=reference_hamiltonian.shape[0],
        energy=reference_energy,
        error_vs_reference=0.0,
        seconds=_seconds_since(started),
        parameters=0,
    )

    started = time.perf_counter()
    result = run_variational_encoder_macroiterations(
        n_sites=args.n_sites,
        full_phonon_levels=args.full_phonon_levels,
        encoded_phonon_levels=args.encoded_phonon_levels,
        n_electrons=args.n_electrons,
        hopping=args.hopping,
        omega=args.omega,
        coupling=coupling,
        periodic=not args.open_boundary,
        macroiterations=args.macroiterations,
    )
    encoded_energy = float(result["energy"])
    encoded_state = result["psi0"]
    encoded_hamiltonian = result["hamiltonian"]
    encoded_basis = result["basis"]
    _add_row(
        rows,
        case=case_name,
        backend="encoded_exact",
        coupling=coupling,
        dimension=encoded_hamiltonian.shape[0],
        energy=encoded_energy,
        error_vs_reference=encoded_energy - reference_energy,
        error_vs_same_basis_exact=0.0,
        overlap_same_basis_exact=1.0,
        seconds=_seconds_since(started),
        parameters=0,
        macroiterations=len(result["history"]),
    )

    for hidden_size in args.hidden_sizes:
        started = time.perf_counter()
        model, state, energy, history = train_mixed_radix_elph_nqs(
            encoded_hamiltonian,
            encoded_basis,
            n_epochs=args.epochs,
            lr=args.lr,
            hidden_size=(hidden_size,),
            seed=args.seed,
        )
        train_seconds = _seconds_since(started)
        state, energy, eval_seconds = _evaluate_mixed_radix_model(
            model, encoded_hamiltonian, encoded_basis
        )
        backend = f"encoded_mixed_radix_h{hidden_size}"
        histories.append(
            {
                "case": case_name,
                "backend": backend,
                "history": history,
                "same_basis_exact": encoded_energy,
                "reference_exact": reference_energy,
            }
        )
        _add_row(
            rows,
            case=case_name,
            backend=backend,
            coupling=coupling,
            dimension=encoded_hamiltonian.shape[0],
            energy=energy,
            error_vs_reference=energy - reference_energy,
            error_vs_same_basis_exact=energy - encoded_energy,
            overlap_same_basis_exact=_state_overlap(state, encoded_state),
            seconds=train_seconds + eval_seconds,
            train_seconds=train_seconds,
            eval_seconds=eval_seconds,
            parameters=_parameter_count(model),
            initial_energy=history[0],
            final_history_energy=history[-1],
        )


def get_parser():
    parser = argparse.ArgumentParser(
        description="Benchmark small electron-phonon NQS backends."
    )
    parser.add_argument(
        "--system",
        choices=("holstein", "spin_boson"),
        default="holstein",
        help="Benchmark Hamiltonian family.",
    )
    parser.add_argument("--n-sites", type=int, default=2)
    parser.add_argument("--n-electrons", type=int, default=1)
    parser.add_argument("--n-modes", type=int, default=1)
    parser.add_argument("--phonon-cutoff", type=int, default=3)
    parser.add_argument("--reference-phonon-cutoff", type=int, default=3)
    parser.add_argument("--hopping", type=float, default=1.0)
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--bias", type=float, default=0.0)
    parser.add_argument("--tunneling", type=float, default=1.0)
    parser.add_argument("--couplings", default="0.2,0.5,1.0")
    parser.add_argument("--open-boundary", action="store_true", default=True)
    parser.add_argument(
        "--periodic",
        action="store_false",
        dest="open_boundary",
        help="Use the periodic final hopping link.",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-sizes", default="8,16")
    parser.add_argument(
        "--include-encoded",
        action="store_true",
        help="Also benchmark variational-encoder plus mixed-radix NQS paths.",
    )
    parser.add_argument("--full-phonon-levels", type=int, default=4)
    parser.add_argument("--encoded-phonon-levels", type=int, default=2)
    parser.add_argument("--macroiterations", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/elph_nqs_benchmark_summary.csv"),
        help=(
            "CSV path for the summary table "
            "(default: benchmarks/elph_nqs_benchmark_summary.csv)."
        ),
    )
    parser.add_argument(
        "--no-output",
        action="store_true",
        help="Print the table without writing a CSV file.",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=None,
        help="Optional directory for NQS training-curve PNG files.",
    )
    return parser


def main(argv=None):
    args = get_parser().parse_args(argv)
    args.couplings = _float_list(args.couplings)
    args.hidden_sizes = _int_list(args.hidden_sizes)
    if args.reference_phonon_cutoff < args.phonon_cutoff:
        raise ValueError("reference_phonon_cutoff must be >= phonon_cutoff.")
    if args.encoded_phonon_levels > args.full_phonon_levels:
        raise ValueError("encoded_phonon_levels cannot exceed full_phonon_levels.")
    if args.include_encoded and args.system != "holstein":
        raise ValueError("--include-encoded is currently available only for holstein.")
    if not args.couplings:
        raise ValueError("at least one coupling is required.")
    if not args.hidden_sizes:
        raise ValueError("at least one hidden size is required.")

    print("Electron-phonon NQS benchmark")
    print(f"system={args.system}")
    if args.system == "holstein":
        print(f"n_sites={args.n_sites}, n_electrons={args.n_electrons}")
    else:
        print(
            "spin_boson: "
            f"n_modes={args.n_modes}, bias={args.bias}, "
            f"tunneling={args.tunneling}"
        )
    print(
        "direct basis: "
        f"target_cutoff={args.phonon_cutoff}, "
        f"reference_cutoff={args.reference_phonon_cutoff}"
    )
    print(
        "training: "
        f"epochs={args.epochs}, lr={args.lr}, "
        f"hidden_sizes={args.hidden_sizes}, seed={args.seed}"
    )
    print(f"boundary={'open' if args.open_boundary else 'periodic'}")

    rows = []
    histories = []
    for coupling in args.couplings:
        case_name = f"{args.system}_g{coupling:g}"
        _benchmark_direct_basis(args, rows, histories, coupling, case_name)
        if args.include_encoded:
            encoded_case_name = f"encoded_g{coupling:g}"
            _benchmark_encoded_basis(args, rows, histories, coupling, encoded_case_name)

    print()
    _print_rows(rows)
    if not args.no_output:
        _write_csv(args.output, rows)
        print(f"\nSaved benchmark CSV to {args.output}")
    if args.plot_dir is not None:
        _plot_histories(histories, args.plot_dir)
        print(f"Saved NQS training curves to {args.plot_dir}")


if __name__ == "__main__":
    main()
