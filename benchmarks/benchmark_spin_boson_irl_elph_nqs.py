"""Benchmark spin-boson ELPH-NQS with diagonal or off-diagonal coupling.

This script keeps the original explicit-basis spin-boson benchmark separate
from current VMC ELPH-NQS runs so the historical workflow is not changed.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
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

from aurora_mkct.elph import (
    ProductElectronPhononBasis,
    exact_ground_state,
    export_elph_vmc_nqs_artifacts,
    phonon_basis,
    phonon_displacement,
    phonon_number,
    train_mixed_radix_elph_nqs,
)
from aurora_mkct.ops import QubitOperator


SUMMARY_COLUMNS = [
    "case",
    "backend",
    "coupling_axis",
    "coupling",
    "dimension",
    "energy",
    "error_vs_reference",
    "error_vs_same_basis_exact",
    "overlap_same_basis_exact",
    "seconds",
    "train_seconds",
    "parameters",
    "initial_energy",
    "final_history_energy",
    "variance",
    "export_probe_unique",
]


def _float_list(text):
    return [float(value) for value in str(text).split(",") if value.strip()]


def _int_list(text):
    return [int(value) for value in str(text).split(",") if value.strip()]


def _state_overlap(left, right):
    left = np.asarray(left, dtype=np.complex128).reshape(-1)
    right = np.asarray(right, dtype=np.complex128).reshape(-1)
    return float(abs(np.vdot(left, right)))


def _state_variance(state, hamiltonian):
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    h_state = hamiltonian @ state
    energy = np.vdot(state, h_state)
    h2 = np.vdot(h_state, h_state)
    return float(np.real(h2 - energy.conjugate() * energy))


def _parameter_count_from_result(result):
    diagnostics = result.diagnostics or {}
    sampling = result.sampling or {}
    return sampling.get("parameter_count", diagnostics.get("parameter_count", ""))


def _add_row(rows, **values):
    rows.append(values)
    return values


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


def _print_rows(rows):
    for row in rows:
        print(
            f"{row['case']:>18s}  {row['backend']:>18s}  "
            f"E={row['energy']:.12f}  "
            f"dE_ref={row['error_vs_reference']:.3e}  "
            f"dE_target={row.get('error_vs_same_basis_exact', np.nan):.3e}  "
            f"t={row['seconds']:.2f}s",
            flush=True,
        )


def _spin_boson_sparse(cutoff, coupling, axis, omega, bias, tunneling):
    identity_spin = sp.identity(2, dtype=np.complex128, format="csr")
    identity_phonon = sp.identity(cutoff + 1, dtype=np.complex128, format="csr")
    sigma_x = sp.csr_matrix([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sigma_z = sp.csr_matrix([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    coupling_operator = sigma_x if axis == "x" else sigma_z
    hamiltonian = sp.kron(
        0.5 * bias * sigma_z - 0.5 * tunneling * sigma_x,
        identity_phonon,
        format="csr",
    )
    hamiltonian += omega * sp.kron(
        identity_spin, phonon_number(cutoff), format="csr"
    )
    hamiltonian += coupling * omega * sp.kron(
        coupling_operator, phonon_displacement(cutoff), format="csr"
    )
    spin_states = np.asarray([[1, 0], [0, 1]], dtype=np.int8)
    basis = ProductElectronPhononBasis(spin_states, phonon_basis([cutoff]))
    return hamiltonian.tocsr(), basis


def _spin_boson_qubit_terms(coupling, axis, omega, bias, tunneling):
    del omega
    # In the one-electron two-orbital subspace, |10> and |01> are the two spin
    # states. The hopping operator is sigma_x in that restricted subspace.
    qham = QubitOperator()
    if bias:
        qham += 0.25 * bias * (
            QubitOperator(((1, "Z"),), 1.0) - QubitOperator(((0, "Z"),), 1.0)
        )
    if tunneling:
        qham += -0.25 * tunneling * (
            QubitOperator(((0, "X"), (1, "X")), 1.0)
            + QubitOperator(((0, "Y"), (1, "Y")), 1.0)
        )
    couplings = np.zeros((2, 2, 1), dtype=float)
    if axis == "x":
        couplings[0, 1, 0] = coupling
        couplings[1, 0, 0] = coupling
    else:
        couplings[0, 0, 0] = coupling
        couplings[1, 1, 0] = -coupling
    return qham, couplings


def _run_mixed_radix(args, rows, coupling, case_name, reference_energy, exact_energy, exact_state):
    hamiltonian, basis = _spin_boson_sparse(
        args.phonon_cutoff,
        coupling,
        args.coupling_axis,
        args.omega,
        args.bias,
        args.tunneling,
    )
    for hidden_size in args.hidden_sizes:
        started = time.perf_counter()
        model, state, energy, history = train_mixed_radix_elph_nqs(
            hamiltonian,
            basis,
            n_epochs=args.epochs,
            lr=args.lr,
            hidden_size=(hidden_size,),
            seed=args.seed,
        )
        seconds = time.perf_counter() - started
        _add_row(
            rows,
            case=case_name,
            backend=f"mixed_radix_h{hidden_size}",
            coupling_axis=args.coupling_axis,
            coupling=coupling,
            dimension=hamiltonian.shape[0],
            energy=energy,
            error_vs_reference=energy - reference_energy,
            error_vs_same_basis_exact=energy - exact_energy,
            overlap_same_basis_exact=_state_overlap(state, exact_state),
            seconds=seconds,
            train_seconds=seconds,
            parameters=sum(parameter.numel() for parameter in model.parameters()),
            initial_energy=history[0],
            final_history_energy=history[-1],
            variance=_state_variance(state, hamiltonian),
        )


def _run_vmc(args, rows, coupling, case_name, reference_energy, exact_energy):
    qham, couplings = _spin_boson_qubit_terms(
        coupling,
        args.coupling_axis,
        args.omega,
        args.bias,
        args.tunneling,
    )
    electronic_states = np.asarray([[1, 0], [0, 1]], dtype=np.int8)
    electronic_hamiltonian = sp.csr_matrix(
        [[0.5 * args.bias, -0.5 * args.tunneling],
         [-0.5 * args.tunneling, -0.5 * args.bias]],
        dtype=np.complex128,
    )
    electronic_dipole_sparse = sp.csr_matrix(
        [[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128
    )
    electronic_dipole_qubit = (
        QubitOperator(((1, "Z"),), 0.5) - QubitOperator(((0, "Z"),), 0.5)
    )
    for optimizer in args.vmc_optimizers:
        for hidden_size in args.vmc_hidden_sizes:
            backend = f"vmc_{optimizer}_h{hidden_size}"
            data_name = f"{case_name}_{backend}"
            started = time.perf_counter()
            result = export_elph_vmc_nqs_artifacts(
                data_name,
                qham,
                [electronic_dipole_qubit],
                electronic_states,
                electronic_hamiltonian,
                [electronic_dipole_sparse],
                couplings,
                [args.omega],
                [args.phonon_cutoff],
                path_root=args.artifact_dir,
                train_epochs=args.vmc_epochs,
                lr=args.vmc_lr,
                seed=args.seed,
                hidden_size=(hidden_size,),
                n_samples=args.vmc_samples,
                n_samples_max=args.vmc_samples_max,
                n_unq_samples_min=args.vmc_unique_min,
                n_unq_samples_max=args.vmc_unique_max,
                output_freq=args.vmc_output_freq,
                artifact_variant=backend,
                vmc_optimizer=optimizer,
                irl_krylov_dim=args.irl_krylov_dim,
                irl_krylov_every=args.irl_krylov_every,
                irl_overlap_eps=args.irl_overlap_eps,
                irl_distill_steps=args.irl_distill_steps,
                irl_distill_lr=args.irl_distill_lr,
                vmc_sampler=args.vmc_sampler,
                training_device=args.training_device,
                compute_exact_diagnostics=False,
                export_frame_policy="final",
            )
            seconds = time.perf_counter() - started
            hamiltonian = None
            if result.hamiltonian_path:
                with open(result.hamiltonian_path, "rb") as handle:
                    hamiltonian = pickle.load(handle)
            variance = (
                _state_variance(result.psi0, hamiltonian)
                if hamiltonian is not None and result.psi0.size
                else np.nan
            )
            sampling = result.sampling or {}
            _add_row(
                rows,
                case=case_name,
                backend=backend,
                coupling_axis=args.coupling_axis,
                coupling=coupling,
                dimension=0 if hamiltonian is None else hamiltonian.shape[0],
                energy=float(result.energy),
                error_vs_reference=float(result.energy) - reference_energy,
                error_vs_same_basis_exact=float(result.energy) - exact_energy,
                overlap_same_basis_exact="",
                seconds=seconds,
                train_seconds=result.training_elapsed_s,
                parameters=_parameter_count_from_result(result),
                initial_energy="",
                final_history_energy="",
                variance=variance,
                export_probe_unique=sampling.get("export_probe_unique", ""),
                n_samples=sampling.get("n_samples", ""),
                optimizer=optimizer,
            )


def get_parser():
    parser = argparse.ArgumentParser(
        description="Benchmark current IRL and non-IRL ELPH-NQS on spin-boson."
    )
    parser.add_argument("--coupling-axis", choices=("x", "z"), default="x")
    parser.add_argument("--couplings", default="0.2,0.5,1.0")
    parser.add_argument("--phonon-cutoff", type=int, default=3)
    parser.add_argument("--reference-phonon-cutoff", type=int, default=6)
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--bias", type=float, default=0.0)
    parser.add_argument("--tunneling", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--hidden-sizes", default="16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-mixed-radix", action="store_true")
    parser.add_argument("--vmc-optimizers", default="adam,hybrid-irl")
    parser.add_argument("--vmc-hidden-sizes", default="16")
    parser.add_argument("--vmc-epochs", type=int, default=300)
    parser.add_argument("--vmc-lr", type=float, default=0.001)
    parser.add_argument("--vmc-samples", type=int, default=1000)
    parser.add_argument("--vmc-samples-max", type=int, default=8000)
    parser.add_argument("--vmc-unique-min", type=int, default=8)
    parser.add_argument("--vmc-unique-max", type=int, default=8)
    parser.add_argument("--vmc-output-freq", type=int, default=50)
    parser.add_argument(
        "--vmc-sampler",
        choices=("direct", "connected", "procedural-connected", "local-metropolis"),
        default="direct",
    )
    parser.add_argument("--irl-krylov-dim", type=int, default=6)
    parser.add_argument("--irl-krylov-every", type=int, default=10)
    parser.add_argument("--irl-overlap-eps", type=float, default=1e-7)
    parser.add_argument("--irl-distill-steps", type=int, default=30)
    parser.add_argument("--irl-distill-lr", type=float, default=5e-4)
    parser.add_argument("--training-device", default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("elph_benchmark/spin_boson_irl/elph_nqs_irl_summary.csv"),
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("elph_benchmark/spin_boson_irl/artifacts"),
    )
    return parser


def main(argv=None):
    args = get_parser().parse_args(argv)
    args.couplings = _float_list(args.couplings)
    args.hidden_sizes = _int_list(args.hidden_sizes)
    args.vmc_hidden_sizes = _int_list(args.vmc_hidden_sizes)
    args.vmc_optimizers = [
        value.strip() for value in str(args.vmc_optimizers).split(",") if value.strip()
    ]
    rows = []
    for coupling in args.couplings:
        case_name = f"spin_boson_{args.coupling_axis}_g{coupling:g}"
        ref_started = time.perf_counter()
        reference_hamiltonian, _ = _spin_boson_sparse(
            args.reference_phonon_cutoff,
            coupling,
            args.coupling_axis,
            args.omega,
            args.bias,
            args.tunneling,
        )
        reference_energy, _ = exact_ground_state(reference_hamiltonian)
        _add_row(
            rows,
            case=case_name,
            backend="reference_exact",
            coupling_axis=args.coupling_axis,
            coupling=coupling,
            dimension=reference_hamiltonian.shape[0],
            energy=reference_energy,
            error_vs_reference=0.0,
            seconds=time.perf_counter() - ref_started,
            parameters=0,
        )

        target_started = time.perf_counter()
        target_hamiltonian, _ = _spin_boson_sparse(
            args.phonon_cutoff,
            coupling,
            args.coupling_axis,
            args.omega,
            args.bias,
            args.tunneling,
        )
        exact_energy, exact_state = exact_ground_state(target_hamiltonian)
        _add_row(
            rows,
            case=case_name,
            backend="target_exact",
            coupling_axis=args.coupling_axis,
            coupling=coupling,
            dimension=target_hamiltonian.shape[0],
            energy=exact_energy,
            error_vs_reference=exact_energy - reference_energy,
            error_vs_same_basis_exact=0.0,
            overlap_same_basis_exact=1.0,
            seconds=time.perf_counter() - target_started,
            parameters=0,
        )
        if not args.skip_mixed_radix:
            _run_mixed_radix(
                args,
                rows,
                coupling,
                case_name,
                reference_energy,
                exact_energy,
                exact_state,
            )
        _run_vmc(args, rows, coupling, case_name, reference_energy, exact_energy)
        _print_rows(rows[-(2 + (0 if args.skip_mixed_radix else len(args.hidden_sizes)) + len(args.vmc_optimizers) * len(args.vmc_hidden_sizes)):])

    _write_csv(args.output, rows)
    print(f"Saved benchmark CSV to {args.output}", flush=True)


if __name__ == "__main__":
    main()
