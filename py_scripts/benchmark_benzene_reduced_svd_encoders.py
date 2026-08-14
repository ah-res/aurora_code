"""Benchmark reduced electronic-sector SVD ELPH encoders on benzene.

The reduced-sector encoder uses only the top-k electronic determinants by
electronic ground-state weight while keeping the subsequent exact encoded
MKCT-ELPH run unchanged.  This script is intended to test k=1..4 before making
any production workflow change.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aurora_mkct.filenames import molecule_basis_name  # noqa: E402


DEFAULT_PYTHON = "/home/ah494165/miniforge3/envs/KPNQS/bin/python"
DEFAULT_REFERENCE = (
    "result/final_production_suite/C6H6_sto3g_6_6_pyscf/"
    "final_prod_C6H6_6e_6o_old"
)


def parse_top_k(value: str) -> tuple[int, ...]:
    top_k = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not top_k or any(k <= 0 for k in top_k):
        raise argparse.ArgumentTypeError("--top-k must contain positive integers.")
    return top_k


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build top-k reduced electronic-sector SVD phonon encoders for "
            "benzene and optionally run exact encoded MKCT-ELPH benchmarks."
        )
    )
    parser.add_argument(
        "--python-bin",
        default=os.environ.get("PYTHON_BIN", DEFAULT_PYTHON),
    )
    parser.add_argument("--mol-name", default="C6H6")
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--backend", choices=("pyscf", "psi4"), default="pyscf")
    parser.add_argument("--active-electrons", type=int, default=6)
    parser.add_argument("--active-orbitals", type=int, default=6)
    parser.add_argument("--molecule-root", default="molecules")
    parser.add_argument("--result-root", default="result/benzene_reduced_svd_benchmark")
    parser.add_argument("--log-root", default="result/logs/benzene_reduced_svd_benchmark")
    parser.add_argument("--run-label-prefix", default="benzene_reduced_svd")
    parser.add_argument("--top-k", type=parse_top_k, default=(1, 2, 3, 4))
    parser.add_argument("--phonon-cutoffs", default="7")
    parser.add_argument("--hr-cutoff", type=float, default=0.10)
    parser.add_argument(
        "--coupling-model",
        choices=("diagonal", "full-one-body"),
        default="diagonal",
    )
    parser.add_argument("--full-levels", type=int, default=8)
    parser.add_argument("--encoded-levels", type=int, default=4)
    parser.add_argument("--macroiterations", type=int, default=50)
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
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--spectral-convergence", type=float, default=1e-3)
    parser.add_argument(
        "--mkct-backend",
        choices=("scipy", "cupy", "auto"),
        default="cupy",
    )
    parser.add_argument(
        "--elph-qubit-ground-backend",
        choices=("scipy", "cupy", "auto"),
        default="cupy",
    )
    parser.add_argument("--elph-qubit-mkct-cutoff", type=int, default=70)
    parser.add_argument("--pauli-materializer", choices=("direct", "optimizer"), default="direct")
    parser.add_argument("--pauli-chunk-size", default="auto")
    parser.add_argument("--pauli-memory-fraction", type=float, default=0.10)
    parser.add_argument("--pauli-memory-limit-gb", type=float, default=8.0)
    parser.add_argument(
        "--reference-run-dir",
        default=DEFAULT_REFERENCE,
        help="Existing full-SVD run directory used for spectral comparison.",
    )
    parser.add_argument(
        "--run-full-svd-reference",
        action="store_true",
        help="Also run main_total with its normal full-SVD encoder as a reference.",
    )
    parser.add_argument(
        "--skip-workflows",
        action="store_true",
        help="Only build encoder files; do not launch main_total spectra.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--extra-main-total-arg",
        action="append",
        default=[],
        help="Additional raw argument forwarded to each main_total run.",
    )
    return parser.parse_args()


def spectrum_path(run_dir: Path) -> Path:
    return run_dir / "qubit_mkct_svd_encoded" / "spectrum_elph_qubit_mkct.csv"


def info_path(run_dir: Path, data_name: str) -> Path:
    return run_dir / f"{data_name}_main_total_info.json"


def load_spectrum(run_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    path = spectrum_path(run_dir)
    if not path.is_file():
        return None
    data = np.genfromtxt(path, delimiter=",", names=True)
    return np.asarray(data["energy_ev"]), np.asarray(data["isotropic_normalized"])


def spectral_difference(candidate: Path, reference: Path) -> dict[str, float] | None:
    candidate_spectrum = load_spectrum(candidate)
    reference_spectrum = load_spectrum(reference)
    if candidate_spectrum is None or reference_spectrum is None:
        return None
    x_candidate, y_candidate = candidate_spectrum
    x_reference, y_reference = reference_spectrum
    if x_candidate.shape != x_reference.shape or not np.allclose(
        x_candidate,
        x_reference,
    ):
        y_reference = np.interp(x_candidate, x_reference, y_reference)
    else:
        x_candidate = x_reference
    diff = y_candidate - y_reference
    return {
        "l1_trapezoid": float(np.trapezoid(np.abs(diff), x_candidate)),
        "signed_area_trapezoid": float(np.trapezoid(diff, x_candidate)),
        "max_abs": float(np.max(np.abs(diff), initial=0.0)),
        "mean_abs": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "candidate_peak_ev": float(x_candidate[int(np.argmax(y_candidate))]),
        "reference_peak_ev": float(x_candidate[int(np.argmax(y_reference))]),
    }


def load_elph_info(run_dir: Path, data_name: str) -> dict:
    path = info_path(run_dir, data_name)
    if not path.is_file():
        return {}
    with path.open() as handle:
        info = json.load(handle)
    return dict(info.get("elph_info", {}).get("MKCT-ELPH-QUBIT-ENC", {}))


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main_total_command(
    args: argparse.Namespace,
    run_label: str,
    encoder_file: Path | None,
) -> list[str]:
    command = [
        args.python_bin,
        "-u",
        "py_scripts/main_total.py",
        "--mol-name",
        args.mol_name,
        "--basis",
        args.basis,
        "--active-electrons",
        str(args.active_electrons),
        "--active-orbitals",
        str(args.active_orbitals),
        "--backend",
        args.backend,
        "--result-root",
        args.result_root,
        "--run-label",
        run_label,
        "--xlim",
        str(args.xlim),
        "--n-points",
        str(args.n_points),
        "--spectral-convergence",
        str(args.spectral_convergence),
        "--no-run-mkct",
        "--no-run-mkct-nqs",
        "--no-run-mkct-elph-qubit",
        "--run-mkct-elph-qubit-encoded",
        "--no-run-mkct-nqs-elph",
        "--no-run-mkct-nqs-elph-encoded",
        "--no-run-naqs-joint-elph",
        "--no-retrain-nqs",
        "--no-retrain-elph-nqs",
        "--phonon-cutoffs",
        args.phonon_cutoffs,
        "--mkct-backend",
        args.mkct_backend,
        "--elph-mode-hr-cutoff",
        str(args.hr_cutoff),
        "--elph-coupling-model",
        args.coupling_model,
        "--elph-qubit-mkct-cutoff",
        str(args.elph_qubit_mkct_cutoff),
        "--elph-qubit-ground-backend",
        args.elph_qubit_ground_backend,
        "--elph-qubit-pauli-materializer",
        args.pauli_materializer,
        "--elph-qubit-pauli-chunk-size",
        args.pauli_chunk_size,
        "--elph-qubit-pauli-memory-fraction",
        str(args.pauli_memory_fraction),
        "--elph-qubit-pauli-memory-limit-gb",
        str(args.pauli_memory_limit_gb),
        "--encoded-full-phonon-levels",
        str(args.full_levels),
        "--encoded-phonon-levels",
        str(args.encoded_levels),
        "--elph-encoder-strategy",
        "svd",
        "--elph-encoder-backend",
        args.encoder_backend,
        "--elph-encoder-macroiterations",
        str(args.macroiterations),
    ]
    if encoder_file is not None:
        command.extend(["--elph-encoder-file", str(encoder_file)])
    command.extend(args.extra_main_total_arg)
    if args.dry_run:
        command.append("--dry-run")
    return command


def run_command(command: list[str], log_file: Path, dry_run: bool) -> tuple[int, float]:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    quoted = " ".join(shlex.quote(part) for part in command)
    start = time.perf_counter()
    with log_file.open("w") as handle:
        handle.write(f"Started: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
        handle.write(f"Working directory: {ROOT}\n")
        handle.write(f"Command: {quoted}\n\n")
        handle.flush()
        if dry_run:
            handle.write("Dry run: command not executed.\n")
            return 0, time.perf_counter() - start
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=benchmark_env(),
            check=False,
        )
    return completed.returncode, time.perf_counter() - start


def benchmark_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(ROOT))
    env.setdefault("MPLCONFIGDIR", "result/benzene_reduced_svd_benchmark/.matplotlib")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    return env


def build_reduced_encoder(
    args: argparse.Namespace,
    data_name: str,
    electronic_hamiltonian: sp.csr_matrix,
    states: np.ndarray,
    couplings: np.ndarray,
    frequencies: np.ndarray,
    selected_indices: np.ndarray,
    electronic_weights: np.ndarray,
    top_k: int,
    output_path: Path,
) -> dict:
    from aurora_mkct.elph import (  # Local import keeps --help/dry-run lighter.
        save_molecular_phonon_encoder_result,
        svd_molecular_phonon_encoders,
    )

    reduced_indices = np.asarray(selected_indices[:top_k], dtype=np.intp)
    reduced_states = np.asarray(states[reduced_indices], dtype=states.dtype)
    reduced_hamiltonian = electronic_hamiltonian[reduced_indices][
        :,
        reduced_indices,
    ].tocsr()

    start = time.perf_counter()
    result = svd_molecular_phonon_encoders(
        electronic_hamiltonian=reduced_hamiltonian,
        states=reduced_states,
        couplings=couplings,
        phonon_frequencies=frequencies,
        full_phonon_levels=args.full_levels,
        encoded_phonon_levels=args.encoded_levels,
        initial_encoders=None,
        macroiterations=args.macroiterations,
        energy_tol=args.svd_energy_tol,
        projector_tol=args.svd_projector_tol,
        projector_stability_tol=args.svd_projector_stability_tol,
        discarded_weight_tol=args.svd_discarded_weight_tol,
        cutoff_gap_tol=args.svd_cutoff_gap_tol,
        stability_window=args.svd_stability_window,
        check_energy_convergence=True,
        check_projector_convergence=True,
        check_discarded_weight_convergence=True,
        verbose=True,
        backend=args.encoder_backend,
    )
    elapsed = time.perf_counter() - start
    save_molecular_phonon_encoder_result(output_path, result)
    return {
        "top_k": int(top_k),
        "encoder_file": str(output_path),
        "encoder_build_elapsed_s": float(elapsed),
        "reduced_sector_indices": [int(index) for index in reduced_indices],
        "reduced_sector_weights": [
            float(electronic_weights[index]) for index in reduced_indices
        ],
        "reduced_sector_weight_sum": float(np.sum(electronic_weights[reduced_indices])),
        "reduced_svd_energy": float(result["energy"]),
        "converged": bool(result.get("converged", False)),
        "n_macroiterations": int(result.get("n_macroiterations", 0)),
        "max_macroiterations": int(result.get("max_macroiterations", 0)),
        "final_projector_change": float(result.get("final_projector_change", np.nan)),
        "final_svd_discarded_weight_max": float(
            result.get("final_svd_discarded_weight_max", np.nan)
        ),
    }


def main() -> int:
    args = parse_args()
    os.chdir(ROOT)

    from aurora_mkct.elph import (
        calculate_pyscf_eph_couplings_and_frequencies,
        exact_ground_state,
        load_active_space_states,
        load_electronic_hamiltonian,
        select_huang_rhys_modes_for_couplings,
    )

    result_root = Path(args.result_root)
    log_root = Path(args.log_root)
    result_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    data_name = molecule_basis_name(
        args.mol_name,
        args.basis,
        active_electrons=args.active_electrons,
        active_orbitals=args.active_orbitals,
        backend=args.backend,
    )
    data_dir = result_root / data_name
    encoder_dir = data_dir / "reduced_svd_encoders"
    encoder_dir.mkdir(parents=True, exist_ok=True)

    build_rows = []
    selected_modes_info = []
    electronic_energy = None
    sector_dimension = None
    if args.dry_run:
        for top_k in args.top_k:
            encoder_file = (
                encoder_dir
                / f"{data_name}_reduced_svd_top{top_k}_f{args.full_levels}_r{args.encoded_levels}.npz"
            )
            build_rows.append(
                {
                    "top_k": int(top_k),
                    "encoder_file": str(encoder_file),
                    "encoder_build_elapsed_s": None,
                    "reduced_sector_indices": [],
                    "reduced_sector_weights": [],
                    "reduced_sector_weight_sum": None,
                    "reduced_svd_energy": None,
                    "converged": False,
                    "n_macroiterations": 0,
                    "max_macroiterations": int(args.macroiterations),
                    "final_projector_change": None,
                    "final_svd_discarded_weight_max": None,
                }
            )
    else:
        electronic_hamiltonian = load_electronic_hamiltonian(
            data_name,
            path_root=args.molecule_root,
        )
        states = load_active_space_states(data_name, path_root=args.molecule_root)
        sector_dimension = int(states.shape[0])
        electronic_energy, electronic_state = exact_ground_state(
            electronic_hamiltonian,
            backend="scipy",
        )
        electronic_weights = np.abs(np.asarray(electronic_state)) ** 2
        selected_indices = np.argsort(electronic_weights)[::-1]

        couplings, all_frequencies = calculate_pyscf_eph_couplings_and_frequencies(
            data_name,
            path_root=args.molecule_root,
            coupling_model=args.coupling_model,
        )
        couplings, phonon_cutoffs, selected_modes, mode_g, huang_rhys = (
            select_huang_rhys_modes_for_couplings(
                couplings,
                all_frequencies,
                args.phonon_cutoffs,
                cutoff=args.hr_cutoff,
            )
        )
        frequencies = all_frequencies[selected_modes]
        selected_modes_info = [
            {
                "mode": int(mode),
                "frequency_hartree": float(all_frequencies[mode]),
                "g_rms_hartree": float(mode_g[mode]),
                "huang_rhys": float(huang_rhys[mode]),
                "phonon_cutoff": int(cutoff),
            }
            for mode, cutoff in zip(selected_modes, phonon_cutoffs)
        ]

        for top_k in args.top_k:
            if top_k > selected_indices.size:
                raise ValueError(
                    f"Requested top-{top_k}, but only {selected_indices.size} "
                    "electronic determinants are available."
                )
            encoder_file = (
                encoder_dir
                / f"{data_name}_reduced_svd_top{top_k}_f{args.full_levels}_r{args.encoded_levels}.npz"
            )
            print(
                f"Building reduced SVD encoder top-{top_k}: {encoder_file}",
                flush=True,
            )
            build_rows.append(
                build_reduced_encoder(
                    args,
                    data_name,
                    electronic_hamiltonian,
                    states,
                    couplings,
                    frequencies,
                    selected_indices,
                    electronic_weights,
                    top_k,
                    encoder_file,
                )
            )
    build_summary = {
        "data_name": data_name,
        "electronic_ground_energy": (
            None if electronic_energy is None else float(electronic_energy)
        ),
        "sector_dimension": sector_dimension,
        "selected_modes": selected_modes_info,
        "top_k": build_rows,
    }
    build_summary_path = data_dir / "benzene_reduced_svd_encoder_build_summary.json"
    build_summary_path.write_text(json.dumps(build_summary, indent=2, sort_keys=True))
    write_csv(data_dir / "benzene_reduced_svd_encoder_build_summary.csv", build_rows)

    workflow_rows = []
    reference_run_dir = Path(args.reference_run_dir)
    if args.run_full_svd_reference and not args.skip_workflows:
        run_label = f"{args.run_label_prefix}_full_svd"
        command = main_total_command(args, run_label, encoder_file=None)
        log_file = log_root / f"{run_label}.log"
        print(f"Running full-SVD reference: log={log_file}", flush=True)
        returncode, elapsed = run_command(command, log_file, args.dry_run)
        reference_run_dir = result_root / data_name / run_label
        workflow_rows.append(
            {
                "label": "full_svd",
                "top_k": "",
                "run_label": run_label,
                "run_dir": str(reference_run_dir),
                "log_file": str(log_file),
                "returncode": returncode,
                "workflow_elapsed_s": elapsed,
                **load_elph_info(reference_run_dir, data_name),
            }
        )
        if returncode != 0:
            print(
                f"Full-SVD reference failed with return code {returncode}.",
                flush=True,
            )

    if not args.skip_workflows:
        for row in build_rows:
            top_k = int(row["top_k"])
            run_label = f"{args.run_label_prefix}_top{top_k}"
            run_dir = result_root / data_name / run_label
            command = main_total_command(args, run_label, Path(row["encoder_file"]))
            log_file = log_root / f"{run_label}.log"
            print(
                f"Running exact encoded benchmark top-{top_k}: log={log_file}",
                flush=True,
            )
            returncode, elapsed = run_command(command, log_file, args.dry_run)
            spectral = spectral_difference(run_dir, reference_run_dir)
            workflow_rows.append(
                {
                    "label": f"top{top_k}",
                    "top_k": top_k,
                    "run_label": run_label,
                    "run_dir": str(run_dir),
                    "log_file": str(log_file),
                    "returncode": returncode,
                    "workflow_elapsed_s": elapsed,
                    **row,
                    **load_elph_info(run_dir, data_name),
                    **(
                        {
                            f"vs_full_svd_{key}": value
                            for key, value in spectral.items()
                        }
                        if spectral
                        else {}
                    ),
                }
            )
            if returncode != 0:
                print(
                    f"Top-{top_k} run failed with return code {returncode}.",
                    flush=True,
                )

    summary = {
        "data_name": data_name,
        "build_summary": str(build_summary_path),
        "reference_run_dir": str(reference_run_dir),
        "workflows": workflow_rows,
    }
    summary_path = data_dir / "benzene_reduced_svd_topk_benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    if workflow_rows:
        write_csv(
            data_dir / "benzene_reduced_svd_topk_benchmark_summary.csv",
            workflow_rows,
        )

    print(f"Saved build summary: {build_summary_path}", flush=True)
    print(f"Saved benchmark summary: {summary_path}", flush=True)
    failures = [row for row in workflow_rows if int(row.get("returncode", 0)) != 0]
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
