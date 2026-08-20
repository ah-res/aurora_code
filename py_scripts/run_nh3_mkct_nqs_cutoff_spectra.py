"""Generate NH3 MKCT-NQS spectra for every tested hierarchy cutoff.

The automatic ``MKCT_AS(N_cutoff=None)`` scan keeps only the selected spectrum.
This runner mirrors the same linear cutoff sequence but writes the spectrum for
each tested ``N_cutoff`` so cutoff effects can be inspected directly.  For NH3,
automatic electronic NQS export disables the molecule-aware sampling heuristic.
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


from aurora_mkct import generate_mol_data, molecule_basis_name, nqs_artifact_name
from aurora_mkct.mkct import MKCT_AS
from aurora_mkct.mkct.utils_mkct import CUTOFF_START, CUTOFF_STEP, load_mkct_data


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run NH3 MKCT-NQS spectra for every N_cutoff in the convergence scan."
        )
    )
    parser.add_argument(
        "--data-name",
        default=None,
        help=(
            "Qualified dataset name. If omitted, the NH3 sto-3g 8e/7o PySCF "
            "name is constructed from the molecule arguments."
        ),
    )
    parser.add_argument("--mol-name", default="NH3")
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--active-electrons", type=int, default=8)
    parser.add_argument("--active-orbitals", type=int, default=7)
    parser.add_argument("--backend", choices=("pyscf", "psi4"), default="pyscf")
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument("--result-root", default="result")
    parser.add_argument("--run-label", default="nh3_mkct_nqs_cutoff_spectra_no_molaware")
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--broadening-ev", type=float, default=0.136)
    parser.add_argument(
        "--target-convergence",
        type=float,
        default=1e-4,
        help="Successive-spectrum MAE target for stopping the scan.",
    )
    parser.add_argument(
        "--max-cutoff",
        type=int,
        default=None,
        help="Optional upper bound for tested N_cutoff values.",
    )
    parser.add_argument(
        "--mkct-backend",
        choices=("scipy", "cupy", "auto"),
        default="cupy",
    )
    parser.add_argument(
        "--nqs-artifact-variant",
        default="no_molaware",
        help=(
            "Variant label for electronic NQS MKCT artifacts. The default "
            "keeps non-molecule-aware NH3 artifacts separate from earlier runs."
        ),
    )
    parser.add_argument(
        "--generate-molecule-data",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate missing molecular inputs with generate_mol_data(use_cache=True).",
    )
    parser.add_argument(
        "--run-main-total-if-missing",
        action="store_true",
        help=(
            "If MKCT-NQS artifacts are missing, run py_scripts/main_total.py "
            "to train/export the electronic NQS before the cutoff scan."
        ),
    )
    parser.add_argument("--nqs-train-epochs", type=int, default=3000)
    parser.add_argument("--nqs-seed", type=int, default=111)
    parser.add_argument("--nqs-lr", type=float, default=0.001)
    parser.add_argument("--nqs-device", choices=("auto", "cpu", "torch_cpu", "cuda"), default="auto")
    parser.add_argument("--nqs-moments-device", choices=("auto", "cpu", "cupy", "torch_cpu", "cuda"), default="cupy")
    return parser.parse_args()


def tag(value):
    return f"{float(value):.0e}".replace("+", "").replace("-", "m")


def result_label(value):
    return str(value).strip().replace(os.sep, "_").replace(" ", "_")


def resolve_data_name(args):
    if args.data_name:
        return args.data_name
    return molecule_basis_name(
        args.mol_name,
        args.basis,
        args.active_electrons,
        args.active_orbitals,
        backend=args.backend,
    )


def existing_nqs_artifact(dataset_dir, data_name, suffix, variant=None):
    path = dataset_dir / nqs_artifact_name(data_name, suffix, variant=variant)
    if variant is not None or path.is_file():
        return path
    legacy_path = dataset_dir / f"{data_name}_NN_{suffix}"
    return legacy_path if legacy_path.is_file() else path


def nqs_artifacts_ready(data_name, path_root, variant=None):
    dataset_dir = Path(path_root) / data_name
    required = ("ham_sp.pkl", "dip_sp_XYZ.pkl", "psi0.npy", "e_gs_HSC_NOM.npy")
    return all(
        existing_nqs_artifact(dataset_dir, data_name, suffix, variant).is_file()
        for suffix in required
    )


def ensure_molecule_data(data_name, args):
    dataset_dir = Path(args.path_root) / data_name
    active_space = dataset_dir / f"{data_name}_active_space.json"
    hdf5 = dataset_dir / f"{data_name}.hdf5"
    if active_space.is_file() and hdf5.is_file():
        return
    if not args.generate_molecule_data:
        raise FileNotFoundError(
            f"Missing molecular dataset inputs in {dataset_dir}. "
            "Rerun with --generate-molecule-data."
        )
    generated = generate_mol_data(
        args.mol_name,
        path_root=args.path_root,
        basis=args.basis,
        active_electrons=args.active_electrons,
        active_orbitals=args.active_orbitals,
        run_ccsd=False,
        run_ccsd_t=True,
        run_fci=False,
        use_cache=True,
        backend=args.backend,
    )
    if generated != data_name:
        raise RuntimeError(
            f"generate_mol_data produced {generated}, but this scan targets {data_name}."
        )


def run_main_total_export(data_name, args):
    command = [
        sys.executable,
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
        f"{args.run_label}_nqs_export",
        "--no-run-mkct",
        "--run-mkct-nqs",
        "--no-molecule-aware-nqs",
        "--no-run-mkct-elph-qubit",
        "--no-run-mkct-elph-qubit-encoded",
        "--no-run-mkct-nqs-elph",
        "--no-run-mkct-nqs-elph-encoded",
        "--no-run-naqs-joint-elph",
        "--retrain-nqs",
        "--nqs-train-epochs",
        str(args.nqs_train_epochs),
        "--nqs-seed",
        str(args.nqs_seed),
        "--nqs-lr",
        str(args.nqs_lr),
        "--nqs-device",
        args.nqs_device,
        "--nqs-moments-device",
        args.nqs_moments_device,
        "--xlim",
        str(args.xlim),
        "--n-points",
        str(args.n_points),
        "--spectral-convergence",
        str(args.target_convergence),
        "--mkct-backend",
        args.mkct_backend,
    ]
    if args.nqs_artifact_variant is not None:
        command.extend(["--nqs-artifact-variant", args.nqs_artifact_variant])
    print("Running electronic NQS export with main_total.py.", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    if not nqs_artifacts_ready(data_name, args.path_root, args.nqs_artifact_variant):
        raise FileNotFoundError("main_total.py finished but NQS artifacts are missing.")


def cutoff_candidates(dimension, max_cutoff):
    limit = int(dimension) if max_cutoff is None else min(int(max_cutoff), int(dimension))
    if limit < 1:
        raise ValueError("max_cutoff must be at least 1.")
    if limit < CUTOFF_START:
        return [limit]
    values = list(range(CUTOFF_START, limit, CUTOFF_STEP))
    if not values or values[-1] != limit:
        values.append(limit)
    return values


def write_spectrum_csv(path, energy, intensity):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["energy_eV", "intensity"])
        writer.writerows(zip(energy, intensity))


def write_summary_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.target_convergence <= 0 or not np.isfinite(args.target_convergence):
        raise ValueError("--target-convergence must be finite and positive.")

    data_name = resolve_data_name(args)
    ensure_molecule_data(data_name, args)
    if not nqs_artifacts_ready(data_name, args.path_root, args.nqs_artifact_variant):
        if args.run_main_total_if_missing:
            run_main_total_export(data_name, args)
        else:
            raise FileNotFoundError(
                "Missing MKCT-NQS artifacts. Run aurora_mkct.nqs.run_moments/"
                "main_total first, or pass --run-main-total-if-missing."
            )

    hamiltonian, _, _, _ = load_mkct_data(
        data_name,
        path_root=args.path_root,
        use_nqs=True,
        nqs_artifact_variant=args.nqs_artifact_variant,
        ground_backend=args.mkct_backend,
    )
    candidates = cutoff_candidates(hamiltonian.shape[0], args.max_cutoff)
    result_dir = (
        Path(args.result_root) / data_name / result_label(args.run_label)
    )
    result_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Running {data_name} MKCT-NQS cutoff scan: "
        f"target={args.target_convergence:.1e}, candidates={candidates}.",
        flush=True,
    )
    previous_intensity = None
    selected_cutoff = None
    rows = []
    tolerance_tag = tag(args.target_convergence)

    for order in candidates:
        start = time.perf_counter()
        energy, intensity, info = MKCT_AS(
            data_name,
            N_cutoff=order,
            XLIM=args.xlim,
            SAVE=False,
            path_root=args.path_root,
            broadening_eV=args.broadening_ev,
            n_points=args.n_points,
            use_nqs=True,
            return_info=True,
            nqs_artifact_variant=args.nqs_artifact_variant,
            cutoff_tolerance=args.target_convergence,
            mkct_backend=args.mkct_backend,
        )
        elapsed = time.perf_counter() - start
        mae = (
            np.inf
            if previous_intensity is None
            else float(np.mean(np.abs(intensity - previous_intensity)))
        )
        spectrum_path = (
            result_dir
            / f"{data_name}_spectral_MKCT_NQS_N{int(order):04d}_tol{tolerance_tag}.csv"
        )
        write_spectrum_csv(spectrum_path, energy, intensity)

        converged = bool(np.isfinite(mae) and mae < args.target_convergence)
        if selected_cutoff is None and converged:
            selected_cutoff = int(order)
        rows.append(
            {
                "data_name": data_name,
                "N_cutoff": int(order),
                "successive_mae": mae,
                "target_convergence": float(args.target_convergence),
                "converged": converged,
                "selected_cutoff": selected_cutoff if selected_cutoff is not None else "",
                "elapsed_s": float(elapsed),
                "mkct_actual_backend": info.get("mkct_actual_backend", ""),
                "spectrum_csv": str(spectrum_path),
            }
        )
        print(
            f"N_cutoff={int(order)} wrote {spectrum_path} "
            f"(successive MAE={mae:.3e}, elapsed={elapsed:.3f}s).",
            flush=True,
        )
        previous_intensity = intensity
        if converged:
            break

    summary_path = (
        result_dir / f"{data_name}_MKCT_NQS_cutoff_scan_tol{tolerance_tag}.csv"
    )
    write_summary_csv(summary_path, rows)
    if selected_cutoff is None:
        raise RuntimeError(
            f"MKCT-NQS cutoff scan did not reach {args.target_convergence:.1e}; "
            f"summary written to {summary_path}."
        )
    print(
        f"Selected N_cutoff={selected_cutoff} for target "
        f"{args.target_convergence:.1e}; summary written to {summary_path}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
