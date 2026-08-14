"""Benchmark full and sampled electronic MKCT-NQS exports on benzene.

The first stage retrains C6H6 6e/6o once through main_total and writes the full
NQS export. Later sampled export stages call run_moments with -c so they reuse
that checkpoint and do not retrain the electronic NQS.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from aurora_mkct import molecule_basis_name, nqs_artifact_name  # noqa: E402
from aurora_mkct.mkct.utils_mkct import HARTREE_TO_EV, cfmkct_autocutoff  # noqa: E402


def parse_int_list(text: str) -> list[int]:
    values = [int(part.strip()) for part in str(text).split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one integer")
    if any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("all values must be positive")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train/export full benzene MKCT-NQS once, then benchmark sampled "
            "exports from the saved checkpoint without retraining."
        )
    )
    parser.add_argument("--mol-name", default="C6H6")
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--active-electrons", type=int, default=6)
    parser.add_argument("--active-orbitals", type=int, default=6)
    parser.add_argument("--backend", choices=("pyscf", "psi4"), default="pyscf")
    parser.add_argument("--result-root", default="result/benzene_nqs_export_modes")
    parser.add_argument("--log-root", default="result/logs/benzene_nqs_export_modes")
    parser.add_argument("--run-label", default="benzene_nqs_export_full")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--nqs-train-epochs", type=int, default=3000)
    parser.add_argument("--nqs-seed", type=int, default=111)
    parser.add_argument("--nqs-lr", type=float, default=0.001)
    parser.add_argument("--nqs-lr-lut", type=float, default=0.001)
    parser.add_argument("--nqs-output-freq", type=int, default=100)
    parser.add_argument("--n-layer", type=int, default=1)
    parser.add_argument("--n-hid", type=int, default=64)
    parser.add_argument("--n-layer-phase", type=int, default=1)
    parser.add_argument("--n-hid-phase", type=int, default=128)
    parser.add_argument("--nqs-device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--nqs-moments-device",
        choices=("auto", "cpu", "cupy", "torch_cpu", "cuda"),
        default="cupy",
    )
    parser.add_argument(
        "--sampled-unique",
        type=parse_int_list,
        default=[50, 100, 200, 400],
        help="Comma-separated retained unique-state caps for sampled exports.",
    )
    parser.add_argument("--sampled-export-n-samps", type=int, default=100000)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--spectral-convergence", type=float, default=1e-3)
    parser.add_argument("--mkct-backend", choices=("scipy", "cupy", "auto"), default="cupy")
    parser.add_argument(
        "--plot-output",
        default=None,
        help=(
            "Spectrum overlay path. Defaults to "
            "<result-root>/benzene_nqs_export_modes_spectra.png."
        ),
    )
    parser.add_argument(
        "--skip-full-train",
        action="store_true",
        help=(
            "Use an existing full checkpoint/artifacts instead of running the "
            "required first retraining stage."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands and write no benchmark rows.",
    )
    return parser.parse_args()


def benchmark_env(result_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(ROOT))
    env.setdefault("MPLCONFIGDIR", str(result_root / ".matplotlib"))
    env.setdefault("TMPDIR", str(result_root / ".tmp"))
    env.setdefault("TEMP", env["TMPDIR"])
    env.setdefault("TMP", env["TMPDIR"])
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    return env


def run_logged(command: list[str], log_path: Path, env: dict[str, str], dry_run: bool) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    quoted = " ".join(command)
    print(quoted, flush=True)
    started = time.perf_counter()
    with log_path.open("w") as handle:
        handle.write(f"Started: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
        handle.write(f"Working directory: {ROOT}\n")
        handle.write(f"Command: {quoted}\n\n")
        handle.flush()
        if dry_run:
            handle.write("Dry run: command not executed.\n")
        else:
            subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )
        handle.write(f"\nFinished: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    return time.perf_counter() - started


def artifact_paths(dataset_dir: Path, data_name: str, variant: str | None) -> dict[str, Path]:
    return {
        suffix: dataset_dir / nqs_artifact_name(data_name, suffix, variant=variant)
        for suffix in ("ham_sp.pkl", "dip_sp_XYZ.pkl", "psi0.npy", "e_gs_HSC_NOM.npy")
    }


def load_artifacts(paths: dict[str, Path]):
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing benchmark artifact: {path}")
    with paths["ham_sp.pkl"].open("rb") as handle:
        hamiltonian = sp.csr_matrix(pickle.load(handle))
    with paths["dip_sp_XYZ.pkl"].open("rb") as handle:
        dipoles = [sp.csr_matrix(operator) for operator in pickle.load(handle)]
    psi0 = np.load(paths["psi0.npy"])
    metadata = np.asarray(np.load(paths["e_gs_HSC_NOM.npy"])).reshape(-1)
    if metadata.size < 1:
        raise ValueError(f"Missing ground-state energy in {paths['e_gs_HSC_NOM.npy']}")
    return hamiltonian, dipoles, np.asarray(psi0).reshape(-1), float(np.real(metadata[0]))


def artifact_stats(paths: dict[str, Path]) -> dict[str, float | int]:
    hamiltonian, dipoles, psi0, _ = load_artifacts(paths)
    total_bytes = sum(path.stat().st_size for path in paths.values())
    return {
        "dimension": int(hamiltonian.shape[0]),
        "hamiltonian_nnz": int(hamiltonian.nnz),
        "dipole_nnz_total": int(sum(dipole.nnz for dipole in dipoles)),
        "psi0_norm": float(np.linalg.norm(psi0)),
        "artifact_bytes": int(total_bytes),
    }


def centered_dipole_weights(dipoles, psi0, norm_tol=1e-12):
    labels = ("X", "Y", "Z")
    weights = []
    keep_indices = []
    dropped = []
    for index, dipole in enumerate(dipoles):
        mu_psi = dipole @ psi0
        phi = mu_psi - np.vdot(psi0, mu_psi) * psi0
        weight = float(np.real(np.vdot(phi, phi)))
        weights.append(weight)
        if weight <= norm_tol:
            dropped.append(labels[index] if index < len(labels) else str(index))
        else:
            keep_indices.append(index)
    kept = [labels[index] if index < len(labels) else str(index) for index in keep_indices]
    return keep_indices, kept, dropped, weights


def spectrum_for(paths: dict[str, Path], args: argparse.Namespace, keep_indices=None):
    hamiltonian, dipoles, psi0, e_gs = load_artifacts(paths)
    if keep_indices is None:
        keep_indices, kept, dropped, weights = centered_dipole_weights(dipoles, psi0)
    else:
        _, _, _, weights = centered_dipole_weights(dipoles, psi0)
        kept = [
            ("X", "Y", "Z")[index] if index < 3 else str(index)
            for index in keep_indices
        ]
        dropped = [
            ("X", "Y", "Z")[index] if index < 3 else str(index)
            for index in range(len(dipoles))
            if index not in keep_indices
        ]
    if not keep_indices:
        raise ValueError("All centered dipole directions have near-zero norm.")

    filtered_dipoles = [dipoles[index] for index in keep_indices]
    started = time.perf_counter()
    x_energy = np.linspace(0.0, float(args.xlim), int(args.n_points))
    omega_grid = x_energy / HARTREE_TO_EV
    broadening = 0.136 / HARTREE_TO_EV
    n_cutoff, mkct, result, intensity, history = cfmkct_autocutoff(
        hamiltonian,
        filtered_dipoles,
        psi0,
        e_gs,
        omega_grid,
        broadening,
        tolerance=args.spectral_convergence,
        mkct_backend=args.mkct_backend,
    )
    info = {
        "N_cutoff": int(n_cutoff),
        "history": history,
        "kept_directions": ";".join(kept),
        "dropped_directions": ";".join(dropped),
        "centered_dipole_weights": ";".join(f"{weight:.12e}" for weight in weights),
        "mkct_actual_backend": getattr(mkct, "actual_backend", "scipy"),
        "raw_isotropic_max": float(np.max(np.asarray(result["isotropic"], dtype=float))),
    }
    return x_energy, intensity, info, time.perf_counter() - started


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_overlay_plot(
    spectra: list[tuple[str, np.ndarray, np.ndarray]],
    rows: list[dict[str, object]],
    output_path: Path,
) -> None:
    if not spectra:
        return
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(8.0, 4.8))
    for label, energy, intensity in spectra:
        axis.plot(energy, intensity, linewidth=1.4, label=label)
    axis.set_xlabel("Excitation energy / eV")
    axis.set_ylabel("Normalized intensity")
    axis.set_xlim(float(np.min(spectra[0][1])), float(np.max(spectra[0][1])))
    axis.set_ylim(bottom=0.0)
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    dropped = [
        f"{row['variant'] or 'full'}: {row['dropped_directions']}"
        for row in rows
        if row.get("status") == "ok" and row.get("dropped_directions")
    ]
    if dropped:
        axis.text(
            0.01,
            0.99,
            "Dropped: " + "; ".join(dropped),
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontsize=7,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    pdf_path = output_path.with_suffix(".pdf")
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved spectrum overlay: {output_path}", flush=True)
    print(f"Saved spectrum overlay PDF: {pdf_path}", flush=True)


def main() -> int:
    args = parse_args()
    result_root = Path(args.result_root)
    log_root = Path(args.log_root)
    result_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    env = benchmark_env(result_root)

    data_name = molecule_basis_name(
        args.mol_name,
        args.basis,
        args.active_electrons,
        args.active_orbitals,
        backend=args.backend,
    )
    dataset_dir = Path("molecules") / data_name
    summary_path = result_root / "benzene_nqs_export_modes_summary.csv"
    plot_output = (
        Path(args.plot_output)
        if args.plot_output is not None
        else result_root / "benzene_nqs_export_modes_spectra.png"
    )

    full_command = [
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
        str(result_root),
        "--run-label",
        args.run_label,
        "--no-run-mkct",
        "--run-mkct-nqs",
        "--no-run-mkct-elph-qubit",
        "--no-run-mkct-elph-qubit-encoded",
        "--no-run-mkct-nqs-elph",
        "--no-run-mkct-nqs-elph-encoded",
        "--no-run-naqs-joint-elph",
        "--retrain-nqs",
        "--nqs-export-mode",
        "full",
        "--molecule-aware-nqs",
        "--nqs-device",
        args.nqs_device,
        "--nqs-moments-device",
        args.nqs_moments_device,
        "--nqs-train-epochs",
        str(args.nqs_train_epochs),
        "--nqs-seed",
        str(args.nqs_seed),
        "--nqs-lr",
        str(args.nqs_lr),
        "--nqs-lr-lut",
        str(args.nqs_lr_lut),
        "--nqs-output-freq",
        str(args.nqs_output_freq),
        "--n-layer",
        str(args.n_layer),
        "--n-hid",
        str(args.n_hid),
        "--n-layer-phase",
        str(args.n_layer_phase),
        "--n-hid-phase",
        str(args.n_hid_phase),
        "--xlim",
        str(args.xlim),
        "--n-points",
        str(args.n_points),
        "--spectral-convergence",
        str(args.spectral_convergence),
        "--mkct-backend",
        args.mkct_backend,
    ]

    rows: list[dict[str, object]] = []
    spectra: list[tuple[str, np.ndarray, np.ndarray]] = []
    if args.skip_full_train:
        print("Skipping first full retraining stage by request.", flush=True)
        full_elapsed = 0.0
    else:
        print("Running first benchmark stage: retrain NQS and export full artifacts.", flush=True)
        full_elapsed = run_logged(
            full_command,
            log_root / "001_full_train_export.log",
            env,
            args.dry_run,
        )

    if args.dry_run:
        for cap in args.sampled_unique:
            variant = f"sampled_top{cap}"
            sampled_command = sampled_export_command(args, data_name, variant, cap)
            print(" ".join(sampled_command), flush=True)
        return 0

    full_paths = artifact_paths(dataset_dir, data_name, None)
    full_stats = artifact_stats(full_paths)
    full_energy, full_intensity, full_info, full_spectrum_elapsed = spectrum_for(full_paths, args)
    spectra.append(("full", full_energy, full_intensity))
    rows.append(
        {
            "mode": "full",
            "variant": "",
            "status": "ok",
            "error": "",
            "requested_unique_cap": full_stats["dimension"],
            "effective_unique_cap": full_stats["dimension"],
            "unique_cap": full_stats["dimension"],
            "export_seconds": f"{full_elapsed:.6f}",
            "spectrum_seconds": f"{full_spectrum_elapsed:.6f}",
            "dimension": full_stats["dimension"],
            "hamiltonian_nnz": full_stats["hamiltonian_nnz"],
            "dipole_nnz_total": full_stats["dipole_nnz_total"],
            "artifact_bytes": full_stats["artifact_bytes"],
            "psi0_norm": f"{full_stats['psi0_norm']:.12e}",
            "N_cutoff": full_info["N_cutoff"],
            "kept_directions": full_info["kept_directions"],
            "dropped_directions": full_info["dropped_directions"],
            "centered_dipole_weights": full_info["centered_dipole_weights"],
            "spectrum_mae_vs_full": "0.000000000000e+00",
            "spectrum_linf_vs_full": "0.000000000000e+00",
        }
    )

    for index, cap in enumerate(args.sampled_unique, start=2):
        variant = f"sampled_top{cap}"
        print(
            f"Running sampled export benchmark: variant={variant}, unique_cap={cap}.",
            flush=True,
        )
        sampled_command = sampled_export_command(args, data_name, variant, cap)
        export_elapsed = run_logged(
            sampled_command,
            log_root / f"{index:03d}_{variant}_export.log",
            env,
            args.dry_run,
        )
        paths = artifact_paths(dataset_dir, data_name, variant)
        stats = artifact_stats(paths)
        effective_cap = min(int(cap), int(full_stats["dimension"]))
        try:
            hamiltonian, dipoles, psi0, _ = load_artifacts(paths)
            del hamiltonian
            keep_indices, _, _, _ = centered_dipole_weights(dipoles, psi0)
            _, intensity, info, spectrum_elapsed = spectrum_for(
                paths, args, keep_indices=keep_indices
            )
            spectra.append((variant, full_energy, intensity))
            _, reference_intensity, _, _ = spectrum_for(
                full_paths, args, keep_indices=keep_indices
            )
            diff = np.asarray(intensity) - np.asarray(reference_intensity)
            row = {
                "mode": "sampled",
                "variant": variant,
                "status": "ok",
                "error": "",
                "requested_unique_cap": cap,
                "effective_unique_cap": effective_cap,
                "unique_cap": cap,
                "export_seconds": f"{export_elapsed:.6f}",
                "spectrum_seconds": f"{spectrum_elapsed:.6f}",
                "dimension": stats["dimension"],
                "hamiltonian_nnz": stats["hamiltonian_nnz"],
                "dipole_nnz_total": stats["dipole_nnz_total"],
                "artifact_bytes": stats["artifact_bytes"],
                "psi0_norm": f"{stats['psi0_norm']:.12e}",
                "N_cutoff": info["N_cutoff"],
                "kept_directions": info["kept_directions"],
                "dropped_directions": info["dropped_directions"],
                "centered_dipole_weights": info["centered_dipole_weights"],
                "spectrum_mae_vs_full": f"{float(np.mean(np.abs(diff))):.12e}",
                "spectrum_linf_vs_full": f"{float(np.max(np.abs(diff))):.12e}",
            }
        except ValueError as error:
            _, dipoles, psi0, _ = load_artifacts(paths)
            _, kept, dropped, weights = centered_dipole_weights(dipoles, psi0)
            row = {
                "mode": "sampled",
                "variant": variant,
                "status": "failed",
                "error": str(error),
                "requested_unique_cap": cap,
                "effective_unique_cap": effective_cap,
                "unique_cap": cap,
                "export_seconds": f"{export_elapsed:.6f}",
                "spectrum_seconds": "0.000000",
                "dimension": stats["dimension"],
                "hamiltonian_nnz": stats["hamiltonian_nnz"],
                "dipole_nnz_total": stats["dipole_nnz_total"],
                "artifact_bytes": stats["artifact_bytes"],
                "psi0_norm": f"{stats['psi0_norm']:.12e}",
                "N_cutoff": "",
                "kept_directions": ";".join(kept),
                "dropped_directions": ";".join(dropped),
                "centered_dipole_weights": ";".join(
                    f"{weight:.12e}" for weight in weights
                ),
                "spectrum_mae_vs_full": "",
                "spectrum_linf_vs_full": "",
            }
        rows.append(
            row
        )
        write_rows(summary_path, rows)

    write_rows(summary_path, rows)
    metadata = {
        "data_name": data_name,
        "full_energy_grid_ev_min": float(full_energy[0]),
        "full_energy_grid_ev_max": float(full_energy[-1]),
        "summary_csv": str(summary_path),
        "logs": str(log_root),
        "note": (
            "The full row includes retraining plus full export. Sampled rows "
            "reuse the saved NQS checkpoint via run_moments -c and do not retrain."
        ),
    }
    (result_root / "benzene_nqs_export_modes_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True)
    )
    save_overlay_plot(spectra, rows, plot_output)
    print(f"Saved benchmark summary: {summary_path}", flush=True)
    return 0


def sampled_export_command(
    args: argparse.Namespace,
    data_name: str,
    variant: str,
    cap: int,
) -> list[str]:
    export_device = "cupy" if args.nqs_moments_device == "auto" else args.nqs_moments_device
    return [
        args.python_bin,
        "-u",
        "-m",
        "aurora_mkct.nqs.run_moments",
        "-c",
        "--export-only",
        "--nqs-export-mode",
        "sampled",
        "--nqs-artifact-variant",
        variant,
        "--sampled-export-n-samps",
        str(args.sampled_export_n_samps),
        "--sampled-export-unq-max",
        str(cap),
        "-NOM",
        "0",
        "-device",
        export_device,
        "-o",
        str(Path("data") / data_name),
        "-m",
        str(Path("molecules") / data_name),
        "-single_phase",
        "-n",
        "1",
        "-output_freq",
        str(args.nqs_output_freq),
        "-save_freq",
        "-1",
        "-n_samps",
        str(args.sampled_export_n_samps),
        "-n_samps_max",
        str(max(args.sampled_export_n_samps, cap)),
        "-n_unq_samps_min",
        str(min(cap, args.sampled_export_n_samps)),
        "-n_unq_samps_max",
        str(max(cap, args.sampled_export_n_samps)),
        "-n_layer",
        str(args.n_layer),
        "-n_hid",
        str(args.n_hid),
        "-n_layer_phase",
        str(args.n_layer_phase),
        "-n_hid_phase",
        str(args.n_hid_phase),
        "-lr",
        str(args.nqs_lr),
        "-lr_lut",
        str(args.nqs_lr_lut),
        "-s",
        str(args.nqs_seed),
        "-n_train",
        "0",
    ]


if __name__ == "__main__":
    raise SystemExit(main())
