"""Compare matrix-free MKCT-NQS against the original full-export path.

By default this runs H2, NH3, and C6H6 from the repository root.  For each
molecule it generates the original electronic MKCT-NQS result with
``main_total.py`` when the saved spectrum/artifacts are missing, then evaluates
the same trained NQS checkpoint with matrix-free Pauli matvecs.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault(
    "MPLCONFIGDIR", str(ROOT / "result" / ".matplotlib_matrix_free_mkct_nqs")
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

from aurora_mkct.filenames import nqs_artifact_name  # noqa: E402
from aurora_mkct.chem.utils_geometry import generate_mol_data  # noqa: E402
from aurora_mkct.mkct.mkctpy import CFMKCT  # noqa: E402
from aurora_mkct.mkct.nqs_operator import build_matrix_free_nqs_mkct_data  # noqa: E402
from aurora_mkct.mkct.utils_mkct import HARTREE_TO_EV, cfmkct_autocutoff  # noqa: E402


DEFAULT_MOLECULES = {
    "H2_1": (2, 2),
    "NH3": (8, 7),
    "C6H6": (6, 6),
}


def parse_molecule(text):
    parts = [part.strip() for part in text.split(":")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("molecule spec must be NAME:NELEC:NORB")
    return parts[0], int(parts[1]), int(parts[2])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark matrix-free electronic MKCT-NQS on H2, NH3, and C6H6."
    )
    parser.add_argument(
        "--molecule",
        action="append",
        type=parse_molecule,
        help="Molecule spec NAME:ACTIVE_ELECTRONS:ACTIVE_ORBITALS. May repeat.",
    )
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--backend", choices=("pyscf", "psi4"), default="pyscf")
    parser.add_argument("--result-root", default="result/matrix_free_mkct_nqs")
    parser.add_argument("--log-root", default="result/logs/matrix_free_mkct_nqs")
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
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--spectral-convergence", type=float, default=1e-3)
    parser.add_argument("--max-cutoff", type=int, default=None)
    parser.add_argument("--n-cutoff", type=int, default=None)
    parser.add_argument("--broadening-ev", type=float, default=0.1)
    parser.add_argument("--profile", choices=("gaussian", "lorentzian"), default="gaussian")
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--psi-batch-size", type=int, default=50000)
    parser.add_argument(
        "--matrix-free-backend",
        choices=("scipy", "cupy", "auto"),
        default="cupy",
    )
    parser.add_argument(
        "--skip-original-run",
        action="store_true",
        help="Require existing original MKCT-NQS artifacts and spectra.",
    )
    parser.add_argument(
        "--force-original-run",
        action="store_true",
        help="Always rerun the original full-export implementation first.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def benchmark_env(result_root):
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(ROOT))
    env.setdefault("MPLCONFIGDIR", str(result_root / ".matplotlib"))
    env.setdefault("TMPDIR", str(result_root / ".tmp"))
    env.setdefault("TEMP", env["TMPDIR"])
    env.setdefault("TMP", env["TMPDIR"])
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    return env


def run_logged(command, log_path, env, dry_run):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    quoted = " ".join(command)
    print(quoted, flush=True)
    started = time.perf_counter()
    with log_path.open("w") as handle:
        handle.write(f"Started: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
        handle.write(f"Working directory: {ROOT}\n")
        handle.write(f"Command: {quoted}\n\n")
        handle.flush()
        if not dry_run:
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


def run_label_tag(label):
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label)).strip("._-")
    if not tag:
        raise ValueError("run label must contain a letter or digit.")
    return tag


def original_paths(data_name, args, molecule_name):
    dataset_dir = ROOT / "molecules" / data_name
    result_dir = ROOT / args.result_root / data_name / run_label_tag(
        f"original_{molecule_name}"
    )
    return {
        "energy": dataset_dir / f"{data_name}_energy_mkct_NQS.npy",
        "intensity": dataset_dir / f"{data_name}_intensity_mkct_NQS.npy",
        "spectrum_csv": (
            result_dir
            / f"{data_name}_spectral_MKCT_NQS_{args.spectral_convergence}.csv"
        ),
        "ham": dataset_dir / nqs_artifact_name(data_name, "ham_sp.pkl"),
        "dip": dataset_dir / nqs_artifact_name(data_name, "dip_sp_XYZ.pkl"),
        "psi": dataset_dir / nqs_artifact_name(data_name, "psi0.npy"),
        "energy_meta": dataset_dir / nqs_artifact_name(data_name, "e_gs_HSC_NOM.npy"),
    }


def original_ready(paths):
    artifacts = ("ham", "dip", "psi", "energy_meta")
    spectrum = (
        paths["spectrum_csv"].is_file()
        or (paths["energy"].is_file() and paths["intensity"].is_file())
    )
    return spectrum and all(paths[key].is_file() for key in artifacts)


def ensure_molecule_data(name, active_electrons, active_orbitals, args):
    print(f"Ensuring molecular data for {name} {active_electrons}e/{active_orbitals}o.")
    data_name = generate_mol_data(
        name,
        basis=args.basis,
        use_cache=True,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
        backend=args.backend,
        run_ccsd=False,
        run_ccsd_t=True,
        run_fci=False,
    )
    dataset_dir = ROOT / "molecules" / data_name
    required = [
        dataset_dir / f"{data_name}.hdf5",
        dataset_dir / f"{data_name}_active_space.json",
        dataset_dir / f"{data_name}_qubit_hamiltonian.pkl",
        dataset_dir / f"{data_name}_qubit_dipole_series.pkl",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Molecular-data generation did not create required benchmark "
            "inputs: " + ", ".join(missing)
        )
    return data_name


def load_original_spectrum(paths):
    if paths["spectrum_csv"].is_file():
        data = np.genfromtxt(paths["spectrum_csv"], delimiter=",", names=True)
        return np.asarray(data["energy_eV"]), np.asarray(data["intensity"])
    return np.load(paths["energy"]), np.load(paths["intensity"])


def main_total_command(args, molecule_name, active_electrons, active_orbitals):
    return [
        args.python_bin,
        "-u",
        "py_scripts/main_total.py",
        "--mol-name",
        molecule_name,
        "--basis",
        args.basis,
        "--active-electrons",
        str(active_electrons),
        "--active-orbitals",
        str(active_orbitals),
        "--backend",
        args.backend,
        "--result-root",
        args.result_root,
        "--run-label",
        f"original_{molecule_name}",
        "--no-run-mkct",
        "--run-mkct-nqs",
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
        "--nqs-device",
        args.nqs_device,
        "--nqs-moments-device",
        args.nqs_moments_device,
        "--xlim",
        str(args.xlim),
        "--n-points",
        str(args.n_points),
        "--spectral-convergence",
        str(args.spectral_convergence),
        "--mkct-backend",
        "scipy",
    ]


def matrix_free_spectrum(data_name, args):
    molecule_dir = ROOT / "molecules" / data_name
    print(f"Building matrix-free MKCT-NQS inputs for {data_name}.", flush=True)
    started = time.perf_counter()
    hamiltonian, dipoles, psi0, energy = build_matrix_free_nqs_mkct_data(
        str(molecule_dir),
        exp_name=str(ROOT / "data" / data_name),
        lr=args.nqs_lr,
        lr_lut=args.nqs_lr_lut,
        n_hid=args.n_hid,
        n_layer=args.n_layer,
        n_hid_phase=args.n_hid_phase,
        n_layer_phase=args.n_layer_phase,
        chunk_size=args.chunk_size,
        matrix_free_device=(
            "cpu" if args.matrix_free_backend == "scipy" else args.matrix_free_backend
        ),
        psi_batch_size=args.psi_batch_size,
        seed=args.nqs_seed,
    )
    load_elapsed = time.perf_counter() - started
    x_energy = np.linspace(0.0, float(args.xlim), int(args.n_points))
    omega_grid = x_energy / HARTREE_TO_EV
    broadening = args.broadening_ev / HARTREE_TO_EV
    print(f"Running matrix-free CF-MKCT spectrum for {data_name}.", flush=True)
    started = time.perf_counter()
    if args.n_cutoff is None:
        n_cutoff, mkct, result, intensity, history = cfmkct_autocutoff(
            hamiltonian,
            dipoles,
            psi0,
            energy,
            omega_grid,
            broadening,
            profile=args.profile,
            tolerance=args.spectral_convergence,
            max_cutoff=args.max_cutoff,
            mkct_backend=args.matrix_free_backend,
        )
    else:
        history = [(int(args.n_cutoff), np.nan)]
        mkct = CFMKCT(
            H=hamiltonian,
            dip_sp_XYZ=dipoles,
            N_cutoff=int(args.n_cutoff),
            psi0=psi0,
            E0=energy,
            backend=args.matrix_free_backend,
        )
        result = mkct.spectrum(omega_grid, broadening=broadening, profile=args.profile)
        raw = np.asarray(result["isotropic"], dtype=float)
        maximum = np.max(raw)
        if not np.isfinite(maximum) or maximum <= mkct.norm_tol:
            raise ValueError("matrix-free spectrum has no finite positive intensity.")
        intensity = raw / maximum
        n_cutoff = int(args.n_cutoff)
    spectrum_elapsed = time.perf_counter() - started
    print(
        f"Matrix-free CF-MKCT completed for {data_name}: "
        f"N_cutoff={int(n_cutoff)}, elapsed={spectrum_elapsed:.3f} s.",
        flush=True,
    )
    return x_energy, intensity, {
        "n_cutoff": int(n_cutoff),
        "load_elapsed_s": load_elapsed,
        "spectrum_elapsed_s": spectrum_elapsed,
        "actual_backend": getattr(mkct, "actual_backend", "scipy"),
        "history": history,
    }


def plot_overlay(path, title, original_energy, original_intensity, mf_energy, mf_intensity):
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    plt.plot(original_energy, original_intensity, label="original full export", linewidth=1.8)
    plt.plot(mf_energy, mf_intensity, "--", label="matrix-free", linewidth=1.5)
    plt.xlabel("Energy (eV)")
    plt.ylabel("Normalized intensity")
    plt.title(title)
    plt.xlim(min(original_energy[0], mf_energy[0]), max(original_energy[-1], mf_energy[-1]))
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.savefig(path.with_suffix(".pdf"))
    plt.close()


def main():
    args = parse_args()
    molecules = args.molecule or [
        (name, *active) for name, active in DEFAULT_MOLECULES.items()
    ]
    result_root = ROOT / args.result_root
    log_root = ROOT / args.log_root
    result_root.mkdir(parents=True, exist_ok=True)
    env = benchmark_env(result_root)
    rows = []

    for index, (name, active_electrons, active_orbitals) in enumerate(molecules, start=1):
        data_name = ensure_molecule_data(
            name, active_electrons, active_orbitals, args
        )
        paths = original_paths(data_name, args, name)
        if args.force_original_run or not original_ready(paths):
            if args.skip_original_run:
                missing = [str(path) for path in paths.values() if not path.is_file()]
                raise FileNotFoundError(
                    "Missing original MKCT-NQS artifacts/spectra: " + ", ".join(missing)
                )
            elapsed = run_logged(
                main_total_command(args, name, active_electrons, active_orbitals),
                log_root / f"{index:03d}_{data_name}_original.log",
                env,
                args.dry_run,
            )
        else:
            elapsed = 0.0
            print(f"Original MKCT-NQS artifacts already present for {data_name}.")
        if args.dry_run:
            continue

        original_energy, original_intensity = load_original_spectrum(paths)
        mf_energy, mf_intensity, info = matrix_free_spectrum(data_name, args)
        max_abs_diff = float(np.max(np.abs(original_intensity - mf_intensity)))
        l2_diff = float(np.linalg.norm(original_intensity - mf_intensity))

        np.save(result_root / f"{data_name}_energy_matrix_free_mkct_NQS.npy", mf_energy)
        np.save(
            result_root / f"{data_name}_intensity_matrix_free_mkct_NQS.npy",
            mf_intensity,
        )
        plot_overlay(
            result_root / f"{data_name}_matrix_free_vs_original.png",
            data_name,
            original_energy,
            original_intensity,
            mf_energy,
            mf_intensity,
        )
        rows.append({
            "data_name": data_name,
            "active_electrons": active_electrons,
            "active_orbitals": active_orbitals,
            "original_elapsed_s": f"{elapsed:.6f}",
            "matrix_free_load_elapsed_s": f"{info['load_elapsed_s']:.6f}",
            "matrix_free_spectrum_elapsed_s": f"{info['spectrum_elapsed_s']:.6f}",
            "matrix_free_n_cutoff": info["n_cutoff"],
            "matrix_free_backend": info["actual_backend"],
            "max_abs_intensity_diff": f"{max_abs_diff:.12e}",
            "l2_intensity_diff": f"{l2_diff:.12e}",
            "overlay_png": str(
                result_root / f"{data_name}_matrix_free_vs_original.png"
            ),
        })

    if rows:
        summary_path = result_root / "matrix_free_mkct_nqs_summary.csv"
        with summary_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
