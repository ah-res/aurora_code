"""Run multiseed electronic MKCT-NQS spectra for C14H10.

This script uses electronic VMC NQS checkpoints only. It does not run IRL or
any electron-phonon MKCT-NQS-ELPH stages.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(ROOT / "result" / "c14h10_multiseed_mkct_nqs" / ".matplotlib"),
)

import matplotlib as mpl

mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)

import matplotlib.pyplot as plt
import numpy as np

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aurora_mkct import active_space_tag, basis_tag, generate_mol_data, nqs_tagged_stem
from aurora_mkct.mkct.nqs_operator import build_matrix_free_nqs_mkct_data
from aurora_mkct.mkct.utils_mkct import HARTREE_TO_EV, cfmkct_autocutoff
from py_scripts.nevergrad_nqs_search import resolve_sampling_defaults


def parse_int_list(value: str) -> list[int]:
    seeds = [int(item) for item in str(value).split(",") if item.strip()]
    if not seeds:
        raise argparse.ArgumentTypeError("At least one seed is required.")
    return seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multiseed VMC electronic MKCT-NQS spectra for C14H10."
    )
    parser.add_argument("--python-bin", default="/home/ah494165/miniforge3/envs/KPNQS/bin/python")
    parser.add_argument("--mol-name", default="C14H10")
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--backend", choices=("pyscf", "psi4"), default="pyscf")
    parser.add_argument("--active-electrons", type=int, default=14)
    parser.add_argument("--active-orbitals", type=int, default=14)
    parser.add_argument("--seeds", type=parse_int_list, default=parse_int_list("111,222,333"))
    parser.add_argument("--result-root", type=Path, default=Path("result/c14h10_multiseed_mkct_nqs"))
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--broadening-eV", type=float, default=0.1)
    parser.add_argument("--profile", choices=("gaussian", "lorentzian"), default="gaussian")
    parser.add_argument("--spectral-convergence", type=float, default=1e-3)
    parser.add_argument("--max-cutoff", type=int, default=None)
    parser.add_argument("--nqs-device", choices=("auto", "cpu", "torch_cpu", "cuda"), default="cuda")
    parser.add_argument("--matrix-free-device", choices=("cpu", "cupy", "auto"), default="cupy")
    parser.add_argument("--mkct-backend", choices=("scipy", "cupy", "auto"), default="cupy")
    parser.add_argument("--clear-gpu-cache-interval", type=int, default=1)
    parser.add_argument("--psi-batch-size", type=int, default=50000)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--nqs-train-epochs", type=int, default=3000)
    parser.add_argument("--nqs-output-freq", type=int, default=1000)
    parser.add_argument("--nqs-save-freq", type=int, default=-1)
    parser.add_argument("--nqs-lr", type=float, default=0.001)
    parser.add_argument("--nqs-lr-lut", type=float, default=0.001)
    parser.add_argument("--n-layer", type=int, default=1)
    parser.add_argument("--n-hid", type=int, default=64)
    parser.add_argument("--n-layer-phase", type=int, default=1)
    parser.add_argument("--n-hid-phase", type=int, default=128)
    parser.add_argument("--nqs-n-samps", type=int, default=None)
    parser.add_argument("--nqs-n-samps-max", type=int, default=None)
    parser.add_argument("--nqs-n-unq-samps-min", type=int, default=None)
    parser.add_argument("--nqs-n-unq-samps-max", type=int, default=None)
    parser.add_argument("--retrain-nqs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_torch_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def checkpoint_path(exp_name: Path, basis: str, active_electrons: int, active_orbitals: int) -> Path:
    run_tag = f"{basis_tag(basis)}_{active_space_tag(active_electrons, active_orbitals)}"
    checkpoint = exp_name / f"{nqs_tagged_stem(f'energy_optimizer_{run_tag}')}.pth"
    legacy_checkpoint = exp_name / f"energy_optimizer_{run_tag}.pth"
    if not checkpoint.is_file() and legacy_checkpoint.is_file():
        return legacy_checkpoint
    return checkpoint


def train_command(args: argparse.Namespace, mol_dir: Path, exp_name: Path, sampling: dict[str, int], seed: int) -> list[str]:
    return [
        args.python_bin,
        "-u",
        "-m",
        "aurora_mkct.nqs.run",
        "-device",
        resolve_torch_device(args.nqs_device),
        "-o",
        str(exp_name),
        "-m",
        str(mol_dir),
        "-single_phase",
        "-n",
        "1",
        "-output_freq",
        str(args.nqs_output_freq),
        "-save_freq",
        str(args.nqs_save_freq),
        "-n_samps",
        str(sampling["n_samps"]),
        "-n_samps_max",
        str(sampling["n_samps_max"]),
        "-n_unq_samps_min",
        str(sampling["n_unq_samps_min"]),
        "-n_unq_samps_max",
        str(sampling["n_unq_samps_max"]),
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
        str(seed),
        "-n_train",
        str(args.nqs_train_epochs),
    ]


def write_spectrum_csv(path: Path, energy: np.ndarray, intensity: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["energy_eV", "intensity"])
        writer.writerows(zip(energy, intensity))


def run_seed(
    args: argparse.Namespace,
    data_name: str,
    mol_dir: Path,
    sampling: dict[str, int],
    seed: int,
    env: dict[str, str],
) -> dict:
    seed_dir = args.result_root / f"seed_{seed}"
    nqs_dir = seed_dir / "nqs" / data_name
    spectrum_dir = seed_dir / "spectrum"
    log_path = seed_dir / f"{data_name}_seed{seed}.log"
    nqs_dir.mkdir(parents=True, exist_ok=True)
    spectrum_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    checkpoint = checkpoint_path(
        nqs_dir,
        args.basis,
        args.active_electrons,
        args.active_orbitals,
    )
    command = train_command(args, mol_dir, nqs_dir, sampling, seed)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"Started: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
        log.write(f"Data name: {data_name}\n")
        log.write(f"Seed: {seed}\n")
        log.write(f"Sampling: {json.dumps(sampling, sort_keys=True)}\n")
        log.write(f"Training command: {' '.join(shlex.quote(part) for part in command)}\n\n")
        log.flush()
        if args.dry_run:
            log.write("Dry run: training and MKCT recursion were not executed.\n")
            return {
                "seed": seed,
                "status": "dry-run",
                "log_file": str(log_path),
                "seconds": 0.0,
            }
        if args.retrain_nqs or not checkpoint.is_file():
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        else:
            log.write(f"Reusing checkpoint: {checkpoint}\n")

        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            hamiltonian, dipoles, psi0, energy0 = build_matrix_free_nqs_mkct_data(
                str(mol_dir),
                exp_name=str(nqs_dir),
                lr=args.nqs_lr,
                lr_lut=args.nqs_lr_lut,
                n_samps=sampling["n_samps"],
                n_samps_max=sampling["n_samps_max"],
                n_unq_samps_min=sampling["n_unq_samps_min"],
                n_unq_samps_max=sampling["n_unq_samps_max"],
                n_hid=args.n_hid,
                n_layer=args.n_layer,
                n_hid_phase=args.n_hid_phase,
                n_layer_phase=args.n_layer_phase,
                chunk_size=args.chunk_size,
                matrix_free_device=args.matrix_free_device,
                psi_batch_size=args.psi_batch_size,
                seed=seed,
            )
            omega_eV = np.linspace(0.0, args.xlim, args.n_points)
            omega_grid = omega_eV / HARTREE_TO_EV
            broadening = args.broadening_eV / HARTREE_TO_EV
            n_cutoff, mkct, result, intensity, history, selected_elapsed_s = cfmkct_autocutoff(
                hamiltonian,
                dipoles,
                psi0,
                energy0,
                omega_grid,
                broadening,
                profile=args.profile,
                tolerance=args.spectral_convergence,
                max_cutoff=args.max_cutoff,
                mkct_backend=args.mkct_backend,
                clear_gpu_cache_interval=args.clear_gpu_cache_interval,
                return_timing=True,
            )

    intensity = np.asarray(intensity, dtype=float)
    energy_path = spectrum_dir / f"{data_name}_seed{seed}_energy_eV.npy"
    intensity_path = spectrum_dir / f"{data_name}_seed{seed}_intensity.npy"
    spectrum_csv = spectrum_dir / f"{data_name}_seed{seed}_spectrum.csv"
    info_path = spectrum_dir / f"{data_name}_seed{seed}_info.json"
    np.save(energy_path, omega_eV)
    np.save(intensity_path, intensity)
    write_spectrum_csv(spectrum_csv, omega_eV, intensity)
    info = {
        "seed": int(seed),
        "data_name": data_name,
        "n_cutoff": int(n_cutoff),
        "spectral_convergence": float(args.spectral_convergence),
        "energy0_hartree": float(energy0),
        "lanczos_center": float(mkct.lanczos_center),
        "lanczos_scale": float(mkct.lanczos_scale),
        "mkct_actual_backend": getattr(mkct, "actual_backend", "scipy"),
        "selected_elapsed_s": float(selected_elapsed_s),
        "history": history,
        "energy_path": str(energy_path),
        "intensity_path": str(intensity_path),
        "spectrum_csv": str(spectrum_csv),
        "log_file": str(log_path),
    }
    info_path.write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8")
    info["status"] = "ok"
    info["seconds"] = time.perf_counter() - started
    info["info_path"] = str(info_path)
    return info


def plot_multiseed(result_root: Path, data_name: str, rows: list[dict]) -> Path:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    if not ok_rows:
        raise ValueError("No successful seed spectra are available to plot.")

    energies = [np.load(row["energy_path"]) for row in ok_rows]
    if any(not np.allclose(energies[0], energy) for energy in energies[1:]):
        raise ValueError("Seed spectra use different energy grids.")
    intensities = np.vstack([np.load(row["intensity_path"]) for row in ok_rows])
    mean = np.mean(intensities, axis=0)
    std = np.std(intensities, axis=0, ddof=1) if len(ok_rows) > 1 else np.zeros_like(mean)

    fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    colors = plt.get_cmap("tab10").colors
    for idx, row in enumerate(ok_rows):
        ax.plot(
            energies[0],
            intensities[idx],
            color=colors[idx % len(colors)],
            lw=0.8,
            alpha=0.65,
            label=f"Seed {row['seed']}",
        )
    ax.plot(energies[0], mean, color="black", lw=1.6, label="Mean")
    ax.plot(energies[0], mean + std, color="0.35", lw=0.8, linestyle="--", label="Mean +/- SD")
    ax.plot(energies[0], np.clip(mean - std, 0.0, None), color="0.35", lw=0.8, linestyle="--")
    ax.set_xlabel("Excitation energy (eV)")
    ax.set_ylabel("Normalized intensity")
    ax.set_xlim(float(energies[0][0]), float(energies[0][-1]))
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="upper right", fontsize=6)
    ax.grid(True, linewidth=0.4, alpha=0.25)
    output = result_root / f"{data_name}_multiseed_mkct_nqs_spectrum.png"
    fig.savefig(output, dpi=600, bbox_inches="tight")
    plt.close(fig)

    summary_csv = result_root / f"{data_name}_multiseed_mkct_nqs_spectrum_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["energy_eV", "mean_intensity", "std_intensity"])
        writer.writerows(zip(energies[0], mean, std))
    return output


def write_manifest(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "seed",
        "status",
        "n_cutoff",
        "seconds",
        "selected_elapsed_s",
        "mkct_actual_backend",
        "energy0_hartree",
        "spectrum_csv",
        "plot_file",
        "info_path",
        "log_file",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    os.chdir(ROOT)
    args.result_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(ROOT))
    env.setdefault("MPLCONFIGDIR", str(args.result_root / ".matplotlib"))
    env.setdefault("TMPDIR", str(args.result_root / ".tmp"))
    env.setdefault("TEMP", env["TMPDIR"])
    env.setdefault("TMP", env["TMPDIR"])
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    data_name = generate_mol_data(
        args.mol_name,
        basis=args.basis,
        use_cache=True,
        active_electrons=args.active_electrons,
        active_orbitals=args.active_orbitals,
        backend=args.backend,
        run_ccsd=False,
        run_ccsd_t=True,
        run_fci=False,
    )
    metadata_path = ROOT / "molecules" / data_name / f"{data_name}_active_space.json"
    with metadata_path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    sector_dimension = int(metadata["sector_dimension"])
    sampling = resolve_sampling_defaults(
        sector_dimension,
        n_samps=args.nqs_n_samps,
        n_samps_max=args.nqs_n_samps_max,
        n_unq_samps_min=args.nqs_n_unq_samps_min,
        n_unq_samps_max=args.nqs_n_unq_samps_max,
    )
    mol_dir = ROOT / "molecules" / data_name

    config = {
        "data_name": data_name,
        "molecule": args.mol_name,
        "active_electrons": args.active_electrons,
        "active_orbitals": args.active_orbitals,
        "seeds": args.seeds,
        "sampling": sampling,
        "spectral_convergence": args.spectral_convergence,
        "note": "Electronic VMC MKCT-NQS only; IRL and ELPH stages are not run.",
    }
    (args.result_root / "c14h10_multiseed_mkct_nqs_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    rows = []
    failures = []
    manifest_path = args.result_root / "c14h10_multiseed_mkct_nqs_manifest.csv"
    for seed in args.seeds:
        print(f"Running {data_name} seed={seed} with sampling={sampling}", flush=True)
        try:
            row = run_seed(args, data_name, mol_dir, sampling, seed, env)
        except Exception as exc:
            row = {"seed": seed, "status": "failed", "log_file": "", "seconds": 0.0}
            failures.append((seed, str(exc)))
            print(f"  FAILED seed={seed}: {exc}", flush=True)
        else:
            print(f"  ok seed={seed}: N_cutoff={row.get('n_cutoff')}", flush=True)
        rows.append(row)
        write_manifest(manifest_path, rows)

    if not args.dry_run and any(row.get("status") == "ok" for row in rows):
        plot_path = plot_multiseed(args.result_root, data_name, rows)
        for row in rows:
            if row.get("status") == "ok":
                row["plot_file"] = str(plot_path)
        write_manifest(manifest_path, rows)
        print(f"Saved multiseed plot: {plot_path}", flush=True)

    if failures:
        print("Failures:")
        for seed, message in failures:
            print(f"  seed {seed}: {message}")
        return 1
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
