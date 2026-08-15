"""Run matrix-free electronic MKCT-NQS for the large pi-active suite."""

from __future__ import annotations

import csv
import json
import os
import shlex
import subprocess
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(ROOT / os.environ.get("RESULT_ROOT", "result/large_systems_mkct_nqs") / ".matplotlib"),
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import run_final_production_suite as production
from run_large_systems_pi_suite import DEFAULT_HR_CUTOFF


# These optimized geometries are sourced from pyscf_standard/gpu4pyscf_opt_freq.
# Active spaces keep only the conjugated pi electrons and pi orbitals.
PI_ACTIVE_MOLECULES = (
    #production.MoleculeSpec("C10H8", 10, 10, DEFAULT_HR_CUTOFF),
    production.MoleculeSpec("C14H10", 14, 14, DEFAULT_HR_CUTOFF),
    production.MoleculeSpec("C14H10_2", 14, 14, DEFAULT_HR_CUTOFF),
    production.MoleculeSpec("xanthone", 14, 14, DEFAULT_HR_CUTOFF),
)


def _set_mkct_nqs_defaults() -> None:
    os.environ.setdefault("RESULT_ROOT", "result/large_systems_mkct_nqs")
    os.environ.setdefault("LOG_ROOT", "result/logs/large_systems_mkct_nqs")
    os.environ.setdefault("RUN_LABEL_PREFIX", "large_systems_mkct_nqs")
    os.environ.setdefault("INCLUDE_H2_CHAIN", "0")
    os.environ.setdefault("NQS_PROFILES", "adaptive")
    os.environ.setdefault("RETRAIN_NQS", "1")
    os.environ.setdefault("RETRAIN_ELPH_NQS", "0")
    os.environ.setdefault("MKCT_NQS_MATRIX_FREE_DEVICE", "cupy")
    os.environ.setdefault("MKCT_NQS_CLEAR_GPU_CACHE_INTERVAL", "1")
    os.environ["RUN_NAQS_JOINT_ELPH"] = "0"


def _sampling_for_profile(args, profile: str, sector_dimension: int) -> dict[str, int]:
    if os.environ.get("MKCT_NQS_CAPPED_SAMPLING", "0") == "1":
        return {
            "n_samps": int(os.environ.get("MKCT_NQS_N_SAMPS", "5000")),
            "n_samps_max": int(os.environ.get("MKCT_NQS_N_SAMPS_MAX", "50000")),
            "n_unq_samps_min": int(
                os.environ.get("MKCT_NQS_N_UNQ_SAMPS_MIN", "1000")
            ),
            "n_unq_samps_max": int(
                os.environ.get("MKCT_NQS_N_UNQ_SAMPS_MAX", "5000")
            ),
        }
    if profile == "adaptive":
        from py_scripts.nevergrad_nqs_search import resolve_sampling_defaults

        return resolve_sampling_defaults(
            sector_dimension,
            n_samps=None,
            n_samps_max=None,
            n_unq_samps_min=None,
            n_unq_samps_max=None,
        )
    return {
        "n_samps": 100000,
        "n_samps_max": 10000000000,
        "n_unq_samps_min": 10000,
        "n_unq_samps_max": 100000,
    }


def _checkpoint_path(data_name: str, run_tag: str):
    from aurora_mkct.filenames import nqs_tagged_stem

    nqs_dir = Path("data") / data_name
    checkpoint = nqs_dir / f"{nqs_tagged_stem(f'energy_optimizer_{run_tag}')}.pth"
    legacy_checkpoint = nqs_dir / f"energy_optimizer_{run_tag}.pth"
    if not checkpoint.is_file() and legacy_checkpoint.is_file():
        return legacy_checkpoint
    return checkpoint


def _train_command(args, mol_dir: str, nqs_dir: Path, sampling: dict[str, int], output_freq: int):
    return [
        args.python_bin,
        "-u",
        "-m",
        "aurora_mkct.nqs.run",
        "-device",
        args.nqs_device,
        "-o",
        str(nqs_dir),
        "-m",
        mol_dir,
        "-single_phase",
        "-n",
        "1",
        "-output_freq",
        str(output_freq),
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
        str(os.environ.get("MKCT_NQS_LR_LUT", args.nqs_lr_lut)),
        "-s",
        str(args.nqs_seed),
        "-n_train",
        str(args.nqs_train_epochs),
    ]


def _write_spectrum_csv(path: Path, energy, intensity) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["energy_eV", "intensity"])
        writer.writerows(zip(energy, intensity))


def _plot_spectrum(path: Path, energy, intensity, title: str) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5), dpi=200)
    plt.plot(energy, intensity, label="matrix-free MKCT-NQS")
    plt.xlabel("Energy (eV)")
    plt.ylabel("Normalized intensity")
    plt.title(title)
    plt.xlim(float(energy[0]), float(energy[-1]))
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.savefig(path.with_suffix(".pdf"))
    plt.close()


def _run_matrix_free_spectrum(data_name: str, args, result_dir: Path):
    from aurora_mkct.mkct.mkctpy import CFMKCT
    from aurora_mkct.mkct.nqs_operator import build_matrix_free_nqs_mkct_data
    from aurora_mkct.mkct.utils_mkct import HARTREE_TO_EV, cfmkct_autocutoff

    molecule_dir = Path("molecules") / data_name
    matrix_free_device = os.environ.get("MKCT_NQS_MATRIX_FREE_DEVICE", "cupy").lower()
    if matrix_free_device not in {"cpu", "cupy", "auto"}:
        raise ValueError("MKCT_NQS_MATRIX_FREE_DEVICE must be cpu, cupy, or auto.")
    mkct_backend = "cupy" if matrix_free_device == "cupy" else "scipy"
    print(
        "Starting matrix-free MKCT-NQS spectrum stage: "
        f"data_name={data_name}, matrix_free_device={matrix_free_device}, "
        f"mkct_backend={mkct_backend}, result_dir={result_dir}.",
        flush=True,
    )
    hamiltonian, dipoles, psi0, energy = build_matrix_free_nqs_mkct_data(
        str(molecule_dir),
        exp_name=str(Path("data") / data_name),
        lr=args.nqs_lr,
        lr_lut=float(os.environ.get("MKCT_NQS_LR_LUT", args.nqs_lr_lut)),
        n_hid=args.n_hid,
        n_layer=args.n_layer,
        n_hid_phase=args.n_hid_phase,
        n_layer_phase=args.n_layer_phase,
        chunk_size=int(os.environ.get("MKCT_NQS_CHUNK_SIZE", "4096")),
        matrix_free_device=matrix_free_device,
        psi_batch_size=int(os.environ.get("MKCT_NQS_PSI_BATCH_SIZE", "50000")),
        seed=args.nqs_seed,
    )
    x_energy = np.linspace(0.0, float(args.xlim), int(args.n_points))
    omega_grid = x_energy / HARTREE_TO_EV
    broadening = float(os.environ.get("MKCT_NQS_BROADENING_EV", "0.1")) / HARTREE_TO_EV
    cutoff = os.environ.get("MKCT_NQS_CUTOFF")
    max_cutoff = os.environ.get("MKCT_NQS_MAX_CUTOFF")
    profile = os.environ.get("MKCT_NQS_PROFILE", "gaussian")
    clear_gpu_cache_interval = int(
        os.environ.get("MKCT_NQS_CLEAR_GPU_CACHE_INTERVAL", "1")
    )
    if cutoff:
        n_cutoff = int(cutoff)
        print(
            "Starting fixed-cutoff CF-MKCT recursion: "
            f"N_cutoff={n_cutoff}, profile={profile}, "
            f"clear_gpu_cache_interval={clear_gpu_cache_interval}.",
            flush=True,
        )
        mkct = CFMKCT(
            H=hamiltonian,
            dip_sp_XYZ=dipoles,
            N_cutoff=n_cutoff,
            psi0=psi0,
            E0=energy,
            backend=mkct_backend,
            clear_gpu_cache_interval=clear_gpu_cache_interval,
        )
        result = mkct.spectrum(omega_grid, broadening=broadening, profile=profile)
        raw = np.asarray(result["isotropic"], dtype=float)
        maximum = np.max(raw)
        if not np.isfinite(maximum) or maximum <= mkct.norm_tol:
            raise ValueError("matrix-free spectrum has no finite positive intensity.")
        intensity = raw / maximum
        history = [(n_cutoff, np.nan)]
    else:
        print(
            "Starting auto-cutoff CF-MKCT recursion: "
            f"profile={profile}, max_cutoff={max_cutoff or 'none'}, "
            f"clear_gpu_cache_interval={clear_gpu_cache_interval}.",
            flush=True,
        )
        n_cutoff, mkct, result, intensity, history = cfmkct_autocutoff(
            hamiltonian,
            dipoles,
            psi0,
            energy,
            omega_grid,
            broadening,
            profile=profile,
            tolerance=float(args.spectral_convergence),
            max_cutoff=None if not max_cutoff else int(max_cutoff),
            mkct_backend=mkct_backend,
            clear_gpu_cache_interval=clear_gpu_cache_interval,
        )
    print(
        "Finished CF-MKCT recursion: "
        f"cutoff={n_cutoff}, points={len(x_energy)}.",
        flush=True,
    )

    energy_path = result_dir / f"{data_name}_energy_matrix_free_MKCT_NQS.npy"
    intensity_path = result_dir / f"{data_name}_intensity_matrix_free_MKCT_NQS.npy"
    csv_path = result_dir / f"{data_name}_spectral_matrix_free_MKCT_NQS.csv"
    plot_path = result_dir / f"{data_name}_matrix_free_MKCT_NQS.png"
    np.save(energy_path, x_energy)
    np.save(intensity_path, intensity)
    _write_spectrum_csv(csv_path, x_energy, intensity)
    _plot_spectrum(plot_path, x_energy, intensity, data_name)
    print(
        "Saved matrix-free MKCT-NQS spectrum artifacts under "
        f"{result_dir}.",
        flush=True,
    )
    return {
        "n_cutoff": int(n_cutoff),
        "lanczos_center": float(mkct.lanczos_center),
        "lanczos_scale": float(mkct.lanczos_scale),
        "matrix_free_device": matrix_free_device,
        "mkct_actual_backend": getattr(mkct, "actual_backend", "scipy"),
        "clear_gpu_cache_interval": clear_gpu_cache_interval,
        "history": [
            {
                "N_cutoff": int(entry.get("N_cutoff")),
                "error": float(entry.get("error")),
                "elapsed_s": float(entry.get("elapsed_s", np.nan)),
            }
            if isinstance(entry, dict)
            else {
                "N_cutoff": int(entry[0]),
                "error": float(entry[1]),
                "elapsed_s": np.nan,
            }
            for entry in history
        ],
        "energy_path": str(energy_path),
        "intensity_path": str(intensity_path),
        "csv_path": str(csv_path),
        "plot_path": str(plot_path),
    }


def _write_manifest(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "index",
        "molecule",
        "data_name",
        "active_electrons",
        "active_orbitals",
        "nqs_profile",
        "hr_cutoff",
        "sampling",
        "n_cutoff",
        "status",
        "returncode",
        "seconds",
        "run_label",
        "log_file",
        "spectrum_csv",
        "plot_file",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_job(args, spec, profile, run_label, log_handle, env):
    from aurora_mkct import active_space_tag, basis_tag, generate_mol_data

    started = time.perf_counter()
    data_name = generate_mol_data(
        spec.name,
        basis=args.basis,
        use_cache=True,
        active_electrons=spec.active_electrons,
        active_orbitals=spec.active_orbitals,
        backend=args.backend,
        run_ccsd=False,
        run_ccsd_t=True,
        run_fci=False,
    )
    dataset_dir = Path("molecules") / data_name
    with (dataset_dir / f"{data_name}_active_space.json").open() as handle:
        metadata = json.load(handle)
    sector_dimension = int(metadata["sector_dimension"])
    resolved_active_electrons = int(metadata["active_electrons"])
    resolved_active_orbitals = len(metadata["active_orbitals"])
    run_tag = (
        f"{basis_tag(args.basis)}_"
        f"{active_space_tag(resolved_active_electrons, resolved_active_orbitals)}"
    )
    nqs_dir = Path("data") / data_name
    nqs_dir.mkdir(parents=True, exist_ok=True)
    result_dir = Path(args.result_root) / data_name / run_label
    result_dir.mkdir(parents=True, exist_ok=True)
    sampling = _sampling_for_profile(args, profile, sector_dimension)
    output_freq = int(os.environ.get("MKCT_NQS_OUTPUT_FREQ", "100"))
    checkpoint = _checkpoint_path(data_name, run_tag)
    needs_training = args.retrain_nqs or not checkpoint.is_file()
    print(
        "Large matrix-free MKCT-NQS job: "
        f"data_name={data_name}, sector_dimension={sector_dimension}, "
        f"sampling={sampling}, output_freq={output_freq}, "
        f"retrain_nqs={args.retrain_nqs}, checkpoint={checkpoint}",
        flush=True,
    )
    if needs_training:
        command = _train_command(args, str(dataset_dir), nqs_dir, sampling, output_freq)
        print("Training command:", " ".join(shlex.quote(part) for part in command))
        subprocess.run(
            command,
            cwd=production.ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=True,
        )
        print(
            "Finished NQS training subprocess; starting matrix-free spectrum stage.",
            flush=True,
        )
    else:
        print(f"Reusing existing NQS checkpoint: {checkpoint}")
    spectrum_info = _run_matrix_free_spectrum(data_name, args, result_dir)
    elapsed = time.perf_counter() - started
    return data_name, sampling, spectrum_info, elapsed


def main() -> int:
    _set_mkct_nqs_defaults()
    args = production.parse_args()
    args.include_h2_chain = False
    args.run_naqs_joint_elph = False
    args.retrain_elph_nqs = False

    os.chdir(production.ROOT)
    result_root = Path(args.result_root)
    log_root = Path(args.log_root)
    result_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(production.ROOT))
    env.setdefault("MPLCONFIGDIR", str(result_root / ".matplotlib"))
    env.setdefault("TMPDIR", str(result_root / ".tmp"))
    env.setdefault("TEMP", env["TMPDIR"])
    env.setdefault("TMP", env["TMPDIR"])
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    jobs = []
    for spec in PI_ACTIVE_MOLECULES:
        profiles = production.nqs_profiles_for(spec, args.nqs_profiles)
        for profile in profiles:
            jobs.append((spec, profile))

    suite_config = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "root": str(production.ROOT),
        "jobs": len(jobs),
        "molecules": [spec.__dict__ for spec in PI_ACTIVE_MOLECULES],
        "args": vars(args),
        "matrix_free": True,
        "note": (
            "Electronic MKCT-NQS only; trains/reuses electronic NQS and runs "
            "matrix-free CF-MKCT without full NQS ham_sp export."
        ),
        "mkct_nqs_cutoff": os.environ.get("MKCT_NQS_CUTOFF"),
        "mkct_nqs_max_cutoff": os.environ.get("MKCT_NQS_MAX_CUTOFF"),
        "mkct_nqs_matrix_free_device": os.environ.get("MKCT_NQS_MATRIX_FREE_DEVICE"),
        "mkct_nqs_clear_gpu_cache_interval": os.environ.get(
            "MKCT_NQS_CLEAR_GPU_CACHE_INTERVAL"
        ),
    }
    config_path = result_root / "large_systems_mkct_nqs_suite_config.json"
    config_path.write_text(json.dumps(suite_config, indent=2, sort_keys=True))

    rows = []
    failures = []
    manifest_path = result_root / "large_systems_mkct_nqs_suite_manifest.csv"
    for index, (spec, profile) in enumerate(jobs, start=1):
        run_label = (
            f"{args.run_label_prefix}_{production.safe_tag(spec.name)}_"
            f"{spec.active_electrons}e_{spec.active_orbitals}o_{profile}"
        )
        log_file = log_root / f"{index:03d}_{run_label}.log"
        print(
            f"[{index:03d}/{len(jobs):03d}] {spec.name} "
            f"{spec.active_electrons}e/{spec.active_orbitals}o "
            f"profile={profile} matrix_free=on log={log_file}",
            flush=True,
        )
        started = time.perf_counter()
        data_name = ""
        sampling = {}
        spectrum_info = {}
        returncode = 0
        with log_file.open("w") as handle:
            handle.write(f"Started: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
            handle.write(f"Working directory: {production.ROOT}\n")
            handle.write(f"Run label: {run_label}\n")
            handle.write("Workflow: generate_mol_data -> NQS train/reuse -> matrix-free MKCT-NQS\n\n")
            handle.flush()
            if args.dry_run:
                handle.write("Dry run: job not executed.\n")
            else:
                try:
                    with redirect_stdout(handle), redirect_stderr(handle):
                        data_name, sampling, spectrum_info, _ = _run_job(
                            args, spec, profile, run_label, handle, env
                        )
                except Exception:
                    import traceback

                    traceback.print_exc(file=handle)
                    returncode = 1
            handle.write(f"\nFinished: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
            handle.write(f"Return code: {returncode}\n")
        elapsed = time.perf_counter() - started
        status = "ok" if returncode == 0 else "failed"
        if returncode != 0:
            failures.append(run_label)
            print(f"  FAILED rc={returncode}; continuing with next job.", flush=True)
        else:
            print(f"  ok in {elapsed:.1f} s", flush=True)
        rows.append(
            {
                "index": index,
                "molecule": spec.name,
                "data_name": data_name,
                "active_electrons": spec.active_electrons,
                "active_orbitals": spec.active_orbitals,
                "nqs_profile": profile,
                "hr_cutoff": spec.hr_cutoff,
                "sampling": json.dumps(sampling, sort_keys=True),
                "n_cutoff": spectrum_info.get("n_cutoff", ""),
                "status": status,
                "returncode": returncode,
                "seconds": f"{elapsed:.6f}",
                "run_label": run_label,
                "log_file": str(log_file),
                "spectrum_csv": spectrum_info.get("csv_path", ""),
                "plot_file": spectrum_info.get("plot_path", ""),
            }
        )
        _write_manifest(manifest_path, rows)

    if failures:
        print("Large-system matrix-free MKCT-NQS suite completed with failures:")
        for failure in failures:
            print(f"  {failure}")
        print(f"Manifest: {manifest_path}")
        print(f"Logs: {log_root}")
        return 1
    print(
        "Large-system matrix-free MKCT-NQS suite completed successfully. "
        f"Manifest: {manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
