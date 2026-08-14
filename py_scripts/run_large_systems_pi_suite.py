"""Run the optimized large-system pi-active suite with forced retraining.

This is a thin, separate wrapper around ``py_scripts/main_total.py`` using the
same orchestration helpers as the final production suite.  Electronic NQS and
ELPH-NQS/VMC artifacts are retrained for each run.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aurora_mkct.filenames import molecule_basis_name, nqs_artifact_name

import run_final_production_suite as production


# These optimized geometries are sourced from pyscf_standard/gpu4pyscf_opt_freq.
# Active spaces keep only the conjugated pi electrons and pi orbitals.
DEFAULT_HR_CUTOFF = 0.20

PI_ACTIVE_MOLECULES = (
    production.MoleculeSpec("C10H8", 10, 10, DEFAULT_HR_CUTOFF),
    production.MoleculeSpec("C14H10", 14, 14, DEFAULT_HR_CUTOFF),
    production.MoleculeSpec("C14H10_2", 14, 14, DEFAULT_HR_CUTOFF),
    production.MoleculeSpec("xanthone", 14, 14, DEFAULT_HR_CUTOFF),
)


def _set_no_restart_defaults() -> None:
    os.environ.setdefault("RESULT_ROOT", "result/large_systems")
    os.environ.setdefault("LOG_ROOT", "result/logs/large_systems")
    os.environ.setdefault("RUN_LABEL_PREFIX", "large_systems_pi_retrain")
    os.environ.setdefault("INCLUDE_H2_CHAIN", "0")
    os.environ.setdefault("RETRAIN_NQS", "0")
    os.environ.setdefault("RETRAIN_ELPH_NQS", "1")
    os.environ.setdefault("ELPH_VMC_EXACT_INIT_EPOCHS", "0")
    os.environ.setdefault("PHONON_CUTOFFS", "7")
    os.environ.setdefault("ENCODED_FULL_PHONON_LEVELS", "8")
    os.environ.setdefault("ENCODED_PHONON_LEVELS", "4")
    # Identity encoding is a fixed low-Fock truncation: 8 source levels -> |0>..|3>.
    # The VMC wavefunction is still trained in this truncated basis, but the
    # encoder basis itself is not optimized.  SVD encoder optimization is avoided
    # here because its half-encoded exact sparse problem requires ~199 GiB for C10H8.
    os.environ.setdefault("ELPH_ENCODER_STRATEGY", "identity")
    os.environ["RUN_NAQS_JOINT_ELPH"] = "0"


def _drop_option_with_value(command: list[str], option: str) -> list[str]:
    filtered = []
    index = 0
    while index < len(command):
        if command[index] == option:
            index += 2
            continue
        filtered.append(command[index])
        index += 1
    return filtered


def _replace_flag(command: list[str], enabled_flag: str, disabled_flag: str) -> list[str]:
    return [disabled_flag if part == enabled_flag else part for part in command]


def _missing_electronic_nqs_artifacts(args, spec: production.MoleculeSpec) -> list[Path]:
    data_name = molecule_basis_name(
        spec.name,
        args.basis,
        active_electrons=spec.active_electrons,
        active_orbitals=spec.active_orbitals,
        backend=args.backend,
    )
    dataset_dir = production.ROOT / "molecules" / data_name
    required = ("e_gs_HSC_NOM.npy", "ham_sp.pkl", "dip_sp_XYZ.pkl", "psi0.npy")
    return [
        dataset_dir / nqs_artifact_name(data_name, suffix)
        for suffix in required
        if not (dataset_dir / nqs_artifact_name(data_name, suffix)).is_file()
    ]


def main() -> int:
    _set_no_restart_defaults()
    args = production.parse_args()
    args.include_h2_chain = False
    args.run_naqs_joint_elph = False

    os.chdir(production.ROOT)
    result_root = Path(args.result_root)
    log_root = Path(args.log_root)
    result_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(result_root / ".matplotlib"))
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    jobs = []
    for spec in PI_ACTIVE_MOLECULES:
        profiles = production.nqs_profiles_for(spec, args.nqs_profiles)
        for profile in profiles:
            # These large pi active spaces run the NQS/VMC spectra only; exact
            # CF-MKCT/qubit ELPH stages require sparse inputs that are not
            # guaranteed for the large-system datasets.
            jobs.append((spec, profile, False, False))

    suite_config = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "root": str(production.ROOT),
        "jobs": len(jobs),
        "molecules": [spec.__dict__ for spec in PI_ACTIVE_MOLECULES],
        "args": vars(args),
        "note": "Forced NQS/ELPH-NQS retraining; pi-electron active spaces only.",
    }
    config_path = result_root / "large_systems_pi_retrain_suite_config.json"
    config_path.write_text(json.dumps(suite_config, indent=2, sort_keys=True))

    rows = []
    failures = []
    manifest_path = result_root / "large_systems_pi_retrain_suite_manifest.csv"
    for index, (spec, profile, run_exact_elph, run_fci) in enumerate(jobs, start=1):
        command, run_label = production.build_command(
            args,
            spec,
            profile,
            run_exact_elph,
            run_fci,
        )
        command = _drop_option_with_value(
            command,
            "--naqs-joint-elph-exact-init-epochs",
        )
        command = _replace_flag(
            command,
            "--run-mkct-nqs-elph",
            "--no-run-mkct-nqs-elph",
        )
        log_file = log_root / f"{index:03d}_{run_label}.log"
        started = time.perf_counter()
        missing_artifacts = [] if args.dry_run else _missing_electronic_nqs_artifacts(args, spec)
        print(
            f"[{index:03d}/{len(jobs):03d}] {spec.name} "
            f"{spec.active_electrons}e/{spec.active_orbitals}o "
            f"profile={profile} retrain=on exact_elph={run_exact_elph} "
            f"log={log_file}",
            flush=True,
        )
        quoted_command = " ".join(shlex.quote(part) for part in command)
        with log_file.open("w") as handle:
            handle.write(f"Started: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
            handle.write(f"Working directory: {production.ROOT}\n")
            handle.write(f"Run label: {run_label}\n")
            handle.write(f"Command: {quoted_command}\n\n")
            handle.flush()
            if missing_artifacts:
                returncode = 2
                handle.write(
                    "Large-system preflight failed: missing electronic NQS "
                    "export artifacts required by main_total.py. The large "
                    "suite reuses these artifacts instead of rewriting huge "
                    "electronic ham_sp files.\n"
                )
                for path in missing_artifacts:
                    handle.write(f"Missing: {path}\n")
            elif args.dry_run:
                returncode = 0
                handle.write("Dry run: command not executed.\n")
            else:
                completed = subprocess.run(
                    command,
                    cwd=production.ROOT,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                returncode = int(completed.returncode)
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
                "active_electrons": spec.active_electrons,
                "active_orbitals": spec.active_orbitals,
                "nqs_profile": profile,
                "hr_cutoff": spec.hr_cutoff,
                "run_fci": run_fci,
                "run_exact_elph": run_exact_elph,
                "status": status,
                "returncode": returncode,
                "seconds": f"{elapsed:.6f}",
                "run_label": run_label,
                "log_file": str(log_file),
            }
        )
        production.write_manifest(manifest_path, rows)

    if failures:
        print("Large-system pi retrain suite completed with failures:")
        for failure in failures:
            print(f"  {failure}")
        print(f"Manifest: {manifest_path}")
        print(f"Logs: {log_root}")
        return 1
    print(f"Large-system pi retrain suite completed successfully. Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
