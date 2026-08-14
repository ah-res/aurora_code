"""Run electronic MKCT-NQS only for the large pi-active molecule suite."""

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


def _append_option_default(command: list[str], option: str, value: str) -> list[str]:
    if option in command:
        return command
    return [*command, option, str(value)]


def _mkct_nqs_only_command(command: list[str]) -> list[str]:
    command = _drop_option_with_value(command, "--naqs-joint-elph-exact-init-epochs")
    for enabled_flag, disabled_flag in (
        ("--run-mkct", "--no-run-mkct"),
        ("--run-mkct-elph-qubit", "--no-run-mkct-elph-qubit"),
        ("--run-mkct-elph-qubit-encoded", "--no-run-mkct-elph-qubit-encoded"),
        ("--run-mkct-nqs-elph", "--no-run-mkct-nqs-elph"),
        ("--run-mkct-nqs-elph-encoded", "--no-run-mkct-nqs-elph-encoded"),
        ("--run-naqs-joint-elph", "--no-run-naqs-joint-elph"),
    ):
        command = _replace_flag(command, enabled_flag, disabled_flag)
    # Default to the tutorial/reference-code electronic NQS sampling. The
    # tutorial does not pass -n_samps* arguments, so main_total falls through to
    # the original defaults: 1e5 samples, 1e10 max samples, and 1e4..1e5 unique
    # states. Keep lr_lut at the small-molecule production value, 1e-3, and
    # print adaptive training progress every 100 epochs.
    command = _append_option_default(
        command,
        "--nqs-lr-lut",
        os.environ.get("MKCT_NQS_LR_LUT", "0.001"),
    )
    command = _append_option_default(
        command,
        "--nqs-output-freq",
        os.environ.get("MKCT_NQS_OUTPUT_FREQ", "100"),
    )
    command = _append_option_default(command, "--nqs-export-mode", "sampled")
    command = _append_option_default(
        command,
        "--nqs-artifact-variant",
        os.environ.get("MKCT_NQS_ARTIFACT_VARIANT", "sampled"),
    )
    command = _append_option_default(
        command,
        "--nqs-sampled-export-unq-max",
        os.environ.get("MKCT_NQS_EXPORT_UNQ_MAX", "100000"),
    )
    if os.environ.get("MKCT_NQS_EXPORT_N_SAMPS") is not None:
        command = _append_option_default(
            command,
            "--nqs-sampled-export-n-samps",
            os.environ["MKCT_NQS_EXPORT_N_SAMPS"],
        )
    # Capped sampling remains opt-in for debugging sampler memory errors.
    if os.environ.get("MKCT_NQS_CAPPED_SAMPLING", "0") == "1":
        for option, env_name, default in (
            ("--nqs-n-samps", "MKCT_NQS_N_SAMPS", "5000"),
            ("--nqs-n-samps-max", "MKCT_NQS_N_SAMPS_MAX", "50000"),
            ("--nqs-n-unq-samps-min", "MKCT_NQS_N_UNQ_SAMPS_MIN", "1000"),
            ("--nqs-n-unq-samps-max", "MKCT_NQS_N_UNQ_SAMPS_MAX", "5000"),
        ):
            command = _append_option_default(
                command,
                option,
                os.environ.get(env_name, default),
            )
    return command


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
            jobs.append((spec, profile, False, False))

    suite_config = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "root": str(production.ROOT),
        "jobs": len(jobs),
        "molecules": [spec.__dict__ for spec in PI_ACTIVE_MOLECULES],
        "args": vars(args),
        "note": "Electronic MKCT-NQS only; all exact/ELPH/NAQS stages disabled.",
    }
    config_path = result_root / "large_systems_mkct_nqs_suite_config.json"
    config_path.write_text(json.dumps(suite_config, indent=2, sort_keys=True))

    rows = []
    failures = []
    manifest_path = result_root / "large_systems_mkct_nqs_suite_manifest.csv"
    for index, (spec, profile, run_exact_elph, run_fci) in enumerate(jobs, start=1):
        command, run_label = production.build_command(
            args,
            spec,
            profile,
            run_exact_elph,
            run_fci,
        )
        command = _mkct_nqs_only_command(command)
        log_file = log_root / f"{index:03d}_{run_label}.log"
        started = time.perf_counter()
        print(
            f"[{index:03d}/{len(jobs):03d}] {spec.name} "
            f"{spec.active_electrons}e/{spec.active_orbitals}o "
            f"profile={profile} retrain_nqs={args.retrain_nqs} "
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
            if args.dry_run:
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
        print("Large-system MKCT-NQS suite completed with failures:")
        for failure in failures:
            print(f"  {failure}")
        print(f"Manifest: {manifest_path}")
        print(f"Logs: {log_root}")
        return 1
    print(f"Large-system MKCT-NQS suite completed successfully. Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
