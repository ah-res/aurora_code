"""Production orchestrator for the molecular MKCT/MKCT-NQS/ELPH suite.

This script intentionally wraps ``py_scripts/main_total.py`` instead of
reimplementing the scientific workflow.  Each molecule/profile is run in an
isolated subprocess with its own run label and log file so one failed molecule
does not terminate or corrupt the full suite summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON = "/home/ah494165/miniforge3/envs/KPNQS/bin/python"


@dataclass(frozen=True)
class MoleculeSpec:
    name: str
    active_electrons: int
    active_orbitals: int
    hr_cutoff: float
    h2_chain: bool = False
    run_fci: bool = False


REQUESTED_MOLECULES = (
    # MoleculeSpec("H2O", 8, 6, 0.01, run_fci=True),
    # MoleculeSpec("H2S", 8, 6, 0.01, run_fci=True),
    # MoleculeSpec("C2", 8, 8, 0.01, run_fci=True),
    # MoleculeSpec("N2", 10, 8, 0.01, run_fci=True),
    # MoleculeSpec("O2", 12, 8, 0.01, run_fci=True),
    # C6H6 is intentionally not the frozen-core 30e/30o setting.
    # MoleculeSpec("C6H6", 6, 6, 0.10),
    # MoleculeSpec("NH3", 8, 7, 0.10, run_fci=True),
    # MoleculeSpec("C2H4O", 18, 16, 0.20),
)

H2_CHAIN = tuple(
    MoleculeSpec(
        f"H2_{index}",
        2 * index,
        2 * index,
        0.01,
        h2_chain=True,
        run_fci=True,
    )
    for index in range(1, 4)
)


def safe_tag(value: str) -> str:
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._-")
    return tag or "run"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the final production MKCT/MKCT-NQS/MKCT-ELPH/ELPH-NQS suite "
            "for H2_n plus H2O/H2S/C2/N2/O2/C6H6 and remaining molecules."
        )
    )
    parser.add_argument("--python-bin", default=os.environ.get("PYTHON_BIN", DEFAULT_PYTHON))
    parser.add_argument("--basis", default=os.environ.get("BASIS", "sto-3g"))
    parser.add_argument("--backend", choices=("pyscf", "psi4"), default=os.environ.get("BACKEND", "pyscf"))
    parser.add_argument("--result-root", default=os.environ.get("RESULT_ROOT", "result/final_production_suite"))
    parser.add_argument("--log-root", default=os.environ.get("LOG_ROOT", "result/logs/final_production_suite"))
    parser.add_argument("--run-label-prefix", default=os.environ.get("RUN_LABEL_PREFIX", "final_prod"))
    parser.add_argument(
        "--include-h2-chain",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("INCLUDE_H2_CHAIN", "1") != "0",
        help="Include H2_1..H2_4. H2_n uses molecule-aware MKCT-NQS only.",
    )
    parser.add_argument(
        "--nqs-profiles",
        default=os.environ.get("NQS_PROFILES", "old,adaptive"),
        help=(
            "Comma-separated profiles for non-H2 molecules. Valid values are "
            "old and adaptive. H2_n always uses adaptive only."
        ),
    )
    parser.add_argument("--xlim", type=float, default=float(os.environ.get("XLIM", "50")))
    parser.add_argument("--n-points", type=int, default=int(os.environ.get("N_POINTS", "1000")))
    parser.add_argument(
        "--spectral-convergence",
        type=float,
        default=float(os.environ.get("SPECTRAL_CONVERGENCE", "0.001")),
    )
    parser.add_argument(
        "--nqs-device",
        default=os.environ.get("NQS_DEVICE", "cuda"),
        help="Torch device for electronic NQS; main_total falls back if CUDA is unavailable.",
    )
    parser.add_argument(
        "--nqs-moments-device",
        default=os.environ.get("NQS_MOMENTS_DEVICE", "cupy"),
        help=(
            "Backend for electronic NQS KPM moment export. Default cupy uses "
            "CuPy sparse CUDA when available."
        ),
    )
    parser.add_argument(
        "--elph-vmc-training-device",
        default=os.environ.get("ELPH_VMC_TRAINING_DEVICE", "cuda"),
        help="Torch device for ELPH VMC; main_total falls back if CUDA is unavailable.",
    )
    parser.add_argument("--nqs-train-epochs", type=int, default=int(os.environ.get("NQS_TRAIN_EPOCHS", "3000")))
    parser.add_argument("--nqs-seed", type=int, default=int(os.environ.get("NQS_SEED", "111")))
    parser.add_argument("--nqs-lr", type=float, default=float(os.environ.get("NQS_LR", "0.001")))
    parser.add_argument("--nqs-lr-lut", type=float, default=float(os.environ.get("NQS_LR_LUT", "0.001")))
    parser.add_argument("--nqs-save-freq", type=int, default=int(os.environ.get("NQS_SAVE_FREQ", "-1")))
    parser.add_argument("--n-layer", type=int, default=int(os.environ.get("N_LAYER", "1")))
    parser.add_argument("--n-hid", type=int, default=int(os.environ.get("N_HID", "64")))
    parser.add_argument("--n-layer-phase", type=int, default=int(os.environ.get("N_LAYER_PHASE", "1")))
    parser.add_argument("--n-hid-phase", type=int, default=int(os.environ.get("N_HID_PHASE", "128")))
    parser.add_argument("--phonon-cutoffs", default=os.environ.get("PHONON_CUTOFFS", "7"))
    parser.add_argument(
        "--mkct-backend",
        choices=("scipy", "cupy", "auto"),
        default=os.environ.get("MKCT_BACKEND", "cupy"),
        help="Prefer CUDA/CuPy for exact MKCT sparse solves and Lanczos matvecs.",
    )
    parser.add_argument(
        "--elph-coupling-model",
        choices=("diagonal", "full-one-body"),
        default=os.environ.get("ELPH_COUPLING_MODEL", "diagonal"),
    )
    parser.add_argument("--elph-qubit-mkct-cutoff", type=int, default=int(os.environ.get("ELPH_QUBIT_MKCT_CUTOFF", "70")))
    parser.add_argument(
        "--elph-qubit-ground-backend",
        choices=("scipy", "cupy", "auto"),
        default=os.environ.get("ELPH_QUBIT_GROUND_BACKEND", "cupy"),
        help="Prefer CUDA/CuPy for exact ELPH ground-state solves.",
    )
    parser.add_argument("--elph-qubit-pauli-materializer", choices=("direct", "optimizer"), default=os.environ.get("ELPH_QUBIT_PAULI_MATERIALIZER", "direct"))
    parser.add_argument("--elph-qubit-pauli-chunk-size", default=os.environ.get("ELPH_QUBIT_PAULI_CHUNK_SIZE", "auto"))
    parser.add_argument("--elph-qubit-pauli-memory-fraction", type=float, default=float(os.environ.get("ELPH_QUBIT_PAULI_MEMORY_FRACTION", "0.10")))
    parser.add_argument("--elph-qubit-pauli-memory-limit-gb", type=float, default=float(os.environ.get("ELPH_QUBIT_PAULI_MEMORY_LIMIT_GB", "8.0")))
    parser.add_argument("--encoded-full-phonon-levels", type=int, default=int(os.environ.get("ENCODED_FULL_PHONON_LEVELS", "8")))
    parser.add_argument("--encoded-phonon-levels", type=int, default=int(os.environ.get("ENCODED_PHONON_LEVELS", "4")))
    parser.add_argument("--elph-encoder-strategy", choices=("variational", "svd", "identity"), default=os.environ.get("ELPH_ENCODER_STRATEGY", "svd"))
    parser.add_argument(
        "--elph-encoder-backend",
        choices=("scipy", "cupy", "auto"),
        default=os.environ.get("ELPH_ENCODER_BACKEND", "cupy"),
        help="Prefer CUDA/CuPy for molecular phonon encoder optimization.",
    )
    parser.add_argument("--elph-encoder-macroiterations", type=int, default=int(os.environ.get("ELPH_ENCODER_MACROITERATIONS", "50")))
    parser.add_argument("--elph-nqs-backend", choices=("vmc", "enumerated"), default=os.environ.get("ELPH_NQS_BACKEND", "vmc"))
    parser.add_argument("--elph-nqs-hidden-size", type=int, default=int(os.environ.get("ELPH_NQS_HIDDEN_SIZE", "16")))
    parser.add_argument("--elph-nqs-train-epochs", type=int, default=int(os.environ.get("ELPH_NQS_TRAIN_EPOCHS", "3000")))
    parser.add_argument("--elph-vmc-train-epochs", type=int, default=int(os.environ.get("ELPH_VMC_TRAIN_EPOCHS", "3000")))
    parser.add_argument(
        "--elph-vmc-exact-init-epochs",
        type=int,
        default=int(os.environ.get("ELPH_VMC_EXACT_INIT_EPOCHS", "0")),
        help="Supervised ELPH NQS initialization epochs, used with and without encoding.",
    )
    parser.add_argument("--elph-nqs-lr", type=float, default=float(os.environ.get("ELPH_NQS_LR", "0.001")))
    parser.add_argument("--elph-nqs-seed", type=int, default=int(os.environ.get("ELPH_NQS_SEED", "0")))
    parser.add_argument("--elph-vmc-optimizer", choices=("adam", "amsgrad", "sampled-sr", "hybrid-irl"), default=os.environ.get("ELPH_VMC_OPTIMIZER", "adam"))
    parser.add_argument("--elph-vmc-output-freq", type=int, default=int(os.environ.get("ELPH_VMC_OUTPUT_FREQ", "50")))
    parser.add_argument("--elph-vmc-irl-krylov-dim", type=int, default=int(os.environ.get("ELPH_VMC_IRL_KRYLOV_DIM", "6")))
    parser.add_argument("--elph-vmc-irl-krylov-every", type=int, default=int(os.environ.get("ELPH_VMC_IRL_KRYLOV_EVERY", "10")))
    parser.add_argument("--elph-vmc-irl-overlap-eps", type=float, default=float(os.environ.get("ELPH_VMC_IRL_OVERLAP_EPS", "1e-7")))
    parser.add_argument("--elph-vmc-irl-distill-steps", type=int, default=int(os.environ.get("ELPH_VMC_IRL_DISTILL_STEPS", "30")))
    parser.add_argument("--elph-vmc-irl-distill-lr", type=float, default=float(os.environ.get("ELPH_VMC_IRL_DISTILL_LR", "5e-4")))
    parser.add_argument("--elph-vmc-irl-distill-grad-clip", type=float, default=float(os.environ.get("ELPH_VMC_IRL_DISTILL_GRAD_CLIP", "10.0")))
    parser.add_argument(
        "--elph-vmc-max-export-dim",
        type=int,
        default=int(os.environ.get("ELPH_VMC_MAX_EXPORT_DIM", "1000000000")),
        help="Large export cap so production jobs do not terminate on export-size checks.",
    )
    parser.add_argument(
        "--elph-nqs-max-enumerated-dim",
        type=int,
        default=int(os.environ.get("ELPH_NQS_MAX_ENUMERATED_DIM", "1000000000")),
    )
    parser.add_argument("--elph-vmc-phonon-parameterization", choices=("qubit", "modewise"), default=os.environ.get("ELPH_VMC_PHONON_PARAMETERIZATION", "modewise"))
    parser.add_argument("--run-naqs-joint-elph", action=argparse.BooleanOptionalAction, default=os.environ.get("RUN_NAQS_JOINT_ELPH", "0") == "1")
    parser.add_argument("--retrain-nqs", action=argparse.BooleanOptionalAction, default=os.environ.get("RETRAIN_NQS", "1") != "0")
    parser.add_argument("--retrain-elph-nqs", action=argparse.BooleanOptionalAction, default=os.environ.get("RETRAIN_ELPH_NQS", "1") != "0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--extra-main-total-arg",
        action="append",
        default=[],
        help="Additional raw argument forwarded to py_scripts/main_total.py; repeat for multiple args.",
    )
    return parser.parse_args()


def nqs_profiles_for(spec: MoleculeSpec, requested: str) -> tuple[str, ...]:
    if spec.h2_chain:
        return ("adaptive",)
    profiles = tuple(
        item.strip().lower() for item in requested.split(",") if item.strip()
    )
    invalid = sorted(set(profiles) - {"old", "adaptive"})
    if invalid:
        raise ValueError(f"Invalid NQS profiles: {invalid}")
    return profiles or ("old", "adaptive")


def boolean_flag(name: str, enabled: bool) -> str:
    return f"--{'' if enabled else 'no-'}{name}"


def build_command(
    args: argparse.Namespace,
    spec: MoleculeSpec,
    profile: str,
    run_exact_elph: bool,
    run_fci: bool,
) -> tuple[list[str], str]:
    run_label = (
        f"{args.run_label_prefix}_{safe_tag(spec.name)}_"
        f"{spec.active_electrons}e_{spec.active_orbitals}o_{profile}"
    )
    molecule_aware = profile == "adaptive"

    command = [
        args.python_bin,
        "-u",
        "py_scripts/main_total.py",
        "--mol-name",
        spec.name,
        "--basis",
        args.basis,
        "--active-electrons",
        str(spec.active_electrons),
        "--active-orbitals",
        str(spec.active_orbitals),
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
        boolean_flag("run-mkct", run_exact_elph),
        boolean_flag("run-mkct-nqs", True),
        boolean_flag("run-mkct-elph-qubit", run_exact_elph),
        boolean_flag("run-mkct-elph-qubit-encoded", run_exact_elph),
        boolean_flag("run-mkct-nqs-elph", True),
        boolean_flag("run-mkct-nqs-elph-encoded", True),
        boolean_flag("run-naqs-joint-elph", args.run_naqs_joint_elph),
        boolean_flag("molecule-aware-nqs", molecule_aware),
        boolean_flag("retrain-nqs", args.retrain_nqs),
        boolean_flag("retrain-elph-nqs", args.retrain_elph_nqs),
        "--nqs-device",
        args.nqs_device,
        "--nqs-moments-device",
        args.nqs_moments_device,
        "--elph-vmc-training-device",
        args.elph_vmc_training_device,
        "--nqs-train-epochs",
        str(args.nqs_train_epochs),
        "--nqs-seed",
        str(args.nqs_seed),
        "--nqs-lr",
        str(args.nqs_lr),
        "--nqs-lr-lut",
        str(args.nqs_lr_lut),
        "--nqs-save-freq",
        str(args.nqs_save_freq),
        "--n-layer",
        str(args.n_layer),
        "--n-hid",
        str(args.n_hid),
        "--n-layer-phase",
        str(args.n_layer_phase),
        "--n-hid-phase",
        str(args.n_hid_phase),
        "--phonon-cutoffs",
        args.phonon_cutoffs,
        "--mkct-backend",
        args.mkct_backend,
        "--elph-mode-hr-cutoff",
        str(spec.hr_cutoff),
        "--elph-coupling-model",
        args.elph_coupling_model,
        "--elph-qubit-mkct-cutoff",
        str(args.elph_qubit_mkct_cutoff),
        "--elph-qubit-ground-backend",
        args.elph_qubit_ground_backend,
        "--elph-qubit-pauli-materializer",
        args.elph_qubit_pauli_materializer,
        "--elph-qubit-pauli-chunk-size",
        args.elph_qubit_pauli_chunk_size,
        "--elph-qubit-pauli-memory-fraction",
        str(args.elph_qubit_pauli_memory_fraction),
        "--elph-qubit-pauli-memory-limit-gb",
        str(args.elph_qubit_pauli_memory_limit_gb),
        "--encoded-full-phonon-levels",
        str(args.encoded_full_phonon_levels),
        "--encoded-phonon-levels",
        str(args.encoded_phonon_levels),
        "--elph-encoder-strategy",
        args.elph_encoder_strategy,
        "--elph-encoder-backend",
        args.elph_encoder_backend,
        "--elph-encoder-macroiterations",
        str(args.elph_encoder_macroiterations),
        "--elph-nqs-backend",
        args.elph_nqs_backend,
        "--elph-nqs-qubit-phonons",
        "--elph-nqs-hidden-size",
        str(args.elph_nqs_hidden_size),
        "--elph-nqs-train-epochs",
        str(args.elph_nqs_train_epochs),
        "--elph-vmc-train-epochs",
        str(args.elph_vmc_train_epochs),
        "--elph-vmc-exact-init-epochs",
        str(args.elph_vmc_exact_init_epochs),
        "--naqs-joint-elph-exact-init-epochs",
        str(args.elph_vmc_exact_init_epochs),
        "--elph-nqs-lr",
        str(args.elph_nqs_lr),
        "--elph-nqs-seed",
        str(args.elph_nqs_seed),
        "--elph-vmc-optimizer",
        args.elph_vmc_optimizer,
        "--elph-vmc-irl-krylov-dim",
        str(args.elph_vmc_irl_krylov_dim),
        "--elph-vmc-irl-krylov-every",
        str(args.elph_vmc_irl_krylov_every),
        "--elph-vmc-irl-overlap-eps",
        str(args.elph_vmc_irl_overlap_eps),
        "--elph-vmc-irl-distill-steps",
        str(args.elph_vmc_irl_distill_steps),
        "--elph-vmc-irl-distill-lr",
        str(args.elph_vmc_irl_distill_lr),
        "--elph-vmc-irl-distill-grad-clip",
        str(args.elph_vmc_irl_distill_grad_clip),
        "--elph-vmc-output-freq",
        str(args.elph_vmc_output_freq),
        "--elph-vmc-max-export-dim",
        str(args.elph_vmc_max_export_dim),
        "--elph-nqs-max-enumerated-dim",
        str(args.elph_nqs_max_enumerated_dim),
        "--elph-vmc-phonon-parameterization",
        args.elph_vmc_phonon_parameterization,
    ]
    if run_fci:
        command.append("--run-fci")
    command.extend(args.extra_main_total_arg)
    return command, run_label


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "index",
        "molecule",
        "active_electrons",
        "active_orbitals",
        "nqs_profile",
        "hr_cutoff",
        "run_fci",
        "run_exact_elph",
        "status",
        "returncode",
        "seconds",
        "run_label",
        "log_file",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    os.chdir(ROOT)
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

    molecules = list(REQUESTED_MOLECULES)
    if args.include_h2_chain:
        molecules = list(H2_CHAIN) + molecules

    jobs = []
    for spec in molecules:
        profiles = nqs_profiles_for(spec, args.nqs_profiles)
        for profile_index, profile in enumerate(profiles):
            first_profile = profile_index == 0
            jobs.append((spec, profile, first_profile, spec.run_fci and first_profile))

    suite_config = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "root": str(ROOT),
        "jobs": len(jobs),
        "molecules": [spec.__dict__ for spec in molecules],
        "args": vars(args),
    }
    (result_root / "final_production_suite_config.json").write_text(
        json.dumps(suite_config, indent=2, sort_keys=True)
    )

    rows = []
    failures = []
    for index, (spec, profile, run_exact_elph, run_fci) in enumerate(jobs, start=1):
        command, run_label = build_command(
            args,
            spec,
            profile,
            run_exact_elph,
            run_fci,
        )
        log_file = log_root / f"{index:03d}_{run_label}.log"
        started = time.perf_counter()
        print(
            f"[{index:03d}/{len(jobs):03d}] {spec.name} "
            f"{spec.active_electrons}e/{spec.active_orbitals}o "
            f"profile={profile} hr={spec.hr_cutoff} fci={run_fci} "
            f"log={log_file}",
            flush=True,
        )
        quoted_command = " ".join(shlex.quote(part) for part in command)
        with log_file.open("w") as handle:
            handle.write(f"Started: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
            handle.write(f"Working directory: {ROOT}\n")
            handle.write(f"Run label: {run_label}\n")
            handle.write(f"Command: {quoted_command}\n\n")
            handle.flush()
            if args.dry_run:
                returncode = 0
                handle.write("Dry run: command not executed.\n")
            else:
                completed = subprocess.run(
                    command,
                    cwd=ROOT,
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
        write_manifest(result_root / "final_production_suite_manifest.csv", rows)

    if failures:
        print("Suite completed with failures:")
        for failure in failures:
            print(f"  {failure}")
        print(f"Manifest: {result_root / 'final_production_suite_manifest.csv'}")
        print(f"Logs: {log_root}")
        return 1
    print(f"Suite completed successfully. Manifest: {result_root / 'final_production_suite_manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
