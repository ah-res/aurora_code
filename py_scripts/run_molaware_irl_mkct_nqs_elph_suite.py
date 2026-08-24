#!/usr/bin/env python
"""Run molecule-aware IRL MKCT-NQS-ELPH spectra without supervised warm start."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/ubuntu/miniconda3/envs/aurora/bin/python"

DEFAULT_DATA_NAMES = (
    #"H2_1_sto3g_2_2_pyscf",
    #"N2_sto3g_10_8_pyscf",
    #"H2O_sto3g_8_6_pyscf",
    #"H2S_sto3g_8_6_pyscf",
    #"NH3_sto3g_8_7_pyscf",
)

AROMATIC_DATA_NAMES = (
    "C6H6_sto3g_6_6_pyscf",
    "C10H8_sto3g_10_10_pyscf",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Launch MKCT-NQS-ELPH spectra with hybrid IRL, molecule-aware "
            "sampling, convergence 1e-6, and no supervised exact warm start."
        )
    )
    parser.add_argument("--python-bin", default=PYTHON)
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument(
        "--result-root",
        default="result/molaware_irl_mkct_nqs_elph_suite",
    )
    parser.add_argument(
        "--artifact-label",
        default="ma",
        help="Short prefix for generated VMC artifact labels.",
    )
    parser.add_argument("--train-epochs", type=int, default=3000)
    parser.add_argument("--cutoff-tolerance", type=float, default=1e-6)
    parser.add_argument(
        "--aromatic-cutoff-tolerance",
        type=float,
        default=1e-3,
        help="CF-MKCT convergence tolerance for C6H6/C10H8 aromatic runs.",
    )
    parser.add_argument(
        "--mkct-reorthogonalize",
        type=int,
        default=1,
        help="Lanczos steps per full CF-MKCT reorthogonalization.",
    )
    parser.add_argument(
        "--mkct-reorthogonalization-chunk-size",
        type=int,
        default=0,
        help="Maximum Krylov vectors per CF-MKCT reorthogonalization chunk; 0 disables chunking.",
    )
    parser.add_argument(
        "--mkct-reorthogonalization-memory-fraction",
        type=float,
        default=0.20,
        help="Maximum fraction of free GPU memory for one CF-MKCT projection chunk.",
    )
    parser.add_argument("--phonon-cutoffs", default="1")
    parser.add_argument(
        "--elph-coupling-model",
        choices=("diagonal", "full-one-body"),
        default="diagonal",
    )
    parser.add_argument("--hr-relative-cutoff", type=float, default=0.01)
    parser.add_argument("--aromatic-hr-relative-cutoff", type=float, default=0.1)
    parser.add_argument("--svd-full-phonon-levels", type=int, default=8)
    parser.add_argument("--svd-encoded-phonon-levels", type=int, default=4)
    parser.add_argument("--svd-backend", choices=("scipy", "cupy", "auto"), default="cupy")
    parser.add_argument("--hidden-size", default="16")
    parser.add_argument("--training-device", choices=("auto", "cuda", "cpu", "torch_cpu"), default="auto")
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--output-freq", type=int, default=50)
    parser.add_argument("--max-export-dim", type=int, default=1000000000)
    parser.add_argument("--irl-krylov-dim", type=int, default=6)
    parser.add_argument("--irl-krylov-every", type=int, default=10)
    parser.add_argument("--irl-overlap-eps", type=float, default=1e-7)
    parser.add_argument("--irl-distill-steps", type=int, default=30)
    parser.add_argument("--irl-distill-lr", type=float, default=5e-4)
    parser.add_argument("--irl-distill-grad-clip", type=float, default=10.0)
    parser.add_argument(
        "--export-frame-policy",
        choices=("final", "best_sampled_local_energy_last_1000"),
        default="final",
        help="Choose which optimized ELPH VMC frame is exported for spectra.",
    )
    parser.add_argument(
        "--reuse-existing",
        "--reuse-existing-models",
        "--no-force-retrain",
        action="store_true",
        dest="reuse_existing",
        help=(
            "Reuse matching SVD and ELPH-NQS artifacts when available; "
            "train/export only missing artifacts."
        ),
    )
    parser.add_argument("--keep-going", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def command_for(
    args: argparse.Namespace,
    data_names: tuple[str, ...],
    *,
    hr_relative_cutoff: float,
    cutoff_tolerance: float,
    result_suffix: str,
    artifact_suffix: str,
) -> list[str]:
    if not data_names:
        return []
    result_root = str(Path(args.result_root) / result_suffix)
    command = [
        args.python_bin,
        "-u",
        "py_scripts/benchmark_irl_mkct_nqs_elph_spectra.py",
        "--data-names",
        *data_names,
        "--path-root",
        args.path_root,
        "--result-root",
        result_root,
        "--artifact-label",
        f"{args.artifact_label}{artifact_suffix}",
        "--brief-artifact-names",
        "--methods",
        "irl",
        "--sampling-profiles",
        "molecule-aware",
        "--phonon-variants",
        "svd-qubit",
        "--svd-full-phonon-levels",
        str(args.svd_full_phonon_levels),
        "--svd-encoded-phonon-levels",
        str(args.svd_encoded_phonon_levels),
        "--svd-backend",
        args.svd_backend,
        "--train-epochs",
        str(args.train_epochs),
        "--cutoff-tolerance",
        str(cutoff_tolerance),
        "--mkct-reorthogonalize",
        str(args.mkct_reorthogonalize),
        "--mkct-reorthogonalization-chunk-size",
        str(args.mkct_reorthogonalization_chunk_size),
        "--mkct-reorthogonalization-memory-fraction",
        str(args.mkct_reorthogonalization_memory_fraction),
        "--phonon-cutoffs",
        args.phonon_cutoffs,
        "--elph-coupling-model",
        args.elph_coupling_model,
        "--hr-relative-cutoff",
        str(hr_relative_cutoff),
        "--hidden-size",
        args.hidden_size,
        "--training-device",
        args.training_device,
        "--xlim",
        str(args.xlim),
        "--n-points",
        str(args.n_points),
        "--output-freq",
        str(args.output_freq),
        "--max-export-dim",
        str(args.max_export_dim),
        "--irl-krylov-dim",
        str(args.irl_krylov_dim),
        "--irl-krylov-every",
        str(args.irl_krylov_every),
        "--irl-overlap-eps",
        str(args.irl_overlap_eps),
        "--irl-distill-steps",
        str(args.irl_distill_steps),
        "--irl-distill-lr",
        str(args.irl_distill_lr),
        "--irl-distill-grad-clip",
        str(args.irl_distill_grad_clip),
        "--export-frame-policy",
        args.export_frame_policy,
        "--no-compute-exact-diagnostics",
    ]
    if args.reuse_existing:
        command.append("--reuse-existing")
    if not args.keep_going:
        command.append("--no-keep-going")
    if args.no_plot:
        command.append("--no-plot")
    return command


def main() -> None:
    args = parse_args()
    commands = [
        #command_for(
        #    args,
        #    DEFAULT_DATA_NAMES,
        #    hr_relative_cutoff=args.hr_relative_cutoff,
        #    cutoff_tolerance=args.cutoff_tolerance,
        #    result_suffix="hr_0p01",
        #    artifact_suffix="001",
        #),
        command_for(
            args,
            AROMATIC_DATA_NAMES,
            hr_relative_cutoff=args.aromatic_hr_relative_cutoff,
            cutoff_tolerance=args.aromatic_cutoff_tolerance,
            result_suffix="hr_0p10_aromatic",
            artifact_suffix="010",
        ),
    ]
    print("Commands:")
    for command in commands:
        if not command:
            continue
        print(" ".join(command))
    if args.dry_run:
        return
    env = os.environ.copy()
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    for command in commands:
        if not command:
            continue
        subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
