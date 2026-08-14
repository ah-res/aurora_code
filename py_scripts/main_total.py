"""Run the publication comparison workflow in a fixed MKCT order.

Sequence:
1. Optional FCI reference.
2. MKCT with the exact sparse ground state.
3. MKCT-NQS using the trained/exported electronic NQS.
4. MKCT-NQS-ELPH warm-started from that electronic NQS.
5. MKCT-NQS-ELPH with phonon encoding, also warm-started from that NQS.
"""

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def resolve_torch_training_device(requested):
    requested = "auto" if requested is None else str(requested)
    if requested == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if requested == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        print("WARNING: CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    return requested


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run FCI(optional), MKCT, MKCT-NQS, and two MKCT-NQS-ELPH spectra."
    )
    parser.add_argument("--mol-name", default="NH3")
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--active-electrons", type=int, default=8)
    parser.add_argument("--active-orbitals", type=int, default=7)
    parser.add_argument("--backend", choices=("pyscf", "psi4"), default="pyscf")
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-fci", action="store_true")
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--spectral-convergence", type=float, default=1e-3)
    parser.add_argument("--result-root", default="result")
    parser.add_argument("--run-label", default="main_total")
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-mkct", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--run-mkct-nqs",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--run-mkct-elph-qubit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run exact coupled ELPH MKCT in the qubit representation without NQS.",
    )
    parser.add_argument(
        "--run-mkct-elph-qubit-encoded",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run exact SVD-encoded coupled ELPH MKCT in the qubit representation without NQS.",
    )
    parser.add_argument(
        "--run-mkct-nqs-elph",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--run-naqs-joint-elph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run experimental MKCT-NQS-ELPH with the NAQS joint-correction "
            "ELPH VMC frame. Enabled by default for merge-readiness tests."
        ),
    )
    parser.add_argument(
        "--run-mkct-nqs-elph-encoded",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--retrain-nqs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Retrain the electronic NQS before MKCT-NQS; use --no-retrain-nqs to reuse caches.",
    )
    parser.add_argument(
        "--nqs-device",
        choices=("auto", "cpu", "torch_cpu", "cuda"),
        default="auto",
        help="Torch device for electronic NQS training; auto uses CUDA when available.",
    )
    parser.add_argument(
        "--nqs-moments-device",
        choices=("auto", "cpu", "cupy", "torch_cpu", "cuda"),
        default="cupy",
        help=(
            "Backend for electronic NQS KPM moment/artifact export. "
            "Default cupy uses CUDA sparse matvecs when CuPy is available, "
            "then falls back inside the moments backend if needed."
        ),
    )
    parser.add_argument("--nqs-train-epochs", type=int, default=3000)
    parser.add_argument("--nqs-seed", type=int, default=111)
    parser.add_argument("--nqs-lr", type=float, default=0.001)
    parser.add_argument(
        "--molecule-aware-nqs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Derive direct electronic NQS sampling/output defaults from active-sector size.",
    )
    parser.add_argument("--nqs-lr-lut", type=float, default=None)
    parser.add_argument("--nqs-output-freq", type=int, default=None)
    parser.add_argument("--nqs-save-freq", type=int, default=-1)
    parser.add_argument("--n-layer", type=int, default=1)
    parser.add_argument("--n-hid", type=int, default=64)
    parser.add_argument("--n-layer-phase", type=int, default=1)
    parser.add_argument("--n-hid-phase", type=int, default=128)
    parser.add_argument("--nqs-n-samps", type=int, default=None)
    parser.add_argument("--nqs-n-samps-max", type=int, default=None)
    parser.add_argument("--nqs-n-unq-samps-min", type=int, default=None)
    parser.add_argument("--nqs-n-unq-samps-max", type=int, default=None)
    parser.add_argument(
        "--nqs-export-mode",
        choices=("full", "sampled"),
        default="full",
        help=(
            "Electronic NQS artifact export mode. 'full' exports the complete "
            "active sector; 'sampled' exports a projected sampled subspace."
        ),
    )
    parser.add_argument(
        "--nqs-artifact-variant",
        default=None,
        help=(
            "Optional label for electronic NQS MKCT artifacts. Defaults to "
            "'sampled' when --nqs-export-mode sampled is used."
        ),
    )
    parser.add_argument(
        "--nqs-sampled-export-n-samps",
        type=int,
        default=None,
        help="Number of NAQS samples used to build sampled MKCT-NQS artifacts.",
    )
    parser.add_argument(
        "--nqs-sampled-export-unq-max",
        type=int,
        default=100000,
        help="Maximum unique states retained in sampled MKCT-NQS artifacts.",
    )

    parser.add_argument(
        "--phonon-cutoffs",
        default="7",
        help=(
            "Per-mode maximum phonon occupations after Huang-Rhys filtering. "
            "Default 3 gives four local levels, compatible with VMC qubit labels."
        ),
    )
    parser.add_argument(
        "--mkct-backend",
        choices=("scipy", "cupy", "auto"),
        default="cupy",
        help=(
            "Backend for exact MKCT sparse ground-state solves and Lanczos "
            "matvecs. Default cupy keeps the MKCT hot loop on CUDA when available."
        ),
    )
    parser.add_argument("--electron-phonon-couplings", default=None)
    parser.add_argument(
        "--elph-coupling-model",
        choices=("diagonal", "full-one-body"),
        default="diagonal",
        help="Use density-only g_i n_i coupling or full g_pq c†_p c_q coupling.",
    )
    parser.add_argument("--elph-mode-hr-cutoff", type=float, default=0.01)
    parser.add_argument("--elph-eigsh-tol", type=float, default=1e-10)
    parser.add_argument("--elph-eigsh-maxiter", type=int, default=1000)
    parser.add_argument("--elph-qubit-mkct-cutoff", type=int, default=70)
    parser.add_argument(
        "--elph-qubit-pauli-materializer",
        choices=("direct", "optimizer"),
        default="direct",
        help=(
            "Sparse Pauli materializer for exact qubit ELPH MKCT. 'direct' "
            "uses RAM-aware chunking; 'optimizer' keeps the legacy path."
        ),
    )
    parser.add_argument(
        "--elph-qubit-pauli-chunk-size",
        default="auto",
        help="Chunk size for direct exact-qubit Pauli materialization, or 'auto'.",
    )
    parser.add_argument(
        "--elph-qubit-pauli-memory-fraction",
        type=float,
        default=0.10,
        help="Fraction of available host RAM for auto direct materializer chunks.",
    )
    parser.add_argument(
        "--elph-qubit-pauli-memory-limit-gb",
        type=float,
        default=8.0,
        help="Hard RAM cap in GB for auto direct materializer chunks.",
    )
    parser.add_argument(
        "--elph-qubit-ground-backend",
        choices=("scipy", "cupy", "auto"),
        default="auto",
    )
    parser.add_argument("--elph-qubit-broadening-ev", type=float, default=0.0)
    parser.add_argument(
        "--elph-qubit-broadening-profile",
        choices=("gaussian", "lorentzian"),
        default="gaussian",
    )
    parser.add_argument(
        "--retrain-elph-nqs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Retrain ELPH-NQS artifacts before MKCT-NQS-ELPH; use --no-retrain-elph-nqs to reuse caches.",
    )
    parser.add_argument("--elph-nqs-train-epochs", type=int, default=3000)
    parser.add_argument(
        "--elph-vmc-train-epochs",
        type=int,
        default=None,
        help=(
            "Number of post-initialization ELPH VMC energy-optimization steps. "
            "Defaults to --elph-nqs-train-epochs."
        ),
    )
    parser.add_argument("--elph-nqs-lr", type=float, default=0.001)
    parser.add_argument("--elph-nqs-seed", type=int, default=0)
    parser.add_argument("--elph-nqs-hidden-size", type=int, default=16)
    parser.add_argument("--elph-nqs-max-enumerated-dim", type=int, default=200000)
    parser.add_argument("--elph-nqs-init-epochs", type=int, default=0)
    parser.add_argument(
        "--elph-nqs-backend",
        choices=("vmc", "enumerated"),
        default="vmc",
        help="ELPH-NQS training backend. Defaults to VMC for publication runs.",
    )
    parser.add_argument(
        "--elph-nqs-qubit-phonons",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use qubit phonon labels for ELPH-NQS training. Required for VMC.",
    )
    parser.add_argument("--elph-vmc-n-samples", type=int, default=None)
    parser.add_argument("--elph-vmc-n-samples-max", type=int, default=None)
    parser.add_argument("--elph-vmc-n-unq-samples-min", type=int, default=None)
    parser.add_argument("--elph-vmc-n-unq-samples-max", type=int, default=None)
    parser.add_argument("--elph-vmc-output-freq", type=int, default=50)
    parser.add_argument("--elph-vmc-max-export-dim", type=int, default=200000)
    parser.add_argument(
        "--elph-vmc-training-device",
        choices=("auto", "cuda", "cpu", "torch_cpu"),
        default="auto",
        help="Torch device for ELPH VMC training; auto uses CUDA when available.",
    )
    parser.add_argument(
        "--elph-vmc-torch-compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compile ELPH VMC Torch models with torch.compile.",
    )
    parser.add_argument("--elph-vmc-torch-compile-mode", default="default")
    parser.add_argument(
        "--elph-vmc-phonon-parameterization",
        choices=("qubit", "modewise"),
        default="qubit",
        help="NQS phonon variable grouping; Hamiltonian remains qubit encoded.",
    )
    parser.add_argument(
        "--elph-vmc-exact-init-epochs",
        type=int,
        default=0,
        help="Optional supervised pretraining epochs against exact encoded/full ELPH ground state.",
    )
    parser.add_argument(
        "--naqs-joint-elph-train-epochs",
        type=int,
        default=None,
        help=(
            "Post-initialization VMC steps for the NAQS joint-correction ELPH "
            "stage. Defaults to --elph-vmc-train-epochs, then "
            "--elph-nqs-train-epochs."
        ),
    )
    parser.add_argument(
        "--naqs-joint-elph-exact-init-epochs",
        type=int,
        default=0,
        help=(
            "Exact supervised pretraining epochs for the NAQS joint-correction "
            "ELPH stage. Defaults to 0, i.e. pure VMC."
        ),
    )
    parser.add_argument(
        "--elph-vmc-phonon-vacuum-strategy",
        choices=("physical", "zero_label"),
        default="physical",
    )
    parser.add_argument(
        "--elph-vmc-init-loss-mode",
        choices=("log_phase", "normalized_state"),
        default="normalized_state",
    )
    parser.add_argument(
        "--elph-vmc-optimizer",
        choices=("adam", "amsgrad", "sampled-sr", "hybrid-irl"),
        default="adam",
        help="VMC energy optimizer after optional supervised initialization.",
    )
    parser.add_argument("--elph-vmc-sr-damping", type=float, default=1e-3)
    parser.add_argument("--elph-vmc-sr-max-update-norm", type=float, default=10.0)
    parser.add_argument("--elph-vmc-irl-krylov-dim", type=int, default=6)
    parser.add_argument("--elph-vmc-irl-krylov-every", type=int, default=10)
    parser.add_argument("--elph-vmc-irl-overlap-eps", type=float, default=1e-7)
    parser.add_argument("--elph-vmc-irl-distill-steps", type=int, default=30)
    parser.add_argument("--elph-vmc-irl-distill-lr", type=float, default=5e-4)
    parser.add_argument("--elph-vmc-irl-distill-grad-clip", type=float, default=10.0)

    parser.add_argument("--encoded-full-phonon-levels", type=int, default=8)
    parser.add_argument("--encoded-phonon-levels", type=int, default=4)
    parser.add_argument("--elph-encoder-file", default=None)
    parser.add_argument(
        "--elph-encoder-strategy",
        choices=("variational", "svd", "identity"),
        default="svd",
        help=(
            "How to construct stage-d molecular phonon encoders when no "
            "--elph-encoder-file is provided. 'svd' uses local Schmidt vectors "
            "from half-encoded exact ground states, then the encoded ELPH-NQS "
            "stage still performs VMC optimization."
        ),
    )
    parser.add_argument(
        "--optimize-elph-encoders",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Optimize molecular phonon encoders before the encoded ELPH workflow; "
            "use --no-optimize-elph-encoders for identity Fock-level truncation."
        ),
    )
    parser.add_argument(
        "--elph-encoder-macroiterations",
        type=int,
        default=50,
        help="Maximum molecular encoder macroiterations before warning if unconverged.",
    )
    parser.add_argument("--elph-encoder-energy-tol", type=float, default=1e-10)
    parser.add_argument("--elph-encoder-c-tol", type=float, default=1e-8)
    parser.add_argument("--elph-svd-energy-tol", type=float, default=1e-8)
    parser.add_argument("--elph-svd-projector-tol", type=float, default=1e-4)
    parser.add_argument("--elph-svd-projector-stability-tol", type=float, default=0.25)
    parser.add_argument("--elph-svd-discarded-weight-tol", type=float, default=1e-6)
    parser.add_argument("--elph-svd-cutoff-gap-tol", type=float, default=1e-10)
    parser.add_argument("--elph-svd-stability-window", type=int, default=3)
    parser.add_argument(
        "--elph-svd-check-energy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require SVD encoder energy-change convergence.",
    )
    parser.add_argument(
        "--elph-svd-check-projector",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require SVD encoder retained-subspace projector convergence.",
    )
    parser.add_argument(
        "--elph-svd-check-discarded-weight",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require SVD encoder discarded Schmidt-weight convergence.",
    )
    parser.add_argument("--elph-encoder-dfsane-maxfev", type=int, default=100)
    parser.add_argument(
        "--elph-encoder-backend",
        choices=("scipy", "cupy", "auto"),
        default="auto",
        help=(
            "Backend for exact eigensolves inside molecular encoder optimization. "
            "'cupy' requires cupy/cupyx; 'auto' falls back to SciPy if unavailable."
        ),
    )
    return parser.parse_args()


def run_label_tag(label):
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label)).strip("._-")
    if not tag:
        raise ValueError("--run-label must contain a letter or digit.")
    return tag


def write_spectrum_csv(path, energy, intensity):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["energy_eV", "intensity"])
        writer.writerows(zip(energy, intensity))


def write_timings_csv(path, timings):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stage", "seconds"])
        for stage, elapsed in timings.items():
            writer.writerow([stage, f"{elapsed:.9f}"])


def copy_existing_file(src, dst):
    src = Path(src)
    if not src.is_file():
        return None
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def copy_nqs_training_pdfs(result_dir, data_name, run_tag, nqs_dir, info):
    copied = []
    electronic_pdf = nqs_dir / f"training_{run_tag}_NQS.pdf"
    copied_path = copy_existing_file(
        electronic_pdf,
        result_dir / f"{data_name}_training_electronic_NQS.pdf",
    )
    if copied_path is not None:
        copied.append(copied_path)

    for method, method_info in info.items():
        pdf_path = method_info.get("elph_nqs_training_curve_pdf")
        if not pdf_path:
            continue
        tag = re.sub(r"[^A-Za-z0-9]+", "_", method).strip("_")
        copied_path = copy_existing_file(
            pdf_path,
            result_dir / f"{data_name}_training_{tag}.pdf",
        )
        if copied_path is not None:
            copied.append(copied_path)
    return copied


def existing_nqs_artifact(dataset_dir, data_name, suffix, nqs_artifact_name, variant=None):
    path = dataset_dir / nqs_artifact_name(data_name, suffix, variant=variant)
    if variant is not None:
        return path
    if path.is_file():
        return path
    legacy_path = dataset_dir / f"{data_name}_NN_{suffix}"
    if legacy_path.is_file():
        return legacy_path
    return path


def nqs_artifacts_ready(dataset_dir, data_name, nqs_artifact_name, variant=None):
    required = {"e_gs_HSC_NOM.npy", "ham_sp.pkl", "dip_sp_XYZ.pkl", "psi0.npy"}
    return all(
        existing_nqs_artifact(
            dataset_dir,
            data_name,
            suffix,
            nqs_artifact_name,
            variant=variant,
        ).is_file()
        for suffix in required
    )


def is_power_of_two(value):
    value = int(value)
    return value > 0 and (value & (value - 1)) == 0


def resolve_electronic_nqs_hyperparameters(args, sector_dimension, resolver):
    """Choose direct electronic VMC defaults from the active-sector size."""
    if args.molecule_aware_nqs:
        sampling = resolver(
            sector_dimension,
            n_samps=args.nqs_n_samps,
            n_samps_max=args.nqs_n_samps_max,
            n_unq_samps_min=args.nqs_n_unq_samps_min,
            n_unq_samps_max=args.nqs_n_unq_samps_max,
        )
        output_freq = 1000 if args.nqs_output_freq is None else args.nqs_output_freq
        lr_lut = 0.001 if args.nqs_lr_lut is None else args.nqs_lr_lut
    else:
        sampling = {
            "n_samps": 100000 if args.nqs_n_samps is None else args.nqs_n_samps,
            "n_samps_max": (
                10000000000
                if args.nqs_n_samps_max is None
                else args.nqs_n_samps_max
            ),
            "n_unq_samps_min": (
                10000
                if args.nqs_n_unq_samps_min is None
                else args.nqs_n_unq_samps_min
            ),
            "n_unq_samps_max": (
                100000
                if args.nqs_n_unq_samps_max is None
                else args.nqs_n_unq_samps_max
            ),
        }
        output_freq = 25 if args.nqs_output_freq is None else args.nqs_output_freq
        lr_lut = 0.01 if args.nqs_lr_lut is None else args.nqs_lr_lut
    return sampling, int(output_freq), float(lr_lut)


def resolve_elph_vmc_hyperparameters(args, coupled_dimension, resolver):
    """Pass ELPH VMC sampling overrides through; None means warm-start auto."""
    del coupled_dimension, resolver
    return {
        "n_samples": (
            None if args.elph_vmc_n_samples is None else int(args.elph_vmc_n_samples)
        ),
        "n_samples_max": (
            None
            if args.elph_vmc_n_samples_max is None
            else int(args.elph_vmc_n_samples_max)
        ),
        "n_unq_samples_min": (
            None
            if args.elph_vmc_n_unq_samples_min is None
            else int(args.elph_vmc_n_unq_samples_min)
        ),
        "n_unq_samples_max": (
            None
            if args.elph_vmc_n_unq_samples_max is None
            else int(args.elph_vmc_n_unq_samples_max)
        ),
        "output_freq": int(args.elph_vmc_output_freq),
        "max_export_dim": int(args.elph_vmc_max_export_dim),
    }


def format_auto(value):
    return "auto" if value is None else str(value)


def validate_vmc_phonon_dimensions(label, dimensions):
    """Reject phonon dimensions that cannot be represented exactly as qubits."""
    invalid = [int(dimension) for dimension in dimensions if not is_power_of_two(dimension)]
    if invalid:
        raise ValueError(
            f"{label} uses retained phonon dimensions {invalid}, but the VMC "
            "ELPH backend requires powers of two. Use cutoffs 1, 3, 7, ...; "
            "choose encoded retained levels 2, 4, 8, ...; or switch to "
            "--elph-nqs-backend enumerated."
        )


def load_electron_phonon_couplings(path):
    if path is None:
        return None
    couplings = np.load(path)
    if couplings.ndim not in (2, 3):
        raise ValueError("electron-phonon couplings must be a 2D or 3D array.")
    return couplings


def electron_phonon_mode_count(couplings):
    couplings = np.asarray(couplings)
    if couplings.ndim == 1:
        return 1
    if couplings.ndim == 2:
        return couplings.shape[1]
    if couplings.ndim == 3:
        return couplings.shape[2]
    raise ValueError("electron-phonon couplings must be a 2D or 3D array.")


def torch_nqs_subprocess_env():
    """Disable XLA preallocation without disabling JAX CUDA."""
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def load_elph_phonon_encoders(path, n_modes):
    with np.load(path) as archive:
        if "encoders" in archive:
            encoders = np.asarray(archive["encoders"], dtype=np.complex128).copy()
            if encoders.ndim != 3 or encoders.shape[0] != n_modes:
                raise ValueError("'encoders' must have shape (n_modes, full, encoded).")
            return tuple(encoders[index] for index in range(n_modes))
        encoders = []
        for index in range(n_modes):
            key = f"encoder_{index}"
            if key not in archive:
                raise ValueError(
                    "Encoder file must contain 'encoders' or keys "
                    f"encoder_0 through encoder_{n_modes - 1}."
                )
            encoders.append(np.asarray(archive[key], dtype=np.complex128).copy())
    return tuple(encoders)


def load_encoder_metadata(path):
    metadata = {}
    with np.load(path) as archive:
        for key in (
            "encoder_strategy",
            "backend",
            "converged",
            "n_macroiterations",
            "max_macroiterations",
            "final_energy_change",
            "final_projector_change",
            "final_projector_relative_spread",
            "final_c_change",
            "final_residual",
            "final_svd_retained_weight_min",
            "final_svd_discarded_weight_max",
        ):
            if key in archive:
                metadata[key] = archive[key].item()
    return metadata


def optimize_elph_encoders_subprocess(
    args,
    data_name,
    couplings,
    frequencies,
    full_levels,
    output_path,
):
    input_dir = Path(output_path).parent
    input_dir.mkdir(parents=True, exist_ok=True)
    couplings_path = input_dir / f"{Path(output_path).stem}_couplings.npy"
    frequencies_path = input_dir / f"{Path(output_path).stem}_frequencies.npy"
    np.save(couplings_path, np.asarray(couplings))
    np.save(frequencies_path, np.asarray(frequencies, dtype=float))
    command = [
        sys.executable,
        "-u",
        str(ROOT / "py_scripts" / "optimize_elph_encoders.py"),
        "--data-name",
        data_name,
        "--couplings-file",
        str(couplings_path),
        "--frequencies-file",
        str(frequencies_path),
        "--full-levels",
        str(full_levels),
        "--encoded-levels",
        str(args.encoded_phonon_levels),
        "--output",
        str(output_path),
        "--macroiterations",
        str(args.elph_encoder_macroiterations),
        "--energy-tol",
        str(args.elph_encoder_energy_tol),
        "--c-tol",
        str(args.elph_encoder_c_tol),
        "--svd-energy-tol",
        str(args.elph_svd_energy_tol),
        "--svd-projector-tol",
        str(args.elph_svd_projector_tol),
        "--svd-projector-stability-tol",
        str(args.elph_svd_projector_stability_tol),
        "--svd-discarded-weight-tol",
        str(args.elph_svd_discarded_weight_tol),
        "--svd-cutoff-gap-tol",
        str(args.elph_svd_cutoff_gap_tol),
        "--svd-stability-window",
        str(args.elph_svd_stability_window),
        "--dfsane-maxfev",
        str(args.elph_encoder_dfsane_maxfev),
        "--seed",
        str(args.elph_nqs_seed),
        "--backend",
        args.elph_encoder_backend,
        "--strategy",
        args.elph_encoder_strategy,
        "--molecule-root",
        "molecules",
    ]
    if not args.elph_svd_check_energy:
        command.append("--no-svd-check-energy")
    if not args.elph_svd_check_projector:
        command.append("--no-svd-check-projector")
    if not args.elph_svd_check_discarded_weight:
        command.append("--no-svd-check-discarded-weight")
    print(
        "Running molecular ELPH encoder optimization in an isolated subprocess "
        "so CUDA context memory is released before Torch NQS training."
    )
    subprocess.run(command, check=True)


def main():
    args = parse_args()

    import matplotlib.pyplot as plt
    from py_scripts.nevergrad_nqs_search import resolve_sampling_defaults
    from py_scripts.run_elph_qubit_mkct_spectrum import (
        build_qubit_sparse_problem,
        build_spectrum as build_qubit_elph_spectrum,
        save_spectrum as save_qubit_elph_spectrum,
        solve_ground_state as solve_qubit_elph_ground_state,
    )
    from aurora_mkct import (
        FCI_AS,
        MKCT_AS,
        MKCT_NQS_ELPH_AS,
        active_space_tag,
        basis_tag,
        generate_mol_data,
        nqs_artifact_name,
        nqs_tagged_stem,
    )
    from aurora_mkct.elph import (
        calculate_pyscf_eph_couplings_and_frequencies,
        identity_phonon_encoders,
        load_active_space_states,
        load_electronic_hamiltonian,
        optimize_molecular_phonon_encoders,
        save_molecular_phonon_encoder_result,
        select_huang_rhys_modes_for_couplings,
        svd_molecular_phonon_encoders,
    )

    workflow_timings = {}
    spectra = {}
    info = {}

    print("main_total workflow order:")
    if args.run_fci:
        print("  1. FCI")
    if args.run_mkct:
        print("  a. MKCT")
    if args.run_mkct_nqs:
        print("  b. MKCT-NQS")
    if args.run_mkct_elph_qubit_encoded:
        print("  c. exact qubit MKCT-ELPH with phonon encoding")
    if args.run_mkct_elph_qubit:
        print("  d. exact qubit MKCT-ELPH")
    if args.run_mkct_nqs_elph_encoded:
        print("  e. MKCT-NQS-ELPH from the trained electronic NQS with phonon encoding")
    if args.run_mkct_nqs_elph:
        print("  f. MKCT-NQS-ELPH from the trained electronic NQS")
    if args.run_naqs_joint_elph:
        print("  g. MKCT-NQS-ELPH with NAQS joint-correction VMC")

    if args.dry_run:
        print("Dry run requested; commands will be printed but not executed.")
    if args.elph_nqs_backend == "vmc" and not args.elph_nqs_qubit_phonons:
        print("ELPH-NQS VMC backend selected; enabling qubit phonon labels.")
        args.elph_nqs_qubit_phonons = True
    args.resolved_nqs_device = resolve_torch_training_device(args.nqs_device)
    args.resolved_nqs_moments_device = (
        "cupy" if args.nqs_moments_device == "auto" else args.nqs_moments_device
    )
    args.resolved_elph_vmc_training_device = resolve_torch_training_device(
        args.elph_vmc_training_device
    )
    print(
        "Resolved Torch training devices: "
        f"electronic_nqs={args.resolved_nqs_device}, "
        f"elph_vmc={args.resolved_elph_vmc_training_device}."
    )
    print(
        "Resolved KPM moment backend: "
        f"electronic_nqs_moments={args.resolved_nqs_moments_device}."
    )
    args.molecule_root = "molecules"
    args.output_root = str(Path(args.result_root) / run_label_tag(args.run_label))
    args.mkct_cutoff = int(args.elph_qubit_mkct_cutoff)
    args.broadening_ev = float(args.elph_qubit_broadening_ev)
    args.profile = args.elph_qubit_broadening_profile
    args.pauli_materializer = args.elph_qubit_pauli_materializer
    args.pauli_chunk_size = args.elph_qubit_pauli_chunk_size
    args.pauli_memory_fraction = args.elph_qubit_pauli_memory_fraction
    args.pauli_memory_limit_gb = args.elph_qubit_pauli_memory_limit_gb
    if args.nqs_export_mode == "sampled" and args.nqs_artifact_variant is None:
        args.nqs_artifact_variant = "sampled"
    print("Electronic NQS training backend: VMC.")
    print(f"ELPH-NQS training backend: {args.elph_nqs_backend}.")

    start = time.perf_counter()
    data_name = generate_mol_data(
        args.mol_name,
        basis=args.basis,
        use_cache=True, #args.use_cache,
        active_electrons=args.active_electrons,
        active_orbitals=args.active_orbitals,
        backend=args.backend,
        run_ccsd=False,
        run_ccsd_t=True,
    )
    args.data_name = data_name
    workflow_timings["molecular data"] = time.perf_counter() - start

    dataset_dir = Path("molecules") / data_name
    mol_dir = str(dataset_dir)
    nqs_dir = Path("data") / data_name
    nqs_root = nqs_dir
    nqs_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = dataset_dir / f"{data_name}_active_space.json"
    with metadata_path.open() as handle:
        metadata = json.load(handle)
    sector_dimension = int(metadata["sector_dimension"])
    resolved_active_electrons = int(metadata["active_electrons"])
    resolved_active_orbitals = len(metadata["active_orbitals"])
    structure_name = metadata.get("structure_name", args.mol_name)
    run_tag = (
        f"{basis_tag(args.basis)}_"
        f"{active_space_tag(resolved_active_electrons, resolved_active_orbitals)}"
    )
    result_dir = Path(args.result_root) / data_name / run_label_tag(args.run_label)
    result_dir.mkdir(parents=True, exist_ok=True)
    args.output_root = str(result_dir)
    needs_electronic_nqs = (
        args.run_mkct_nqs
        or args.run_mkct_nqs_elph
        or args.run_mkct_nqs_elph_encoded
    )
    if args.nqs_export_mode == "sampled" and (
        args.run_mkct_nqs_elph or args.run_mkct_nqs_elph_encoded
    ):
        raise ValueError(
            "--nqs-export-mode sampled is only valid for electronic MKCT-NQS. "
            "Disable MKCT-NQS-ELPH stages or use --nqs-export-mode full."
        )

    sampling, nqs_output_freq, nqs_lr_lut = resolve_electronic_nqs_hyperparameters(
        args,
        sector_dimension,
        resolve_sampling_defaults,
    )
    print(
        "Electronic NQS molecule-aware hyperparameters: "
        f"enabled={args.molecule_aware_nqs}, "
        f"n_samps={sampling['n_samps']}, "
        f"n_samps_max={sampling['n_samps_max']}, "
        f"n_unq_samps_min={sampling['n_unq_samps_min']}, "
        f"n_unq_samps_max={sampling['n_unq_samps_max']}, "
        f"output_freq={nqs_output_freq}, "
        f"lr_lut={nqs_lr_lut}"
    )

    checkpoint = nqs_dir / f"{nqs_tagged_stem(f'energy_optimizer_{run_tag}')}.pth"
    legacy_checkpoint = nqs_dir / f"energy_optimizer_{run_tag}.pth"
    if not checkpoint.is_file() and legacy_checkpoint.is_file():
        checkpoint = legacy_checkpoint

    train_command = [
        sys.executable,
        "-u",
        "-m",
        "aurora_mkct.nqs.run",
        "-device",
        args.resolved_nqs_device,
        "-o",
        str(nqs_root),
        "-m",
        mol_dir,
        "-single_phase",
        "-n",
        "1",
        "-output_freq",
        str(nqs_output_freq),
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
        str(nqs_lr_lut),
        "-s",
        str(args.nqs_seed),
        "-n_train",
        str(args.nqs_train_epochs),
    ]
    moments_command = [
        sys.executable,
        "-u",
        "-m",
        "aurora_mkct.nqs.run_moments",
        "-c",
        "--export-only",
        "-NOM",
        "0",
        "-device",
        args.resolved_nqs_moments_device,
        "-o",
        str(nqs_root),
        "-m",
        mol_dir,
        "-single_phase",
        "-n",
        "1",
        "-output_freq",
        str(nqs_output_freq),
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
        str(nqs_lr_lut),
        "-s",
        str(args.nqs_seed),
        "-n_train",
        str(args.nqs_train_epochs),
    ]
    if args.nqs_export_mode != "full":
        moments_command.extend(["--nqs-export-mode", args.nqs_export_mode])
    if args.nqs_artifact_variant is not None:
        moments_command.extend(["--nqs-artifact-variant", args.nqs_artifact_variant])
    if args.nqs_sampled_export_n_samps is not None:
        moments_command.extend(
            ["--sampled-export-n-samps", str(args.nqs_sampled_export_n_samps)]
        )
    moments_command.extend(
        ["--sampled-export-unq-max", str(args.nqs_sampled_export_unq_max)]
    )

    if needs_electronic_nqs:
        if args.retrain_nqs or not checkpoint.is_file():
            print("Running electronic NQS training.")
            print(" ".join(train_command))
            if not args.dry_run:
                start = time.perf_counter()
                subprocess.run(train_command, check=True, env=torch_nqs_subprocess_env())
                workflow_timings["NQS training"] = time.perf_counter() - start
        else:
            print(f"Using existing NQS checkpoint: {checkpoint}")

        if args.retrain_nqs or not nqs_artifacts_ready(
            dataset_dir,
            data_name,
            nqs_artifact_name,
            variant=args.nqs_artifact_variant,
        ):
            print("Running electronic NQS moment/artifact export.")
            print(" ".join(moments_command))
            if not args.dry_run:
                start = time.perf_counter()
                subprocess.run(moments_command, check=True, env=torch_nqs_subprocess_env())
                workflow_timings["NQS moment export"] = time.perf_counter() - start
        else:
            print("Using existing electronic NQS MKCT artifacts.")
    else:
        print("No NQS-dependent methods requested; skipping electronic NQS training/export.")

    if args.dry_run:
        return

    electronic_nqs_initial_state = None
    if needs_electronic_nqs:
        state_path = existing_nqs_artifact(
            dataset_dir,
            data_name,
            "psi0.npy",
            nqs_artifact_name,
            variant=args.nqs_artifact_variant,
        )
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing electronic NQS state artifact: {state_path}")
        electronic_nqs_initial_state = np.load(state_path)
        print(f"Loaded electronic NQS initial state for ELPH warm-start: {state_path}")

    def prepare_mkct_elph_modes():
        calculated_couplings, frequencies_hartree = (
            calculate_pyscf_eph_couplings_and_frequencies(
                data_name,
                coupling_model=args.elph_coupling_model,
            )
        )
        explicit_couplings = load_electron_phonon_couplings(
            args.electron_phonon_couplings
        )
        couplings = calculated_couplings if explicit_couplings is None else explicit_couplings
        coupling_mode_axis = 1 if couplings.ndim == 2 else 2
        if couplings.shape[coupling_mode_axis] != frequencies_hartree.size:
            raise ValueError(
                "Explicit electron-phonon couplings must include one column per "
                "PySCF vibrational mode."
            )
        filtered_couplings, filtered_cutoffs, selected_modes, mode_g, s_all = (
            select_huang_rhys_modes_for_couplings(
                couplings,
                frequencies_hartree,
                args.phonon_cutoffs,
                cutoff=args.elph_mode_hr_cutoff,
            )
        )
        print(
            "MKCT-NQS-ELPH Huang-Rhys mode filter: "
            f"selected {selected_modes.size}/{frequencies_hartree.size} modes."
        )
        selected = set(selected_modes.tolist())
        for mode_index, s_value in enumerate(s_all):
            status = "keep" if mode_index in selected else "drop"
            print(
                f"  mode {mode_index}: omega={frequencies_hartree[mode_index]:.8e} Eh, "
                f"g_rms={mode_g[mode_index]:.8e} Eh, S={s_value:.8e}, {status}"
            )
        return filtered_couplings, frequencies_hartree[selected_modes], filtered_cutoffs

    elph_couplings, elph_frequencies, phonon_cutoffs = prepare_mkct_elph_modes()
    phonon_cutoffs = tuple(int(value) for value in np.atleast_1d(phonon_cutoffs))
    unencoded_phonon_dimensions = tuple(cutoff + 1 for cutoff in phonon_cutoffs)
    if args.elph_nqs_backend == "vmc" or args.run_naqs_joint_elph:
        validate_vmc_phonon_dimensions(
            "Unencoded MKCT-NQS-ELPH",
            unencoded_phonon_dimensions,
        )
    print(
        "Selected phonon cutoffs/dimensions: "
        + ", ".join(
            f"mode {index}: cutoff={cutoff}, levels={dimension}"
            for index, (cutoff, dimension) in enumerate(
                zip(phonon_cutoffs, unencoded_phonon_dimensions)
            )
        )
    )

    def prepare_encoded_elph_stage():
        encoded_full_levels = args.encoded_full_phonon_levels
        if encoded_full_levels is None:
            # Match the encoded source operator to the largest selected
            # unencoded local space unless the user requests a larger encoder.
            encoded_full_levels = max(unencoded_phonon_dimensions)
        if encoded_full_levels < max(unencoded_phonon_dimensions):
            raise ValueError(
                "--encoded-full-phonon-levels must be at least the largest selected "
                f"unencoded local dimension ({max(unencoded_phonon_dimensions)})."
            )
        if args.elph_nqs_backend == "vmc" and not is_power_of_two(
            args.encoded_phonon_levels
        ):
            raise ValueError(
                "--encoded-phonon-levels must be a power of two for "
                "--elph-nqs-backend vmc."
            )
        encoder_result_dir = (
            Path(args.result_root) / data_name / run_label_tag(args.run_label)
        )
        encoder_result_dir.mkdir(parents=True, exist_ok=True)
        encoder_result_path = (
            encoder_result_dir
            / (
                f"{data_name}_optimized_elph_encoders"
                + (
                    ""
                    if args.elph_encoder_strategy == "variational"
                    else f"_{args.elph_encoder_strategy}"
                )
                + f"_f{encoded_full_levels}_r{args.encoded_phonon_levels}.npz"
            )
        )
        encoder_history_path = encoder_result_path.with_suffix(".csv")
        encoder_source = "identity"
        if args.elph_encoder_file is not None:
            encoded_phonon_encoders = load_elph_phonon_encoders(
                args.elph_encoder_file,
                electron_phonon_mode_count(elph_couplings),
            )
            encoder_source = f"file:{args.elph_encoder_file}"
            encoder_full_levels = tuple(
                int(np.asarray(encoder).shape[0]) for encoder in encoded_phonon_encoders
            )
            too_small = [
                (index, full_levels)
                for index, full_levels in enumerate(encoder_full_levels)
                if full_levels < max(unencoded_phonon_dimensions)
            ]
            if too_small:
                detail = ", ".join(
                    f"mode {index}: full={full_levels}"
                    for index, full_levels in too_small
                )
                raise ValueError(
                    "Encoded phonon encoder file is inconsistent with selected "
                    f"phonon cutoffs; {detail}, but at least "
                    f"{max(unencoded_phonon_dimensions)} levels are required."
                )
        elif args.optimize_elph_encoders and args.elph_encoder_strategy != "identity":
            print(
                "Constructing molecular ELPH phonon encoders for stage d: "
                f"strategy={args.elph_encoder_strategy}, "
                f"full={encoded_full_levels}, encoded={args.encoded_phonon_levels}, "
                f"macroiterations={args.elph_encoder_macroiterations}, "
                f"backend={args.elph_encoder_backend}."
            )
            start = time.perf_counter()
            if args.elph_encoder_backend in {"cupy", "auto"}:
                optimize_elph_encoders_subprocess(
                    args,
                    data_name,
                    elph_couplings,
                    elph_frequencies,
                    encoded_full_levels,
                    encoder_result_path,
                )
                encoded_phonon_encoders = load_elph_phonon_encoders(
                    encoder_result_path,
                    electron_phonon_mode_count(elph_couplings),
                )
                encoder_result = load_encoder_metadata(encoder_result_path)
                saved_encoder_history_path = encoder_history_path
                saved_encoder_plot_path = encoder_history_path.with_suffix(".png")
                print(
                    "Molecular ELPH encoder subprocess exited; CUDA context memory "
                    "should be released before Torch NQS training."
                )
            else:
                electronic_hamiltonian = load_electronic_hamiltonian(
                    data_name,
                    path_root="./molecules",
                )
                active_states = load_active_space_states(
                    data_name, path_root="./molecules"
                )
                encoder_kwargs = dict(
                    electronic_hamiltonian=electronic_hamiltonian,
                    states=active_states,
                    couplings=elph_couplings,
                    phonon_frequencies=elph_frequencies,
                    full_phonon_levels=encoded_full_levels,
                    encoded_phonon_levels=args.encoded_phonon_levels,
                    macroiterations=args.elph_encoder_macroiterations,
                    energy_tol=args.elph_encoder_energy_tol,
                    c_tol=args.elph_encoder_c_tol,
                    verbose=True,
                    backend=args.elph_encoder_backend,
                )
                if args.elph_encoder_strategy == "svd":
                    svd_kwargs = dict(
                        encoder_kwargs,
                        energy_tol=args.elph_svd_energy_tol,
                        projector_tol=args.elph_svd_projector_tol,
                        projector_stability_tol=args.elph_svd_projector_stability_tol,
                        discarded_weight_tol=args.elph_svd_discarded_weight_tol,
                        cutoff_gap_tol=args.elph_svd_cutoff_gap_tol,
                        stability_window=args.elph_svd_stability_window,
                        check_energy_convergence=args.elph_svd_check_energy,
                        check_projector_convergence=args.elph_svd_check_projector,
                        check_discarded_weight_convergence=(
                            args.elph_svd_check_discarded_weight
                        ),
                    )
                    encoder_result = svd_molecular_phonon_encoders(**svd_kwargs)
                else:
                    encoder_result = optimize_molecular_phonon_encoders(
                        **encoder_kwargs,
                        dfsane_maxfev=args.elph_encoder_dfsane_maxfev,
                        seed=args.elph_nqs_seed,
                    )
                encoded_phonon_encoders = tuple(encoder_result["encoders"])
                if not encoder_result["converged"]:
                    if encoder_result.get("encoder_strategy") == "svd":
                        print(
                            "WARNING: molecular ELPH SVD encoder construction did not "
                            "converge within "
                            f"{encoder_result['max_macroiterations']} macroiterations "
                            f"(dE={encoder_result['final_energy_change']:.3e}, "
                            "dP="
                            f"{encoder_result.get('final_projector_change', np.nan):.3e}, "
                            "projector_relative_spread="
                            f"{encoder_result.get('final_projector_relative_spread', np.nan):.3e}, "
                            f"dC={encoder_result['final_c_change']:.3e}, "
                            "discarded_weight="
                            f"{encoder_result.get('final_svd_discarded_weight_max', np.nan):.3e})."
                        )
                    else:
                        print(
                            "WARNING: molecular ELPH encoder optimization did not converge "
                            f"within {encoder_result['max_macroiterations']} macroiterations "
                            f"(dE={encoder_result['final_energy_change']:.3e}, "
                            f"dC={encoder_result['final_c_change']:.3e}, "
                            f"residual={encoder_result['final_residual']:.3e})."
                        )
                _, saved_encoder_history_path, saved_encoder_plot_path = (
                    save_molecular_phonon_encoder_result(
                        encoder_result_path, encoder_result
                    )
                )
                del electronic_hamiltonian, active_states
            workflow_timings["ELPH encoder optimization"] = time.perf_counter() - start
            encoder_source = f"optimized:{encoder_result_path}"
            print(
                "Saved optimized molecular ELPH encoders: "
                f"{encoder_result_path}; history: {saved_encoder_history_path}; "
                f"plot: {saved_encoder_plot_path}; "
                f"strategy={encoder_result.get('encoder_strategy', args.elph_encoder_strategy)}; "
                f"backend={encoder_result.get('backend', args.elph_encoder_backend)}; "
                f"converged={encoder_result['converged']}; "
                f"macroiterations={encoder_result['n_macroiterations']}/"
                f"{encoder_result['max_macroiterations']}."
            )
            del encoder_result
        else:
            encoded_phonon_encoders = identity_phonon_encoders(
                electron_phonon_mode_count(elph_couplings),
                encoded_full_levels,
                args.encoded_phonon_levels,
            )
        encoded_dimensions = tuple(
            int(np.asarray(encoder).shape[1]) for encoder in encoded_phonon_encoders
        )
        if args.elph_nqs_backend == "vmc":
            validate_vmc_phonon_dimensions(
                "Encoded MKCT-NQS-ELPH",
                encoded_dimensions,
            )
        print(
            "Encoded phonon basis for stage d: "
            + ", ".join(
                f"mode {index}: full={np.asarray(encoder).shape[0]}, "
                f"encoded={np.asarray(encoder).shape[1]}"
                for index, encoder in enumerate(encoded_phonon_encoders)
            )
            + f"; source={encoder_source}"
        )
        return encoded_phonon_encoders, encoded_dimensions

    unencoded_coupled_dimension = int(
        sector_dimension * np.prod(unencoded_phonon_dimensions, dtype=np.int64)
    )
    if args.run_mkct_nqs_elph or args.run_naqs_joint_elph:
        unencoded_elph_vmc = resolve_elph_vmc_hyperparameters(
            args,
            unencoded_coupled_dimension,
            resolve_sampling_defaults,
        )
    else:
        unencoded_elph_vmc = None

    if args.run_mkct_nqs_elph:
        print(
            "Unencoded ELPH VMC requested hyperparameters: "
            f"dimension={unencoded_coupled_dimension}, "
            f"train_epochs={args.elph_vmc_train_epochs if args.elph_vmc_train_epochs is not None else args.elph_nqs_train_epochs}, "
            f"exact_init_epochs={args.elph_vmc_exact_init_epochs}, "
            f"optimizer={args.elph_vmc_optimizer}, "
            f"n_samples={format_auto(unencoded_elph_vmc['n_samples'])}, "
            f"n_samples_max={format_auto(unencoded_elph_vmc['n_samples_max'])}, "
            f"n_unq_samples_min={format_auto(unencoded_elph_vmc['n_unq_samples_min'])}, "
            f"n_unq_samples_max={format_auto(unencoded_elph_vmc['n_unq_samples_max'])}, "
            f"max_export_dim={unencoded_elph_vmc['max_export_dim']}"
        )

    if args.run_fci:
        start = time.perf_counter()
        spectra["FCI"] = FCI_AS(data_name, SAVE=False)
        workflow_timings["FCI spectrum"] = time.perf_counter() - start

    if args.run_mkct:
        start = time.perf_counter()
        spectra["MKCT"] = MKCT_AS(
            data_name,
            XLIM=args.xlim,
            SAVE=False,
            n_points=args.n_points,
            use_nqs=False,
            cutoff_tolerance=args.spectral_convergence,
            mkct_backend=args.mkct_backend,
        )
        workflow_timings["MKCT spectrum"] = time.perf_counter() - start

    if args.run_mkct_nqs:
        start = time.perf_counter()
        spectra["MKCT-NQS"] = MKCT_AS(
            data_name,
            XLIM=args.xlim,
            SAVE=False,
            n_points=args.n_points,
            use_nqs=True,
            nqs_artifact_variant=args.nqs_artifact_variant,
            cutoff_tolerance=args.spectral_convergence,
            mkct_backend=args.mkct_backend,
        )
        workflow_timings["MKCT-NQS spectrum"] = time.perf_counter() - start

    needs_encoded_elph = (
        args.run_mkct_elph_qubit_encoded or args.run_mkct_nqs_elph_encoded
    )
    if needs_encoded_elph:
        encoded_phonon_encoders, encoded_dimensions = prepare_encoded_elph_stage()
        encoded_coupled_dimension = int(
            sector_dimension * np.prod(encoded_dimensions, dtype=np.int64)
        )
    else:
        encoded_phonon_encoders = None
        encoded_dimensions = ()
        encoded_coupled_dimension = 0

    def run_exact_qubit_elph_stage(method, encoders):
        start = time.perf_counter()
        hamiltonian, dipoles, phonon_widths = build_qubit_sparse_problem(
            args,
            elph_couplings,
            elph_frequencies,
            phonon_cutoffs,
            encoders,
        )
        build_elapsed = time.perf_counter() - start
        print(
            f"Built {method} exact qubit ELPH Hamiltonian: "
            f"dim={hamiltonian.shape[0]}, nnz={hamiltonian.nnz}, "
            f"phonon_widths={phonon_widths}"
        )
        start = time.perf_counter()
        ground_energy, psi0 = solve_qubit_elph_ground_state(
            hamiltonian, args.elph_qubit_ground_backend
        )
        ground_elapsed = time.perf_counter() - start
        residual = float(np.linalg.norm(hamiltonian @ psi0 - ground_energy * psi0))
        print(
            f"{method} exact qubit ELPH ground state: "
            f"E0={ground_energy:.12f} Eh; residual={residual:.3e}; "
            f"solve_time={ground_elapsed:.3f} s"
        )
        spectrum = build_qubit_elph_spectrum(
            hamiltonian,
            dipoles,
            psi0,
            ground_energy,
            args,
        )
        metadata = {
            "data_name": data_name,
            "workflow": method,
            "encoding": bool(encoders is not None),
            "encoding_strategy": args.elph_encoder_strategy if encoders is not None else "",
            "encoder_file": args.elph_encoder_file or "",
            "selected_modes": "",
            "phonon_cutoffs": ",".join(str(value) for value in phonon_cutoffs),
            "phonon_widths": ",".join(str(value) for value in phonon_widths),
            "dimension": int(hamiltonian.shape[0]),
            "nnz": int(hamiltonian.nnz),
            "ground_energy": float(ground_energy),
            "ground_residual": residual,
            "N_cutoff": int(spectrum["N_cutoff"]),
            "xlim": float(args.xlim),
            "n_points": int(args.n_points),
            "broadening_ev": float(args.elph_qubit_broadening_ev),
            "pauli_materializer": str(args.elph_qubit_pauli_materializer),
            "pauli_chunk_size": str(args.elph_qubit_pauli_chunk_size),
            "pauli_memory_fraction": float(args.elph_qubit_pauli_memory_fraction),
            "pauli_memory_limit_gb": float(args.elph_qubit_pauli_memory_limit_gb),
            "build_elapsed_s": float(build_elapsed),
            "ground_elapsed_s": float(ground_elapsed),
            "spectrum_elapsed_s": float(0.0),
            "C0s": ",".join(f"{value:.16e}" for value in spectrum["C0s"]),
        }
        if args.save:
            tag = "qubit_mkct_svd_encoded" if encoders is not None else "qubit_mkct_unencoded"
            save_qubit_elph_spectrum(result_dir / tag, spectrum, metadata)
        spectra[method] = (
            spectrum["energy_ev"],
            spectrum["isotropic_normalized"],
        )
        info[method] = metadata
        workflow_timings[f"{method} total"] = time.perf_counter() - start + build_elapsed

    if args.run_mkct_elph_qubit_encoded:
        run_exact_qubit_elph_stage("MKCT-ELPH-QUBIT-ENC", encoded_phonon_encoders)

    if args.run_mkct_elph_qubit:
        run_exact_qubit_elph_stage("MKCT-ELPH-QUBIT", None)

    if args.run_mkct_nqs_elph_encoded:
        encoded_elph_vmc = resolve_elph_vmc_hyperparameters(
            args,
            encoded_coupled_dimension,
            resolve_sampling_defaults,
        )
    else:
        encoded_elph_vmc = None
    elph_vmc_train_epochs = (
        args.elph_nqs_train_epochs
        if args.elph_vmc_train_epochs is None
        else int(args.elph_vmc_train_epochs)
    )
    naqs_joint_elph_train_epochs = (
        elph_vmc_train_epochs
        if args.naqs_joint_elph_train_epochs is None
        else int(args.naqs_joint_elph_train_epochs)
    )
    if args.run_mkct_nqs_elph_encoded:
        print(
            "Encoded ELPH VMC requested hyperparameters: "
            f"dimension={encoded_coupled_dimension}, "
            f"train_epochs={elph_vmc_train_epochs}, "
            f"exact_init_epochs={args.elph_vmc_exact_init_epochs}, "
            f"optimizer={args.elph_vmc_optimizer}, "
            f"n_samples={format_auto(encoded_elph_vmc['n_samples'])}, "
            f"n_samples_max={format_auto(encoded_elph_vmc['n_samples_max'])}, "
            f"n_unq_samples_min={format_auto(encoded_elph_vmc['n_unq_samples_min'])}, "
            f"n_unq_samples_max={format_auto(encoded_elph_vmc['n_unq_samples_max'])}, "
            f"max_export_dim={encoded_elph_vmc['max_export_dim']}"
        )
        start = time.perf_counter()
        energy, intensity, encoded_info = MKCT_NQS_ELPH_AS(
            data_name,
            XLIM=args.xlim,
            SAVE=False,
            n_points=args.n_points,
            electron_phonon_couplings=elph_couplings,
            electron_phonon_frequencies=elph_frequencies,
            phonon_cutoffs=phonon_cutoffs,
            export_if_missing=True,
            overwrite_elph_nqs=True if args.retrain_elph_nqs else False,
            elph_nqs_train_epochs=elph_vmc_train_epochs,
            elph_nqs_lr=args.elph_nqs_lr,
            elph_nqs_seed=args.elph_nqs_seed,
            elph_nqs_hidden_size=(args.elph_nqs_hidden_size,),
            elph_nqs_max_dense_dimension=args.elph_nqs_max_enumerated_dim,
            elph_nqs_initial_state=electronic_nqs_initial_state,
            elph_nqs_init_epochs=args.elph_nqs_init_epochs,
            elph_phonon_encoders=encoded_phonon_encoders,
            elph_nqs_qubit_phonons=args.elph_nqs_qubit_phonons,
            elph_nqs_backend=args.elph_nqs_backend,
            elph_vmc_n_samples=encoded_elph_vmc["n_samples"],
            elph_vmc_n_samples_max=encoded_elph_vmc["n_samples_max"],
            elph_vmc_n_unq_samples_min=encoded_elph_vmc["n_unq_samples_min"],
            elph_vmc_n_unq_samples_max=encoded_elph_vmc["n_unq_samples_max"],
            elph_vmc_output_freq=encoded_elph_vmc["output_freq"],
            elph_vmc_max_export_dimension=encoded_elph_vmc["max_export_dim"],
            elph_vmc_phonon_parameterization=args.elph_vmc_phonon_parameterization,
            elph_vmc_exact_init_epochs=args.elph_vmc_exact_init_epochs,
            elph_vmc_phonon_vacuum_strategy=args.elph_vmc_phonon_vacuum_strategy,
            elph_vmc_init_loss_mode=args.elph_vmc_init_loss_mode,
            elph_vmc_optimizer=args.elph_vmc_optimizer,
            elph_vmc_sr_damping=args.elph_vmc_sr_damping,
            elph_vmc_sr_max_update_norm=args.elph_vmc_sr_max_update_norm,
            elph_vmc_irl_krylov_dim=args.elph_vmc_irl_krylov_dim,
            elph_vmc_irl_krylov_every=args.elph_vmc_irl_krylov_every,
            elph_vmc_irl_overlap_eps=args.elph_vmc_irl_overlap_eps,
            elph_vmc_irl_distill_steps=args.elph_vmc_irl_distill_steps,
            elph_vmc_irl_distill_lr=args.elph_vmc_irl_distill_lr,
            elph_vmc_irl_distill_grad_clip=args.elph_vmc_irl_distill_grad_clip,
            elph_vmc_training_device=args.resolved_elph_vmc_training_device,
            elph_vmc_torch_compile=args.elph_vmc_torch_compile,
            elph_vmc_torch_compile_mode=args.elph_vmc_torch_compile_mode,
            N_cutoff=None,
            cutoff_tolerance=args.spectral_convergence,
            return_info=True,
        )
        info["MKCT-NQS-ELPH-ENC"] = encoded_info
        if encoded_info.get("elph_nqs_export_skipped", False):
            print(
                "MKCT-NQS-ELPH encoded spectrum skipped: "
                f"{encoded_info.get('elph_nqs_skip_reason')}"
            )
        else:
            spectra["MKCT-NQS-ELPH-ENC"] = (energy, intensity)
        workflow_timings["MKCT-NQS-ELPH encoded total"] = time.perf_counter() - start

    if args.run_mkct_nqs_elph:
        start = time.perf_counter()
        energy, intensity, unencoded_info = MKCT_NQS_ELPH_AS(
            data_name,
            XLIM=args.xlim,
            SAVE=False,
            n_points=args.n_points,
            electron_phonon_couplings=elph_couplings,
            electron_phonon_frequencies=elph_frequencies,
            phonon_cutoffs=phonon_cutoffs,
            export_if_missing=True,
            overwrite_elph_nqs=args.retrain_elph_nqs,
            elph_nqs_train_epochs=elph_vmc_train_epochs,
            elph_nqs_lr=args.elph_nqs_lr,
            elph_nqs_seed=args.elph_nqs_seed,
            elph_nqs_hidden_size=(args.elph_nqs_hidden_size,),
            elph_nqs_max_dense_dimension=args.elph_nqs_max_enumerated_dim,
            elph_nqs_initial_state=electronic_nqs_initial_state,
            elph_nqs_init_epochs=args.elph_nqs_init_epochs,
            elph_nqs_qubit_phonons=args.elph_nqs_qubit_phonons,
            elph_nqs_backend=args.elph_nqs_backend,
            elph_vmc_n_samples=unencoded_elph_vmc["n_samples"],
            elph_vmc_n_samples_max=unencoded_elph_vmc["n_samples_max"],
            elph_vmc_n_unq_samples_min=unencoded_elph_vmc["n_unq_samples_min"],
            elph_vmc_n_unq_samples_max=unencoded_elph_vmc["n_unq_samples_max"],
            elph_vmc_output_freq=unencoded_elph_vmc["output_freq"],
            elph_vmc_max_export_dimension=unencoded_elph_vmc["max_export_dim"],
            elph_vmc_phonon_parameterization=args.elph_vmc_phonon_parameterization,
            elph_vmc_exact_init_epochs=args.elph_vmc_exact_init_epochs,
            elph_vmc_phonon_vacuum_strategy=args.elph_vmc_phonon_vacuum_strategy,
            elph_vmc_init_loss_mode=args.elph_vmc_init_loss_mode,
            elph_vmc_optimizer=args.elph_vmc_optimizer,
            elph_vmc_sr_damping=args.elph_vmc_sr_damping,
            elph_vmc_sr_max_update_norm=args.elph_vmc_sr_max_update_norm,
            elph_vmc_irl_krylov_dim=args.elph_vmc_irl_krylov_dim,
            elph_vmc_irl_krylov_every=args.elph_vmc_irl_krylov_every,
            elph_vmc_irl_overlap_eps=args.elph_vmc_irl_overlap_eps,
            elph_vmc_irl_distill_steps=args.elph_vmc_irl_distill_steps,
            elph_vmc_irl_distill_lr=args.elph_vmc_irl_distill_lr,
            elph_vmc_irl_distill_grad_clip=args.elph_vmc_irl_distill_grad_clip,
            elph_vmc_training_device=args.resolved_elph_vmc_training_device,
            elph_vmc_torch_compile=args.elph_vmc_torch_compile,
            elph_vmc_torch_compile_mode=args.elph_vmc_torch_compile_mode,
            N_cutoff=None,
            cutoff_tolerance=args.spectral_convergence,
            return_info=True,
        )
        info["MKCT-NQS-ELPH"] = unencoded_info
        if unencoded_info.get("elph_nqs_export_skipped", False):
            print(
                "MKCT-NQS-ELPH spectrum skipped: "
                f"{unencoded_info.get('elph_nqs_skip_reason')}"
            )
        else:
            spectra["MKCT-NQS-ELPH"] = (energy, intensity)
        workflow_timings["MKCT-NQS-ELPH total"] = time.perf_counter() - start

    if args.run_naqs_joint_elph:
        print(
            "NAQS joint-correction ELPH VMC requested hyperparameters: "
            f"dimension={unencoded_coupled_dimension}, "
            f"train_epochs={naqs_joint_elph_train_epochs}, "
            f"exact_init_epochs={args.naqs_joint_elph_exact_init_epochs}, "
            f"optimizer={args.elph_vmc_optimizer}, "
            f"n_samples={format_auto(unencoded_elph_vmc['n_samples'])}, "
            f"n_samples_max={format_auto(unencoded_elph_vmc['n_samples_max'])}, "
            f"n_unq_samples_min={format_auto(unencoded_elph_vmc['n_unq_samples_min'])}, "
            f"n_unq_samples_max={format_auto(unencoded_elph_vmc['n_unq_samples_max'])}, "
            f"max_export_dim={unencoded_elph_vmc['max_export_dim']}"
        )
        start = time.perf_counter()
        energy, intensity, naqs_joint_info = MKCT_NQS_ELPH_AS(
            data_name,
            XLIM=args.xlim,
            SAVE=False,
            n_points=args.n_points,
            electron_phonon_couplings=elph_couplings,
            electron_phonon_frequencies=elph_frequencies,
            phonon_cutoffs=phonon_cutoffs,
            export_if_missing=True,
            overwrite_elph_nqs=args.retrain_elph_nqs,
            elph_nqs_train_epochs=naqs_joint_elph_train_epochs,
            elph_nqs_lr=args.elph_nqs_lr,
            elph_nqs_seed=args.elph_nqs_seed,
            elph_nqs_hidden_size=(args.elph_nqs_hidden_size,),
            elph_nqs_max_dense_dimension=args.elph_nqs_max_enumerated_dim,
            elph_nqs_initial_state=None,
            elph_nqs_init_epochs=0,
            elph_nqs_qubit_phonons=True,
            elph_nqs_backend="vmc",
            elph_vmc_n_samples=unencoded_elph_vmc["n_samples"],
            elph_vmc_n_samples_max=unencoded_elph_vmc["n_samples_max"],
            elph_vmc_n_unq_samples_min=unencoded_elph_vmc["n_unq_samples_min"],
            elph_vmc_n_unq_samples_max=unencoded_elph_vmc["n_unq_samples_max"],
            elph_vmc_output_freq=unencoded_elph_vmc["output_freq"],
            elph_vmc_max_export_dimension=unencoded_elph_vmc["max_export_dim"],
            elph_vmc_phonon_parameterization="naqs-joint-correction",
            elph_vmc_exact_init_epochs=args.naqs_joint_elph_exact_init_epochs,
            elph_vmc_phonon_vacuum_strategy=args.elph_vmc_phonon_vacuum_strategy,
            elph_vmc_init_loss_mode=args.elph_vmc_init_loss_mode,
            elph_vmc_optimizer=args.elph_vmc_optimizer,
            elph_vmc_sr_damping=args.elph_vmc_sr_damping,
            elph_vmc_sr_max_update_norm=args.elph_vmc_sr_max_update_norm,
            elph_vmc_irl_krylov_dim=args.elph_vmc_irl_krylov_dim,
            elph_vmc_irl_krylov_every=args.elph_vmc_irl_krylov_every,
            elph_vmc_irl_overlap_eps=args.elph_vmc_irl_overlap_eps,
            elph_vmc_irl_distill_steps=args.elph_vmc_irl_distill_steps,
            elph_vmc_irl_distill_lr=args.elph_vmc_irl_distill_lr,
            elph_vmc_irl_distill_grad_clip=args.elph_vmc_irl_distill_grad_clip,
            elph_vmc_training_device=args.resolved_elph_vmc_training_device,
            elph_vmc_torch_compile=args.elph_vmc_torch_compile,
            elph_vmc_torch_compile_mode=args.elph_vmc_torch_compile_mode,
            N_cutoff=None,
            cutoff_tolerance=args.spectral_convergence,
            return_info=True,
        )
        info["MKCT-NQS-ELPH-NAQS-JOINT"] = naqs_joint_info
        if naqs_joint_info.get("elph_nqs_export_skipped", False):
            print(
                "MKCT-NQS-ELPH NAQS joint spectrum skipped: "
                f"{naqs_joint_info.get('elph_nqs_skip_reason')}"
            )
        else:
            spectra["MKCT-NQS-ELPH-NAQS-JOINT"] = (energy, intensity)
        workflow_timings["MKCT-NQS-ELPH NAQS joint total"] = (
            time.perf_counter() - start
        )

    for method, method_info in info.items():
        if method_info.get("elph_nqs_export_skipped", False):
            print(f"{method} skipped: {method_info.get('elph_nqs_skip_reason')}")
            continue
        print(f"{method} N_cutoff/moments used: {method_info['N_cutoff']}")
        if "elph_nqs_export_elapsed_s" in method_info:
            print(
                f"{method} export/training time: "
                f"{method_info.get('elph_nqs_export_elapsed_s', 0.0):.3f} s"
            )
        elif "ground_energy" in method_info:
            print(
                f"{method} exact qubit dimension={method_info['dimension']}, "
                f"E0={method_info['ground_energy']:.12f} Eh, "
                f"residual={method_info['ground_residual']:.3e}"
            )

    print("main_total timings:")
    for stage, elapsed in workflow_timings.items():
        print(f"  {stage:32s}: {elapsed:.3f} s")

    result_dir = Path(args.result_root) / data_name / run_label_tag(args.run_label)
    result_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run result directory: {result_dir}")
    copied_training_pdfs = (
        copy_nqs_training_pdfs(
            result_dir,
            data_name,
            run_tag,
            nqs_dir,
            info,
        )
        if needs_electronic_nqs or args.run_naqs_joint_elph
        else []
    )
    for pdf_path in copied_training_pdfs:
        print(f"Copied NQS training PDF to {pdf_path}")

    filename_tags = {
        "FCI": "FCI",
        "MKCT": "MKCT",
        "MKCT-NQS": "MKCT_NQS",
        "MKCT-ELPH-QUBIT": "MKCT_ELPH_QUBIT",
        "MKCT-ELPH-QUBIT-ENC": "MKCT_ELPH_QUBIT_ENC",
        "MKCT-NQS-ELPH": "MKCT_NQS_ELPH",
        "MKCT-NQS-ELPH-NAQS-JOINT": "MKCT_NQS_ELPH_NAQS_JOINT",
        "MKCT-NQS-ELPH-ENC": "MKCT_NQS_ELPH_ENC",
    }
    if args.save:
        for method, (energy, intensity) in spectra.items():
            write_spectrum_csv(
                result_dir
                / f"{data_name}_spectral_{filename_tags[method]}_{args.spectral_convergence}.csv",
                energy,
                intensity,
            )
        write_timings_csv(
            result_dir / f"{data_name}_workflow_timings_{args.spectral_convergence}.csv",
            workflow_timings,
        )
        with open(result_dir / f"{data_name}_main_total_info.json", "w") as handle:
            json.dump(
                {
                    "data_name": data_name,
                    "structure_name": structure_name,
                    "basis": args.basis,
                    "active_electrons": resolved_active_electrons,
                    "active_orbitals": resolved_active_orbitals,
                    "sector_dimension": sector_dimension,
                    "elph_info": info,
                },
                handle,
                indent=2,
                default=str,
            )

    plot_styles = {
        "FCI": ("--", "FCI"),
        "MKCT": (":", "MKCT"),
        "MKCT-NQS": ("-.", "MKCT-NQS"),
        "MKCT-ELPH-QUBIT": ("-", "MKCT-ELPH qubit exact"),
        "MKCT-ELPH-QUBIT-ENC": ("--", "MKCT-ELPH qubit exact encoded"),
        "MKCT-NQS-ELPH": ("-", "MKCT-NQS-ELPH"),
        "MKCT-NQS-ELPH-NAQS-JOINT": ("-.", "MKCT-NQS-ELPH NAQS joint"),
        "MKCT-NQS-ELPH-ENC": ("--", "MKCT-NQS-ELPH encoded"),
    }
    if not spectra:
        print("No spectra were requested; main_total finished after setup.")
        return
    plt.figure(dpi=350)
    for method, (energy, intensity) in spectra.items():
        style, label = plot_styles[method]
        plt.plot(energy, intensity, style, label=label)
    plt.xlim(0.0, args.xlim)
    plt.legend()
    plt.title(f"Absorption Spectrum for {structure_name} @ {args.basis}")
    plt.xlabel("Energy (eV)")
    plt.ylabel("Intensity (a.u.)")
    method_tag = "_".join(filename_tags[method] for method in spectra)
    figure_name = (
        result_dir
        / f"{data_name}_spectra_{method_tag}_{args.spectral_convergence}.png"
    )
    plt.tight_layout()
    plt.savefig(figure_name)
    print(f"main_total spectra saved in {figure_name}")
    plt.close()

    if len(spectra) > 1:
        n_panels = len(spectra)
        n_cols = min(2, n_panels)
        n_rows = int(math.ceil(n_panels / n_cols))
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(6.0 * n_cols, 2.6 * n_rows),
            dpi=350,
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        flat_axes = axes.reshape(-1)
        for axis, (method, (energy, intensity)) in zip(flat_axes, spectra.items()):
            style, label = plot_styles[method]
            axis.plot(energy, intensity, style)
            axis.set_xlim(0.0, args.xlim)
            axis.set_title(label)
            axis.grid(alpha=0.25, linewidth=0.5)
        for axis in flat_axes[n_panels:]:
            axis.set_visible(False)
        for axis in axes[-1, :]:
            if axis.get_visible():
                axis.set_xlabel("Energy (eV)")
        for axis in axes[:, 0]:
            if axis.get_visible():
                axis.set_ylabel("Intensity (a.u.)")
        fig.suptitle(f"Absorption Spectrum for {structure_name} @ {args.basis}")
        subplot_figure_name = (
            result_dir
            / f"{data_name}_spectra_subplots_{method_tag}_{args.spectral_convergence}.png"
        )
        fig.tight_layout()
        fig.savefig(subplot_figure_name)
        plt.close(fig)
        print(f"main_total subplot spectra saved in {subplot_figure_name}")


if __name__ == "__main__":
    main()
