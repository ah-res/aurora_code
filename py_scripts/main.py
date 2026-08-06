import argparse
import csv
import json
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path
import time


# Resolve imports and relative data paths against the repository root even when
# this script is launched from another working directory on an HPC node.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

ELECTRONIC_METHODS = {"MKCT-NQS", "MKCT", "FCI"}
ELPH_METHODS = {"MKCT-ELPH", "MKCT-NQS-ELPH"}
ALL_METHODS = ELECTRONIC_METHODS | ELPH_METHODS
DEFAULT_METHODS = tuple(sorted(ELECTRONIC_METHODS))

parser = argparse.ArgumentParser(
    description="Run molecular-data generation, NQS/KPM, FCI, and CF-MKCT."
)
parser.add_argument(
    "--mol-name",
    default="NH3",
    help="Molecule name understood by generate_mol_data (default: NH3).",
)
parser.add_argument(
    "--basis",
    default="sto-3g",
    help="Electronic-structure basis set (default: sto-3g).",
)
parser.add_argument(
    "--periodic-boundary",
    action="store_true",
    help=(
        "Generate a Gamma-point PySCF periodic-cell dataset before running "
        "FCI/MKCT/MKCT-NQS."
    ),
)
parser.add_argument(
    "--pbc-lattice",
    default=None,
    help=(
        "3x3 cell lattice in Angstrom, written as "
        "'a11,a12,a13;a21,a22,a23;a31,a32,a33'. Required with "
        "--periodic-boundary."
    ),
)
parser.add_argument(
    "--pbc-atom",
    default=None,
    help=(
        "Optional PySCF atom specification or path to a text file with one "
        "'Element x y z' atom per line. If omitted, --mol-name supplies the "
        "atoms inside the periodic cell."
    ),
)
parser.add_argument(
    "--pbc-label",
    default=None,
    help="Optional dataset-name suffix distinguishing periodic structures.",
)
parser.add_argument(
    "--pbc-dimension",
    type=int,
    default=3,
    help="PySCF periodic dimension passed to Cell.dimension (default: 3).",
)
parser.add_argument(
    "--active-electrons",
    type=int,
    default=8,
    help="Number of active electrons (default: 8).",
)
parser.add_argument(
    "--active-orbitals",
    type=int,
    default=7,
    help=(
        "STO-3G reference active spatial orbitals; converted automatically "
        "for larger target bases (default: 7)."
    ),
)
parser.add_argument(
    "--methods",
    nargs="+",
    choices=sorted(ALL_METHODS) + ["all"],
    default=list(DEFAULT_METHODS),
    help=(
        "Spectral methods to run. Choices: MKCT-NQS, MKCT, MKCT-ELPH, "
        "MKCT-NQS-ELPH, FCI, or all. Default: FCI MKCT MKCT-NQS. "
        "Use all to include the electron-phonon workflows."
    ),
)
parser.add_argument(
    "--run-label",
    default=None,
    help=(
        "Optional filesystem-safe result subfolder for this run. Use this to "
        "keep spectra, plots, and timing CSVs from parameter sweeps separate."
    ),
)
parser.add_argument(
    "--result-root",
    default="result",
    help="Root directory for saved spectra, plots, and timing CSVs.",
)
parser.add_argument(
    "--phonon-cutoffs",
    default="5",
    help=(
        "Per-mode maximum phonon Fock occupations for MKCT-ELPH. The local "
        "dimension is cutoff + 1. Use an integer for all modes or a "
        "comma-separated list such as 1,1,2 (default: 5)."
    ),
)
parser.add_argument(
    "--elph-encoded-modes",
    action="store_true",
    help=(
        "Build MKCT-NQS-ELPH caches in an encoded local phonon basis. "
        "Without --elph-encoder-file this keeps the lowest encoded levels "
        "from a larger local Fock space."
    ),
)
parser.add_argument(
    "--elph-full-phonon-levels",
    type=int,
    default=None,
    help=(
        "Full local phonon level count used before encoding. This is a direct "
        "dimension, not a cutoff. Required with --elph-encoded-modes unless "
        "--elph-encoder-file is provided."
    ),
)
parser.add_argument(
    "--elph-encoded-phonon-levels",
    type=int,
    default=None,
    help=(
        "Retained local encoded phonon level count. This is a direct "
        "dimension, not a cutoff. Required with --elph-encoded-modes unless "
        "--elph-encoder-file is provided."
    ),
)
parser.add_argument(
    "--elph-encoder-file",
    default=None,
    help=(
        "Optional .npz file for MKCT-NQS-ELPH encoded modes. Use either an "
        "'encoders' array with shape (n_modes, full_levels, encoded_levels) "
        "or keys encoder_0, encoder_1, ..."
    ),
)
parser.add_argument(
    "--optimize-elph-encoders",
    action="store_true",
    help=(
        "Optimize molecular MKCT-NQS-ELPH phonon encoders before exporting "
        "_elph_NQS caches. Requires --elph-encoded-modes."
    ),
)
parser.add_argument(
    "--elph-encoder-macroiterations",
    type=int,
    default=50,
    help=(
        "Maximum molecular ELPH encoder macroiterations before warning if "
        "unconverged (default: 50)."
    ),
)
parser.add_argument(
    "--elph-encoder-dfsane-maxfev",
    type=int,
    default=100,
    help="Maximum DF-SANE residual evaluations per encoder update (default: 100).",
)
parser.add_argument(
    "--elph-encoder-energy-tol",
    type=float,
    default=1e-10,
    help="Energy-change tolerance for molecular ELPH encoder optimization.",
)
parser.add_argument(
    "--elph-encoder-c-tol",
    type=float,
    default=1e-8,
    help="Maximum encoder-change tolerance for molecular ELPH encoder optimization.",
)
parser.add_argument(
    "--elph-encoder-seed",
    type=int,
    default=0,
    help="Random seed for molecular ELPH encoder optimization.",
)
parser.add_argument(
    "--elph-encoder-output",
    default=None,
    help=(
        "Optional .npz destination for optimized molecular ELPH encoders. "
        "Defaults to the molecule dataset directory."
    ),
)
parser.add_argument(
    "--elph-encoder-backend",
    choices=("scipy", "cupy", "auto"),
    default="scipy",
    help=(
        "Backend for exact eigensolves inside molecular encoder optimization. "
        "'cupy' requires cupy/cupyx; 'auto' falls back to SciPy if unavailable."
    ),
)
parser.add_argument(
    "--electron-phonon-couplings",
    default=None,
    help=(
        "Optional .npy file containing the explicit g[i, alpha] coupling matrix "
        "for MKCT-ELPH. If omitted, couplings are calculated with pyscf.eph."
    ),
)
parser.add_argument(
    "--elph-eigsh-tol",
    type=float,
    default=1e-10,
    help="ARPACK tolerance for the MKCT-ELPH ground-state solve (default: 1e-10).",
)
parser.add_argument(
    "--elph-eigsh-maxiter",
    type=int,
    default=1000,
    help=(
        "ARPACK iteration cap for the MKCT-ELPH ground-state solve "
        "(default: 1000)."
    ),
)
parser.add_argument(
    "--elph-mode-hr-cutoff",
    type=float,
    default=0.01,
    help=(
        "Discard at most this fraction of cumulative Huang-Rhys weight for "
        "MKCT-ELPH mode selection (default: 0.01)."
    ),
)
parser.add_argument(
    "--retrain-nqs",
    action="store_true",
    help=(
        "Force NQS training and moment export when an NQS-backed method is "
        "selected. By default existing NQS artifacts are reused, with automatic "
        "training/export fallback when they are missing."
    ),
)
parser.add_argument(
    "--retrain-elph-nqs",
    action="store_true",
    help="Rebuild _elph_NQS caches before MKCT-NQS-ELPH.",
)
parser.add_argument(
    "--elph-nqs-train-epochs",
    type=int,
    default=3000,
    help=(
        "Training epochs for generated ELPH-NQS caches. Zero exports the exact "
        "coupled state; positive values train an ELPH NQS before export."
    ),
)
parser.add_argument(
    "--elph-nqs-mixed",
    action="store_true",
    help="Use the mixed-radix ELPH NQS when generating MKCT-NQS-ELPH caches.",
)
parser.add_argument(
    "--elph-nqs-qubit-phonons",
    action="store_true",
    help="Use binary phonon labels for ELPH-NQS training.",
)
parser.add_argument(
    "--elph-nqs-backend",
    choices=("enumerated", "vmc"),
    default="enumerated",
    help=(
        "ELPH-NQS training backend. 'enumerated' evaluates every coupled basis "
        "state; 'vmc' uses sampled local-energy training with phonon qubits."
    ),
)
parser.add_argument(
    "--elph-nqs-hidden-size",
    type=int,
    default=16,
    help="Hidden width for autoregressive ELPH NQS cache generation.",
)
parser.add_argument(
    "--elph-nqs-lr",
    type=float,
    default=0.005,
    help="Learning rate for generated ELPH-NQS caches.",
)
parser.add_argument(
    "--elph-nqs-seed",
    type=int,
    default=0,
    help="Random seed for generated ELPH-NQS caches.",
)
parser.add_argument(
    "--elph-nqs-max-enumerated-dim",
    "--elph-nqs-max-dense-dim",
    dest="elph_nqs_max_enumerated_dim",
    type=int,
    default=200000,
    help=(
        "Maximum coupled Hilbert dimension allowed for exact-enumerated "
        "ELPH NQS training. The trainer uses sparse Hamiltonian matvecs but "
        "still evaluates the NQS on every basis state each step. Use "
        "--elph-nqs-train-epochs 0 for sparse exact cache export."
    ),
)
parser.add_argument(
    "--elph-nqs-vmc-samples",
    type=int,
    default=10000,
    help="Initial number of ELPH VMC samples per epoch.",
)
parser.add_argument(
    "--elph-nqs-vmc-samples-max",
    type=int,
    default=1000000,
    help="Maximum ELPH VMC samples per epoch after adaptive increases.",
)
parser.add_argument(
    "--elph-nqs-vmc-unique-min",
    type=int,
    default=100,
    help="Minimum unique ELPH VMC samples before increasing sample count.",
)
parser.add_argument(
    "--elph-nqs-vmc-unique-max",
    type=int,
    default=10000,
    help="Maximum unique ELPH VMC samples before decreasing sample count.",
)
parser.add_argument(
    "--elph-nqs-vmc-output-freq",
    type=int,
    default=50,
    help="Epoch interval for ELPH VMC optimizer progress output.",
)
parser.add_argument(
    "--elph-nqs-vmc-max-export-dim",
    type=int,
    default=200000,
    help="Maximum full restricted ELPH qubit dimension allowed for MKCT export.",
)
parser.add_argument(
    "--initialize-elph-from-electronic-nqs",
    action="store_true",
    help=(
        "Warm-start MKCT-NQS-ELPH from the exported electronic NQS state "
        "lifted into the phonon vacuum."
    ),
)
parser.add_argument(
    "--elph-nqs-init-epochs",
    type=int,
    default=None,
    help=(
        "Supervised warm-start epochs for mixed-radix ELPH NQS training. "
        "Defaults to 100 when --initialize-elph-from-electronic-nqs is set, "
        "otherwise 0."
    ),
)
parser.add_argument(
    "--molecule-aware-nqs",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Apply active-sector-size sampling defaults to the normal direct NQS "
        "Adam training/export path."
    ),
)
parser.add_argument(
    "--nqs-n-samps",
    type=int,
    default=None,
    help=(
        "Direct NQS samples per batch. With --molecule-aware-nqs, defaults to "
        "a value derived from the active-sector size."
    ),
)
parser.add_argument(
    "--nqs-n-samps-max",
    type=int,
    default=None,
    help=(
        "Direct NQS maximum samples per batch. With --molecule-aware-nqs, "
        "defaults to a value derived from the active-sector size."
    ),
)
parser.add_argument(
    "--nqs-n-unq-samps-min",
    type=int,
    default=None,
    help=(
        "Direct NQS minimum unique samples per batch. With --molecule-aware-nqs, "
        "defaults to a value derived from the active-sector size."
    ),
)
parser.add_argument(
    "--nqs-n-unq-samps-max",
    type=int,
    default=None,
    help=(
        "Direct NQS maximum unique samples per batch. With --molecule-aware-nqs, "
        "defaults to a value derived from the active-sector size."
    ),
)
parser.add_argument(
    "--nqs-output-freq",
    type=int,
    default=None,
    help=(
        "Direct NQS output frequency. With --molecule-aware-nqs, defaults to "
        "1000 for comparison runs."
    ),
)
parser.add_argument(
    "--nqs-lr-lut",
    type=float,
    default=None,
    help=(
        "Direct NQS LUT learning rate. With --molecule-aware-nqs, defaults to "
        "0.001."
    ),
)
parser.add_argument(
    "--spectral-convergence",
    type=float,
    default=0.001
)
args = parser.parse_args()

import matplotlib.pyplot as plt
import numpy as np

from aurora_mkct import (
    active_space_tag,
    basis_tag,
    generate_mol_data,
    nqs_artifact_name,
    nqs_tagged_stem,
)
from aurora_mkct import FCI_AS, MKCT_AS, MKCT_NQS_ELPH_AS, get_spe
from aurora_mkct.elph import (
    calculate_pyscf_eph_couplings_and_frequencies,
    identity_phonon_encoders,
    load_active_space_states,
    load_electronic_hamiltonian,
    optimize_molecular_phonon_encoders,
    save_molecular_phonon_encoder_result,
    select_huang_rhys_modes_for_couplings,
)
from py_scripts.nevergrad_nqs_search import resolve_sampling_defaults


# Command-line defaults preserve the original NH3/STO-3G (8e, 7o) workflow.
mol_name = args.mol_name
basis = args.basis
active_electrons = args.active_electrons
active_orbitals = args.active_orbitals
convergence_tol = args.spectral_convergence
selected_methods = set(args.methods)
if "all" in selected_methods:
    selected_methods = set(ALL_METHODS)
if args.initialize_elph_from_electronic_nqs and "MKCT-NQS-ELPH" not in selected_methods:
    raise ValueError(
        "--initialize-elph-from-electronic-nqs requires MKCT-NQS-ELPH."
    )
if args.elph_encoded_modes and "MKCT-NQS-ELPH" not in selected_methods:
    raise ValueError("--elph-encoded-modes requires MKCT-NQS-ELPH.")
if args.optimize_elph_encoders and not args.elph_encoded_modes:
    raise ValueError("--optimize-elph-encoders requires --elph-encoded-modes.")
if (
    args.elph_nqs_mixed
    and args.elph_nqs_qubit_phonons
    and args.elph_nqs_train_epochs > 0
):
    raise ValueError(
        "Choose either --elph-nqs-mixed or --elph-nqs-qubit-phonons."
    )
if args.elph_nqs_backend == "vmc":
    if args.elph_nqs_mixed:
        raise ValueError("--elph-nqs-backend vmc is incompatible with mixed-radix NQS.")
    if not args.elph_nqs_qubit_phonons:
        print(
            "ELPH VMC backend selected; enabling --elph-nqs-qubit-phonons.",
            flush=True,
        )
        args.elph_nqs_qubit_phonons = True
elph_nqs_init_epochs = (
    100
    if args.elph_nqs_init_epochs is None and args.initialize_elph_from_electronic_nqs
    else (0 if args.elph_nqs_init_epochs is None else args.elph_nqs_init_epochs)
)
nqs_required = bool(
    selected_methods & {"MKCT-NQS"} or args.initialize_elph_from_electronic_nqs
)
# Select "pyscf" for a Psi4-independent generation path or "psi4" for the
# retained historical backend.
electronic_structure_backend = "pyscf"
# Select "cpu" for NumPy, "torch_cpu" for the testable Torch backend, or
# "cuda" for the Torch GPU correlation-moment recurrence.
device = "cuda"
SAVE_SPECTRAL_DATA = True


def parse_pbc_lattice(value):
    if value is None:
        return None
    rows = [
        [float(component.strip()) for component in row.split(",")]
        for row in str(value).split(";")
    ]
    lattice = np.asarray(rows, dtype=float)
    if lattice.shape != (3, 3):
        raise ValueError(
            "--pbc-lattice must contain three comma-separated rows separated "
            "by semicolons."
        )
    return lattice


def parse_pbc_atom(value):
    if value is None:
        return None
    candidate = Path(value)
    text = candidate.read_text() if candidate.is_file() else str(value)
    geometry = []
    for raw_line in text.replace(";", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(
                "--pbc-atom entries must be 'Element x y z', separated by "
                "semicolons or new lines."
            )
        geometry.append((
            fields[0],
            [float(fields[1]), float(fields[2]), float(fields[3])],
        ))
    if not geometry:
        raise ValueError("--pbc-atom did not contain any atoms.")
    return geometry


pbc_lattice = parse_pbc_lattice(args.pbc_lattice)
pbc_geometry = parse_pbc_atom(args.pbc_atom)
if args.periodic_boundary:
    if pbc_lattice is None:
        raise ValueError("--pbc-lattice is required with --periodic-boundary.")
    if selected_methods & {"MKCT-ELPH", "MKCT-NQS-ELPH"}:
        raise NotImplementedError(
            "MKCT-ELPH workflows are not implemented for PBC datasets."
        )
    print(
        "Periodic boundary enabled: PySCF Gamma-point cell, "
        f"dimension={args.pbc_dimension}."
    )


def write_spectrum_csv(path, energy, intensity):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        for row in zip(energy, intensity):
            writer.writerow(row)


def write_timings_csv(path, timings):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["stage", "seconds"])
        for stage, elapsed in timings.items():
            writer.writerow([stage, f"{elapsed:.9f}"])


def run_label_tag(label):
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label)).strip("._-")
    if not tag:
        raise ValueError("--run-label must contain a letter or digit.")
    return tag


def spectrum_difference(reference_energy, reference_intensity, energy, intensity):
    reference_on_grid = np.interp(energy, reference_energy, reference_intensity)
    delta = intensity - reference_on_grid
    return {
        "max_abs": float(np.max(np.abs(delta))),
        "mae": float(np.mean(np.abs(delta))),
        "rms": float(np.sqrt(np.mean(delta ** 2))),
    }


def existing_nqs_artifact(dataset_dir, data_name, suffix):
    path = dataset_dir / nqs_artifact_name(data_name, suffix)
    if path.is_file():
        return path
    legacy_path = dataset_dir / f"{data_name}_NN_{suffix}"
    if legacy_path.is_file():
        return legacy_path
    return path


def nqs_artifact_exists(dataset_dir, data_name, suffix):
    return existing_nqs_artifact(dataset_dir, data_name, suffix).is_file()


def required_nqs_artifacts(methods, include_state=False):
    suffixes = {"e_gs_HSC_NOM.npy", "ham_sp.pkl"}
    if "MKCT-NQS" in methods or include_state:
        suffixes.update({"dip_sp_XYZ.pkl", "psi0.npy"})
    return suffixes


def load_pickle(path):
    with open(path, "rb") as file:
        return pickle.load(file)


def load_electron_phonon_couplings(path):
    if path is None:
        return None
    couplings = np.load(path)
    if couplings.ndim != 2:
        raise ValueError("electron-phonon couplings must be a 2D array.")
    return couplings


def torch_nqs_subprocess_env():
    """Keep JAX/XLA off the GPU for Torch NQS subprocesses."""
    env = os.environ.copy()
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.05")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def load_elph_phonon_encoders(path, n_modes):
    with np.load(path) as archive:
        if "encoders" in archive:
            encoders = np.asarray(archive["encoders"], dtype=np.complex128).copy()
            if encoders.ndim != 3:
                raise ValueError(
                    "'encoders' must have shape (n_modes, full, encoded)."
                )
            if encoders.shape[0] != n_modes:
                raise ValueError(
                    f"Expected {n_modes} encoders, found {encoders.shape[0]}."
                )
            return tuple(encoders[mode_index] for mode_index in range(n_modes))

        loaded = []
        for mode_index in range(n_modes):
            key = f"encoder_{mode_index}"
            if key not in archive:
                raise ValueError(
                    "Encoder file must contain either 'encoders' or keys "
                    f"encoder_0 through encoder_{n_modes - 1}."
                )
            loaded.append(np.asarray(archive[key], dtype=np.complex128).copy())
    return tuple(loaded)


def load_encoder_metadata(path):
    metadata = {}
    with np.load(path) as archive:
        for key in (
            "backend",
            "converged",
            "n_macroiterations",
            "max_macroiterations",
            "final_energy_change",
            "final_c_change",
            "final_residual",
        ):
            if key in archive:
                metadata[key] = archive[key].item()
    return metadata


def optimize_elph_encoders_subprocess(data_name, couplings, frequencies, output_path):
    input_dir = Path(output_path).parent
    input_dir.mkdir(parents=True, exist_ok=True)
    couplings_path = input_dir / f"{Path(output_path).stem}_couplings.npy"
    frequencies_path = input_dir / f"{Path(output_path).stem}_frequencies.npy"
    np.save(couplings_path, np.asarray(couplings, dtype=float))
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
        str(args.elph_full_phonon_levels),
        "--encoded-levels",
        str(args.elph_encoded_phonon_levels),
        "--output",
        str(output_path),
        "--macroiterations",
        str(args.elph_encoder_macroiterations),
        "--energy-tol",
        str(args.elph_encoder_energy_tol),
        "--c-tol",
        str(args.elph_encoder_c_tol),
        "--dfsane-maxfev",
        str(args.elph_encoder_dfsane_maxfev),
        "--seed",
        str(args.elph_encoder_seed),
        "--backend",
        args.elph_encoder_backend,
        "--molecule-root",
        "molecules",
    ]
    if args.elph_encoder_file is not None:
        command.extend(["--initial-encoder-file", args.elph_encoder_file])
    print(
        "Running molecular ELPH encoder optimization in an isolated subprocess "
        "so CUDA context memory is released before Torch NQS training."
    )
    subprocess.run(command, check=True)


def prepare_elph_phonon_encoders(n_modes):
    if not args.elph_encoded_modes:
        return None
    if args.optimize_elph_encoders:
        if (
            args.elph_full_phonon_levels is None
            or args.elph_encoded_phonon_levels is None
        ):
            raise ValueError(
                "--elph-full-phonon-levels and --elph-encoded-phonon-levels "
                "are required with --optimize-elph-encoders."
            )
        return None
    if args.elph_encoder_file is not None:
        encoders = load_elph_phonon_encoders(args.elph_encoder_file, n_modes)
    else:
        if (
            args.elph_full_phonon_levels is None
            or args.elph_encoded_phonon_levels is None
        ):
            raise ValueError(
                "--elph-full-phonon-levels and --elph-encoded-phonon-levels "
                "are required when --elph-encoded-modes is used without an "
                "encoder file."
            )
        encoders = identity_phonon_encoders(
            n_modes,
            args.elph_full_phonon_levels,
            args.elph_encoded_phonon_levels,
        )
    print(
        "MKCT-NQS-ELPH encoded phonon modes enabled: "
        + ", ".join(
            f"mode {index}: full={np.asarray(encoder).shape[0]}, "
            f"encoded={np.asarray(encoder).shape[1]}"
            for index, encoder in enumerate(encoders)
        )
    )
    return encoders


def optimize_elph_phonon_encoders(data_name, couplings, frequencies):
    output_path = (
        Path(args.elph_encoder_output)
        if args.elph_encoder_output is not None
        else Path("molecules")
        / data_name
        / (
            f"{data_name}_elph_encoders_f{args.elph_full_phonon_levels}"
            f"_r{args.elph_encoded_phonon_levels}.npz"
        )
    )
    if args.elph_encoder_backend in {"cupy", "auto"}:
        optimize_elph_encoders_subprocess(data_name, couplings, frequencies, output_path)
        encoders = load_elph_phonon_encoders(output_path, couplings.shape[1])
        metadata = load_encoder_metadata(output_path)
        print(
            "Molecular ELPH encoder subprocess exited; CUDA context memory "
            "should be released before Torch NQS training."
        )
        print(
            "Saved optimized molecular ELPH encoders: "
            f"{output_path}; history: {output_path.with_suffix('.csv')}; "
            f"plot: {output_path.with_suffix('.png')}; "
            f"backend={metadata.get('backend', args.elph_encoder_backend)}; "
            f"converged={metadata['converged']}; "
            f"macroiterations={metadata['n_macroiterations']}/"
            f"{metadata['max_macroiterations']}."
        )
        return encoders

    initial_encoders = None
    if args.elph_encoder_file is not None:
        initial_encoders = load_elph_phonon_encoders(
            args.elph_encoder_file, couplings.shape[1]
        )
    electronic_hamiltonian = load_electronic_hamiltonian(data_name)
    states = load_active_space_states(data_name)
    result = optimize_molecular_phonon_encoders(
        electronic_hamiltonian,
        states,
        couplings,
        frequencies,
        args.elph_full_phonon_levels,
        args.elph_encoded_phonon_levels,
        initial_encoders=initial_encoders,
        macroiterations=args.elph_encoder_macroiterations,
        energy_tol=args.elph_encoder_energy_tol,
        c_tol=args.elph_encoder_c_tol,
        dfsane_maxfev=args.elph_encoder_dfsane_maxfev,
        seed=args.elph_encoder_seed,
        backend=args.elph_encoder_backend,
    )
    encoder_path, history_path, plot_path = save_molecular_phonon_encoder_result(
        output_path, result
    )
    print(
        "Saved optimized molecular ELPH encoders: "
        f"{encoder_path}; history: {history_path}; plot: {plot_path}; "
        f"backend={result['backend']}; "
        f"converged={result['converged']}; "
        f"macroiterations={result['n_macroiterations']}/"
        f"{result['max_macroiterations']}."
    )
    encoders = result["encoders"]
    del result, electronic_hamiltonian, states
    return encoders


def prepare_mkct_elph_modes(data_name):
    calculated_couplings, frequencies_hartree = (
        calculate_pyscf_eph_couplings_and_frequencies(data_name)
    )
    explicit_couplings = load_electron_phonon_couplings(
        args.electron_phonon_couplings
    )
    couplings = calculated_couplings if explicit_couplings is None else explicit_couplings
    if couplings.shape[1] != frequencies_hartree.size:
        raise ValueError(
            "Explicit electron-phonon couplings must include one column per "
            "PySCF vibrational mode when Huang-Rhys mode filtering is enabled."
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
        "MKCT-ELPH Huang-Rhys mode filter: "
        f"selected {selected_modes.size}/{frequencies_hartree.size} modes."
    )
    selected_set = set(selected_modes.tolist())
    for mode_index, s_value in enumerate(s_all):
        status = "keep" if mode_index in selected_set else "drop"
        print(
            f"  mode {mode_index}: omega={frequencies_hartree[mode_index]:.8e} Eh, "
            f"g_rms={mode_g[mode_index]:.8e} Eh, S={s_value:.8e}, {status}"
        )
    filtered_frequencies = frequencies_hartree[selected_modes]
    return filtered_couplings, filtered_frequencies, filtered_cutoffs

data_name = generate_mol_data(
    mol_name,
    basis=basis,
    use_cache=False,
    active_electrons=active_electrons,
    active_orbitals=active_orbitals,
    backend=electronic_structure_backend,
    run_ccsd=False,
    run_ccsd_t=not args.periodic_boundary,
    periodic_boundary=args.periodic_boundary,
    pbc_lattice=pbc_lattice,
    pbc_geometry=pbc_geometry,
    pbc_label=args.pbc_label,
    pbc_dimension=args.pbc_dimension,
)
active_space_metadata_path = (
    Path("molecules") / data_name / f"{data_name}_active_space.json"
)
with open(active_space_metadata_path) as metadata_file:
    active_space_metadata = json.load(metadata_file)
structure_name = active_space_metadata.get("structure_name", mol_name)
resolved_active_electrons = int(active_space_metadata["active_electrons"])
resolved_active_orbitals = len(active_space_metadata["active_orbitals"])
sector_dimension = int(active_space_metadata["sector_dimension"])
if (
    resolved_active_electrons != active_electrons
    or resolved_active_orbitals != active_orbitals
):
    print(
        "Resolved active space: "
        f"{active_electrons}e/{active_orbitals}o reference label -> "
        f"{resolved_active_electrons}e/{resolved_active_orbitals}o "
        f"for {basis}."
    )

n_layer = 1
n_hid = 64
n_layer_phase = 1
n_hid_phase = 128
n_train = 3000
s = 111

o = "./data/" + data_name
m = "./molecules/" + data_name

direct_nqs_sampling = resolve_sampling_defaults(
    sector_dimension,
    n_samps=args.nqs_n_samps,
    n_samps_max=args.nqs_n_samps_max,
    n_unq_samps_min=args.nqs_n_unq_samps_min,
    n_unq_samps_max=args.nqs_n_unq_samps_max,
)

arc_command = [
    "-o", o,
    "-m", m,"-single_phase",
    "-n", "1",    
    "-output_freq", "25",
    "-save_freq", "-1",]

nn_command = [
    "-n_layer", f"{n_layer}",
    "-n_hid", f"{n_hid}",
    "-n_layer_phase", f"{n_layer_phase}",
    "-n_hid_phase", f"{n_hid_phase}",
    "-lr", "0.001",
    "-s", f"{s}",
    "-n_train", f"{n_train}"]

direct_nqs_sampling_command = []
if args.molecule_aware_nqs:
    direct_nqs_sampling_command = [
        "-n_samps", str(direct_nqs_sampling["n_samps"]),
        "-n_samps_max", str(direct_nqs_sampling["n_samps_max"]),
        "-n_unq_samps_min", str(direct_nqs_sampling["n_unq_samps_min"]),
        "-n_unq_samps_max", str(direct_nqs_sampling["n_unq_samps_max"]),
        "-output_freq", str(1000 if args.nqs_output_freq is None else args.nqs_output_freq),
        "-lr_lut", str(0.001 if args.nqs_lr_lut is None else args.nqs_lr_lut),
    ]

nqs_command = [
    sys.executable, "-u", "-m", "aurora_mkct.nqs.run",
    "-device", device,
    # "-c",
    ] + arc_command + direct_nqs_sampling_command + nn_command

workflow_timings = {}
electronic_nqs_initial_state = None
mkct_nqs_elph_info = None

if nqs_required:
    run_tag = (
        f"{basis_tag(basis)}_"
        f"{active_space_tag(resolved_active_electrons, resolved_active_orbitals)}"
    )
    checkpoint = Path(o) / f"{nqs_tagged_stem(f'energy_optimizer_{run_tag}')}.pth"
    legacy_checkpoint = Path(o) / f"energy_optimizer_{run_tag}.pth"
    if not checkpoint.is_file() and legacy_checkpoint.is_file():
        checkpoint = legacy_checkpoint
    dataset_dir = Path("molecules") / data_name
    required_artifacts = required_nqs_artifacts(
        selected_methods,
        include_state=args.initialize_elph_from_electronic_nqs,
    )
    artifacts_ready = all(
        nqs_artifact_exists(dataset_dir, data_name, suffix)
        for suffix in required_artifacts
    )

    train_nqs = args.retrain_nqs or not checkpoint.is_file()
    if args.molecule_aware_nqs:
        print(
            "Direct NQS molecule-aware hyperparameters enabled: "
            f"n_samps={direct_nqs_sampling['n_samps']}, "
            f"n_samps_max={direct_nqs_sampling['n_samps_max']}, "
            f"n_unq_samps_min={direct_nqs_sampling['n_unq_samps_min']}, "
            f"n_unq_samps_max={direct_nqs_sampling['n_unq_samps_max']}, "
            f"output_freq={1000 if args.nqs_output_freq is None else args.nqs_output_freq}, "
            f"lr_lut={0.001 if args.nqs_lr_lut is None else args.nqs_lr_lut}"
        )
    if train_nqs:
        reason = "requested" if args.retrain_nqs else "missing checkpoint"
        print(f"Running NQS training ({reason}).")
        start = time.perf_counter()
        nqs = subprocess.run(nqs_command, check=True, env=torch_nqs_subprocess_env())
        workflow_timings["NQS training"] = time.perf_counter() - start
        print(f"NQS training time: {workflow_timings['NQS training']:.3f} s")

        time.sleep(1)
        checkpoint = Path(o) / f"{nqs_tagged_stem(f'energy_optimizer_{run_tag}')}.pth"
        if not checkpoint.is_file() and legacy_checkpoint.is_file():
            checkpoint = legacy_checkpoint
    else:
        print(f"Using existing NQS checkpoint: {checkpoint}")

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing {checkpoint}. Run the NQS training cell successfully before KPM."
        )

    kpm_command = [
        sys.executable,
        "-u",
        "-m",
        "aurora_mkct.nqs.run_moments",
        "-c",
        "-NOM",
        "0",
        "-device",
        device,
    ] + arc_command + direct_nqs_sampling_command + nn_command

    export_nqs = args.retrain_nqs or not artifacts_ready
    if export_nqs:
        reason = "requested" if args.retrain_nqs else "missing NQS artifacts"
        print(f"Running NQS moment/export ({reason}).")
        start = time.perf_counter()
        kpm = subprocess.run(kpm_command, check=True, env=torch_nqs_subprocess_env())
        workflow_timings["NQS moment export"] = time.perf_counter() - start
        print(
            "NQS moment/export time: "
            f"{workflow_timings['NQS moment export']:.3f} s"
        )
    else:
        artifact_list = ", ".join(sorted(required_artifacts))
        print(f"Using existing NQS artifacts: {artifact_list}")

    missing_artifacts = [
        suffix for suffix in sorted(required_artifacts)
        if not nqs_artifact_exists(dataset_dir, data_name, suffix)
    ]
    if missing_artifacts:
        raise FileNotFoundError(
            "Missing required NQS artifacts after training/export: "
            + ", ".join(missing_artifacts)
        )
    if args.initialize_elph_from_electronic_nqs:
        state_path = existing_nqs_artifact(dataset_dir, data_name, "psi0.npy")
        electronic_nqs_initial_state = np.load(state_path)
        print(
            "Loaded electronic NQS state for ELPH warm-start: "
            f"{state_path}"
        )

spectral_timings = {}
spectra = {}

# Measure only spectrum production; molecular generation and NQS training are
# separate workflow stages and are not included in these method benchmarks.

if "FCI" in selected_methods:
    start = time.perf_counter()
    spectra["FCI"] = FCI_AS(data_name, SAVE=False)
    spectral_timings["FCI"] = time.perf_counter() - start
    print(f"FCI spectrum production time: {spectral_timings['FCI']:.3f} s")

if "MKCT" in selected_methods:
    start = time.perf_counter()
    spectra["MKCT"] = MKCT_AS(
        data_name,
        XLIM=50,
        SAVE=False,
        use_nqs=False,
        cutoff_tolerance=convergence_tol
    )
    spectral_timings["MKCT"] = time.perf_counter() - start
    print(f"MKCT spectrum production time: {spectral_timings['MKCT']:.3f} s")

if "MKCT-ELPH" in selected_methods:
    electron_phonon_couplings, electron_phonon_frequencies, phonon_cutoffs = (
        prepare_mkct_elph_modes(data_name)
    )
    start = time.perf_counter()
    energy, intensity, mkct_elph_info = MKCT_AS(
        data_name,
        XLIM=50,
        SAVE=False,
        use_nqs=False,
        electron_phonon_coupling=True,
        electron_phonon_couplings=electron_phonon_couplings,
        electron_phonon_frequencies=electron_phonon_frequencies,
        phonon_cutoffs=phonon_cutoffs,
        elph_eigsh_tol=args.elph_eigsh_tol,
        elph_eigsh_maxiter=args.elph_eigsh_maxiter,
        N_cutoff=None,
        cutoff_tolerance=convergence_tol,
        return_info=True,
    )
    spectra["MKCT-ELPH"] = (energy, intensity)
    spectral_timings["MKCT-ELPH"] = time.perf_counter() - start
    print(f"MKCT-ELPH N_cutoff/moments used: {mkct_elph_info['N_cutoff']}")
    print(
        "MKCT-ELPH spectrum production time: "
        f"{spectral_timings['MKCT-ELPH']:.3f} s"
    )

if "MKCT-NQS-ELPH" in selected_methods:
    electron_phonon_couplings, electron_phonon_frequencies, phonon_cutoffs = (
        prepare_mkct_elph_modes(data_name)
    )
    encoder_prepare_start = time.perf_counter()
    elph_phonon_encoders = (
        optimize_elph_phonon_encoders(
            data_name,
            electron_phonon_couplings,
            electron_phonon_frequencies,
        )
        if args.optimize_elph_encoders
        else prepare_elph_phonon_encoders(electron_phonon_couplings.shape[1])
    )
    elph_encoder_prepare_elapsed = time.perf_counter() - encoder_prepare_start
    workflow_timings[
        "MKCT-NQS-ELPH encoder preparation"
    ] = elph_encoder_prepare_elapsed
    print(
        "MKCT-NQS-ELPH encoder preparation time: "
        f"{elph_encoder_prepare_elapsed:.3f} s"
    )

    start = time.perf_counter()
    energy, intensity, mkct_nqs_elph_info = MKCT_NQS_ELPH_AS(
        data_name,
        XLIM=50,
        SAVE=False,
        path_root="./molecules",
        electron_phonon_couplings=electron_phonon_couplings,
        electron_phonon_frequencies=electron_phonon_frequencies,
        phonon_cutoffs=phonon_cutoffs,
        export_if_missing=True,
        overwrite_elph_nqs=(
            args.retrain_elph_nqs or args.initialize_elph_from_electronic_nqs
            or args.elph_encoded_modes or args.elph_nqs_qubit_phonons
        ),
        elph_nqs_train_epochs=args.elph_nqs_train_epochs,
        elph_nqs_lr=args.elph_nqs_lr,
        elph_nqs_seed=args.elph_nqs_seed,
        elph_nqs_mixed=args.elph_nqs_mixed,
        elph_nqs_hidden_size=(args.elph_nqs_hidden_size,),
        elph_nqs_max_dense_dimension=args.elph_nqs_max_enumerated_dim,
        elph_nqs_initial_state=electronic_nqs_initial_state,
        elph_nqs_init_epochs=elph_nqs_init_epochs,
        elph_phonon_encoders=elph_phonon_encoders,
        elph_nqs_qubit_phonons=args.elph_nqs_qubit_phonons,
        elph_nqs_backend=args.elph_nqs_backend,
        elph_vmc_n_samples=args.elph_nqs_vmc_samples,
        elph_vmc_n_samples_max=args.elph_nqs_vmc_samples_max,
        elph_vmc_n_unq_samples_min=args.elph_nqs_vmc_unique_min,
        elph_vmc_n_unq_samples_max=args.elph_nqs_vmc_unique_max,
        elph_vmc_output_freq=args.elph_nqs_vmc_output_freq,
        elph_vmc_max_export_dimension=args.elph_nqs_vmc_max_export_dim,
        N_cutoff=None,
        cutoff_tolerance=convergence_tol,
        return_info=True,
    )
    mkct_nqs_elph_elapsed = time.perf_counter() - start
    elph_export_elapsed = mkct_nqs_elph_info.get("elph_nqs_export_elapsed_s", 0.0)
    elph_encoding_elapsed = mkct_nqs_elph_info.get(
        "elph_nqs_encoding_elapsed_s", 0.0
    )
    elph_training_elapsed = mkct_nqs_elph_info.get(
        "elph_nqs_training_elapsed_s", 0.0
    )
    workflow_timings["MKCT-NQS-ELPH encoding"] = elph_encoding_elapsed
    workflow_timings["MKCT-NQS-ELPH cache export"] = elph_export_elapsed
    workflow_timings["MKCT-NQS-ELPH NQS training"] = elph_training_elapsed
    spectra["MKCT-NQS-ELPH"] = (energy, intensity)
    spectral_timings["MKCT-NQS-ELPH"] = max(
        0.0, mkct_nqs_elph_elapsed - elph_export_elapsed
    )
    print(f"MKCT-NQS-ELPH N_cutoff/moments used: {mkct_nqs_elph_info['N_cutoff']}")
    print(
        "MKCT-NQS-ELPH encoding stage time: "
        f"{elph_encoding_elapsed:.3f} s"
    )
    print(
        "MKCT-NQS-ELPH cache export time: "
        f"{elph_export_elapsed:.3f} s"
    )
    print(
        "MKCT-NQS-ELPH NQS training time: "
        f"{elph_training_elapsed:.3f} s"
    )
    print(
        "MKCT-NQS-ELPH spectrum production time: "
        f"{spectral_timings['MKCT-NQS-ELPH']:.3f} s"
    )

if "MKCT-NQS" in selected_methods:
    start = time.perf_counter()
    spectra["MKCT-NQS"] = MKCT_AS(
        data_name,
        XLIM=50,
        SAVE=False,
        use_nqs=True,
        cutoff_tolerance=convergence_tol
    )
    spectral_timings["MKCT-NQS"] = time.perf_counter() - start
    print(
        "MKCT-NQS spectrum production time: "
        f"{spectral_timings['MKCT-NQS']:.3f} s"
    )

print("Spectrum production benchmark:")
for method, elapsed in spectral_timings.items():
    print(f"  {method:8s}: {elapsed:.3f} s")
print(f"  {'Total':8s}: {sum(spectral_timings.values()):.3f} s")

print("Workflow benchmark:")
for stage, elapsed in workflow_timings.items():
    print(f"  {stage:18s}: {elapsed:.3f} s")
print(f"  {'Spectrum total':18s}: {sum(spectral_timings.values()):.3f} s")

mkct_nqs_difference = None
if {"MKCT", "MKCT-NQS"}.issubset(spectra):
    mkct_nqs_difference = spectrum_difference(
        spectra["MKCT"][0],
        spectra["MKCT"][1],
        spectra["MKCT-NQS"][0],
        spectra["MKCT-NQS"][1],
    )
    print("MKCT vs MKCT-NQS intensity difference:")
    for key, value in mkct_nqs_difference.items():
        print(f"  {key:8s}: {value:.6e}")

result_dir = Path(args.result_root) / data_name
if args.run_label is not None:
    result_dir = result_dir / run_label_tag(args.run_label)
result_dir.mkdir(parents=True, exist_ok=True)
print(f"Run result directory: {result_dir}")

method_result_variants = {}
if "MKCT-NQS-ELPH" in spectra and mkct_nqs_elph_info is not None:
    variant = mkct_nqs_elph_info.get("elph_nqs_result_variant")
    if variant is not None:
        method_result_variants["MKCT-NQS-ELPH"] = variant

method_filename_tags = {
    "FCI": "FCI",
    "MKCT": "MKCT",
    "MKCT-ELPH": "MKCT_ELPH",
    "MKCT-NQS-ELPH": "MKCT_NQS_ELPH",
    "MKCT-NQS": "MKCT_NQS",
}

def result_filename_tag(method):
    tag = method_filename_tags[method]
    variant = method_result_variants.get(method)
    return f"{tag}_{variant}" if variant is not None else tag


run_result_variant = "_".join(
    variant for method, variant in method_result_variants.items() if method in spectra
)

if SAVE_SPECTRAL_DATA:
    for method, (energy, intensity) in spectra.items():
        tag = result_filename_tag(method)
        write_spectrum_csv(
            result_dir / f"{data_name}_spectral_{tag}_{convergence_tol}.csv",
            energy,
            intensity,
        )
    timings_suffix = (
        f"{run_result_variant}_{convergence_tol}"
        if run_result_variant
        else str(convergence_tol)
    )
    timings_path = result_dir / f"{data_name}_workflow_timings_{timings_suffix}.csv"
    write_timings_csv(timings_path, {
        **workflow_timings,
        **spectral_timings,
    })
    if mkct_nqs_difference is not None:
        with open(result_dir / f"{data_name}_mkct_nqs_comparison_{convergence_tol}.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["metric", "value"])
            for metric, value in mkct_nqs_difference.items():
                writer.writerow([metric, f"{value:.12e}"])

plot_styles = {
    "FCI": ("--", "FCI"),
    "MKCT": (":", "MKCT"),
    "MKCT-ELPH": ("-", "MKCT-ELPH"),
    "MKCT-NQS-ELPH": ("--", "MKCT-NQS-ELPH"),
    "MKCT-NQS": ("-.", "MKCT-NQS"),
}

if spectra:
    plt.figure(dpi=350)
    for method, (energy, intensity) in spectra.items():
        style, label = plot_styles[method]
        plt.plot(energy, intensity, style, label=label)
    plt.xlim(0,50)
    plt.legend()
    plt.title(f"Absorption Spectrum for {structure_name} @ {basis}")
    plt.xlabel("Energy (eV)")
    plt.ylabel("Intensity (a.u.)")
    method_tag = "_".join(result_filename_tag(method) for method in spectra)
    figure_name = result_dir / f"{data_name}_spectra_{method_tag}_{convergence_tol}.png"
    plt.savefig(figure_name)
    print(f"Selected spectra saved in {figure_name}")

if {"MKCT", "MKCT-NQS"}.issubset(spectra):
    plt.figure(dpi=350)
    plt.plot(spectra["MKCT"][0], spectra["MKCT"][1], label='MKCT')
    plt.plot(
        spectra["MKCT-NQS"][0],
        spectra["MKCT-NQS"][1],
        '--',
        label='MKCT-NQS',
    )
    plt.xlim(0,50)
    plt.legend()
    plt.title(f"MKCT NQS Comparison for {structure_name} @ {basis}")
    plt.xlabel("Energy (eV)")
    plt.ylabel("Intensity (a.u.)")
    mkct_figure_name = result_dir / f"{data_name}_mkct_vs_nqs_mkct_tol_{convergence_tol}.png"
    plt.savefig(mkct_figure_name)
    print(f"MKCT comparison plot saved in {mkct_figure_name} - TERMINATED!")
