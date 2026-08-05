import argparse
import csv
import json
import os
import pickle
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
    choices=["MKCT-NQS", "MKCT", "MKCT-ELPH", "FCI", "all"],
    default=["all"],
    help=(
        "Spectral methods to run. Choices: MKCT-NQS, MKCT, MKCT-ELPH, "
        "FCI, or all. Default: all."
    ),
)
parser.add_argument(
    "--phonon-cutoffs",
    default="1",
    help=(
        "Per-mode phonon Fock cutoffs for MKCT-ELPH. Use an integer for all "
        "modes or a comma-separated list such as 1,1,2 (default: 1)."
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
    help="ARPACK tolerance for the MKCT-ELPH ground-state solve (default: 1e-6).",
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
    "--molecule-aware-nqs",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
        "Apply active-sector-size sampling defaults to the normal direct NQS "
        "Adam training/export path. This does not enable Nevergrad."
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
        "1000 for comparison with Nevergrad probes."
    ),
)
parser.add_argument(
    "--nqs-lr-lut",
    type=float,
    default=None,
    help=(
        "Direct NQS LUT learning rate. With --molecule-aware-nqs, defaults to "
        "0.001 for comparison with the seeded Nevergrad candidate."
    ),
)
parser.add_argument(
    "--use-nevergrad-nqs",
    action="store_true",
    default=False,
    help=(
        "Run the Nevergrad NQS recovery search before NQS moment export "
        "(default: true)."
    ),
)
parser.add_argument(
    "--nevergrad-budget",
    type=int,
    default=4,
    help="Nevergrad candidate budget for the default NQS search.",
)
parser.add_argument(
    "--nevergrad-base-checkpoint",
    default=None,
    help=(
        "Optional base NQS optimizer checkpoint for Nevergrad. Defaults to the "
        "dataset checkpoint under ./data/<dataset>/."
    ),
)
parser.add_argument(
    "--nevergrad-from-scratch",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Start every Nevergrad candidate from the same deterministic random "
        "NQS initialization instead of using an existing checkpoint "
        "(default: true)."
    ),
)
parser.add_argument(
    "--nevergrad-base-seed",
    type=int,
    default=111,
    help=(
        "Deprecated compatibility option; main_H2.py uses the script seed 111 "
        "for Nevergrad trial initialization."
    ),
)
parser.add_argument(
    "--nevergrad-out",
    default=None,
    help=(
        "Optional Nevergrad output directory. Defaults to "
        "./data/<dataset>/nevergrad_search/."
    ),
)
parser.add_argument(
    "--nevergrad-eval-batches",
    type=int,
    default=2,
    help="Fresh evaluation batches per Nevergrad repeat.",
)
parser.add_argument(
    "--nevergrad-repeats-per-candidate",
    type=int,
    default=1,
    help="Independent repeats per Nevergrad candidate.",
)
parser.add_argument(
    "--nevergrad-uncertainty-weight",
    type=float,
    default=0.0,
    help="Weight applied to evaluation standard error in the Nevergrad loss.",
)
parser.add_argument(
    "--nevergrad-noise-scale-choices",
    default="0.0",
    help="Comma-separated Nevergrad perturbation choices.",
)
parser.add_argument(
    "--nevergrad-probe-epoch-choices",
    default="3000",
    help="Comma-separated Nevergrad probe-length choices.",
)
parser.add_argument(
    "--nevergrad-initial-candidate",
    action="append",
    default=None,
    help=(
        "Seed candidate as lr:lr_lut:reset_optimizer:noise_scale:probe_epochs. "
        "May be repeated. Defaults to one 0.001:0.001:true:0.0:3000 seed."
    ),
)
parser.add_argument(
    "--nevergrad-n-samps",
    type=int,
    default=None,
    help=(
        "Samples per batch used inside Nevergrad NQS probes. Defaults to a "
        "value derived from the active-sector size."
    ),
)
parser.add_argument(
    "--nevergrad-n-samps-max",
    type=int,
    default=None,
    help=(
        "Maximum samples per batch used inside Nevergrad NQS probes. Defaults "
        "to a value derived from the active-sector size."
    ),
)
parser.add_argument(
    "--nevergrad-n-unq-samps-min",
    type=int,
    default=None,
    help=(
        "Minimum unique samples per batch used inside Nevergrad NQS probes. "
        "Defaults to a value derived from the active-sector size."
    ),
)
parser.add_argument(
    "--nevergrad-n-unq-samps-max",
    type=int,
    default=None,
    help=(
        "Maximum unique samples per batch used inside Nevergrad NQS probes. "
        "Defaults to a value derived from the active-sector size."
    ),
)
parser.add_argument(
    "--nevergrad-output-freq",
    type=int,
    default=1000,
    help="Training-log output frequency used inside Nevergrad NQS probes.",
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
from aurora_mkct import FCI_AS, MKCT_AS, get_spe
from aurora_mkct.elph import (
    calculate_pyscf_eph_couplings_and_frequencies,
    select_huang_rhys_modes_for_couplings,
)
from py_scripts.nevergrad_nqs_search import resolve_sampling_defaults


# Command-line defaults preserve the original NH3/STO-3G (8e, 7o) workflow.
mol_name = args.mol_name
basis = args.basis
active_electrons = args.active_electrons
active_orbitals = args.active_orbitals
selected_methods = set(args.methods)
if "all" in selected_methods:
    selected_methods = {"MKCT-NQS", "MKCT", "FCI"}
nqs_required = bool(selected_methods & {"MKCT-NQS"})
# Select "pyscf" for a Psi4-independent generation path or "psi4" for the
# retained historical backend.
electronic_structure_backend = "pyscf"
# Select "cpu" for NumPy, "torch_cpu" for the testable Torch backend, or
# "cuda" for the Torch GPU correlation-moment recurrence.
device = "torch_cpu"
SAVE_SPECTRAL_DATA = True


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


def required_nqs_artifacts(methods):
    suffixes = {"e_gs_HSC_NOM.npy", "ham_sp.pkl"}
    if "MKCT-NQS" in methods:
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
    run_ccsd_t=True,
)
active_space_metadata_path = (
    Path("molecules") / data_name / f"{data_name}_active_space.json"
)
with open(active_space_metadata_path) as metadata_file:
    active_space_metadata = json.load(metadata_file)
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

nevergrad_sampling = resolve_sampling_defaults(
    sector_dimension,
    n_samps=args.nevergrad_n_samps,
    n_samps_max=args.nevergrad_n_samps_max,
    n_unq_samps_min=args.nevergrad_n_unq_samps_min,
    n_unq_samps_max=args.nevergrad_n_unq_samps_max,
)
nevergrad_initial_candidates = (
    args.nevergrad_initial_candidate
    if args.nevergrad_initial_candidate is not None
    else ["0.001:0.001:true:0.0:3000"]
)
direct_nqs_sampling = resolve_sampling_defaults(
    sector_dimension,
    n_samps=args.nqs_n_samps,
    n_samps_max=args.nqs_n_samps_max,
    n_unq_samps_min=args.nqs_n_unq_samps_min,
    n_unq_samps_max=args.nqs_n_unq_samps_max,
)

arc_command = [
    "-o", o,
    "-m", m,#"-single_phase",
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
        "-output_freq", str(500 if args.nqs_output_freq is None else args.nqs_output_freq),
        "-lr_lut", str(0.001 if args.nqs_lr_lut is None else args.nqs_lr_lut),
    ]

# Derived Nevergrad probe sampling is scoped to the outer-loop search rather
# than changing the normal NQS/KPM commands.
nevergrad_sampling_command = [
    "-n_samps", str(nevergrad_sampling["n_samps"]),
    "-n_samps_max", str(nevergrad_sampling["n_samps_max"]),
    "-n_unq_samps_min", str(nevergrad_sampling["n_unq_samps_min"]),
    "-n_unq_samps_max", str(nevergrad_sampling["n_unq_samps_max"]),
    "-output_freq", str(args.nevergrad_output_freq),
]

nqs_command = [
    sys.executable, "-u", "-m", "aurora_mkct.nqs.run",
    # "-c",
    ] + arc_command + direct_nqs_sampling_command + nn_command

def install_nevergrad_checkpoint(source_checkpoint, target_checkpoint):
    from py_scripts.nevergrad_nqs_search import copy_checkpoint_bundle

    target_checkpoint = Path(target_checkpoint)
    backup_checkpoint = target_checkpoint.with_name(
        target_checkpoint.stem + "_before_nevergrad" + target_checkpoint.suffix
    )
    if target_checkpoint.is_file() and not backup_checkpoint.is_file():
        copy_checkpoint_bundle(target_checkpoint, backup_checkpoint)
        print(f"Backed up pre-Nevergrad checkpoint to: {backup_checkpoint}")
    copy_checkpoint_bundle(source_checkpoint, target_checkpoint)
    print(f"Installed Nevergrad best checkpoint at: {target_checkpoint}")


workflow_timings = {}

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
    required_artifacts = required_nqs_artifacts(selected_methods)
    artifacts_ready = all(
        nqs_artifact_exists(dataset_dir, data_name, suffix)
        for suffix in required_artifacts
    )

    base_checkpoint = Path(args.nevergrad_base_checkpoint) if args.nevergrad_base_checkpoint else checkpoint
    train_base_nqs = (
        args.retrain_nqs or not base_checkpoint.is_file()
    ) and not (
        args.use_nevergrad_nqs and args.nevergrad_from_scratch
    )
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
    if train_base_nqs:
        reason = "requested" if args.retrain_nqs else "missing checkpoint"
        if args.use_nevergrad_nqs:
            reason += "; creating Nevergrad base checkpoint"
        print(f"Running NQS training ({reason}).")
        start = time.perf_counter()
        nqs = subprocess.run(nqs_command, check=True)
        workflow_timings["NQS training"] = time.perf_counter() - start
        print(f"NQS training time: {workflow_timings['NQS training']:.3f} s")

        time.sleep(1)
        checkpoint = Path(o) / f"{nqs_tagged_stem(f'energy_optimizer_{run_tag}')}.pth"
        if not checkpoint.is_file() and legacy_checkpoint.is_file():
            checkpoint = legacy_checkpoint
        if args.nevergrad_base_checkpoint is None:
            base_checkpoint = checkpoint
    elif args.use_nevergrad_nqs and args.nevergrad_from_scratch:
        print(
            "Skipping base NQS checkpoint training/loading; Nevergrad will start "
            "each candidate from the same deterministic random initialization."
        )
    else:
        print(f"Using existing NQS checkpoint: {base_checkpoint}")

    if not (args.use_nevergrad_nqs and args.nevergrad_from_scratch) and not base_checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing {base_checkpoint}. Run the NQS training cell successfully before KPM."
        )

    if args.use_nevergrad_nqs:
        nevergrad_out = Path(args.nevergrad_out) if args.nevergrad_out else Path(o) / "nevergrad_search"
        nevergrad_command = [
            sys.executable,
            "-u",
            "-m",
            "aurora_mkct.nqs.run_training",
            "--nevergrad",
            "--nevergrad_budget",
            str(args.nevergrad_budget),
            "--nevergrad_num_workers",
            "1",
            "--nevergrad_base_seed",
            str(s),
            "--nevergrad_repeats_per_candidate",
            str(args.nevergrad_repeats_per_candidate),
            "--nevergrad_uncertainty_weight",
            str(args.nevergrad_uncertainty_weight),
            "--nevergrad_eval_batches",
            str(args.nevergrad_eval_batches),
            "--nevergrad_noise_scale_choices",
            args.nevergrad_noise_scale_choices,
            "--nevergrad_probe_epoch_choices",
            args.nevergrad_probe_epoch_choices,
            "-o",
            str(nevergrad_out),
        ]
        if args.nevergrad_from_scratch:
            nevergrad_command.append("--nevergrad_from_scratch")
        else:
            nevergrad_command.extend([
                "--nevergrad_base_checkpoint",
                str(base_checkpoint),
            ])
        for candidate in nevergrad_initial_candidates:
            nevergrad_command.extend(["--nevergrad_initial_candidate", candidate])
        nevergrad_command += arc_command[2:] + nevergrad_sampling_command + nn_command
        search_mode = "from-scratch" if args.nevergrad_from_scratch else "recovery"
        print(f"Running Nevergrad NQS {search_mode} search: {nevergrad_out}")
        print(
            "Nevergrad probe sampling: "
            f"n_samps={nevergrad_sampling['n_samps']}, "
            f"n_samps_max={nevergrad_sampling['n_samps_max']}, "
            f"n_unq_samps_min={nevergrad_sampling['n_unq_samps_min']}, "
            f"n_unq_samps_max={nevergrad_sampling['n_unq_samps_max']}"
        )
        start = time.perf_counter()
        subprocess.run(nevergrad_command, check=True)
        workflow_timings["Nevergrad NQS search"] = time.perf_counter() - start
        print(
            "Nevergrad NQS search time: "
            f"{workflow_timings['Nevergrad NQS search']:.3f} s"
        )
        best_checkpoint = nevergrad_out / "best" / "checkpoint.pt"
        if not best_checkpoint.is_file():
            raise FileNotFoundError(
                f"Nevergrad did not produce expected best checkpoint: {best_checkpoint}"
            )
        summary_path = nevergrad_out / "summary.json"
        with open(summary_path) as summary_file:
            nevergrad_summary = json.load(summary_file)
        if nevergrad_summary.get("best_improves_baseline", True):
            checkpoint = Path(o) / f"{nqs_tagged_stem(f'energy_optimizer_{run_tag}')}.pth"
            install_nevergrad_checkpoint(best_checkpoint, checkpoint)
            artifacts_ready = False
        else:
            baseline_loss = nevergrad_summary.get("baseline", {}).get("loss")
            best_loss = nevergrad_summary.get("best", {}).get("loss")
            print(
                "Nevergrad did not improve the base checkpoint; keeping existing "
                f"NQS checkpoint. baseline_loss={baseline_loss}, best_loss={best_loss}"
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
        kpm = subprocess.run(kpm_command, check=True)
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

spectral_timings = {}
spectra = {}

# Measure only spectrum production; molecular generation and NQS training are
# separate workflow stages and are not included in these method benchmarks.

if "FCI" in selected_methods:
    start = time.perf_counter()
    spectra["FCI"] = FCI_AS(data_name)
    spectral_timings["FCI"] = time.perf_counter() - start
    print(f"FCI spectrum production time: {spectral_timings['FCI']:.3f} s")

if "MKCT" in selected_methods:
    start = time.perf_counter()
    spectra["MKCT"] = MKCT_AS(
        data_name,
        XLIM=50,
        SAVE=True,
        use_nqs=False,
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
        SAVE=True,
        use_nqs=False,
        electron_phonon_coupling=True,
        electron_phonon_couplings=electron_phonon_couplings,
        electron_phonon_frequencies=electron_phonon_frequencies,
        phonon_cutoffs=phonon_cutoffs,
        elph_eigsh_tol=args.elph_eigsh_tol,
        elph_eigsh_maxiter=args.elph_eigsh_maxiter,
        N_cutoff=90,
        return_info=True,
    )
    spectra["MKCT-ELPH"] = (energy, intensity)
    spectral_timings["MKCT-ELPH"] = time.perf_counter() - start
    print(f"MKCT-ELPH N_cutoff/moments used: {mkct_elph_info['N_cutoff']}")
    print(
        "MKCT-ELPH spectrum production time: "
        f"{spectral_timings['MKCT-ELPH']:.3f} s"
    )

if "MKCT-NQS" in selected_methods:
    start = time.perf_counter()
    spectra["MKCT-NQS"] = MKCT_AS(
        data_name,
        XLIM=50,
        SAVE=True,
        use_nqs=True,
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

result_dir = Path("result") / data_name
result_dir.mkdir(parents=True, exist_ok=True)

method_filename_tags = {
    "FCI": "FCI",
    "MKCT": "MKCT",
    "MKCT-ELPH": "MKCT_ELPH",
    "MKCT-NQS": "MKCT_NQS",
}

if SAVE_SPECTRAL_DATA:
    for method, (energy, intensity) in spectra.items():
        tag = method_filename_tags[method]
        write_spectrum_csv(
            result_dir / f"{data_name}_spectral_{tag}.csv",
            energy,
            intensity,
        )
    write_timings_csv(result_dir / f"{data_name}_workflow_timings.csv", {
        **workflow_timings,
        **spectral_timings,
    })
    if mkct_nqs_difference is not None:
        with open(result_dir / f"{data_name}_mkct_nqs_comparison.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["metric", "value"])
            for metric, value in mkct_nqs_difference.items():
                writer.writerow([metric, f"{value:.12e}"])

plot_styles = {
    "FCI": ("--", "FCI"),
    "MKCT": (":", "MKCT"),
    "MKCT-ELPH": ("-", "MKCT-ELPH"),
    "MKCT-NQS": ("-.", "MKCT-NQS"),
}

if spectra:
    plt.figure(dpi=350)
    for method, (energy, intensity) in spectra.items():
        style, label = plot_styles[method]
        plt.plot(energy, intensity, style, label=label)
    plt.xlim(0,50)
    plt.legend()
    plt.title(f"Absorption Spectrum for {mol_name} @ {basis}")
    plt.xlabel("Energy (eV)")
    plt.ylabel("Intensity (a.u.)")
    method_tag = "_".join(method_filename_tags[method] for method in spectra)
    figure_name = result_dir / f"{data_name}_spectra_{method_tag}.png"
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
    plt.title(f"MKCT NQS Comparison for {mol_name} @ {basis}")
    plt.xlabel("Energy (eV)")
    plt.ylabel("Intensity (a.u.)")
    mkct_figure_name = result_dir / f"{data_name}_mkct_vs_nqs_mkct.png"
    plt.savefig(mkct_figure_name)
    print(f"MKCT comparison plot saved in {mkct_figure_name} - TERMINATED!")
