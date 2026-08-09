import argparse
import contextlib
import csv
import json
import math
import os
import pickle
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

FAILED_TRIAL_LOSS = 1e6


def parse_float_choices(value):
    return [float(item) for item in str(value).split(",") if item != ""]


def parse_int_choices(value):
    return [int(item) for item in str(value).split(",") if item != ""]


def resolve_sampling_defaults(
    sector_dimension,
    n_samps=None,
    n_samps_max=None,
    n_unq_samps_min=None,
    n_unq_samps_max=None,
):
    """Choose Nevergrad probe sampling from active-sector size unless overridden."""
    sector_dimension = int(sector_dimension)
    if sector_dimension <= 0:
        raise ValueError("sector_dimension must be positive.")

    derived_n_unq_samps_max = min(sector_dimension, 5000)
    # Tiny systems can have fewer than ten basis states; keep the requested
    # unique-sample window inside the molecular sector dimension.
    derived_n_unq_samps_min = min(
        derived_n_unq_samps_max,
        max(1, min(sector_dimension // 2, int(np.ceil(np.sqrt(sector_dimension))))),
    )
    # Keep automatic probe batches below the unique-state cap passed to the
    # autoregressive sampler. Large active spaces can otherwise request billions
    # of samples and repeatedly trip MaxBatchSizeExceededError before training.
    derived_n_samps = max(1000, min(50 * sector_dimension, 5000))
    derived_n_samps_max = max(derived_n_samps, min(10 * derived_n_samps, 50000))
    return {
        "n_samps": int(derived_n_samps if n_samps is None else n_samps),
        "n_samps_max": int(
            derived_n_samps_max if n_samps_max is None else n_samps_max
        ),
        "n_unq_samps_min": int(
            derived_n_unq_samps_min
            if n_unq_samps_min is None
            else n_unq_samps_min
        ),
        "n_unq_samps_max": int(
            derived_n_unq_samps_max
            if n_unq_samps_max is None
            else n_unq_samps_max
        ),
    }


def parse_initial_candidate(value):
    fields = str(value).split(":")
    if len(fields) != 5:
        raise argparse.ArgumentTypeError(
            "initial candidates must be lr:lr_lut:reset_optimizer:noise_scale:probe_epochs"
        )
    reset_value = fields[2].lower()
    if reset_value not in {"true", "false", "1", "0", "yes", "no"}:
        raise argparse.ArgumentTypeError("reset_optimizer must be true or false")
    return {
        "lr": float(fields[0]),
        "lr_lut": float(fields[1]),
        "reset_optimizer": reset_value in {"true", "1", "yes"},
        "noise_scale": float(fields[3]),
        "probe_epochs": int(fields[4]),
    }


def set_optimizer_learning_rates(optimizer, lr, lr_lut=None):
    """Apply main and LUT learning rates to an existing PyTorch optimizer."""
    for idx, group in enumerate(optimizer.param_groups):
        if idx == 0 or lr_lut is None:
            group["lr"] = float(lr)
        else:
            group["lr"] = float(lr_lut)


def optimizer_learning_rates(optimizer):
    return [float(group["lr"]) for group in optimizer.param_groups]


def trainable_parameters(module):
    return [parameter for parameter in module.parameters() if parameter.requires_grad]


def relative_global_norm_perturbation(module, noise_scale, seed, epsilon=1e-12):
    """Perturb trainable parameters by a reproducible relative global norm."""
    parameters = trainable_parameters(module)
    theta_sq = sum(
        parameter.detach().double().pow(2).sum().item()
        for parameter in parameters
    )
    theta_norm = math.sqrt(theta_sq)
    if noise_scale == 0.0 or not parameters:
        return {
            "theta_norm": theta_norm,
            "delta_norm": 0.0,
            "relative_delta_norm": 0.0,
            "seed": int(seed),
        }

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    noises = [
        torch.randn(
            parameter.shape,
            generator=generator,
            dtype=parameter.dtype,
            device="cpu",
        ).to(parameter.device)
        for parameter in parameters
    ]
    xi_sq = sum(noise.detach().double().pow(2).sum().item() for noise in noises)
    xi_norm = math.sqrt(xi_sq)
    scale = float(noise_scale) * theta_norm / (xi_norm + epsilon)
    with torch.no_grad():
        for parameter, noise in zip(parameters, noises):
            parameter.add_(noise, alpha=scale)
    delta_norm = abs(scale) * xi_norm
    return {
        "theta_norm": theta_norm,
        "xi_norm": xi_norm,
        "delta_norm": delta_norm,
        "relative_delta_norm": delta_norm / (theta_norm + epsilon),
        "seed": int(seed),
    }


def adam_step_counts(optimizer):
    counts = []
    for state in optimizer.state.values():
        step = state.get("step")
        if step is None:
            continue
        counts.append(float(step.item() if torch.is_tensor(step) else step))
    return counts


def optimizer_state_summary(optimizer):
    return {
        "state_entries": len(optimizer.state),
        "step_counts": adam_step_counts(optimizer),
        "learning_rates": optimizer_learning_rates(optimizer),
    }


def load_energy_probe_dipole_series(molecule_fname, dipole_series_fname=None):
    """Load optional dipole data, falling back to no dipoles for energy-only probes."""
    from aurora_mkct.nqs.utils.system import load_dipole_series

    try:
        return load_dipole_series(
            molecule_fname,
            dipole_series_fname=dipole_series_fname,
        )
    except SystemExit:
        pass
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ValueError) as exc:
        print(f"failed ({exc}).", end=" ")

    # Energy training does not use dipole operators; an empty list keeps the
    # PauliHamiltonian dipole caches empty without reinitializing the model.
    print("Continuing energy-only probe without dipole-series operators.")
    return []


def select_best_trial(records):
    successful = [
        record for record in records
        if record.get("status") == "success" and np.isfinite(record.get("loss", np.inf))
    ]
    if not successful:
        return None
    return min(successful, key=lambda record: record["loss"])


def failed_trial_metrics(message, trial_index=None, repeat_index=None):
    return {
        "status": "failed",
        "trial_index": trial_index,
        "repeat_index": repeat_index,
        "loss": FAILED_TRIAL_LOSS,
        "error": str(message),
    }


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        json.dump(data, file, indent=2, sort_keys=True)


def write_trials_csv(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "trial_index",
        "loss",
        "status",
        "lr",
        "lr_lut",
        "reset_optimizer",
        "noise_scale",
        "probe_epochs",
        "evaluated_mean_energy",
        "evaluated_energy_standard_error",
        "local_energy_variance",
        "minimum_training_energy",
        "final_training_energy",
        "repeat_loss_std",
    ]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {field: record.get(field) for field in fieldnames}
            candidate = record.get("candidate", {})
            for key in ("lr", "lr_lut", "reset_optimizer", "noise_scale", "probe_epochs"):
                row[key] = candidate.get(key, row.get(key))
            writer.writerow(row)


def _finite_float(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _flatten_trial_record(record):
    candidate = record.get("candidate", {})
    return {
        "trial_index": record.get("trial_index"),
        "status": record.get("status"),
        "loss": _finite_float(record.get("loss")),
        "evaluated_mean_energy": _finite_float(record.get("evaluated_mean_energy")),
        "evaluated_energy_standard_error": _finite_float(record.get("evaluated_energy_standard_error")),
        "local_energy_variance": _finite_float(record.get("local_energy_variance")),
        "minimum_training_energy": _finite_float(record.get("minimum_training_energy")),
        "final_training_energy": _finite_float(record.get("final_training_energy")),
        "repeat_loss_std": _finite_float(record.get("repeat_loss_std")),
        "lr": _finite_float(candidate.get("lr")),
        "lr_lut": _finite_float(candidate.get("lr_lut")),
        "reset_optimizer": candidate.get("reset_optimizer"),
        "noise_scale": _finite_float(candidate.get("noise_scale")),
        "probe_epochs": candidate.get("probe_epochs"),
    }


def _format_report_value(value):
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _safe_series(rows, key):
    x, y = [], []
    for row in rows:
        value = row.get(key)
        trial_index = row.get("trial_index")
        if value is not None and trial_index is not None:
            x.append(int(trial_index))
            y.append(float(value))
    return np.asarray(x), np.asarray(y)


def _iter_training_curves(records):
    for record in records:
        trial_index = record.get("trial_index")
        repeats = record.get("repeats")
        if repeats:
            for repeat in repeats:
                curve = repeat.get("training_curve") or []
                if curve:
                    yield trial_index, repeat.get("repeat_index"), curve
        else:
            curve = record.get("training_curve") or []
            if curve:
                yield trial_index, record.get("repeat_index"), curve


def _add_empty_axis(ax, message):
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11)


def write_summary_pdf(path, records, summary, args):
    """Write a compact PDF report for the current Nevergrad trial records."""
    if path is None:
        return None

    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [_flatten_trial_record(record) for record in records]
    ranked = sorted(
        rows,
        key=lambda row: row["loss"] if row["loss"] is not None else FAILED_TRIAL_LOSS,
    )
    best = summary.get("best") if summary else None
    baseline = summary.get("baseline") if summary else None
    best_candidate = best.get("candidate", {}) if best else {}

    with PdfPages(path) as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis("off")
        lines = [
            "Nevergrad NQS Trial Summary",
            "",
            f"Molecule: {args.molecule}",
            f"Base checkpoint: {args.base_checkpoint}",
            f"Output: {args.out}",
            f"Optimizer: {args.optimizer}",
            f"Budget: {args.budget}",
            f"Completed trials: {len(records)}",
            f"Successful trials: {sum(row['status'] == 'success' for row in rows)}",
            f"Failed trials: {sum(row['status'] != 'success' for row in rows)}",
            f"Base seed: {args.base_seed}",
            f"Repeats per candidate: {args.repeats_per_candidate}",
            f"Uncertainty weight: {args.uncertainty_weight}",
            f"Baseline loss: {_format_report_value(baseline.get('loss') if baseline else None)}",
            f"Best improvement over baseline: {_format_report_value(summary.get('best_improvement_over_baseline') if summary else None)}",
            f"Best improves baseline: {_format_report_value(summary.get('best_improves_baseline') if summary else None)}",
            "",
            "Best candidate:",
            f"  loss: {_format_report_value(best.get('loss') if best else None)}",
            f"  evaluated energy: {_format_report_value(best.get('evaluated_mean_energy') if best else None)}",
            f"  lr: {_format_report_value(best_candidate.get('lr'))}",
            f"  lr_lut: {_format_report_value(best_candidate.get('lr_lut'))}",
            f"  reset optimizer: {_format_report_value(best_candidate.get('reset_optimizer'))}",
            f"  noise scale: {_format_report_value(best_candidate.get('noise_scale'))}",
            f"  probe epochs: {_format_report_value(best_candidate.get('probe_epochs'))}",
        ]
        ax.text(
            0.03,
            0.97,
            "\n".join(lines),
            va="top",
            ha="left",
            family="monospace",
            fontsize=10,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis("off")
        table_rows = []
        for row in ranked[:35]:
            table_rows.append(
                [
                    _format_report_value(row["trial_index"]),
                    _format_report_value(row["status"]),
                    _format_report_value(row["loss"]),
                    _format_report_value(row["evaluated_mean_energy"]),
                    _format_report_value(row["evaluated_energy_standard_error"]),
                    _format_report_value(row["local_energy_variance"]),
                    _format_report_value(row["minimum_training_energy"]),
                    _format_report_value(row["final_training_energy"]),
                    _format_report_value(row["lr"]),
                    _format_report_value(row["lr_lut"]),
                    _format_report_value(row["reset_optimizer"]),
                    _format_report_value(row["noise_scale"]),
                    _format_report_value(row["probe_epochs"]),
                ]
            )
        if table_rows:
            table = ax.table(
                cellText=table_rows,
                colLabels=[
                    "trial",
                    "status",
                    "loss",
                    "eval E",
                    "stderr",
                    "var",
                    "min train",
                    "final train",
                    "lr",
                    "lr_lut",
                    "reset",
                    "noise",
                    "epochs",
                ],
                loc="center",
                cellLoc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(6)
            table.scale(1, 1.25)
            ax.set_title("Ranked trials", fontsize=12, pad=12)
        else:
            _add_empty_axis(ax, "No trials recorded yet.")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 8.5))
        curves_plotted = 0
        for trial_index, repeat_index, curve in _iter_training_curves(records):
            steps = [
                int(point["step"])
                for point in curve
                if point.get("step") is not None and point.get("value") is not None
            ]
            values = [
                float(point["value"])
                for point in curve
                if point.get("step") is not None and point.get("value") is not None
            ]
            if not steps:
                continue
            label = f"trial {trial_index}"
            if repeat_index is not None:
                label += f" repeat {repeat_index}"
            ax.plot(steps, values, linewidth=1, alpha=0.85, label=label)
            curves_plotted += 1
        if curves_plotted:
            ax.set_title("Training curves for Nevergrad trials", fontsize=12, pad=12)
            ax.set_xlabel("Optimizer step")
            ax.set_ylabel("Local energy")
            ax.grid(True, alpha=0.25)
            if curves_plotted <= 18:
                ax.legend(fontsize=7, loc="best")
        else:
            _add_empty_axis(ax, "No per-epoch training curves recorded.")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(3, 2, figsize=(11, 8.5), constrained_layout=True)
        axes = axes.ravel()
        plot_specs = [
            ("loss", "Loss", False),
            ("evaluated_mean_energy", "Evaluated energy", False),
            ("final_training_energy", "Final training energy", False),
            ("minimum_training_energy", "Minimum training energy", False),
            ("local_energy_variance", "Local-energy variance", True),
            ("lr", "Main learning rate", True),
        ]
        for ax, (key, title, log_y) in zip(axes, plot_specs):
            x, y = _safe_series(rows, key)
            if len(x):
                ax.plot(x, y, marker="o", linewidth=1)
                if log_y and np.all(y > 0):
                    ax.set_yscale("log")
                ax.set_xlabel("Trial")
                ax.set_ylabel(title)
                ax.set_title(title)
            else:
                _add_empty_axis(ax, f"No finite {title.lower()} values.")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)
        axes = axes.ravel()
        x, y = _safe_series(rows, "evaluated_mean_energy")
        _, yerr = _safe_series(rows, "evaluated_energy_standard_error")
        if len(x):
            if len(yerr) == len(y):
                axes[0].errorbar(x, y, yerr=yerr, marker="o", linewidth=1, capsize=3)
            else:
                axes[0].plot(x, y, marker="o", linewidth=1)
            axes[0].set_title("Evaluated energy with stderr")
            axes[0].set_xlabel("Trial")
            axes[0].set_ylabel("Energy")
        else:
            _add_empty_axis(axes[0], "No evaluated energies.")

        for ax, key, title, log_y in [
            (axes[1], "lr_lut", "LUT learning rate", True),
            (axes[2], "noise_scale", "Perturbation scale", True),
            (axes[3], "probe_epochs", "Probe epochs", False),
        ]:
            x, y = _safe_series(rows, key)
            if len(x):
                ax.plot(x, y, marker="o", linewidth=1)
                if log_y and np.all(y > 0):
                    ax.set_yscale("log")
                ax.set_title(title)
                ax.set_xlabel("Trial")
                ax.set_ylabel(title)
            else:
                _add_empty_axis(ax, f"No finite {title.lower()} values.")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    return str(path)


def import_nevergrad():
    try:
        import nevergrad as ng
    except ImportError as exc:
        raise SystemExit(
            "Nevergrad is required for this experimental script. "
            "Install it in the KPNQS environment with:\n"
            "/home/ah494165/miniforge3/envs/KPNQS/bin/python -m pip install nevergrad"
        ) from exc
    return ng


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Experimental Nevergrad outer-loop search for NQS recovery probes."
    )
    parser.add_argument("--base-checkpoint", default=None)
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Start every candidate from the same deterministic random initialization.",
    )
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--base-seed", type=int, default=111)
    parser.add_argument("--optimizer", default="NGOpt")
    parser.add_argument("--repeats-per-candidate", type=int, default=1)
    parser.add_argument("--uncertainty-weight", type=float, default=0.0)
    parser.add_argument("--out", default="nevergrad_search")
    parser.add_argument(
        "--report-pdf",
        default=None,
        help="Path for the Nevergrad trial summary PDF. Defaults to <out>/summary.pdf.",
    )
    parser.add_argument(
        "--no-report-pdf",
        action="store_true",
        help="Disable Nevergrad trial summary PDF generation.",
    )
    parser.add_argument(
        "--no-baseline-eval",
        action="store_true",
        help="Skip fresh evaluation of the unmodified base checkpoint.",
    )
    parser.add_argument(
        "--noise-scale-choices",
        type=parse_float_choices,
        default=parse_float_choices("0,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2"),
        help="Comma-separated Nevergrad perturbation choices.",
    )
    parser.add_argument(
        "--probe-epoch-choices",
        type=parse_int_choices,
        default=parse_int_choices("100,200,300,500"),
        help="Comma-separated Nevergrad probe-length choices.",
    )
    parser.add_argument(
        "--initial-candidate",
        action="append",
        type=parse_initial_candidate,
        default=[],
        help=(
            "Seed candidate as lr:lr_lut:reset_optimizer:noise_scale:probe_epochs. "
            "May be repeated."
        ),
    )

    parser.add_argument("-m", "--molecule", required=True)
    parser.add_argument("-hf", "--hamiltonian-fname", default=None)
    parser.add_argument("-n_samps", type=int, default=int(1e6))
    parser.add_argument("-n_samps_max", type=int, default=int(1e12))
    parser.add_argument("-n_unq_samps_min", type=int, default=50000)
    parser.add_argument("-n_unq_samps_max", type=int, default=int(1e5))
    parser.add_argument("--eval-batches", type=int, default=1)
    parser.add_argument("-output_freq", type=int, default=25)
    parser.add_argument("-save_freq", type=int, default=-1)
    parser.add_argument("-qo", "--qubit-ordering", type=int, default=-1)
    parser.add_argument("-n_lut", type=int, default=0)
    parser.add_argument("-n_hid", type=int, default=64)
    parser.add_argument("-n_layer", type=int, default=1)
    parser.add_argument("-n_hid_phase", type=int, default=128)
    parser.add_argument("-n_layer_phase", type=int, default=1)
    parser.add_argument("-comb_amp_phase", action="store_true")
    parser.add_argument("-no_amp_sym", action="store_true")
    parser.add_argument("-phase_sym", action="store_true")
    parser.add_argument("-single_phase", action="store_true")
    parser.add_argument("-no_restrictedH", action="store_true")
    parser.add_argument("-weight_by_psi", action="store_true")
    parser.add_argument("-no_mask_psi", action="store_true")
    parser.add_argument("-full_mask_psi", action="store_true")
    parser.add_argument("-loadH", action="store_true")
    parser.add_argument("-overwriteH", action="store_true")
    parser.add_argument("-presolveH", action="store_true")
    parser.add_argument("-n_excitations_max", type=int, default=-1)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _masking_from_args(args):
    from aurora_mkct.nqs.network.network.base import NadeMasking

    if args.no_mask_psi and args.full_mask_psi:
        raise ValueError("At most one of -no_mask_psi and -full_mask_psi can be specified.")
    if args.no_mask_psi:
        return NadeMasking.NONE
    if args.full_mask_psi:
        return NadeMasking.FULL
    return NadeMasking.PARTIAL


def build_nqs_optimizer(args, save_loc, lr, lr_lut, seed):
    """Construct the existing NQS optimizer object without running pretraining."""
    from aurora_mkct.filenames import active_space_tag, basis_tag, nqs_tagged_stem
    from aurora_mkct.nqs.network.network.activations import SoftmaxLogProbAmps
    from aurora_mkct.nqs.network.network.base import InputEncoding
    from aurora_mkct.nqs.network.wavefunction import NAQSComplex_NADE_orbitals
    from aurora_mkct.nqs.optimizer.energy import PartialSamplingOptimizer
    from aurora_mkct.nqs.utils.hilbert import Encoding, Hilbert
    from aurora_mkct.nqs.utils.system import load_molecule, set_global_seed

    set_global_seed(seed)
    molecule, qubit_hamiltonian = load_molecule(
        args.molecule,
        hamiltonian_fname=args.hamiltonian_fname,
        verbose=True,
    )
    run_name = (
        f"{basis_tag(molecule.basis)}_"
        f"{active_space_tag(molecule.active_electrons_setting, molecule.active_orbitals_setting)}"
    )
    qubit_dipole_series = load_energy_probe_dipole_series(args.molecule)
    n_alpha = molecule.get_n_alpha_electrons()
    n_beta = molecule.get_n_beta_electrons()
    hilbert = Hilbert.get(
        N=molecule.n_qubits,
        N_alpha=n_alpha,
        N_beta=n_beta,
        encoding=Encoding.SIGNED,
        make_basis=True,
        verbose=args.verbose,
    )

    n_hid_phase = args.n_hid if args.n_hid_phase == -1 else args.n_hid_phase
    n_layer_phase = args.n_layer if args.n_layer_phase == -1 else args.n_layer_phase
    wavefunction_args = {
        "qubit_ordering": args.qubit_ordering,
        "masking": _masking_from_args(args),
        "num_lut": args.n_lut,
        "input_encoding": InputEncoding.BINARY,
        "amp_hidden_size": [args.n_hid] * args.n_layer,
        "amp_hidden_activation": nn.ReLU,
        "amp_bias": True,
        "phase_hidden_size": [n_hid_phase] * n_layer_phase,
        "phase_hidden_activation": nn.ReLU,
        "phase_bias": True,
        "combined_amp_phase_blocks": args.comb_amp_phase,
        "use_amp_spin_sym": not args.no_amp_sym,
        "use_phase_spin_sym": args.phase_sym,
        "aggregate_phase": not args.single_phase,
        "amp_batch_norm": False,
        "phase_batch_norm": False,
        "batch_norm_momentum": 1,
        "amp_activation": SoftmaxLogProbAmps,
        "phase_activation": None,
    }
    if not args.no_restrictedH:
        wavefunction_args["n_alpha_electrons"] = n_alpha
        wavefunction_args["n_beta_electrons"] = n_beta

    wavefunction = NAQSComplex_NADE_orbitals(hilbert, **wavefunction_args)
    ham_fname = None
    n_excitations_max = None if args.n_excitations_max < 0 else args.n_excitations_max
    if args.loadH:
        suffix = "sparse_hamiltonian.npz" if n_excitations_max is None else f"{n_excitations_max}exc_sparse_hamiltonian.npz"
        ham_fname = os.path.join(args.molecule, f"{os.path.split(args.molecule)[-1]}_{suffix}")

    opt = PartialSamplingOptimizer(
        n_samples=args.n_samps,
        n_samples_max=args.n_samps_max,
        n_unq_samples_min=args.n_unq_samps_min,
        n_unq_samples_max=args.n_unq_samps_max,
        log_exact_energy=True if (args.presolveH and hilbert.N < 28) else False,
        wavefunction=wavefunction,
        qubit_hamiltonian=qubit_hamiltonian,
        qubit_dipole_series=qubit_dipole_series,
        pre_compute_H=args.presolveH,
        n_electrons=molecule.n_electrons,
        n_alpha_electrons=n_alpha,
        n_beta_electrons=n_beta,
        n_fixed_electrons=None,
        n_excitations_max=None,
        reweight_samples_by_psi=args.weight_by_psi,
        normalise_psi=True,
        normalize_grads=False,
        grad_clip_factor=None,
        grad_clip_memory_length=50,
        optimizer=torch.optim.Adam,
        optimizer_args=[
            {
                "lr": float(lr),
                "betas": (0.9, 0.99),
                "weight_decay": 0,
                "eps": 1e-15,
                "amsgrad": False,
            },
            {"lr": float(lr_lut)},
        ],
        save_loc=str(save_loc),
        pauli_hamiltonian_fname=ham_fname,
        overwrite_pauli_hamiltonian=args.overwriteH,
        pauli_hamiltonian_dtype=np.float64,
        verbose=args.verbose,
    )
    opt.checkpoint_name = nqs_tagged_stem(f"energy_optimizer_{run_name}")
    wavefunction.train_model()
    return opt


def evaluate_optimizer(opt, n_batches=1):
    from aurora_mkct.nqs.utils import complex as cplx

    energies = []
    variances = []
    stderrs = []
    n_unique = []
    for _ in range(n_batches):
        with torch.no_grad():
            states, counts, probs, log_psi = opt.wavefunction.sample(
                opt.n_samples,
                max_batch_size=opt.n_unq_samples_max,
            )
            if opt.reweight_samples_by_psi:
                weights = log_psi.detach()[..., 0].exp().pow(2)
                weights /= weights.sum()
            else:
                weights = counts.float() / counts.sum().float()
            local_energy = opt.calculate_local_energy(
                opt.hilbert.state2idx(states, use_restricted_idxs=False).squeeze(),
                psi=cplx.exp(log_psi.detach()),
            )
            local_energy_real = cplx.real(local_energy).detach().float()
            weights = weights.to(local_energy_real)
            mean_energy = torch.sum(weights * local_energy_real)
            variance = torch.sum(weights * (local_energy_real - mean_energy).pow(2))
            effective_n = 1.0 / torch.sum(weights.pow(2)).item()
            stderr = math.sqrt(max(variance.item(), 0.0) / max(effective_n, 1.0))
            energies.append(mean_energy.item())
            variances.append(variance.item())
            stderrs.append(stderr)
            n_unique.append(int(len(weights)))
    return {
        "evaluated_mean_energy": float(np.mean(energies)),
        "evaluated_energy_standard_error": float(np.mean(stderrs)),
        "local_energy_variance": float(np.mean(variances)),
        "evaluation_batches": int(n_batches),
        "evaluation_energy_spread": float(np.std(energies)) if len(energies) > 1 else 0.0,
        "evaluation_unique_samples_mean": float(np.mean(n_unique)),
    }


def training_metrics(opt):
    from aurora_mkct.nqs.optimizer.utils import LogKey

    def log_curve(log_key):
        return [
            {"step": int(step), "value": float(value)}
            for step, value in opt.log.get(log_key, [])
            if value is not None and np.isfinite(float(value))
        ]

    local_curve = log_curve(LogKey.E_LOC)
    local = [point["value"] for point in local_curve]
    if not local:
        return {
            "minimum_training_energy": None,
            "final_training_energy": None,
            "training_curve": [],
            "training_variance_curve": [],
            "training_unique_samples_curve": [],
        }
    return {
        "minimum_training_energy": float(np.min(local)),
        "final_training_energy": float(local[-1]),
        "training_curve": local_curve,
        "training_variance_curve": log_curve(LogKey.E_LOC_VAR),
        "training_unique_samples_curve": log_curve(LogKey.N_UNIQUE_SAMP),
    }


def save_checkpoint_copy(opt, path):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix("")
    opt.save(str(stem), quiet=True)
    saved = stem.with_suffix(".pth")
    if path.suffix != ".pth":
        shutil.copyfile(saved, path)
    checkpoint = torch.load(saved, map_location="cpu", weights_only=False)
    return {
        "checkpoint": str(path),
        "native_checkpoint": str(saved),
        "wavefunction_checkpoint": checkpoint.get("wavefunction:fname"),
    }


def copy_checkpoint_bundle(source_checkpoint, target_checkpoint):
    source_checkpoint = Path(source_checkpoint)
    target_checkpoint = Path(target_checkpoint)
    target_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
    source_wavefunction = checkpoint.get("wavefunction:fname")
    if source_wavefunction is not None:
        target_wavefunction = target_checkpoint.with_suffix("").as_posix() + "_naqs.pth"
        shutil.copyfile(source_wavefunction, target_wavefunction)
        checkpoint["wavefunction:fname"] = target_wavefunction
    torch.save(checkpoint, target_checkpoint)
    return {
        "checkpoint": str(target_checkpoint),
        "wavefunction_checkpoint": checkpoint.get("wavefunction:fname"),
    }


def run_probe_repeat(args, candidate, trial_dir, trial_index, repeat_index):
    repeat_dir = trial_dir / f"repeat_{repeat_index:02d}"
    repeat_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.base_seed + trial_index * 1009 + repeat_index)
    build_seed = int(args.base_seed + repeat_index) if args.from_scratch else seed
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)

    opt = build_nqs_optimizer(
        args,
        save_loc=repeat_dir,
        lr=candidate["lr"],
        lr_lut=candidate["lr_lut"],
        seed=build_seed,
    )
    if args.from_scratch:
        optimizer_state_after_load = {
            "from_scratch": True,
            "initialization_seed": build_seed,
            **optimizer_state_summary(opt.optimizer),
        }
    else:
        opt.load(str(args.base_checkpoint), quiet=False)
        optimizer_state_after_load = optimizer_state_summary(opt.optimizer)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if candidate["reset_optimizer"]:
        opt.reset_optimizer()
    set_optimizer_learning_rates(opt.optimizer, candidate["lr"], candidate["lr_lut"])
    optimizer_state_before_probe = optimizer_state_summary(opt.optimizer)
    perturbation = relative_global_norm_perturbation(
        opt.wavefunction.model,
        candidate["noise_scale"],
        seed=seed + 17,
    )

    output_freq = min(args.output_freq, int(candidate["probe_epochs"]))
    opt.run(
        n_epochs=int(candidate["probe_epochs"]),
        save_freq=None if args.save_freq < 0 else args.save_freq,
        save_final=True,
        output_freq=max(1, output_freq),
    )
    evaluation = evaluate_optimizer(opt, n_batches=args.eval_batches)
    metrics = {
        "status": "success",
        "trial_index": trial_index,
        "repeat_index": repeat_index,
        "seed": seed,
        "perturbation": perturbation,
        "optimizer_state_after_load": optimizer_state_after_load,
        "optimizer_state_before_probe": optimizer_state_before_probe,
        "optimizer_state_after_probe": optimizer_state_summary(opt.optimizer),
        **training_metrics(opt),
        **evaluation,
    }
    metrics["loss"] = (
        metrics["evaluated_mean_energy"]
        + args.uncertainty_weight * metrics["evaluated_energy_standard_error"]
    )
    checkpoint_path = repeat_dir / "checkpoint.pt"
    metrics.update(save_checkpoint_copy(opt, checkpoint_path))
    write_json(repeat_dir / "metrics.json", metrics)
    return metrics


def evaluate_base_checkpoint(args):
    baseline_dir = Path(args.out) / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.base_seed - 1)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)

    with (baseline_dir / "evaluation.log").open("w") as log_file:
        with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
            opt = build_nqs_optimizer(
                args,
                save_loc=baseline_dir,
                lr=1e-3,
                lr_lut=1e-2,
                seed=seed,
            )
            opt.load(str(args.base_checkpoint), quiet=False)
            evaluation = evaluate_optimizer(opt, n_batches=args.eval_batches)
            metrics = {
                "status": "success",
                "kind": "baseline",
                "seed": seed,
                "checkpoint": str(args.base_checkpoint),
                "optimizer_state_after_load": optimizer_state_summary(opt.optimizer),
                **training_metrics(opt),
                **evaluation,
            }
            metrics["loss"] = (
                metrics["evaluated_mean_energy"]
                + args.uncertainty_weight * metrics["evaluated_energy_standard_error"]
            )
    write_json(baseline_dir / "metrics.json", metrics)
    return metrics


def aggregate_repeat_metrics(repeat_metrics, trial_index, candidate, uncertainty_weight):
    losses = [metric["loss"] for metric in repeat_metrics]
    energies = [metric["evaluated_mean_energy"] for metric in repeat_metrics]
    stderrs = [metric["evaluated_energy_standard_error"] for metric in repeat_metrics]
    aggregate = {
        "status": "success",
        "trial_index": trial_index,
        "candidate": candidate,
        "loss": float(np.mean(losses)),
        "repeat_loss_std": float(np.std(losses)) if len(losses) > 1 else 0.0,
        "evaluated_mean_energy": float(np.mean(energies)),
        "evaluated_energy_standard_error": float(np.mean(stderrs)),
        "uncertainty_weight": float(uncertainty_weight),
        "repeats": repeat_metrics,
    }
    for key in ("local_energy_variance", "minimum_training_energy", "final_training_energy"):
        values = [metric[key] for metric in repeat_metrics if metric.get(key) is not None]
        aggregate[key] = float(np.mean(values)) if values else None
    best_repeat = min(repeat_metrics, key=lambda metric: metric["loss"])
    aggregate["checkpoint"] = best_repeat.get("checkpoint")
    return aggregate


def run_trial(args, candidate, trial_index):
    trial_dir = Path(args.out) / "trials" / f"trial_{trial_index:04d}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    write_json(trial_dir / "candidate.json", candidate)
    try:
        repeat_metrics = []
        with (trial_dir / "training.log").open("w") as log_file:
            with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
                for repeat_index in range(args.repeats_per_candidate):
                    repeat_metrics.append(
                        run_probe_repeat(args, candidate, trial_dir, trial_index, repeat_index)
                    )
        metrics = aggregate_repeat_metrics(
            repeat_metrics,
            trial_index,
            candidate,
            args.uncertainty_weight,
        )
    except Exception as exc:
        metrics = failed_trial_metrics(exc, trial_index=trial_index)
        metrics["candidate"] = candidate
        metrics["traceback"] = traceback.format_exc()
    write_json(trial_dir / "metrics.json", metrics)
    return metrics


def candidate_from_ng(candidate):
    kwargs = dict(candidate.kwargs)
    return {
        "lr": float(kwargs["lr"]),
        "lr_lut": float(kwargs["lr_lut"]),
        "reset_optimizer": bool(kwargs["reset_optimizer"]),
        "noise_scale": float(kwargs["noise_scale"]),
        "probe_epochs": int(kwargs["probe_epochs"]),
    }


def continue_command(args, best):
    candidate = best["candidate"]
    checkpoint = best.get("checkpoint") or "<best-checkpoint>"
    return (
        f"{sys.executable} -u -m aurora_mkct.nqs.run_training "
        f"-m {args.molecule} -o <output-dir> -l {checkpoint} "
        f"-lr {candidate['lr']} -lr_lut {candidate['lr_lut']} "
        f"-n_train <epochs>"
    )


def run_search(args):
    ng = import_nevergrad()
    if args.base_checkpoint is None and not args.from_scratch:
        raise ValueError("--base-checkpoint is required unless --from-scratch is set")
    args.base_checkpoint = (
        None if args.base_checkpoint is None else Path(args.base_checkpoint).resolve()
    )
    args.out = Path(args.out)
    if args.no_report_pdf:
        args.report_pdf = None
    elif args.report_pdf is None:
        args.report_pdf = args.out / "summary.pdf"
    else:
        args.report_pdf = Path(args.report_pdf)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(
        args.out / "search_config.json",
        {
            **vars(args),
            "base_checkpoint": str(args.base_checkpoint) if args.base_checkpoint is not None else None,
            "out": str(args.out),
            "report_pdf": str(args.report_pdf) if args.report_pdf is not None else None,
        },
    )

    baseline = None
    if not args.no_baseline_eval and not args.from_scratch:
        baseline = evaluate_base_checkpoint(args)

    parametrization = ng.p.Instrumentation(
        lr=ng.p.Log(lower=1e-4, upper=3e-2),
        lr_lut=ng.p.Log(lower=1e-4, upper=3e-2),
        reset_optimizer=ng.p.Choice([False, True]),
        noise_scale=ng.p.Choice(args.noise_scale_choices),
        probe_epochs=ng.p.Choice(args.probe_epoch_choices),
    )
    parametrization.random_state.seed(int(args.base_seed))
    optimizer_cls = getattr(ng.optimizers, args.optimizer)
    optimizer = optimizer_cls(
        parametrization=parametrization,
        budget=args.budget,
        num_workers=args.num_workers,
    )
    for candidate in args.initial_candidate:
        optimizer.suggest(**candidate)

    records = []
    for trial_index in range(args.budget):
        ng_candidate = optimizer.ask()
        candidate = candidate_from_ng(ng_candidate)
        metrics = run_trial(args, candidate, trial_index)
        optimizer.tell(ng_candidate, float(metrics.get("loss", FAILED_TRIAL_LOSS)))
        records.append(metrics)
        print(
            f"trial {trial_index:04d}: loss={metrics.get('loss')} "
            f"status={metrics.get('status')} candidate={candidate}"
        )
        write_trials_csv(args.out / "trials.csv", records)
        partial_summary = {
            "best": select_best_trial(records),
            "baseline": baseline,
            "num_trials": len(records),
            "num_successful": sum(record.get("status") == "success" for record in records),
            "failed_trial_loss": FAILED_TRIAL_LOSS,
        }
        if args.report_pdf is not None:
            write_summary_pdf(args.report_pdf, records, partial_summary, args)

    best = select_best_trial(records)
    summary = {
        "best": best,
        "baseline": baseline,
        "num_trials": len(records),
        "num_successful": sum(record.get("status") == "success" for record in records),
        "failed_trial_loss": FAILED_TRIAL_LOSS,
    }
    if baseline is not None and best is not None:
        improvement = float(baseline["loss"] - best["loss"])
        summary["best_improvement_over_baseline"] = improvement
        summary["best_improves_baseline"] = improvement > 0
    if best is not None:
        best_dir = args.out / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        write_json(best_dir / "candidate.json", best["candidate"])
        write_json(best_dir / "metrics.json", best)
        if best.get("checkpoint"):
            best.update(copy_checkpoint_bundle(best["checkpoint"], best_dir / "checkpoint.pt"))
            write_json(best_dir / "metrics.json", best)
        summary["continue_command"] = continue_command(args, best)
    write_json(args.out / "summary.json", summary)
    write_trials_csv(args.out / "trials.csv", records)
    if args.report_pdf is not None:
        summary["report_pdf"] = write_summary_pdf(args.report_pdf, records, summary, args)
        write_json(args.out / "summary.json", summary)

    ranked = sorted(records, key=lambda record: record.get("loss", FAILED_TRIAL_LOSS))
    print("\nRanked candidates:")
    for rank, record in enumerate(ranked[:10], start=1):
        print(
            f"{rank:02d}. loss={record.get('loss')} status={record.get('status')} "
            f"candidate={record.get('candidate')}"
        )
    if best is not None:
        print("\nContinue command:")
        print(summary["continue_command"])
    return summary


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.repeats_per_candidate < 1:
        parser.error("--repeats-per-candidate must be at least 1")
    return run_search(args)


if __name__ == "__main__":
    main()
