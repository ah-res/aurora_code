#!/usr/bin/env python
"""Run electronic hybrid-IRL MKCT-NQS spectra for selected small molecules."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
for cache_dir in (
    os.environ["MPLCONFIGDIR"],
    os.environ["XDG_CACHE_HOME"],
    os.environ["TORCH_HOME"],
):
    Path(cache_dir).mkdir(parents=True, exist_ok=True)


from aurora_mkct.chem.utils_geometry import generate_mol_data
from aurora_mkct.elph.elph_vmc import _run_hybrid_irl, _state_dict_model, _state_energy
from aurora_mkct.filenames import (
    active_space_tag,
    basis_tag,
    molecule_basis_name,
    nqs_artifact_name,
)
from aurora_mkct.mkct.mkctpy import CFMKCT
from aurora_mkct.mkct.nqs_operator import build_matrix_free_nqs_mkct_data
from aurora_mkct.mkct.utils_mkct import HARTREE_TO_EV, MKCT_AS, cfmkct_autocutoff
from aurora_mkct.nqs.network.network.activations import SoftmaxLogProbAmps
from aurora_mkct.nqs.network.network.base import InputEncoding, NadeMasking
from aurora_mkct.nqs.network.wavefunction import NAQSComplex_NADE_orbitals
from aurora_mkct.nqs.optimizer.energy import PartialSamplingOptimizer
from aurora_mkct.nqs.optimizer.utils import LogKey
from aurora_mkct.nqs.utils.hilbert import Encoding, Hilbert
from aurora_mkct.nqs.utils.system import (
    load_dipole_series,
    load_molecule,
    set_global_seed,
    torch_execution_summary,
)


@dataclass(frozen=True)
class MoleculeSpec:
    name: str
    active_electrons: int
    active_orbitals: int


DEFAULT_SPECS = (
    MoleculeSpec("N2", 10, 8),
    MoleculeSpec("O2", 12, 8),
    MoleculeSpec("H2O", 8, 6),
    MoleculeSpec("C2", 8, 8),
)
FULL_EXPORT_SECTOR_DIM_MAX = 100000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run electronic hybrid-IRL NQS training and MKCT-NQS spectra."
    )
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--backend", choices=("pyscf", "psi4"), default="pyscf")
    parser.add_argument("--path-root", default="molecules")
    parser.add_argument("--result-root", default="result/electronic_irl_mkct_nqs_suite")
    parser.add_argument("--run-label", default="electronic_irl")
    parser.add_argument("--molecule", action="append", default=[])
    parser.add_argument("--train-epochs", type=int, default=3000)
    parser.add_argument("--pretrain-epochs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-lut", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--n-samps", type=int, default=100000)
    parser.add_argument("--n-samps-max", type=int, default=10000000000)
    parser.add_argument("--n-unq-samps-min", type=int, default=10000)
    parser.add_argument("--n-unq-samps-max", type=int, default=100000)
    parser.add_argument("--n-layer", type=int, default=1)
    parser.add_argument("--n-hid", type=int, default=64)
    parser.add_argument("--n-layer-phase", type=int, default=1)
    parser.add_argument("--n-hid-phase", type=int, default=128)
    parser.add_argument("--output-freq", type=int, default=50)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu", "torch_cpu"), default="auto")
    parser.add_argument("--mkct-backend", choices=("scipy", "cupy", "auto"), default="cupy")
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--broadening-ev", type=float, default=0.136)
    parser.add_argument("--cutoff-tolerance", type=float, default=1e-3)
    parser.add_argument("--max-cutoff", type=int, default=None)
    parser.add_argument("--n-cutoff", type=int, default=None)
    parser.add_argument(
        "--mkct-reorthogonalization-chunk-size",
        type=int,
        default=64,
        help="Maximum Krylov vectors per CF-MKCT reorthogonalization chunk; 0 disables chunking.",
    )
    parser.add_argument(
        "--mkct-reorthogonalization-memory-fraction",
        type=float,
        default=0.20,
        help="Maximum fraction of free GPU memory for one CF-MKCT projection chunk.",
    )
    parser.add_argument("--irl-krylov-dim", type=int, default=6)
    parser.add_argument("--irl-krylov-every", type=int, default=10)
    parser.add_argument("--irl-overlap-eps", type=float, default=1e-7)
    parser.add_argument("--irl-distill-steps", type=int, default=30)
    parser.add_argument("--irl-distill-lr", type=float, default=5e-4)
    parser.add_argument("--irl-distill-grad-clip", type=float, default=10.0)
    parser.add_argument(
        "--sample-adaptation-mode",
        choices=("legacy", "stable"),
        default="legacy",
        help=(
            "Sampler batch-size adaptation policy. legacy preserves the current "
            "x10 and /10 retries; stable uses bounded retries to avoid oscillation."
        ),
    )
    parser.add_argument(
        "--large-sector-mode",
        choices=("auto", "full", "matrix-free"),
        default="full",
        help=(
            "How to handle electronic sectors too large for full NQS artifact "
            "export. full keeps the original full ham_sp export; auto uses "
            "--full-export-sector-dim-max; matrix-free uses sampled dynamic IRL "
            "targets and matrix-free CF-MKCT."
        ),
    )
    parser.add_argument(
        "--full-export-sector-dim-max",
        type=int,
        default=FULL_EXPORT_SECTOR_DIM_MAX,
        help="Largest sector dimension allowed to use full NQS artifact export in auto mode.",
    )
    parser.add_argument("--artifact-variant", default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--keep-going", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but unavailable; using CPU.")
        return "cpu"
    return requested


def selected_specs(args: argparse.Namespace) -> list[MoleculeSpec]:
    if not args.molecule:
        return list(DEFAULT_SPECS)
    by_name = {spec.name: spec for spec in DEFAULT_SPECS}
    specs = []
    for name in args.molecule:
        if name not in by_name:
            raise ValueError(
                f"Unsupported molecule {name!r}; choose from "
                f"{', '.join(by_name)} or edit DEFAULT_SPECS."
            )
        specs.append(by_name[name])
    return specs


def artifact_variant(args: argparse.Namespace) -> str:
    if args.artifact_variant:
        return args.artifact_variant
    return (
        f"irl_kdim_{args.irl_krylov_dim}_kevery_{args.irl_krylov_every}"
        f"_dsteps_{args.irl_distill_steps}_{args.run_label}"
    )


def nqs_artifacts_ready(dataset_dir: Path, data_name: str, variant: str) -> bool:
    required = ("ham_sp.pkl", "dip_sp_XYZ.pkl", "psi0.npy", "e_gs_HSC_NOM.npy")
    return all(
        (dataset_dir / nqs_artifact_name(data_name, suffix, variant=variant)).is_file()
        for suffix in required
    )


def irl_checkpoint_name(args: argparse.Namespace, spec: MoleculeSpec) -> str:
    return (
        f"energy_optimizer_{basis_tag(args.basis)}_"
        f"{active_space_tag(spec.active_electrons, spec.active_orbitals)}_NQS_irl"
    )


def irl_checkpoint_ready(run_dir: Path, args: argparse.Namespace, spec: MoleculeSpec) -> bool:
    # Matrix-free reuse reloads the optimizer checkpoint from the per-run directory.
    return (run_dir / f"{irl_checkpoint_name(args, spec)}.pth").is_file()


def ensure_dataset(spec: MoleculeSpec, args: argparse.Namespace) -> str:
    return generate_mol_data(
        spec.name,
        path_root=args.path_root,
        basis=args.basis,
        active_electrons=spec.active_electrons,
        active_orbitals=spec.active_orbitals,
        backend=args.backend,
        run_scf=True,
        run_mp2=False,
        run_cisd=False,
        run_ccsd=False,
        run_ccsd_t=False,
        run_fci=False,
        use_cache=True,
    )


def expected_data_name(spec: MoleculeSpec, args: argparse.Namespace) -> str:
    return molecule_basis_name(
        spec.name,
        args.basis,
        spec.active_electrons,
        spec.active_orbitals,
        backend=args.backend,
    )


def build_optimizer(data_name: str, args: argparse.Namespace, device: str, run_dir: Path):
    molecule_dir = str(Path(args.path_root) / data_name)
    molecule, qubit_hamiltonian = load_molecule(molecule_dir, verbose=True)
    qubit_dipoles = load_dipole_series(molecule_dir)
    if qubit_dipoles == 0:
        raise ValueError(f"{data_name} has no dipole operator.")

    n_alpha = molecule.get_n_alpha_electrons()
    n_beta = molecule.get_n_beta_electrons()
    hilbert = Hilbert.get(
        N=molecule.n_qubits,
        N_alpha=n_alpha,
        N_beta=n_beta,
        encoding=Encoding.SIGNED,
        make_basis=True,
        verbose=False,
    )
    n_hid_phase = args.n_hid if args.n_hid_phase < 0 else args.n_hid_phase
    n_layer_phase = args.n_layer if args.n_layer_phase < 0 else args.n_layer_phase
    wavefunction = NAQSComplex_NADE_orbitals(
        hilbert,
        device=device,
        qubit_ordering=-1,
        masking=NadeMasking.PARTIAL,
        num_lut=0,
        input_encoding=InputEncoding.BINARY,
        amp_hidden_size=[args.n_hid] * args.n_layer,
        amp_hidden_activation=nn.ReLU,
        amp_bias=True,
        phase_hidden_size=[n_hid_phase] * n_layer_phase,
        phase_hidden_activation=nn.ReLU,
        phase_bias=True,
        combined_amp_phase_blocks=True,
        use_amp_spin_sym=True,
        use_phase_spin_sym=True,
        aggregate_phase=True,
        amp_batch_norm=False,
        phase_batch_norm=False,
        batch_norm_momentum=1,
        amp_activation=SoftmaxLogProbAmps,
        phase_activation=None,
        n_alpha_electrons=n_alpha,
        n_beta_electrons=n_beta,
    )
    print(f"NQS Torch execution device: {torch_execution_summary(wavefunction.device)}.")

    opt = PartialSamplingOptimizer(
        wavefunction=wavefunction,
        qubit_hamiltonian=qubit_hamiltonian,
        qubit_dipole_series=qubit_dipoles,
        pre_compute_H=False,
        n_electrons=molecule.n_electrons,
        n_alpha_electrons=n_alpha,
        n_beta_electrons=n_beta,
        n_fixed_electrons=None,
        n_excitations_max=None,
        reweight_samples_by_psi=False,
        normalise_psi=True,
        normalize_grads=False,
        grad_clip_factor=None,
        grad_clip_memory_length=50,
        optimizer=torch.optim.Adam,
        optimizer_args=[
            {
                "lr": args.lr,
                "betas": (0.9, 0.99),
                "weight_decay": 0,
                "eps": 1e-15,
                "amsgrad": False,
            },
            {"lr": args.lr_lut},
        ],
        save_loc=str(run_dir),
        pauli_hamiltonian_fname=None,
        overwrite_pauli_hamiltonian=False,
        pauli_hamiltonian_dtype=np.float64,
        n_samples=args.n_samps,
        n_samples_max=args.n_samps_max,
        n_unq_samples_min=args.n_unq_samps_min,
        n_unq_samples_max=args.n_unq_samps_max,
        sample_adaptation_mode=args.sample_adaptation_mode,
        log_exact_energy=False,
        verbose=False,
    )
    basis_name = basis_tag(molecule.basis)
    run_name = f"{basis_name}_{active_space_tag(molecule.active_electrons_setting, molecule.active_orbitals_setting)}"
    opt.checkpoint_name = f"energy_optimizer_{run_name}_NQS_irl"
    return molecule, qubit_dipoles, hilbert, wavefunction, opt


def export_nqs_artifacts(
    data_name: str,
    args: argparse.Namespace,
    variant: str,
    qubit_dipoles,
    hilbert,
    wavefunction,
    opt,
):
    molecule_dir = Path(args.path_root) / data_name
    states, states_idx = hilbert.get_subspace(
        ret_states=True,
        ret_idxs=True,
        use_restricted_idxs=False,
        **opt.subspace_args,
    )
    opt.pauli_hamiltonian.update_H(states_idx, check_unseen=True, assume_unique=True)
    opt.pauli_hamiltonian.freeze_H()
    for index in range(len(qubit_dipoles)):
        opt.pauli_hamiltonian.update_dip_series(
            index,
            states_idx,
            check_unseen=True,
            assume_unique=True,
        )
        opt.pauli_hamiltonian.freeze_dip_series(index)

    with torch.no_grad():
        psi = wavefunction.psi(states, ret_complex=True)
    if torch.is_tensor(psi):
        psi = psi.detach().cpu().numpy()
    psi = np.asarray(psi, dtype=np.complex128).reshape(-1)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))

    ham_sp = opt.pauli_hamiltonian.get_restricted_H()
    dip_sp_xyz = [
        opt.pauli_hamiltonian.get_restricted_dip_series(index)
        for index in range(len(qubit_dipoles))
    ]
    e_gs = np.vdot(psi, ham_sp @ psi)
    h_scale = math.ceil(abs(e_gs)) + 5
    misc = np.asarray([e_gs, h_scale, 0], dtype=np.complex128)
    dipole_expectations = np.asarray([
        np.vdot(psi, dipole @ psi) for dipole in dip_sp_xyz
    ])

    with (molecule_dir / nqs_artifact_name(data_name, "ham_sp.pkl", variant=variant)).open("wb") as handle:
        pickle.dump(ham_sp, handle)
    with (molecule_dir / nqs_artifact_name(data_name, "dip_sp_XYZ.pkl", variant=variant)).open("wb") as handle:
        pickle.dump(dip_sp_xyz, handle)
    np.save(molecule_dir / nqs_artifact_name(data_name, "psi0.npy", variant=variant), psi)
    np.save(molecule_dir / nqs_artifact_name(data_name, "e_gs_HSC_NOM.npy", variant=variant), misc)
    np.save(
        molecule_dir / nqs_artifact_name(data_name, "dipole_expectation.npy", variant=variant),
        dipole_expectations,
    )
    return ham_sp, states, psi, float(np.real(e_gs))


def run_matrix_free_spectrum(
    data_name: str,
    args: argparse.Namespace,
    variant: str,
    run_dir: Path,
    checkpoint_name: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    molecule_dir = Path(args.path_root) / data_name
    matrix_free_device = "cupy" if args.mkct_backend == "cupy" else args.mkct_backend
    hamiltonian, dipoles, psi, nqs_energy = build_matrix_free_nqs_mkct_data(
        str(molecule_dir),
        # Hybrid-IRL checkpoints are saved in the per-run result directory.
        exp_name=str(run_dir),
        lr=args.lr,
        lr_lut=args.lr_lut,
        n_samps=args.n_samps,
        n_samps_max=args.n_samps_max,
        n_unq_samps_min=args.n_unq_samps_min,
        n_unq_samps_max=args.n_unq_samps_max,
        n_hid=args.n_hid,
        n_layer=args.n_layer,
        n_hid_phase=args.n_hid_phase,
        n_layer_phase=args.n_layer_phase,
        comb_amp_phase=True,
        use_amp_spin_sym=True,
        use_phase_spin_sym=True,
        aggregate_phase=True,
        chunk_size=8192,
        matrix_free_device=matrix_free_device,
        psi_batch_size=50000,
        checkpoint_name=checkpoint_name,
        seed=args.seed,
    )
    energy = np.linspace(0.0, float(args.xlim), int(args.n_points))
    omega_grid = energy / HARTREE_TO_EV
    broadening = float(args.broadening_ev) / HARTREE_TO_EV
    if args.n_cutoff is not None:
        mkct = CFMKCT(
            H=hamiltonian,
            dip_sp_XYZ=dipoles,
            N_cutoff=int(args.n_cutoff),
            psi0=psi,
            E0=nqs_energy,
            backend=args.mkct_backend,
            reorthogonalization_chunk_size=args.mkct_reorthogonalization_chunk_size,
            reorthogonalization_memory_fraction=args.mkct_reorthogonalization_memory_fraction,
        )
        result = mkct.spectrum(omega_grid, broadening=broadening)
        raw = np.asarray(as_numpy_array(result["isotropic"]), dtype=float)
        max_intensity = np.max(raw)
        if not np.isfinite(max_intensity) or max_intensity <= mkct.norm_tol:
            raise ValueError("matrix-free spectrum has no finite positive intensity.")
        intensity = raw / max_intensity
        history = [{"N_cutoff": int(args.n_cutoff), "error": np.nan}]
    else:
        n_cutoff, mkct, result, intensity, history = cfmkct_autocutoff(
            hamiltonian,
            dipoles,
            psi,
            nqs_energy,
            omega_grid,
            broadening,
            tolerance=float(args.cutoff_tolerance),
            max_cutoff=args.max_cutoff,
            mkct_backend=args.mkct_backend,
            reorthogonalization_chunk_size=args.mkct_reorthogonalization_chunk_size,
            reorthogonalization_memory_fraction=args.mkct_reorthogonalization_memory_fraction,
        )
    info = {
        "artifact_variant": variant,
        "matrix_free": True,
        "nqs_energy": float(nqs_energy),
        "N_cutoff": int(n_cutoff),
        "lanczos_center": float(mkct.lanczos_center),
        "lanczos_scale": float(mkct.lanczos_scale),
        "mkct_actual_backend": getattr(mkct, "actual_backend", "scipy"),
        "history": history,
    }
    return energy, np.asarray(as_numpy_array(intensity), dtype=float), info


def resolve_large_sector_mode(args: argparse.Namespace, sector_dimension: int) -> bool:
    if args.large_sector_mode == "full":
        return False
    if args.large_sector_mode == "matrix-free":
        return True
    return int(sector_dimension) > int(args.full_export_sector_dim_max)


def as_numpy_array(value):
    if type(value).__module__.startswith("cupy."):
        return value.get()
    return np.asarray(value)


def write_spectrum_csv(path: Path, energy, intensity) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["energy_eV", "intensity"])
        writer.writerows(zip(np.ravel(energy), np.ravel(intensity)))


def write_irl_log(path: Path, opt) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["step", "ritz_energy", "distill_loss", "krylov_rank"],
        )
        writer.writeheader()
        writer.writerows(getattr(opt, "irl_log", []))


def run_one(spec: MoleculeSpec, args: argparse.Namespace, variant: str, device: str) -> dict:
    started = time.perf_counter()
    row = {
        "molecule": spec.name,
        "active_electrons": spec.active_electrons,
        "active_orbitals": spec.active_orbitals,
        "status": "ok",
        "failure_reason": "",
    }
    data_name = expected_data_name(spec, args) if args.dry_run else ensure_dataset(spec, args)
    row["data_name"] = data_name
    run_dir = Path(args.result_root) / data_name / args.run_label
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(args.path_root) / data_name

    if args.dry_run:
        row["status"] = "dry_run"
        row["seconds"] = 0.0
        return row

    use_matrix_free = hilbert_size = None
    metadata_path = dataset_dir / f"{data_name}_active_space.json"
    if metadata_path.is_file():
        with metadata_path.open() as handle:
            hilbert_size = int(json.load(handle)["sector_dimension"])
        use_matrix_free = resolve_large_sector_mode(args, hilbert_size)
    row["large_sector_mode"] = args.large_sector_mode
    row["full_export_sector_dim_max"] = int(args.full_export_sector_dim_max)
    row["sample_adaptation_mode"] = args.sample_adaptation_mode
    if hilbert_size is not None:
        row["sector_dimension"] = int(hilbert_size)
    print(
        "Electronic IRL execution mode: "
        f"large_sector_mode={args.large_sector_mode}, "
        f"use_matrix_free={bool(use_matrix_free)}, "
        f"sample_adaptation_mode={args.sample_adaptation_mode}.",
        flush=True,
    )

    checkpoint_name = irl_checkpoint_name(args, spec)
    if use_matrix_free and args.reuse_existing and irl_checkpoint_ready(run_dir, args, spec):
        row["training_status"] = "reused_existing_irl_checkpoint"
    elif (not use_matrix_free) and args.reuse_existing and nqs_artifacts_ready(dataset_dir, data_name, variant):
        row["training_status"] = "reused_existing_artifacts"
    else:
        set_global_seed(args.seed)
        molecule, qubit_dipoles, hilbert, wavefunction, opt = build_optimizer(
            data_name, args, device, run_dir
        )
        if hilbert_size is None:
            hilbert_size = int(hilbert.size)
            use_matrix_free = resolve_large_sector_mode(args, hilbert_size)
            row["sector_dimension"] = int(hilbert_size)
        wavefunction.train_model()
        if args.pretrain_epochs > 0:
            opt.pre_flatten(
                args.pretrain_epochs,
                args.n_samps,
                optimizer_args={"lr": 1e-3},
                output_freq=args.output_freq,
                use_sampling=False,
                max_batch_size=550000,
                flatten_phase=False,
            )
        if use_matrix_free:
            print(
                "Using dynamic sampled Hamiltonian targets for hybrid IRL; "
                f"large_sector_mode={args.large_sector_mode}, "
                f"sector_dimension={hilbert_size}, "
                f"full_export_sector_dim_max={args.full_export_sector_dim_max}.",
                flush=True,
            )
            ham_sp = None
            states = None
        else:
            ham_sp, states, _, _ = export_nqs_artifacts(
                data_name,
                args,
                variant,
                qubit_dipoles,
                hilbert,
                wavefunction,
                opt,
            )
        _run_hybrid_irl(
            opt,
            wavefunction,
            ham_sp,
            states,
            args.train_epochs,
            args.lr,
            args.output_freq,
            args.irl_krylov_dim,
            args.irl_krylov_every,
            args.irl_overlap_eps,
            args.irl_distill_steps,
            args.irl_distill_lr,
            args.irl_distill_grad_clip,
            track_best_local_energy=True,
            track_best_exact_energy=False,
            sample_adaptation_mode=args.sample_adaptation_mode,
        )
        best_state = getattr(opt, "best_exact_energy_state_dict", None)
        if best_state is None:
            best_state = getattr(opt, "best_local_energy_state_dict", None)
        if best_state is not None:
            _state_dict_model(wavefunction.model).load_state_dict(best_state)
        opt.save(quiet=True)
        if use_matrix_free:
            row["nqs_energy"] = ""
            row["nqs_energy_check"] = ""
        else:
            ham_sp, _, psi, nqs_energy = export_nqs_artifacts(
                data_name,
                args,
                variant,
                qubit_dipoles,
                hilbert,
                wavefunction,
                opt,
            )
            row["nqs_energy"] = nqs_energy
            row["nqs_energy_check"] = _state_energy(psi, ham_sp)
        write_irl_log(run_dir / f"{data_name}_electronic_irl_log.csv", opt)
        row["training_status"] = "trained_hybrid_irl"

    if use_matrix_free:
        energy, intensity, info = run_matrix_free_spectrum(
            data_name,
            args,
            variant,
            run_dir,
            checkpoint_name=checkpoint_name,
        )
        row["nqs_energy"] = info["nqs_energy"]
        row["nqs_energy_check"] = info["nqs_energy"]
    else:
        spectrum = MKCT_AS(
            data_name,
            N_cutoff=args.n_cutoff,
            XLIM=args.xlim,
            SAVE=False,
            path_root=args.path_root,
            broadening_eV=args.broadening_ev,
            n_points=args.n_points,
            cutoff_tolerance=args.cutoff_tolerance,
            max_cutoff=args.max_cutoff,
            use_nqs=True,
            return_info=True,
            nqs_artifact_variant=variant,
            mkct_backend=args.mkct_backend,
            reorthogonalization_chunk_size=args.mkct_reorthogonalization_chunk_size,
            reorthogonalization_memory_fraction=args.mkct_reorthogonalization_memory_fraction,
        )
        energy, intensity, info = spectrum
    spectrum_path = run_dir / f"{data_name}_MKCT_NQS_IRL_spectrum.csv"
    write_spectrum_csv(spectrum_path, energy, intensity)
    with (run_dir / f"{data_name}_MKCT_NQS_IRL_info.json").open("w") as handle:
        json.dump(info, handle, indent=2, sort_keys=True, default=str)

    row["artifact_variant"] = variant
    row["spectrum_csv"] = str(spectrum_path)
    row["seconds"] = f"{time.perf_counter() - started:.3f}"
    return row


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    variant = artifact_variant(args)
    device = resolve_device(args.device)
    rows = []
    for spec in selected_specs(args):
        try:
            print(f"\n=== {spec.name}: electronic hybrid-IRL MKCT-NQS ===", flush=True)
            rows.append(run_one(spec, args, variant, device))
        except Exception as error:
            row = {
                "molecule": spec.name,
                "active_electrons": spec.active_electrons,
                "active_orbitals": spec.active_orbitals,
                "status": "failed",
                "failure_reason": f"{type(error).__name__}: {error}",
            }
            rows.append(row)
            print(f"FAILED {spec.name}: {row['failure_reason']}", flush=True)
            if not args.keep_going:
                break
    manifest = Path(args.result_root) / f"{args.run_label}_manifest.csv"
    write_manifest(manifest, rows)
    print(f"\nSuite manifest: {manifest}")
    print(f"Results root: {args.result_root}")


if __name__ == "__main__":
    main()
