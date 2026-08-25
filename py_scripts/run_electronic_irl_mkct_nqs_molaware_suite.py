#!/usr/bin/env python
"""Run electronic hybrid-IRL MKCT-NQS spectra with molecule-aware sampling."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import py_scripts.run_electronic_irl_mkct_nqs_suite as base
from aurora_mkct import FCI_AS
from aurora_mkct.chem.utils_geometry import generate_mol_data
from py_scripts.nevergrad_nqs_search import resolve_sampling_defaults


DEFAULT_SPECS = (
    #base.MoleculeSpec("H2_1", 2, 2),
    #base.MoleculeSpec("H2_2", 4, 4),
    #base.MoleculeSpec("H2_3", 6, 6),
    #base.MoleculeSpec("N2", 10, 8),
    #base.MoleculeSpec("H2O", 8, 6),
    #base.MoleculeSpec("H2S", 8, 6),
    #base.MoleculeSpec("NH3", 8, 7),
    #base.MoleculeSpec("C6H6", 6, 6),
    #base.MoleculeSpec("C10H8", 10, 10),
    base.MoleculeSpec("C14H10", 14, 14),
)
MOLECULE_CUTOFF_TOLERANCE = {
    "C6H6": 1e-3,
    "C10H8": 1e-3,
    "C14H10": 1e-3,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run electronic hybrid-IRL MKCT-NQS spectra using the molecule-aware "
            "sampling defaults from the final-production adaptive setup."
        )
    )
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--backend", choices=("pyscf", "psi4"), default="pyscf")
    parser.add_argument("--path-root", default="molecules")
    parser.add_argument(
        "--result-root",
        default="result/electronic_irl_mkct_nqs_molaware_suite",
    )
    parser.add_argument("--run-label", default="electronic_irl_molaware")
    parser.add_argument("--molecule", action="append", default=[])
    parser.add_argument("--train-epochs", type=int, default=3000)
    parser.add_argument("--pretrain-epochs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-lut", type=float, default=None)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--n-samps", type=int, default=None)
    parser.add_argument("--n-samps-max", type=int, default=None)
    parser.add_argument("--n-unq-samps-min", type=int, default=None)
    parser.add_argument("--n-unq-samps-max", type=int, default=None)
    parser.add_argument("--n-layer", type=int, default=1)
    parser.add_argument("--n-hid", type=int, default=64)
    parser.add_argument("--n-layer-phase", type=int, default=1)
    parser.add_argument("--n-hid-phase", type=int, default=128)
    parser.add_argument("--output-freq", type=int, default=None)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu", "torch_cpu"),
        default="auto",
    )
    parser.add_argument(
        "--mkct-backend",
        choices=("scipy", "cupy", "auto"),
        default="cupy",
    )
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--broadening-ev", type=float, default=0.136)
    parser.add_argument("--cutoff-tolerance", type=float, default=1e-6)
    parser.add_argument("--max-cutoff", type=int, default=None)
    parser.add_argument("--n-cutoff", type=int, default=None)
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
        choices=("full", "matrix-free", "auto"),
        default="full",
        help=(
            "How to handle sectors too large for full NQS artifact export. "
            "full keeps the original full ham_sp export; matrix-free uses "
            "sampled dynamic IRL targets and matrix-free CF-MKCT; auto switches "
            "according to --full-export-sector-dim-max."
        ),
    )
    parser.add_argument(
        "--full-export-sector-dim-max",
        type=int,
        default=base.FULL_EXPORT_SECTOR_DIM_MAX,
        help="Largest sector dimension allowed to use full export when --large-sector-mode auto.",
    )
    parser.add_argument("--artifact-variant", default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument(
        "--run-fci",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also compute and save an FCI spectral CSV for each molecule.",
    )
    parser.add_argument(
        "--fci-k",
        type=int,
        default=1001,
        help="Number of eigenpairs requested by FCI_AS before dense fallback.",
    )
    parser.add_argument("--keep-going", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def selected_specs(args: argparse.Namespace) -> list[base.MoleculeSpec]:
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
        f"molaware_irl_kdim_{args.irl_krylov_dim}"
        f"_kevery_{args.irl_krylov_every}"
        f"_dsteps_{args.irl_distill_steps}_{args.run_label}"
    )


def ensure_dataset(spec: base.MoleculeSpec, args: argparse.Namespace) -> str:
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
        run_fci=bool(args.run_fci),
        use_cache=True,
    )


def load_sector_dimension(data_name: str, args: argparse.Namespace) -> int:
    metadata_path = Path(args.path_root) / data_name / f"{data_name}_active_space.json"
    with metadata_path.open() as handle:
        metadata = json.load(handle)
    return int(metadata["sector_dimension"])


def resolve_molecule_aware_args(
    args: argparse.Namespace,
    sector_dimension: int,
) -> tuple[argparse.Namespace, dict[str, int | float | bool]]:
    sampling = resolve_sampling_defaults(
        sector_dimension,
        n_samps=args.n_samps,
        n_samps_max=args.n_samps_max,
        n_unq_samps_min=args.n_unq_samps_min,
        n_unq_samps_max=args.n_unq_samps_max,
    )
    resolved = copy.copy(args)
    resolved.n_samps = int(sampling["n_samps"])
    resolved.n_samps_max = int(sampling["n_samps_max"])
    resolved.n_unq_samps_min = int(sampling["n_unq_samps_min"])
    resolved.n_unq_samps_max = int(sampling["n_unq_samps_max"])
    resolved.output_freq = 1000 if args.output_freq is None else int(args.output_freq)
    resolved.lr_lut = 0.001 if args.lr_lut is None else float(args.lr_lut)
    record = {
        "molecule_aware_sampling": True,
        "sector_dimension": int(sector_dimension),
        "n_samps": resolved.n_samps,
        "n_samps_max": resolved.n_samps_max,
        "n_unq_samps_min": resolved.n_unq_samps_min,
        "n_unq_samps_max": resolved.n_unq_samps_max,
        "output_freq": resolved.output_freq,
        "lr_lut": resolved.lr_lut,
        "large_sector_mode": resolved.large_sector_mode,
        "full_export_sector_dim_max": int(resolved.full_export_sector_dim_max),
        "sample_adaptation_mode": resolved.sample_adaptation_mode,
    }
    return resolved, record


def resolve_cutoff_tolerance(spec: base.MoleculeSpec, args: argparse.Namespace) -> float:
    return float(MOLECULE_CUTOFF_TOLERANCE.get(spec.name, args.cutoff_tolerance))


def write_fci_spectrum(data_name: str, args: argparse.Namespace, run_dir: Path) -> str:
    energy, intensity = FCI_AS(
        data_name,
        k=args.fci_k,
        XLIM=args.xlim,
        PLOT=False,
        SAVE=False,
        path_root=args.path_root,
        broadening_eV=args.broadening_ev,
    )
    path = run_dir / f"{data_name}_FCI_spectrum.csv"
    base.write_spectrum_csv(path, energy, intensity)
    return str(path)


def run_one(
    spec: base.MoleculeSpec,
    args: argparse.Namespace,
    variant: str,
    device: str,
) -> dict:
    started = time.perf_counter()
    data_name = base.expected_data_name(spec, args) if args.dry_run else ensure_dataset(spec, args)
    run_dir = Path(args.result_root) / data_name / args.run_label
    run_dir.mkdir(parents=True, exist_ok=True)

    row = {
        "molecule": spec.name,
        "active_electrons": spec.active_electrons,
        "active_orbitals": spec.active_orbitals,
        "data_name": data_name,
        "status": "ok",
        "failure_reason": "",
    }
    if args.dry_run:
        row["status"] = "dry_run"
        row["seconds"] = "0.000"
        return row

    sector_dimension = load_sector_dimension(data_name, args)
    resolved_args, sampling_record = resolve_molecule_aware_args(args, sector_dimension)
    # Benzene and naphthalene use a looser MKCT scan criterion to avoid
    # spending most of the suite time on low-value high-cutoff candidates.
    resolved_args.cutoff_tolerance = resolve_cutoff_tolerance(spec, args)
    with (run_dir / f"{data_name}_molecule_aware_sampling.json").open("w") as handle:
        json.dump(sampling_record, handle, indent=2, sort_keys=True)
    print(
        "Molecule-aware IRL sampling: "
        f"D={sampling_record['sector_dimension']}, "
        f"n_samps={sampling_record['n_samps']}, "
        f"n_samps_max={sampling_record['n_samps_max']}, "
        f"n_unq_samps_min={sampling_record['n_unq_samps_min']}, "
        f"n_unq_samps_max={sampling_record['n_unq_samps_max']}, "
        f"output_freq={sampling_record['output_freq']}, "
        f"lr_lut={sampling_record['lr_lut']}, "
        f"large_sector_mode={sampling_record['large_sector_mode']}, "
        f"sample_adaptation_mode={sampling_record['sample_adaptation_mode']}",
        flush=True,
    )

    row.update(sampling_record)
    row["cutoff_tolerance"] = resolved_args.cutoff_tolerance
    row["mkct_reorthogonalization_chunk_size"] = (
        resolved_args.mkct_reorthogonalization_chunk_size
    )
    row.update(base.run_one(spec, resolved_args, variant, device))
    if args.run_fci:
        row["fci_spectrum_csv"] = write_fci_spectrum(data_name, args, run_dir)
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
    device = base.resolve_device(args.device)
    rows = []
    for spec in selected_specs(args):
        try:
            print(f"\n=== {spec.name}: molecule-aware electronic hybrid-IRL MKCT-NQS ===", flush=True)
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
