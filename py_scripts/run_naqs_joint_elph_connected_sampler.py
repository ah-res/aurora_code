"""Run NAQS joint ELPH VMC using an experimental connected-walker sampler."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aurora_mkct.chem.utils_geometry import generate_mol_data
from aurora_mkct.filenames import molecule_basis_name
from aurora_mkct.mkct.utils_mkct import (
    MKCT_AS,
    MKCT_NQS_ELPH_AS,
    export_mkct_elph_nqs_artifacts,
    load_mkct_elph_data,
)
from py_scripts.run_naqs_joint_elph_vmc_spectrum import (
    _parse_hidden_size,
    _parse_optional_int,
    _plot_overlay,
    _plot_spectrum,
    _print_moment_comparison,
    _raw_spectral_moments,
    _resolve_elph_couplings,
    _write_spectrum_csv,
)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Experimental NAQS-joint ELPH VMC spectrum with a finite-basis "
            "connected-walker sampler. This does not modify main_total.py."
        )
    )
    parser.add_argument("data_name", nargs="?", default=None)
    parser.add_argument("--generate-mol-data", action="store_true")
    parser.add_argument("--mol-name", default=None)
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--active-electrons", default=None)
    parser.add_argument("--active-orbitals", default=None)
    parser.add_argument("--backend", default="pyscf")
    parser.add_argument("--regenerate-mol-data", action="store_true")
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument(
        "--result-root",
        default="./result/naqs_joint_elph_connected_sampler",
    )
    parser.add_argument("--artifact-label", default=None)
    parser.add_argument(
        "--elph-coupling-model",
        choices=("diagonal", "full-one-body"),
        default="diagonal",
    )
    parser.add_argument("--phonon-cutoffs", default="7")
    parser.add_argument("--train-epochs", type=int, default=3000)
    parser.add_argument("--exact-init-epochs", type=int, default=0)
    parser.add_argument(
        "--optimizer",
        choices=("adam", "amsgrad", "sampled-sr"),
        default="sampled-sr",
    )
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--sr-damping", type=float, default=1e-3)
    parser.add_argument("--sr-max-update-norm", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-size", default="16")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--samples-max", type=int, default=None)
    parser.add_argument("--unique-min", type=int, default=None)
    parser.add_argument("--unique-max", type=int, default=None)
    parser.add_argument("--output-freq", type=int, default=50)
    parser.add_argument("--max-export-dim", type=int, default=200000)
    parser.add_argument(
        "--training-device",
        choices=("auto", "cuda", "cpu", "torch_cpu"),
        default="auto",
        help="Torch device for ELPH VMC training; auto uses CUDA when available.",
    )
    parser.add_argument(
        "--torch-compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compile the ELPH VMC Torch model with torch.compile.",
    )
    parser.add_argument("--torch-compile-mode", default="default")
    parser.add_argument(
        "--sampler-mode",
        choices=("connected", "procedural-connected"),
        default="procedural-connected",
        help="Connected-walker implementation; procedural-connected batches walkers on the Torch device.",
    )
    parser.add_argument("--sampler-walkers", type=int, default=1024)
    parser.add_argument("--sampler-burn-in", type=int, default=100)
    parser.add_argument("--sampler-thin", type=int, default=1)
    parser.add_argument(
        "--sampler-transition-rule",
        choices=("psi-ratio", "h-psi-ratio"),
        default="psi-ratio",
    )
    parser.add_argument(
        "--sampler-sanitize-probabilities",
        "--sampler-probability-sanitization",
        action=argparse.BooleanOptionalAction,
        default=True,
        dest="sampler_sanitize_probabilities",
        help=(
            "Sanitize procedural-sampler transition probabilities before "
            "torch.multinomial. Disable for faster CUDA timing after stability "
            "has been checked."
        ),
    )
    parser.add_argument("--n-cutoff", type=int, default=4)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--moment-count", type=int, default=8)
    parser.add_argument("--skip-exact-reference", action="store_true")
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)

    active_electrons = _parse_optional_int(args.active_electrons)
    active_orbitals = _parse_optional_int(args.active_orbitals)
    if args.generate_mol_data:
        mol_name = args.mol_name or args.data_name
        if mol_name is None:
            raise ValueError("--generate-mol-data requires DATA_NAME or --mol-name.")
        args.data_name = generate_mol_data(
            mol_name,
            path_root=args.path_root,
            basis=args.basis,
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
            backend=args.backend,
            run_scf=True,
            run_fci=True,
            run_mp2=False,
            run_cisd=False,
            run_ccsd=False,
            run_ccsd_t=False,
            use_cache=not args.regenerate_mol_data,
        )
        print(f"Using generated dataset: {args.data_name}")
    elif args.data_name is None:
        if args.mol_name is None:
            raise ValueError("Provide DATA_NAME, --mol-name, or --generate-mol-data.")
        args.data_name = molecule_basis_name(
            args.mol_name,
            args.basis,
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
            backend=args.backend,
        )
        print(f"Using inferred dataset: {args.data_name}")

    hidden_size = _parse_hidden_size(args.hidden_size)
    artifact_label = args.artifact_label or (
        f"connected_vmc{int(args.train_epochs)}_seed{int(args.seed)}"
    )
    couplings, frequencies = _resolve_elph_couplings(
        args.data_name,
        args.path_root,
        args.elph_coupling_model,
    )

    common_kwargs = dict(
        electron_phonon_couplings=couplings,
        electron_phonon_frequencies=frequencies,
        phonon_cutoffs=args.phonon_cutoffs,
        elph_nqs_backend="vmc",
        elph_nqs_qubit_phonons=True,
        elph_vmc_phonon_parameterization="naqs-joint-correction",
        elph_vmc_exact_init_epochs=args.exact_init_epochs,
        elph_vmc_artifact_label=artifact_label,
        elph_vmc_optimizer=args.optimizer,
        elph_vmc_sampler=args.sampler_mode,
        elph_vmc_sampler_n_walkers=args.sampler_walkers,
        elph_vmc_sampler_burn_in=args.sampler_burn_in,
        elph_vmc_sampler_thin=args.sampler_thin,
        elph_vmc_sampler_transition_rule=args.sampler_transition_rule,
        elph_vmc_sampler_sanitize_probabilities=args.sampler_sanitize_probabilities,
        elph_vmc_training_device=args.training_device,
        elph_vmc_torch_compile=args.torch_compile,
        elph_vmc_torch_compile_mode=args.torch_compile_mode,
        elph_vmc_sr_damping=args.sr_damping,
        elph_vmc_sr_max_update_norm=args.sr_max_update_norm,
    )

    if not args.no_export:
        summary = export_mkct_elph_nqs_artifacts(
            args.data_name,
            path_root=args.path_root,
            couplings=couplings,
            phonon_frequencies=frequencies,
            phonon_cutoffs=args.phonon_cutoffs,
            train_epochs=args.train_epochs,
            lr=args.lr,
            seed=args.seed,
            nqs_hidden_size=hidden_size,
            use_qubit_phonon_nqs=True,
            nqs_backend="vmc",
            vmc_n_samples=args.samples,
            vmc_n_samples_max=args.samples_max,
            vmc_n_unq_samples_min=args.unique_min,
            vmc_n_unq_samples_max=args.unique_max,
            vmc_output_freq=args.output_freq,
            vmc_max_export_dimension=args.max_export_dim,
            vmc_phonon_parameterization="naqs-joint-correction",
            vmc_exact_init_epochs=args.exact_init_epochs,
            vmc_artifact_label=artifact_label,
            vmc_optimizer=args.optimizer,
            vmc_sr_damping=args.sr_damping,
            vmc_sr_max_update_norm=args.sr_max_update_norm,
            vmc_sampler=args.sampler_mode,
            vmc_sampler_n_walkers=args.sampler_walkers,
            vmc_sampler_burn_in=args.sampler_burn_in,
            vmc_sampler_thin=args.sampler_thin,
            vmc_sampler_transition_rule=args.sampler_transition_rule,
            vmc_sampler_sanitize_probabilities=args.sampler_sanitize_probabilities,
            vmc_training_device=args.training_device,
            vmc_torch_compile=args.torch_compile,
            vmc_torch_compile_mode=args.torch_compile_mode,
        )
        print(
            "Connected-sampler ELPH VMC export: "
            f"variant={summary['artifact_variant']}, "
            f"energy={summary['energy']:.12f}, "
            f"dimension={summary['dimension']}"
        )

    energy, intensity, info = MKCT_NQS_ELPH_AS(
        args.data_name,
        XLIM=args.xlim,
        SAVE=False,
        path_root=args.path_root,
        n_points=args.n_points,
        export_if_missing=not args.no_export,
        overwrite_elph_nqs=False,
        elph_nqs_train_epochs=args.train_epochs,
        elph_nqs_lr=args.lr,
        elph_nqs_seed=args.seed,
        elph_nqs_hidden_size=hidden_size,
        elph_vmc_n_samples=args.samples,
        elph_vmc_n_samples_max=args.samples_max,
        elph_vmc_n_unq_samples_min=args.unique_min,
        elph_vmc_n_unq_samples_max=args.unique_max,
        elph_vmc_output_freq=args.output_freq,
        elph_vmc_max_export_dimension=args.max_export_dim,
        return_info=True,
        N_cutoff=args.n_cutoff,
        **common_kwargs,
    )
    result_dir = Path(args.result_root)
    result_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"{args.data_name}_naqsjoint_connected_{args.optimizer}_"
        f"vmc{int(args.train_epochs)}"
    )
    csv_path = result_dir / f"{stem}_spectrum.csv"
    png_path = result_dir / f"{stem}_spectrum.png"
    _write_spectrum_csv(csv_path, energy, intensity)
    if not args.no_plot:
        _plot_spectrum(
            png_path,
            energy,
            intensity,
            f"{args.data_name} NAQS joint connected sampler",
        )
    print(f"Saved connected-sampler spectrum CSV: {csv_path}")
    if not args.no_plot:
        print(f"Saved connected-sampler spectrum PNG: {png_path}")

    if not args.skip_exact_reference:
        ham_exact, dipoles_exact, psi_exact, e_exact = load_mkct_elph_data(
            args.data_name,
            path_root=args.path_root,
            couplings=couplings,
            phonon_frequencies=frequencies,
            phonon_cutoffs=args.phonon_cutoffs,
        )
        exact_energy, exact_intensity, _ = MKCT_AS(
            args.data_name,
            XLIM=args.xlim,
            SAVE=False,
            path_root=args.path_root,
            n_points=args.n_points,
            use_nqs=False,
            electron_phonon_coupling=True,
            electron_phonon_couplings=couplings,
            electron_phonon_frequencies=frequencies,
            phonon_cutoffs=args.phonon_cutoffs,
            N_cutoff=args.n_cutoff,
            return_info=True,
        )
        exact_csv = result_dir / f"{stem}_exact_reference_spectrum.csv"
        overlay_png = result_dir / f"{stem}_exact_overlay.png"
        _write_spectrum_csv(exact_csv, exact_energy, exact_intensity)
        if not args.no_plot:
            _plot_overlay(
                overlay_png,
                exact_energy,
                exact_intensity,
                energy,
                intensity,
                f"{args.data_name}: exact vs connected-sampler NAQS joint",
            )
            print(f"Saved exact overlay PNG: {overlay_png}")
        print(f"Saved exact reference spectrum CSV: {exact_csv}")
        ham_nqs, dipoles_nqs, psi_nqs, e_nqs = load_mkct_elph_data(
            args.data_name,
            path_root=args.path_root,
            couplings=couplings,
            phonon_frequencies=frequencies,
            phonon_cutoffs=args.phonon_cutoffs,
            use_nqs=True,
            elph_nqs_artifact_variant=info.get("elph_nqs_artifact_variant"),
        )
        exact_moments = _raw_spectral_moments(
            ham_exact, dipoles_exact, psi_exact, e_exact, args.moment_count
        )
        nqs_moments = _raw_spectral_moments(
            ham_nqs, dipoles_nqs, psi_nqs, e_nqs, args.moment_count
        )
        _print_moment_comparison(exact_moments, nqs_moments)

    print(f"Artifact variant: {info.get('elph_nqs_artifact_variant')}")


if __name__ == "__main__":
    main()
